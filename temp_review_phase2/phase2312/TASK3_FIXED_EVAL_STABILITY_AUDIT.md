# Phase 2.3.12 — Task 3: Fixed-Eval Long-Horizon Stability Audit

**Execution Kernel**: `merivirrat/agso-lora-phase2312-final-audit` (CPU-only)  
**Evidence Artifacts**:
- `temp_review_phase2/phase2312/output/task3_fixed_eval_stability_20runs.csv`
- `temp_review_phase2/phase2312/output/task3_seed2026_deep_dive.csv`

## 1. Fixed Evaluation Protocol & Principled Stability Gates
Every run is evaluated on an **independent 64-sample fixed held-out set** `(X_eval, Y_eval)` never used in training, recorded at initial parameters, after AdamW, after M5, and at final parameters. Committed learning updates (`committed_feasible`) and protective rollbacks (`rollbacks`) are strictly separated.

**Explicit Warning & Failure Thresholds** (replacing `norm < 100`):
- **Constraint Protection (Hard Fail)**: `silent_violations > 0` $\rightarrow$ `FAIL_SILENT_VIOLATION`
- **Eval Generalization**: `eval_loss_final > 1.05 * eval_loss_init` $\rightarrow$ `WARN_EVAL_DEGRADATION`; `> 1.50x` $\rightarrow$ `FAIL_EVAL_DIVERGENCE`
- **A/B Scale Drift**: `max_AB_ratio > 5.0 * init_AB_ratio` $\rightarrow$ `WARN_AB_SCALE_DRIFT`; `> 20.0x` $\rightarrow$ `FAIL_AB_SCALE_EXPLOSION` (grounded in $GL(r)$ conditioning & isotropic AdamW balance)
- **Correction Amplification**: `max_corr_ratio > 2.0` $\rightarrow$ `WARN_CORR_AMPLIFICATION`; `> 10.0` $\rightarrow$ `FAIL_CORR_EXPLOSION`
- **Rollback Stall**: `rollback_rate > 0.20` $\rightarrow$ `WARN_HIGH_ROLLBACK`; `> 0.50` $\rightarrow$ `FAIL_TRAINING_STALL`

## 2. Summary Across 20 Runs (16,000 Module-Steps)
- **Historical constraint protection**: `16,000 / 16,000` (`committed_feasible = 16,000`, `rollbacks = 0`, `silent_violations = 0`)
- **Gate outcomes**: **`PASS = 2`**, **`PASS_WITH_WARN = 18`**, **`FAIL = 0`**
  - Under `fixed_data` (16 samples): 8/10 runs triggered `WARN_EVAL_DEGRADATION` because 200 steps on 16 samples overfit the small training batch (`train_loss` dropped `0.45 -> 0.16` while held-out `eval_loss` rose `0.45 -> 0.51`).
  - Under `shifting_data`: 9/10 runs **improved** held-out `eval_loss` (`0.42–0.46 -> 0.33–0.41`), triggering only `WARN_CORR_AMPLIFICATION` (`max_corr_ratio = 2.04–2.51`).

## 3. Deep Dive: `seed 2026 / shifting_data / std_cond_mixed_angles`
Flagged honestly as **`PASS_WITH_WARN` (`WARN_EVAL_DEGRADATION;WARN_AB_SCALE_DRIFT;WARN_CORR_AMPLIFICATION`)**:

| Step | `eval_loss_after_adamw` | `eval_loss_after_m5` | `‖A‖_F` | `‖B‖_F` | `‖A‖_F / ‖B‖_F` | `mean_corr_ratio` |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.44990` | `0.45054` | `1.8376` | `0.4958` | `3.7065` | `0.2498` |
| `40` | `0.39620` | `0.39797` | `3.0077` | `0.8819` | `3.4104` | `0.6239` |
| `100` | `0.38488` | `0.39103` | `7.2559` | `1.2480` | `5.8141` | `0.9075` |
| `140` | `0.39724` | `0.40566` | `8.6600` | `1.2550` | `6.9004` | `0.9103` |
| `160` | `0.40957` | `0.42511` | `13.7139` | `1.2563` | `10.9165` | `0.9164` |
| `180` | `0.40338` | `0.42420` | `19.5460` | `1.2614` | `15.4951` | `0.9094` |
| `200` | `0.46300` | `0.47757` | `27.6178` | `1.2574` | `21.9637` | `0.9008` |

**Diagnosis**: Between steps 1–100, held-out eval loss improved cleanly (`0.4515 -> 0.3910`). After step 140, `‖B‖_F` plateaued at `~1.26` under weight decay while sustained A-only corrections (`mean_corr_ratio ≈ 0.91`) drove `‖A‖_F` to `27.62` (`AB_ratio = 21.96`, `max = 28.96`), causing held-out eval loss to rebound to `0.4776`. Historical constraints remained `100%` satisfied (`0` silent violations), proving that **constraint satisfaction alone does not guarantee long-horizon A/B scale stability** and justifying mandatory `AB_ratio` telemetry in M1–M5.

## 4. Verdict
**PASS_WITH_WARN** (`FAIL = 0`, `silent_violations = 0`; explicit A/B scale-drift warning documented for M1–M5 pilot monitoring).
