# Phase 2.3.11 — 200-Step × 5-Seed × 4-Module Long-Horizon Stability Audit

**Execution Kernel**: `merivirrat/agso-lora-phase2311-m5-closure` (v3, CPU-only)  
**Evidence Artifacts**:
- `temp_review_phase2/phase2311/output/task4_long_horizon_multimodule_200steps.csv` (20 runs)
- `temp_review_phase2/phase2311/output/task4_sample_200step_4mod.jsonl` (800 per-step per-module records for Seed 42, `shifting_data`)

## 1. Experimental Matrix
- **5 random seeds**: `42`, `123`, `456`, `789`, `2026`
- **200 consecutive steps × 4 LoRA modules × 3 historical anchors per module** (16,000 total module-steps)
- **Transaction mode**: Scheme B (`PerModuleIsolatedM5`)
- **4 regime combinations per seed**:
  - `fixed_data` vs `shifting_data` (fresh mini-batch each step)
  - `std_cond_mixed_angles` ($\kappa(B)=1$, anchor angles `30°, 120°, 150°`) vs `ill_cond_1e4_strong` ($\kappa(B)=10^4$, anchor angles `110°, 135°, 160°`)

## 2. Historical Constraint Satisfaction (Separated from Optimization Loss)
- **Satisfied module-steps**: **`16,000 / 16,000`** (`100%`)
- **Silent violations**: **`0`** across all 20 runs
- **Rollbacks**: `0` across all 20 runs
- **Worst normalized post-correction inner product (`min_c_norm_overall`)**: **`-4.135e-15`** (pure FP64 rounding)
- *Explicit boundary*: Loss decrease is **NOT** treated as evidence of non-forgetting; constraint satisfaction is independently verified via per-anchor effective weight inner products on every step.

## 3. Optimization Loss, Correction Ratio & Norm Stability Summary (20 Runs)

| Data Mode | Config | Seeds | Mean Corr Ratio Range | Max Corr Ratio Range | Loss Start $\to$ End (M5) | Loss-Inc Steps (of 200) | Final `‖A‖_F` Range | Final `‖B‖_F` Range | Mean AdamW Mom Div |
|---|---|---|---:|---:|---|---:|---:|---:|---:|
| `fixed_data` | `std_cond_mixed_angles` | 5 | `0.550–0.642` | `0.988–1.874` | `0.426–0.478` $\to$ `0.141–0.206` | `0` (3 seeds), `15`, `27` | `4.25–5.18` | `2.30–2.56` | `0.623–0.848` |
| `fixed_data` | `ill_cond_1e4_strong` | 5 | `0.542–0.719` | `0.986–1.865` | `0.424–0.475` $\to$ `0.144–0.190` | `0` (all 5 seeds) | `4.17–4.44` | `2.23–2.74` | `0.595–0.837` |
| `shifting_data` | `std_cond_mixed_angles` | 5 | `0.840–0.949` | `2.046–2.228` | `0.338–0.473` $\to$ `0.361–0.496` | `17–48` | `7.34–27.62` | `1.26–1.80` | `1.026–1.087` |
| `shifting_data` | `ill_cond_1e4_strong` | 5 | `0.890–0.962` | `2.043–2.514` | `0.335–0.473` $\to$ `0.341–0.416` | `26–43` | `5.69–11.48` | `1.48–1.88` | `0.923–1.059` |

## 4. Honest Stability Risk Observations (Must Monitor in M1–M5 Pilot)
1. **No catastrophic explosion or constraint violation**, and `fixed_data` converges cleanly even at $\kappa(B) = 10^4$ (`loss_inc_steps = 0` on 5/5 `ill_cond_1e4_strong` runs).
2. **Stochastic `shifting_data` + 3 strong conflicting anchors exposes A/B scale drift**: On Seed `2026` (`shifting_data`, `std_cond_mixed_angles`), sustained 100%-active A-only corrections with `mean_corr_ratio = 0.90` (`max = 2.23`) and AdamW weight decay drove `final_A_norm` up to **`27.62`** while `final_B_norm` shrank to **`1.26`**, and `loss_end_m5 = 0.4959` slightly exceeded `loss_start = 0.4729`.
3. **Actionable Pilot Requirement**: In the real LLM M1–M5 GPU pilot, we must log `‖A‖_F`, `‖B‖_F`, `corr_to_cand_ratio`, and `adamw_mom_div` per step to detect whether sustained A-only correction causes `‖A‖_F / ‖B‖_F` drift on real transformer gradients.

## 5. Verdict
**PASS (with documented stochastic A/B norm-drift monitoring requirement)** — 16,000/16,000 module-steps satisfied with 0 silent violations and 0 rollbacks; stochastic A/B scale drift under heavy conflict is explicitly quantified rather than hidden.
