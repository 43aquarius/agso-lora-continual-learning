# Phase 2.3.13 — Task 3: Per-Module A/B Scale Drift Diagnosis (`seed=2026 / shifting_data / std_cond_mixed_angles`)

**Execution Kernel**: `merivirrat/agso-lora-phase2313-gate-reconcile` (CPU-only)  
**Evidence Artifacts**:
- `temp_review_phase2/phase2313/output/task3_per_module_summary.csv`
- `temp_review_phase2/phase2313/output/task3_per_module_trajectory.csv`
- `temp_review_phase2/phase2313/output/task3_drift_diagnosis.json`

## 1. Per-Module Breakdown (Exposing What the 4-Module Average Masked)
In Phase 2.3.12, the 4-module average reported `final_A_norm = 27.62`, `final_B_norm = 1.26`, and `eval_loss: 0.4515 -> 0.4776`. Disaggregating by module reveals severe per-module heterogeneity:

| Module | `init_A` $\to$ `final_A` (`growth`) | `init_B` $\to$ `final_B` | `final_AB_ratio` (`max`) | `init_W_eff` $\to$ `final_W_eff` (`growth`) | `mean_corr_ratio` (`% >= 0.9`) | `init_eval` $\to$ `final_eval` (`delta`) | `r(eval, AB_ratio)` | `r(eval, corr_ratio)` |
|---|---|---|---|---|---:|---|---:|---:|
| `layer_8.q_proj` | `1.74` $\to$ **`31.18`** (`17.89×`) | `0.50` $\to$ `1.59` | `19.67` (`19.67`) | `0.44` $\to$ `5.43` (`12.45×`) | `0.868` (`49.0%`) | `0.4275` $\to$ **`0.5847`** (**`+0.1572`**) | **`+0.8869`** | `-0.0515` |
| `layer_9.q_proj` | `1.97` $\to$ `9.89` (`5.02×`) | `0.50` $\to$ `1.00` | `9.89` (`14.32`) | `0.49` $\to$ `3.16` (`6.42×`) | `0.920` (`41.5%`) | `0.4460` $\to$ `0.4336` (`-0.0124`) | `+0.5052` | `-0.3847` |
| `layer_10.q_proj` | `1.80` $\to$ `8.35` (`4.65×`) | `0.50` $\to$ `1.44` | `5.80` (`5.80`) | `0.45` $\to$ `3.34` (`7.44×`) | `0.948` (`48.0%`) | `0.4336` $\to$ `0.4038` (`-0.0299`) | `-0.3983` | `-0.1524` |
| `layer_11.q_proj` | `1.82` $\to$ **`61.04`** (**`33.60×`**) | `0.50` $\to$ `1.00` | **`60.76`** (**`100.32`**) | `0.45` $\to$ `4.20` (`9.25×`) | `0.867` (`39.5%`) | `0.4989` $\to$ `0.4883` (`-0.0106`) | `+0.5677` | `-0.3496` |

## 2. Key Diagnostic Findings
1. **Average Masked Severe Per-Module Outliers**: While `layer_9` and `layer_10` stayed modest (`A_norm = 8.35–9.89`) and improved held-out eval loss, `layer_11.q_proj` drifted to **`A_norm = 61.04`** (`max_AB_ratio = 100.32`) and `layer_8.q_proj` alone drove the entire average eval-loss degradation (**`+0.1572`**, while the other 3 modules all slightly improved!).
2. **LoRA Gauge / Nullspace Drift Confirmed**: On `layer_11.q_proj`, `A_norm` grew `33.60×` (`61.04`) while effective weight `W_eff_norm` grew only `9.25×` (`4.20`) — meaning `A` accumulated massive norm in directions weakly aligned with $B$'s dominant singular values (classic $GL(r)$ scale imbalance induced by sustained A-only correction against AdamW weight decay on $B$).
3. **Eval Degradation Correlates with `AB_ratio` Drift, Not Raw `corr_ratio`**: Across all 4 modules, `mean_corr_ratio` was uniformly high (`0.867–0.948`, with `39.5%–49.0%` of steps $\ge 0.9$), showing slightly negative correlation with eval loss (`mean r = -0.2345`). By contrast, on the degrading module `layer_8.q_proj`, held-out eval loss correlated strongly with `AB_ratio` (`r = +0.8869`).

## 3. Engineering Monitoring Thresholds (NOT Theoretical Stability Guarantees)
All M1–M5 pilot thresholds below are strictly **engineering monitoring thresholds** for per-module telemetry (never theoretical convergence or stability guarantees), logged **per individual LoRA module** (never averaged across layers):
- `AB_ratio > 5.0 * init_AB_ratio`: engineering warning (`WARN_AB_SCALE_DRIFT`)
- `AB_ratio > 20.0 * init_AB_ratio`: engineering alert (`ALERT_SEVERE_AB_DRIFT`)
- `pct_steps_corr_ge_0p9 > 30%`: engineering warning (`WARN_SUSTAINED_HIGH_CORR`)
- Held-out `eval_loss` tracked independently alongside per-module `W_eff_norm`.
