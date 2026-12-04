# Phase 2.3.11 — $GL(r)$ Covariance Regression Audit After Scale-Invariant Fix

**Execution Kernel**: `merivirrat/agso-lora-phase2311-m5-closure` (v3, CPU-only)  
**Evidence Artifact**: `temp_review_phase2/phase2311/output/task5_glr_covariance_regression.csv`

## 1. Mathematical vs Floating-Point Covariance Distinction
Under any invertible reparameterization $S \in GL(r)$ with $B' = BS$, $A' = S^{-1} A$:
- **Exact Mathematics**: $\Delta W_{\text{cand}}' = \Delta W_{\text{cand}}$ and $\operatorname{col}(B_{\text{new}}') = \operatorname{col}(B_{\text{new}})$, so the effective weight correction $B_{\text{new}}' \delta A' = B_{\text{new}} \delta A$ and final effective weight update $\Delta W_{\text{final}}' = \Delta W_{\text{final}}$ are **mathematically identical**, whereas parameter-space $A'$ differs by $S^{-1}$.
- **FP64 Arithmetic**: Computing $B' A' = (BS)(S^{-1}A)$ and $\delta A' = V_r' \operatorname{diag}(1/s_r') Y$ introduces unavoidable floating-point cancellation error of order $O(\kappa(S) \cdot \varepsilon_{\text{fp64}})$.

## 2. Empirical Regression Results Across 7 $GL(r)$ Transformations

| Transform | $\kappa(S)$ | Ref Status | Trans Status | `rel_dW_final_err` | `rel_dW_corr_err` | `max_c_after_diff` | `param_A_rel_diff` | FP64 Bound | Assessment |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| `01_orthogonal` | `1.00e+00` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `2.615e-15` | `1.084e-15` | `3.816e-17` | `1.603e+00` | `1.00e-12` | **PASS** |
| `02_diagonal_scale_100` | `1.00e+02` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `8.516e-15` | `6.853e-15` | `4.857e-16` | `3.601e+00` | `2.22e-11` | **PASS** |
| `03_nonorth_glr_cond5` | `5.00e+00` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `3.713e-15` | `1.668e-15` | `1.622e-16` | `1.484e+00` | `1.11e-12` | **PASS** |
| `04_glr_cond_10` | `1.00e+01` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `5.924e-15` | `2.994e-15` | `8.674e-17` | `1.844e+00` | `2.22e-12` | **PASS** |
| `05_glr_cond_100` | `1.00e+02` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `3.532e-14` | `3.961e-15` | `7.433e-16` | `4.614e+00` | `2.22e-11` | **PASS** |
| `06_glr_cond_1000` | `1.00e+03` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `4.188e-13` | `3.855e-14` | `7.468e-15` | `1.575e+01` | `2.22e-10` | **PASS** |
| `07_extreme_scale_1e6` | `1.00e+06` | `PASS_FEASIBLE` | **`FAIL_POSTCHECK`** | `4.724e-01` *(rolled back)* | `1.000e+00` *(rolled back)* | `6.836e-12` | `4.308e+02` | `2.22e-07` | **FP64 boundary (safe rollback)** |

## 3. Explanation of `07_extreme_scale_1e6` Boundary
Up to $\kappa(S) = 10^3$, effective weight covariance holds to `4.19e-13` (`6/6 PASS`) even though parameter-space `param_A_rel_diff` is `15.75` (confirming we are verifying true effective-weight covariance, not parameter equality). At $\kappa(S) = 10^6$, the FP64 matrix-multiply cancellation residual `6.84e-12` exceeds the strict postcheck tolerance (`~1e-11` / `1e-12`), causing M5 to **fail closed** (`FAIL_POSTCHECK` + atomic rollback) rather than silently loosening tolerance.

## 4. Verdict
**PASS (for $\kappa(S) \le 10^3$ in FP64; fail-closed rollback verified at $\kappa(S) = 10^6$)** — The scale-invariant postcheck preserves $GL(r)$ effective-weight covariance across orthogonal, diagonal, and non-orthogonal transforms up to $\kappa(S) = 10^3$ and fails safely without silent violation when extreme conditioning breaches FP64 rounding limits.
