# Phase 2.3.12 — Task 4: Strict $GL(r)$ Covariance Regression Audit

**Execution Kernel**: `merivirrat/agso-lora-phase2312-final-audit` (CPU-only)  
**Evidence Artifact**: `temp_review_phase2/phase2312/output/task4_glr_strict_regression.csv`

## 1. Five-Criterion Strict PASS Definition
A transformation $S \in GL(r)$ receives `PASS_COVARIANT` **if and only if** ALL five criteria hold simultaneously:
1. `rel_dW_final_err <= fp64_bound`
2. `rel_dW_corr_err <= fp64_bound`
3. `max_per_anchor_c_norm_diff <= fp64_bound`
4. `trans_status == ref_status` (`PASS_FEASIBLE`)
5. `rollback == False`

## 2. Empirical Results Across All 7 Transformations

| Transform | $\kappa(S)$ | Ref Status | Trans Status | Rollback | `rel_dW_final_err` | `rel_dW_corr_err` | `max_per_anchor_c_norm_diff` | FP64 Bound | Verdict |
|---|---:|---|---|---|---:|---:|---:|---:|---|
| `01_orthogonal` | `1.00e+00` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `False` | `2.650e-15` | `1.155e-15` | `3.197e-16` | `1.00e-12` | **`PASS_COVARIANT`** |
| `02_diagonal_scale_100` | `1.00e+02` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `False` | `8.617e-15` | `6.880e-15` | `1.178e-15` | `2.22e-11` | **`PASS_COVARIANT`** |
| `03_nonorth_glr_cond5` | `5.00e+00` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `False` | `3.575e-15` | `1.344e-15` | `6.429e-16` | `1.11e-12` | **`PASS_COVARIANT`** |
| `04_glr_cond_10` | `1.00e+01` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `False` | `6.102e-15` | `3.164e-15` | `1.444e-15` | `2.22e-12` | **`PASS_COVARIANT`** |
| `05_glr_cond_100` | `1.00e+02` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `False` | `3.638e-14` | `3.887e-15` | `1.476e-16` | `2.22e-11` | **`PASS_COVARIANT`** |
| `06_glr_cond_1000` | `1.00e+03` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `False` | `4.333e-13` | `3.964e-14` | `1.065e-14` | `2.22e-10` | **`PASS_COVARIANT`** |
| `07_extreme_scale_1e6` | `1.00e+06` | `PASS_FEASIBLE` | `FAIL_POSTCHECK` | `True` | `4.724e-01` | `1.000e+00` | `2.673e-11` | `2.22e-07` | **`FAIL_FP64_BOUNDARY_SAFE_ROLLBACK`** |

## 3. Explicit Distinction for `07_extreme_scale_1e6`
- **Mathematical covariance**: Exact in real arithmetic.
- **FP64 numerical error**: Multiplying $(BS)(S^{-1}A)$ at $\kappa(S)=10^6$ induces `2.67e-11` normalized constraint drift, breaching the strict postcheck tolerance.
- **Fail-closed rollback**: M5 refuses to commit and rolls back atomically (`FAIL_POSTCHECK`). It is explicitly classified as **`FAIL_FP64_BOUNDARY_SAFE_ROLLBACK`**, NOT as a covariant correction `PASS`.

## 4. Verdict
**6/7 `PASS_COVARIANT` (all $\kappa(S) \le 10^3$); 1/7 `FAIL_FP64_BOUNDARY_SAFE_ROLLBACK` ($\kappa(S) = 10^6$, 0 silent violations).**
