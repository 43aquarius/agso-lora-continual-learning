# Phase 2.3.10 — Dual QP Explicit PSD Validation & SciPy SLSQP Reference Audit

**Execution Kernel**: `merivirrat/agso-lora-phase2310-m5-closure` (CPU-only, `enable_gpu: false`)  
**Environment**: Python `3.13.18`, NumPy `2.1.3`, SciPy `1.16.3`, PyTorch `2.11.0+cpu`, OpenBLAS `0.3.27`  
**Evidence Artifacts**:
- `temp_review_phase2/phase2310/output/task1_dual_qp_psd_and_ref_audit.csv`
- `temp_review_phase2/phase2310/output/task1_random200_summary.json`

## 1. Scope & Motivation
Phase 2.3.9's KKT solver assumed $K$ was symmetric positive semi-definite (PSD) by Gram construction, leaving a safety gap if a non-PSD, asymmetric, or non-finite matrix were ever passed directly to the solver (e.g., `K = [[-1]], b = [-1]`). Phase 2.3.10 introduces `solve_dual_qp_kkt_strict()` with explicit upfront validation before any KKT active-set enumeration:
1. **Finite check**: Reject any `NaN`/`Inf` in `K` or `b` $\rightarrow$ `FAIL_NUMERICAL`.
2. **Symmetry check**: Reject if $\|K - K^T\|_\infty > 10^{-8} \max(1, \|K\|_\infty)$ $\rightarrow$ `FAIL_NUMERICAL`.
3. **Explicit PSD eigenvalue check**: Compute eigenvalues of $K_{\text{sym}} = \frac{1}{2}(K + K^T)$; reject if $\lambda_{\min}(K_{\text{sym}}) < -10^{-10} \max(1, \lambda_{\max}(K_{\text{sym}}))$ $\rightarrow$ `FAIL_NON_PSD`.
4. **Infeasibility / KKT residual check**: Reject unsolvable constraints (e.g., $K = [[0]], b = [1]$) $\rightarrow$ `FAIL_INFEASIBLE`.
5. **Independent reference cross-check**: Every feasible case is cross-checked against an independent `scipy.optimize.minimize(..., method="SLSQP")` solver on $\min_{\lambda \ge 0} \frac{1}{2}\lambda^T K \lambda - b^T \lambda$.

## 2. Adversarial Counterexamples (9/9 PASS)

| Case | Expected Status | Actual Status | `min_eig` | `scipy_obj_diff` | Verdict |
|---|---|---|---|---|---|
| `adv_01_neg_def_1x1` ($K=[[-1]], b=[-1]$) | `FAIL_NON_PSD` | `FAIL_NON_PSD` | `-1.00e+00` | N/A | **PASS** |
| `adv_02_neg_def_2x2` | `FAIL_NON_PSD` | `FAIL_NON_PSD` | `-2.00e+00` | N/A | **PASS** |
| `adv_03_indefinite` | `FAIL_NON_PSD` | `FAIL_NON_PSD` | `-1.00e+00` | N/A | **PASS** |
| `adv_04_mild_neg_eig` ($\lambda_{\min}=-10^{-4}$) | `FAIL_NON_PSD` | `FAIL_NON_PSD` | `-1.00e-04` | N/A | **PASS** |
| `adv_05_singular_psd` ($K=[[1,1],[1,1]]$) | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `0.00e+00` | `0.00e+00` | **PASS** |
| `adv_06_near_singular_psd` ($\lambda_{\min}=10^{-10}$) | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `1.00e-10` | `0.00e+00` | **PASS** |
| `adv_07_non_symmetric` | `FAIL_NUMERICAL` | `FAIL_NUMERICAL` | `nan` | N/A | **PASS** |
| `adv_08_nan_inf` | `FAIL_NUMERICAL` | `FAIL_NUMERICAL` | `nan` | N/A | **PASS** |
| `adv_09_infeasible_zeroK_posb` ($K=[[0]], b=[1]$) | `FAIL_INFEASIBLE` | `FAIL_INFEASIBLE` | `0.00e+00` | N/A | **PASS** |

## 3. Carried-Over 15 Named PSD Scenarios (15/15 PASS)

| Scenario | Actual Status | `min_eig` | `scipy_obj_diff` | Verdict |
|---|---|---|---|---|
| `01_single_task` | `PASS_FEASIBLE` | `5.52e+00` | `0.00e+00` | **PASS** |
| `02_two_nonorth` | `PASS_FEASIBLE` | `1.58e+00` | `8.88e-16` | **PASS** |
| `03_two_opposite` | `PASS_FEASIBLE` | `0.00e+00` | `0.00e+00` | **PASS** |
| `04_two_identical` | `PASS_FEASIBLE` | `0.00e+00` | `0.00e+00` | **PASS** |
| `05_two_orthogonal` | `PASS_FEASIBLE` | `5.45e+00` | `0.00e+00` | **PASS** |
| `06_three_correlated` | `PASS_FEASIBLE` | `1.48e+00` | `8.88e-16` | **PASS** |
| `07_three_random` | `PASS_FEASIBLE` | `4.64e+00` | `1.78e-15` | **PASS** |
| `08_linearly_dependent` | `PASS_FEASIBLE` | `4.69e-16` | `1.78e-15` | **PASS** |
| `09_K_rank_deficient` | `PASS_FEASIBLE` | `-2.19e-15` | `0.00e+00` | **PASS** |
| `10_K_near_rank_deficient` | `PASS_FEASIBLE` | `2.75e-14` | `4.44e-16` | **PASS** |
| `11_already_feasible` | `PASS_FEASIBLE` | `5.45e+00` | `0.00e+00` | **PASS** |
| `12_theoretical_zero_out` | `PASS_FEASIBLE` | `1.58e+00` | `8.88e-16` | **PASS** |
| `13_all_conflicting` | `PASS_FEASIBLE` | `5.21e+00` | `0.00e+00` | **PASS** |
| `14_multi_active` | `PASS_FEASIBLE` | `5.21e+00` | `0.00e+00` | **PASS** |
| `15_partial_active` | `PASS_FEASIBLE` | `5.21e+00` | `0.00e+00` | **PASS** |

## 4. 200 Random PSD Tests Cross-Checked Against SciPy SLSQP
- **Total random tests**: `200` ($m \in \{1,2,3,4\}$, including 20 forced-singular Gram draws)
- **Passed**: `200/200` (`failed = 0`)
- **Maximum objective discrepancy vs SciPy SLSQP**: `4.03e-15`

## 5. Verdict
**PASS** — All 9 adversarial counterexamples, all 15 named scenarios, and all 200 random PSD tests passed with machine-precision agreement against independent SciPy SLSQP.
