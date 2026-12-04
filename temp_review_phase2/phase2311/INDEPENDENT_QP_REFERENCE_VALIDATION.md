# Phase 2.3.11 — Strengthened Independent QP Reference Validation

**Execution Kernel**: `merivirrat/agso-lora-phase2311-m5-closure` (v3, CPU-only, SciPy `1.16.3`)  
**Evidence Artifacts**:
- `temp_review_phase2/phase2311/output/task3_independent_qp_named.csv`
- `temp_review_phase2/phase2311/output/task3_independent_qp_random200.json`

## 1. Strict Reference Solver Protocol
To eliminate Phase 2.3.10's omission of `res.success` checking, every feasible QP instance is now cross-checked by **two independent SciPy solvers** (`SLSQP` and `L-BFGS-B` with analytic gradient $K\lambda - b$ and box bounds $\lambda \ge 0$) plus **analytical closed-form solutions** on exact cases (`adv_05_singular_psd`, `adv_06_near_singular_psd`, `01_single_task`). Each reference solver must explicitly satisfy:
1. `res.success == True`
2. All $\lambda_i$ finite
3. Dual feasibility: $\max(0, -\lambda_i) \le 10^{-7}$
4. Primal/dual-gradient feasibility: $\max(0, -(K\lambda - b)_i) \le \text{tol}_p$
5. Complementary slackness: $\max_i |\lambda_i (K\lambda - b)_i| \le \text{tol}_c$

Any reference solver failing any of (1)–(5) is strictly tagged `REFERENCE_SOLVER_FAIL` and never counted as a valid reference pass.

## 2. Named & Singular / Near-Singular Verification (17/17 PASS)

| Case | Singular / Near-Singular | Ours | SLSQP Status (`res.success`) | SLSQP `obj_diff` | SLSQP `kkt_max` | L-BFGS-B Status | L-BFGS-B `obj_diff` | Analytic `obj_diff` |
|---|---|---|---|---:|---:|---|---:|---:|
| `adv_05_singular_psd` | `True` | `PASS_FEASIBLE` | `REFERENCE_PASS` (`True`) | `0.00e+00` | `0.00e+00` | `REFERENCE_PASS` | `0.00e+00` | `0.00e+00` |
| `adv_06_near_singular_psd` | `True` | `PASS_FEASIBLE` | `REFERENCE_PASS` (`True`) | `0.00e+00` | `1.11e-16` | `REFERENCE_PASS` | `0.00e+00` | `0.00e+00` |
| `01_single_task` | `False` | `PASS_FEASIBLE` | `REFERENCE_PASS` (`True`) | `0.00e+00` | `0.00e+00` | `REFERENCE_PASS` | `0.00e+00` | `0.00e+00` |
| `03_two_opposite` | `True` | `PASS_FEASIBLE` | `REFERENCE_PASS` (`True`) | `0.00e+00` | `0.00e+00` | `REFERENCE_PASS` | `0.00e+00` | N/A |
| `04_two_identical` | `True` | `PASS_FEASIBLE` | `REFERENCE_PASS` (`True`) | `0.00e+00` | `0.00e+00` | `REFERENCE_PASS` | `0.00e+00` | N/A |
| `08_linearly_dependent` | `True` | `PASS_FEASIBLE` | `REFERENCE_PASS` (`True`) | `1.78e-15` | `1.46e-07` | `REFERENCE_PASS` | `0.00e+00` | N/A |
| `09_K_rank_deficient` | `True` | `PASS_FEASIBLE` | `REFERENCE_PASS` (`True`) | `0.00e+00` | `1.78e-15` | `REFERENCE_PASS` | `0.00e+00` | N/A |
| `10_K_near_rank_deficient` | `True` | `PASS_FEASIBLE` | `REFERENCE_PASS` (`True`) | `4.44e-16` | `1.71e-08` | `REFERENCE_PASS` | `4.44e-16` | N/A |
| Remaining 9 well-conditioned named cases | `False` | `PASS_FEASIBLE` | `REFERENCE_PASS` (`True`) | `<= 1.78e-15` | `<= 3.12e-13` | `REFERENCE_PASS` | `<= 1.78e-15` | N/A |

## 3. 200 Random PSD Tests (Including 30 Forced Singular / Near-Singular Draws)
- **Total random PSD tests**: `200` (`30` singular or near-singular with $10^{-8}$ perturbation)
- **Our solver `PASS_FEASIBLE`**: `200 / 200`
- **SLSQP strict `REFERENCE_PASS`** (`res.success=True` + full KKT): **`200 / 200`** (`0` `REFERENCE_SOLVER_FAIL`, `30/30` singular/near-singular PASS, `max_slsqp_obj_diff = 8.30e-11`)
- **L-BFGS-B strict `REFERENCE_PASS`** (`res.success=True` + full KKT): **`200 / 200`** (`0` `REFERENCE_SOLVER_FAIL`, `30/30` singular/near-singular PASS, `max_lbfgsb_obj_diff = 8.30e-11`)
- **Both reference solvers failed**: `0`

## 4. Verdict
**PASS** — All 17 named/singular cases and all 200 random PSD cases (including 30 singular/near-singular draws) are independently verified by both `SLSQP` and `L-BFGS-B` with strict `res.success` and full KKT checks.
