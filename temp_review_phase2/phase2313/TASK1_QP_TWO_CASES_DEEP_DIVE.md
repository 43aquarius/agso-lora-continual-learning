# Phase 2.3.13 — Task 1: Deep Dive on the Two L-BFGS-B Reference-Fail QP Cases

**Execution Kernel**: `merivirrat/agso-lora-phase2313-gate-reconcile` (CPU-only, SciPy `1.16.3`)  
**Evidence Artifact**: `temp_review_phase2/phase2313/output/task1_qp_two_cases_deep_dive.json`

## 1. Preserved Raw Phase 2.3.12 Summary (Never Inflated to 200/200)
- **Total random PSD problems**: `200` (`rng = np.random.default_rng(23122)`)
- **Main solver (`solve_dual_qp_kkt_strict`)**: `200 / 200` `PASS_FEASIBLE`
- **SLSQP strict reference**: `200 / 200` `REFERENCE_PASS`
- **L-BFGS-B strict reference**: **`198 / 200`** `REFERENCE_PASS` (**2** raw failures preserved: `idx = 67` and `idx = 175`)
- **Strict `AND` (`SLSQP AND L-BFGS-B`)**: **`198 / 200`**

## 2. Full Diagnostic Audit of Both L-BFGS-B Failure Cases

### Case 1: `idx = 67` (`m = 4`, `deg_type = regular`, `indep_psd = True`)
- **Eigenvalues of $K$**: `[0.95053856, 1.36156723, 1.53644418, 1.87382265]` (strictly positive definite, $\kappa(K) \approx 1.97$).
- **$b$**: `[-0.09497237, 0.03951923, 0.09545894, -0.11793639]` (full $K$ matrix preserved in `task1_qp_two_cases_deep_dive.json`).

| Solver | `res.success` / Status | `message` | $\lambda^*$ | Objective | `dual_norm` | `primal_norm` | `comp_norm` | `kkt_ok` |
|---|---|---|---|---:|---:|---:|---:|---|
| **Main Solver** | `PASS_FEASIBLE` | — | `[0, 0.0240563187, 0.0756473986, 0]` | `-0.0040859539328419485` | `0.00e+00` | `7.57e-17` | `1.55e-17` | `True` |
| **SLSQP** | `True` (`REFERENCE_PASS`) | `Optimization terminated successfully` | `[1.65e-17, 0.0240563186, 0.0756473986, 0]` | `-0.004085953932841947` | `0.00e+00` | `6.74e-10` | `2.16e-10` | `True` |
| **L-BFGS-B** | **`False`** (`REFERENCE_SOLVER_FAIL`) | **`ABNORMAL: `** | `[0, 0.0240563187, 0.0756473986, 0]` | `-0.0040859539328419485` | `0.00e+00` | `0.00e+00` | `3.77e-10` | `True` |
| **Lawson-Hanson NNLS** *(3rd indep ref)* | `kkt_ok=True` | exact finite-step NNLS | `[0, 0.0240563187, 0.0756473986, 0]` | `-0.004085953932841949` | `0.00e+00` | `7.57e-17` | `9.73e-17` | `True` |
| **Exact Active-Set (`scipy.linalg.lstsq`)** *(4th indep ref)* | `kkt_ok=True` | exhaustive $2^4$ subsets | `[0, 0.0240563187, 0.0756473986, 0]` | `-0.004085953932841948` | `0.00e+00` | `7.57e-17` | `4.87e-17` | `True` |

- **Relative objective differences**: `ours vs SLSQP = 4.25e-16`, `ours vs NNLS = 2.12e-16`, `ours vs Exact Active-Set = 2.12e-16`.
- **Root Cause**: L-BFGS-B reached the exact optimum (`kkt_ok = True`, `obj` identical to 16 digits), then aborted its final line search with Fortran `ABNORMAL_TERMINATION_IN_LNSRCH` (`res.success = False`) because `ftol = 1e-15` hit FP64 machine epsilon.
- **Classification**: **`REFERENCE_SOLVER_LIMITATION`**

### Case 2: `idx = 175` (`m = 4`, `deg_type = near_singular_1e8`, `indep_psd = True`)
- **Eigenvalues of $K$**: `[5.768e-16, 0.88792543, 1.42594945, 3.86511382]` (numerically rank-3 PSD).
- **$b$**: `[-0.12462607, 0.13265015, 0.07507382, -0.12462607]` (full $K$ matrix preserved in JSON).

| Solver | `res.success` / Status | `message` | $\lambda^*$ | Objective | `dual_norm` | `primal_norm` | `comp_norm` | `kkt_ok` |
|---|---|---|---|---:|---:|---:|---:|---|
| **Main Solver** | `PASS_FEASIBLE` | — | `[0, 0.1494460120, 0.0812832562, 0]` | `-0.012963139748826477` | `0.00e+00` | `0.00e+00` | `2.97e-16` | `True` |
| **SLSQP** | `True` (`REFERENCE_PASS`) | `Optimization terminated successfully` | `[0, 0.1494460155, 0.0812832582, 2.01e-17]` | `-0.01296313974882646` | `0.00e+00` | `0.00e+00` | `8.15e-09` | `True` |
| **L-BFGS-B** | **`False`** (`REFERENCE_SOLVER_FAIL`) | **`ABNORMAL: `** | `[0, 0.1494460122, 0.0812832563, 0]` | `-0.012963139748826475` | `0.00e+00` | `0.00e+00` | `5.29e-10` | `True` |
| **Lawson-Hanson NNLS** *(3rd indep ref)* | `kkt_ok=True` | exact finite-step NNLS | `[0, 0.1494460120, 0.0812832562, 0]` | `-0.012963139748826473` | `0.00e+00` | `2.12e-16` | `1.01e-16` | `True` |
| **Exact Active-Set (`scipy.linalg.lstsq`)** *(4th indep ref)* | `kkt_ok=True` | exhaustive $2^4$ subsets | `[0, 0.1494460120, 0.0812832562, 0]` | `-0.012963139748826475` | `0.00e+00` | `4.23e-17` | `2.02e-17` | `True` |

- **Relative objective differences**: `ours vs SLSQP = 1.34e-15`, `ours vs NNLS = 2.68e-16`, `ours vs Exact Active-Set = 1.34e-16`.
- **Root Cause**: Identical L-BFGS-B `ABNORMAL` line-search termination at `ftol = 1e-15` after already reaching the 16-digit exact optimum (`kkt_ok = True`).
- **Classification**: **`REFERENCE_SOLVER_LIMITATION`**

## 3. Conclusion
- Raw strict `SLSQP AND L-BFGS-B` rate remains honestly reported as **`198 / 200`** (never written as `200/200`).
- Both L-BFGS-B misses (`idx = 67, 175`) are verified to `1e-15` by **three independent references** (`SLSQP`, Lawson-Hanson `nnls`, and exhaustive `scipy.linalg.lstsq` active-set) and classified as **`REFERENCE_SOLVER_LIMITATION`** (`0` `UNRESOLVED`).
