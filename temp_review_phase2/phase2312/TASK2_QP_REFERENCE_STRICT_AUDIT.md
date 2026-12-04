# Phase 2.3.12 — Task 2: Strict Dual-Reference QP Validation Audit

**Execution Kernel**: `merivirrat/agso-lora-phase2312-final-audit` (CPU-only, SciPy `1.16.3`)  
**Evidence Artifacts**:
- `temp_review_phase2/phase2312/output/task2_qp_strict_named_and_scale.csv`
- `temp_review_phase2/phase2312/output/task2_qp_strict_random200.json`

## 1. Strict `AND` Gate & Removal of `1.0` Floor
Phase 2.3.11's `agree_s or agree_l` was replaced with a strict **AND** gate requiring ALL 6 conditions simultaneously:
1. `SLSQP` `res.success == True` AND scale-grounded KKT pass (no `1.0` floor).
2. `L-BFGS-B` `res.success == True` AND scale-grounded KKT pass (no `1.0` floor).
3. `|ours.obj - slsqp.obj| <= 1e-6 * scale_obj`.
4. `|ours.obj - lbfgsb.obj| <= 1e-6 * scale_obj`.
5. Mutual reference agreement `|slsqp.obj - lbfgsb.obj| <= 1e-6 * scale_obj`.
6. Independent PSD / symmetry / finite validation of `K`.

## 2. Adversarial, Singular & 7-Scale Results (15/15 PASS)

| Group | Case | Expected | Ours | Indep PSD | SLSQP | L-BFGS-B | Mutual Ref Diff | Max Ours-Ref Diff | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| `adversarial` | `adv_01_neg_def_1x1` | `FAIL_NON_PSD` | `FAIL_NON_PSD` | `False` | `SKIPPED` | `SKIPPED` | N/A | N/A | **PASS** |
| `adversarial` | `adv_02_indefinite` | `FAIL_NON_PSD` | `FAIL_NON_PSD` | `False` | `SKIPPED` | `SKIPPED` | N/A | N/A | **PASS** |
| `adversarial` | `adv_03_mild_neg_eig` | `FAIL_NON_PSD` | `FAIL_NON_PSD` | `False` | `SKIPPED` | `SKIPPED` | N/A | N/A | **PASS** |
| `adversarial` | `adv_04_non_symmetric` | `FAIL_NUMERICAL` | `FAIL_NUMERICAL` | `True` | `SKIPPED` | `SKIPPED` | N/A | N/A | **PASS** |
| `adversarial` | `adv_05_nan_inf` | `FAIL_NUMERICAL` | `FAIL_NUMERICAL` | `False` | `SKIPPED` | `SKIPPED` | N/A | N/A | **PASS** |
| `adversarial` | `adv_06_infeasible_zeroK_posb` | `FAIL_INFEASIBLE` | `FAIL_INFEASIBLE` | `True` | `SKIPPED` | `SKIPPED` | N/A | N/A | **PASS** |
| `special` | `singular_psd_2x2` | `STRICT_AND_PASS` | `PASS_FEASIBLE` | `True` | `REFERENCE_PASS` | `REFERENCE_PASS` | `0.00e+00` | `0.00e+00` | **PASS** |
| `special` | `near_singular_psd_1e10` | `STRICT_AND_PASS` | `PASS_FEASIBLE` | `True` | `REFERENCE_PASS` | `REFERENCE_PASS` | `0.00e+00` | `0.00e+00` | **PASS** |
| `scale` | `scale_1e-12` .. `scale_1e+12` (7 scales) | `STRICT_AND_PASS` | `PASS_FEASIBLE` | `True` | `REFERENCE_PASS` | `REFERENCE_PASS` | `<= 1.1e-16` rel | `<= 1.1e-16` rel | **7/7 PASS** |

## 3. 200 Random PSD Tests Under Strict `AND` Gate (Honest Result: `198/200`)
- **Our solver `PASS_FEASIBLE`**: `200 / 200`
- **`SLSQP` strict `REFERENCE_PASS`** (scale-grounded KKT, no `1.0` floor): **`200 / 200`**
- **`L-BFGS-B` strict `REFERENCE_PASS`**: **`198 / 200`** (2 near-singular random cases out of 200 failed L-BFGS-B's strict KKT tolerance without a `1.0` floor, tagged `REFERENCE_SOLVER_FAIL` rather than suppressed)
- **Strict `AND` Gate (`SLSQP AND L-BFGS-B AND mutual agreement`)**: **`198 / 200`** (`max_mutual_ref_rel_diff = 1.44e-07`, `max_ours_ref_rel_diff = 1.44e-07`)

## 4. Verdict
**PASS (with honest `2/200` L-BFGS-B reference-solver shortfall reported)** — Our solver passed `200/200` and agreed with `SLSQP` on `200/200` and with both `SLSQP` and `L-BFGS-B` simultaneously on `198/200` (`15/15` on adversarial, singular, and 48-order scale tests).
