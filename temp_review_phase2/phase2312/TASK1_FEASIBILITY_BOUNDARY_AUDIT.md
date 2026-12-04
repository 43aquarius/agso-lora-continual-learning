# Phase 2.3.12 — Task 1: Feasibility Boundary Mathematical & Empirical Audit

**Execution Kernel**: `merivirrat/agso-lora-phase2312-final-audit` (CPU-only, `enable_gpu: false`)  
**Evidence Artifact**: `temp_review_phase2/phase2312/output/task1_feasibility_boundaries.csv`

## 1. Independent Mathematical Derivation (Fixing Phase 2.3.11's `exact_opposite_zero_output` Expectation)
Let $\Delta W_{\text{cand}} = B_{\text{new}} A_{\text{new}} - B_{\text{old}} A_{\text{old}}$, and let $P_B = U_r U_r^T$ denote the orthogonal projector onto $\operatorname{col}(B_{\text{new}})$. M5 seeks $\delta A$ minimizing $\|B_{\text{new}} \delta A\|_F^2$ subject to $\langle \Delta W_{\text{cand}} + B_{\text{new}} \delta A, H_s \rangle_F \ge 0$ for all $s=1,\dots,m$.

1. **Why `01_exact_opposite_B_changed` ($B_{\text{new}} \ne B_{\text{old}}, H = -\Delta W_{\text{cand}}$) IS Feasible (`PASS_FEASIBLE`)**:
   - Decompose $\Delta W_{\text{cand}} = \Delta W_{\parallel} + \Delta W_{\perp}$ where $\Delta W_{\parallel} = P_B \Delta W_{\text{cand}} \ne 0$ and $\Delta W_{\perp} = (I - P_B) \Delta W_{\text{cand}} \ne 0$.
   - The anchor projection is $P_B H = -\Delta W_{\parallel} \ne 0$, so $B_{\text{new}}^T H \ne 0$.
   - Setting $B_{\text{new}} \delta A = -\frac{\|\Delta W_{\text{cand}}\|_F^2}{\|\Delta W_{\parallel}\|_F^2} \Delta W_{\parallel}$ satisfies $\langle \Delta W_{\text{cand}} + B_{\text{new}} \delta A, -\Delta W_{\text{cand}} \rangle_F = 0$.
   - Crucially, $\Delta W_{\text{final}} = \Delta W_{\perp} - \frac{\|\Delta W_{\perp}\|_F^2}{\|\Delta W_{\parallel}\|_F^2} \Delta W_{\parallel} \ne 0$, so there is **no catastrophic cancellation**! Phase 2.3.11's expectation of `FAIL_NUMERICAL_UNDECIDABLE` was a test-definition error, not an algorithm error.
2. **When Exact Zero Output DOES Occur (`02_exact_opposite_B_unchanged_zero_out`, $B_{\text{new}} = B_{\text{old}}$)**:
   - Here $\Delta W_{\perp} = 0$, so $\Delta W_{\text{cand}} = \Delta W_{\parallel}$ and the exact mathematical solution is $\Delta W_{\text{final}} = 0$.
   - In FP64, $B_{\text{new}} A_{\text{final}} - B_{\text{old}} A_{\text{old}}$ collapses to rounding noise ($\kappa_{\text{cancel}} \varepsilon_{\text{fp64}} > 10^{-6}$), so M5 safely returns `FAIL_NUMERICAL_UNDECIDABLE` and rolls back to exact $\Delta W = 0$.
3. **Single-Constraint Truly Infeasible (`03_zero_projection_but_violated`)**:
   - $H = (I - P_B)(-\Delta W_{\text{cand}}) \implies B_{\text{new}}^T H = 0$ (`4.72e-16`), while $\langle \Delta W_{\text{cand}}, H \rangle_F < 0$. No A-only $\delta A$ can change the inner product $\implies$ `FAIL_INFEASIBLE` + rollback.
4. **Multi-Constraint Farkas Infeasible (`04_multi_constraint_farkas_infeasible`)**:
   - Construct $H_1 = u_\parallel + u_\perp$, $H_2 = -u_\parallel + u_\perp$ with $u_\parallel \in \operatorname{col}(B_{\text{new}}) \setminus \{0\}$ and $u_\perp \in \operatorname{col}(B_{\text{new}})^\perp$ such that $\langle \Delta W_{\text{cand}}, u_\perp \rangle < -|\langle \Delta W_{\text{cand}}, u_\parallel \rangle|$.
   - Both anchors are **individually representable** (`BtH_rel = 3.37e-01`), yet for $y = [1, 1]^T > 0$, $B_{\text{new}}^T (H_1 + H_2) = 0$ while $\sum y_s b_s > 0$ (Farkas certificate of infeasibility) $\implies$ `FAIL_INFEASIBLE` + rollback.

## 2. Complete Empirical Verification Table (9/9 PASS)

| Case | Dims | `min_BtH_rel` | `min_c_abs_before` | `min_c_norm_before` | Expected | Actual | Rollback | Committed `min_c_abs` | Indep Postcheck | Verdict |
|---|---|---:|---:|---:|---|---|---|---:|---|---|
| `01_exact_opposite_B_changed` | `B:(32,8),A:(8,32),m:1` | `2.94e-01` | `-2.353e-01` | `-1.0000` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `False` | `-5.638e-17` | `PASS_FEASIBLE` | **PASS** |
| `02_exact_opposite_B_unchanged_zero_out` | `B:(32,8),A:(8,32),m:1` | `3.82e-01` | `-1.145e-01` | `-1.0000` | `FAIL_NUMERICAL_UNDECIDABLE` | `FAIL_NUMERICAL_UNDECIDABLE` | `True` | `0.000e+00` | `PASS_FEASIBLE` | **PASS** |
| `03_zero_projection_but_violated` | `B:(32,8),A:(8,32),m:1` | `4.72e-16` | `-8.920e-02` | `-0.6157` | `FAIL_INFEASIBLE` | `FAIL_INFEASIBLE` | `True` | `0.000e+00` | `PASS_FEASIBLE` | **PASS** |
| `04_multi_constraint_farkas_infeasible` | `B:(32,8),A:(8,32),m:2` | `3.37e-01` | `-9.855e-02` | `-0.2229` | `FAIL_INFEASIBLE` | `FAIL_INFEASIBLE` | `True` | `0.000e+00` | `PASS_FEASIBLE` | **PASS** |
| `05_zero_update` | `B:(32,8),A:(8,32),m:1` | `3.77e-01` | `0.000e+00` | `0.0000` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `False` | `0.000e+00` | `PASS_FEASIBLE` | **PASS** |
| `06_zero_anchor` | `B:(32,8),A:(8,32),m:1` | `0.00e+00` | `0.000e+00` | `0.0000` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `False` | `0.000e+00` | `PASS_FEASIBLE` | **PASS** |
| `07_both_zero` | `B:(32,8),A:(8,32),m:1` | `0.00e+00` | `0.000e+00` | `0.0000` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `False` | `0.000e+00` | `PASS_FEASIBLE` | **PASS** |
| `08_subnormal_anchor_1e310` | `B:(32,8),A:(8,32),m:1` | `0.00e+00` | `-1.456e-311` | `nan` | `FAIL_NUMERICAL_UNDECIDABLE` | `FAIL_NUMERICAL_UNDECIDABLE` | `True` | `0.000e+00` | `PASS_FEASIBLE` | **PASS** |
| `09_catastrophic_cancellation_1e13` | `B:(32,8),A:(8,32),m:1` | `3.77e-01` | `-1.107e-14` | `-0.8425` | `FAIL_NUMERICAL_UNDECIDABLE` | `FAIL_NUMERICAL_UNDECIDABLE` | `True` | `0.000e+00` | `PASS_FEASIBLE` | **PASS** |

## 3. Verdict
**PASS** (`9/9`) — Mathematical feasibility boundaries, single-constraint unrepresentability, and multi-constraint Farkas infeasibility are all verified with 0 silent violations.
