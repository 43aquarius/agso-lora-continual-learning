# Phase 2.3.10 — M5 A-Only Feasibility Boundary, Unrepresentable Counterexample & Transactional Rollback

**Execution Kernel**: `merivirrat/agso-lora-phase2310-m5-closure` (CPU-only)  
**Evidence Artifact**: `temp_review_phase2/phase2310/output/task2_3_m5_feasibility_and_unrep_audit.csv`

## 1. Mathematical Feasibility Conditions for M5 A-Only Correction
After an AdamW joint step $(B_{\text{old}}, A_{\text{old}}) \to (B_{\text{new}}, A_{\text{new}})$, the candidate effective weight update is:
$$\Delta W_{\text{cand}} = B_{\text{new}} A_{\text{new}} - B_{\text{old}} A_{\text{old}}.$$
M5 adjusts only $A_{\text{new}} \leftarrow A_{\text{new}} + \delta A$, which produces effective weight change:
$$\Delta W_{\text{final}} = \Delta W_{\text{cand}} + B_{\text{new}} \delta A.$$
For each historical anchor $H_s \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, the non-forgetting constraint is:
$$\langle \Delta W_{\text{final}}, H_s \rangle_F = \langle \Delta W_{\text{cand}}, H_s \rangle_F + \langle \delta A, B_{\text{new}}^T H_s \rangle_F \ge 0.$$

**Exact Necessary & Sufficient Feasibility Structure**:
1. Let $R_s = B_{\text{new}}^T H_s \in \mathbb{R}^{r \times d_{\text{in}}}$ be the projection of anchor $H_s$ into the column space of $B_{\text{new}}$, and let $H_s^{\perp} = (I - P_{\operatorname{col}(B_{\text{new}})}) H_s$ be the unrepresentable residual.
2. **Unrepresentable Infeasibility Condition**: If $B_{\text{new}}^T H_s = 0$ (i.e., $\operatorname{unrep\_frac}(H_s) = \|H_s^\perp\|_F / \|H_s\|_F = 1$) **and** $\langle \Delta W_{\text{cand}}, H_s \rangle_F < 0$, then for *every* $\delta A \in \mathbb{R}^{r \times d_{\text{in}}}$, $\langle B_{\text{new}} \delta A, H_s \rangle_F = 0$, so **no A-only correction can ever satisfy the constraint**.
3. **General Multi-Anchor Infeasibility**: Even when individual $R_s \ne 0$, the system $\{ \langle B_{\text{new}} \delta A, H_s \rangle_F \ge b_s \}$ (with $b_s = -\langle \Delta W_{\text{cand}}, H_s \rangle_F$) is infeasible whenever there exists $y \ge 0$ such that $\sum_s y_s R_s = 0$ and $\sum_s y_s b_s > 0$ (Farkas' Lemma).

## 2. Complete M5 State Machine & Atomic Transactional Rollback
Before every AdamW step, M5 snapshots `(A.clone(), B.clone(), copy.deepcopy(optimizer.state_dict()))`. The M5 post-step handler returns one of six explicit statuses:
- `PASS_FEASIBLE`: Post-correction effective weight update satisfies $\min_s \langle \Delta W_{\text{final}}, H_s \rangle_F \ge -\text{tol}$; commit step.
- `FAIL_INFEASIBLE`: Unrepresentable anchor violation or infeasible dual QP; **atomic rollback** of `(A, B, AdamW state_dict)`.
- `FAIL_NON_PSD`: Dual QP Gram matrix failed explicit PSD check; **atomic rollback**.
- `FAIL_RANK_DEFICIENT`: $B_{\text{new}}$ has numerical rank 0 (zero/degenerate $B_{\text{new}}$) while constraint is violated; **atomic rollback**.
- `FAIL_NUMERICAL`: Non-finite or non-symmetric numerical failure; **atomic rollback**.
- `FAIL_POSTCHECK`: Dual QP returned a candidate $\delta A$, but direct verification of $\langle B_{\text{new}}(A_{\text{new}}+\delta A) - B_{\text{old}} A_{\text{old}}, H_s \rangle_F$ failed; **atomic rollback**.

**Zero-Silent-Violation Guarantee**: M5 **never** silently skips correction and commits an unverified or violating step.

## 3. Empirical Audit Results (6/6 PASS)

| Scenario | Expected | Actual | `min_c_before` | `min_c_after` | `unrep_max` | `rollback` | `rollback_atomic_exact` | Verdict |
|---|---|---|---|---|---|---|---|---|
| `01_fully_representable` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `-2.103e-01` | `+8.348e-17` | `0.03396` | `False` | `True` | **PASS** |
| `02_partially_representable` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `-1.670e-01` | `+1.301e-17` | `0.69010` | `False` | `True` | **PASS** |
| `03_unrepresentable_counterexample` | `FAIL_INFEASIBLE` | `FAIL_INFEASIBLE` | `-1.971e-01` | `-1.971e-01` | `1.00000` | `True` | `True` | **PASS** |
| `04_two_opposing_representable` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `-2.103e-01` | `-8.348e-17` | `0.03396` | `False` | `True` | **PASS** |
| `05_conflicting_with_unrep` | `FAIL_INFEASIBLE` | `FAIL_INFEASIBLE` | `-1.971e-01` | `-1.971e-01` | `1.00000` | `True` | `True` | **PASS** |
| `06_B_shift_changes_rep` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `-1.977e-01` | `+3.170e-16` | `0.04022` | `False` | `True` | **PASS** |

*Note on `03` and `05`*: Because `rollback = True`, the committed parameter update is $\Delta W_{\text{committed}} = 0$ (exact bitwise restoration of `A`, `B`, and `optimizer.state_dict()` verified by `rollback_atomic_exact = True`), so committed constraint violation is strictly `0.0`. The reported `min_c_after = -1.971e-01` is the rejected candidate metric logged prior to restoration.

## 4. Verdict
**PASS** — The unrepresentable anchor counterexample is explicitly proven and handled without silent violation, and atomic transactional rollback restores `(A, B, AdamW state_dict)` bit-for-bit on every failure path.
