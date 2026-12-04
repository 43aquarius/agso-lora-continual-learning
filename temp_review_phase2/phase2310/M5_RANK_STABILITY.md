# Phase 2.3.10 — M5 Actual Code-Path Rank-Deficiency Safety Audit

**Execution Kernel**: `merivirrat/agso-lora-phase2310-m5-closure` (CPU-only)  
**Evidence Artifact**: `temp_review_phase2/phase2310/output/task4_m5_rank_stability.csv`

## 1. Architectural Fix Inside M5's Actual Code Path
In naive implementations, forming $M = B_{\text{new}}^T B_{\text{new}}$ squares the condition number $\kappa(M) = \kappa(B_{\text{new}})^2$, causing catastrophic loss of precision when $\kappa(B_{\text{new}}) \ge 10^6$ or when $B_{\text{new}}$ is rank-deficient.

In Phase 2.3.10, M5's actual solver computes the thin SVD directly on $B_{\text{new}}$ in FP64:
$$B_{\text{new}} = U \operatorname{diag}(s) V^T, \quad r_{\text{eff}} = |\{i : s_i > \text{rtol} \cdot s_{\max}\}|.$$
- If $s_{\max} \le 10^{-15}$ or $r_{\text{eff}} = 0$ while any constraint is violated $\rightarrow$ immediate `FAIL_RANK_DEFICIENT` + atomic rollback.
- Otherwise, using the orthonormal left singular basis $U_r = U[:, :r_{\text{eff}}]$, the dual QP Gram matrix is formed directly in the $W$-metric **without ever forming $B_{\text{new}}^T B_{\text{new}}$**:
  $$Z_s = U_r^T H_s, \quad K_{ij} = \langle Z_i, Z_j \rangle_F.$$
- The minimum-norm correction $\delta A$ is mapped back via the truncated pseudoinverse:
  $$\delta A = V_r \operatorname{diag}(1 / s_r) \left(\sum_s \lambda_s Z_s\right).$$
- Finally, M5 runs a direct post-correction check on the actual effective weight change $\Delta W_{\text{final}} = B_{\text{new}}(A_{\text{new}} + \delta A) - B_{\text{old}} A_{\text{old}}$.

## 2. Empirical Results Across 8 $B_{\text{new}}$ Regimes (8/8 PASS)

| Regime | Numerical Rank of $B_{\text{new}}$ | Expected | Actual | `min_c_before` | `min_c_after` | `unrep_max` | `rollback` | Verdict |
|---|---|---|---|---|---|---|---|---|
| `01_full_rank` | `8` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `-8.064e-02` | `-2.308e-17` | `0.0` | `False` | **PASS** |
| `02_near_rank_def_1e11` | `8` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `-5.429e-02` | `+1.870e-17` | `0.0` | `False` | **PASS** |
| `03_exact_rank4` | `4` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `-7.259e-02` | `+1.780e-17` | `0.0` | `False` | **PASS** |
| `04_zero_B` | `0` | `FAIL_RANK_DEFICIENT` | `FAIL_RANK_DEFICIENT` | `-4.572e-02` | `-4.572e-02` | `1.0` | `True` | **PASS** |
| `05_tiny_B_1e10` | `8` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `-1.319e-21` | `-1.319e-21` | `0.0` | `False` | **PASS** |
| `06_huge_B_1e6` | `8` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `-1.448e+11` | `-2.742e-05` | `0.0` | `False` | **PASS** |
| `07_nonuniform_cols_1e8` | `8` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `-1.368e+06` | `-1.114e-09` | `0.0` | `False` | **PASS** |
| `08_high_cond_1e6` | `8` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `-2.055e-02` | `-3.166e-18` | `0.0` | `False` | **PASS** |

*Scale-relative residual verification*:
- For `06_huge_B_1e6`, `min_c_before = -1.448e+11` and `min_c_after = -2.742e-05`, giving a relative residual of $|{-2.742\times 10^{-5}}| / 1.448\times 10^{11} = 1.89\times 10^{-16}$ (FP64 machine epsilon).
- For `07_nonuniform_cols_1e8`, relative residual is $|{-1.114\times 10^{-9}}| / 1.368\times 10^{6} = 8.14\times 10^{-16}$.
- For `05_tiny_B_1e10`, the candidate violation `-1.319e-21` is already below numerical tolerance (`1e-12`), requiring no unstable amplification.
- For `04_zero_B`, M5 rejects the step with `FAIL_RANK_DEFICIENT` and rolls back atomically.

## 3. Verdict
**PASS** — Direct-SVD M5 eliminates $B^T B$ condition-number squaring and passes all 8 rank/scale/conditioning regimes with machine-precision relative residuals and safe rollback on degenerate $B_{\text{new}} = 0$.
