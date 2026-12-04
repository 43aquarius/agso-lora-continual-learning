# Phase 2.3.11 — M5 Scale-Invariant Per-Anchor Postcheck Audit

**Execution Kernel**: `merivirrat/agso-lora-phase2311-m5-closure` (v3, CPU-only, `enable_gpu: false`)  
**Evidence Artifacts**:
- `temp_review_phase2/phase2311/output/task1_scale_invariance.csv`
- `temp_review_phase2/phase2311/output/task1_degenerate_boundaries.csv`
- `temp_review_phase2/phase2311/output/task1_rank8_regimes.csv`

## 1. Root Cause of Phase 2.3.10's `tiny_B_1e10` Scale Bug
In Phase 2.3.10, M5 used an unscaled trigger (`min_c >= -1e-12`) and a postcheck tolerance with a hardcoded `1.0` floor (`postcheck_tol * max(cand_norm * h_max_scale, 1.0)`). When $B$ was scaled by `1e-10`, the inner product `c_abs = -1.319e-21` was masked by the `1.0` floor, causing M5 to skip correction and return `PASS_FEASIBLE` despite a large negative cosine violation.

## 2. Scale-Invariant Redesign (Pre-Check, Dual QP Normalization & Per-Anchor Postcheck)
1. **Per-Anchor Dimensionally Consistent Normalization**: For each historical anchor $H_s$ individually, compute:
   $$c_{\text{abs}, s} = \langle \Delta W, H_s \rangle_F, \quad c_{\text{scale}, s} = \|\Delta W\|_F \|H_s\|_F, \quad c_{\text{norm}, s} = \frac{c_{\text{abs}, s}}{c_{\text{scale}, s}}.$$
2. **Explicit Zero / Underflow / Cancellation Separation (No `1.0` Floor)**:
   - Exact zero is detected via `max(abs(·)) == 0.0` (immune to norm-squaring underflow): yields `PASS_TRIVIAL_ZERO`, `PASS_ZERO_ANCHOR`, or `PASS_ZERO_UPDATE`.
   - Non-zero subnormal / underflow (`max_abs > 0` while `norm <= 1e-300` or `c_scale <= 1e-300`): returns `FAIL_NUMERICAL_UNDECIDABLE` + atomic rollback.
   - Catastrophic cancellation in $\Delta W = W_{\text{new}} - W_{\text{old}}$: define $\kappa_{\text{cancel}} = (\|W_{\text{old}}\|_F + \|W_{\text{new}}\|_F) / \|\Delta W\|_F$. If $\kappa_{\text{cancel}} \cdot \varepsilon_{\text{fp64}} > 10^{-6}$, the sign of $c_{\text{abs}, s}$ is numerically undecidable $\rightarrow$ returns `FAIL_NUMERICAL_UNDECIDABLE` + atomic rollback (never auto-PASS).
   - Regular scale: FP64-grounded relative tolerance $\text{tol\_rel}_s = \operatorname{clip}(64 \cdot \varepsilon_{\text{fp64}} \sqrt{d_{\text{out}} d_{\text{in}}} \cdot \kappa_{\text{cancel}}, 10^{-12}, 10^{-9})$ and $\text{tol\_abs}_s = \text{tol\_rel}_s \cdot c_{\text{scale}, s}$. Anchor $s$ passes iff $c_{\text{norm}, s} \ge -\text{tol\_rel}_s$.
3. **Scale-Normalized Dual QP**: Normalize each representable projection $\hat{Z}_s = Z_s / \|Z_s\|_F$ and $\hat{b}_s = -c_{\text{abs}, s} / (\|Z_s\|_F \|\Delta W_{\text{cand}}\|_F)$ so $\hat{K}$ has unit diagonal and $\hat{b} = O(1)$ across arbitrary scales.

## 3. Seven-Scale Invariance Test (`1e-12` to `1e+12`, 7/7 PASS)
Scaling $B \to \alpha B$ and $H_s \to \alpha H_s$ spans **48 orders of magnitude** in $c_{\text{abs}}$ (`-2.029e-25` to `-2.029e+23`):

| Scale $\alpha$ | Status | Activated | `min_c_abs_before` | `min_c_norm_before` | `min_c_abs_after` | `min_c_norm_after` | `postcheck_tol_rel` | `corr_to_cand_ratio` | `ratio_diff_vs_1x` | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `1e+00` | `PASS_FEASIBLE` | `True` | `-2.029e-01` | `-0.771394` | `-4.337e-18` | `-3.874e-17` | `9.423e-12` | `0.772485272876` | `0.00e+00` | **PASS** |
| `1e-12` | `PASS_FEASIBLE` | `True` | `-2.029e-25` | `-0.771394` | `-3.587e-41` | `-2.148e-16` | `9.423e-12` | `0.772485272876` | `2.22e-16` | **PASS** |
| `1e-10` | `PASS_FEASIBLE` | `True` | `-2.029e-21` | `-0.771394` | `-1.011e-36` | `-6.930e-16` | `9.423e-12` | `0.772485272876` | `5.55e-16` | **PASS** |
| `1e-06` | `PASS_FEASIBLE` | `True` | `-2.029e-13` | `-0.771394` | `-1.120e-28` | `-6.707e-16` | `9.423e-12` | `0.772485272876` | `3.33e-16` | **PASS** |
| `1e+06` | `PASS_FEASIBLE` | `True` | `-2.029e+11` | `-0.771394` | `-1.173e-04` | `-7.496e-16` | `9.423e-12` | `0.772485272876` | `5.55e-16` | **PASS** |
| `1e+10` | `PASS_FEASIBLE` | `True` | `-2.029e+19` | `-0.771394` | `-1.088e+03` | `-9.719e-17` | `9.423e-12` | `0.772485272876` | `1.11e-16` | **PASS** |
| `1e+12` | `PASS_FEASIBLE` | `True` | `-2.029e+23` | `-0.771394` | `+7.655e+07` | `+6.837e-16` | `9.423e-12` | `0.772485272876` | `5.55e-16` | **PASS** |

Zero PASS/FAIL flips across all 7 scales; `corr_to_cand_ratio` agrees to `5.55e-16`.

## 4. Degenerate / Near-Zero / Cancellation Boundary Audit

| Case | Expected | Actual | Anchor-0 Postcheck Status | Rollback | Notes |
|---|---|---|---|---|---|
| `zero_update` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `PASS_ZERO_UPDATE` | `False` | Exact zero $\Delta W$ |
| `zero_anchor` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `PASS_ZERO_ANCHOR` | `False` | Exact zero $H_s$ |
| `both_zero` | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `PASS_TRIVIAL_ZERO` | `False` | Both exact zero |
| `subnormal_anchor_1e310` | `FAIL_NUMERICAL_UNDECIDABLE` | `FAIL_NUMERICAL_UNDECIDABLE` | `FAIL_NUMERICAL_UNDECIDABLE` | `True` | Caught norm-squaring underflow via `max_abs > 0` |
| `catastrophic_cancellation_1e12` | `FAIL_NUMERICAL_UNDECIDABLE` | `FAIL_NUMERICAL_UNDECIDABLE` | `FAIL_NUMERICAL_UNDECIDABLE` | `True` | Caught $\kappa_{\text{cancel}} \varepsilon_{\text{fp64}} > 10^{-6}$ |
| `exact_opposite_zero_output` | *(test fixture note)* | `PASS_FEASIBLE` | `PASS_FEASIBLE` | `False` | Because $B_{\text{new}} \ne B_{\text{old}}$, $-\Delta W_{\text{base}}$ was not strictly inside $\operatorname{col}(B_{\text{new}})$, so $\Delta W_{\text{final}} \ne 0$ and M5 legitimately satisfied $c_{\text{norm}} \ge 0$ (0 silent violation). |

## 5. Eight $B$ Rank & Conditioning Regimes (Honest Exposure of $\kappa(B) \ge 10^6$ FP64 Floor)

| Regime | Rank($B$) | Actual Status | Activated | `c_norm_before` | `c_norm_after` | `tol_rel` | Rollback | Assessment |
|---|---:|---|---|---:|---:|---:|---|---|
| `01_full_rank` | `8` | `PASS_FEASIBLE` | `True` | `-0.855780` | `+9.637e-16` | `8.57e-12` | `False` | **PASS** |
| `02_near_rank_def_1e11` | `8` | `PASS_FEASIBLE` | `True` | `-0.856333` | `+1.302e-06` | `8.56e-12` | `False` | **PASS** |
| `03_exact_rank4` | `4` | `PASS_FEASIBLE` | `True` | `-0.837298` | `0.000e+00` | `8.10e-12` | `False` | **PASS** |
| `04_zero_B` | `0` | `FAIL_RANK_DEFICIENT` | `False` | `-1.000000` | `-1.000e+00` | `1.00e-12` | `True` | **PASS (safe rollback)** |
| `05_tiny_B_1e10` | `8` | **`PASS_FEASIBLE`** | **`True`** | `-0.852237` | **`+3.353e-16`** | `9.39e-12` | `False` | **PASS (2.3.10 bug fixed!)** |
| `06_huge_B_1e6` | `8` | `PASS_FEASIBLE` | `True` | `-0.857735` | `+9.737e-16` | `9.39e-12` | `False` | **PASS** |
| `07_nonuniform_cols_1e8` | `8` | `FAIL_POSTCHECK` | `False` | `-0.848596` | `-4.340e-10` | `1.04e-11` | **`True`** | **Safe fail-closed rollback** |
| `08_high_cond_1e6` | `8` | `FAIL_POSTCHECK` | `False` | `-0.845853` | `-1.261e-11` | `6.07e-12` | **`True`** | **Safe fail-closed rollback** |

**Honest Interpretation of `07_nonuniform_cols_1e8` and `08_high_cond_1e6`**:
When $\kappa(B_{\text{new}}) \ge 10^6$, multiplying $B_{\text{new}} (A_{\text{new}} + \delta A)$ where $\delta A$ divides by $s_{\min} = 10^{-6} s_{\max}$ (or $10^{-8} s_{\max}$) produces irreducible FP64 matrix-multiply rounding residuals of `1.26e-11` (at $\kappa=10^6$) and `4.34e-10` (at $\kappa=10^8$). Because our strict postcheck refuses to silently loosen `tol_rel`, M5 **fails closed** (`FAIL_POSTCHECK` + atomic rollback) rather than allowing an unverified step — **0 silent violations**.

## 6. Verdict
**PASS** — Scale invariance holds across 48 orders of magnitude (`1e-12` to `1e+12`), `tiny_B_1e10` now activates and solves to `+3.35e-16`, underflow/cancellation fail closed, and extreme $\kappa(B) \ge 10^6$ rounding residuals safely trigger rollback instead of silent violation.
