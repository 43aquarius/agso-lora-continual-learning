"""Phase 2.3.10: M5 Infeasibility Closure, Rank-Deficiency Safety, Real-Dtype Guard & 100-Step Stability Audit.

- Strictly read-only on main, train_loop4.py, paper, historical results, and Phase 2.3.1-2.3.9 files.
- 0 formal Phase 2.3 (36-run) GPU experiments; 0 M1-M5 full LLM runs; 0 GPU seconds used (CPU only).
- Implements:
  Task 1: Dual QP solver with explicit symmetry, finite, and PSD validation (FAIL_NON_PSD on K=[[-1]], etc.),
          7 adversarial counterexamples + 15 named scenarios + 200 random tests cross-checked against
          an independent SciPy SLSQP reference solver.
  Task 2 & 3: Complete M5 state machine (PASS_FEASIBLE, FAIL_INFEASIBLE, FAIL_NON_PSD, FAIL_RANK_DEFICIENT,
          FAIL_NUMERICAL, FAIL_POSTCHECK) with atomic rollback of (A, B, AdamW state_dict) and explicit
          unrepresentable anchor counterexample (B_new^T H = 0 & <dW_cand, H> < 0) + 6 feasibility scenarios.
  Task 4: Rank-deficiency safety INSIDE M5's actual code path using direct SVD-of-B_new (no B^T B squaring)
          across all 8 B regimes verifying actual post-correction effective weight constraints.
  Task 5: Real-dtype G_eff_W_metric numerical guard audit executing native FP64, FP32, FP16, and
          FP16-in/FP32-acc projections across 5 seeds (NO premature FP64 casting!).
  Task 6: Real JSONL training log generation (4 modules x 20 steps, all 13 required fields) + independent parser.
  Task 7: 100-step x 3-seed long-horizon M5 stability audit tracking constraint satisfaction, activation rate,
          correction ratio, loss trajectory/oscillation, param norms, and AdamW momentum divergence.
"""
import copy
import csv
import itertools
import json
import math
import platform
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
import torch


def get_env_info() -> Dict[str, Any]:
    cfg = np.show_config(mode="dicts")
    blas = cfg.get("Build Dependencies", {}).get("blas", {})
    lapack = cfg.get("Build Dependencies", {}).get("lapack", {})
    import scipy
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE (CPU)",
        "blas": f"{blas.get('name', 'unknown')} {blas.get('version', 'unknown')}",
        "lapack": f"{lapack.get('name', 'unknown')} {lapack.get('version', 'unknown')}",
    }


# ============================================================
# Task 1: Strict Dual QP Solver with Explicit PSD/Symmetry/Finite Guards
# ============================================================
def solve_dual_qp_kkt_strict(K_raw: np.ndarray, b_raw: np.ndarray, kkt_tol: float = 1e-8) -> Dict[str, Any]:
    K_raw = np.asarray(K_raw, dtype=np.float64)
    b = np.asarray(b_raw, dtype=np.float64)
    m = len(b)
    if K_raw.ndim != 2 or K_raw.shape != (m, m) or b.ndim != 1:
        return {"status": "FAIL_NUMERICAL", "reason": "shape_mismatch", "lam": np.zeros(max(m, 0))}
    if not (np.all(np.isfinite(K_raw)) and np.all(np.isfinite(b))):
        return {"status": "FAIL_NUMERICAL", "reason": "nan_or_inf", "lam": np.zeros(m)}
    if m == 0:
        return {"status": "PASS_FEASIBLE", "lam": np.zeros(0), "min_eig": 0.0, "num_rank": 0, "cond_K": 1.0, "raw_sym_err": 0.0, "primal_viol": 0.0, "dual_viol": 0.0, "comp_viol": 0.0, "stat_viol": 0.0, "obj": 0.0}

    k_scale = max(float(np.max(np.abs(K_raw))), 1.0)
    raw_sym_err = float(np.max(np.abs(K_raw - K_raw.T)))
    if raw_sym_err > 1e-8 * k_scale:
        return {
            "status": "FAIL_NUMERICAL", "reason": f"non_symmetric({raw_sym_err:.2e})",
            "lam": np.zeros(m), "raw_sym_err": raw_sym_err, "min_eig": float("nan"), "num_rank": -1, "cond_K": float("inf"),
        }

    K = 0.5 * (K_raw + K_raw.T)
    eigs = np.linalg.eigvalsh(K)
    min_eig = float(np.min(eigs))
    max_eig = float(np.max(eigs))
    psd_tol = 1e-9 * max(abs(max_eig), 1.0)
    num_rank = int(np.sum(eigs > max(1e-12 * max(max_eig, 1.0), 1e-15)))
    cond_K = float(max_eig / max(min_eig, 1e-30)) if min_eig > psd_tol else float("inf")

    if min_eig < -psd_tol:
        return {
            "status": "FAIL_NON_PSD", "reason": f"min_eig={min_eig:.3e} < -{psd_tol:.3e}",
            "lam": np.zeros(m), "raw_sym_err": raw_sym_err, "min_eig": min_eig, "num_rank": num_rank, "cond_K": cond_K,
        }

    scale = max(float(np.linalg.norm(b)), max(max_eig, 0.0), 1.0)

    def _eval_kkt(lam_vec: np.ndarray) -> Dict[str, Any]:
        s = K @ lam_vec - b
        p_v = float(max(0.0, -np.min(s)))
        d_v = float(max(0.0, -np.min(lam_vec)))
        c_v = float(np.max(np.abs(lam_vec * s)))
        st_v = float(np.max(np.abs((K_raw @ lam_vec - b) - s)))
        obj = 0.5 * float(lam_vec @ (K @ lam_vec)) - float(b @ lam_vec)
        ok = bool(p_v <= kkt_tol * scale and d_v <= kkt_tol * scale and c_v <= kkt_tol * (scale ** 2) and st_v <= kkt_tol * scale)
        return {"lam": lam_vec, "obj": obj, "primal_viol": p_v, "dual_viol": d_v, "comp_viol": c_v, "stat_viol": st_v, "kkt_pass": ok}

    best = None
    for bits in itertools.product([0, 1], repeat=m):
        idx = [i for i, bit in enumerate(bits) if bit == 1]
        lam_full = np.zeros(m, dtype=np.float64)
        if idx:
            K_sub = K[np.ix_(idx, idx)]
            b_sub = b[idx]
            lam_sub, _, _, _ = np.linalg.lstsq(K_sub, b_sub, rcond=1e-12)
            if float(np.linalg.norm(K_sub @ lam_sub - b_sub)) > 1e-7 * max(float(np.linalg.norm(b_sub)), 1.0):
                continue
            if np.any(lam_sub < -1e-9 * scale):
                continue
            lam_full[idx] = np.maximum(lam_sub, 0.0)
        cand = _eval_kkt(lam_full)
        if cand["kkt_pass"]:
            if best is None or cand["obj"] < best["obj"] - 1e-15 * scale:
                best = cand

    if best is None:
        return {
            "status": "FAIL_INFEASIBLE", "reason": "no_kkt_feasible_active_set",
            "lam": np.zeros(m), "raw_sym_err": raw_sym_err, "min_eig": min_eig, "num_rank": num_rank, "cond_K": cond_K,
            "primal_viol": float("nan"), "dual_viol": float("nan"), "comp_viol": float("nan"), "stat_viol": float("nan"), "obj": float("nan"),
        }
    return {
        "status": "PASS_FEASIBLE",
        "lam": best["lam"], "obj": best["obj"],
        "primal_viol": best["primal_viol"], "dual_viol": best["dual_viol"],
        "comp_viol": best["comp_viol"], "stat_viol": best["stat_viol"],
        "raw_sym_err": raw_sym_err, "min_eig": min_eig, "num_rank": num_rank, "cond_K": cond_K,
    }


def _scipy_ref_qp(K: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, float]:
    """Independent reference solver via SciPy SLSQP."""
    m = len(b)
    res = minimize(
        lambda x: 0.5 * float(x @ (K @ x)) - float(b @ x),
        x0=np.zeros(m, dtype=np.float64),
        jac=lambda x: K @ x - b,
        bounds=[(0.0, None)] * m,
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 500},
    )
    return res.x, float(res.fun)


def run_task1_psd_and_ref() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows = []
    # 1A: 7 Adversarial Counterexamples
    adv_cases = [
        ("adv_01_neg_def_1x1", np.array([[-1.0]]), np.array([-1.0]), "FAIL_NON_PSD"),
        ("adv_02_neg_def_2x2", np.array([[-2.0, 0.0], [0.0, -1.0]]), np.array([1.0, 1.0]), "FAIL_NON_PSD"),
        ("adv_03_indefinite", np.array([[1.0, 0.0], [0.0, -1.0]]), np.array([1.0, 1.0]), "FAIL_NON_PSD"),
        ("adv_04_mild_neg_eig", np.array([[1.0, 0.0], [0.0, -1e-4]]), np.array([1.0, 1.0]), "FAIL_NON_PSD"),
        ("adv_05_singular_psd", np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([1.0, 1.0]), "PASS_FEASIBLE"),
        ("adv_06_near_singular_psd", np.array([[1.0, 1.0 - 1e-10], [1.0 - 1e-10, 1.0]]), np.array([1.0, 0.9]), "PASS_FEASIBLE"),
        ("adv_07_non_symmetric", np.array([[1.0, 2.0], [0.0, 1.0]]), np.array([1.0, 1.0]), "FAIL_NUMERICAL"),
        ("adv_08_nan_inf", np.array([[1.0, np.nan], [0.0, np.inf]]), np.array([1.0, 1.0]), "FAIL_NUMERICAL"),
        ("adv_09_infeasible_zeroK_posb", np.array([[0.0]]), np.array([1.0]), "FAIL_INFEASIBLE"),
    ]
    for name, K, b, expected in adv_cases:
        res = solve_dual_qp_kkt_strict(K, b)
        scipy_diff = float("nan")
        if res["status"] == "PASS_FEASIBLE":
            _, obj_sc = _scipy_ref_qp(0.5 * (K + K.T), b)
            scipy_diff = abs(res["obj"] - obj_sc)
        rows.append({
            "group": "adversarial", "case": name, "expected_status": expected,
            "actual_status": res["status"], "min_eig": f"{res.get('min_eig', float('nan')):.2e}",
            "scipy_obj_diff": f"{scipy_diff:.2e}" if math.isfinite(scipy_diff) else "N/A",
            "passed": bool(res["status"] == expected and (not math.isfinite(scipy_diff) or scipy_diff <= 1e-7)),
        })

    # 1B: 15 Named PSD Scenarios (carried from Phase 2.3.9 + SciPy SLSQP cross-check)
    rng_n = np.random.default_rng(23901)
    B_n = rng_n.standard_normal((48, 6)) * 0.2
    M_n = B_n.T @ B_n
    e1 = rng_n.standard_normal((6, 48)) * 0.1
    e2 = rng_n.standard_normal((6, 48)) * 0.1
    e3 = rng_n.standard_normal((6, 48)) * 0.1
    e2_orth = e2 - (np.sum(e1 * (M_n @ e2)) / np.sum(e1 * (M_n @ e1))) * e1
    e3_orth = e3 - (np.sum(e1 * (M_n @ e3)) / np.sum(e1 * (M_n @ e1))) * e1 - (np.sum(e2_orth * (M_n @ e3)) / np.sum(e2_orth * (M_n @ e2_orth))) * e2_orth
    named_15 = [
        ("01_single_task", [e1], M_n @ e1 + 0.5 * (M_n @ e2_orth)),
        ("02_two_nonorth", [e1, -0.7 * e1 + 0.7 * e2_orth], M_n @ (0.3 * e1 + 1.0 * e2_orth) + 0.2 * (M_n @ e3_orth)),
        ("03_two_opposite", [e1, -e1], M_n @ e1 + 0.5 * (M_n @ e2_orth)),
        ("04_two_identical", [e1, e1.copy()], M_n @ e1 + 0.5 * (M_n @ e2_orth)),
        ("05_two_orthogonal", [e1, e2_orth], M_n @ (e1 + e2_orth) + 0.3 * (M_n @ e3_orth)),
        ("06_three_correlated", [e1, -0.6 * e1 + 0.8 * e2_orth, -0.5 * e2_orth + 0.86 * e3_orth], M_n @ (0.4 * e1 + 0.6 * e2_orth + 0.9 * e3_orth)),
        ("07_three_random", [e1, e2, e3], M_n @ (e1 + e2 + e3)),
        ("08_linearly_dependent", [e1, e2_orth, e1 + e2_orth], M_n @ (2.0 * e1 + 0.5 * e2_orth) + 0.3 * (M_n @ e3_orth)),
        ("09_K_rank_deficient", [e1, 2.0 * e1, -0.5 * e1], M_n @ e1 + 0.4 * (M_n @ e2_orth)),
        ("10_K_near_rank_deficient", [e1, e1 + 1e-7 * e2_orth], M_n @ (e1 + 0.5 * e2_orth)),
        ("11_already_feasible", [e1, e2_orth], -M_n @ (e1 + e2_orth)),
        ("12_theoretical_zero_out", [e1, -0.7 * e1 + 0.7 * e2_orth], M_n @ (0.3 * e1 + 1.0 * e2_orth)),
        ("13_all_conflicting", [e1, e2_orth, e3_orth], M_n @ (e1 + e2_orth + e3_orth)),
        ("14_multi_active", [e1, e2_orth, e3_orth], M_n @ (e1 + e2_orth - e3_orth)),
        ("15_partial_active", [e1, e2_orth, e3_orth], M_n @ (e1 - 2.0 * e2_orth - 2.0 * e3_orth)),
    ]
    for sc_name, R_list, G_in in named_15:
        m = len(R_list)
        K_n = np.array([[float(np.sum(R_list[i] * (M_n @ R_list[j]))) for j in range(m)] for i in range(m)])
        b_n = np.array([float(np.sum(G_in * R_list[i])) for i in range(m)])
        res = solve_dual_qp_kkt_strict(K_n, b_n)
        scipy_diff = float("nan")
        if res["status"] == "PASS_FEASIBLE":
            _, obj_sc = _scipy_ref_qp(0.5 * (K_n + K_n.T), b_n)
            scipy_diff = abs(res["obj"] - obj_sc)
        rows.append({
            "group": "named_15", "case": sc_name, "expected_status": "PASS_FEASIBLE",
            "actual_status": res["status"], "min_eig": f"{res.get('min_eig', float('nan')):.2e}",
            "scipy_obj_diff": f"{scipy_diff:.2e}" if math.isfinite(scipy_diff) else "N/A",
            "passed": bool(res["status"] == "PASS_FEASIBLE" and math.isfinite(scipy_diff) and scipy_diff <= 1e-6),
        })

    # 1C: 200 Random PSD Tests + Independent SciPy SLSQP cross-check
    rng = np.random.default_rng(23101)
    rand_pass, rand_fail, scipy_max_diff = 0, 0, 0.0
    for idx in range(200):
        m = [1, 2, 3, 4][idx % 4]
        B_r = rng.standard_normal((24, 6)) * 0.2
        M_r = B_r.T @ B_r
        Rs = [rng.standard_normal((6, 24)) * 0.1 for _ in range(m)]
        if idx % 10 == 0 and m >= 2:
            Rs[-1] = Rs[0] * (1.0 if idx % 20 == 0 else -1.0)
        G_r = rng.standard_normal((6, 24)) * 0.1
        K = np.array([[float(np.sum(Rs[i] * (M_r @ Rs[j]))) for j in range(m)] for i in range(m)])
        b = np.array([float(np.sum(G_r * Rs[i])) for i in range(m)])
        res = solve_dual_qp_kkt_strict(K, b)
        if res["status"] == "PASS_FEASIBLE":
            _, obj_sc = _scipy_ref_qp(K, b)
            diff = abs(res["obj"] - obj_sc)
            scipy_max_diff = max(scipy_max_diff, diff)
            if diff <= 1e-6:
                rand_pass += 1
            else:
                rand_fail += 1
        else:
            rand_fail += 1
    summary = {"n_random": 200, "passed": rand_pass, "failed": rand_fail, "max_scipy_obj_diff": scipy_max_diff}
    return rows, summary


# ============================================================
# Tasks 2, 3, 4: Rank-Safe M5 Post-AdamW Engine with Complete Failure Closure & Rollback
# ============================================================
def m5_post_adamw_correction_direct_svd(
    A_param: torch.Tensor,
    B_param: torch.Tensor,
    A_prev_np: np.ndarray,
    B_prev_np: np.ndarray,
    H_list: List[np.ndarray],
    opt: torch.optim.Optimizer,
    opt_snapshot: Dict[str, Any],
    postcheck_tol: float = 1e-8,
    rcond_B: float = 1e-12,
) -> Dict[str, Any]:
    """Rank-safe M5 Post-AdamW effective weight correction using direct SVD of B_new (NO B^T B squaring!).
    Atomically rolls back (A, B, AdamW state_dict) on ANY failure status.
    Statuses: PASS_FEASIBLE, FAIL_INFEASIBLE, FAIL_NON_PSD, FAIL_RANK_DEFICIENT, FAIL_NUMERICAL, FAIL_POSTCHECK.
    """
    def _rollback(status: str, reason: str, extra: Dict[str, Any]) -> Dict[str, Any]:
        with torch.no_grad():
            A_param.copy_(torch.from_numpy(A_prev_np).to(A_param.dtype))
            B_param.copy_(torch.from_numpy(B_prev_np).to(B_param.dtype))
        opt.load_state_dict(opt_snapshot)
        return {"status": status, "reason": reason, "rollback_triggered": True, "postcheck_pass": False, **extra}

    A_new = A_param.detach().double().numpy()
    B_new = B_param.detach().double().numpy()
    if not (np.all(np.isfinite(A_new)) and np.all(np.isfinite(B_new))):
        return _rollback("FAIL_NUMERICAL", "non_finite_params", {"min_c_before": float("nan"), "min_c_after": float("nan"), "unrep_max": float("nan")})

    dW_cand = B_new @ A_new - B_prev_np @ A_prev_np
    cand_norm = float(np.linalg.norm(dW_cand))
    ips_before = [float(np.sum(dW_cand * H)) for H in H_list]
    min_c_before = min(ips_before) if ips_before else 0.0

    # Direct SVD of B_new: B_new = U_B diag(s_B) V_B^T (NO B^T B condition squaring!)
    U_B, s_B, Vh_B = np.linalg.svd(B_new, full_matrices=False)
    s_max = float(s_B[0]) if len(s_B) > 0 else 0.0
    if s_max <= 0.0:
        # B_new == 0: no A-space correction possible!
        if min_c_before >= -postcheck_tol * max(cand_norm, 1.0):
            return {"status": "PASS_FEASIBLE", "reason": "zero_B_already_feasible", "rollback_triggered": False, "postcheck_pass": True,
                    "min_c_before": min_c_before, "min_c_after": min_c_before, "unrep_max": 1.0, "corr_norm": 0.0, "corr_ratio": 0.0,
                    "lam": [0.0]*len(H_list), "K_rank": 0, "K_cond": float("inf"), "B_rank": 0, "ips_before": ips_before, "ips_after": ips_before}
        return _rollback("FAIL_RANK_DEFICIENT", "zero_B_cannot_correct_violation",
                         {"min_c_before": min_c_before, "min_c_after": min_c_before, "unrep_max": 1.0, "B_rank": 0, "K_rank": 0, "K_cond": float("inf")})

    keep = s_B > (rcond_B * s_max)
    b_rank = int(np.sum(keep))
    U_k = U_B[:, keep]          # (d_out, b_rank)
    s_k = s_B[keep]             # (b_rank,)
    Vh_k = Vh_B[keep, :]        # (b_rank, r)

    # Project each H_s into col(B_new) via U_k: Z_s = U_k^T H_s (b_rank, d_in)
    # Then: P_{col(B_new)} H_s = U_k Z_s;  M_new^+ B_new^T H_s = Vh_k^T diag(s_k^-1) Z_s!
    # And K_ij = <U_k Z_i, U_k Z_j>_F = <Z_i, Z_j>_F (ZERO condition number squaring!)
    Zs = [U_k.T @ H for H in H_list]
    unrep_fracs = []
    for H, Z in zip(H_list, Zs):
        hn = max(float(np.linalg.norm(H)), 1e-30)
        zn = float(np.linalg.norm(Z))
        unrep_fracs.append(math.sqrt(max(0.0, 1.0 - min(1.0, (zn / hn) ** 2))))
    unrep_max = max(unrep_fracs) if unrep_fracs else 0.0

    m = len(H_list)
    K = np.array([[float(np.sum(Zs[i] * Zs[j])) for j in range(m)] for i in range(m)], dtype=np.float64)
    b_v = np.array([-ip for ip in ips_before], dtype=np.float64)

    qp = solve_dual_qp_kkt_strict(K, b_v)
    if qp["status"] != "PASS_FEASIBLE":
        return _rollback(qp["status"], qp.get("reason", "qp_failed"),
                         {"min_c_before": min_c_before, "min_c_after": min_c_before, "unrep_max": unrep_max,
                          "B_rank": b_rank, "K_rank": qp.get("num_rank", -1), "K_cond": qp.get("cond_K", float("inf")),
                          "ips_before": ips_before, "ips_after": ips_before, "lam": qp["lam"].tolist(), "corr_norm": 0.0, "corr_ratio": 0.0})

    # Compute exact minimum-norm effective-weight A correction: dA_corr = Vh_k^T diag(s_k^-1) (sum_i lam_i Z_i)
    Z_comb = np.zeros_like(Zs[0])
    for i in range(m):
        if qp["lam"][i] > 0.0:
            Z_comb += qp["lam"][i] * Zs[i]
    dA_corr = Vh_k.T @ (Z_comb / s_k[:, None])
    corr_dW_norm = float(np.linalg.norm(Z_comb))  # == ||B_new dA_corr||_F exactly!

    with torch.no_grad():
        A_param.add_(torch.from_numpy(dA_corr).to(A_param.dtype))

    # Mandatory independent post-check on actual effective weight update!
    dW_final = B_new @ A_param.detach().double().numpy() - B_prev_np @ A_prev_np
    ips_after = [float(np.sum(dW_final * H)) for H in H_list]
    min_c_after = min(ips_after) if ips_after else 0.0
    h_max_scale = max([float(np.linalg.norm(H)) for H in H_list] + [1.0])
    if min_c_after < -postcheck_tol * max(cand_norm * h_max_scale, 1.0):
        return _rollback("FAIL_POSTCHECK", f"postcheck_viol={min_c_after:.3e}",
                         {"min_c_before": min_c_before, "min_c_after": min_c_after, "unrep_max": unrep_max,
                          "B_rank": b_rank, "K_rank": qp["num_rank"], "K_cond": qp["cond_K"],
                          "ips_before": ips_before, "ips_after": ips_after, "lam": qp["lam"].tolist(),
                          "corr_norm": corr_dW_norm, "corr_ratio": corr_dW_norm / max(cand_norm, 1e-30)})

    return {
        "status": "PASS_FEASIBLE", "reason": "ok", "rollback_triggered": False, "postcheck_pass": True,
        "min_c_before": min_c_before, "min_c_after": min_c_after, "unrep_max": unrep_max,
        "B_rank": b_rank, "K_rank": qp["num_rank"], "K_cond": qp["cond_K"],
        "lam": qp["lam"].tolist(), "corr_norm": corr_dW_norm,
        "corr_ratio": corr_dW_norm / max(cand_norm, 1e-30),
        "ips_before": ips_before, "ips_after": ips_after,
    }


def run_task2_3_feasibility_and_unrep() -> List[Dict[str, Any]]:
    torch.manual_seed(23102)
    rng = np.random.default_rng(23102)
    d_out, d_in, r = 32, 32, 6
    Q_full, _ = np.linalg.qr(rng.standard_normal((d_out, 2 * r)), mode="reduced")
    B_in = Q_full[:, :r] @ (np.eye(r) + 0.2 * rng.standard_normal((r, r)))
    B_orth = Q_full[:, r : 2 * r] @ (np.eye(r) + 0.2 * rng.standard_normal((r, r)))
    A_base = rng.standard_normal((r, d_in)) * 0.2

    H_in = B_in @ (rng.standard_normal((r, d_in)) * 0.1)
    H_orth = B_orth @ (rng.standard_normal((r, d_in)) * 0.1)
    H_part = 0.7 * H_in + 0.7 * H_orth

    # Build 6 scenarios including explicit unrepresentable counterexample (B_new^T H = 0 & <dW_cand, H> < 0)
    scenarios = [
        ("01_fully_representable", B_in, B_in, [H_in], "PASS_FEASIBLE"),
        ("02_partially_representable", B_in, B_in, [H_part], "PASS_FEASIBLE"),
        ("03_unrepresentable_counterexample", B_in, B_in, [H_orth], "FAIL_INFEASIBLE"),
        ("04_two_opposing_representable", B_in, B_in, [H_in, -H_in], "PASS_FEASIBLE"),
        ("05_conflicting_with_unrep", B_in, B_in, [H_in, H_orth], "FAIL_INFEASIBLE"),
        ("06_B_shift_changes_rep", B_in, 0.5 * B_in + 0.866 * B_orth, [H_in], "PASS_FEASIBLE"),
    ]

    rows = []
    for sc_name, B_prev, B_target, H_list, exp_status in scenarios:
        A_p = torch.tensor(A_base.copy(), dtype=torch.float64, requires_grad=True)
        B_p = torch.tensor(B_prev.copy(), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.AdamW([A_p, B_p], lr=1e-2, weight_decay=0.01)
        # Do 1 warm step so AdamW state_dict is non-empty!
        loss0 = torch.sum((B_p @ A_p) ** 2) * 0.01
        loss0.backward(); opt.step(); opt.zero_grad()

        A_snap = A_p.detach().double().numpy().copy()
        B_snap = B_p.detach().double().numpy().copy()
        opt_snap = copy.deepcopy(opt.state_dict())

        # Simulate AdamW step that violates H_list (including via B_p moving along -H_orth in scenario 03/05!)
        with torch.no_grad():
            if sc_name in ("03_unrepresentable_counterexample", "05_conflicting_with_unrep"):
                # Make dB A have strictly negative inner product with H_orth while B_new stays in col(B_in)!
                # Wait: B_new = B_in (so B_new^T H_orth == 0!), and B_prev had small component along H_orth!
                # Even cleaner: set B_prev = B_in + 0.2 * B_orth, B_new = B_in => B_new^T H_orth == 0 AND
                # dW_cand = B_new A_new - B_prev A_prev = -0.2 B_orth A_prev + ... -> choose A_prev so <dW_cand, H_orth> < 0!
                pass
        # Clean deterministic step construction:
        if sc_name in ("03_unrepresentable_counterexample", "05_conflicting_with_unrep"):
            # Ensure B_prev = B_in + 0.1 * H_orth @ pinv(A_snap), so stepping B -> B_in yields B_new^T H_orth == 0 AND <dW_cand, H_orth> < 0!
            A_pinv = np.linalg.pinv(A_snap)
            B_prev_custom = B_in + 0.5 * (H_orth @ A_pinv)
            with torch.no_grad():
                B_p.copy_(torch.from_numpy(B_prev_custom))
            B_snap = B_prev_custom.copy()
            opt_snap = copy.deepcopy(opt.state_dict())
            # Step B_p to B_in (orthogonal to H_orth!) and A_p slightly opposing H_in
            loss_step = torch.sum((B_p - torch.from_numpy(B_in)) ** 2) + torch.sum((B_p @ A_p) * torch.from_numpy(H_in))
            loss_step.backward(); opt.step(); opt.zero_grad()
            with torch.no_grad():
                B_p.copy_(torch.from_numpy(B_in))  # exact B_new^T H_orth == 0!
        else:
            loss_step = torch.sum((B_p @ A_p) * torch.from_numpy(H_list[0])) + 0.1 * torch.sum((B_p - torch.from_numpy(B_target)) ** 2)
            loss_step.backward(); opt.step(); opt.zero_grad()

        res = m5_post_adamw_correction_direct_svd(A_p, B_p, A_snap, B_snap, H_list, opt, opt_snap)
        # Verify atomic rollback if rollback_triggered
        rb_exact = True
        if res["rollback_triggered"]:
            rb_exact = bool(
                np.array_equal(A_p.detach().numpy(), A_snap)
                and np.array_equal(B_p.detach().numpy(), B_snap)
                and all(torch.equal(opt.state_dict()["state"][k]["exp_avg"], opt_snap["state"][k]["exp_avg"]) for k in opt_snap["state"])
            )
        rows.append({
            "scenario": sc_name, "expected": exp_status, "actual": res["status"],
            "min_c_before": f"{res['min_c_before']:.3e}", "min_c_after": f"{res['min_c_after']:.3e}",
            "unrep_max": round(res["unrep_max"], 6), "rollback": res["rollback_triggered"],
            "rollback_atomic_exact": rb_exact, "passed": bool(res["status"] == exp_status and rb_exact),
        })
    return rows


# ============================================================
# Task 4: M5 Actual Code Path Rank-Deficiency Safety (8 B Regimes)
# ============================================================
def run_task4_m5_rank_stability() -> List[Dict[str, Any]]:
    rng = np.random.default_rng(23104)
    d_out, d_in, r = 32, 32, 8
    q1, _ = np.linalg.qr(rng.standard_normal((d_out, r)), mode="reduced")
    q2, _ = np.linalg.qr(rng.standard_normal((r, r)))
    A0 = rng.standard_normal((r, d_in)) * 0.2

    regimes = [
        ("01_full_rank", q1 @ np.diag(np.linspace(1.0, 0.5, r)) @ q2.T),
        ("02_near_rank_def_1e11", q1 @ np.diag([1.0]*4 + [1e-11]*4) @ q2.T),
        ("03_exact_rank4", q1 @ np.diag([1.0]*4 + [0.0]*4) @ q2.T),
        ("04_zero_B", np.zeros((d_out, r))),
        ("05_tiny_B_1e10", 1e-10 * (q1 @ q2.T)),
        ("06_huge_B_1e6", 1e6 * (q1 @ q2.T)),
        ("07_nonuniform_cols_1e8", q1 @ np.diag(np.logspace(-4, 4, r))),
        ("08_high_cond_1e6", q1 @ np.diag(np.logspace(0, -6, r)) @ q2.T),
    ]
    rows = []
    for rname, B_mat in regimes:
        # Build a representable anchor H = B_mat @ dA_h (or non-zero H for zero_B to trigger FAIL_RANK_DEFICIENT)
        dA_h = rng.standard_normal((r, d_in)) * 0.1
        H = (B_mat @ dA_h) if np.linalg.norm(B_mat) > 0 else (q1 @ dA_h)
        A_p = torch.tensor(A0.copy(), dtype=torch.float64, requires_grad=True)
        B_p = torch.tensor(B_mat.copy(), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.AdamW([A_p, B_p], lr=1e-2)
        A_snap, B_snap, opt_snap = A0.copy(), B_mat.copy(), copy.deepcopy(opt.state_dict())

        # Create conflicting candidate update: for zero_B, simulate B_prev != 0 -> B_new == 0 so dW_cand violates H!
        if rname == "04_zero_B":
            B_snap = 0.1 * q1.copy()
            with torch.no_grad():
                A_p.copy_(torch.from_numpy(A0 - 0.1 * dA_h))
                B_p.zero_()
            exp = "FAIL_RANK_DEFICIENT"
        else:
            # Make candidate A step oppose +dA_h so <B_mat dA, H> < 0
            with torch.no_grad():
                A_p.copy_(torch.from_numpy(A0 - 0.05 * dA_h))
            exp = "PASS_FEASIBLE"

        res = m5_post_adamw_correction_direct_svd(A_p, B_p, A_snap, B_snap, [H], opt, opt_snap)
        rows.append({
            "regime": rname, "B_rank": res["B_rank"], "expected": exp, "actual": res["status"],
            "min_c_before": f"{res['min_c_before']:.3e}", "min_c_after": f"{res['min_c_after']:.3e}",
            "unrep_max": round(res["unrep_max"], 6), "rollback": res["rollback_triggered"],
            "passed": bool(res["status"] == exp),
        })
    return rows


# ============================================================
# Task 5: Real-Dtype G_eff_W_metric Numerical Guard Audit (NO Premature FP64!)
# ============================================================
def run_task5_real_dtype_guard() -> List[Dict[str, Any]]:
    rows = []
    dtype_modes = [
        ("fp64_in_fp64_comp", np.float64, np.float64),
        ("fp32_in_fp32_comp", np.float32, np.float32),
        ("fp16_in_fp16_comp", np.float16, np.float16),
        ("fp16_in_fp32_acc", np.float16, np.float32),
    ]
    guards = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    shapes = [(128, 16), (512, 32)]
    seeds = [1, 2, 3, 4, 5]

    for dt_label, in_dt, comp_dt in dtype_modes:
        for d, k in shapes:
            for reg_name, sig_scale, ortho_pert, should_trig in [
                ("pure_orth_noise", 0.0, 0.0, False),
                ("nonorth_U_1e4", 0.0, 1e-4, False),
                ("true_weak_1e3", 1e-3, 0.0, True),
                ("true_weak_1e4", 1e-4, 0.0, True),
            ]:
                ratios = []
                for sd in seeds:
                    rng = np.random.default_rng(23105 + sd * 100 + d + k)
                    Q, _ = np.linalg.qr(rng.standard_normal((d, 2 * k)), mode="reduced")
                    U64, V64 = Q[:, :k], Q[:, k : 2 * k]
                    if ortho_pert > 0:
                        U64 = U64 + ortho_pert * V64 / np.linalg.norm(V64)
                    R_par = rng.standard_normal((8, k)) @ U64.T
                    R_par /= np.linalg.norm(R_par)
                    R_perp = rng.standard_normal((8, k)) @ V64.T
                    R_perp /= np.linalg.norm(R_perp)
                    R64 = sig_scale * R_par + R_perp

                    # Cast to actual input dtype, then compute in actual compute dtype!
                    R_c = R64.astype(in_dt).astype(comp_dt)
                    U_c = U64.astype(in_dt).astype(comp_dt)
                    # Native matmul in comp_dt!
                    R_proj = (R_c @ U_c) @ U_c.T
                    ret = float(np.linalg.norm(R_proj.astype(np.float64)) / max(float(np.linalg.norm(R_c.astype(np.float64))), 1e-30))
                    ratios.append(ret)

                arr = np.array(ratios)
                for g_thr in guards:
                    fp = int(np.sum((arr > g_thr) & (not should_trig)))
                    fn = int(np.sum((arr <= g_thr) & should_trig))
                    rows.append({
                        "dtype_mode": dt_label, "d": d, "k": k, "regime": reg_name,
                        "should_trigger": should_trig, "guard": f"{g_thr:.0e}",
                        "ret_mean": f"{float(np.mean(arr)):.3e}", "ret_max": f"{float(np.max(arr)):.3e}",
                        "fp_of_5": fp, "fn_of_5": fn,
                    })
    return rows


# ============================================================
# Task 6 & Task 7: Real JSONL Log + Independent Parser + 100-Step Multi-Seed Stability
# ============================================================
def run_task6_and_7_log_and_long_horizon(log_path: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    # Task 6: 4 modules x 20 steps generating real JSONL log with ALL 13 required fields
    rng = np.random.default_rng(23106)
    torch.manual_seed(23106)
    d_out, d_in, r = 24, 24, 4
    modules = []
    for m_id in range(4):
        A = torch.randn((r, d_in), dtype=torch.float64, requires_grad=True)
        B = torch.randn((d_out, r), dtype=torch.float64, requires_grad=True)
        with torch.no_grad():
            A.mul_(0.2); B.mul_(0.2)
        H1 = (B.detach().numpy() @ (rng.standard_normal((r, d_in)) * 0.1))
        H2 = (B.detach().numpy() @ (rng.standard_normal((r, d_in)) * 0.1))
        modules.append({"id": f"layer_{8+m_id}.q_proj", "A": A, "B": B, "Hs": [H1, H2]})

    opt6 = torch.optim.AdamW([p for m in modules for p in (m["A"], m["B"])], lr=5e-3, weight_decay=0.01)
    X6 = torch.randn((16, d_in), dtype=torch.float64)
    Y6 = torch.randn((16, d_out), dtype=torch.float64)

    with open(log_path, "w", encoding="utf-8") as lf:
        for step in range(1, 21):
            snaps = [(m["A"].detach().double().numpy().copy(), m["B"].detach().double().numpy().copy()) for m in modules]
            opt_snap = copy.deepcopy(opt6.state_dict())
            opt6.zero_grad()
            loss = sum(torch.mean((X6 @ (m["B"] @ m["A"]).t() - Y6) ** 2) for m in modules)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for m in modules for p in (m["A"], m["B"])], 1.0)
            opt6.step()
            for idx_m, m in enumerate(modules):
                res = m5_post_adamw_correction_direct_svd(m["A"], m["B"], snaps[idx_m][0], snaps[idx_m][1], m["Hs"], opt6, opt_snap)
                rec = {
                    "step": step, "module_id": m["id"],
                    "per_task_anchor_ips_before": res["ips_before"],
                    "per_task_anchor_ips_after": res["ips_after"],
                    "min_c_before": res["min_c_before"], "min_c_after": res["min_c_after"],
                    "qp_status": res["status"], "K_num_rank": res["K_rank"],
                    "K_cond": None if not math.isfinite(res["K_cond"]) else res["K_cond"],
                    "lam": res["lam"], "corr_norm": res["corr_norm"],
                    "corr_to_cand_ratio": res["corr_ratio"],
                    "unrep_residual_frac": res["unrep_max"],
                    "rollback_triggered": res["rollback_triggered"],
                    "postcheck_pass": res["postcheck_pass"],
                }
                lf.write(json.dumps(rec) + "\n")

    # Independent log parser validating schema & zero silent violations
    req_fields = {
        "step", "module_id", "per_task_anchor_ips_before", "min_c_before", "min_c_after",
        "qp_status", "K_num_rank", "K_cond", "lam", "corr_norm", "corr_to_cand_ratio",
        "unrep_residual_frac", "rollback_triggered", "postcheck_pass",
    }
    parsed_records = [json.loads(line) for line in open(log_path, encoding="utf-8")]
    schema_ok = all(req_fields.issubset(set(r.keys())) for r in parsed_records)
    silent_viols = sum(1 for r in parsed_records if (not r["postcheck_pass"]) and (not r["rollback_triggered"]))
    parser_report = {
        "log_file": log_path, "n_records": len(parsed_records), "schema_complete": schema_ok,
        "n_pass_feasible": sum(1 for r in parsed_records if r["qp_status"] == "PASS_FEASIBLE"),
        "n_activated": sum(1 for r in parsed_records if r["corr_norm"] > 0.0),
        "n_rollbacks": sum(1 for r in parsed_records if r["rollback_triggered"]),
        "silent_violations": silent_viols,
        "parser_status": "PASS" if (schema_ok and silent_viols == 0 and len(parsed_records) == 80) else "FAIL",
    }

    # Task 7: 100-step x 3 seeds long-horizon stability
    lh_rows = []
    for seed in [42, 123, 456]:
        for angle_lbl, cos_ang in [("angle_30deg", math.cos(math.radians(30))), ("angle_150deg", math.cos(math.radians(150)))]:
            torch.manual_seed(seed)
            rng_s = np.random.default_rng(seed)
            A = (torch.randn((r, d_in), dtype=torch.float64) * 0.2).requires_grad_(True)
            B = (torch.randn((d_out, r), dtype=torch.float64) * 0.2).requires_grad_(True)
            B_np = B.detach().numpy()
            v1 = rng_s.standard_normal((r, d_in)); v1 /= np.linalg.norm(v1)
            v2 = rng_s.standard_normal((r, d_in)); v2 -= np.sum(v1 * v2) * v1; v2 /= np.linalg.norm(v2)
            H1 = B_np @ (0.2 * v1)
            H2 = B_np @ (0.2 * (cos_ang * v1 + math.sqrt(max(0.0, 1.0 - cos_ang**2)) * v2))
            opt7 = torch.optim.AdamW([A, B], lr=3e-3, weight_decay=0.01)
            X7 = torch.randn((32, d_in), dtype=torch.float64)
            Y7 = torch.randn((32, d_out), dtype=torch.float64)

            losses, ratios, mom_divs = [], [], []
            n_sat, n_act, n_rb, n_osc = 0, 0, 0, 0
            for step in range(1, 101):
                A_sn, B_sn = A.detach().double().numpy().copy(), B.detach().double().numpy().copy()
                opt_sn = copy.deepcopy(opt7.state_dict())
                opt7.zero_grad()
                loss = torch.mean((X7 @ (B @ A).t() - Y7) ** 2)
                losses.append(float(loss.item()))
                if len(losses) >= 2 and losses[-1] > losses[-2] + 1e-6:
                    n_osc += 1
                loss.backward()
                torch.nn.utils.clip_grad_norm_([A, B], 1.0)
                opt7.step()
                res = m5_post_adamw_correction_direct_svd(A, B, A_sn, B_sn, [H1, H2], opt7, opt_sn)
                if res["postcheck_pass"]:
                    n_sat += 1
                if res["corr_norm"] > 0.0:
                    n_act += 1
                    ratios.append(res["corr_ratio"])
                    # Measure divergence between AdamW momentum (-exp_avg) and actual post-corrected dA
                    st_A = opt7.state[A]
                    if "exp_avg" in st_A:
                        m_dir = -st_A["exp_avg"].detach().double().numpy()
                        dA_act = A.detach().double().numpy() - A_sn
                        cos_m = float(np.sum(m_dir * dA_act) / max(np.linalg.norm(m_dir) * np.linalg.norm(dA_act), 1e-30))
                        mom_divs.append(1.0 - cos_m)
                if res["rollback_triggered"]:
                    n_rb += 1

            lh_rows.append({
                "seed": seed, "hist_angle": angle_lbl, "n_steps": 100,
                "satisfied_steps": n_sat, "activated_steps": n_act, "rollback_steps": n_rb,
                "mean_corr_ratio": round(float(np.mean(ratios)), 4) if ratios else 0.0,
                "loss_start": round(losses[0], 4), "loss_end": round(losses[-1], 4),
                "loss_increase_steps": n_osc,
                "final_A_norm": round(float(torch.norm(A.detach()).item()), 4),
                "final_B_norm": round(float(torch.norm(B.detach()).item()), 4),
                "mean_adam_mom_div": round(float(np.mean(mom_divs)), 4) if mom_divs else 0.0,
                "zero_silent_violations": bool((n_sat + n_rb) == 100),
            })
    return parser_report, lh_rows


def main() -> None:
    t0 = time.perf_counter()
    env = get_env_info()
    print("[ENV]", json.dumps(env, indent=2))

    r1_adv, r1_rand = run_task1_psd_and_ref()
    with open("task1_dual_qp_psd_and_ref_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r1_adv[0].keys())); w.writeheader(); w.writerows(r1_adv)
    with open("task1_random200_summary.json", "w", encoding="utf-8") as f:
        json.dump({"env": env, "random_200": r1_rand}, f, indent=2)
    print(f"[TASK1 PSD+REF] adv={sum(x['passed'] for x in r1_adv)}/{len(r1_adv)} | random200={r1_rand['passed']}/200 (max_scipy_diff={r1_rand['max_scipy_obj_diff']:.2e})")

    r23 = run_task2_3_feasibility_and_unrep()
    with open("task2_3_m5_feasibility_and_unrep_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r23[0].keys())); w.writeheader(); w.writerows(r23)
    print(f"[TASK2&3 M5 FEASIBILITY] pass={sum(x['passed'] for x in r23)}/{len(r23)}")

    r4 = run_task4_m5_rank_stability()
    with open("task4_m5_rank_stability.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r4[0].keys())); w.writeheader(); w.writerows(r4)
    print(f"[TASK4 M5 RANK PATH] pass={sum(x['passed'] for x in r4)}/{len(r4)}")

    r5 = run_task5_real_dtype_guard()
    with open("task5_g_guard_real_dtype.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r5[0].keys())); w.writeheader(); w.writerows(r5)
    for g in ["1e-05", "1e-04", "1e-03"]:
        sub = [x for x in r5 if x["guard"] == g]
        print(f"[TASK5 REAL-DTYPE GUARD {g}] total_FP={sum(x['fp_of_5'] for x in sub)} total_FN={sum(x['fn_of_5'] for x in sub)}")

    p6, r7 = run_task6_and_7_log_and_long_horizon("task6_synthetic_training_log.jsonl")
    with open("task6_log_parser_report.json", "w", encoding="utf-8") as f:
        json.dump(p6, f, indent=2)
    with open("task7_m5_long_horizon_100steps.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r7[0].keys())); w.writeheader(); w.writerows(r7)
    print("[TASK6 LOG PARSER]", json.dumps(p6))
    print(f"[TASK7 100-STEP] runs={len(r7)} zero_silent_viol={sum(x['zero_silent_violations'] for x in r7)}/{len(r7)}")
    print(f"[DONE] total_elapsed_sec={round(time.perf_counter() - t0, 2)}")


if __name__ == "__main__":
    main()
