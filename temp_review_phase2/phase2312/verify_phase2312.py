#!/usr/bin/env python3
"""
Phase 2.3.12 — Final Independent Audit Closure Before M1-M5 GPU Pilot (CPU-only).
Does NOT alter AGSO/M5 core math; audits:
  - Task 1: Feasibility boundary math (exact_opposite_B_changed vs exact_opposite_B_unchanged,
            zero_projection_but_violated, multi_constraint_farkas_infeasible, degenerate boundaries)
  - Task 2: Strict Dual-Reference QP Validation (SLSQP AND L-BFGS-B, mutual agreement,
            scale-grounded KKT without 1.0 floor, adversarial + singular + scale transforms + 200 random)
  - Task 3: Fixed-Eval Long-Horizon Stability Audit (independent 64-sample fixed eval set,
            explicit separation of committed vs rolled-back steps, principled warning/failure gates,
            step-by-step deep dive on seed 2026 / shifting_data / std_cond_mixed_angles)
  - Task 4: Strict GL(r) Regression (all 5 criteria required for PASS; explicit distinction
            between math covariance, FP64 numerical error, and fail-closed rollback)
  - Task 5: Real Training Integration Pre-Audit (CPU unit test of selective per-param AdamW
            state rollback + gradient clearing + grad-accumulation transaction boundary)
"""

import copy
import csv
import itertools
import json
import math
import platform
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy
import scipy.optimize as sp_opt
import torch

EPS_FP64 = float(np.finfo(np.float64).eps)
UNDERFLOW_FLOOR = 1e-300


def get_env_info() -> Dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": "NONE (CPU)",
        "eps_fp64": EPS_FP64,
    }


# ============================================================
# Core Dual QP Solver (Unchanged M5 Math, Scale-Grounded KKT)
# ============================================================
def solve_dual_qp_kkt_strict(
    K_raw: np.ndarray,
    b_raw: np.ndarray,
    sym_tol: float = 1e-8,
    psd_tol: float = 1e-10,
    kkt_tol: float = 1e-8,
) -> Dict[str, Any]:
    K = np.asarray(K_raw, dtype=np.float64)
    b = np.asarray(b_raw, dtype=np.float64).reshape(-1)
    m = len(b)

    if K.shape != (m, m) or not np.all(np.isfinite(K)) or not np.all(np.isfinite(b)):
        return {"status": "FAIL_NUMERICAL", "lam": np.zeros(m), "min_eig": float("nan"), "obj": float("nan")}

    scale_K = float(np.max(np.abs(K))) if m > 0 else 0.0
    raw_sym_err = float(np.max(np.abs(K - K.T))) if m > 0 else 0.0
    if scale_K > 0.0 and raw_sym_err > sym_tol * scale_K:
        return {"status": "FAIL_NUMERICAL", "lam": np.zeros(m), "min_eig": float("nan"), "obj": float("nan")}

    K_sym = 0.5 * (K + K.T)
    eigs = np.linalg.eigvalsh(K_sym) if m > 0 else np.array([0.0])
    min_eig = float(np.min(eigs))
    max_eig = float(np.max(eigs))
    if min_eig < -psd_tol * max(abs(max_eig), UNDERFLOW_FLOOR):
        return {
            "status": "FAIL_NON_PSD",
            "lam": np.zeros(m),
            "min_eig": min_eig,
            "max_eig": max_eig,
            "obj": float("nan"),
        }

    # Exact zero K handling
    scale_b = float(np.linalg.norm(b))
    if scale_K <= UNDERFLOW_FLOOR:
        if np.all(b <= 0.0):
            return {
                "status": "PASS_FEASIBLE",
                "lam": np.zeros(m),
                "min_eig": min_eig,
                "max_eig": max_eig,
                "num_rank": 0,
                "K_cond": float("inf"),
                "obj": 0.0,
                "primal_viol": 0.0,
                "dual_viol": 0.0,
                "comp_viol": 0.0,
            }
        return {
            "status": "FAIL_INFEASIBLE",
            "lam": np.zeros(m),
            "min_eig": min_eig,
            "max_eig": max_eig,
            "num_rank": 0,
            "K_cond": float("inf"),
            "obj": float("nan"),
        }

    # Normalize internally by scale_K and scale_b for arbitrary-scale numerical immunity
    b_scale_eff = max(scale_b, UNDERFLOW_FLOOR)
    K_u = K_sym / scale_K
    b_u = b / b_scale_eff

    eigs_u = np.linalg.eigvalsh(K_u)
    pos_eigs = eigs_u[eigs_u > 1e-12]
    num_rank = int(len(pos_eigs))
    k_cond = float(np.max(pos_eigs) / np.min(pos_eigs)) if num_rank > 0 else float("inf")

    candidates: List[np.ndarray] = [np.zeros(m, dtype=np.float64)]
    for sz in range(1, m + 1):
        for S in itertools.combinations(range(m), sz):
            idx = list(S)
            K_SS = K_u[np.ix_(idx, idx)]
            b_S = b_u[idx]
            try:
                lam_S, _, _, _ = np.linalg.lstsq(K_SS, b_S, rcond=1e-12)
            except np.linalg.LinAlgError:
                continue
            if np.all(np.isfinite(lam_S)) and np.all(lam_S >= -1e-9 * max(1.0, float(np.linalg.norm(lam_S)))):
                lam_full = np.zeros(m, dtype=np.float64)
                lam_full[idx] = np.maximum(lam_S, 0.0)
                candidates.append(lam_full)

    best_lam_u = None
    best_obj_u = float("inf")
    best_kkt = None

    for lam_u in candidates:
        grad_u = K_u @ lam_u - b_u
        lam_norm_u = float(np.linalg.norm(lam_u))
        dual_viol_u = float(max(0.0, np.max(-lam_u)))
        primal_viol_u = float(max(0.0, np.max(-grad_u)))
        comp_viol_u = float(np.max(np.abs(lam_u * grad_u)))
        obj_u = float(0.5 * lam_u @ (K_u @ lam_u) - b_u @ lam_u)

        scale_g_u = max(1.0, lam_norm_u)
        if dual_viol_u <= 1e-9 * scale_g_u and primal_viol_u <= kkt_tol * scale_g_u and comp_viol_u <= kkt_tol * scale_g_u * max(1.0, lam_norm_u):
            if best_lam_u is None or obj_u < best_obj_u - 1e-13 * max(1.0, abs(best_obj_u)):
                best_obj_u = obj_u
                best_lam_u = lam_u
                best_kkt = {
                    "primal_viol": primal_viol_u * b_scale_eff,
                    "dual_viol": dual_viol_u * (b_scale_eff / scale_K),
                    "comp_viol": comp_viol_u * (b_scale_eff**2 / scale_K),
                }

    if best_lam_u is None:
        return {
            "status": "FAIL_INFEASIBLE",
            "lam": np.zeros(m),
            "min_eig": min_eig,
            "max_eig": max_eig,
            "num_rank": num_rank,
            "K_cond": k_cond,
            "obj": float("nan"),
        }

    lam_real = best_lam_u * (b_scale_eff / scale_K)
    obj_real = float(0.5 * lam_real @ (K_sym @ lam_real) - b @ lam_real)
    return {
        "status": "PASS_FEASIBLE",
        "lam": lam_real,
        "min_eig": min_eig,
        "max_eig": max_eig,
        "num_rank": num_rank,
        "K_cond": k_cond,
        "obj": obj_real,
        **best_kkt,
    }


# ============================================================
# Scale-Invariant Per-Anchor Postcheck & M5 Solver (Unchanged Core Math)
# ============================================================
def evaluate_per_anchor_postcheck(
    B_old: np.ndarray,
    A_old: np.ndarray,
    B_new: np.ndarray,
    A_final: np.ndarray,
    H_list: List[np.ndarray],
) -> Tuple[str, List[Dict[str, Any]]]:
    W_old = B_old @ A_old
    W_new = B_new @ A_final
    dW = W_new - W_old
    if not np.all(np.isfinite(dW)):
        return "FAIL_NUMERICAL_UNDECIDABLE", []

    max_dW = float(np.max(np.abs(dW)))
    norm_dW = float(np.linalg.norm(dW))
    norm_W_sum = float(np.linalg.norm(W_old) + np.linalg.norm(W_new))
    d_out, d_in = dW.shape
    dim_factor = math.sqrt(float(d_out * d_in))

    records: List[Dict[str, Any]] = []
    overall = "PASS_FEASIBLE"

    for s_idx, H_s in enumerate(H_list):
        if not np.all(np.isfinite(H_s)):
            records.append({
                "anchor_idx": s_idx, "c_abs": float("nan"), "c_normalized": float("nan"),
                "c_scale": float("nan"), "postcheck_tol_abs": float("nan"),
                "postcheck_tol_rel": float("nan"), "kappa_cancel": float("nan"),
                "postcheck_status": "FAIL_NUMERICAL_UNDECIDABLE",
            })
            overall = "FAIL_NUMERICAL_UNDECIDABLE"
            continue

        max_H = float(np.max(np.abs(H_s)))
        norm_H = float(np.linalg.norm(H_s))
        c_abs = float(np.sum(dW * H_s))

        if max_dW == 0.0 and max_H == 0.0:
            records.append({
                "anchor_idx": s_idx, "c_abs": 0.0, "c_normalized": 0.0, "c_scale": 0.0,
                "postcheck_tol_abs": 0.0, "postcheck_tol_rel": 0.0, "kappa_cancel": 1.0,
                "postcheck_status": "PASS_TRIVIAL_ZERO",
            })
            continue
        if max_H == 0.0:
            records.append({
                "anchor_idx": s_idx, "c_abs": 0.0, "c_normalized": 0.0, "c_scale": 0.0,
                "postcheck_tol_abs": 0.0, "postcheck_tol_rel": 0.0, "kappa_cancel": 1.0,
                "postcheck_status": "PASS_ZERO_ANCHOR",
            })
            continue
        if max_dW == 0.0:
            records.append({
                "anchor_idx": s_idx, "c_abs": 0.0, "c_normalized": 0.0, "c_scale": 0.0,
                "postcheck_tol_abs": 0.0, "postcheck_tol_rel": 0.0, "kappa_cancel": 1.0,
                "postcheck_status": "PASS_ZERO_UPDATE",
            })
            continue

        c_scale = norm_dW * norm_H
        if norm_dW <= UNDERFLOW_FLOOR or norm_H <= UNDERFLOW_FLOOR or c_scale <= UNDERFLOW_FLOOR or not math.isfinite(c_scale):
            records.append({
                "anchor_idx": s_idx, "c_abs": c_abs, "c_normalized": float("nan"),
                "c_scale": c_scale, "postcheck_tol_abs": float("nan"),
                "postcheck_tol_rel": float("nan"), "kappa_cancel": float("inf"),
                "postcheck_status": "FAIL_NUMERICAL_UNDECIDABLE",
            })
            overall = "FAIL_NUMERICAL_UNDECIDABLE"
            continue

        c_norm = c_abs / c_scale
        kappa_cancel = max(1.0, norm_W_sum / norm_dW)
        if kappa_cancel * EPS_FP64 > 1e-6:
            records.append({
                "anchor_idx": s_idx, "c_abs": c_abs, "c_normalized": c_norm,
                "c_scale": c_scale, "postcheck_tol_abs": float("nan"),
                "postcheck_tol_rel": float("nan"), "kappa_cancel": kappa_cancel,
                "postcheck_status": "FAIL_NUMERICAL_UNDECIDABLE",
            })
            overall = "FAIL_NUMERICAL_UNDECIDABLE"
            continue

        tol_rel = min(1e-9, max(1e-12, 64.0 * EPS_FP64 * dim_factor * kappa_cancel))
        tol_abs = tol_rel * c_scale
        if c_norm >= -tol_rel:
            st = "PASS_FEASIBLE"
        else:
            st = "FAIL_POSTCHECK"
            if overall == "PASS_FEASIBLE":
                overall = "FAIL_POSTCHECK"

        records.append({
            "anchor_idx": s_idx, "c_abs": c_abs, "c_normalized": c_norm,
            "c_scale": c_scale, "postcheck_tol_abs": tol_abs,
            "postcheck_tol_rel": tol_rel, "kappa_cancel": kappa_cancel,
            "postcheck_status": st,
        })

    return overall, records


def m5_compute_scale_invariant_correction(
    B_old: np.ndarray,
    A_old: np.ndarray,
    B_new: np.ndarray,
    A_new: np.ndarray,
    H_list: List[np.ndarray],
    rank_rtol: float = 1e-12,
) -> Dict[str, Any]:
    B_old = np.asarray(B_old, dtype=np.float64)
    A_old = np.asarray(A_old, dtype=np.float64)
    B_new = np.asarray(B_new, dtype=np.float64)
    A_new = np.asarray(A_new, dtype=np.float64)
    H_list = [np.asarray(H, dtype=np.float64) for H in H_list]
    m = len(H_list)

    pre_status, pre_recs = evaluate_per_anchor_postcheck(B_old, A_old, B_new, A_new, H_list)
    dW_cand = (B_new @ A_new) - (B_old @ A_old)
    cand_norm_W = float(np.linalg.norm(dW_cand))

    U_b, s_b, Vt_b = np.linalg.svd(B_new, full_matrices=False)
    s_max = float(s_b[0]) if len(s_b) > 0 else 0.0
    if s_max <= UNDERFLOW_FLOOR:
        r_eff = 0
        U_r = np.zeros((B_new.shape[0], 0))
        s_r = np.zeros((0,))
        Vt_r = np.zeros((0, B_new.shape[1]))
    else:
        mask = s_b > rank_rtol * s_max
        r_eff = int(np.sum(mask))
        U_r, s_r, Vt_r = U_b[:, mask], s_b[mask], Vt_b[mask, :]

    Z_list = [U_r.T @ H_s if r_eff > 0 else np.zeros((0, H_s.shape[1])) for H_s in H_list]
    z_norms = [float(np.linalg.norm(Z_s)) for Z_s in Z_list]
    h_norms = [float(np.linalg.norm(H_s)) for H_s in H_list]

    if pre_status == "FAIL_NUMERICAL_UNDECIDABLE":
        return {"status": "FAIL_NUMERICAL_UNDECIDABLE", "activated": False, "A_final": A_old.copy(),
                "delta_A": np.zeros_like(A_old), "postcheck_before": pre_recs, "postcheck_after": pre_recs,
                "corr_to_cand_ratio": 0.0, "B_num_rank": r_eff}

    if pre_status == "PASS_FEASIBLE":
        return {"status": "PASS_FEASIBLE", "activated": False, "A_final": A_new.copy(),
                "delta_A": np.zeros_like(A_new), "postcheck_before": pre_recs, "postcheck_after": pre_recs,
                "corr_to_cand_ratio": 0.0, "B_num_rank": r_eff}

    if r_eff == 0:
        return {"status": "FAIL_RANK_DEFICIENT", "activated": False, "A_final": A_old.copy(),
                "delta_A": np.zeros_like(A_old), "postcheck_before": pre_recs, "postcheck_after": pre_recs,
                "corr_to_cand_ratio": 0.0, "B_num_rank": 0}

    for s_idx, rec in enumerate(pre_recs):
        if rec["postcheck_status"] == "FAIL_POSTCHECK":
            if h_norms[s_idx] > UNDERFLOW_FLOOR and z_norms[s_idx] <= 1e-12 * h_norms[s_idx]:
                return {"status": "FAIL_INFEASIBLE", "activated": False, "A_final": A_old.copy(),
                        "delta_A": np.zeros_like(A_old), "postcheck_before": pre_recs, "postcheck_after": pre_recs,
                        "corr_to_cand_ratio": 0.0, "B_num_rank": r_eff}

    active_indices = [i for i in range(m) if h_norms[i] > UNDERFLOW_FLOOR and z_norms[i] > 1e-12 * h_norms[i]]
    if not active_indices or cand_norm_W <= UNDERFLOW_FLOOR:
        return {"status": "FAIL_INFEASIBLE", "activated": False, "A_final": A_old.copy(),
                "delta_A": np.zeros_like(A_old), "postcheck_before": pre_recs, "postcheck_after": pre_recs,
                "corr_to_cand_ratio": 0.0, "B_num_rank": r_eff}

    m_act = len(active_indices)
    Z_hat = [Z_list[i] / z_norms[i] for i in active_indices]
    K_hat = np.array([[float(np.sum(Z_hat[i] * Z_hat[j])) for j in range(m_act)] for i in range(m_act)])
    b_hat = np.array([-pre_recs[orig_i]["c_abs"] / (z_norms[orig_i] * cand_norm_W) for orig_i in active_indices])

    qp_res = solve_dual_qp_kkt_strict(K_hat, b_hat)
    if qp_res["status"] != "PASS_FEASIBLE":
        return {"status": qp_res["status"], "activated": False, "A_final": A_old.copy(),
                "delta_A": np.zeros_like(A_old), "postcheck_before": pre_recs, "postcheck_after": pre_recs,
                "corr_to_cand_ratio": 0.0, "B_num_rank": r_eff}

    lam_hat = qp_res["lam"]
    Y_sum = np.zeros_like(Z_list[active_indices[0]])
    for a_i in range(m_act):
        Y_sum += (lam_hat[a_i] * cand_norm_W) * Z_hat[a_i]

    delta_A = Vt_r.T @ (Y_sum / s_r[:, None])
    A_final = A_new + delta_A
    corr_norm_W = float(np.linalg.norm(B_new @ delta_A))
    corr_ratio = corr_norm_W / cand_norm_W if cand_norm_W > UNDERFLOW_FLOOR else 0.0

    post_status, post_recs = evaluate_per_anchor_postcheck(B_old, A_old, B_new, A_final, H_list)
    if post_status != "PASS_FEASIBLE":
        return {"status": post_status, "activated": False, "A_final": A_old.copy(),
                "delta_A": np.zeros_like(A_old), "postcheck_before": pre_recs, "postcheck_after": post_recs,
                "corr_to_cand_ratio": corr_ratio, "B_num_rank": r_eff}

    return {"status": "PASS_FEASIBLE", "activated": True, "A_final": A_final,
            "delta_A": delta_A, "postcheck_before": pre_recs, "postcheck_after": post_recs,
            "corr_to_cand_ratio": corr_ratio, "B_num_rank": r_eff}


# ============================================================
# Task 1: Feasibility Boundary Audit
# ============================================================
def run_task1_feasibility_boundaries() -> List[Dict[str, Any]]:
    rng = np.random.default_rng(23121)
    d_out, d_in, r = 32, 32, 8
    B_old = rng.standard_normal((d_out, r)) * 0.2
    A_old = rng.standard_normal((r, d_in)) * 0.2
    dB = rng.standard_normal((d_out, r)) * 0.02
    dA = rng.standard_normal((r, d_in)) * 0.02
    B_new = B_old + dB
    A_new = A_old + dA
    dW_cand = (B_new @ A_new) - (B_old @ A_old)

    U_new, _, _ = np.linalg.svd(B_new, full_matrices=False)
    P_new = U_new @ U_new.T
    P_perp = np.eye(d_out) - P_new

    # 1) exact_opposite_B_changed: B_new != B_old, H = -dW_cand -> mathematically FEASIBLE (dW_final != 0!)
    H_opp_changed = -dW_cand

    # 2) exact_opposite_B_unchanged_true_zero_out: B_new == B_old, H = -dW_unchanged in col(B_old) -> exact dW_final = 0 -> FP64 cancellation -> FAIL_NUMERICAL_UNDECIDABLE + rollback
    dW_unchanged = (B_old @ A_new) - (B_old @ A_old)
    H_opp_unchanged = -dW_unchanged

    # 3) zero_projection_but_violated: B_new^T H == 0 AND <dW_cand, H> < 0 -> MUST return FAIL_INFEASIBLE + rollback
    H_zero_proj = P_perp @ (-dW_cand)

    # 4) multi_constraint_farkas_infeasible:
    #    H1 = u_par + u_perp, H2 = -u_par + u_perp
    #    Both have non-zero B_new^T H_s, yet B_new^T (H1 + H2) == 0 while <dW_cand, H1 + H2> = 2 <dW_cand, u_perp> < 0!
    u_par = P_new @ rng.standard_normal((d_out, d_in)) * 0.05
    u_perp = P_perp @ (-dW_cand)
    # Ensure <dW_cand, u_perp> is strictly more negative than |<dW_cand, u_par>|
    u_perp = u_perp * (3.0 * abs(float(np.sum(dW_cand * u_par))) / max(1e-12, abs(float(np.sum(dW_cand * u_perp)))) + 1.0)
    H_farkas_1 = u_par + u_perp
    H_farkas_2 = -u_par + u_perp

    H_reg = P_new @ (-dW_cand + 0.3 * rng.standard_normal((d_out, d_in)) * np.linalg.norm(dW_cand) / 32.0)

    cases = [
        ("01_exact_opposite_B_changed", B_old, A_old, B_new, A_new, [H_opp_changed], "PASS_FEASIBLE", False),
        ("02_exact_opposite_B_unchanged_zero_out", B_old, A_old, B_old, A_new, [H_opp_unchanged], "FAIL_NUMERICAL_UNDECIDABLE", True),
        ("03_zero_projection_but_violated", B_old, A_old, B_new, A_new, [H_zero_proj], "FAIL_INFEASIBLE", True),
        ("04_multi_constraint_farkas_infeasible", B_old, A_old, B_new, A_new, [H_farkas_1, H_farkas_2], "FAIL_INFEASIBLE", True),
        ("05_zero_update", B_old, A_old, B_old, A_old, [H_reg], "PASS_FEASIBLE", False),
        ("06_zero_anchor", B_old, A_old, B_new, A_new, [np.zeros_like(H_reg)], "PASS_FEASIBLE", False),
        ("07_both_zero", B_old, A_old, B_old, A_old, [np.zeros_like(H_reg)], "PASS_FEASIBLE", False),
        ("08_subnormal_anchor_1e310", B_old, A_old, B_new, A_new, [H_reg * 1e-310], "FAIL_NUMERICAL_UNDECIDABLE", True),
        ("09_catastrophic_cancellation_1e13", B_old, A_old, B_old, A_old + dA * 1e-13, [H_reg], "FAIL_NUMERICAL_UNDECIDABLE", True),
    ]

    rows = []
    for name, Bo, Ao, Bn, An, Hs, exp_st, exp_rb in cases:
        res = m5_compute_scale_invariant_correction(Bo, Ao, Bn, An, Hs)
        rb = res["status"] != "PASS_FEASIBLE"
        # Committed matrices after rollback or commit
        B_commit = Bo if rb else Bn
        A_commit = Ao if rb else res["A_final"]
        indep_st, indep_recs = evaluate_per_anchor_postcheck(Bo, Ao, B_commit, A_commit, Hs)

        # Projection ratio ||B_new^T H|| / (||B_new|| ||H||)
        proj_ratios = []
        for H_s in Hs:
            nh = float(np.linalg.norm(H_s))
            nb = float(np.linalg.norm(Bn))
            proj_ratios.append(float(np.linalg.norm(Bn.T @ H_s)) / (nb * nh) if (nh > UNDERFLOW_FLOOR and nb > UNDERFLOW_FLOOR) else 0.0)

        min_c_before = min(x["c_abs"] for x in res["postcheck_before"])
        min_cn_before = min(x["c_normalized"] for x in res["postcheck_before"])
        min_c_commit = min(x["c_abs"] for x in indep_recs)
        min_cn_commit = min(x["c_normalized"] for x in indep_recs)
        # Note: for subnormal anchor (08), even committed dW=0 has max_dW=0 -> PASS_ZERO_UPDATE!
        indep_ok = (indep_st == "PASS_FEASIBLE")
        passed = bool(res["status"] == exp_st and rb == exp_rb and indep_ok)
        rows.append({
            "case": name,
            "dims": f"B:{Bn.shape},A:{An.shape},m:{len(Hs)}",
            "min_BtH_rel": f"{min(proj_ratios):.2e}",
            "max_BtH_rel": f"{max(proj_ratios):.2e}",
            "min_c_abs_before": f"{min_c_before:.3e}",
            "min_c_norm_before": f"{min_cn_before:.4f}" if math.isfinite(min_cn_before) else "nan",
            "expected_status": exp_st,
            "actual_status": res["status"],
            "rollback": rb,
            "committed_min_c_abs": f"{min_c_commit:.3e}",
            "indep_postcheck_committed": indep_st,
            "passed": passed,
        })
    return rows


# ============================================================
# Task 2: Strict Dual-Reference QP Validation (SLSQP AND L-BFGS-B)
# ============================================================
def _verify_kkt_scale_grounded(K_sym: np.ndarray, b: np.ndarray, lam: np.ndarray, tol: float = 1e-6) -> Dict[str, Any]:
    """Scale-grounded KKT verification with NO arbitrary 1.0 floor."""
    if not np.all(np.isfinite(lam)):
        return {"kkt_ok": False, "dual_viol": float("inf"), "primal_viol": float("inf"),
                "comp_viol": float("inf"), "obj": float("nan"), "scale_grad": float("nan")}
    grad = K_sym @ lam - b
    scale_K = float(np.max(np.abs(K_sym)))
    scale_b = float(np.linalg.norm(b))
    lam_norm = float(np.linalg.norm(lam))
    scale_grad = max(scale_b, scale_K * lam_norm, UNDERFLOW_FLOOR)
    scale_lam = max(lam_norm, scale_b / max(scale_K, UNDERFLOW_FLOOR), UNDERFLOW_FLOOR)

    dual_viol = float(max(0.0, np.max(-lam)))
    primal_viol = float(max(0.0, np.max(-grad)))
    comp_viol = float(np.max(np.abs(lam * grad)))
    obj = float(0.5 * lam @ (K_sym @ lam) - b @ lam)

    kkt_ok = bool(
        dual_viol <= 1e-7 * scale_lam
        and primal_viol <= tol * scale_grad
        and comp_viol <= tol * scale_grad * scale_lam
    )
    return {
        "kkt_ok": kkt_ok,
        "dual_viol": dual_viol,
        "primal_viol": primal_viol,
        "comp_viol": comp_viol,
        "obj": obj,
        "scale_grad": scale_grad,
    }


def _scipy_ref_solver_strict(K_sym: np.ndarray, b: np.ndarray, method: str, normalize_inputs: bool = True) -> Dict[str, Any]:
    """
    Runs independent SciPy solver (SLSQP or L-BFGS-B).
    When normalize_inputs=True, scales (K, b) by scalar constants (s_K, s_b) so SciPy's internal
    ftol does not break at 1e-12 / 1e+12, then unscales lam back and verifies KKT on the ORIGINAL (K_sym, b)!
    """
    m = len(b)
    scale_K = float(np.max(np.abs(K_sym)))
    scale_b = float(np.linalg.norm(b))
    if normalize_inputs and scale_K > UNDERFLOW_FLOOR and scale_b > UNDERFLOW_FLOOR:
        K_in = K_sym / scale_K
        b_in = b / scale_b
        lam_factor = scale_b / scale_K
    else:
        K_in, b_in, lam_factor = K_sym, b, 1.0

    def fun(x):
        return float(0.5 * x @ (K_in @ x) - b_in @ x)

    def jac(x):
        return K_in @ x - b_in

    opts = {"ftol": 1e-14, "maxiter": 1000} if method == "SLSQP" else {"ftol": 1e-15, "gtol": 1e-13, "maxiter": 2000}
    res = sp_opt.minimize(fun, np.zeros(m), jac=jac, method=method, bounds=[(0.0, None)] * m, options=opts)
    lam_orig = np.asarray(res.x, dtype=np.float64) * lam_factor
    kkt = _verify_kkt_scale_grounded(K_sym, b, lam_orig)
    ok = bool(res.success and np.all(np.isfinite(lam_orig)) and kkt["kkt_ok"])
    return {
        "solver": method,
        "success": bool(res.success),
        "kkt_ok": kkt["kkt_ok"],
        "obj": kkt["obj"],
        "dual_viol": kkt["dual_viol"],
        "primal_viol": kkt["primal_viol"],
        "comp_viol": kkt["comp_viol"],
        "status": "REFERENCE_PASS" if ok else "REFERENCE_SOLVER_FAIL",
    }


def _strict_dual_ref_eval(K_raw: np.ndarray, b_raw: np.ndarray, normalize_ref: bool = True) -> Dict[str, Any]:
    ours = solve_dual_qp_kkt_strict(K_raw, b_raw)
    # Independent PSD / finite / symmetry check
    K = np.asarray(K_raw, dtype=np.float64)
    b = np.asarray(b_raw, dtype=np.float64).reshape(-1)
    is_finite = bool(np.all(np.isfinite(K)) and np.all(np.isfinite(b)))
    is_sym = False
    is_psd = False
    if is_finite and K.ndim == 2 and K.shape[0] == K.shape[1]:
        sK = float(np.max(np.abs(K)))
        is_sym = (sK == 0.0) or (float(np.max(np.abs(K - K.T))) <= 1e-8 * sK)
        eigs = np.linalg.eigvalsh(0.5 * (K + K.T))
        is_psd = bool(float(np.min(eigs)) >= -1e-10 * max(abs(float(np.max(eigs))), UNDERFLOW_FLOOR))

    if not (is_finite and is_sym and is_psd) or ours["status"] != "PASS_FEASIBLE":
        return {
            "ours_status": ours["status"],
            "indep_psd": is_psd,
            "slsqp_status": "SKIPPED_NON_FEASIBLE",
            "lbfgsb_status": "SKIPPED_NON_FEASIBLE",
            "strict_and_pass": False,
            "ours_obj": ours.get("obj", float("nan")),
            "slsqp_obj": float("nan"),
            "lbfgsb_obj": float("nan"),
            "mutual_ref_diff": float("nan"),
            "max_ours_ref_diff": float("nan"),
        }

    K_sym = 0.5 * (K + K.T)
    ref_s = _scipy_ref_solver_strict(K_sym, b, "SLSQP", normalize_inputs=normalize_ref)
    ref_l = _scipy_ref_solver_strict(K_sym, b, "L-BFGS-B", normalize_inputs=normalize_ref)

    scale_K = max(float(np.max(np.abs(K_sym))), UNDERFLOW_FLOOR)
    scale_b = float(np.linalg.norm(b))
    scale_obj = max(abs(ours["obj"]), abs(ref_s["obj"]) if math.isfinite(ref_s["obj"]) else 0.0,
                    abs(ref_l["obj"]) if math.isfinite(ref_l["obj"]) else 0.0,
                    (scale_b**2) / scale_K, UNDERFLOW_FLOOR)
    tol_obj = 1e-6 * scale_obj

    diff_os = abs(ours["obj"] - ref_s["obj"]) if ref_s["status"] == "REFERENCE_PASS" else float("inf")
    diff_ol = abs(ours["obj"] - ref_l["obj"]) if ref_l["status"] == "REFERENCE_PASS" else float("inf")
    diff_sl = abs(ref_s["obj"] - ref_l["obj"]) if (ref_s["status"] == "REFERENCE_PASS" and ref_l["status"] == "REFERENCE_PASS") else float("inf")

    strict_and_pass = bool(
        is_psd
        and ours["status"] == "PASS_FEASIBLE"
        and ref_s["status"] == "REFERENCE_PASS"
        and ref_l["status"] == "REFERENCE_PASS"
        and diff_os <= tol_obj
        and diff_ol <= tol_obj
        and diff_sl <= tol_obj
    )
    return {
        "ours_status": ours["status"],
        "indep_psd": is_psd,
        "slsqp_success": ref_s["success"],
        "slsqp_kkt_ok": ref_s["kkt_ok"],
        "slsqp_status": ref_s["status"],
        "lbfgsb_success": ref_l["success"],
        "lbfgsb_kkt_ok": ref_l["kkt_ok"],
        "lbfgsb_status": ref_l["status"],
        "ours_obj": ours["obj"],
        "slsqp_obj": ref_s["obj"],
        "lbfgsb_obj": ref_l["obj"],
        "mutual_ref_diff": diff_sl,
        "max_ours_ref_diff": max(diff_os, diff_ol),
        "tol_obj": tol_obj,
        "strict_and_pass": strict_and_pass,
    }


def run_task2_qp_strict_audit() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows = []

    # 2A: Adversarial rejection cases
    adv_cases = [
        ("adv_01_neg_def_1x1", np.array([[-1.0]]), np.array([-1.0]), "FAIL_NON_PSD"),
        ("adv_02_indefinite", np.array([[1.0, 0.0], [0.0, -1.0]]), np.array([1.0, 1.0]), "FAIL_NON_PSD"),
        ("adv_03_mild_neg_eig", np.array([[1.0, 0.0], [0.0, -1e-4]]), np.array([1.0, 1.0]), "FAIL_NON_PSD"),
        ("adv_04_non_symmetric", np.array([[1.0, 2.0], [0.0, 1.0]]), np.array([1.0, 1.0]), "FAIL_NUMERICAL"),
        ("adv_05_nan_inf", np.array([[1.0, np.nan], [0.0, np.inf]]), np.array([1.0, 1.0]), "FAIL_NUMERICAL"),
        ("adv_06_infeasible_zeroK_posb", np.array([[0.0]]), np.array([1.0]), "FAIL_INFEASIBLE"),
    ]
    for cname, Kc, bc, exp_st in adv_cases:
        ev = _strict_dual_ref_eval(Kc, bc)
        rows.append({
            "group": "adversarial", "case": cname, "expected": exp_st,
            "ours_status": ev["ours_status"], "indep_psd": ev["indep_psd"],
            "slsqp_status": ev["slsqp_status"], "lbfgsb_status": ev["lbfgsb_status"],
            "mutual_ref_diff": "N/A", "max_ours_ref_diff": "N/A",
            "passed": bool(ev["ours_status"] == exp_st),
        })

    # 2B: Singular, near-singular, and 7 scale transforms (1e-12 to 1e+12)
    K_base = np.array([[2.0, -0.5, 0.3], [-0.5, 1.5, -0.2], [0.3, -0.2, 1.0]])
    b_base = np.array([1.2, 0.4, -0.3])
    special_feasible = [
        ("singular_psd_2x2", np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([1.0, 1.0])),
        ("near_singular_psd_1e10", np.array([[1.0, 1.0 - 1e-10], [1.0 - 1e-10, 1.0]]), np.array([1.0, 0.9])),
    ]
    for sc in [1e-12, 1e-10, 1e-6, 1.0, 1e6, 1e10, 1e12]:
        special_feasible.append((f"scale_{sc:.0e}", K_base * (sc**2), b_base * (sc**2)))

    for cname, Kc, bc in special_feasible:
        ev = _strict_dual_ref_eval(Kc, bc, normalize_ref=True)
        rows.append({
            "group": "special_and_scale", "case": cname, "expected": "STRICT_AND_PASS",
            "ours_status": ev["ours_status"], "indep_psd": ev["indep_psd"],
            "slsqp_status": ev["slsqp_status"], "lbfgsb_status": ev["lbfgsb_status"],
            "mutual_ref_diff": f"{ev['mutual_ref_diff']:.2e}",
            "max_ours_ref_diff": f"{ev['max_ours_ref_diff']:.2e}",
            "passed": ev["strict_and_pass"],
        })

    # 2C: 200 Random PSD Tests under strict AND gate (SLSQP AND L-BFGS-B AND mutual agreement)
    rng = np.random.default_rng(23122)
    stats = {
        "n_total": 200, "n_singular_or_near": 0, "ours_pass": 0,
        "slsqp_pass": 0, "lbfgsb_pass": 0, "strict_and_pass": 0,
        "max_mutual_ref_rel_diff": 0.0, "max_ours_ref_rel_diff": 0.0,
    }
    for idx in range(200):
        m = [1, 2, 3, 4][idx % 4]
        B_r = rng.standard_normal((24, 6)) * 0.2
        M_r = B_r.T @ B_r
        Rs = [rng.standard_normal((6, 24)) * 0.1 for _ in range(m)]
        if idx % 5 == 0 and m >= 2:
            stats["n_singular_or_near"] += 1
            if idx % 10 == 0:
                Rs[-1] = Rs[0] * (1.0 if idx % 20 == 0 else -1.0)
            else:
                Rs[-1] = Rs[0] + 1e-8 * rng.standard_normal((6, 24)) * 0.1
        G_r = rng.standard_normal((6, 24)) * 0.1
        K = 0.5 * (np.array([[float(np.sum(Rs[i] * (M_r @ Rs[j]))) for j in range(m)] for i in range(m)]))
        K = K + K.T
        b = np.array([float(np.sum(G_r * Rs[i])) for i in range(m)])
        ev = _strict_dual_ref_eval(K, b, normalize_ref=True)
        if ev["ours_status"] == "PASS_FEASIBLE":
            stats["ours_pass"] += 1
        if ev["slsqp_status"] == "REFERENCE_PASS":
            stats["slsqp_pass"] += 1
        if ev["lbfgsb_status"] == "REFERENCE_PASS":
            stats["lbfgsb_pass"] += 1
        if ev["strict_and_pass"]:
            stats["strict_and_pass"] += 1
            denom = max(abs(ev["ours_obj"]), 1e-30)
            stats["max_mutual_ref_rel_diff"] = max(stats["max_mutual_ref_rel_diff"], ev["mutual_ref_diff"] / denom)
            stats["max_ours_ref_rel_diff"] = max(stats["max_ours_ref_rel_diff"], ev["max_ours_ref_diff"] / denom)

    return rows, stats


# ============================================================
# Task 3: Fixed-Eval Long-Horizon Stability Audit
# ============================================================
def run_task3_fixed_eval_stability() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    d_out, d_in, r = 20, 20, 4
    n_mod = 4
    n_steps = 200
    seeds = [42, 123, 456, 789, 2026]
    configs = [
        ("fixed_data", "std_cond_mixed_angles", 1.0, [30.0, 120.0, 150.0]),
        ("shifting_data", "std_cond_mixed_angles", 1.0, [30.0, 120.0, 150.0]),
        ("fixed_data", "ill_cond_1e4_strong", 1e4, [110.0, 135.0, 160.0]),
        ("shifting_data", "ill_cond_1e4_strong", 1e4, [110.0, 135.0, 160.0]),
    ]

    summary_rows = []
    seed2026_traj = []

    for seed in seeds:
        for data_mode, cfg_name, cond_target, angles_deg in configs:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed + (100 if data_mode == "shifting_data" else 0))

            mods, opts = [], []
            for m_i in range(n_mod):
                U_m, _, Vt_m = np.linalg.svd(rng.standard_normal((d_out, r)), full_matrices=False)
                s_m = np.geomspace(1.0, 1.0 / cond_target, r) * 0.25
                B_init = torch.nn.Parameter(torch.from_numpy(U_m @ np.diag(s_m) @ Vt_m))
                A_init = torch.nn.Parameter(torch.from_numpy(rng.standard_normal((r, d_in)) * 0.2))
                mods.append({"id": f"layer_{8+m_i}.q_proj", "B": B_init, "A": A_init})
                opts.append(torch.optim.AdamW([B_init, A_init], lr=5e-3, weight_decay=1e-2))

            X_fixed = torch.from_numpy(rng.standard_normal((16, d_in)) * 0.5)
            W_stars = [torch.from_numpy(rng.standard_normal((d_out, d_in)) * 0.3) for _ in range(n_mod)]
            Y_fixed = [X_fixed @ W_stars[m_i].T for m_i in range(n_mod)]

            # Independent 64-sample FIXED EVALUATION SET (never seen during training)
            rng_eval = np.random.default_rng(999000 + seed)
            X_eval = torch.from_numpy(rng_eval.standard_normal((64, d_in)) * 0.5)
            Y_eval = [X_eval @ W_stars[m_i].T for m_i in range(n_mod)]

            def _eval_loss() -> float:
                with torch.no_grad():
                    return float(np.mean([
                        torch.nn.functional.mse_loss(X_eval @ (mods[m_i]["B"] @ mods[m_i]["A"]).T, Y_eval[m_i]).item()
                        for m_i in range(n_mod)
                    ]))

            # Multi-angle anchors
            H_all = []
            for m_i in range(n_mod):
                W0 = (mods[m_i]["B"] @ mods[m_i]["A"]).detach().numpy()
                d_dir = W_stars[m_i].numpy() - W0
                d_dir = d_dir / max(1e-12, float(np.linalg.norm(d_dir)))
                U_b, _, _ = np.linalg.svd(mods[m_i]["B"].detach().numpy(), full_matrices=False)
                P_b = U_b @ U_b.T
                d_rep = P_b @ d_dir
                d_rep = d_rep / max(1e-12, float(np.linalg.norm(d_rep)))
                Hs = []
                for ang in angles_deg:
                    rad = math.radians(ang)
                    orth = P_b @ rng.standard_normal((d_out, d_in))
                    orth = orth - float(np.sum(orth * d_rep)) * d_rep
                    orth = orth / max(1e-12, float(np.linalg.norm(orth)))
                    Hs.append(math.cos(rad) * d_rep + math.sin(rad) * orth)
                H_all.append(Hs)

            eval_loss_init = _eval_loss()
            init_A_norm = float(np.mean([torch.linalg.norm(m["A"]).item() for m in mods]))
            init_B_norm = float(np.mean([torch.linalg.norm(m["B"]).item() for m in mods]))
            init_AB_ratio = init_A_norm / max(init_B_norm, 1e-12)
            max_AB_ratio = init_AB_ratio

            total_mod_steps = n_steps * n_mod
            committed_feasible_steps = 0
            rollback_steps = 0
            activated_steps = 0
            silent_violations = 0
            corr_ratios, mom_divs = [], []
            train_loss_init, train_loss_final = None, None
            eval_after_adam_last = eval_loss_init

            is_deep_dive = (seed == 2026 and data_mode == "shifting_data" and cfg_name == "std_cond_mixed_angles")

            for step in range(1, n_steps + 1):
                if data_mode == "fixed_data":
                    X_cur, Y_cur = X_fixed, Y_fixed
                else:
                    X_cur = torch.from_numpy(rng.standard_normal((16, d_in)) * 0.5)
                    Y_cur = [X_cur @ W_stars[m_i].T for m_i in range(n_mod)]

                with torch.no_grad():
                    t_loss_bef = float(np.mean([
                        torch.nn.functional.mse_loss(X_cur @ (mods[m_i]["B"] @ mods[m_i]["A"]).T, Y_cur[m_i]).item()
                        for m_i in range(n_mod)
                    ]))
                if train_loss_init is None:
                    train_loss_init = t_loss_bef

                snap_B = [m["B"].detach().clone() for m in mods]
                snap_A = [m["A"].detach().clone() for m in mods]
                snap_opts = [copy.deepcopy(o.state_dict()) for o in opts]

                for m_i in range(n_mod):
                    opts[m_i].zero_grad()
                    torch.nn.functional.mse_loss(X_cur @ (mods[m_i]["B"] @ mods[m_i]["A"]).T, Y_cur[m_i]).backward()
                    opts[m_i].step()

                eval_after_adam = _eval_loss()
                eval_after_adam_last = eval_after_adam

                for m_i in range(n_mod):
                    res = m5_compute_scale_invariant_correction(
                        snap_B[m_i].numpy(), snap_A[m_i].numpy(),
                        mods[m_i]["B"].detach().numpy(), mods[m_i]["A"].detach().numpy(),
                        H_all[m_i],
                    )
                    if res["status"] == "PASS_FEASIBLE":
                        with torch.no_grad():
                            mods[m_i]["A"].copy_(torch.from_numpy(res["A_final"]))
                        committed_feasible_steps += 1
                        if res["activated"]:
                            activated_steps += 1
                            corr_ratios.append(res["corr_to_cand_ratio"])
                    else:
                        rollback_steps += 1
                        with torch.no_grad():
                            mods[m_i]["B"].copy_(snap_B[m_i])
                            mods[m_i]["A"].copy_(snap_A[m_i])
                        opts[m_i].load_state_dict(copy.deepcopy(snap_opts[m_i]))

                    st_chk, _ = evaluate_per_anchor_postcheck(
                        snap_B[m_i].numpy(), snap_A[m_i].numpy(),
                        mods[m_i]["B"].detach().numpy(), mods[m_i]["A"].detach().numpy(),
                        H_all[m_i],
                    )
                    if st_chk != "PASS_FEASIBLE":
                        silent_violations += 1

                    st_A = opts[m_i].state.get(mods[m_i]["A"], {})
                    exp_avg_A = st_A["exp_avg"].detach().numpy() if "exp_avg" in st_A else np.zeros_like(snap_A[m_i].numpy())
                    actual_dA = mods[m_i]["A"].detach().numpy() - snap_A[m_i].numpy()
                    nm, nu = float(np.linalg.norm(exp_avg_A)), float(np.linalg.norm(actual_dA))
                    mom_divs.append(max(0.0, 1.0 - float(np.sum((-exp_avg_A) * actual_dA) / (nm * nu))) if (nm > 1e-12 and nu > 1e-12) else 0.0)

                cur_A = float(np.mean([torch.linalg.norm(m["A"]).item() for m in mods]))
                cur_B = float(np.mean([torch.linalg.norm(m["B"]).item() for m in mods]))
                cur_ratio = cur_A / max(cur_B, 1e-12)
                max_AB_ratio = max(max_AB_ratio, cur_ratio)

                eval_after_m5 = _eval_loss()
                if step == n_steps:
                    with torch.no_grad():
                        train_loss_final = float(np.mean([
                            torch.nn.functional.mse_loss(X_cur @ (mods[m_i]["B"] @ mods[m_i]["A"]).T, Y_cur[m_i]).item()
                            for m_i in range(n_mod)
                        ]))

                if is_deep_dive and (step == 1 or step % 20 == 0):
                    seed2026_traj.append({
                        "step": step,
                        "eval_loss_after_adamw": round(eval_after_adam, 5),
                        "eval_loss_after_m5": round(eval_after_m5, 5),
                        "A_norm": round(cur_A, 4),
                        "B_norm": round(cur_B, 4),
                        "AB_ratio": round(cur_ratio, 4),
                        "mean_corr_ratio_so_far": round(float(np.mean(corr_ratios)) if corr_ratios else 0.0, 4),
                    })

            eval_loss_final = _eval_loss()
            final_A_norm = float(np.mean([torch.linalg.norm(m["A"]).item() for m in mods]))
            final_B_norm = float(np.mean([torch.linalg.norm(m["B"]).item() for m in mods]))
            final_AB_ratio = final_A_norm / max(final_B_norm, 1e-12)
            max_corr = float(np.max(corr_ratios)) if corr_ratios else 0.0
            rb_rate = rollback_steps / total_mod_steps

            # Principled Stability Gate (explicit WARN / FAIL flags, NEVER hidden!)
            flags = []
            if silent_violations > 0:
                flags.append("FAIL_SILENT_VIOLATION")
            if eval_loss_final > eval_loss_init * 1.50:
                flags.append("FAIL_EVAL_DIVERGENCE")
            elif eval_loss_final > eval_loss_init * 1.05:
                flags.append("WARN_EVAL_DEGRADATION")
            if max_AB_ratio > 20.0 * init_AB_ratio:
                flags.append("FAIL_AB_SCALE_EXPLOSION")
            elif max_AB_ratio > 5.0 * init_AB_ratio:
                flags.append("WARN_AB_SCALE_DRIFT")
            if max_corr > 10.0:
                flags.append("FAIL_CORR_EXPLOSION")
            elif max_corr > 2.0:
                flags.append("WARN_CORR_AMPLIFICATION")
            if rb_rate > 0.50:
                flags.append("FAIL_TRAINING_STALL")
            elif rb_rate > 0.20:
                flags.append("WARN_HIGH_ROLLBACK")

            if any(f.startswith("FAIL_") for f in flags):
                gate_status = "FAIL"
            elif flags:
                gate_status = "PASS_WITH_WARN"
            else:
                gate_status = "PASS"

            summary_rows.append({
                "seed": seed, "data_mode": data_mode, "config": cfg_name,
                "committed_feasible": committed_feasible_steps,
                "rollbacks": rollback_steps,
                "constraint_protected_rate": round((committed_feasible_steps + rollback_steps - silent_violations) / total_mod_steps, 4),
                "silent_violations": silent_violations,
                "activation_rate": round(activated_steps / total_mod_steps, 4),
                "mean_corr_ratio": round(float(np.mean(corr_ratios)) if corr_ratios else 0.0, 4),
                "max_corr_ratio": round(max_corr, 4),
                "eval_loss_init": round(eval_loss_init, 4),
                "eval_loss_after_adam_last": round(eval_after_adam_last, 4),
                "eval_loss_final": round(eval_loss_final, 4),
                "train_loss_init": round(train_loss_init, 4),
                "train_loss_final": round(train_loss_final, 4),
                "final_A_norm": round(final_A_norm, 4),
                "final_B_norm": round(final_B_norm, 4),
                "init_AB_ratio": round(init_AB_ratio, 3),
                "final_AB_ratio": round(final_AB_ratio, 3),
                "max_AB_ratio": round(max_AB_ratio, 3),
                "mean_adam_mom_div": round(float(np.mean(mom_divs)), 4),
                "gate_status": gate_status,
                "flags": ";".join(flags) if flags else "NONE",
            })

    return summary_rows, seed2026_traj


# ============================================================
# Task 4: Strict GL(r) Regression (All 5 Criteria Required)
# ============================================================
def run_task4_glr_strict() -> List[Dict[str, Any]]:
    rng = np.random.default_rng(23115)
    d_out, d_in, r = 32, 32, 6
    B_old = rng.standard_normal((d_out, r)) * 0.25
    A_old = rng.standard_normal((r, d_in)) * 0.25
    B_new = B_old + rng.standard_normal((d_out, r)) * 0.03
    A_new = A_old + rng.standard_normal((r, d_in)) * 0.03
    dW_cand = (B_new @ A_new) - (B_old @ A_old)

    U_b, _, _ = np.linalg.svd(B_new, full_matrices=False)
    P_b = U_b @ U_b.T
    H1 = P_b @ (-dW_cand + 0.25 * rng.standard_normal((d_out, d_in)) * np.linalg.norm(dW_cand) / 32.0)
    H2 = P_b @ (-0.7 * dW_cand + 0.4 * rng.standard_normal((d_out, d_in)) * np.linalg.norm(dW_cand) / 32.0)
    H_list = [H1, H2]

    ref = m5_compute_scale_invariant_correction(B_old, A_old, B_new, A_new, H_list)
    dW_final_ref = (B_new @ ref["A_final"]) - (B_old @ A_old)
    dW_corr_ref = B_new @ ref["delta_A"]
    c_norm_ref = np.array([x["c_normalized"] for x in ref["postcheck_after"]])

    def _make_glr(cond_val: float, orth_only: bool = False, diag_only: bool = False) -> np.ndarray:
        Q1, _ = np.linalg.qr(rng.standard_normal((r, r)))
        Q2, _ = np.linalg.qr(rng.standard_normal((r, r)))
        if orth_only:
            return Q1
        s = np.geomspace(math.sqrt(cond_val), 1.0 / math.sqrt(cond_val), r)
        if diag_only:
            return np.diag(s)
        return Q1 @ np.diag(s) @ Q2.T

    transforms = [
        ("01_orthogonal", _make_glr(1.0, orth_only=True)),
        ("02_diagonal_scale_100", _make_glr(100.0, diag_only=True)),
        ("03_nonorth_glr_cond5", _make_glr(5.0)),
        ("04_glr_cond_10", _make_glr(10.0)),
        ("05_glr_cond_100", _make_glr(100.0)),
        ("06_glr_cond_1000", _make_glr(1000.0)),
        ("07_extreme_scale_1e6", _make_glr(1e6)),
    ]

    rows = []
    for tname, S in transforms:
        S_inv = np.linalg.inv(S)
        cond_S = float(np.linalg.cond(S))
        res_t = m5_compute_scale_invariant_correction(
            B_old @ S, S_inv @ A_old, B_new @ S, S_inv @ A_new, H_list
        )
        rb = res_t["status"] != "PASS_FEASIBLE"
        dW_final_t = ((B_new @ S) @ res_t["A_final"]) - ((B_old @ S) @ (S_inv @ A_old))
        dW_corr_t = (B_new @ S) @ res_t["delta_A"]
        c_norm_t = np.array([x["c_normalized"] for x in res_t["postcheck_after"]])

        rel_dW_final_err = float(np.linalg.norm(dW_final_t - dW_final_ref) / max(1e-30, np.linalg.norm(dW_final_ref)))
        rel_dW_corr_err = float(np.linalg.norm(dW_corr_t - dW_corr_ref) / max(1e-30, np.linalg.norm(dW_corr_ref)))
        max_c_norm_diff = float(np.max(np.abs(c_norm_t - c_norm_ref)))
        fp64_bound = max(1e-12, 1e3 * cond_S * EPS_FP64)

        # ALL FIVE criteria required for COVARIANT_PASS
        covariant_pass = bool(
            res_t["status"] == ref["status"]
            and not rb
            and rel_dW_final_err <= fp64_bound
            and rel_dW_corr_err <= fp64_bound
            and max_c_norm_diff <= fp64_bound
        )
        if covariant_pass:
            verdict = "PASS_COVARIANT"
        elif rb and res_t["status"] == "FAIL_POSTCHECK":
            verdict = "FAIL_FP64_BOUNDARY_SAFE_ROLLBACK"
        else:
            verdict = "FAIL"

        rows.append({
            "transform": tname,
            "cond_S": f"{cond_S:.2e}",
            "ref_status": ref["status"],
            "trans_status": res_t["status"],
            "rollback": rb,
            "rel_dW_final_err": f"{rel_dW_final_err:.3e}",
            "rel_dW_corr_err": f"{rel_dW_corr_err:.3e}",
            "max_per_anchor_c_norm_diff": f"{max_c_norm_diff:.3e}",
            "fp64_bound": f"{fp64_bound:.2e}",
            "verdict": verdict,
        })
    return rows


# ============================================================
# Task 5: CPU Unit Test of Selective Per-Param AdamW Rollback (Items 1, 4, 6, 7)
# ============================================================
def run_task5_selective_opt_unittest() -> Dict[str, Any]:
    """
    Verifies on CPU that a SINGLE shared AdamW optimizer can snapshot and roll back ONLY
    a failing module's per-parameter state dict entries (`opt.state[param]`) without
    altering any other committed module's AdamW state, plus gradient-clearing & grad-accum safety.
    """
    torch.manual_seed(23125)
    d_out, d_in, r = 16, 16, 4
    mods = [
        {"B": torch.nn.Parameter(torch.randn(d_out, r, dtype=torch.float64) * 0.2),
         "A": torch.nn.Parameter(torch.randn(r, d_in, dtype=torch.float64) * 0.2)}
        for _ in range(4)
    ]
    opt = torch.optim.AdamW([p for m in mods for p in (m["B"], m["A"])], lr=1e-2)
    X = torch.randn(8, d_in, dtype=torch.float64)
    Ys = [torch.randn(8, d_out, dtype=torch.float64) for _ in range(4)]

    # Warm-up step 1 so all params have populated exp_avg, exp_avg_sq, step=1
    for i, m in enumerate(mods):
        torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Ys[i]).backward()
    opt.step()
    opt.zero_grad()

    # Snapshot per-param state BEFORE step 2 (keyed directly by Parameter object)
    snap_params = [(m["B"].detach().clone(), m["A"].detach().clone()) for m in mods]
    snap_states = [
        (copy.deepcopy(opt.state[m["B"]]), copy.deepcopy(opt.state[m["A"]]))
        for m in mods
    ]

    # Gradient accumulation (2 micro-batches) -> single optimizer step 2
    for micro in range(2):
        for i, m in enumerate(mods):
            (0.5 * torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Ys[i])).backward()
    opt.step()

    # Simulate module 1 failing M5 -> selective rollback of ONLY module 1's params & opt.state
    fail_idx = 1
    with torch.no_grad():
        mods[fail_idx]["B"].copy_(snap_params[fail_idx][0])
        mods[fail_idx]["A"].copy_(snap_params[fail_idx][1])
    opt.state[mods[fail_idx]["B"]] = copy.deepcopy(snap_states[fail_idx][0])
    opt.state[mods[fail_idx]["A"]] = copy.deepcopy(snap_states[fail_idx][1])
    opt.zero_grad(set_to_none=True)

    # Verify:
    # - Module 1 params & opt.state bit-exact equal to step-1 snapshot (step==1)
    # - Modules 0, 2, 3 params changed & opt.state at step==2 (untouched!)
    # - All .grad cleared (None)
    mod1_param_exact = bool(
        torch.equal(mods[1]["B"], snap_params[1][0]) and torch.equal(mods[1]["A"], snap_params[1][1])
    )
    mod1_state_exact = bool(
        torch.equal(opt.state[mods[1]["A"]]["exp_avg"], snap_states[1][1]["exp_avg"])
        and torch.equal(opt.state[mods[1]["A"]]["exp_avg_sq"], snap_states[1][1]["exp_avg_sq"])
        and opt.state[mods[1]["A"]]["step"].item() == 1
    )
    others_intact = all(
        (not torch.equal(mods[i]["A"], snap_params[i][1]))
        and opt.state[mods[i]["A"]]["step"].item() == 2
        for i in [0, 2, 3]
    )
    grads_cleared = all(m["A"].grad is None and m["B"].grad is None for m in mods)
    return {
        "selective_single_opt_mod1_param_exact": mod1_param_exact,
        "selective_single_opt_mod1_state_exact": mod1_state_exact,
        "other_modules_untouched_step2": others_intact,
        "grads_cleared_after_rollback": grads_cleared,
        "cpu_unit_test_pass": bool(mod1_param_exact and mod1_state_exact and others_intact and grads_cleared),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("[ENV]", json.dumps(get_env_info(), indent=2))

    # Task 1
    t1_rows = run_task1_feasibility_boundaries()
    with open("task1_feasibility_boundaries.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t1_rows[0].keys()))
        w.writeheader()
        w.writerows(t1_rows)
    print(f"[TASK1 FEASIBILITY] pass={sum(x['passed'] for x in t1_rows)}/{len(t1_rows)}")

    # Task 2
    t2_rows, t2_rand = run_task2_qp_strict_audit()
    with open("task2_qp_strict_named_and_scale.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t2_rows[0].keys()))
        w.writeheader()
        w.writerows(t2_rows)
    with open("task2_qp_strict_random200.json", "w", encoding="utf-8") as f:
        json.dump(t2_rand, f, indent=2)
    print(
        f"[TASK2 QP STRICT AND] cases={sum(x['passed'] for x in t2_rows)}/{len(t2_rows)} "
        f"| random200_strict_AND={t2_rand['strict_and_pass']}/200 "
        f"(SLSQP={t2_rand['slsqp_pass']}, LBFGSB={t2_rand['lbfgsb_pass']})"
    )

    # Task 3
    t3_rows, t3_traj = run_task3_fixed_eval_stability()
    with open("task3_fixed_eval_stability_20runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t3_rows[0].keys()))
        w.writeheader()
        w.writerows(t3_rows)
    with open("task3_seed2026_deep_dive.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t3_traj[0].keys()))
        w.writeheader()
        w.writerows(t3_traj)
    n_pass = sum(x["gate_status"] == "PASS" for x in t3_rows)
    n_warn = sum(x["gate_status"] == "PASS_WITH_WARN" for x in t3_rows)
    n_fail = sum(x["gate_status"] == "FAIL" for x in t3_rows)
    tot_sv = sum(x["silent_violations"] for x in t3_rows)
    print(f"[TASK3 FIXED-EVAL] PASS={n_pass}, PASS_WITH_WARN={n_warn}, FAIL={n_fail}, silent_viol={tot_sv}")

    # Task 4
    t4_rows = run_task4_glr_strict()
    with open("task4_glr_strict_regression.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t4_rows[0].keys()))
        w.writeheader()
        w.writerows(t4_rows)
    print(
        f"[TASK4 GL(r) STRICT] PASS_COVARIANT={sum(x['verdict']=='PASS_COVARIANT' for x in t4_rows)}/{len(t4_rows)} "
        f"| SAFE_ROLLBACK={sum(x['verdict']=='FAIL_FP64_BOUNDARY_SAFE_ROLLBACK' for x in t4_rows)}"
    )

    # Task 5 CPU unit test
    t5_res = run_task5_selective_opt_unittest()
    with open("task5_selective_opt_unittest.json", "w", encoding="utf-8") as f:
        json.dump(t5_res, f, indent=2)
    print(f"[TASK5 SELECTIVE OPT CPU UNITTEST] {json.dumps(t5_res)}")

    print(f"[DONE] total_elapsed_sec={time.perf_counter() - t0:.2f}")


if __name__ == "__main__":
    main()
