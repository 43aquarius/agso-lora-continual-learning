#!/usr/bin/env python3
"""
Phase 2.3.11 Independent Verification Suite (CPU-only, synthetic matrices).
Covers:
  - Task 1: Scale-Invariant Per-Anchor Postcheck (7 scales 1e-12..1e12 + degenerate near-zero + 8 B-rank regimes)
  - Task 2: Multi-Module Shared AdamW Atomic Transactions (Bug Repro + Scheme A Global vs Scheme B Per-Module Isolated across 8 scenarios)
  - Task 3: Strengthened Independent QP Reference Validation (SLSQP + L-BFGS-B + Analytical, strict res.success & KKT checks)
  - Task 4: Long-Horizon Multi-Module Stability (5 seeds x 200 steps x 4 modules x 3 anchors x fixed/shifting data x std/ill-cond)
  - Task 5: GL(r) Covariance Regression Audit (orthogonal, diagonal, non-orth, cond 10/100/1000, extreme 1e6)
"""

import copy
import csv
import itertools
import json
import math
import os
import platform
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy
import scipy.optimize as sp_opt
import torch

EPS_FP64 = float(np.finfo(np.float64).eps)  # ~2.220446e-16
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
# Core Dual QP Solver (Strict PSD / Symmetry / Finite / KKT)
# ============================================================
def solve_dual_qp_kkt_strict(
    K_raw: np.ndarray,
    b_raw: np.ndarray,
    sym_tol: float = 1e-8,
    psd_tol: float = 1e-10,
    kkt_tol: float = 1e-8,
) -> Dict[str, Any]:
    """
    Solve min_{lam >= 0} 0.5 * lam^T K lam - b^T lam with explicit validation:
      - Finite check -> FAIL_NUMERICAL
      - Symmetry check -> FAIL_NUMERICAL
      - Explicit PSD check -> FAIL_NON_PSD
      - Active-set KKT enumeration (m <= 10) -> PASS_FEASIBLE or FAIL_INFEASIBLE
    """
    K = np.asarray(K_raw, dtype=np.float64)
    b = np.asarray(b_raw, dtype=np.float64).reshape(-1)
    m = len(b)

    if K.shape != (m, m) or not np.all(np.isfinite(K)) or not np.all(np.isfinite(b)):
        return {"status": "FAIL_NUMERICAL", "lam": np.zeros(m), "min_eig": float("nan"), "obj": float("nan")}

    scale_K = max(1.0, float(np.max(np.abs(K)))) if m > 0 else 1.0
    raw_sym_err = float(np.max(np.abs(K - K.T))) if m > 0 else 0.0
    if raw_sym_err > sym_tol * scale_K:
        return {
            "status": "FAIL_NUMERICAL",
            "lam": np.zeros(m),
            "min_eig": float("nan"),
            "raw_sym_err": raw_sym_err,
            "obj": float("nan"),
        }

    K_sym = 0.5 * (K + K.T)
    eigs = np.linalg.eigvalsh(K_sym) if m > 0 else np.array([0.0])
    min_eig = float(np.min(eigs))
    max_eig = float(np.max(eigs))
    if min_eig < -psd_tol * max(1.0, abs(max_eig)):
        return {
            "status": "FAIL_NON_PSD",
            "lam": np.zeros(m),
            "min_eig": min_eig,
            "max_eig": max_eig,
            "obj": float("nan"),
        }

    num_rank = int(np.sum(eigs > max(1e-12, 1e-12 * max(1.0, max_eig))))
    pos_eigs = eigs[eigs > max(1e-12, 1e-12 * max(1.0, max_eig))]
    k_cond = float(np.max(pos_eigs) / np.min(pos_eigs)) if len(pos_eigs) > 0 else float("inf")

    scale_b = max(1.0, float(np.linalg.norm(b)))
    candidates: List[np.ndarray] = [np.zeros(m, dtype=np.float64)]
    for sz in range(1, m + 1):
        for S in itertools.combinations(range(m), sz):
            idx = list(S)
            K_SS = K_sym[np.ix_(idx, idx)]
            b_S = b[idx]
            try:
                lam_S, _, _, _ = np.linalg.lstsq(K_SS, b_S, rcond=1e-12)
            except np.linalg.LinAlgError:
                continue
            if np.all(np.isfinite(lam_S)) and np.all(lam_S >= -1e-9 * max(1.0, float(np.linalg.norm(lam_S)))):
                lam_full = np.zeros(m, dtype=np.float64)
                lam_full[idx] = np.maximum(lam_S, 0.0)
                candidates.append(lam_full)

    best_lam = None
    best_obj = float("inf")
    best_kkt = None

    for lam in candidates:
        grad = K_sym @ lam - b
        dual_viol = float(max(0.0, np.max(-lam)))
        primal_viol = float(max(0.0, np.max(-grad)))
        comp_viol = float(np.max(np.abs(lam * grad)))
        stat_viol = float(np.max(np.abs(np.where(lam > 1e-11, grad, np.minimum(0.0, grad)))))
        obj = float(0.5 * lam @ (K_sym @ lam) - b @ lam)

        tol_p = kkt_tol * max(1.0, scale_b, scale_K * float(np.linalg.norm(lam)))
        tol_c = kkt_tol * max(1.0, scale_b * float(np.linalg.norm(lam)), scale_b)
        if dual_viol <= 1e-9 and primal_viol <= tol_p and comp_viol <= tol_c and stat_viol <= tol_p:
            if best_lam is None or obj < best_obj - 1e-13 * max(1.0, abs(best_obj)):
                best_obj = obj
                best_lam = lam
                best_kkt = {
                    "primal_viol": primal_viol,
                    "dual_viol": dual_viol,
                    "comp_viol": comp_viol,
                    "stat_viol": stat_viol,
                }

    if best_lam is None:
        return {
            "status": "FAIL_INFEASIBLE",
            "lam": np.zeros(m),
            "min_eig": min_eig,
            "max_eig": max_eig,
            "num_rank": num_rank,
            "K_cond": k_cond,
            "obj": float("nan"),
        }

    return {
        "status": "PASS_FEASIBLE",
        "lam": best_lam,
        "min_eig": min_eig,
        "max_eig": max_eig,
        "num_rank": num_rank,
        "K_cond": k_cond,
        "obj": best_obj,
        **best_kkt,
    }


# ============================================================
# Task 1: Scale-Invariant Per-Anchor Postcheck & M5 Solver
# ============================================================
def evaluate_per_anchor_postcheck(
    B_old: np.ndarray,
    A_old: np.ndarray,
    B_new: np.ndarray,
    A_final: np.ndarray,
    H_list: List[np.ndarray],
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Scale-invariant per-anchor postcheck without any fixed 1.0 floor.
    Returns (overall_status, per_anchor_records).
    Overall status is one of:
      - PASS_FEASIBLE
      - FAIL_POSTCHECK
      - FAIL_NUMERICAL_UNDECIDABLE
    """
    W_old = B_old @ A_old
    W_new = B_new @ A_final
    dW = W_new - W_old

    if not np.all(np.isfinite(dW)):
        return "FAIL_NUMERICAL_UNDECIDABLE", []

    norm_dW = float(np.linalg.norm(dW))
    norm_W_sum = float(np.linalg.norm(W_old) + np.linalg.norm(W_new))
    d_out, d_in = dW.shape
    dim_factor = math.sqrt(float(d_out * d_in))

    records: List[Dict[str, Any]] = []
    overall = "PASS_FEASIBLE"

    for s_idx, H_s in enumerate(H_list):
        if not np.all(np.isfinite(H_s)):
            records.append({
                "anchor_idx": s_idx,
                "c_abs": float("nan"),
                "c_normalized": float("nan"),
                "c_scale": float("nan"),
                "postcheck_tol_abs": float("nan"),
                "postcheck_tol_rel": float("nan"),
                "kappa_cancel": float("nan"),
                "postcheck_status": "FAIL_NUMERICAL_UNDECIDABLE",
            })
            overall = "FAIL_NUMERICAL_UNDECIDABLE"
            continue

        max_dW = float(np.max(np.abs(dW)))
        max_H = float(np.max(np.abs(H_s)))
        norm_H = float(np.linalg.norm(H_s))
        c_abs = float(np.sum(dW * H_s))

        # Regime 1: Exact zeros (checked via max-abs, immune to squaring underflow!)
        if max_dW == 0.0 and max_H == 0.0:
            records.append({
                "anchor_idx": s_idx,
                "c_abs": 0.0,
                "c_normalized": 0.0,
                "c_scale": 0.0,
                "postcheck_tol_abs": 0.0,
                "postcheck_tol_rel": 0.0,
                "kappa_cancel": 1.0,
                "postcheck_status": "PASS_TRIVIAL_ZERO",
            })
            continue
        if max_H == 0.0:
            records.append({
                "anchor_idx": s_idx,
                "c_abs": 0.0,
                "c_normalized": 0.0,
                "c_scale": 0.0,
                "postcheck_tol_abs": 0.0,
                "postcheck_tol_rel": 0.0,
                "kappa_cancel": 1.0,
                "postcheck_status": "PASS_ZERO_ANCHOR",
            })
            continue
        if max_dW == 0.0:
            # Check whether dW == 0 came from exact zero difference or subnormal underflow
            if norm_W_sum > 0.0 and (W_new.shape == W_old.shape) and not np.array_equal(W_new, W_old):
                st = "FAIL_NUMERICAL_UNDECIDABLE"
                overall = st
            else:
                st = "PASS_ZERO_UPDATE"
            records.append({
                "anchor_idx": s_idx,
                "c_abs": 0.0,
                "c_normalized": 0.0,
                "c_scale": 0.0,
                "postcheck_tol_abs": 0.0,
                "postcheck_tol_rel": 0.0,
                "kappa_cancel": 1.0,
                "postcheck_status": st,
            })
            continue

        # Regime 2: Subnormal / underflow non-zero norms -> numerically undecidable
        c_scale = norm_dW * norm_H
        if norm_dW <= UNDERFLOW_FLOOR or norm_H <= UNDERFLOW_FLOOR or c_scale <= UNDERFLOW_FLOOR or not math.isfinite(c_scale):
            records.append({
                "anchor_idx": s_idx,
                "c_abs": c_abs,
                "c_normalized": float("nan"),
                "c_scale": c_scale,
                "postcheck_tol_abs": float("nan"),
                "postcheck_tol_rel": float("nan"),
                "kappa_cancel": float("inf"),
                "postcheck_status": "FAIL_NUMERICAL_UNDECIDABLE",
            })
            overall = "FAIL_NUMERICAL_UNDECIDABLE"
            continue

        # Regime 3: Regular finite scale -> FP64 rounding error bound with cancellation guard
        c_norm = c_abs / c_scale
        kappa_cancel = max(1.0, norm_W_sum / norm_dW)

        # If catastrophic cancellation eats more than 10 digits of FP64 precision (kappa_cancel * eps > 1e-6),
        # the sign of c_abs is numerically undecidable -> NEVER auto-PASS!
        if kappa_cancel * EPS_FP64 > 1e-6:
            records.append({
                "anchor_idx": s_idx,
                "c_abs": c_abs,
                "c_normalized": c_norm,
                "c_scale": c_scale,
                "postcheck_tol_abs": float("nan"),
                "postcheck_tol_rel": float("nan"),
                "kappa_cancel": kappa_cancel,
                "postcheck_status": "FAIL_NUMERICAL_UNDECIDABLE",
            })
            overall = "FAIL_NUMERICAL_UNDECIDABLE"
            continue

        # Grounded FP64 relative tolerance: 64 * eps_fp64 * sqrt(d_out * d_in) * kappa_cancel, bounded in [1e-12, 1e-9]
        tol_rel = min(1e-9, max(1e-12, 64.0 * EPS_FP64 * dim_factor * kappa_cancel))
        tol_abs = tol_rel * c_scale

        if c_norm >= -tol_rel:
            st = "PASS_FEASIBLE"
        else:
            st = "FAIL_POSTCHECK"
            if overall == "PASS_FEASIBLE":
                overall = "FAIL_POSTCHECK"

        records.append({
            "anchor_idx": s_idx,
            "c_abs": c_abs,
            "c_normalized": c_norm,
            "c_scale": c_scale,
            "postcheck_tol_abs": tol_abs,
            "postcheck_tol_rel": tol_rel,
            "kappa_cancel": kappa_cancel,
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
    inject_fault: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Scale-invariant M5 Post-AdamW solver using direct thin SVD of B_new and
    normalized Dual QP (unit-diagonal K_hat, O(1) b_hat).
    Does NOT mutate tensors; returns candidate A_final, status, and full diagnostics.
    """
    B_old = np.asarray(B_old, dtype=np.float64)
    A_old = np.asarray(A_old, dtype=np.float64)
    B_new = np.asarray(B_new, dtype=np.float64)
    A_new = np.asarray(A_new, dtype=np.float64)
    H_list = [np.asarray(H, dtype=np.float64) for H in H_list]
    m = len(H_list)

    if not (np.all(np.isfinite(B_old)) and np.all(np.isfinite(A_old))
            and np.all(np.isfinite(B_new)) and np.all(np.isfinite(A_new))):
        return {
            "status": "FAIL_NUMERICAL",
            "activated": False,
            "A_final": A_old.copy(),
            "delta_A": np.zeros_like(A_old),
            "postcheck_before": [],
            "postcheck_after": [],
            "unrep_max": float("nan"),
            "B_num_rank": 0,
            "K_num_rank": 0,
            "K_cond": float("nan"),
            "lam": [0.0] * m,
            "corr_norm_W": 0.0,
            "cand_norm_W": float("nan"),
            "corr_to_cand_ratio": 0.0,
        }

    # 1. Scale-invariant pre-check on candidate update
    pre_status, pre_recs = evaluate_per_anchor_postcheck(B_old, A_old, B_new, A_new, H_list)
    dW_cand = (B_new @ A_new) - (B_old @ A_old)
    cand_norm_W = float(np.linalg.norm(dW_cand))

    # Compute SVD of B_new for unrepresentable diagnostics & direct-SVD solver
    try:
        U_b, s_b, Vt_b = np.linalg.svd(B_new, full_matrices=False)
    except np.linalg.LinAlgError:
        return {
            "status": "FAIL_NUMERICAL",
            "activated": False,
            "A_final": A_old.copy(),
            "delta_A": np.zeros_like(A_old),
            "postcheck_before": pre_recs,
            "postcheck_after": pre_recs,
            "unrep_max": 1.0,
            "B_num_rank": 0,
            "K_num_rank": 0,
            "K_cond": float("nan"),
            "lam": [0.0] * m,
            "corr_norm_W": 0.0,
            "cand_norm_W": cand_norm_W,
            "corr_to_cand_ratio": 0.0,
        }

    s_max = float(s_b[0]) if len(s_b) > 0 else 0.0
    if s_max <= UNDERFLOW_FLOOR:
        r_eff = 0
        U_r = np.zeros((B_new.shape[0], 0), dtype=np.float64)
        s_r = np.zeros((0,), dtype=np.float64)
        Vt_r = np.zeros((0, B_new.shape[1]), dtype=np.float64)
    else:
        mask = s_b > rank_rtol * s_max
        r_eff = int(np.sum(mask))
        U_r = U_b[:, mask]
        s_r = s_b[mask]
        Vt_r = Vt_b[mask, :]

    # Compute per-anchor projections Z_s = U_r^T H_s and unrepresentable fractions
    Z_list: List[np.ndarray] = []
    unrep_fracs: List[float] = []
    for H_s in H_list:
        norm_H = float(np.linalg.norm(H_s))
        if r_eff == 0:
            Z_s = np.zeros((0, H_s.shape[1]), dtype=np.float64)
            unrep_fracs.append(1.0 if norm_H > 0.0 else 0.0)
        else:
            Z_s = U_r.T @ H_s
            norm_Z = float(np.linalg.norm(Z_s))
            if norm_H > UNDERFLOW_FLOOR:
                rem = max(0.0, 1.0 - (norm_Z / norm_H) ** 2)
                unrep_fracs.append(math.sqrt(rem))
            else:
                unrep_fracs.append(0.0)
        Z_list.append(Z_s)
    unrep_max = max(unrep_fracs) if unrep_fracs else 0.0

    # Fault injection hook for Task 2 testing
    if inject_fault == "FAIL_NON_PSD":
        qp_bad = solve_dual_qp_kkt_strict(np.array([[-1.0]]), np.array([-1.0]))
        return {
            "status": qp_bad["status"],
            "activated": False,
            "A_final": A_old.copy(),
            "delta_A": np.zeros_like(A_old),
            "postcheck_before": pre_recs,
            "postcheck_after": pre_recs,
            "unrep_max": unrep_max,
            "B_num_rank": r_eff,
            "K_num_rank": 0,
            "K_cond": float("nan"),
            "lam": [0.0] * m,
            "corr_norm_W": 0.0,
            "cand_norm_W": cand_norm_W,
            "corr_to_cand_ratio": 0.0,
        }

    # If pre-check is undecidable, fail safely (never auto-PASS)
    if pre_status == "FAIL_NUMERICAL_UNDECIDABLE":
        return {
            "status": "FAIL_NUMERICAL_UNDECIDABLE",
            "activated": False,
            "A_final": A_old.copy(),
            "delta_A": np.zeros_like(A_old),
            "postcheck_before": pre_recs,
            "postcheck_after": pre_recs,
            "unrep_max": unrep_max,
            "B_num_rank": r_eff,
            "K_num_rank": 0,
            "K_cond": float("nan"),
            "lam": [0.0] * m,
            "corr_norm_W": 0.0,
            "cand_norm_W": cand_norm_W,
            "corr_to_cand_ratio": 0.0,
        }

    # If already feasible on every anchor (under scale-invariant tolerance), no correction needed
    if pre_status == "PASS_FEASIBLE" and inject_fault != "FAIL_POSTCHECK":
        return {
            "status": "PASS_FEASIBLE",
            "activated": False,
            "A_final": A_new.copy(),
            "delta_A": np.zeros_like(A_new),
            "postcheck_before": pre_recs,
            "postcheck_after": pre_recs,
            "unrep_max": unrep_max,
            "B_num_rank": r_eff,
            "K_num_rank": 0,
            "K_cond": 1.0,
            "lam": [0.0] * m,
            "corr_norm_W": 0.0,
            "cand_norm_W": cand_norm_W,
            "corr_to_cand_ratio": 0.0,
        }

    # Constraint is violated! Check if B_new is completely rank-deficient
    if r_eff == 0:
        return {
            "status": "FAIL_RANK_DEFICIENT",
            "activated": False,
            "A_final": A_old.copy(),
            "delta_A": np.zeros_like(A_old),
            "postcheck_before": pre_recs,
            "postcheck_after": pre_recs,
            "unrep_max": unrep_max,
            "B_num_rank": 0,
            "K_num_rank": 0,
            "K_cond": float("inf"),
            "lam": [0.0] * m,
            "corr_norm_W": 0.0,
            "cand_norm_W": cand_norm_W,
            "corr_to_cand_ratio": 0.0,
        }

    # Check if any violated anchor is completely unrepresentable (||Z_s|| / ||H_s|| <= 1e-12)
    z_norms = [float(np.linalg.norm(Z_s)) for Z_s in Z_list]
    h_norms = [float(np.linalg.norm(H_s)) for H_s in H_list]
    for s_idx, rec in enumerate(pre_recs):
        if rec["postcheck_status"] == "FAIL_POSTCHECK":
            if h_norms[s_idx] > UNDERFLOW_FLOOR and z_norms[s_idx] <= 1e-12 * h_norms[s_idx]:
                return {
                    "status": "FAIL_INFEASIBLE",
                    "activated": False,
                    "A_final": A_old.copy(),
                    "delta_A": np.zeros_like(A_old),
                    "postcheck_before": pre_recs,
                    "postcheck_after": pre_recs,
                    "unrep_max": unrep_max,
                    "B_num_rank": r_eff,
                    "K_num_rank": 0,
                    "K_cond": float("inf"),
                    "lam": [0.0] * m,
                    "corr_norm_W": 0.0,
                    "cand_norm_W": cand_norm_W,
                    "corr_to_cand_ratio": 0.0,
                }

    # Build scale-normalized Dual QP over representable anchors (z_norms > 1e-12 * h_norms)
    active_indices = [
        i for i in range(m)
        if h_norms[i] > UNDERFLOW_FLOOR and z_norms[i] > 1e-12 * h_norms[i]
    ]
    if not active_indices or cand_norm_W <= UNDERFLOW_FLOOR:
        return {
            "status": "FAIL_INFEASIBLE",
            "activated": False,
            "A_final": A_old.copy(),
            "delta_A": np.zeros_like(A_old),
            "postcheck_before": pre_recs,
            "postcheck_after": pre_recs,
            "unrep_max": unrep_max,
            "B_num_rank": r_eff,
            "K_num_rank": 0,
            "K_cond": float("inf"),
            "lam": [0.0] * m,
            "corr_norm_W": 0.0,
            "cand_norm_W": cand_norm_W,
            "corr_to_cand_ratio": 0.0,
        }

    m_act = len(active_indices)
    Z_hat = [Z_list[i] / z_norms[i] for i in active_indices]
    K_hat = np.zeros((m_act, m_act), dtype=np.float64)
    b_hat = np.zeros(m_act, dtype=np.float64)
    for a_i, orig_i in enumerate(active_indices):
        b_hat[a_i] = -pre_recs[orig_i]["c_abs"] / (z_norms[orig_i] * cand_norm_W)
        for a_j in range(m_act):
            K_hat[a_i, a_j] = float(np.sum(Z_hat[a_i] * Z_hat[a_j]))

    qp_res = solve_dual_qp_kkt_strict(K_hat, b_hat)
    if qp_res["status"] != "PASS_FEASIBLE":
        return {
            "status": qp_res["status"],
            "activated": False,
            "A_final": A_old.copy(),
            "delta_A": np.zeros_like(A_old),
            "postcheck_before": pre_recs,
            "postcheck_after": pre_recs,
            "unrep_max": unrep_max,
            "B_num_rank": r_eff,
            "K_num_rank": qp_res.get("num_rank", 0),
            "K_cond": qp_res.get("K_cond", float("nan")),
            "lam": [0.0] * m,
            "corr_norm_W": 0.0,
            "cand_norm_W": cand_norm_W,
            "corr_to_cand_ratio": 0.0,
        }

    lam_hat = qp_res["lam"]
    lam_full = [0.0] * m
    Y_sum = np.zeros_like(Z_list[active_indices[0]])
    for a_i, orig_i in enumerate(active_indices):
        lam_full[orig_i] = float(lam_hat[a_i] * cand_norm_W / z_norms[orig_i])
        Y_sum += (lam_hat[a_i] * cand_norm_W) * Z_hat[a_i]

    # Map back via truncated SVD pseudoinverse: delta_A = V_r diag(1/s_r) Y_sum
    delta_A = Vt_r.T @ (Y_sum / s_r[:, None])
    if inject_fault == "FAIL_POSTCHECK":
        # Deliberately zero out correction to test postcheck failure & rollback
        delta_A = np.zeros_like(delta_A)

    A_final = A_new + delta_A
    corr_norm_W = float(np.linalg.norm(B_new @ delta_A))
    corr_ratio = corr_norm_W / cand_norm_W if cand_norm_W > UNDERFLOW_FLOOR else 0.0

    # Direct scale-invariant post-correction check
    post_status, post_recs = evaluate_per_anchor_postcheck(B_old, A_old, B_new, A_final, H_list)
    if post_status != "PASS_FEASIBLE":
        return {
            "status": post_status,
            "activated": False,
            "A_final": A_old.copy(),
            "delta_A": np.zeros_like(A_old),
            "postcheck_before": pre_recs,
            "postcheck_after": post_recs,
            "unrep_max": unrep_max,
            "B_num_rank": r_eff,
            "K_num_rank": qp_res["num_rank"],
            "K_cond": qp_res["K_cond"],
            "lam": lam_full,
            "corr_norm_W": corr_norm_W,
            "cand_norm_W": cand_norm_W,
            "corr_to_cand_ratio": corr_ratio,
        }

    return {
        "status": "PASS_FEASIBLE",
        "activated": True,
        "A_final": A_final,
        "delta_A": delta_A,
        "postcheck_before": pre_recs,
        "postcheck_after": post_recs,
        "unrep_max": unrep_max,
        "B_num_rank": r_eff,
        "K_num_rank": qp_res["num_rank"],
        "K_cond": qp_res["K_cond"],
        "lam": lam_full,
        "corr_norm_W": corr_norm_W,
        "cand_norm_W": cand_norm_W,
        "corr_to_cand_ratio": corr_ratio,
    }


def run_task1_scale_invariant_postcheck() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = np.random.default_rng(23111)
    d_out, d_in, r = 32, 32, 8
    B_base = rng.standard_normal((d_out, r)) * 0.2
    A_base = rng.standard_normal((r, d_in)) * 0.2
    dB_base = rng.standard_normal((d_out, r)) * 0.02
    dA_base = rng.standard_normal((r, d_in)) * 0.02
    B_new_base = B_base + dB_base
    A_new_base = A_base + dA_base
    dW_base = (B_new_base @ A_new_base) - (B_base @ A_base)

    # Construct 2 representable conflicting anchors H1, H2
    U_b, _, _ = np.linalg.svd(B_new_base, full_matrices=False)
    P_b = U_b @ U_b.T
    H1_base = P_b @ (-dW_base + 0.3 * rng.standard_normal((d_out, d_in)) * np.linalg.norm(dW_base) / 32.0)
    H2_base = P_b @ (-0.6 * dW_base + 0.5 * rng.standard_normal((d_out, d_in)) * np.linalg.norm(dW_base) / 32.0)

    # 1A: 7 scale transforms on the exact same mathematical problem
    scales = [1.0, 1e-12, 1e-10, 1e-6, 1e6, 1e10, 1e12]
    scale_rows = []
    ref_corr_ratio = None
    for sc in scales:
        # Scale B by sc, H by sc (so c_abs scales by sc^2, up to 1e-24 .. 1e+24!)
        res = m5_compute_scale_invariant_correction(
            B_base * sc, A_base, B_new_base * sc, A_new_base, [H1_base * sc, H2_base * sc]
        )
        if ref_corr_ratio is None:
            ref_corr_ratio = res["corr_to_cand_ratio"]
        min_before_abs = min(x["c_abs"] for x in res["postcheck_before"])
        min_before_norm = min(x["c_normalized"] for x in res["postcheck_before"])
        min_after_abs = min(x["c_abs"] for x in res["postcheck_after"])
        min_after_norm = min(x["c_normalized"] for x in res["postcheck_after"])
        max_tol_rel = max(x["postcheck_tol_rel"] for x in res["postcheck_after"])
        max_tol_abs = max(x["postcheck_tol_abs"] for x in res["postcheck_after"])
        c_scale_0 = res["postcheck_after"][0]["c_scale"]
        ratio_diff = abs(res["corr_to_cand_ratio"] - ref_corr_ratio)
        passed = (
            res["status"] == "PASS_FEASIBLE"
            and res["activated"] is True
            and min_after_norm >= -max_tol_rel
            and ratio_diff <= 1e-11
        )
        scale_rows.append({
            "scale": f"{sc:.0e}",
            "status": res["status"],
            "activated": res["activated"],
            "min_c_abs_before": f"{min_before_abs:.3e}",
            "min_c_norm_before": f"{min_before_norm:.6f}",
            "min_c_abs_after": f"{min_after_abs:.3e}",
            "min_c_norm_after": f"{min_after_norm:.3e}",
            "c_scale_anchor0": f"{c_scale_0:.3e}",
            "postcheck_tol_abs": f"{max_tol_abs:.3e}",
            "postcheck_tol_rel": f"{max_tol_rel:.3e}",
            "corr_to_cand_ratio": f"{res['corr_to_cand_ratio']:.12f}",
            "ratio_diff_vs_1x": f"{ratio_diff:.2e}",
            "rollback": res["status"] != "PASS_FEASIBLE",
            "passed": passed,
        })

    # 1B: Degenerate / near-zero / cancellation boundary tests
    deg_rows = []
    deg_cases = [
        ("zero_update", B_base, A_base, B_base, A_base, [H1_base], "PASS_FEASIBLE"),
        ("zero_anchor", B_base, A_base, B_new_base, A_new_base, [np.zeros_like(H1_base)], "PASS_FEASIBLE"),
        ("both_zero", B_base, A_base, B_base, A_base, [np.zeros_like(H1_base)], "PASS_FEASIBLE"),
        ("subnormal_anchor_1e310", B_base, A_base, B_new_base, A_new_base, [H1_base * 1e-310], "FAIL_NUMERICAL_UNDECIDABLE"),
        ("catastrophic_cancellation_1e12", B_base, A_base, B_base, A_base + dA_base * 1e-13, [H1_base], "FAIL_NUMERICAL_UNDECIDABLE"),
        ("exact_opposite_zero_output", B_base, A_base, B_new_base, A_new_base, [-dW_base], "FAIL_NUMERICAL_UNDECIDABLE"),
    ]
    for name, Bo, Ao, Bn, An, Hs, exp_st in deg_cases:
        res = m5_compute_scale_invariant_correction(Bo, Ao, Bn, An, Hs)
        st0 = res["postcheck_after"][0]["postcheck_status"] if res["postcheck_after"] else res["status"]
        deg_rows.append({
            "case": name,
            "expected_status": exp_st,
            "actual_status": res["status"],
            "anchor0_postcheck_status": st0,
            "rollback": res["status"] != "PASS_FEASIBLE",
            "passed": bool(res["status"] == exp_st),
        })

    # 1C: All 8 B rank/conditioning regimes from Phase 2.3.10
    U0, _, Vt0 = np.linalg.svd(rng.standard_normal((d_out, r)), full_matrices=False)
    regimes = [
        ("01_full_rank", U0 @ np.diag(np.linspace(1.0, 0.5, r)) @ Vt0, "PASS_FEASIBLE", True),
        ("02_near_rank_def_1e11", U0 @ np.diag([1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 1e-11, 1e-11]) @ Vt0, "PASS_FEASIBLE", True),
        ("03_exact_rank4", U0 @ np.diag([1.0, 0.8, 0.5, 0.3, 0.0, 0.0, 0.0, 0.0]) @ Vt0, "PASS_FEASIBLE", True),
        ("04_zero_B", np.zeros((d_out, r)), "FAIL_RANK_DEFICIENT", False),
        ("05_tiny_B_1e10", (U0 @ np.diag(np.linspace(1.0, 0.5, r)) @ Vt0) * 1e-10, "PASS_FEASIBLE", True),
        ("06_huge_B_1e6", (U0 @ np.diag(np.linspace(1.0, 0.5, r)) @ Vt0) * 1e6, "PASS_FEASIBLE", True),
        ("07_nonuniform_cols_1e8", U0 @ np.diag([1e4, 1e3, 1e2, 1e1, 1.0, 1e-1, 1e-2, 1e-4]) @ Vt0, "PASS_FEASIBLE", True),
        ("08_high_cond_1e6", U0 @ np.diag(np.geomspace(1.0, 1e-6, r)) @ Vt0, "PASS_FEASIBLE", True),
    ]
    rank_rows = []
    for rname, B_mat, exp_st, exp_act in regimes:
        Bo = B_mat.copy()
        Bn = B_mat.copy()
        Ao = rng.standard_normal((r, d_in)) * 0.1
        An = Ao + rng.standard_normal((r, d_in)) * 0.02
        dW_c = (Bn @ An) - (Bo @ Ao)
        if rname == "04_zero_B":
            # Make Bo non-zero so dW_c = -Bo @ Ao is non-zero while Bn = 0!
            Bo = U0 @ np.diag(np.linspace(1.0, 0.5, r)) @ Vt0 * 0.1
            dW_c = (Bn @ An) - (Bo @ Ao)
            H_reg = -dW_c
        else:
            Ur_t, s_t, _ = np.linalg.svd(Bn, full_matrices=False)
            Ur_t = Ur_t[:, s_t > 1e-12 * s_t[0]]
            P_t = Ur_t @ Ur_t.T
            orth_n = P_t @ rng.standard_normal((d_out, d_in))
            orth_n = orth_n / max(1e-30, float(np.linalg.norm(orth_n))) * float(np.linalg.norm(dW_c))
            H_reg = P_t @ (-dW_c + 0.6 * orth_n)
        res = m5_compute_scale_invariant_correction(Bo, Ao, Bn, An, [H_reg])
        min_b_abs = res["postcheck_before"][0]["c_abs"]
        min_b_norm = res["postcheck_before"][0]["c_normalized"]
        min_a_abs = res["postcheck_after"][0]["c_abs"]
        min_a_norm = res["postcheck_after"][0]["c_normalized"]
        tol_rel = res["postcheck_after"][0]["postcheck_tol_rel"]
        ok = (
            res["status"] == exp_st
            and res["activated"] == exp_act
            and (exp_st != "PASS_FEASIBLE" or min_a_norm >= -tol_rel)
        )
        rank_rows.append({
            "regime": rname,
            "B_rank": res["B_num_rank"],
            "expected": exp_st,
            "actual": res["status"],
            "activated": res["activated"],
            "c_abs_before": f"{min_b_abs:.3e}",
            "c_norm_before": f"{min_b_norm:.6f}",
            "c_abs_after": f"{min_a_abs:.3e}",
            "c_norm_after": f"{min_a_norm:.3e}",
            "tol_rel": f"{tol_rel:.2e}",
            "rollback": res["status"] != "PASS_FEASIBLE",
            "passed": ok,
        })

    return scale_rows, deg_rows, rank_rows


# ============================================================
# Task 2: Multi-Module Shared AdamW Atomic Transactions
# ============================================================
def _state_dict_equal(sd1: Dict[str, Any], sd2: Dict[str, Any]) -> bool:
    if set(sd1.keys()) != set(sd2.keys()):
        return False
    if sd1["param_groups"] != sd2["param_groups"]:
        return False
    st1, st2 = sd1["state"], sd2["state"]
    if set(st1.keys()) != set(st2.keys()):
        return False
    for k in st1:
        if set(st1[k].keys()) != set(st2[k].keys()):
            return False
        for field in st1[k]:
            v1, v2 = st1[k][field], st2[k][field]
            if isinstance(v1, torch.Tensor):
                if not torch.equal(v1, v2):
                    return False
            else:
                if v1 != v2:
                    return False
    return True


def _param_state_equal(opt: torch.optim.Optimizer, param: torch.nn.Parameter, snap_state: Dict[str, Any]) -> bool:
    cur = opt.state.get(param, {})
    if set(cur.keys()) != set(snap_state.keys()):
        return False
    for k in cur:
        v1, v2 = cur[k], snap_state[k]
        if isinstance(v1, torch.Tensor):
            if not torch.equal(v1, v2):
                return False
        else:
            if v1 != v2:
                return False
    return True


def _estimate_bytes(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(_estimate_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_estimate_bytes(v) for v in obj)
    return 0


def run_task2_multimodule_transactions() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Tests:
      0) Explicit reproduction of Phase 2.3.10 shared-optimizer mismatch bug
      1..8) All 8 required multi-module scenarios under BOTH:
         - Scheme A: Global Step Transaction (single shared AdamW, all-or-nothing rollback)
         - Scheme B: Per-Module Isolated Transaction (independent AdamW per module, selective rollback)
    """
    d_out, d_in, r = 24, 24, 6
    n_mod = 4

    def _build_problem(seed: int, fail_specs: Dict[int, str]):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        mods = []
        for i in range(n_mod):
            B = torch.nn.Parameter(torch.randn(d_out, r, dtype=torch.float64) * 0.2)
            A = torch.nn.Parameter(torch.randn(r, d_in, dtype=torch.float64) * 0.2)
            # Warm-up 1 step so AdamW state (exp_avg, exp_avg_sq, step) is populated
            mods.append({"id": f"layer_{8+i}.q_proj", "B": B, "A": A})
        # Target & gradients
        X = torch.randn(8, d_in, dtype=torch.float64)
        Y_targets = [torch.randn(8, d_out, dtype=torch.float64) for _ in range(n_mod)]
        return mods, X, Y_targets, rng

    def _make_anchors(mods, B_olds, A_olds, B_news, A_news, fail_specs, rng):
        H_all = []
        for i in range(n_mod):
            dW_c = (B_news[i] @ A_news[i]) - (B_olds[i] @ A_olds[i])
            spec = fail_specs.get(i, "OK")
            if spec == "FAIL_INFEASIBLE":
                # Construct anchor H strictly orthogonal to col(B_new) with <dW_c, H> < 0
                U_b, _, _ = np.linalg.svd(B_news[i], full_matrices=False)
                P_perp = np.eye(d_out) - U_b @ U_b.T
                H_unrep = P_perp @ (-dW_c)
                if np.linalg.norm(H_unrep) < 1e-12:
                    # Force non-zero projection by making dW_c have a component in P_perp
                    H_unrep = P_perp @ rng.standard_normal((d_out, d_in))
                    if float(np.sum(dW_c * H_unrep)) > 0:
                        H_unrep = -H_unrep
                H_all.append([H_unrep])
            elif spec == "FAIL_RANK_DEFICIENT":
                H_all.append([-dW_c])
            else:
                U_b, _, _ = np.linalg.svd(B_news[i], full_matrices=False)
                H_rep = (U_b @ U_b.T) @ (-dW_c)
                H_all.append([H_rep])
        return H_all

    # --- 0. Bug Reproduction: Naive Shared Optimizer (Phase 2.3.10 flaw) ---
    mods_b, X_b, Y_b, rng_b = _build_problem(23112, {1: "FAIL_INFEASIBLE"})
    opt_b = torch.optim.AdamW([p for m in mods_b for p in (m["B"], m["A"])], lr=1e-2)
    # Warm-up step 0
    for i, m in enumerate(mods_b):
        loss = torch.nn.functional.mse_loss(X_b @ (m["B"] @ m["A"]).T, Y_b[i])
        loss.backward()
    opt_b.step()
    opt_b.zero_grad()

    snap_B_b = [m["B"].detach().clone() for m in mods_b]
    snap_A_b = [m["A"].detach().clone() for m in mods_b]
    snap_opt_b = copy.deepcopy(opt_b.state_dict())

    for i, m in enumerate(mods_b):
        loss = torch.nn.functional.mse_loss(X_b @ (m["B"] @ m["A"]).T, Y_b[i])
        loss.backward()
    opt_b.step()
    opt_b.zero_grad()

    H_b = _make_anchors(
        mods_b,
        [t.numpy() for t in snap_B_b], [t.numpy() for t in snap_A_b],
        [m["B"].detach().numpy() for m in mods_b], [m["A"].detach().numpy() for m in mods_b],
        {1: "FAIL_INFEASIBLE"}, rng_b,
    )
    # Naive per-module loop sharing snap_opt_b
    for i, m in enumerate(mods_b):
        res = m5_compute_scale_invariant_correction(
            snap_B_b[i].numpy(), snap_A_b[i].numpy(),
            m["B"].detach().numpy(), m["A"].detach().numpy(), H_b[i],
        )
        if res["status"] == "PASS_FEASIBLE":
            with torch.no_grad():
                m["A"].copy_(torch.from_numpy(res["A_final"]))
        else:
            with torch.no_grad():
                m["A"].copy_(snap_A_b[i])
                m["B"].copy_(snap_B_b[i])
            opt_b.load_state_dict(copy.deepcopy(snap_opt_b))  # BUG: overwrites module 0's AdamW state!

    mod0_param_changed = not torch.equal(mods_b[0]["A"], snap_A_b[0])
    mod0_opt_reverted = _param_state_equal(opt_b, mods_b[0]["A"], copy.deepcopy(snap_opt_b["state"][1]))
    bug_repro_info = {
        "mod0_param_changed": bool(mod0_param_changed),
        "mod0_opt_reverted_to_old": bool(mod0_opt_reverted),
        "bug_reproduced": bool(mod0_param_changed and mod0_opt_reverted),
    }

    # --- 1..8. Compare Scheme A (Global Transaction) vs Scheme B (Per-Module Isolated) ---
    scenarios = [
        ("01_all_4_pass", {}),
        ("02_first_fails", {0: "FAIL_INFEASIBLE"}),
        ("03_second_fails", {1: "FAIL_INFEASIBLE"}),
        ("04_last_fails", {3: "FAIL_INFEASIBLE"}),
        ("05_multi_consecutive_fail", {1: "FAIL_INFEASIBLE", 2: "FAIL_INFEASIBLE"}),
        ("06_qp_fail", {2: "FAIL_NON_PSD"}),
        ("07_postcheck_fail", {2: "FAIL_POSTCHECK"}),
        ("08_rank_deficient", {2: "FAIL_RANK_DEFICIENT"}),
    ]

    rows = []
    scheme_perf = {"A_global": {"time_ms": [], "snap_bytes": []}, "B_isolated": {"time_ms": [], "snap_bytes": []}}

    for sc_name, fail_specs in scenarios:
        for scheme in ["A_global", "B_isolated"]:
            mods, X, Y_targets, rng = _build_problem(23112, fail_specs)
            if scheme == "A_global":
                opt_shared = torch.optim.AdamW([p for m in mods for p in (m["B"], m["A"])], lr=1e-2)
                for i, m in enumerate(mods):
                    torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Y_targets[i]).backward()
                opt_shared.step()
                opt_shared.zero_grad()
            else:
                opts_iso = [torch.optim.AdamW([m["B"], m["A"]], lr=1e-2) for m in mods]
                for i, m in enumerate(mods):
                    torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Y_targets[i]).backward()
                    opts_iso[i].step()
                    opts_iso[i].zero_grad()

            t0 = time.perf_counter()
            # Snapshot BEFORE step
            snap_B = [m["B"].detach().clone() for m in mods]
            snap_A = [m["A"].detach().clone() for m in mods]
            if scheme == "A_global":
                snap_opt = copy.deepcopy(opt_shared.state_dict())
                snap_bytes = _estimate_bytes(snap_B) + _estimate_bytes(snap_A) + _estimate_bytes(snap_opt)
            else:
                snap_opts = [copy.deepcopy(o.state_dict()) for o in opts_iso]
                snap_bytes = _estimate_bytes(snap_B) + _estimate_bytes(snap_A) + _estimate_bytes(snap_opts)

            # Backward + AdamW candidate step
            for i, m in enumerate(mods):
                torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Y_targets[i]).backward()
            if scheme == "A_global":
                opt_shared.step()
                opt_shared.zero_grad()
            else:
                for o in opts_iso:
                    o.step()
                    o.zero_grad()

            # Inject rank-deficient B_new = 0 if requested
            for i, spec in fail_specs.items():
                if spec == "FAIL_RANK_DEFICIENT":
                    with torch.no_grad():
                        mods[i]["B"].zero_()

            H_all = _make_anchors(
                mods,
                [t.numpy() for t in snap_B], [t.numpy() for t in snap_A],
                [m["B"].detach().numpy() for m in mods], [m["A"].detach().numpy() for m in mods],
                fail_specs, rng,
            )

            # Run M5 per module (compute only, no commit yet for Scheme A)
            results = []
            for i, m in enumerate(mods):
                spec = fail_specs.get(i, "OK")
                inj = spec if spec in ("FAIL_NON_PSD", "FAIL_POSTCHECK") else None
                res = m5_compute_scale_invariant_correction(
                    snap_B[i].numpy(), snap_A[i].numpy(),
                    m["B"].detach().numpy(), m["A"].detach().numpy(),
                    H_all[i], inject_fault=inj,
                )
                results.append(res)

            any_failed = any(r_i["status"] != "PASS_FEASIBLE" for r_i in results)
            committed_mods = []
            rolled_back_mods = []

            if scheme == "A_global":
                if any_failed:
                    with torch.no_grad():
                        for i, m in enumerate(mods):
                            m["B"].copy_(snap_B[i])
                            m["A"].copy_(snap_A[i])
                    opt_shared.load_state_dict(copy.deepcopy(snap_opt))
                    rolled_back_mods = list(range(n_mod))
                else:
                    with torch.no_grad():
                        for i, m in enumerate(mods):
                            m["A"].copy_(torch.from_numpy(results[i]["A_final"]))
                    committed_mods = list(range(n_mod))
            else:
                for i, m in enumerate(mods):
                    if results[i]["status"] == "PASS_FEASIBLE":
                        with torch.no_grad():
                            m["A"].copy_(torch.from_numpy(results[i]["A_final"]))
                        committed_mods.append(i)
                    else:
                        with torch.no_grad():
                            m["B"].copy_(snap_B[i])
                            m["A"].copy_(snap_A[i])
                        opts_iso[i].load_state_dict(copy.deepcopy(snap_opts[i]))
                        rolled_back_mods.append(i)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            scheme_perf[scheme]["time_ms"].append(elapsed_ms)
            scheme_perf[scheme]["snap_bytes"].append(snap_bytes)

            # Strict post-transaction verification
            param_rollback_exact = True
            opt_state_consistent = True
            silent_violations = 0

            for i, m in enumerate(mods):
                if i in rolled_back_mods:
                    if not (torch.equal(m["B"], snap_B[i]) and torch.equal(m["A"], snap_A[i])):
                        param_rollback_exact = False
                    if scheme == "A_global":
                        if not _state_dict_equal(opt_shared.state_dict(), snap_opt):
                            opt_state_consistent = False
                    else:
                        if not _state_dict_equal(opts_iso[i].state_dict(), snap_opts[i]):
                            opt_state_consistent = False
                else:
                    # Committed module MUST have updated optimizer step == 2 (not reverted to 1!)
                    if scheme == "A_global":
                        st_step = opt_shared.state[m["A"]]["step"].item()
                    else:
                        st_step = opts_iso[i].state[m["A"]]["step"].item()
                    if st_step != 2:
                        opt_state_consistent = False

                # Verify actual committed constraint on ALL modules
                st_fin, _ = evaluate_per_anchor_postcheck(
                    snap_B[i].numpy(), snap_A[i].numpy(),
                    m["B"].detach().numpy(), m["A"].detach().numpy(),
                    H_all[i],
                )
                if st_fin != "PASS_FEASIBLE":
                    silent_violations += 1

            passed = bool(param_rollback_exact and opt_state_consistent and silent_violations == 0)
            rows.append({
                "scenario": sc_name,
                "scheme": scheme,
                "n_committed": len(committed_mods),
                "n_rolled_back": len(rolled_back_mods),
                "param_rollback_exact": param_rollback_exact,
                "opt_state_consistent": opt_state_consistent,
                "silent_violations": silent_violations,
                "snap_bytes": snap_bytes,
                "time_ms": round(elapsed_ms, 3),
                "passed": passed,
            })

    summary = {
        "bug_repro": bug_repro_info,
        "A_global_mean_ms": round(float(np.mean(scheme_perf["A_global"]["time_ms"])), 3),
        "B_isolated_mean_ms": round(float(np.mean(scheme_perf["B_isolated"]["time_ms"])), 3),
        "A_global_snap_bytes": int(np.mean(scheme_perf["A_global"]["snap_bytes"])),
        "B_isolated_snap_bytes": int(np.mean(scheme_perf["B_isolated"]["snap_bytes"])),
    }
    return rows, summary


# ============================================================
# Task 3: Strengthened Independent QP Reference Validation
# ============================================================
def _verify_kkt(K_sym: np.ndarray, b: np.ndarray, lam: np.ndarray, tol: float = 1e-6) -> Dict[str, Any]:
    if not np.all(np.isfinite(lam)):
        return {"kkt_ok": False, "dual_viol": float("inf"), "primal_viol": float("inf"), "comp_viol": float("inf"), "obj": float("nan")}
    grad = K_sym @ lam - b
    scale_b = max(1.0, float(np.linalg.norm(b)))
    scale_K = max(1.0, float(np.max(np.abs(K_sym))))
    dual_viol = float(max(0.0, np.max(-lam)))
    primal_viol = float(max(0.0, np.max(-grad)))
    comp_viol = float(np.max(np.abs(lam * grad)))
    obj = float(0.5 * lam @ (K_sym @ lam) - b @ lam)
    tol_p = tol * max(1.0, scale_b, scale_K * float(np.linalg.norm(lam)))
    tol_c = tol * max(1.0, scale_b * float(np.linalg.norm(lam)), scale_b)
    kkt_ok = bool(dual_viol <= 1e-7 and primal_viol <= tol_p and comp_viol <= tol_c)
    return {
        "kkt_ok": kkt_ok,
        "dual_viol": dual_viol,
        "primal_viol": primal_viol,
        "comp_viol": comp_viol,
        "obj": obj,
    }


def _scipy_ref_slsqp_strict(K_sym: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    m = len(b)
    def fun(x):
        return float(0.5 * x @ (K_sym @ x) - b @ x)
    def jac(x):
        return K_sym @ x - b
    res = sp_opt.minimize(
        fun, np.zeros(m), jac=jac, method="SLSQP",
        bounds=[(0.0, None)] * m, options={"ftol": 1e-14, "maxiter": 1000},
    )
    kkt = _verify_kkt(K_sym, b, np.asarray(res.x, dtype=np.float64))
    ok = bool(res.success and kkt["kkt_ok"])
    return {
        "solver": "SLSQP",
        "res_success": bool(res.success),
        "message": str(res.message),
        "status": "REFERENCE_PASS" if ok else "REFERENCE_SOLVER_FAIL",
        **kkt,
    }


def _scipy_ref_lbfgsb_strict(K_sym: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    m = len(b)
    def fun(x):
        return float(0.5 * x @ (K_sym @ x) - b @ x)
    def jac(x):
        return K_sym @ x - b
    res = sp_opt.minimize(
        fun, np.zeros(m), jac=jac, method="L-BFGS-B",
        bounds=[(0.0, None)] * m, options={"ftol": 1e-15, "gtol": 1e-13, "maxiter": 2000},
    )
    kkt = _verify_kkt(K_sym, b, np.asarray(res.x, dtype=np.float64))
    ok = bool(res.success and kkt["kkt_ok"])
    return {
        "solver": "L-BFGS-B",
        "res_success": bool(res.success),
        "message": str(res.message),
        "status": "REFERENCE_PASS" if ok else "REFERENCE_SOLVER_FAIL",
        **kkt,
    }


def run_task3_independent_qp_ref() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows = []

    # 3A: Named & singular/near-singular cases (including analytical closed-form verification)
    rng_n = np.random.default_rng(23901)
    B_n = rng_n.standard_normal((48, 6)) * 0.2
    M_n = B_n.T @ B_n
    e1 = rng_n.standard_normal((6, 48)) * 0.1
    e2 = rng_n.standard_normal((6, 48)) * 0.1
    e3 = rng_n.standard_normal((6, 48)) * 0.1
    e2_orth = e2 - (np.sum(e1 * (M_n @ e2)) / np.sum(e1 * (M_n @ e1))) * e1
    e3_orth = e3 - (np.sum(e1 * (M_n @ e3)) / np.sum(e1 * (M_n @ e1))) * e1 - (np.sum(e2_orth * (M_n @ e3)) / np.sum(e2_orth * (M_n @ e2_orth))) * e2_orth

    named_cases = [
        ("adv_05_singular_psd", np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([1.0, 1.0]), True, -0.5),
        ("adv_06_near_singular_psd", np.array([[1.0, 1.0 - 1e-10], [1.0 - 1e-10, 1.0]]), np.array([1.0, 0.9]), True, -0.5),
    ]
    named_15 = [
        ("01_single_task", [e1], M_n @ e1 + 0.5 * (M_n @ e2_orth), False),
        ("02_two_nonorth", [e1, -0.7 * e1 + 0.7 * e2_orth], M_n @ (0.3 * e1 + 1.0 * e2_orth) + 0.2 * (M_n @ e3_orth), False),
        ("03_two_opposite", [e1, -e1], M_n @ e1 + 0.5 * (M_n @ e2_orth), True),
        ("04_two_identical", [e1, e1.copy()], M_n @ e1 + 0.5 * (M_n @ e2_orth), True),
        ("05_two_orthogonal", [e1, e2_orth], M_n @ (e1 + e2_orth) + 0.3 * (M_n @ e3_orth), False),
        ("06_three_correlated", [e1, -0.6 * e1 + 0.8 * e2_orth, -0.5 * e2_orth + 0.86 * e3_orth], M_n @ (0.4 * e1 + 0.6 * e2_orth + 0.9 * e3_orth), False),
        ("07_three_random", [e1, e2, e3], M_n @ (e1 + e2 + e3), False),
        ("08_linearly_dependent", [e1, e2_orth, e1 + e2_orth], M_n @ (2.0 * e1 + 0.5 * e2_orth) + 0.3 * (M_n @ e3_orth), True),
        ("09_K_rank_deficient", [e1, 2.0 * e1, -0.5 * e1], M_n @ e1 + 0.4 * (M_n @ e2_orth), True),
        ("10_K_near_rank_deficient", [e1, e1 + 1e-7 * e2_orth], M_n @ (e1 + 0.5 * e2_orth), True),
        ("11_already_feasible", [e1, e2_orth], -M_n @ (e1 + e2_orth), False),
        ("12_theoretical_zero_out", [e1, -0.7 * e1 + 0.7 * e2_orth], M_n @ (0.3 * e1 + 1.0 * e2_orth), False),
        ("13_all_conflicting", [e1, e2_orth, e3_orth], M_n @ (e1 + e2_orth + e3_orth), False),
        ("14_multi_active", [e1, e2_orth, e3_orth], M_n @ (e1 + e2_orth - e3_orth), False),
        ("15_partial_active", [e1, e2_orth, e3_orth], M_n @ (e1 - 2.0 * e2_orth - 2.0 * e3_orth), False),
    ]
    for sc_name, R_list, G_in, is_deg in named_15:
        m = len(R_list)
        K_n = np.array([[float(np.sum(R_list[i] * (M_n @ R_list[j]))) for j in range(m)] for i in range(m)])
        b_n = np.array([float(np.sum(G_in * R_list[i])) for i in range(m)])
        analytic = None
        if sc_name == "01_single_task":
            lam_a = max(0.0, b_n[0] / K_n[0, 0])
            analytic = 0.5 * K_n[0, 0] * lam_a**2 - b_n[0] * lam_a
        named_cases.append((sc_name, K_n, b_n, is_deg, analytic))

    for cname, K_c, b_c, is_deg, analytic_obj in named_cases:
        K_sym = 0.5 * (K_c + K_c.T)
        ours = solve_dual_qp_kkt_strict(K_sym, b_c)
        ref_s = _scipy_ref_slsqp_strict(K_sym, b_c)
        ref_l = _scipy_ref_lbfgsb_strict(K_sym, b_c)
        diff_s = abs(ours["obj"] - ref_s["obj"]) if ref_s["status"] == "REFERENCE_PASS" else float("nan")
        diff_l = abs(ours["obj"] - ref_l["obj"]) if ref_l["status"] == "REFERENCE_PASS" else float("nan")
        diff_a = abs(ours["obj"] - analytic_obj) if analytic_obj is not None else float("nan")

        # Require ours == PASS_FEASIBLE AND at least one strict independent ref PASS with obj_diff <= 1e-6
        # (and if SLSQP passes, it must agree; if SLSQP fails, it is explicitly logged as REFERENCE_SOLVER_FAIL)
        slsqp_ok = (ref_s["status"] == "REFERENCE_PASS" and diff_s <= 1e-6)
        lbfgsb_ok = (ref_l["status"] == "REFERENCE_PASS" and diff_l <= 1e-6)
        passed = bool(ours["status"] == "PASS_FEASIBLE" and (slsqp_ok or lbfgsb_ok))
        rows.append({
            "case": cname,
            "is_singular_or_near": is_deg,
            "ours_status": ours["status"],
            "slsqp_status": ref_s["status"],
            "slsqp_success": ref_s["res_success"],
            "slsqp_obj_diff": f"{diff_s:.2e}" if math.isfinite(diff_s) else "FAIL",
            "slsqp_kkt_max": f"{max(ref_s['dual_viol'], ref_s['primal_viol'], ref_s['comp_viol']):.2e}",
            "lbfgsb_status": ref_l["status"],
            "lbfgsb_obj_diff": f"{diff_l:.2e}" if math.isfinite(diff_l) else "FAIL",
            "analytic_obj_diff": f"{diff_a:.2e}" if math.isfinite(diff_a) else "N/A",
            "passed": passed,
        })

    # 3B: 200 Random PSD Tests (including 40 singular / near-singular draws)
    rng = np.random.default_rng(23113)
    stats = {
        "n_total": 200,
        "n_singular_or_near": 0,
        "ours_pass": 0,
        "slsqp_ref_pass": 0,
        "slsqp_ref_fail": 0,
        "lbfgsb_ref_pass": 0,
        "lbfgsb_ref_fail": 0,
        "both_ref_fail": 0,
        "verified_pass": 0,
        "max_slsqp_obj_diff": 0.0,
        "max_lbfgsb_obj_diff": 0.0,
        "singular_slsqp_pass": 0,
        "singular_lbfgsb_pass": 0,
    }
    for idx in range(200):
        m = [1, 2, 3, 4][idx % 4]
        B_r = rng.standard_normal((24, 6)) * 0.2
        M_r = B_r.T @ B_r
        Rs = [rng.standard_normal((6, 24)) * 0.1 for _ in range(m)]
        is_deg = False
        if idx % 5 == 0 and m >= 2:
            is_deg = True
            if idx % 10 == 0:
                Rs[-1] = Rs[0] * (1.0 if idx % 20 == 0 else -1.0)
            else:
                Rs[-1] = Rs[0] + 1e-8 * rng.standard_normal((6, 24)) * 0.1
        if is_deg:
            stats["n_singular_or_near"] += 1
        G_r = rng.standard_normal((6, 24)) * 0.1
        K = np.array([[float(np.sum(Rs[i] * (M_r @ Rs[j]))) for j in range(m)] for i in range(m)])
        K = 0.5 * (K + K.T)
        b = np.array([float(np.sum(G_r * Rs[i])) for i in range(m)])

        ours = solve_dual_qp_kkt_strict(K, b)
        ref_s = _scipy_ref_slsqp_strict(K, b)
        ref_l = _scipy_ref_lbfgsb_strict(K, b)

        if ours["status"] == "PASS_FEASIBLE":
            stats["ours_pass"] += 1
        s_ok = ref_s["status"] == "REFERENCE_PASS"
        l_ok = ref_l["status"] == "REFERENCE_PASS"
        if s_ok:
            stats["slsqp_ref_pass"] += 1
            if is_deg:
                stats["singular_slsqp_pass"] += 1
            stats["max_slsqp_obj_diff"] = max(stats["max_slsqp_obj_diff"], abs(ours["obj"] - ref_s["obj"]))
        else:
            stats["slsqp_ref_fail"] += 1
        if l_ok:
            stats["lbfgsb_ref_pass"] += 1
            if is_deg:
                stats["singular_lbfgsb_pass"] += 1
            stats["max_lbfgsb_obj_diff"] = max(stats["max_lbfgsb_obj_diff"], abs(ours["obj"] - ref_l["obj"]))
        else:
            stats["lbfgsb_ref_fail"] += 1
        if not s_ok and not l_ok:
            stats["both_ref_fail"] += 1

        agree_s = s_ok and abs(ours["obj"] - ref_s["obj"]) <= 1e-6
        agree_l = l_ok and abs(ours["obj"] - ref_l["obj"]) <= 1e-6
        if ours["status"] == "PASS_FEASIBLE" and (agree_s or agree_l):
            stats["verified_pass"] += 1

    return rows, stats


# ============================================================
# Task 4: Long-Horizon Multi-Module Stability (5 seeds x 200 steps x 4 modules)
# ============================================================
def run_task4_long_horizon_multimodule(jsonl_path: str) -> List[Dict[str, Any]]:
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
    wrote_sample_jsonl = False

    for seed in seeds:
        for data_mode, cfg_name, cond_target, angles_deg in configs:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed + (100 if data_mode == "shifting_data" else 0))

            # Build 4 LoRA modules with target conditioning & isolated AdamW (Scheme B)
            mods = []
            opts = []
            for m_i in range(n_mod):
                U_m, _, Vt_m = np.linalg.svd(rng.standard_normal((d_out, r)), full_matrices=False)
                s_m = np.geomspace(1.0, 1.0 / cond_target, r) * 0.25
                B_init = torch.nn.Parameter(torch.from_numpy(U_m @ np.diag(s_m) @ Vt_m))
                A_init = torch.nn.Parameter(torch.from_numpy(rng.standard_normal((r, d_in)) * 0.2))
                mods.append({"id": f"layer_{8+m_i}.q_proj", "B": B_init, "A": A_init})
                opts.append(torch.optim.AdamW([B_init, A_init], lr=5e-3, weight_decay=1e-2))

            # Fixed base data & ground-truth W_star per module
            X_fixed = torch.from_numpy(rng.standard_normal((16, d_in)) * 0.5)
            W_stars = [torch.from_numpy(rng.standard_normal((d_out, d_in)) * 0.3) for _ in range(n_mod)]
            Y_fixed = [X_fixed @ W_stars[m_i].T for m_i in range(n_mod)]

            # Construct 3 multi-angle representable anchors H_{m,s} relative to initial descent direction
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
                    H_s = math.cos(rad) * d_rep + math.sin(rad) * orth
                    Hs.append(H_s)
                H_all.append(Hs)

            total_mod_steps = n_steps * n_mod
            satisfied_mod_steps = 0
            activated_mod_steps = 0
            rollback_mod_steps = 0
            silent_violations = 0
            corr_ratios = []
            mom_divs = []
            loss_before_list = []
            loss_after_adam_list = []
            loss_after_m5_list = []
            loss_inc_after_m5 = 0
            min_c_norm_overall = float("inf")
            jsonl_records = []

            record_this_run = (not wrote_sample_jsonl and seed == 42 and data_mode == "shifting_data" and cfg_name == "std_cond_mixed_angles")

            for step in range(1, n_steps + 1):
                if data_mode == "fixed_data":
                    X_cur, Y_cur = X_fixed, Y_fixed
                else:
                    X_cur = torch.from_numpy(rng.standard_normal((16, d_in)) * 0.5)
                    Y_cur = [X_cur @ W_stars[m_i].T for m_i in range(n_mod)]

                # Loss before step
                with torch.no_grad():
                    l_bef = float(np.mean([
                        torch.nn.functional.mse_loss(X_cur @ (mods[m_i]["B"] @ mods[m_i]["A"]).T, Y_cur[m_i]).item()
                        for m_i in range(n_mod)
                    ]))
                loss_before_list.append(l_bef)

                # Snapshot per module
                snap_B = [m["B"].detach().clone() for m in mods]
                snap_A = [m["A"].detach().clone() for m in mods]
                snap_opts = [copy.deepcopy(o.state_dict()) for o in opts]

                # Backward & AdamW candidate step
                for m_i in range(n_mod):
                    opts[m_i].zero_grad()
                    loss_m = torch.nn.functional.mse_loss(X_cur @ (mods[m_i]["B"] @ mods[m_i]["A"]).T, Y_cur[m_i])
                    loss_m.backward()
                    opts[m_i].step()

                with torch.no_grad():
                    l_adam = float(np.mean([
                        torch.nn.functional.mse_loss(X_cur @ (mods[m_i]["B"] @ mods[m_i]["A"]).T, Y_cur[m_i]).item()
                        for m_i in range(n_mod)
                    ]))
                loss_after_adam_list.append(l_adam)

                # M5 post-step per module (Scheme B isolated rollback)
                for m_i in range(n_mod):
                    res = m5_compute_scale_invariant_correction(
                        snap_B[m_i].numpy(), snap_A[m_i].numpy(),
                        mods[m_i]["B"].detach().numpy(), mods[m_i]["A"].detach().numpy(),
                        H_all[m_i],
                    )
                    rb = False
                    if res["status"] == "PASS_FEASIBLE":
                        with torch.no_grad():
                            mods[m_i]["A"].copy_(torch.from_numpy(res["A_final"]))
                        satisfied_mod_steps += 1
                        if res["activated"]:
                            activated_mod_steps += 1
                            corr_ratios.append(res["corr_to_cand_ratio"])
                    else:
                        rb = True
                        rollback_mod_steps += 1
                        with torch.no_grad():
                            mods[m_i]["B"].copy_(snap_B[m_i])
                            mods[m_i]["A"].copy_(snap_A[m_i])
                        opts[m_i].load_state_dict(copy.deepcopy(snap_opts[m_i]))
                        satisfied_mod_steps += 1  # Rolled back => dW=0 => zero violation

                    # Independent post-commit check
                    st_chk, chk_recs = evaluate_per_anchor_postcheck(
                        snap_B[m_i].numpy(), snap_A[m_i].numpy(),
                        mods[m_i]["B"].detach().numpy(), mods[m_i]["A"].detach().numpy(),
                        H_all[m_i],
                    )
                    if st_chk != "PASS_FEASIBLE":
                        silent_violations += 1
                    step_min_c_norm = min(x["c_normalized"] for x in chk_recs)
                    min_c_norm_overall = min(min_c_norm_overall, step_min_c_norm)

                    # AdamW momentum divergence vs actual A update
                    st_A = opts[m_i].state.get(mods[m_i]["A"], {})
                    exp_avg_A = st_A["exp_avg"].detach().numpy() if "exp_avg" in st_A else np.zeros_like(snap_A[m_i].numpy())
                    actual_dA = mods[m_i]["A"].detach().numpy() - snap_A[m_i].numpy()
                    n_m = float(np.linalg.norm(exp_avg_A))
                    n_u = float(np.linalg.norm(actual_dA))
                    if n_m > 1e-12 and n_u > 1e-12:
                        cos_mu = float(np.sum((-exp_avg_A) * actual_dA) / (n_m * n_u))
                        m_div = max(0.0, 1.0 - cos_mu)
                    else:
                        m_div = 0.0
                    mom_divs.append(m_div)

                    if record_this_run:
                        jsonl_records.append({
                            "step": step,
                            "module_id": mods[m_i]["id"],
                            "loss_before": round(l_bef, 6),
                            "loss_after_adamw": round(l_adam, 6),
                            "per_anchor_c_abs": [round(x["c_abs"], 8) for x in chk_recs],
                            "per_anchor_c_norm": [round(x["c_normalized"], 8) for x in chk_recs],
                            "activated": bool(res["activated"]),
                            "corr_to_cand_ratio": round(float(res["corr_to_cand_ratio"]), 6),
                            "A_norm": round(float(torch.linalg.norm(mods[m_i]["A"]).item()), 5),
                            "B_norm": round(float(torch.linalg.norm(mods[m_i]["B"]).item()), 5),
                            "adamw_mom_div": round(m_div, 6),
                            "qp_status": res["status"],
                            "rollback_triggered": rb,
                        })

                with torch.no_grad():
                    l_m5 = float(np.mean([
                        torch.nn.functional.mse_loss(X_cur @ (mods[m_i]["B"] @ mods[m_i]["A"]).T, Y_cur[m_i]).item()
                        for m_i in range(n_mod)
                    ]))
                loss_after_m5_list.append(l_m5)
                if l_m5 > l_bef + 1e-9:
                    loss_inc_after_m5 += 1

            if record_this_run:
                with open(jsonl_path, "w", encoding="utf-8") as fj:
                    for rec in jsonl_records:
                        fj.write(json.dumps(rec) + "\n")
                wrote_sample_jsonl = True

            # Compute fixed-eval loss at start vs end for clean comparison even under shifting_data
            final_A_norm = float(np.mean([torch.linalg.norm(m["A"]).item() for m in mods]))
            final_B_norm = float(np.mean([torch.linalg.norm(m["B"]).item() for m in mods]))
            summary_rows.append({
                "seed": seed,
                "data_mode": data_mode,
                "config": cfg_name,
                "cond_B": f"{cond_target:.0e}",
                "total_mod_steps": total_mod_steps,
                "satisfied_mod_steps": satisfied_mod_steps,
                "activated_mod_steps": activated_mod_steps,
                "rollback_mod_steps": rollback_mod_steps,
                "silent_violations": silent_violations,
                "min_c_norm_overall": f"{min_c_norm_overall:.3e}",
                "mean_corr_ratio": round(float(np.mean(corr_ratios)) if corr_ratios else 0.0, 4),
                "max_corr_ratio": round(float(np.max(corr_ratios)) if corr_ratios else 0.0, 4),
                "loss_start": round(loss_before_list[0], 4),
                "loss_end_adamw": round(loss_after_adam_list[-1], 4),
                "loss_end_m5": round(loss_after_m5_list[-1], 4),
                "loss_inc_steps": loss_inc_after_m5,
                "final_A_norm": round(final_A_norm, 4),
                "final_B_norm": round(final_B_norm, 4),
                "mean_adam_mom_div": round(float(np.mean(mom_divs)), 4),
                "passed": bool(silent_violations == 0 and final_A_norm < 100.0 and final_B_norm < 100.0),
            })

    return summary_rows


# ============================================================
# Task 5: GL(r) Covariance Regression Audit
# ============================================================
def run_task5_glr_covariance() -> List[Dict[str, Any]]:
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
    c_after_ref = np.array([x["c_abs"] for x in ref["postcheck_after"]])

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
        dW_final_t = ((B_new @ S) @ res_t["A_final"]) - ((B_old @ S) @ (S_inv @ A_old))
        dW_corr_t = (B_new @ S) @ res_t["delta_A"]
        c_after_t = np.array([x["c_abs"] for x in res_t["postcheck_after"]])

        rel_dW_final_err = float(np.linalg.norm(dW_final_t - dW_final_ref) / max(1e-30, np.linalg.norm(dW_final_ref)))
        rel_dW_corr_err = float(np.linalg.norm(dW_corr_t - dW_corr_ref) / max(1e-30, np.linalg.norm(dW_corr_ref)))
        max_c_diff = float(np.max(np.abs(c_after_t - c_after_ref)))
        # Parameter-space diff (expected to be large because A' = S^{-1} A!)
        param_A_diff = float(np.linalg.norm(res_t["A_final"] - ref["A_final"]) / max(1e-30, np.linalg.norm(ref["A_final"])))
        # Expected FP64 condition-number bound: O(cond_S * eps_fp64 * 1e3)
        fp64_bound = max(1e-12, 1e3 * cond_S * EPS_FP64)
        passed = bool(
            res_t["status"] == ref["status"]
            and rel_dW_final_err <= fp64_bound
            and rel_dW_corr_err <= fp64_bound
        )
        rows.append({
            "transform": tname,
            "cond_S": f"{cond_S:.2e}",
            "ref_status": ref["status"],
            "trans_status": res_t["status"],
            "rel_dW_final_err": f"{rel_dW_final_err:.3e}",
            "rel_dW_corr_err": f"{rel_dW_corr_err:.3e}",
            "max_c_after_diff": f"{max_c_diff:.3e}",
            "param_A_rel_diff": f"{param_A_diff:.3e}",
            "fp64_bound": f"{fp64_bound:.2e}",
            "passed": passed,
        })

    return rows


def main() -> None:
    t_start = time.perf_counter()
    env = get_env_info()
    print("[ENV]", json.dumps(env, indent=2))

    # Task 1
    t1_scale, t1_deg, t1_rank = run_task1_scale_invariant_postcheck()
    for fname, rows in [
        ("task1_scale_invariance.csv", t1_scale),
        ("task1_degenerate_boundaries.csv", t1_deg),
        ("task1_rank8_regimes.csv", t1_rank),
    ]:
        with open(fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(
        f"[TASK1 SCALE-INV] scales={sum(x['passed'] for x in t1_scale)}/{len(t1_scale)} "
        f"| deg={sum(x['passed'] for x in t1_deg)}/{len(t1_deg)} "
        f"| rank8={sum(x['passed'] for x in t1_rank)}/{len(t1_rank)}"
    )

    # Task 2
    t2_rows, t2_summary = run_task2_multimodule_transactions()
    with open("task2_multimodule_transactions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t2_rows[0].keys()))
        w.writeheader()
        w.writerows(t2_rows)
    with open("task2_transaction_summary.json", "w", encoding="utf-8") as f:
        json.dump(t2_summary, f, indent=2)
    print(
        f"[TASK2 ATOMIC TX] bug_repro={t2_summary['bug_repro']['bug_reproduced']} "
        f"| pass={sum(x['passed'] for x in t2_rows)}/{len(t2_rows)}"
    )

    # Task 3
    t3_named, t3_rand = run_task3_independent_qp_ref()
    with open("task3_independent_qp_named.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t3_named[0].keys()))
        w.writeheader()
        w.writerows(t3_named)
    with open("task3_independent_qp_random200.json", "w", encoding="utf-8") as f:
        json.dump(t3_rand, f, indent=2)
    print(
        f"[TASK3 QP REF] named={sum(x['passed'] for x in t3_named)}/{len(t3_named)} "
        f"| random200={t3_rand['verified_pass']}/200 "
        f"(SLSQP_pass={t3_rand['slsqp_ref_pass']}, LBFGSB_pass={t3_rand['lbfgsb_ref_pass']})"
    )

    # Task 4
    t4_rows = run_task4_long_horizon_multimodule("task4_sample_200step_4mod.jsonl")
    with open("task4_long_horizon_multimodule_200steps.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t4_rows[0].keys()))
        w.writeheader()
        w.writerows(t4_rows)
    print(
        f"[TASK4 200-STEPx5-SEEDx4-MOD] runs={len(t4_rows)} "
        f"pass={sum(x['passed'] for x in t4_rows)}/{len(t4_rows)} "
        f"total_silent_viol={sum(x['silent_violations'] for x in t4_rows)}"
    )

    # Task 5
    t5_rows = run_task5_glr_covariance()
    with open("task5_glr_covariance_regression.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t5_rows[0].keys()))
        w.writeheader()
        w.writerows(t5_rows)
    print(f"[TASK5 GL(r)] pass={sum(x['passed'] for x in t5_rows)}/{len(t5_rows)}")

    elapsed = time.perf_counter() - t_start
    print(f"[DONE] total_elapsed_sec={elapsed:.2f}")


if __name__ == "__main__":
    main()
