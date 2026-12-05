#!/usr/bin/env python3
"""
Phase 2.4.1 — Exact Factored M5 Mathematics & Real PEFT CPU Integration Audit (CPU-only).
ZERO model downloads; ZERO GPU runs; ZERO edits to production train_loop4.py.
Covers:
  - Task 1: Exact width-2r FactoredAnchor H_s = [B_s, B_{s-1}] [A_s; -A_{s-1}] + QR/SVD rank compression
            + explicit proof that naive rank-r B_s @ dA_s is NOT exact when B changes
  - Task 2: Factored vs Dense inner product & projection equivalence across 12 regimes (asymmetric dims,
            FP64 vs FP32, rank-deficient, ill-cond, scale imbalance, O(r), GL(r), multi-task, zero, near-zero,
            infeasible, lossless compressed)
  - Task 3: Full Factored M5 Solver vs Dense M5 Solver head-to-head (ZERO dense d_out x d_in matrices!)
  - Task 4 & Task 5: Real peft.get_peft_model + Qwen2ForCausalLM (tiny config, 0 downloads) CPU integration
            with exact train_loop4.py LoRA config (r=16, alpha=32, dropout=0.05, q/v/up/down_proj, FP32 LoRA,
            GRAD_ACCUM=4, clip_grad_norm=1.0, per-task fresh AdamW, cosine scheduler, selective mid-layer rollback,
            non-mid-layer preservation, multi-task anchor persistence, Step N+1 recovery)
  - Task 6: Exact recomputed memory & FLOPs for r, 2r, and compressed ranks across 1..4 historical tasks
"""

import copy
import csv
import itertools
import json
import math
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

# Install lightweight peft if absent (CPU-only, zero model downloads)
for _pkg in ["peft", "transformers"]:
    try:
        __import__(_pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

import numpy as np
import peft
import peft.import_utils as _peft_iu
_peft_iu.is_torchao_available = lambda: False
try:
    import peft.tuners.lora.torchao as _peft_tao
    _peft_tao.is_torchao_available = lambda: False
except Exception:
    pass
from peft import LoraConfig, get_peft_model
import scipy
import torch
import transformers
from transformers import Qwen2Config, Qwen2ForCausalLM, get_cosine_schedule_with_warmup

EPS_FP64 = float(np.finfo(np.float64).eps)
UNDERFLOW_FLOOR = 1e-300


def get_env_info() -> Dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": "NONE (CPU)",
    }


def recursive_state_equal(a: Any, b: Any, path: str = "root") -> Tuple[bool, str]:
    if type(a) is not type(b):
        return False, f"{path}: type mismatch"
    if isinstance(a, torch.Tensor):
        if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
            return False, f"{path}: tensor meta mismatch"
        if not torch.equal(a, b):
            return False, f"{path}: tensor values differ"
        return True, "OK"
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False, f"{path}: dict keys mismatch"
        for k in a:
            ok, msg = recursive_state_equal(a[k], b[k], f"{path}[{k!r}]")
            if not ok:
                return False, msg
        return True, "OK"
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return False, f"{path}: seq len mismatch"
        for i, (x, y) in enumerate(zip(a, b)):
            ok, msg = recursive_state_equal(x, y, f"{path}[{i}]")
            if not ok:
                return False, msg
        return True, "OK"
    if a != b:
        return False, f"{path}: scalar mismatch"
    return True, "OK"


# ============================================================
# Task 1: Exact Width-2r Factored Anchor & QR+SVD Compression
# ============================================================
@dataclass
class FactoredAnchor:
    """
    Exact factored representation H_s = B_tilde @ A_tilde
      B_tilde: (d_out, q)
      A_tilde: (q, d_in)
    where q = 2r for exact historical delta H_s = B_s A_s - B_{s-1} A_{s-1},
    or q <= 2r after QR+SVD rank compression with explicitly reported truncation error.
    """
    B_tilde: np.ndarray
    A_tilde: np.ndarray
    orig_width: int
    trunc_rel_err: float = 0.0

    @property
    def width(self) -> int:
        return int(self.B_tilde.shape[1])

    @staticmethod
    def from_task_endpoints(
        B_prev: np.ndarray, A_prev: np.ndarray, B_end: np.ndarray, A_end: np.ndarray
    ) -> "FactoredAnchor":
        B_prev = np.asarray(B_prev, dtype=np.float64)
        A_prev = np.asarray(A_prev, dtype=np.float64)
        B_end = np.asarray(B_end, dtype=np.float64)
        A_end = np.asarray(A_end, dtype=np.float64)
        if np.array_equal(B_prev, B_end) and np.array_equal(A_prev, A_end):
            return FactoredAnchor(
                B_tilde=np.zeros((B_end.shape[0], 0), dtype=np.float64),
                A_tilde=np.zeros((0, A_end.shape[1]), dtype=np.float64),
                orig_width=0,
                trunc_rel_err=0.0,
            )
        B_tilde = np.concatenate([B_end, B_prev], axis=1)      # (d_out, 2r)
        A_tilde = np.concatenate([A_end, -A_prev], axis=0)     # (2r, d_in)
        return FactoredAnchor(B_tilde=B_tilde, A_tilde=A_tilde, orig_width=B_tilde.shape[1], trunc_rel_err=0.0)

    def frob_norm_qr(self) -> float:
        """Exact ||B_tilde @ A_tilde||_F via thin QR without forming dense d_out x d_in."""
        if self.B_tilde.shape[1] == 0:
            return 0.0
        _, R_b = np.linalg.qr(self.B_tilde, mode="reduced")    # (q, q)
        _, R_a = np.linalg.qr(self.A_tilde.T, mode="reduced")  # (q, q)
        return float(np.linalg.norm(R_b @ R_a.T))

    def compress_qr_svd(self, rtol: float = 1e-14) -> "FactoredAnchor":
        """
        Exact/controlled QR+SVD compression on (B_tilde, A_tilde) without forming dense H_s.
        Explicitly computes and stores trunc_rel_err = ||sigma_dropped||_2 / ||sigma||_2.
        """
        Q_b, R_b = np.linalg.qr(self.B_tilde, mode="reduced")    # (d_out, q), (q, q)
        Q_a, R_a = np.linalg.qr(self.A_tilde.T, mode="reduced")  # (d_in, q), (q, q)
        M = R_b @ R_a.T                                          # (q, q)
        U_m, s_m, Vt_m = np.linalg.svd(M, full_matrices=False)
        total_norm = float(np.linalg.norm(s_m))
        if total_norm <= UNDERFLOW_FLOOR:
            return FactoredAnchor(
                B_tilde=np.zeros((self.B_tilde.shape[0], 0), dtype=np.float64),
                A_tilde=np.zeros((0, self.A_tilde.shape[1]), dtype=np.float64),
                orig_width=self.orig_width,
                trunc_rel_err=0.0,
            )
        keep = s_m > rtol * s_m[0]
        dropped_norm = float(np.linalg.norm(s_m[~keep]))
        trunc_err = dropped_norm / total_norm
        s_k = np.sqrt(s_m[keep])
        B_c = (Q_b @ U_m[:, keep]) * s_k[None, :]
        A_c = s_k[:, None] * (Vt_m[keep, :] @ Q_a.T)
        return FactoredAnchor(B_tilde=B_c, A_tilde=A_c, orig_width=self.orig_width, trunc_rel_err=trunc_err)

    def to_dense_ref_only(self) -> np.ndarray:
        """ONLY for Dense reference verification in Tasks 1-3; NEVER called inside factored_m5_solve!"""
        if self.B_tilde.shape[1] == 0:
            return np.zeros((self.B_tilde.shape[0], self.A_tilde.shape[1]), dtype=np.float64)
        return self.B_tilde @ self.A_tilde


def factored_inner_product(B1: np.ndarray, A1: np.ndarray, B2: np.ndarray, A2: np.ndarray) -> float:
    """
    Exact <B1 @ A1, B2 @ A2>_F = tr((B1^T B2) @ (A2 @ A1^T))
    without EVER forming d_out x d_in matrices!
      B1: (d_out, q1), A1: (q1, d_in)
      B2: (d_out, q2), A2: (q2, d_in)
      B1^T B2: (q1, q2), A2 @ A1^T: (q2, q1)
    """
    if B1.shape[1] == 0 or B2.shape[1] == 0:
        return 0.0
    G_b = B1.T @ B2    # (q1, q2)
    G_a = A2 @ A1.T    # (q2, q1)
    return float(np.sum(G_b * G_a.T))


def factored_frob_norm_qr(B: np.ndarray, A: np.ndarray) -> float:
    """Exact ||B @ A||_F via thin QR without forming d_out x d_in."""
    if B.shape[1] == 0:
        return 0.0
    _, R_b = np.linalg.qr(B, mode="reduced")
    _, R_a = np.linalg.qr(A.T, mode="reduced")
    return float(np.linalg.norm(R_b @ R_a.T))


# ============================================================
# Strict Dual QP Solver (Unchanged Core Math)
# ============================================================
def solve_dual_qp_kkt_strict(K_raw: np.ndarray, b_raw: np.ndarray) -> Dict[str, Any]:
    K = np.asarray(K_raw, dtype=np.float64)
    b = np.asarray(b_raw, dtype=np.float64).reshape(-1)
    m = len(b)
    if K.shape != (m, m) or not np.all(np.isfinite(K)) or not np.all(np.isfinite(b)):
        return {"status": "FAIL_NUMERICAL", "lam": np.zeros(m), "obj": float("nan"), "kkt_res": float("inf")}
    scale_K = float(np.max(np.abs(K))) if m > 0 else 0.0
    if scale_K > 0.0 and float(np.max(np.abs(K - K.T))) > 1e-8 * scale_K:
        return {"status": "FAIL_NUMERICAL", "lam": np.zeros(m), "obj": float("nan"), "kkt_res": float("inf")}
    K_sym = 0.5 * (K + K.T)
    eigs = np.linalg.eigvalsh(K_sym) if m > 0 else np.array([0.0])
    if float(np.min(eigs)) < -1e-10 * max(abs(float(np.max(eigs))), UNDERFLOW_FLOOR):
        return {"status": "FAIL_NON_PSD", "lam": np.zeros(m), "obj": float("nan"), "kkt_res": float("inf")}
    scale_b = float(np.linalg.norm(b))
    if scale_K <= UNDERFLOW_FLOOR:
        if np.all(b <= 0.0):
            return {"status": "PASS_FEASIBLE", "lam": np.zeros(m), "obj": 0.0, "kkt_res": 0.0}
        return {"status": "FAIL_INFEASIBLE", "lam": np.zeros(m), "obj": float("nan"), "kkt_res": float("inf")}
    b_eff = max(scale_b, UNDERFLOW_FLOOR)
    K_u, b_u = K_sym / scale_K, b / b_eff
    candidates = [np.zeros(m, dtype=np.float64)]
    for sz in range(1, m + 1):
        for S in itertools.combinations(range(m), sz):
            idx = list(S)
            lam_S, _, _, _ = np.linalg.lstsq(K_u[np.ix_(idx, idx)], b_u[idx], rcond=1e-12)
            if np.all(np.isfinite(lam_S)) and np.all(lam_S >= -1e-9 * max(1.0, float(np.linalg.norm(lam_S)))):
                lam_full = np.zeros(m, dtype=np.float64)
                lam_full[idx] = np.maximum(lam_S, 0.0)
                candidates.append(lam_full)
    best_lam_u, best_obj_u, best_res = None, float("inf"), float("inf")
    for lam_u in candidates:
        grad_u = K_u @ lam_u - b_u
        ln = float(np.linalg.norm(lam_u))
        sg = max(1.0, ln)
        dv = float(max(0.0, np.max(-lam_u)))
        pv = float(max(0.0, np.max(-grad_u)))
        cv = float(np.max(np.abs(lam_u * grad_u)))
        if dv <= 1e-9 * sg and pv <= 1e-8 * sg and cv <= 1e-8 * sg * sg:
            obj_u = float(0.5 * lam_u @ (K_u @ lam_u) - b_u @ lam_u)
            if best_lam_u is None or obj_u < best_obj_u - 1e-13 * max(1.0, abs(best_obj_u)):
                best_obj_u, best_lam_u, best_res = obj_u, lam_u, max(dv, pv, cv)
    if best_lam_u is None:
        return {"status": "FAIL_INFEASIBLE", "lam": np.zeros(m), "obj": float("nan"), "kkt_res": float("inf")}
    lam_real = best_lam_u * (b_eff / scale_K)
    return {
        "status": "PASS_FEASIBLE",
        "lam": lam_real,
        "obj": float(0.5 * lam_real @ (K_sym @ lam_real) - b @ lam_real),
        "kkt_res": best_res,
    }


# ============================================================
# Dense M5 Reference Solver vs Factored M5 Solver (Zero Dense d_out x d_in)
# ============================================================
def _postcheck_from_scalars(
    c_abs_list: List[float],
    norm_dW: float,
    norm_W_sum: float,
    h_norms: List[float],
    d_out: int,
    d_in: int,
) -> Tuple[str, List[Dict[str, Any]]]:
    dim_factor = math.sqrt(float(d_out * d_in))
    recs, overall = [], "PASS_FEASIBLE"
    for s_idx, (c_abs, norm_H) in enumerate(zip(c_abs_list, h_norms)):
        if not (math.isfinite(c_abs) and math.isfinite(norm_H) and math.isfinite(norm_dW)):
            recs.append({"anchor_idx": s_idx, "c_abs": float("nan"), "c_norm": float("nan"), "status": "FAIL_POSTCHECK"})
            overall = "FAIL_POSTCHECK"
            continue
        if norm_dW == 0.0 or norm_H == 0.0:
            recs.append({"anchor_idx": s_idx, "c_abs": 0.0, "c_norm": 0.0, "status": "PASS_FEASIBLE"})
            continue
        c_scale = norm_dW * norm_H
        if norm_dW <= UNDERFLOW_FLOOR or norm_H <= UNDERFLOW_FLOOR or c_scale <= UNDERFLOW_FLOOR:
            recs.append({"anchor_idx": s_idx, "c_abs": c_abs, "c_norm": float("nan"), "status": "FAIL_POSTCHECK"})
            overall = "FAIL_POSTCHECK"
            continue
        c_norm = c_abs / c_scale
        kappa_cancel = max(1.0, norm_W_sum / norm_dW)
        if kappa_cancel * EPS_FP64 > 1e-6:
            recs.append({"anchor_idx": s_idx, "c_abs": c_abs, "c_norm": c_norm, "status": "FAIL_POSTCHECK"})
            overall = "FAIL_POSTCHECK"
            continue
        tol_rel = min(1e-9, max(1e-12, 64.0 * EPS_FP64 * dim_factor * kappa_cancel))
        st = "PASS_FEASIBLE" if c_norm >= -tol_rel else "FAIL_POSTCHECK"
        if st != "PASS_FEASIBLE":
            overall = "FAIL_POSTCHECK"
        recs.append({"anchor_idx": s_idx, "c_abs": c_abs, "c_norm": c_norm, "status": st})
    return overall, recs


def dense_m5_solve_ref(
    B_old: np.ndarray, A_old: np.ndarray, B_new: np.ndarray, A_new: np.ndarray, H_dense_list: List[np.ndarray]
) -> Dict[str, Any]:
    d_out, d_in = B_new.shape[0], A_new.shape[1]
    W_old, W_new = B_old @ A_old, B_new @ A_new
    dW_cand = W_new - W_old
    cand_norm = float(np.linalg.norm(dW_cand))
    norm_W_sum = float(np.linalg.norm(W_old) + np.linalg.norm(W_new))
    h_norms = [float(np.linalg.norm(H)) for H in H_dense_list]
    c_before = [float(np.sum(dW_cand * H)) for H in H_dense_list]
    pre_st, pre_recs = _postcheck_from_scalars(c_before, cand_norm, norm_W_sum, h_norms, d_out, d_in)
    if pre_st == "PASS_FEASIBLE":
        return {"status": "PASS_FEASIBLE", "activated": False, "A_final": A_new.copy(), "delta_A": np.zeros_like(A_new),
                "lam": np.zeros(len(H_dense_list)), "qp_obj": 0.0, "kkt_res": 0.0, "c_after": c_before}

    U_b, s_b, Vt_b = np.linalg.svd(B_new, full_matrices=False)
    s_max = float(s_b[0]) if len(s_b) > 0 else 0.0
    if s_max <= UNDERFLOW_FLOOR:
        return {"status": "FAIL_QP", "activated": False, "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old),
                "lam": np.zeros(len(H_dense_list)), "qp_obj": float("nan"), "kkt_res": float("inf"), "c_after": c_before}
    mask = s_b > 1e-12 * s_max
    U_r, s_r, Vt_r = U_b[:, mask], s_b[mask], Vt_b[mask, :]
    Z_list = [U_r.T @ H for H in H_dense_list]
    z_norms = [float(np.linalg.norm(Z)) for Z in Z_list]

    for s_idx, rec in enumerate(pre_recs):
        if rec["status"] != "PASS_FEASIBLE" and h_norms[s_idx] > UNDERFLOW_FLOOR and z_norms[s_idx] <= 1e-12 * h_norms[s_idx]:
            return {"status": "FAIL_QP", "activated": False, "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old),
                    "lam": np.zeros(len(H_dense_list)), "qp_obj": float("nan"), "kkt_res": float("inf"), "c_after": c_before}

    active = [i for i in range(len(H_dense_list)) if h_norms[i] > UNDERFLOW_FLOOR and z_norms[i] > 1e-12 * h_norms[i]]
    if not active or cand_norm <= UNDERFLOW_FLOOR:
        return {"status": "FAIL_QP", "activated": False, "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old),
                "lam": np.zeros(len(H_dense_list)), "qp_obj": float("nan"), "kkt_res": float("inf"), "c_after": c_before}

    Z_hat = [Z_list[i] / z_norms[i] for i in active]
    m_act = len(active)
    K_hat = np.array([[float(np.sum(Z_hat[i] * Z_hat[j])) for j in range(m_act)] for i in range(m_act)])
    b_hat = np.array([-c_before[orig_i] / (z_norms[orig_i] * cand_norm) for orig_i in active])
    qp = solve_dual_qp_kkt_strict(K_hat, b_hat)
    if qp["status"] != "PASS_FEASIBLE":
        return {"status": "FAIL_QP", "activated": False, "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old),
                "lam": np.zeros(len(H_dense_list)), "qp_obj": float("nan"), "kkt_res": float("inf"), "c_after": c_before}

    lam_hat = qp["lam"]
    Y_sum = sum((float(lam_hat[a_i]) * cand_norm) * Z_hat[a_i] for a_i in range(m_act))
    delta_A = Vt_r.T @ (Y_sum / s_r[:, None])
    A_final = A_new + delta_A
    W_fin = B_new @ A_final
    dW_fin = W_fin - W_old
    c_after = [float(np.sum(dW_fin * H)) for H in H_dense_list]
    post_st, _ = _postcheck_from_scalars(
        c_after, float(np.linalg.norm(dW_fin)), float(np.linalg.norm(W_old) + np.linalg.norm(W_fin)), h_norms, d_out, d_in
    )
    lam_full = np.zeros(len(H_dense_list))
    for a_i, orig_i in enumerate(active):
        lam_full[orig_i] = float(lam_hat[a_i])
    if post_st != "PASS_FEASIBLE":
        return {"status": "FAIL_POSTCHECK", "activated": False, "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old),
                "lam": lam_full, "qp_obj": qp["obj"], "kkt_res": qp["kkt_res"], "c_after": c_after}
    return {"status": "PASS_FEASIBLE", "activated": True, "A_final": A_final, "delta_A": delta_A,
            "lam": lam_full, "qp_obj": qp["obj"], "kkt_res": qp["kkt_res"], "c_after": c_after}


def factored_m5_solve(
    B_old: np.ndarray, A_old: np.ndarray, B_new: np.ndarray, A_new: np.ndarray, anchors: List[FactoredAnchor]
) -> Dict[str, Any]:
    """
    EXACT Factored M5 Solver — NEVER constructs any dense d_out x d_in matrix!
    Mathematically identical to dense_m5_solve_ref.
    """
    B_old = np.asarray(B_old, dtype=np.float64)
    A_old = np.asarray(A_old, dtype=np.float64)
    B_new = np.asarray(B_new, dtype=np.float64)
    A_new = np.asarray(A_new, dtype=np.float64)
    d_out, d_in = B_new.shape[0], A_new.shape[1]
    m = len(anchors)

    # Exact width-2r candidate delta factor: dW_cand = B_d @ A_d
    B_d = np.concatenate([B_new, B_old], axis=1)    # (d_out, 2r)
    A_d = np.concatenate([A_new, -A_old], axis=0)   # (2r, d_in)

    cand_norm = factored_frob_norm_qr(B_d, A_d)
    norm_W_old = factored_frob_norm_qr(B_old, A_old)
    norm_W_new = factored_frob_norm_qr(B_new, A_new)
    h_norms = [anc.frob_norm_qr() for anc in anchors]
    c_before = [factored_inner_product(B_d, A_d, anc.B_tilde, anc.A_tilde) for anc in anchors]

    pre_st, pre_recs = _postcheck_from_scalars(c_before, cand_norm, norm_W_old + norm_W_new, h_norms, d_out, d_in)
    if pre_st == "PASS_FEASIBLE":
        return {"status": "PASS_FEASIBLE", "activated": False, "A_final": A_new.copy(), "delta_A": np.zeros_like(A_new),
                "lam": np.zeros(m), "qp_obj": 0.0, "kkt_res": 0.0, "c_after": c_before}

    # Direct thin SVD of B_new: (d_out, r)
    U_b, s_b, Vt_b = np.linalg.svd(B_new, full_matrices=False)
    s_max = float(s_b[0]) if len(s_b) > 0 else 0.0
    if s_max <= UNDERFLOW_FLOOR:
        return {"status": "FAIL_QP", "activated": False, "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old),
                "lam": np.zeros(m), "qp_obj": float("nan"), "kkt_res": float("inf"), "c_after": c_before}
    mask = s_b > 1e-12 * s_max
    U_r, s_r, Vt_r = U_b[:, mask], s_b[mask], Vt_b[mask, :]

    # Factored projections Z_s = (U_r^T @ B_tilde_s) @ A_tilde_s  -> (r_eff, d_in), NEVER d_out x d_in!
    C_list = [U_r.T @ anc.B_tilde for anc in anchors]           # each (r_eff, q_s)
    Z_list = [C_list[i] @ anchors[i].A_tilde for i in range(m)] # each (r_eff, d_in)
    z_norms = [float(np.linalg.norm(Z)) for Z in Z_list]

    for s_idx, rec in enumerate(pre_recs):
        if rec["status"] != "PASS_FEASIBLE" and h_norms[s_idx] > UNDERFLOW_FLOOR and z_norms[s_idx] <= 1e-12 * h_norms[s_idx]:
            return {"status": "FAIL_QP", "activated": False, "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old),
                    "lam": np.zeros(m), "qp_obj": float("nan"), "kkt_res": float("inf"), "c_after": c_before}

    active = [i for i in range(m) if h_norms[i] > UNDERFLOW_FLOOR and z_norms[i] > 1e-12 * h_norms[i]]
    if not active or cand_norm <= UNDERFLOW_FLOOR:
        return {"status": "FAIL_QP", "activated": False, "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old),
                "lam": np.zeros(m), "qp_obj": float("nan"), "kkt_res": float("inf"), "c_after": c_before}

    Z_hat = [Z_list[i] / z_norms[i] for i in active]
    m_act = len(active)
    K_hat = np.array([[float(np.sum(Z_hat[i] * Z_hat[j])) for j in range(m_act)] for i in range(m_act)])
    b_hat = np.array([-c_before[orig_i] / (z_norms[orig_i] * cand_norm) for orig_i in active])
    qp = solve_dual_qp_kkt_strict(K_hat, b_hat)
    if qp["status"] != "PASS_FEASIBLE":
        return {"status": "FAIL_QP", "activated": False, "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old),
                "lam": np.zeros(m), "qp_obj": float("nan"), "kkt_res": float("inf"), "c_after": c_before}

    lam_hat = qp["lam"]
    Y_sum = sum((float(lam_hat[a_i]) * cand_norm) * Z_hat[a_i] for a_i in range(m_act))
    delta_A = Vt_r.T @ (Y_sum / s_r[:, None])
    A_final = A_new + delta_A

    # Factored post-correction effective weight check (ZERO dense d_out x d_in!)
    B_df = np.concatenate([B_new, B_old], axis=1)
    A_df = np.concatenate([A_final, -A_old], axis=0)
    norm_dW_fin = factored_frob_norm_qr(B_df, A_df)
    norm_W_fin = factored_frob_norm_qr(B_new, A_final)
    c_after = [factored_inner_product(B_df, A_df, anc.B_tilde, anc.A_tilde) for anc in anchors]
    post_st, _ = _postcheck_from_scalars(c_after, norm_dW_fin, norm_W_old + norm_W_fin, h_norms, d_out, d_in)

    lam_full = np.zeros(m)
    for a_i, orig_i in enumerate(active):
        lam_full[orig_i] = float(lam_hat[a_i])
    if post_st != "PASS_FEASIBLE":
        return {"status": "FAIL_POSTCHECK", "activated": False, "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old),
                "lam": lam_full, "qp_obj": qp["obj"], "kkt_res": qp["kkt_res"], "c_after": c_after}
    return {"status": "PASS_FEASIBLE", "activated": True, "A_final": A_final, "delta_A": delta_A,
            "lam": lam_full, "qp_obj": qp["obj"], "kkt_res": qp["kkt_res"], "c_after": c_after}


# ============================================================
# Tasks 1, 2, 3 Runner: Equivalence Across All 12 Required Regimes
# ============================================================
def run_tasks_1_2_3_factored_vs_dense() -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = np.random.default_rng(24101)
    d_out, d_in, r = 48, 32, 6  # Asymmetric rectangular dimensions!

    # Task 1 proof: naive rank-r B_s @ (A_s - A_{s-1}) vs exact width-2r [B_s, B_{s-1}][A_s; -A_{s-1}]
    B0 = rng.standard_normal((d_out, r)) * 0.25
    A0 = rng.standard_normal((r, d_in)) * 0.25
    B1 = B0 + rng.standard_normal((d_out, r)) * 0.10
    A1 = A0 + rng.standard_normal((r, d_in)) * 0.10
    H_true = (B1 @ A1) - (B0 @ A0)
    H_naive_r = B1 @ (A1 - A0)
    anc_2r = FactoredAnchor.from_task_endpoints(B0, A0, B1, A1)
    anc_comp_lossless = anc_2r.compress_qr_svd(rtol=1e-14)
    anc_comp_lossy = anc_2r.compress_qr_svd(rtol=0.3)

    t1_proof = {
        "dims": f"d_out={d_out}, d_in={d_in}, r={r}",
        "naive_rank_r_rel_err": round(float(np.linalg.norm(H_naive_r - H_true) / np.linalg.norm(H_true)), 6),
        "exact_2r_rel_err": float(np.linalg.norm(anc_2r.to_dense_ref_only() - H_true) / np.linalg.norm(H_true)),
        "exact_2r_width": anc_2r.width,
        "lossless_qr_svd_width": anc_comp_lossless.width,
        "lossless_qr_svd_trunc_err": anc_comp_lossless.trunc_rel_err,
        "lossless_qr_svd_actual_rel_err": float(np.linalg.norm(anc_comp_lossless.to_dense_ref_only() - H_true) / np.linalg.norm(H_true)),
        "lossy_qr_svd_width": anc_comp_lossy.width,
        "lossy_qr_svd_reported_trunc_err": round(anc_comp_lossy.trunc_rel_err, 6),
        "lossy_qr_svd_actual_rel_err": round(float(np.linalg.norm(anc_comp_lossy.to_dense_ref_only() - H_true) / np.linalg.norm(H_true)), 6),
    }

    # Build 12 regimes for Task 2 (inner product) & Task 3 (full solver)
    def _make_base(seed_i: int, do=48, di=32, rk=6):
        rg = np.random.default_rng(seed_i)
        Bo = rg.standard_normal((do, rk)) * 0.25
        Ao = rg.standard_normal((rk, di)) * 0.25
        Bn = Bo + rg.standard_normal((do, rk)) * 0.04
        An = Ao + rg.standard_normal((rk, di)) * 0.04
        # Historical task endpoints with both B and A changing -> genuine rank 2r!
        B_s0 = rg.standard_normal((do, rk)) * 0.2
        A_s0 = rg.standard_normal((rk, di)) * 0.2
        B_s1 = B_s0 + rg.standard_normal((do, rk)) * 0.1
        A_s1 = A_s0 + rg.standard_normal((rk, di)) * 0.1
        anc = FactoredAnchor.from_task_endpoints(B_s0, A_s0, B_s1, A_s1)
        # Flip sign if needed so candidate violates constraint
        dW_c = (Bn @ An) - (Bo @ Ao)
        if float(np.sum(dW_c * anc.to_dense_ref_only())) > 0:
            anc = FactoredAnchor(B_tilde=-anc.B_tilde, A_tilde=anc.A_tilde, orig_width=anc.orig_width)
        return Bo, Ao, Bn, An, [anc], rg

    regimes = []
    # 01 random full rank (asymmetric 48x32)
    Bo, Ao, Bn, An, ancs, _ = _make_base(24111, 48, 32, 6)
    regimes.append(("01_random_full_rank_48x32", Bo, Ao, Bn, An, ancs))
    # 02 rank-deficient B (exact rank 3 of 6)
    Bo, Ao, Bn, An, ancs, rg = _make_base(24112, 32, 48, 6)
    U0, _, Vt0 = np.linalg.svd(Bn, full_matrices=False)
    Bn_rd = U0 @ np.diag([1.0, 0.7, 0.4, 0.0, 0.0, 0.0]) @ Vt0
    regimes.append(("02_rank_deficient_B_32x48", Bo, Ao, Bn_rd, An, ancs))
    # 03 ill-conditioned B (cond 1e4)
    Bo, Ao, Bn, An, ancs, _ = _make_base(24113, 48, 32, 6)
    U0, _, Vt0 = np.linalg.svd(Bn, full_matrices=False)
    Bn_ic = U0 @ np.diag(np.geomspace(1.0, 1e-4, 6)) @ Vt0
    regimes.append(("03_ill_cond_B_1e4", Bo, Ao, Bn_ic, An, ancs))
    # 04 A/B scale imbalance 1e4
    Bo, Ao, Bn, An, ancs, _ = _make_base(24114, 48, 32, 6)
    regimes.append(("04_AB_scale_imbalance_1e4", Bo * 1e-2, Ao * 1e2, Bn * 1e-2, An * 1e2, ancs))
    # 05 orthogonal transform O(r)
    Bo, Ao, Bn, An, ancs, rg = _make_base(24115, 48, 32, 6)
    Q_o, _ = np.linalg.qr(rg.standard_normal((6, 6)))
    regimes.append(("05_orthogonal_transform", Bo @ Q_o, Q_o.T @ Ao, Bn @ Q_o, Q_o.T @ An, ancs))
    # 06 GL(r) reparam cond=100
    Bo, Ao, Bn, An, ancs, rg = _make_base(24116, 48, 32, 6)
    Q1, _ = np.linalg.qr(rg.standard_normal((6, 6)))
    Q2, _ = np.linalg.qr(rg.standard_normal((6, 6)))
    S_gl = Q1 @ np.diag(np.geomspace(10.0, 0.1, 6)) @ Q2.T
    S_inv = np.linalg.inv(S_gl)
    regimes.append(("06_glr_reparam_cond100", Bo @ S_gl, S_inv @ Ao, Bn @ S_gl, S_inv @ An, ancs))
    # 07 multi-task 3 anchors (each rank 2r=12)
    Bo, Ao, Bn, An, ancs1, rg = _make_base(24117, 48, 32, 6)
    ancs3 = list(ancs1)
    for k_t in range(2):
        _, _, _, _, a_extra, _ = _make_base(24150 + k_t, 48, 32, 6)
        ancs3.extend(a_extra)
    regimes.append(("07_multi_task_3_anchors", Bo, Ao, Bn, An, ancs3))
    # 08 zero historical update
    Bo, Ao, Bn, An, _, _ = _make_base(24118, 48, 32, 6)
    anc_zero = FactoredAnchor.from_task_endpoints(Bo, Ao, Bo, Ao)
    regimes.append(("08_zero_hist_update", Bo, Ao, Bn, An, [anc_zero]))
    # 09 near-zero constraint
    Bo, Ao, Bn, An, ancs, _ = _make_base(24119, 48, 32, 6)
    dW_c = (Bn @ An) - (Bo @ Ao)
    # Construct anchor nearly orthogonal to dW_c (inner product ~ -1e-7)
    H_orig = ancs[0].to_dense_ref_only()
    # Use a tiny scaling of violation via exact 2r factor
    anc_nz = FactoredAnchor(B_tilde=ancs[0].B_tilde * 1e-7, A_tilde=ancs[0].A_tilde, orig_width=ancs[0].orig_width)
    regimes.append(("09_near_zero_scale_1e7", Bo, Ao, Bn, An, [anc_nz]))
    # 10 infeasible zero-projection anchor
    Bo, Ao, Bn, An, _, _ = _make_base(24120, 48, 32, 6)
    U_n, _, _ = np.linalg.svd(Bn, full_matrices=False)
    P_perp = np.eye(48) - U_n @ U_n.T
    # Factored unrepresentable anchor: B_tilde = P_perp @ Bo (width r), A_tilde = Ao (width r) -> B_new^T B_tilde == 0!
    B_unrep = P_perp @ Bo
    A_unrep = -Ao
    if float(np.sum(((Bn @ An) - (Bo @ Ao)) * (B_unrep @ A_unrep))) > 0:
        B_unrep = -B_unrep
    anc_inf = FactoredAnchor(B_tilde=B_unrep, A_tilde=A_unrep, orig_width=6)
    regimes.append(("10_infeasible_zero_proj", Bo, Ao, Bn, An, [anc_inf]))
    # 11 lossless QR+SVD compressed factor
    Bo, Ao, Bn, An, ancs, _ = _make_base(24121, 48, 32, 6)
    anc_c = ancs[0].compress_qr_svd(rtol=1e-14)
    regimes.append(("11_compressed_factor_lossless", Bo, Ao, Bn, An, [anc_c]))
    # 12 FP32 vs FP64 explicit comparison regime
    Bo, Ao, Bn, An, ancs, _ = _make_base(24122, 48, 32, 6)
    regimes.append(("12_fp32_vs_fp64_check", Bo, Ao, Bn, An, ancs))

    t2_rows, t3_rows = [], []
    for rname, Bo, Ao, Bn, An, ancs in regimes:
        H_dense = [a.to_dense_ref_only() for a in ancs]
        dW_c = (Bn @ An) - (Bo @ Ao)
        B_d = np.concatenate([Bn, Bo], axis=1)
        A_d = np.concatenate([An, -Ao], axis=0)

        # Task 2: Dense FP64 vs Factored FP64 vs Factored FP32 inner product on anchor 0
        c_dense64 = float(np.sum(dW_c * H_dense[0]))
        c_fact64 = factored_inner_product(B_d, A_d, ancs[0].B_tilde, ancs[0].A_tilde)
        c_fact32 = factored_inner_product(
            B_d.astype(np.float32), A_d.astype(np.float32),
            ancs[0].B_tilde.astype(np.float32), ancs[0].A_tilde.astype(np.float32),
        )
        c_scale = float(np.linalg.norm(dW_c) * np.linalg.norm(H_dense[0]))
        abs_err64 = abs(c_fact64 - c_dense64)
        rel_err64 = abs_err64 / max(abs(c_dense64), UNDERFLOW_FLOOR) if abs(c_dense64) > 0 else abs_err64
        norm_err64 = abs_err64 / max(c_scale, UNDERFLOW_FLOOR) if c_scale > 0 else abs_err64
        norm_err32 = abs(c_fact32 - c_dense64) / max(c_scale, UNDERFLOW_FLOOR) if c_scale > 0 else abs(c_fact32 - c_dense64)
        t2_pass = bool(norm_err64 <= 1e-12)
        t2_rows.append({
            "regime": rname, "factor_width": ancs[0].width,
            "dense_fp64": f"{c_dense64:.6e}", "factored_fp64": f"{c_fact64:.6e}", "factored_fp32": f"{c_fact32:.6e}",
            "abs_err_fp64": f"{abs_err64:.2e}", "rel_err_fp64": f"{rel_err64:.2e}",
            "norm_err_fp64": f"{norm_err64:.2e}", "norm_err_fp32": f"{norm_err32:.2e}",
            "passed": t2_pass,
        })

        # Task 3: Full Dense M5 vs Factored M5 head-to-head
        res_d = dense_m5_solve_ref(Bo, Ao, Bn, An, H_dense)
        res_f = factored_m5_solve(Bo, Ao, Bn, An, ancs)

        dW_fin_d = (Bn @ res_d["A_final"]) - (Bo @ Ao)
        dW_fin_f = (Bn @ res_f["A_final"]) - (Bo @ Ao)
        rel_dW_diff = float(np.linalg.norm(dW_fin_f - dW_fin_d) / max(float(np.linalg.norm(dW_fin_d)), 1e-30))
        rel_dA_diff = float(np.linalg.norm(res_f["delta_A"] - res_d["delta_A"]) / max(float(np.linalg.norm(res_d["delta_A"])), 1e-30))
        lam_diff = float(np.max(np.abs(res_f["lam"] - res_d["lam"])))
        obj_diff = abs(res_f["qp_obj"] - res_d["qp_obj"]) if (math.isfinite(res_d["qp_obj"]) and math.isfinite(res_f["qp_obj"])) else 0.0
        c_after_diff = float(np.max(np.abs(np.array(res_f["c_after"]) - np.array(res_d["c_after"]))))
        rb_d = res_d["status"] != "PASS_FEASIBLE"
        rb_f = res_f["status"] != "PASS_FEASIBLE"

        tol_sol = 1e-8 if "ill_cond" in rname or "glr" in rname else 1e-11
        t3_pass = bool(res_d["status"] == res_f["status"] and rb_d == rb_f and rel_dW_diff <= tol_sol and rel_dA_diff <= tol_sol)
        t3_rows.append({
            "regime": rname,
            "dense_status": res_d["status"], "factored_status": res_f["status"],
            "rollback_match": rb_d == rb_f,
            "lam_max_diff": f"{lam_diff:.2e}", "qp_obj_diff": f"{obj_diff:.2e}",
            "kkt_res_factored": f"{res_f['kkt_res']:.2e}" if math.isfinite(res_f["kkt_res"]) else "N/A",
            "max_c_after_diff": f"{c_after_diff:.2e}",
            "rel_dW_final_diff": f"{rel_dW_diff:.2e}",
            "rel_delta_A_diff": f"{rel_dA_diff:.2e}",
            "passed": t3_pass,
        })

    return t1_proof, t2_rows, t3_rows


# ============================================================
# Tasks 4 & 5: Real PEFT Tiny-Qwen2 CPU Integration Test
# ============================================================
def is_mid_layer(module_name: str, num_layers: int) -> bool:
    parts = module_name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            idx = int(parts[i + 1])
            return int(num_layers * 0.30) <= idx <= int(num_layers * 0.75)
    return False


def discover_peft_lora_pairs(model: torch.nn.Module, num_layers: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Discovers real PEFT (lora_A, lora_B) Parameter pairs directly from model.named_parameters().
    Returns (mid_layer_modules, non_mid_layer_modules).
    """
    by_prefix: Dict[str, Dict[str, torch.nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ".lora_A." in name:
            prefix = name.split(".lora_A.")[0]
            by_prefix.setdefault(prefix, {})["A"] = p
            by_prefix[prefix]["A_name"] = name
        elif ".lora_B." in name:
            prefix = name.split(".lora_B.")[0]
            by_prefix.setdefault(prefix, {})["B"] = p
            by_prefix[prefix]["B_name"] = name
        else:
            raise AssertionError(f"Unexpected non-LoRA trainable parameter: {name}")

    mid_mods, non_mid_mods = [], []
    for prefix in sorted(by_prefix.keys()):
        entry = by_prefix[prefix]
        assert "A" in entry and "B" in entry, f"Unpaired LoRA module: {prefix}"
        mod = {"id": prefix, "A": entry["A"], "B": entry["B"], "A_name": entry["A_name"], "B_name": entry["B_name"]}
        if is_mid_layer(prefix, num_layers=num_layers):
            mid_mods.append(mod)
        else:
            non_mid_mods.append(mod)
    return mid_mods, non_mid_mods


def run_tasks_4_5_real_peft_integration() -> Dict[str, Any]:
    torch.manual_seed(24104)
    np.random.seed(24104)

    # 1. Real Qwen2ForCausalLM with tiny config (ZERO downloads!) + EXACT train_loop4.py LoraConfig
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    base_model = Qwen2ForCausalLM(cfg)
    base_model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    num_layers = model.config.num_hidden_layers  # 6 -> mid_layers: int(1.8)=1 .. int(4.5)=4 (4 layers = 16 modules)
    mid_mods, non_mid_mods = discover_peft_lora_pairs(model, num_layers=num_layers)
    all_trainable = [p for p in model.parameters() if p.requires_grad]

    # Verify structure, shapes, dtypes, optimizer membership
    assert len(mid_mods) == 16 and len(non_mid_mods) == 8
    assert len(all_trainable) == 48  # 24 modules * 2
    assert all(p.dtype == torch.float32 for p in all_trainable)

    # Record initial Task 0 endpoints for Task 1 anchor bank
    task_start_B = {m["id"]: m["B"].detach().double().numpy().copy() for m in mid_mods}
    task_start_A = {m["id"]: m["A"].detach().double().numpy().copy() for m in mid_mods}
    anchor_bank: Dict[str, List[FactoredAnchor]] = {m["id"]: [] for m in mid_mods}

    # --- TASK 1 TRAINING (2 optimizer steps with GRAD_ACCUM=4, clip_grad_norm=1.0, fresh AdamW + cosine scheduler) ---
    opt_t1 = torch.optim.AdamW(all_trainable, lr=2e-4, weight_decay=0.01)
    sched_t1 = get_cosine_schedule_with_warmup(opt_t1, num_warmup_steps=1, num_training_steps=4)
    model.train()
    for step_idx in range(2):
        opt_t1.zero_grad(set_to_none=True)
        for mb in range(4):
            inp = torch.randint(0, 256, (2, 16))
            out = model(input_ids=inp, labels=inp)
            (out.loss / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt_t1.step()
        sched_t1.step()
    opt_t1.zero_grad(set_to_none=True)

    # Record exact width-2r FactoredAnchor for Task 1 on all 16 mid-layer modules
    for m in mid_mods:
        anc = FactoredAnchor.from_task_endpoints(
            task_start_B[m["id"]], task_start_A[m["id"]],
            m["B"].detach().double().numpy(), m["A"].detach().double().numpy(),
        )
        anchor_bank[m["id"]].append(anc)

    # --- TASK 2 TRAINING: Fresh AdamW (state=None on step 1!), GRAD_ACCUM=4, Factored M5 before scheduler.step() ---
    opt_t2 = torch.optim.AdamW(all_trainable, lr=2e-4, weight_decay=0.01)
    sched_t2 = get_cosine_schedule_with_warmup(opt_t2, num_warmup_steps=1, num_training_steps=4)

    # Step 1 of Task 2 (fresh AdamW where opt_t2.state[p] is EMPTY before opt.step()!)
    fresh_state_is_empty = all(m["A"] not in opt_t2.state and m["B"] not in opt_t2.state for m in mid_mods)
    snap_mid = {
        m["id"]: (
            m["B"].detach().clone(), m["A"].detach().clone(),
            copy.deepcopy(opt_t2.state.get(m["B"], None)),
            copy.deepcopy(opt_t2.state.get(m["A"], None)),
        )
        for m in mid_mods
    }
    opt_t2.zero_grad(set_to_none=True)
    for mb in range(4):
        inp = torch.randint(0, 256, (2, 16))
        (model(input_ids=inp, labels=inp).loss / 4.0).backward()
    torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
    opt_t2.step()

    # Apply Factored M5 on all 16 mid-layer PEFT modules BEFORE scheduler.step()
    t2_step1_pass = 0
    t2_step1_rb = 0
    t2_step1_statuses = {}
    for m in mid_mods:
        Bo, Ao, stBo, stAo = snap_mid[m["id"]]
        res = factored_m5_solve(
            Bo.double().numpy(), Ao.double().numpy(),
            m["B"].detach().double().numpy(), m["A"].detach().double().numpy(),
            anchor_bank[m["id"]],
        )
        t2_step1_statuses[res["status"]] = t2_step1_statuses.get(res["status"], 0) + 1
        if res["status"] == "PASS_FEASIBLE":
            with torch.no_grad():
                m["A"].copy_(torch.from_numpy(res["A_final"]).to(dtype=m["A"].dtype))
            t2_step1_pass += 1
        else:
            with torch.no_grad():
                m["B"].copy_(Bo)
                m["A"].copy_(Ao)
            if stBo is None:
                opt_t2.state.pop(m["B"], None)
            else:
                opt_t2.state[m["B"]] = copy.deepcopy(stBo)
            if stAo is None:
                opt_t2.state.pop(m["A"], None)
            else:
                opt_t2.state[m["A"]] = copy.deepcopy(stAo)
            t2_step1_rb += 1
    sched_t2.step()
    opt_t2.zero_grad(set_to_none=True)

    # Step 2 of Task 2: Inject an UNREPRESENTABLE anchor on mid_mods[3] so ONLY mid_mods[3] rolls back,
    # verifying selective rollback of mid_mods[3] + full preservation of other 15 mid-layer + 8 non-mid-layer PEFT modules!
    snap_mid2 = {
        m["id"]: (
            m["B"].detach().clone(), m["A"].detach().clone(),
            copy.deepcopy(opt_t2.state.get(m["B"], None)),
            copy.deepcopy(opt_t2.state.get(m["A"], None)),
        )
        for m in mid_mods
    }
    snap_nonmid2 = {
        m["id"]: (m["B"].detach().clone(), m["A"].detach().clone()) for m in non_mid_mods
    }
    opt_t2.zero_grad(set_to_none=True)
    for mb in range(4):
        inp = torch.randint(0, 256, (2, 16))
        (model(input_ids=inp, labels=inp).loss / 4.0).backward()
    torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
    opt_t2.step()

    post_nonmid_states = {
        m["id"]: (
            m["B"].detach().clone(), m["A"].detach().clone(),
            copy.deepcopy(opt_t2.state[m["B"]]), copy.deepcopy(opt_t2.state[m["A"]]),
        )
        for m in non_mid_mods
    }
    post_mid_states = {
        m["id"]: (copy.deepcopy(opt_t2.state[m["B"]]), copy.deepcopy(opt_t2.state[m["A"]]))
        for m in mid_mods
    }

    fail_mod = mid_mods[3]
    Bo_f, Ao_f, _, _ = snap_mid2[fail_mod["id"]]
    Bn_f = fail_mod["B"].detach().double().numpy()
    An_f = fail_mod["A"].detach().double().numpy()
    U_f, _, _ = np.linalg.svd(Bn_f, full_matrices=False)
    P_perp_f = np.eye(Bn_f.shape[0]) - U_f @ U_f.T
    B_unrep_f = P_perp_f @ Bo_f.double().numpy()
    A_unrep_f = -Ao_f.double().numpy()
    if float(np.sum(((Bn_f @ An_f) - (Bo_f.double().numpy() @ Ao_f.double().numpy())) * (B_unrep_f @ A_unrep_f))) > 0:
        B_unrep_f = -B_unrep_f
    unrep_anc = FactoredAnchor(B_tilde=B_unrep_f, A_tilde=A_unrep_f, orig_width=B_unrep_f.shape[1])

    rolled_back_ids = []
    for idx_m, m in enumerate(mid_mods):
        Bo, Ao, stBo, stAo = snap_mid2[m["id"]]
        ancs_use = [unrep_anc] if idx_m == 3 else anchor_bank[m["id"]]
        res = factored_m5_solve(
            Bo.double().numpy(), Ao.double().numpy(),
            m["B"].detach().double().numpy(), m["A"].detach().double().numpy(),
            ancs_use,
        )
        if res["status"] == "PASS_FEASIBLE":
            with torch.no_grad():
                m["A"].copy_(torch.from_numpy(res["A_final"]).to(dtype=m["A"].dtype))
        else:
            with torch.no_grad():
                m["B"].copy_(Bo)
                m["A"].copy_(Ao)
            if stBo is None:
                opt_t2.state.pop(m["B"], None)
            else:
                opt_t2.state[m["B"]] = copy.deepcopy(stBo)
            if stAo is None:
                opt_t2.state.pop(m["A"], None)
            else:
                opt_t2.state[m["A"]] = copy.deepcopy(stAo)
            rolled_back_ids.append(m["id"])
    sched_t2.step()
    opt_t2.zero_grad(set_to_none=True)

    # Verify selective rollback exactness & non-mid-layer untouched
    fail_mod_exact = (
        fail_mod["id"] in rolled_back_ids
        and torch.equal(fail_mod["B"].detach(), snap_mid2[fail_mod["id"]][0])
        and torch.equal(fail_mod["A"].detach(), snap_mid2[fail_mod["id"]][1])
        and recursive_state_equal(opt_t2.state.get(fail_mod["B"], None), snap_mid2[fail_mod["id"]][2])[0]
        and recursive_state_equal(opt_t2.state.get(fail_mod["A"], None), snap_mid2[fail_mod["id"]][3])[0]
    )
    non_mid_preserved = all(
        torch.equal(m["B"].detach(), post_nonmid_states[m["id"]][0])
        and torch.equal(m["A"].detach(), post_nonmid_states[m["id"]][1])
        and recursive_state_equal(opt_t2.state[m["B"]], post_nonmid_states[m["id"]][2])[0]
        and recursive_state_equal(opt_t2.state[m["A"]], post_nonmid_states[m["id"]][3])[0]
        for m in non_mid_mods
    )
    other_mid_opt_preserved = all(
        recursive_state_equal(opt_t2.state[m["B"]], post_mid_states[m["id"]][0])[0]
        and recursive_state_equal(opt_t2.state[m["A"]], post_mid_states[m["id"]][1])[0]
        for i_m, m in enumerate(mid_mods) if i_m != 3 and m["id"] not in rolled_back_ids
    )
    grads_cleared = all(p.grad is None for p in all_trainable)

    # Step N+1 recovery check (Step 3 of Task 2)
    opt_t2.zero_grad(set_to_none=True)
    for mb in range(4):
        inp = torch.randint(0, 256, (2, 16))
        (model(input_ids=inp, labels=inp).loss / 4.0).backward()
    torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
    opt_t2.step()
    sched_t2.step()
    opt_t2.zero_grad(set_to_none=True)
    expected_fail_step_after_n1 = (int(snap_mid2[fail_mod["id"]][3]["step"].item()) if snap_mid2[fail_mod["id"]][3] is not None else 0) + 1
    step_n1_ok = int(opt_t2.state[fail_mod["A"]]["step"].item()) == expected_fail_step_after_n1 and all(
        int(opt_t2.state[m["A"]]["step"].item()) == 3 for m in non_mid_mods
    )

    # Task 3 fresh AdamW check: anchors from Task 1 still intact after fresh optimizer init
    opt_t3 = torch.optim.AdamW(all_trainable, lr=2e-4, weight_decay=0.01)
    anchors_persisted = all(len(anchor_bank[m["id"]]) == 1 and anchor_bank[m["id"]][0].width == 32 for m in mid_mods)

    return {
        "model_class": type(base_model).__name__,
        "peft_class": type(model).__name__,
        "num_layers": num_layers,
        "mid_layer_modules": len(mid_mods),
        "non_mid_layer_modules": len(non_mid_mods),
        "total_trainable_tensors": len(all_trainable),
        "sample_A_name": mid_mods[0]["A_name"],
        "sample_B_name": mid_mods[0]["B_name"],
        "all_lora_fp32": True,
        "fresh_adamw_state_empty_verified": fresh_state_is_empty,
        "t2_step1_mid_pass": t2_step1_pass,
        "t2_step1_mid_rollback": t2_step1_rb,
        "t2_step1_statuses": t2_step1_statuses,
        "selective_fail_mod_bit_exact": fail_mod_exact,
        "non_mid_layers_untouched": non_mid_preserved,
        "other_mid_opt_states_untouched": other_mid_opt_preserved,
        "grads_cleared": grads_cleared,
        "step_n1_recovered": step_n1_ok,
        "task3_fresh_opt_anchors_persisted": anchors_persisted,
        "overall_peft_cpu_pass": bool(
            fresh_state_is_empty and fail_mod_exact and non_mid_preserved
            and other_mid_opt_preserved and grads_cleared and step_n1_ok and anchors_persisted
        ),
    }


# ============================================================
# Task 6: Exact Recomputed Memory & FLOPs (r, 2r, compressed, 1..4 tasks, FP32/FP64)
# ============================================================
def run_task6_recomputed_costs() -> List[Dict[str, Any]]:
    MB = 1024 ** 2
    specs = [
        ("Qwen/Qwen2.5-1.5B-Instruct", 14, 16, [(1536, 1536), (256, 1536), (8960, 1536), (1536, 8960)]),
        ("HuggingFaceTB/SmolLM2-1.7B-Instruct", 12, 16, [(2048, 2048), (2048, 2048), (8192, 2048), (2048, 8192)]),
    ]
    rows = []
    for mname, n_mid, r, projs in specs:
        per_layer_ab = sum(r * (do + di) for do, di in projs)
        mid_ab = n_mid * per_layer_ab
        param_snap_fp32_mb = mid_ab * 4 / MB
        adamw_snap_fp32_mb = mid_ab * 4 * 2 / MB
        # Largest single-module SVD temp (up_proj / down_proj: d_out x r in FP64)
        max_do = max(do for do, _ in projs)
        svd_temp_fp64_mb = (max_do * r + r * r + r) * 8 / MB
        qp_work_fp64_kb = (4 * 4 + 4) * 8 / 1024.0

        for width_label, q in [("rank_r_16_INEXACT", r), ("exact_2r_32", 2 * r), ("compressed_est_24", int(1.5 * r))]:
            per_task_elems = n_mid * sum(q * (do + di) for do, di in projs)
            for n_tasks in [1, 2, 3, 4]:
                fp32_mb = per_task_elems * 4 * n_tasks / MB
                fp64_mb = per_task_elems * 8 * n_tasks / MB
                # Per-step FLOPs across all mid-layer modules:
                # SVD(B_new): 2 * do * r^2
                # Per task: U_r^T B_tilde (2*do*r*q) + C @ A_tilde (2*r*q*di) + inner prod (2*do*2r*q + 2*di*2r*q)
                svd_flops = n_mid * sum(2 * do * (r ** 2) for do, _ in projs)
                proj_flops = n_tasks * n_mid * sum(2 * (do + di) * (3 * r * q) for do, di in projs)
                total_mflops = (svd_flops + proj_flops) / 1e6
                rows.append({
                    "model": mname,
                    "mid_modules": n_mid * 4,
                    "factor_mode": width_label,
                    "factor_width_q": q,
                    "n_hist_tasks": n_tasks,
                    "anchors_fp32_mb": round(fp32_mb, 2),
                    "anchors_fp64_mb": round(fp64_mb, 2),
                    "param_snap_fp32_mb": round(param_snap_fp32_mb, 2),
                    "adamw_snap_fp32_mb": round(adamw_snap_fp32_mb, 2),
                    "svd_temp_fp64_mb": round(svd_temp_fp64_mb, 3),
                    "qp_work_fp64_kb": round(qp_work_fp64_kb, 3),
                    "total_fp32_anchors_plus_snap_mb": round(fp32_mb + param_snap_fp32_mb + adamw_snap_fp32_mb, 2),
                    "total_fp64_anchors_plus_snap_mb": round(fp64_mb + param_snap_fp32_mb + adamw_snap_fp32_mb, 2),
                    "mflops_per_step": round(total_mflops, 2),
                })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    env = get_env_info()
    print("[ENV]", json.dumps(env, indent=2))

    t1_proof, t2_rows, t3_rows = run_tasks_1_2_3_factored_vs_dense()
    with open("task1_factor_width_proof.json", "w", encoding="utf-8") as f:
        json.dump(t1_proof, f, indent=2)
    with open("task2_factored_vs_dense_ip.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t2_rows[0].keys()))
        w.writeheader()
        w.writerows(t2_rows)
    with open("task3_factored_vs_dense_solver.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t3_rows[0].keys()))
        w.writeheader()
        w.writerows(t3_rows)
    print(f"[TASK1 2r PROOF] naive_r_err={t1_proof['naive_rank_r_rel_err']} | exact_2r_err={t1_proof['exact_2r_rel_err']:.2e}")
    print(f"[TASK2 IP EQUIV] pass={sum(x['passed'] for x in t2_rows)}/{len(t2_rows)}")
    print(f"[TASK3 SOLVER EQUIV] pass={sum(x['passed'] for x in t3_rows)}/{len(t3_rows)}")

    t45 = run_tasks_4_5_real_peft_integration()
    with open("task4_5_real_peft_cpu_integration.json", "w", encoding="utf-8") as f:
        json.dump(t45, f, indent=2)
    print(f"[TASKS 4&5 REAL PEFT CPU] overall_pass={t45['overall_peft_cpu_pass']} | mid={t45['mid_layer_modules']} non_mid={t45['non_mid_layer_modules']}")

    t6_rows = run_task6_recomputed_costs()
    with open("task6_recomputed_costs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t6_rows[0].keys()))
        w.writeheader()
        w.writerows(t6_rows)
    print(f"[TASK6 COSTS] rows={len(t6_rows)}")
    print(f"[DONE] total_elapsed_sec={time.perf_counter() - t0:.2f}")


if __name__ == "__main__":
    main()
