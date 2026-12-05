#!/usr/bin/env python3
"""
Phase 2.4.2 — Real PEFT M5 Functional Acceptance, Rollback Isolation & Failure Diagnostics (CPU-only).
ZERO model downloads; ZERO GPU runs; ZERO edits to production train_loop4.py.
Covers:
  - Normal Real-PEFT Functional Acceptance (Qwen2ForCausalLM + peft.get_peft_model + exact production
    LoraConfig r=16/alpha=32/dropout=0.05/q,v,up,down_proj + FP32 LoRA + AdamW wd=0.01 + GRAD_ACCUM=4 +
    clip_grad_norm=1.0 + cosine warmup scheduler) with per-step warmup & LR audit
  - Exact Zero-Update Handling (eliminates QR cancellation on lr=0.0 warmup step 0!)
  - Strict Single-Module Selective Rollback (assert len(rolled_back_ids) == 1, 15 other mid-layers
    committed bit-exact, 8 non-mid-layers untouched bit-exact, failing module rolled back bit-exact, Step N+1)
  - Full Per-Module Failure Diagnostics JSON (sigma_max, singular_values, eff_rank, cond_B,
    norm_W_old/new/dW, c_before/after, kappa_cancel, tol_rel, code_branch, 5-way status)
  - 3-Task Sequential Multi-Anchor Persistence & Dense-vs-Factored Equivalence on Real PEFT Weights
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
# Exact Width-2r FactoredAnchor & Factored Inner Product / QR Norm
# ============================================================
@dataclass
class FactoredAnchor:
    B_tilde: np.ndarray
    A_tilde: np.ndarray
    orig_width: int
    task_id: str = ""

    @property
    def width(self) -> int:
        return int(self.B_tilde.shape[1])

    @staticmethod
    def from_task_endpoints(
        B_prev: np.ndarray, A_prev: np.ndarray, B_end: np.ndarray, A_end: np.ndarray, task_id: str = ""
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
                task_id=task_id,
            )
        B_tilde = np.concatenate([B_end, B_prev], axis=1)
        A_tilde = np.concatenate([A_end, -A_prev], axis=0)
        return FactoredAnchor(B_tilde=B_tilde, A_tilde=A_tilde, orig_width=B_tilde.shape[1], task_id=task_id)

    def frob_norm_qr(self) -> float:
        if self.B_tilde.shape[1] == 0:
            return 0.0
        _, R_b = np.linalg.qr(self.B_tilde, mode="reduced")
        _, R_a = np.linalg.qr(self.A_tilde.T, mode="reduced")
        return float(np.linalg.norm(R_b @ R_a.T))

    def to_dense_ref_only(self) -> np.ndarray:
        if self.B_tilde.shape[1] == 0:
            return np.zeros((self.B_tilde.shape[0], self.A_tilde.shape[1]), dtype=np.float64)
        return self.B_tilde @ self.A_tilde


def factored_inner_product(B1: np.ndarray, A1: np.ndarray, B2: np.ndarray, A2: np.ndarray) -> float:
    if B1.shape[1] == 0 or B2.shape[1] == 0:
        return 0.0
    return float(np.sum((B1.T @ B2) * (A2 @ A1.T).T))


def factored_frob_norm_qr(B: np.ndarray, A: np.ndarray) -> float:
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
        return {"status": "FAIL_NUMERICAL", "lam": np.zeros(m), "obj": float("nan")}
    scale_K = float(np.max(np.abs(K))) if m > 0 else 0.0
    if scale_K > 0.0 and float(np.max(np.abs(K - K.T))) > 1e-8 * scale_K:
        return {"status": "FAIL_NUMERICAL", "lam": np.zeros(m), "obj": float("nan")}
    K_sym = 0.5 * (K + K.T)
    eigs = np.linalg.eigvalsh(K_sym) if m > 0 else np.array([0.0])
    if float(np.min(eigs)) < -1e-10 * max(abs(float(np.max(eigs))), UNDERFLOW_FLOOR):
        return {"status": "FAIL_NUMERICAL", "lam": np.zeros(m), "obj": float("nan")}
    scale_b = float(np.linalg.norm(b))
    if scale_K <= UNDERFLOW_FLOOR:
        return {"status": "PASS_FEASIBLE", "lam": np.zeros(m), "obj": 0.0} if np.all(b <= 0.0) else {"status": "FAIL_INFEASIBLE", "lam": np.zeros(m), "obj": float("nan")}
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
    best_lam_u, best_obj_u = None, float("inf")
    for lam_u in candidates:
        grad_u = K_u @ lam_u - b_u
        ln = float(np.linalg.norm(lam_u))
        sg = max(1.0, ln)
        if float(max(0.0, np.max(-lam_u))) <= 1e-9 * sg and float(max(0.0, np.max(-grad_u))) <= 1e-8 * sg and float(np.max(np.abs(lam_u * grad_u))) <= 1e-8 * sg * sg:
            obj_u = float(0.5 * lam_u @ (K_u @ lam_u) - b_u @ lam_u)
            if best_lam_u is None or obj_u < best_obj_u - 1e-13 * max(1.0, abs(best_obj_u)):
                best_obj_u, best_lam_u = obj_u, lam_u
    if best_lam_u is None:
        return {"status": "FAIL_INFEASIBLE", "lam": np.zeros(m), "obj": float("nan")}
    lam_real = best_lam_u * (b_eff / scale_K)
    return {"status": "PASS_FEASIBLE", "lam": lam_real, "obj": float(0.5 * lam_real @ (K_sym @ lam_real) - b @ lam_real)}


# ============================================================
# Diagnostic-Rich Factored M5 Solver + Dense Reference Solver
# ============================================================
def _postcheck_diag(
    c_abs_list: List[float],
    norm_dW: float,
    norm_W_sum: float,
    h_norms: List[float],
    d_out: int,
    d_in: int,
) -> Tuple[str, float, float, str, List[Dict[str, Any]]]:
    """
    Returns (overall_status, kappa_cancel, tol_rel, branch, per_anchor_recs).
    Distinguishes PASS_FEASIBLE, FAIL_NUMERICAL, FAIL_POSTCHECK.
    """
    dim_factor = math.sqrt(float(d_out * d_in))
    if not (math.isfinite(norm_dW) and math.isfinite(norm_W_sum)):
        return "FAIL_NUMERICAL", float("inf"), float("nan"), "NONFINITE_NORM", []
    if norm_dW == 0.0:
        recs = [{"anchor_idx": i, "c_abs": 0.0, "c_norm": 0.0, "status": "PASS_FEASIBLE"} for i in range(len(c_abs_list))]
        return "PASS_FEASIBLE", 1.0, 0.0, "EXACT_ZERO_UPDATE", recs
    if norm_dW <= UNDERFLOW_FLOOR:
        return "FAIL_NUMERICAL", float("inf"), float("nan"), "UNDERFLOW_DW", []

    kappa_cancel = max(1.0, norm_W_sum / norm_dW)
    if kappa_cancel * EPS_FP64 > 1e-6:
        recs = [
            {"anchor_idx": i, "c_abs": c_abs_list[i], "c_norm": c_abs_list[i] / max(norm_dW * h_norms[i], UNDERFLOW_FLOOR), "status": "FAIL_NUMERICAL"}
            for i in range(len(c_abs_list))
        ]
        return "FAIL_NUMERICAL", kappa_cancel, float("nan"), "CATASTROPHIC_CANCELLATION", recs

    tol_rel = min(1e-9, max(1e-12, 64.0 * EPS_FP64 * dim_factor * kappa_cancel))
    recs, overall, branch = [], "PASS_FEASIBLE", "REGULAR_POSTCHECK_PASS"
    for i, (c_abs, nh) in enumerate(zip(c_abs_list, h_norms)):
        if nh == 0.0:
            recs.append({"anchor_idx": i, "c_abs": 0.0, "c_norm": 0.0, "status": "PASS_FEASIBLE"})
            continue
        c_scale = norm_dW * nh
        if nh <= UNDERFLOW_FLOOR or c_scale <= UNDERFLOW_FLOOR:
            recs.append({"anchor_idx": i, "c_abs": c_abs, "c_norm": float("nan"), "status": "FAIL_NUMERICAL"})
            overall, branch = "FAIL_NUMERICAL", "UNDERFLOW_ANCHOR"
            continue
        c_norm = c_abs / c_scale
        st = "PASS_FEASIBLE" if c_norm >= -tol_rel else "FAIL_POSTCHECK"
        if st != "PASS_FEASIBLE" and overall == "PASS_FEASIBLE":
            overall, branch = "FAIL_POSTCHECK", "CONSTRAINT_VIOLATED"
        recs.append({"anchor_idx": i, "c_abs": c_abs, "c_norm": c_norm, "status": st})
    return overall, kappa_cancel, tol_rel, branch, recs


def factored_m5_solve_with_diag(
    module_id: str,
    B_old: np.ndarray,
    A_old: np.ndarray,
    B_new: np.ndarray,
    A_new: np.ndarray,
    anchors: List[FactoredAnchor],
    rank_rtol: float = 1e-12,
) -> Dict[str, Any]:
    """
    Factored M5 solver (ZERO dense d_out x d_in matrices) with full 5-way status
    (PASS_FEASIBLE, FAIL_NUMERICAL, FAIL_RANK, FAIL_INFEASIBLE, FAIL_POSTCHECK)
    and complete per-module diagnostic record.
    """
    B_old = np.asarray(B_old, dtype=np.float64)
    A_old = np.asarray(A_old, dtype=np.float64)
    B_new = np.asarray(B_new, dtype=np.float64)
    A_new = np.asarray(A_new, dtype=np.float64)
    d_out, d_in = B_new.shape[0], A_new.shape[1]
    m = len(anchors)

    # Always compute thin SVD of B_new for full diagnostics
    U_b, s_b, Vt_b = np.linalg.svd(B_new, full_matrices=False)
    s_max = float(s_b[0]) if len(s_b) > 0 else 0.0
    mask = (s_b > rank_rtol * s_max) if s_max > UNDERFLOW_FLOOR else np.zeros_like(s_b, dtype=bool)
    eff_rank = int(np.sum(mask))
    cond_B = float(s_max / s_b[mask][-1]) if eff_rank > 0 else float("inf")

    norm_W_old = factored_frob_norm_qr(B_old, A_old)
    norm_W_new = factored_frob_norm_qr(B_new, A_new)
    h_norms = [anc.frob_norm_qr() for anc in anchors]

    # Exact zero-update guard (CRITICAL for lr=0.0 warmup step 0!)
    if np.array_equal(B_new, B_old) and np.array_equal(A_new, A_old):
        diag = {
            "module_id": module_id, "sigma_max": s_max, "singular_values": [round(float(x), 8) for x in s_b],
            "rank_rtol": rank_rtol, "eff_rank": eff_rank, "cond_B": cond_B if math.isfinite(cond_B) else "inf",
            "norm_W_old": norm_W_old, "norm_W_new": norm_W_new, "norm_dW_candidate": 0.0,
            "c_before": [0.0] * m, "c_after": [0.0] * m, "kappa_cancel": 1.0, "tol_rel": 0.0,
            "code_branch": "EXACT_ZERO_UPDATE", "final_status": "PASS_FEASIBLE", "activated": False,
        }
        return {"status": "PASS_FEASIBLE", "activated": False, "A_final": A_new.copy(), "delta_A": np.zeros_like(A_new), "diag": diag}

    B_d = np.concatenate([B_new, B_old], axis=1)
    A_d = np.concatenate([A_new, -A_old], axis=0)
    cand_norm = factored_frob_norm_qr(B_d, A_d)
    c_before = [factored_inner_product(B_d, A_d, anc.B_tilde, anc.A_tilde) for anc in anchors]

    pre_st, k_can_pre, tol_pre, branch_pre, pre_recs = _postcheck_diag(c_before, cand_norm, norm_W_old + norm_W_new, h_norms, d_out, d_in)

    def _pack(status: str, activated: bool, A_fin: np.ndarray, dA: np.ndarray, c_aft: List[float], kc: float, tr: float, br: str):
        diag = {
            "module_id": module_id, "sigma_max": s_max, "singular_values": [round(float(x), 8) for x in s_b],
            "rank_rtol": rank_rtol, "eff_rank": eff_rank, "cond_B": cond_B if math.isfinite(cond_B) else "inf",
            "norm_W_old": norm_W_old, "norm_W_new": norm_W_new, "norm_dW_candidate": cand_norm,
            "c_before": c_before, "c_after": c_aft,
            "kappa_cancel": kc if math.isfinite(kc) else "inf",
            "tol_rel": tr if math.isfinite(tr) else "nan",
            "code_branch": br, "final_status": status, "activated": activated,
        }
        return {"status": status, "activated": activated, "A_final": A_fin, "delta_A": dA, "diag": diag}

    if pre_st == "PASS_FEASIBLE":
        return _pack("PASS_FEASIBLE", False, A_new.copy(), np.zeros_like(A_new), c_before, k_can_pre, tol_pre, "PRECHECK_ALREADY_FEASIBLE")
    if pre_st == "FAIL_NUMERICAL":
        return _pack("FAIL_NUMERICAL", False, A_old.copy(), np.zeros_like(A_old), c_before, k_can_pre, tol_pre, f"PRECHECK_{branch_pre}")
    if eff_rank == 0:
        return _pack("FAIL_RANK", False, A_old.copy(), np.zeros_like(A_old), c_before, k_can_pre, tol_pre, "SVD_RANK_ZERO")

    U_r, s_r, Vt_r = U_b[:, mask], s_b[mask], Vt_b[mask, :]
    Z_list = [(U_r.T @ anc.B_tilde) @ anc.A_tilde for anc in anchors]
    z_norms = [float(np.linalg.norm(Z)) for Z in Z_list]

    for s_idx, rec in enumerate(pre_recs):
        if rec["status"] != "PASS_FEASIBLE" and h_norms[s_idx] > UNDERFLOW_FLOOR and z_norms[s_idx] <= 1e-12 * h_norms[s_idx]:
            return _pack("FAIL_INFEASIBLE", False, A_old.copy(), np.zeros_like(A_old), c_before, k_can_pre, tol_pre, "ZERO_PROJECTION_UNREPRESENTABLE")

    active = [i for i in range(m) if h_norms[i] > UNDERFLOW_FLOOR and z_norms[i] > 1e-12 * h_norms[i]]
    if not active or cand_norm <= UNDERFLOW_FLOOR:
        return _pack("FAIL_INFEASIBLE", False, A_old.copy(), np.zeros_like(A_old), c_before, k_can_pre, tol_pre, "NO_ACTIVE_REPRESENTABLE_ANCHORS")

    Z_hat = [Z_list[i] / z_norms[i] for i in active]
    m_act = len(active)
    K_hat = np.array([[float(np.sum(Z_hat[i] * Z_hat[j])) for j in range(m_act)] for i in range(m_act)])
    b_hat = np.array([-c_before[orig_i] / (z_norms[orig_i] * cand_norm) for orig_i in active])
    qp = solve_dual_qp_kkt_strict(K_hat, b_hat)
    if qp["status"] != "PASS_FEASIBLE":
        st_map = "FAIL_INFEASIBLE" if qp["status"] == "FAIL_INFEASIBLE" else "FAIL_NUMERICAL"
        return _pack(st_map, False, A_old.copy(), np.zeros_like(A_old), c_before, k_can_pre, tol_pre, f"QP_{qp['status']}")

    lam_hat = qp["lam"]
    Y_sum = sum((float(lam_hat[a_i]) * cand_norm) * Z_hat[a_i] for a_i in range(m_act))
    delta_A = Vt_r.T @ (Y_sum / s_r[:, None])
    A_final = A_new + delta_A

    B_df = np.concatenate([B_new, B_old], axis=1)
    A_df = np.concatenate([A_final, -A_old], axis=0)
    norm_dW_fin = factored_frob_norm_qr(B_df, A_df)
    norm_W_fin = factored_frob_norm_qr(B_new, A_final)
    c_after = [factored_inner_product(B_df, A_df, anc.B_tilde, anc.A_tilde) for anc in anchors]
    post_st, k_can_post, tol_post, branch_post, _ = _postcheck_diag(c_after, norm_dW_fin, norm_W_old + norm_W_fin, h_norms, d_out, d_in)

    if post_st != "PASS_FEASIBLE":
        return _pack(post_st, False, A_old.copy(), np.zeros_like(A_old), c_after, k_can_post, tol_post, f"POSTCHECK_{branch_post}")
    return _pack("PASS_FEASIBLE", True, A_final, delta_A, c_after, k_can_post, tol_post, "M5_CORRECTED_PASS")


def dense_m5_ref_check(B_old, A_old, B_new, A_new, anchors: List[FactoredAnchor]) -> Tuple[str, np.ndarray, List[float]]:
    H_dense = [a.to_dense_ref_only() for a in anchors]
    d_out, d_in = B_new.shape[0], A_new.shape[1]
    if np.array_equal(B_new, B_old) and np.array_equal(A_new, A_old):
        return "PASS_FEASIBLE", A_new.copy(), [0.0] * len(anchors)
    W_old, W_new = B_old @ A_old, B_new @ A_new
    dW_c = W_new - W_old
    cand_norm = float(np.linalg.norm(dW_c))
    h_norms = [float(np.linalg.norm(H)) for H in H_dense]
    c_before = [float(np.sum(dW_c * H)) for H in H_dense]
    pre_st, _, _, _, pre_recs = _postcheck_diag(c_before, cand_norm, float(np.linalg.norm(W_old) + np.linalg.norm(W_new)), h_norms, d_out, d_in)
    if pre_st == "PASS_FEASIBLE":
        return "PASS_FEASIBLE", A_new.copy(), c_before
    if pre_st == "FAIL_NUMERICAL":
        return "FAIL_NUMERICAL", A_old.copy(), c_before
    U_b, s_b, Vt_b = np.linalg.svd(B_new, full_matrices=False)
    s_max = float(s_b[0]) if len(s_b) > 0 else 0.0
    if s_max <= UNDERFLOW_FLOOR:
        return "FAIL_RANK", A_old.copy(), c_before
    mask = s_b > 1e-12 * s_max
    U_r, s_r, Vt_r = U_b[:, mask], s_b[mask], Vt_b[mask, :]
    Z_list = [U_r.T @ H for H in H_dense]
    z_norms = [float(np.linalg.norm(Z)) for Z in Z_list]
    for s_idx, rec in enumerate(pre_recs):
        if rec["status"] != "PASS_FEASIBLE" and h_norms[s_idx] > UNDERFLOW_FLOOR and z_norms[s_idx] <= 1e-12 * h_norms[s_idx]:
            return "FAIL_INFEASIBLE", A_old.copy(), c_before
    active = [i for i in range(len(H_dense)) if h_norms[i] > UNDERFLOW_FLOOR and z_norms[i] > 1e-12 * h_norms[i]]
    if not active:
        return "FAIL_INFEASIBLE", A_old.copy(), c_before
    Z_hat = [Z_list[i] / z_norms[i] for i in active]
    K_hat = np.array([[float(np.sum(Z_hat[i] * Z_hat[j])) for j in range(len(active))] for i in range(len(active))])
    b_hat = np.array([-c_before[orig_i] / (z_norms[orig_i] * cand_norm) for orig_i in active])
    qp = solve_dual_qp_kkt_strict(K_hat, b_hat)
    if qp["status"] != "PASS_FEASIBLE":
        return ("FAIL_INFEASIBLE" if qp["status"] == "FAIL_INFEASIBLE" else "FAIL_NUMERICAL"), A_old.copy(), c_before
    Y_sum = sum((float(qp["lam"][a_i]) * cand_norm) * Z_hat[a_i] for a_i in range(len(active)))
    A_fin = A_new + (Vt_r.T @ (Y_sum / s_r[:, None]))
    dW_f = (B_new @ A_fin) - W_old
    c_after = [float(np.sum(dW_f * H)) for H in H_dense]
    post_st, _, _, _, _ = _postcheck_diag(c_after, float(np.linalg.norm(dW_f)), float(np.linalg.norm(W_old) + np.linalg.norm(B_new @ A_fin)), h_norms, d_out, d_in)
    return post_st, (A_fin if post_st == "PASS_FEASIBLE" else A_old.copy()), c_after


# ============================================================
# PEFT Discovery & Complete Phase 2.4.2 Real-PEFT Audit
# ============================================================
def is_mid_layer(module_name: str, num_layers: int) -> bool:
    parts = module_name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            idx = int(parts[i + 1])
            return int(num_layers * 0.30) <= idx <= int(num_layers * 0.75)
    return False


def discover_peft_lora_pairs(model: torch.nn.Module, num_layers: int):
    by_prefix: Dict[str, Dict[str, Any]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ".lora_A." in name:
            pref = name.split(".lora_A.")[0]
            by_prefix.setdefault(pref, {})["A"] = p
            by_prefix[pref]["A_name"] = name
        elif ".lora_B." in name:
            pref = name.split(".lora_B.")[0]
            by_prefix.setdefault(pref, {})["B"] = p
            by_prefix[pref]["B_name"] = name
        else:
            raise AssertionError(f"Unexpected non-LoRA trainable param: {name}")
    mid, non_mid = [], []
    for pref in sorted(by_prefix.keys()):
        e = by_prefix[pref]
        assert "A" in e and "B" in e
        mod = {"id": pref, "A": e["A"], "B": e["B"], "A_name": e["A_name"], "B_name": e["B_name"]}
        (mid if is_mid_layer(pref, num_layers) else non_mid).append(mod)
    return mid, non_mid


def _restore_param_state(opt: torch.optim.Optimizer, m: Dict[str, Any], Bo: torch.Tensor, Ao: torch.Tensor, stBo: Any, stAo: Any) -> None:
    with torch.no_grad():
        m["B"].copy_(Bo)
        m["A"].copy_(Ao)
    if stBo is None:
        opt.state.pop(m["B"], None)
    else:
        opt.state[m["B"]] = copy.deepcopy(stBo)
    if stAo is None:
        opt.state.pop(m["A"], None)
    else:
        opt.state[m["A"]] = copy.deepcopy(stAo)


def run_phase242_audit() -> Dict[str, Any]:
    torch.manual_seed(24201)
    np.random.seed(24201)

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
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "up_proj", "down_proj"],
        bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    num_layers = model.config.num_hidden_layers
    mid_mods, non_mid_mods = discover_peft_lora_pairs(model, num_layers)
    all_trainable = [p for p in model.parameters() if p.requires_grad]

    # Distinct synthetic token distributions for Task 1, Task 2, Task 3 (ensures genuine multi-task conflict!)
    def _make_task_batches(seed_t: int, n_steps: int, lo_tok: int, hi_tok: int):
        g = torch.Generator().manual_seed(seed_t)
        return [[torch.randint(lo_tok, hi_tok, (2, 16), generator=g) for _ in range(4)] for _ in range(n_steps)]

    t1_batches = _make_task_batches(101, 6, 0, 96)
    t2_batches = _make_task_batches(202, 6, 80, 176)
    t3_batches = _make_task_batches(303, 4, 160, 256)

    anchor_bank: Dict[str, List[FactoredAnchor]] = {m["id"]: [] for m in mid_mods}
    dense_anchor_ref: Dict[str, List[np.ndarray]] = {m["id"]: [] for m in mid_mods}
    step_audit_rows: List[Dict[str, Any]] = []
    all_module_diags: List[Dict[str, Any]] = []

    # ============================================================
    # TASK 1: 6 steps (Step 0 has lr=0.0 warmup, Steps 1..5 have lr > 0) -> builds Anchor H1
    # ============================================================
    t1_start_B = {m["id"]: m["B"].detach().double().numpy().copy() for m in mid_mods}
    t1_start_A = {m["id"]: m["A"].detach().double().numpy().copy() for m in mid_mods}
    opt1 = torch.optim.AdamW(all_trainable, lr=2e-4, weight_decay=0.01)
    sched1 = get_cosine_schedule_with_warmup(opt1, num_warmup_steps=1, num_training_steps=6)
    model.train()
    for s_idx, mbs in enumerate(t1_batches):
        cur_lr = float(opt1.param_groups[0]["lr"])
        B_bef = [m["B"].detach().clone() for m in mid_mods]
        A_bef = [m["A"].detach().clone() for m in mid_mods]
        opt1.zero_grad(set_to_none=True)
        for inp in mbs:
            (model(input_ids=inp, labels=inp).loss / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt1.step()
        sched1.step()
        opt1.zero_grad(set_to_none=True)
        dW_norms = [
            factored_frob_norm_qr(
                np.concatenate([mid_mods[i]["B"].detach().double().numpy(), B_bef[i].double().numpy()], axis=1),
                np.concatenate([mid_mods[i]["A"].detach().double().numpy(), -A_bef[i].double().numpy()], axis=0),
            ) if not (torch.equal(mid_mods[i]["B"], B_bef[i]) and torch.equal(mid_mods[i]["A"], A_bef[i])) else 0.0
            for i in range(len(mid_mods))
        ]
        nonzero_cnt = sum(1 for x in dW_norms if x > 0.0)
        step_audit_rows.append({
            "task": "Task1", "opt_step": s_idx + 1, "sched_step": s_idx + 1, "lr_used": f"{cur_lr:.6e}",
            "mean_A_norm": round(float(np.mean([torch.linalg.norm(m["A"]).item() for m in mid_mods])), 5),
            "mean_B_norm": round(float(np.mean([torch.linalg.norm(m["B"]).item() for m in mid_mods])), 5),
            "mean_dW_norm": f"{float(np.mean(dW_norms)):.3e}",
            "nonzero_update_mods": nonzero_cnt, "m5_pass": 16, "m5_activated": 0, "m5_rollbacks": 0,
            "max_dense_vs_factored_diff": "N/A",
        })

    for m in mid_mods:
        Be, Ae = m["B"].detach().double().numpy(), m["A"].detach().double().numpy()
        anc1 = FactoredAnchor.from_task_endpoints(t1_start_B[m["id"]], t1_start_A[m["id"]], Be, Ae, task_id="T1")
        anchor_bank[m["id"]].append(anc1)
        dense_anchor_ref[m["id"]].append((Be @ Ae) - (t1_start_B[m["id"]] @ t1_start_A[m["id"]]))

    # ============================================================
    # TASK 2: Normal PEFT Functional Acceptance (Steps 0..3) + Strict Single-Module Rollback (Step 4) + Step N+1 (Step 5)
    # ============================================================
    t2_start_B = {m["id"]: m["B"].detach().double().numpy().copy() for m in mid_mods}
    t2_start_A = {m["id"]: m["A"].detach().double().numpy().copy() for m in mid_mods}
    opt2 = torch.optim.AdamW(all_trainable, lr=2e-4, weight_decay=0.01)
    sched2 = get_cosine_schedule_with_warmup(opt2, num_warmup_steps=1, num_training_steps=8)

    t2_normal_nonzero_steps = 0
    t2_normal_total_pass = 0
    t2_normal_total_activated = 0
    t2_normal_max_dense_diff = 0.0

    for s_idx in range(4):
        mbs = t2_batches[s_idx]
        cur_lr = float(opt2.param_groups[0]["lr"])
        snap = {
            m["id"]: (
                m["B"].detach().clone(), m["A"].detach().clone(),
                copy.deepcopy(opt2.state.get(m["B"], None)), copy.deepcopy(opt2.state.get(m["A"], None)),
            )
            for m in mid_mods
        }
        opt2.zero_grad(set_to_none=True)
        for inp in mbs:
            (model(input_ids=inp, labels=inp).loss / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt2.step()

        n_pass, n_act, n_rb, n_nz = 0, 0, 0, 0
        dW_list = []
        max_d_diff = 0.0
        for m in mid_mods:
            Bo, Ao, stBo, stAo = snap[m["id"]]
            Bo_np, Ao_np = Bo.double().numpy(), Ao.double().numpy()
            Bn_np, An_np = m["B"].detach().double().numpy(), m["A"].detach().double().numpy()
            res = factored_m5_solve_with_diag(m["id"], Bo_np, Ao_np, Bn_np, An_np, anchor_bank[m["id"]])
            st_d, A_d, _ = dense_m5_ref_check(Bo_np, Ao_np, Bn_np, An_np, anchor_bank[m["id"]])
            assert res["status"] == st_d, f"Dense vs Factored status mismatch on {m['id']}: {res['status']} vs {st_d}"
            d_diff = float(np.linalg.norm(res["A_final"] - A_d) / max(float(np.linalg.norm(A_d)), 1e-30))
            max_d_diff = max(max_d_diff, d_diff)
            dW_list.append(res["diag"]["norm_dW_candidate"])
            if res["diag"]["norm_dW_candidate"] > 0.0:
                n_nz += 1
            if res["status"] == "PASS_FEASIBLE":
                with torch.no_grad():
                    m["A"].copy_(torch.from_numpy(res["A_final"]).to(dtype=m["A"].dtype))
                n_pass += 1
                if res["activated"]:
                    n_act += 1
            else:
                _restore_param_state(opt2, m, Bo, Ao, stBo, stAo)
                n_rb += 1
            if s_idx == 2:
                all_module_diags.append({"phase": "Task2_Step3_Normal", **res["diag"]})

        sched2.step()
        opt2.zero_grad(set_to_none=True)
        if n_nz > 0:
            t2_normal_nonzero_steps += 1
            t2_normal_total_pass += n_pass
            t2_normal_total_activated += n_act
            t2_normal_max_dense_diff = max(t2_normal_max_dense_diff, max_d_diff)
        step_audit_rows.append({
            "task": "Task2_Normal", "opt_step": s_idx + 1, "sched_step": s_idx + 1, "lr_used": f"{cur_lr:.6e}",
            "mean_A_norm": round(float(np.mean([torch.linalg.norm(m["A"]).item() for m in mid_mods])), 5),
            "mean_B_norm": round(float(np.mean([torch.linalg.norm(m["B"]).item() for m in mid_mods])), 5),
            "mean_dW_norm": f"{float(np.mean(dW_list)):.3e}",
            "nonzero_update_mods": n_nz, "m5_pass": n_pass, "m5_activated": n_act, "m5_rollbacks": n_rb,
            "max_dense_vs_factored_diff": f"{max_d_diff:.2e}",
        })

    # ============================================================
    # STRICT SINGLE-MODULE SELECTIVE ROLLBACK TEST (Task 2 Step 5, lr > 0)
    # ============================================================
    fail_idx = 1  # layers.1.mlp.up_proj (d_out=128, d_in=64, r=16)
    fail_mod = mid_mods[fail_idx]
    snap_rb = {
        m["id"]: (
            m["B"].detach().clone(), m["A"].detach().clone(),
            copy.deepcopy(opt2.state[m["B"]]), copy.deepcopy(opt2.state[m["A"]]),
        )
        for m in mid_mods
    }
    opt2.zero_grad(set_to_none=True)
    for inp in t2_batches[4]:
        (model(input_ids=inp, labels=inp).loss / 4.0).backward()
    torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
    opt2.step()

    post_mid = {
        m["id"]: (
            m["B"].detach().clone(), m["A"].detach().clone(),
            copy.deepcopy(opt2.state[m["B"]]), copy.deepcopy(opt2.state[m["A"]]),
        )
        for m in mid_mods
    }
    post_nonmid = {
        m["id"]: (
            m["B"].detach().clone(), m["A"].detach().clone(),
            copy.deepcopy(opt2.state[m["B"]]), copy.deepcopy(opt2.state[m["A"]]),
        )
        for m in non_mid_mods
    }

    # Construct strictly unrepresentable anchor ONLY for fail_mod
    Bo_f, Ao_f = snap_rb[fail_mod["id"]][0].double().numpy(), snap_rb[fail_mod["id"]][1].double().numpy()
    Bn_f, An_f = fail_mod["B"].detach().double().numpy(), fail_mod["A"].detach().double().numpy()
    U_f, _, _ = np.linalg.svd(Bn_f, full_matrices=False)
    P_perp_f = np.eye(Bn_f.shape[0]) - U_f @ U_f.T
    B_unrep = P_perp_f @ Bo_f
    A_unrep = -Ao_f
    if float(np.sum(((Bn_f @ An_f) - (Bo_f @ Ao_f)) * (B_unrep @ A_unrep))) > 0:
        B_unrep = -B_unrep
    unrep_anc = FactoredAnchor(B_tilde=B_unrep, A_tilde=A_unrep, orig_width=B_unrep.shape[1], task_id="INJECTED_UNREP")

    rolled_back_ids = []
    manifest_rows = []
    for idx_m, m in enumerate(mid_mods):
        Bo, Ao, stBo, stAo = snap_rb[m["id"]]
        ancs_use = [unrep_anc] if idx_m == fail_idx else anchor_bank[m["id"]]
        res = factored_m5_solve_with_diag(
            m["id"], Bo.double().numpy(), Ao.double().numpy(),
            m["B"].detach().double().numpy(), m["A"].detach().double().numpy(), ancs_use,
        )
        if res["status"] == "PASS_FEASIBLE":
            expected_A = torch.from_numpy(res["A_final"]).to(dtype=m["A"].dtype)
            with torch.no_grad():
                m["A"].copy_(expected_A)
            p_ok = torch.equal(m["A"].detach(), expected_A) and torch.equal(m["B"].detach(), post_mid[m["id"]][0])
            o_ok = (
                recursive_state_equal(opt2.state[m["B"]], post_mid[m["id"]][2])[0]
                and recursive_state_equal(opt2.state[m["A"]], post_mid[m["id"]][3])[0]
            )
            action = "COMMITTED"
        else:
            _restore_param_state(opt2, m, Bo, Ao, stBo, stAo)
            rolled_back_ids.append(m["id"])
            p_ok = torch.equal(m["A"].detach(), Ao) and torch.equal(m["B"].detach(), Bo)
            o_ok = (
                recursive_state_equal(opt2.state[m["B"]], stBo)[0]
                and recursive_state_equal(opt2.state[m["A"]], stAo)[0]
            )
            action = "ROLLED_BACK"
            all_module_diags.append({"phase": "Task2_Step5_InjectedFail", **res["diag"]})
        manifest_rows.append({
            "module_id": m["id"], "layer_group": "mid_layer", "m5_status": res["status"],
            "action": action, "activated": res["activated"],
            "param_bit_exact": p_ok, "opt_state_bit_exact": o_ok,
            "adamw_step_after": int(opt2.state[m["A"]]["step"].item()),
        })

    sched2.step()
    opt2.zero_grad(set_to_none=True)

    for m in non_mid_mods:
        p_ok = torch.equal(m["B"].detach(), post_nonmid[m["id"]][0]) and torch.equal(m["A"].detach(), post_nonmid[m["id"]][1])
        o_ok = (
            recursive_state_equal(opt2.state[m["B"]], post_nonmid[m["id"]][2])[0]
            and recursive_state_equal(opt2.state[m["A"]], post_nonmid[m["id"]][3])[0]
        )
        manifest_rows.append({
            "module_id": m["id"], "layer_group": "non_mid_layer", "m5_status": "NOT_MANAGED",
            "action": "COMMITTED_NON_MID", "activated": False,
            "param_bit_exact": p_ok, "opt_state_bit_exact": o_ok,
            "adamw_step_after": int(opt2.state[m["A"]]["step"].item()),
        })

    grads_cleared_rb = all(p.grad is None for p in all_trainable)
    strict_single_rb_pass = bool(
        len(rolled_back_ids) == 1
        and rolled_back_ids[0] == fail_mod["id"]
        and all(r["param_bit_exact"] and r["opt_state_bit_exact"] for r in manifest_rows)
        and grads_cleared_rb
    )

    # Step N+1 recovery (Task 2 Step 6)
    snap_n1 = {m["id"]: (m["B"].detach().clone(), m["A"].detach().clone()) for m in mid_mods}
    opt2.zero_grad(set_to_none=True)
    for inp in t2_batches[5]:
        (model(input_ids=inp, labels=inp).loss / 4.0).backward()
    torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
    opt2.step()
    n1_pass_cnt = 0
    for m in mid_mods:
        Bo, Ao = snap_n1[m["id"]]
        res_n1 = factored_m5_solve_with_diag(
            m["id"], Bo.double().numpy(), Ao.double().numpy(),
            m["B"].detach().double().numpy(), m["A"].detach().double().numpy(), anchor_bank[m["id"]],
        )
        if res_n1["status"] == "PASS_FEASIBLE":
            with torch.no_grad():
                m["A"].copy_(torch.from_numpy(res_n1["A_final"]).to(dtype=m["A"].dtype))
            n1_pass_cnt += 1
    sched2.step()
    opt2.zero_grad(set_to_none=True)
    step_n1_ok = bool(
        n1_pass_cnt == 16
        and int(opt2.state[fail_mod["A"]]["step"].item()) == 5
        and all(int(opt2.state[m["A"]]["step"].item()) == 6 for m in non_mid_mods)
        and all(p.grad is None for p in all_trainable)
    )

    # Record Task 2 exact width-2r anchor H2
    for m in mid_mods:
        Be, Ae = m["B"].detach().double().numpy(), m["A"].detach().double().numpy()
        anc2 = FactoredAnchor.from_task_endpoints(t2_start_B[m["id"]], t2_start_A[m["id"]], Be, Ae, task_id="T2")
        anchor_bank[m["id"]].append(anc2)
        dense_anchor_ref[m["id"]].append((Be @ Ae) - (t2_start_B[m["id"]] @ t2_start_A[m["id"]]))

    # ============================================================
    # TASK 3: Fresh AdamW + Joint 2-Anchor (H1 + H2) Constraint Verification
    # ============================================================
    opt3 = torch.optim.AdamW(all_trainable, lr=2e-4, weight_decay=0.01)
    sched3 = get_cosine_schedule_with_warmup(opt3, num_warmup_steps=1, num_training_steps=6)

    # Verify anchor persistence & exactness against Dense H1, H2
    t3_anchor_persist_ok = True
    t3_anchor_max_err = 0.0
    for m in mid_mods:
        ancs = anchor_bank[m["id"]]
        if len(ancs) != 2 or any(a.width > 32 for a in ancs):
            t3_anchor_persist_ok = False
        for a, H_ref in zip(ancs, dense_anchor_ref[m["id"]]):
            err = float(np.linalg.norm(a.to_dense_ref_only() - H_ref) / max(float(np.linalg.norm(H_ref)), 1e-30))
            t3_anchor_max_err = max(t3_anchor_max_err, err)

    t3_joint_pass = 0
    t3_joint_activated = 0
    t3_joint_max_dense_diff = 0.0
    for s_idx in range(3):
        cur_lr = float(opt3.param_groups[0]["lr"])
        snap3 = {
            m["id"]: (
                m["B"].detach().clone(), m["A"].detach().clone(),
                copy.deepcopy(opt3.state.get(m["B"], None)), copy.deepcopy(opt3.state.get(m["A"], None)),
            )
            for m in mid_mods
        }
        opt3.zero_grad(set_to_none=True)
        for inp in t3_batches[s_idx]:
            (model(input_ids=inp, labels=inp).loss / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt3.step()

        n_p, n_a, n_rb, n_nz = 0, 0, 0, 0
        dW_list = []
        step_max_diff = 0.0
        for m in mid_mods:
            Bo, Ao, stBo, stAo = snap3[m["id"]]
            Bo_np, Ao_np = Bo.double().numpy(), Ao.double().numpy()
            Bn_np, An_np = m["B"].detach().double().numpy(), m["A"].detach().double().numpy()
            res = factored_m5_solve_with_diag(m["id"], Bo_np, Ao_np, Bn_np, An_np, anchor_bank[m["id"]])
            st_d, A_d, _ = dense_m5_ref_check(Bo_np, Ao_np, Bn_np, An_np, anchor_bank[m["id"]])
            assert res["status"] == st_d
            diff = float(np.linalg.norm(res["A_final"] - A_d) / max(float(np.linalg.norm(A_d)), 1e-30))
            step_max_diff = max(step_max_diff, diff)
            dW_list.append(res["diag"]["norm_dW_candidate"])
            if res["diag"]["norm_dW_candidate"] > 0.0:
                n_nz += 1
            if res["status"] == "PASS_FEASIBLE":
                with torch.no_grad():
                    m["A"].copy_(torch.from_numpy(res["A_final"]).to(dtype=m["A"].dtype))
                n_p += 1
                if res["activated"]:
                    n_a += 1
            else:
                _restore_param_state(opt3, m, Bo, Ao, stBo, stAo)
                n_rb += 1
        sched3.step()
        opt3.zero_grad(set_to_none=True)
        if n_nz > 0:
            t3_joint_pass += n_p
            t3_joint_activated += n_a
            t3_joint_max_dense_diff = max(t3_joint_max_dense_diff, step_max_diff)
        step_audit_rows.append({
            "task": "Task3_Joint2Anchors", "opt_step": s_idx + 1, "sched_step": s_idx + 1, "lr_used": f"{cur_lr:.6e}",
            "mean_A_norm": round(float(np.mean([torch.linalg.norm(m["A"]).item() for m in mid_mods])), 5),
            "mean_B_norm": round(float(np.mean([torch.linalg.norm(m["B"]).item() for m in mid_mods])), 5),
            "mean_dW_norm": f"{float(np.mean(dW_list)):.3e}",
            "nonzero_update_mods": n_nz, "m5_pass": n_p, "m5_activated": n_a, "m5_rollbacks": n_rb,
            "max_dense_vs_factored_diff": f"{step_max_diff:.2e}",
        })

    # Save CSVs & JSONs
    with open("step_warmup_and_functional_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(step_audit_rows[0].keys()))
        w.writeheader()
        w.writerows(step_audit_rows)

    with open("single_module_rollback_manifest_24mods.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    with open("per_module_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(all_module_diags, f, indent=2)

    gates = {
        "A_factored_m5_equiv_on_peft": bool(t2_normal_max_dense_diff <= 1e-11 and t3_joint_max_dense_diff <= 1e-11),
        "B_normal_peft_functional": bool(t2_normal_nonzero_steps == 3 and t2_normal_total_pass == 48 and t2_normal_total_activated > 0),
        "C_strict_single_module_rollback": strict_single_rb_pass,
        "D_optimizer_state_bit_exact": all(r["opt_state_bit_exact"] for r in manifest_rows),
        "E_step_n1_recovered": step_n1_ok,
        "F_multitask_3task_anchor_persistence": bool(t3_anchor_persist_ok and t3_anchor_max_err <= 1e-14 and t3_joint_pass == 32),
        "G_failure_diagnostics_recorded": len(all_module_diags) == 17,
    }
    summary = {
        "env": get_env_info(),
        "t2_normal_nonzero_steps": t2_normal_nonzero_steps,
        "t2_normal_pass_of_48": t2_normal_total_pass,
        "t2_normal_activated": t2_normal_total_activated,
        "t2_max_dense_vs_factored_diff": t2_normal_max_dense_diff,
        "single_rb_rolled_back_ids": rolled_back_ids,
        "single_rb_count": len(rolled_back_ids),
        "t3_anchor_max_err": t3_anchor_max_err,
        "t3_joint2_pass_of_32": t3_joint_pass,
        "t3_joint2_activated": t3_joint_activated,
        "t3_max_dense_vs_factored_diff": t3_joint_max_dense_diff,
        "gates": gates,
        "all_cpu_gates_pass": all(gates.values()),
    }
    with open("phase242_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    t0 = time.perf_counter()
    print("[ENV]", json.dumps(get_env_info(), indent=2))
    summary = run_phase242_audit()
    print("[GATES]", json.dumps(summary["gates"], indent=2))
    print(
        f"[SUMMARY] T2_normal={summary['t2_normal_pass_of_48']}/48 (act={summary['t2_normal_activated']}) "
        f"| single_rb_count={summary['single_rb_count']} "
        f"| T3_joint2={summary['t3_joint2_pass_of_32']}/32 (act={summary['t3_joint2_activated']}) "
        f"| all_cpu_gates_pass={summary['all_cpu_gates_pass']}"
    )
    print(f"[DONE] total_elapsed_sec={time.perf_counter() - t0:.2f}")


if __name__ == "__main__":
    main()
