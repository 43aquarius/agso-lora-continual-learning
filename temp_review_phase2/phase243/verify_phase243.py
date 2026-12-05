#!/usr/bin/env python3
"""
Phase 2.4.3 — FP32 Commit-Side Constraint Verification & AdamW State Consistency Audit (CPU-only).

STRICT SCIENTIFIC INTEGRITY & PROTECTION BOUNDARIES:
  - ZERO edits to main, train_loop4.py, paper, formal registries, or Phase 2.3-2.4.2 files.
  - ZERO external model weight downloads (local random-init Qwen2ForCausalLM + real PEFT).
  - ZERO GPU runs (CPU-only).
  - ZERO loosening of M5 mathematical tolerances (tol_rel is IDENTICAL to Phase 2.4.2).

Covers:
  Task A: FP32 commit-side constraint verification after FP64 M5 solve + write + model readback,
          across real PEFT (single & dual anchor) and 5 targeted stress regimes (near-boundary,
          small update, large update, high cond(B), severe FP32 rounding). Compares:
            (1) raw_m5 (margin_gamma=0.0, exact Phase 2.4.2 solver — PRIMARY gate basis)
            (2) interior_margin_m5 (margin_gamma=2.0, factored IEEE-754 rounding bound,
                UNCHANGED tol_rel — SECONDARY controlled design diagnostic).
  Task B: AdamW state consistency study comparing 6 strategies under identical seed/init/data:
            S1_KEEP_ORIGINAL, S2a_RESET_A_FULL, S2b_RESET_A_MOM_ONLY, S2c_RESET_AB_FULL,
            S3a_PROJ_M_EUCLID, S3b_PROJ_M_PRECOND, plus explicit negative unit test showing
            why linear projection of exp_avg_sq (second moment) is mathematically invalid.
  Task C: Continuous multi-step rebound test (3 sequential tasks, fresh AdamW per task,
          20 effective non-zero update steps per task = 21 opt steps incl. 1 lr=0 warmup step),
          recording all 10 required metrics + first-order Step N+1 rebound decomposition +
          cumulative historical constraint drift, under both raw_margin0 and interior_margin2.
  Task D: Expanded fault injection & transaction integrity (6 scenarios FI1-FI6) with full
          24-module manifest, bit-exact rollback verification, Step N+1 recovery, and
          explicit FATAL_CORRUPTED latching on rollback failure.
  Task E: Complete CSV/JSON artifacts & Qwen2.5-1.5B compute/memory overhead calculation.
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
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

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

EPS_FP64 = float(np.finfo(np.float64).eps)       # 2^-52 ~= 2.220446e-16
EPS_FP32 = float(np.finfo(np.float32).eps)       # 2^-23 ~= 1.192093e-07
U_FP32 = 0.5 * EPS_FP32                          # 2^-24 ~= 5.960464e-08 (IEEE-754 RN unit roundoff)
SUBNORMAL_FP32 = float(np.finfo(np.float32).smallest_subnormal)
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
        "eps_fp64": EPS_FP64,
        "eps_fp32": EPS_FP32,
        "u_fp32_rn": U_FP32,
    }


def recursive_state_equal(a: Any, b: Any, path: str = "root") -> Tuple[bool, str]:
    if type(a) is not type(b):
        return False, f"{path}: type mismatch ({type(a).__name__} vs {type(b).__name__})"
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


def is_state_all_finite(st: Any) -> bool:
    if st is None:
        return True
    if isinstance(st, torch.Tensor):
        return bool(torch.all(torch.isfinite(st)).item())
    if isinstance(st, dict):
        return all(is_state_all_finite(v) for v in st.values())
    if isinstance(st, (list, tuple)):
        return all(is_state_all_finite(v) for v in st)
    if isinstance(st, float):
        return math.isfinite(st)
    return True


def percentile_summary(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"count": 0}
    arr = np.asarray(vals, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        return {"count": int(len(arr)), "finite_count": 0}
    return {
        "count": int(len(arr)),
        "finite_count": int(len(finite)),
        "min": float(np.min(finite)),
        "p05": float(np.percentile(finite, 5)),
        "p25": float(np.percentile(finite, 25)),
        "median": float(np.median(finite)),
        "mean": float(np.mean(finite)),
        "p75": float(np.percentile(finite, 75)),
        "p95": float(np.percentile(finite, 95)),
        "max": float(np.max(finite)),
        "std": float(np.std(finite)),
        "neg_count": int(np.sum(finite < 0.0)),
    }


# ============================================================
# Exact Width-2r FactoredAnchor & Inner Product / QR Norm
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
# Strict Dual QP Solver & UNCHANGED Phase 2.4.2 Postcheck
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
        return (
            {"status": "PASS_FEASIBLE", "lam": np.zeros(m), "obj": 0.0}
            if np.all(b <= 0.0)
            else {"status": "FAIL_INFEASIBLE", "lam": np.zeros(m), "obj": float("nan")}
        )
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
        if (
            float(max(0.0, np.max(-lam_u))) <= 1e-9 * sg
            and float(max(0.0, np.max(-grad_u))) <= 1e-8 * sg
            and float(np.max(np.abs(lam_u * grad_u))) <= 1e-8 * sg * sg
        ):
            obj_u = float(0.5 * lam_u @ (K_u @ lam_u) - b_u @ lam_u)
            if best_lam_u is None or obj_u < best_obj_u - 1e-13 * max(1.0, abs(best_obj_u)):
                best_obj_u, best_lam_u = obj_u, lam_u
    if best_lam_u is None:
        return {"status": "FAIL_INFEASIBLE", "lam": np.zeros(m), "obj": float("nan")}
    lam_real = best_lam_u * (b_eff / scale_K)
    return {
        "status": "PASS_FEASIBLE",
        "lam": lam_real,
        "obj": float(0.5 * lam_real @ (K_sym @ lam_real) - b @ lam_real),
    }


def _postcheck_diag(
    c_abs_list: List[float],
    norm_dW: float,
    norm_W_sum: float,
    h_norms: List[float],
    d_out: int,
    d_in: int,
) -> Tuple[str, float, float, str, List[Dict[str, Any]]]:
    """
    EXACT UNCHANGED Phase 2.4.2 normalization, finiteness, and tolerance guard.
    tol_rel = min(1e-9, max(1e-12, 64.0 * EPS_FP64 * sqrt(d_out * d_in) * kappa_cancel))
    NEVER loosened!
    """
    dim_factor = math.sqrt(float(d_out * d_in))
    if not (math.isfinite(norm_dW) and math.isfinite(norm_W_sum)):
        return "FAIL_NUMERICAL", float("inf"), float("nan"), "NONFINITE_NORM", []
    if any(not math.isfinite(c) for c in c_abs_list) or any(not math.isfinite(nh) for nh in h_norms):
        return "FAIL_NUMERICAL", float("inf"), float("nan"), "NONFINITE_CONSTRAINT", []
    if norm_dW == 0.0:
        recs = [{"anchor_idx": i, "c_abs": 0.0, "c_norm": 0.0, "status": "PASS_FEASIBLE"} for i in range(len(c_abs_list))]
        return "PASS_FEASIBLE", 1.0, 0.0, "EXACT_ZERO_UPDATE", recs
    if norm_dW <= UNDERFLOW_FLOOR:
        return "FAIL_NUMERICAL", float("inf"), float("nan"), "UNDERFLOW_DW", []

    kappa_cancel = max(1.0, norm_W_sum / norm_dW)
    if kappa_cancel * EPS_FP64 > 1e-6:
        recs = [
            {
                "anchor_idx": i,
                "c_abs": c_abs_list[i],
                "c_norm": c_abs_list[i] / max(norm_dW * h_norms[i], UNDERFLOW_FLOOR),
                "status": "FAIL_NUMERICAL",
            }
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


def factored_fp32_cast_bound(A_fp64: np.ndarray, B_new: np.ndarray, anc: FactoredAnchor) -> float:
    """
    Exact deterministic IEEE-754 binary32 round-to-nearest-even upper bound on
    |<B_new @ (fp32(A) - A), H_s>| = |<delta_A, B_new^T H_s>|.
    Computed purely in factored form (r x d_in, ZERO dense d_out x d_in matrix!).
    """
    if anc.width == 0:
        return 0.0
    G_s = (B_new.T @ anc.B_tilde) @ anc.A_tilde
    abs_A = np.abs(A_fp64)
    # Normal RN error <= U_FP32 * |a|; subnormal RN error <= 0.5 * smallest_subnormal
    return float(np.sum((U_FP32 * abs_A + 0.5 * SUBNORMAL_FP32) * np.abs(G_s)))


def factored_m5_solve_with_diag(
    module_id: str,
    B_old: np.ndarray,
    A_old: np.ndarray,
    B_new: np.ndarray,
    A_new: np.ndarray,
    anchors: List[FactoredAnchor],
    rank_rtol: float = 1e-12,
    margin_gamma: float = 0.0,
) -> Dict[str, Any]:
    """
    Factored M5 solver (FP64).
    - margin_gamma == 0.0: bit-identical to Phase 2.4.2 raw M5 solver (targets c >= 0).
    - margin_gamma > 0.0: interior safety-margin diagnostic (targets c >= +gamma * mu_fp32)
      to counter IEEE-754 binary32 rounding WITHOUT loosening tol_rel.
    """
    B_old = np.asarray(B_old, dtype=np.float64)
    A_old = np.asarray(A_old, dtype=np.float64)
    B_new = np.asarray(B_new, dtype=np.float64)
    A_new = np.asarray(A_new, dtype=np.float64)
    d_out, d_in = B_new.shape[0], A_new.shape[1]
    m = len(anchors)

    if not (
        np.all(np.isfinite(B_old))
        and np.all(np.isfinite(A_old))
        and np.all(np.isfinite(B_new))
        and np.all(np.isfinite(A_new))
    ):
        diag = {
            "module_id": module_id, "eff_rank": 0, "cond_B": "inf",
            "norm_W_old": "nan", "norm_W_new": "nan", "norm_dW_candidate": "nan",
            "c_before": [float("nan")] * m, "c_after": [float("nan")] * m,
            "c_before_norm": [float("nan")] * m, "c_after_norm": [float("nan")] * m,
            "kappa_cancel": "inf", "tol_rel": "nan",
            "code_branch": "NONFINITE_INPUT", "final_status": "FAIL_NUMERICAL", "activated": False,
            "margin_gamma": margin_gamma,
        }
        return {"status": "FAIL_NUMERICAL", "activated": False, "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old), "diag": diag}

    U_b, s_b, Vt_b = np.linalg.svd(B_new, full_matrices=False)
    s_max = float(s_b[0]) if len(s_b) > 0 else 0.0
    mask = (s_b > rank_rtol * s_max) if s_max > UNDERFLOW_FLOOR else np.zeros_like(s_b, dtype=bool)
    eff_rank = int(np.sum(mask))
    cond_B = float(s_max / s_b[mask][-1]) if eff_rank > 0 else float("inf")

    norm_W_old = factored_frob_norm_qr(B_old, A_old)
    norm_W_new = factored_frob_norm_qr(B_new, A_new)
    h_norms = [anc.frob_norm_qr() for anc in anchors]

    if np.array_equal(B_new, B_old) and np.array_equal(A_new, A_old):
        diag = {
            "module_id": module_id, "sigma_max": s_max, "eff_rank": eff_rank,
            "cond_B": cond_B if math.isfinite(cond_B) else "inf",
            "norm_W_old": norm_W_old, "norm_W_new": norm_W_new, "norm_dW_candidate": 0.0,
            "norm_dW_fp64_final": 0.0, "h_norms": h_norms,
            "c_before": [0.0] * m, "c_after": [0.0] * m,
            "c_before_norm": [0.0] * m, "c_after_norm": [0.0] * m,
            "kappa_cancel": 1.0, "tol_rel": 0.0,
            "code_branch": "EXACT_ZERO_UPDATE", "final_status": "PASS_FEASIBLE", "activated": False,
            "margin_gamma": margin_gamma, "margins_used": [0.0] * m,
        }
        return {"status": "PASS_FEASIBLE", "activated": False, "A_final": A_new.copy(), "delta_A": np.zeros_like(A_new), "diag": diag}

    B_d = np.concatenate([B_new, B_old], axis=1)
    A_d = np.concatenate([A_new, -A_old], axis=0)
    cand_norm = factored_frob_norm_qr(B_d, A_d)
    c_before = [factored_inner_product(B_d, A_d, anc.B_tilde, anc.A_tilde) for anc in anchors]
    pre_st, k_can_pre, tol_pre, branch_pre, pre_recs = _postcheck_diag(
        c_before, cand_norm, norm_W_old + norm_W_new, h_norms, d_out, d_in
    )
    c_before_norm = [r["c_norm"] for r in pre_recs] if pre_recs else [float("nan")] * m

    def _pack(status: str, activated: bool, A_fin: np.ndarray, dA: np.ndarray, c_aft: List[float],
              c_aft_norm: List[float], norm_dw_fin: float, kc: float, tr: float, br: str,
              margins_used: Optional[List[float]] = None):
        diag = {
            "module_id": module_id, "sigma_max": s_max, "eff_rank": eff_rank,
            "cond_B": cond_B if math.isfinite(cond_B) else "inf",
            "norm_W_old": norm_W_old, "norm_W_new": norm_W_new,
            "norm_dW_candidate": cand_norm, "norm_dW_fp64_final": norm_dw_fin,
            "h_norms": h_norms,
            "c_before": c_before, "c_after": c_aft,
            "c_before_norm": c_before_norm, "c_after_norm": c_aft_norm,
            "kappa_cancel": kc if math.isfinite(kc) else "inf",
            "tol_rel": tr if math.isfinite(tr) else "nan",
            "code_branch": br, "final_status": status, "activated": activated,
            "margin_gamma": margin_gamma,
            "margins_used": margins_used if margins_used is not None else [0.0] * m,
        }
        return {"status": status, "activated": activated, "A_final": A_fin, "delta_A": dA, "diag": diag}

    if pre_st == "PASS_FEASIBLE":
        return _pack("PASS_FEASIBLE", False, A_new.copy(), np.zeros_like(A_new), c_before, c_before_norm, cand_norm, k_can_pre, tol_pre, "PRECHECK_ALREADY_FEASIBLE")
    if pre_st == "FAIL_NUMERICAL":
        return _pack("FAIL_NUMERICAL", False, A_old.copy(), np.zeros_like(A_old), c_before, c_before_norm, cand_norm, k_can_pre, tol_pre, f"PRECHECK_{branch_pre}")
    if eff_rank == 0:
        return _pack("FAIL_RANK", False, A_old.copy(), np.zeros_like(A_old), c_before, c_before_norm, cand_norm, k_can_pre, tol_pre, "SVD_RANK_ZERO")

    U_r, s_r, Vt_r = U_b[:, mask], s_b[mask], Vt_b[mask, :]
    Z_list = [(U_r.T @ anc.B_tilde) @ anc.A_tilde for anc in anchors]
    z_norms = [float(np.linalg.norm(Z)) for Z in Z_list]

    for s_idx, rec in enumerate(pre_recs):
        if rec["status"] != "PASS_FEASIBLE" and h_norms[s_idx] > UNDERFLOW_FLOOR and z_norms[s_idx] <= 1e-12 * h_norms[s_idx]:
            return _pack("FAIL_INFEASIBLE", False, A_old.copy(), np.zeros_like(A_old), c_before, c_before_norm, cand_norm, k_can_pre, tol_pre, "ZERO_PROJECTION_UNREPRESENTABLE")

    active = [i for i in range(m) if h_norms[i] > UNDERFLOW_FLOOR and z_norms[i] > 1e-12 * h_norms[i]]
    if not active or cand_norm <= UNDERFLOW_FLOOR:
        return _pack("FAIL_INFEASIBLE", False, A_old.copy(), np.zeros_like(A_old), c_before, c_before_norm, cand_norm, k_can_pre, tol_pre, "NO_ACTIVE_REPRESENTABLE_ANCHORS")

    Z_hat = [Z_list[i] / z_norms[i] for i in active]
    m_act = len(active)
    K_hat = np.array([[float(np.sum(Z_hat[i] * Z_hat[j])) for j in range(m_act)] for i in range(m_act)])

    def _solve_with_margins(margins: List[float]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        b_hat = np.array([(-c_before[orig_i] + margins[orig_i]) / (z_norms[orig_i] * cand_norm) for orig_i in active])
        qp = solve_dual_qp_kkt_strict(K_hat, b_hat)
        if qp["status"] != "PASS_FEASIBLE":
            return None, qp["status"]
        lam_hat = qp["lam"]
        Y_sum = sum((float(lam_hat[a_i]) * cand_norm) * Z_hat[a_i] for a_i in range(m_act))
        dA = Vt_r.T @ (Y_sum / s_r[:, None])
        return (A_new + dA, dA), "PASS_FEASIBLE"

    if margin_gamma > 0.0:
        margins = [margin_gamma * factored_fp32_cast_bound(A_new, B_new, anc) for anc in anchors]
    else:
        margins = [0.0] * m

    sol, qp_st = _solve_with_margins(margins)
    if sol is None:
        st_map = "FAIL_INFEASIBLE" if qp_st == "FAIL_INFEASIBLE" else "FAIL_NUMERICAL"
        return _pack(st_map, False, A_old.copy(), np.zeros_like(A_old), c_before, c_before_norm, cand_norm, k_can_pre, tol_pre, f"QP_{qp_st}", margins)

    A_final, delta_A = sol

    # Single refinement pass if margin_gamma > 0 and |A_final| grew significantly beyond |A_new|
    if margin_gamma > 0.0:
        if not np.all(np.isfinite(A_final)):
            return _pack("FAIL_NUMERICAL", False, A_old.copy(), np.zeros_like(A_old), c_before, c_before_norm, cand_norm, k_can_pre, tol_pre, "NONFINITE_A_FINAL", margins)
        bounds_fin = [factored_fp32_cast_bound(A_final, B_new, anc) for anc in anchors]
        B_df_tmp = np.concatenate([B_new, B_old], axis=1)
        A_df_tmp = np.concatenate([A_final, -A_old], axis=0)
        c_tmp = [factored_inner_product(B_df_tmp, A_df_tmp, anc.B_tilde, anc.A_tilde) for anc in anchors]
        if any(c_tmp[i] < 1.05 * bounds_fin[i] for i in active):
            margins_ref = [max(margins[i], margin_gamma * bounds_fin[i]) for i in range(m)]
            sol2, qp_st2 = _solve_with_margins(margins_ref)
            if sol2 is not None and np.all(np.isfinite(sol2[0])):
                A_final, delta_A = sol2
                margins = margins_ref

    if not np.all(np.isfinite(A_final)):
        return _pack("FAIL_NUMERICAL", False, A_old.copy(), np.zeros_like(A_old), c_before, c_before_norm, cand_norm, k_can_pre, tol_pre, "NONFINITE_A_FINAL", margins)

    B_df = np.concatenate([B_new, B_old], axis=1)
    A_df = np.concatenate([A_final, -A_old], axis=0)
    norm_dW_fin = factored_frob_norm_qr(B_df, A_df)
    norm_W_fin = factored_frob_norm_qr(B_new, A_final)
    c_after = [factored_inner_product(B_df, A_df, anc.B_tilde, anc.A_tilde) for anc in anchors]
    post_st, k_can_post, tol_post, branch_post, post_recs = _postcheck_diag(
        c_after, norm_dW_fin, norm_W_old + norm_W_fin, h_norms, d_out, d_in
    )
    c_after_norm = [r["c_norm"] for r in post_recs] if post_recs else [float("nan")] * m

    if post_st != "PASS_FEASIBLE":
        return _pack(post_st, False, A_old.copy(), np.zeros_like(A_old), c_after, c_after_norm, norm_dW_fin, k_can_post, tol_post, f"POSTCHECK_{branch_post}", margins)
    return _pack("PASS_FEASIBLE", True, A_final, delta_A, c_after, c_after_norm, norm_dW_fin, k_can_post, tol_post, "M5_CORRECTED_PASS", margins)


# ============================================================
# Strict Commit-Side Verification & Transaction Manager
# ============================================================
def _restore_param_state(
    opt: torch.optim.Optimizer,
    m: Dict[str, Any],
    Bo: torch.Tensor,
    Ao: torch.Tensor,
    stBo: Any,
    stAo: Any,
    inject_rb_error: bool = False,
) -> None:
    if inject_rb_error:
        # Simulate mid-rollback partial write failure
        with torch.no_grad():
            m["B"].copy_(Bo)
        raise RuntimeError("SIMULATED_ROLLBACK_IO_FAULT: failed while restoring lora_A/AdamW state")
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


def _verify_bit_exact_restored(
    opt: torch.optim.Optimizer,
    m: Dict[str, Any],
    Bo: torch.Tensor,
    Ao: torch.Tensor,
    stBo: Any,
    stAo: Any,
) -> Tuple[bool, bool]:
    p_ok = bool(torch.equal(m["B"].detach(), Bo) and torch.equal(m["A"].detach(), Ao))
    cur_stB = opt.state.get(m["B"], None)
    cur_stA = opt.state.get(m["A"], None)
    o_ok = bool(recursive_state_equal(cur_stB, stBo)[0] and recursive_state_equal(cur_stA, stAo)[0])
    return p_ok, o_ok


def apply_adamw_state_strategy(
    opt: torch.optim.Optimizer,
    m: Dict[str, Any],
    strategy: str,
    B_actual_fp64: np.ndarray,
    anchors: List[FactoredAnchor],
    inject_state_error: bool = False,
) -> Dict[str, Any]:
    """
    Apply AdamW state consistency strategy ONLY when M5 actually activated and committed.
    Strategies:
      - S1_KEEP_ORIGINAL: keep exp_avg, exp_avg_sq, step unchanged
      - S2a_RESET_A_FULL: reset exp_avg=0, exp_avg_sq=0, step=0 on lora_A only
      - S2b_RESET_A_MOM_ONLY: reset exp_avg=0 on lora_A only (keep exp_avg_sq, step)
      - S2c_RESET_AB_FULL: reset exp_avg=0, exp_avg_sq=0, step=0 on BOTH lora_A and lora_B
      - S3a_PROJ_M_EUCLID: project lora_A exp_avg in Euclidean metric onto {<m, B^T H_s> <= 0};
                           exp_avg_sq strictly untouched
      - S3b_PROJ_M_PRECOND: project lora_A exp_avg in AdamW preconditioned metric D = 1/(sqrt(v_hat)+eps)
                            onto {<D * m, B^T H_s> <= 0}; exp_avg_sq strictly untouched
    """
    info = {"strategy": strategy, "state_modified": False, "proj_activated": False, "proj_status": "N/A"}
    if strategy == "S1_KEEP_ORIGINAL" or not anchors:
        return info

    stA = opt.state.get(m["A"], None)
    stB = opt.state.get(m["B"], None)
    if stA is None:
        return info

    if inject_state_error:
        # Deliberately poison exp_avg before raising to verify rollback wipes partial mutation!
        stA["exp_avg"].fill_(999.0)
        raise RuntimeError("SIMULATED_ADAMW_STATE_FAULT: mid-update exception after mutating exp_avg")

    if strategy == "S2a_RESET_A_FULL":
        stA["exp_avg"].zero_()
        stA["exp_avg_sq"].zero_()
        stA["step"].zero_()
        info["state_modified"] = True
        return info

    if strategy == "S2b_RESET_A_MOM_ONLY":
        stA["exp_avg"].zero_()
        info["state_modified"] = True
        return info

    if strategy == "S2c_RESET_AB_FULL":
        stA["exp_avg"].zero_()
        stA["exp_avg_sq"].zero_()
        stA["step"].zero_()
        if stB is not None:
            stB["exp_avg"].zero_()
            stB["exp_avg_sq"].zero_()
            stB["step"].zero_()
        info["state_modified"] = True
        return info

    def _project_first_moment_tensor(m_tensor: torch.Tensor, basis: List[np.ndarray], sqrt_D: Optional[np.ndarray] = None) -> str:
        m_np = m_tensor.detach().double().numpy()
        u_vec = (sqrt_D * m_np) if sqrt_D is not None else m_np
        eff_basis = [(sqrt_D * G) for G in basis] if sqrt_D is not None else basis
        dots = [float(np.sum(u_vec * F)) for F in eff_basis]
        b_norms = [float(np.linalg.norm(F)) for F in eff_basis]
        u_norm = float(np.linalg.norm(u_vec))
        if u_norm <= UNDERFLOW_FLOOR:
            return "ZERO_MOMENTUM"
        if all(d <= 1e-12 * u_norm * max(fn, UNDERFLOW_FLOOR) for d, fn in zip(dots, b_norms)):
            return "ALREADY_ALIGNED"
        act = [i for i, fn in enumerate(b_norms) if fn > UNDERFLOW_FLOOR]
        if not act:
            return "ZERO_BASIS"
        F_hat = [eff_basis[i] / b_norms[i] for i in act]
        k = len(act)
        K = np.array([[float(np.sum(F_hat[i] * F_hat[j])) for j in range(k)] for i in range(k)])
        rhs = np.array([dots[orig_i] / (b_norms[orig_i] * u_norm) for orig_i in act])
        qp = solve_dual_qp_kkt_strict(K, rhs)
        if qp["status"] != "PASS_FEASIBLE":
            m_tensor.zero_()
            return f"QP_{qp['status']}_FALLBACK_ZERO_M"
        lam = qp["lam"]
        delta_u = -sum((float(lam[j]) * u_norm) * F_hat[j] for j in range(k))
        u_new = u_vec + delta_u
        m_new = (u_new / sqrt_D) if sqrt_D is not None else u_new
        if not np.all(np.isfinite(m_new)):
            raise RuntimeError("Non-finite projected exp_avg")
        m_new_t = torch.from_numpy(m_new).to(dtype=m_tensor.dtype, device=m_tensor.device)
        if not torch.all(torch.isfinite(m_new_t)):
            raise RuntimeError("Non-finite FP32 projected exp_avg")
        with torch.no_grad():
            m_tensor.copy_(m_new_t)
        return "PROJ_PASS"

    if strategy == "S3c_PROJ_M_AB_EUCLID":
        # Factored gradients: G_A = (B^T B_tilde) A_tilde (r x d_in), G_B = B_tilde (A_tilde A^T) (d_out x r)
        G_A_list = [(B_actual_fp64.T @ anc.B_tilde) @ anc.A_tilde for anc in anchors if anc.width > 0]
        A_act_fp64 = m["A"].detach().double().numpy()
        G_B_list = [anc.B_tilde @ (anc.A_tilde @ A_act_fp64.T) for anc in anchors if anc.width > 0]
        if not G_A_list:
            return info
        st_a_res = _project_first_moment_tensor(stA["exp_avg"], G_A_list, None)
        st_b_res = _project_first_moment_tensor(stB["exp_avg"], G_B_list, None) if stB is not None else "NO_B_STATE"
        info["state_modified"] = (st_a_res in ("PROJ_PASS",) or "FALLBACK" in st_a_res or st_b_res in ("PROJ_PASS",) or "FALLBACK" in st_b_res)
        info["proj_activated"] = (st_a_res == "PROJ_PASS" or st_b_res == "PROJ_PASS")
        info["proj_status"] = f"A:{st_a_res}|B:{st_b_res}"
        return info

    if strategy in ("S3a_PROJ_M_EUCLID", "S3b_PROJ_M_PRECOND"):
        m_A = stA["exp_avg"].detach().double().numpy()
        # Factored gradient of <B A, H_s> w.r.t. A: G_s = (B^T B_tilde_s) A_tilde_s (r x d_in)
        G_list = [(B_actual_fp64.T @ anc.B_tilde) @ anc.A_tilde for anc in anchors if anc.width > 0]
        if not G_list:
            return info

        if strategy == "S3b_PROJ_M_PRECOND":
            pg = opt.param_groups[0]
            beta2 = float(pg["betas"][1])
            eps_adam = float(pg["eps"])
            step_val = max(1, int(stA["step"].item()))
            v_A = stA["exp_avg_sq"].detach().double().numpy()
            bc2 = 1.0 - (beta2 ** step_val)
            v_hat = np.maximum(v_A / bc2, 0.0)
            D = 1.0 / (np.sqrt(v_hat) + eps_adam)
            sqrt_D = np.sqrt(D)
            # Change of variable u = sqrt(D) * m_A; <D * m_A, G_s> = <u, sqrt(D) * G_s>
            u_vec = sqrt_D * m_A
            basis = [sqrt_D * G for G in G_list]
        else:
            u_vec = m_A
            basis = G_list

        # Constraint: <u_new, basis_s> <= 0  <=>  <delta_u, -basis_s> >= <u_vec, basis_s>
        dots = [float(np.sum(u_vec * F)) for F in basis]
        b_norms = [float(np.linalg.norm(F)) for F in basis]
        u_norm = float(np.linalg.norm(u_vec))
        if u_norm <= UNDERFLOW_FLOOR:
            info["proj_status"] = "ZERO_MOMENTUM"
            return info
        if all(d <= 1e-12 * u_norm * max(fn, UNDERFLOW_FLOOR) for d, fn in zip(dots, b_norms)):
            info["proj_status"] = "ALREADY_ALIGNED"
            return info

        act = [i for i, fn in enumerate(b_norms) if fn > UNDERFLOW_FLOOR]
        if not act:
            info["proj_status"] = "ZERO_BASIS"
            return info
        F_hat = [basis[i] / b_norms[i] for i in act]
        k = len(act)
        K = np.array([[float(np.sum(F_hat[i] * F_hat[j])) for j in range(k)] for i in range(k)])
        rhs = np.array([dots[orig_i] / (b_norms[orig_i] * u_norm) for orig_i in act])
        qp = solve_dual_qp_kkt_strict(K, rhs)
        if qp["status"] != "PASS_FEASIBLE":
            # Safe fallback: keep m_A unprojected or report infeasible (never corrupt exp_avg_sq!)
            info["proj_status"] = f"QP_{qp['status']}_FALLBACK_ZERO_M"
            stA["exp_avg"].zero_()
            info["state_modified"] = True
            return info

        lam = qp["lam"]
        delta_u = -sum((float(lam[j]) * u_norm) * F_hat[j] for j in range(k))
        u_new = u_vec + delta_u
        m_new = (u_new / sqrt_D) if strategy == "S3b_PROJ_M_PRECOND" else u_new
        if not np.all(np.isfinite(m_new)):
            raise RuntimeError("Non-finite projected exp_avg")
        m_new_t = torch.from_numpy(m_new).to(dtype=stA["exp_avg"].dtype, device=stA["exp_avg"].device)
        if not torch.all(torch.isfinite(m_new_t)):
            raise RuntimeError("Non-finite FP32 projected exp_avg")
        with torch.no_grad():
            stA["exp_avg"].copy_(m_new_t)
        info["state_modified"] = True
        info["proj_activated"] = True
        info["proj_status"] = "PROJ_PASS"
        return info

    raise ValueError(f"Unknown strategy: {strategy}")


def commit_and_verify_fp32_module(
    opt: torch.optim.Optimizer,
    m: Dict[str, Any],
    Bo_t: torch.Tensor,
    Ao_t: torch.Tensor,
    stBo: Any,
    stAo: Any,
    anchors: List[FactoredAnchor],
    margin_gamma: float = 0.0,
    adamw_strategy: str = "S1_KEEP_ORIGINAL",
    inject_post_write_error: bool = False,
    inject_state_error: bool = False,
    inject_rollback_error: bool = False,
    verify_dense_readback: bool = True,
) -> Dict[str, Any]:
    """
    Executes steps 1-9 of Task A strict FP32 commit-side verification on a single real PEFT module.
    Explicitly distinguishes:
      - fp64_status: FP64_SOLVER_PASS | FAIL_NUMERICAL | FAIL_RANK | FAIL_INFEASIBLE | FAIL_POSTCHECK
      - commit_status: FP32_COMMIT_PASS | FAIL_POSTCAST | FAIL_NUMERICAL | <fp64_fail> | EXCEPTION_ROLLED_BACK | FATAL_CORRUPTED
    """
    Bo_np = Bo_t.double().numpy()
    Ao_np = Ao_t.double().numpy()
    Bn_np = m["B"].detach().double().numpy()
    An_np = m["A"].detach().double().numpy()
    d_out, d_in = Bn_np.shape[0], An_np.shape[1]
    h_norms = [anc.frob_norm_qr() for anc in anchors]

    t_solve0 = time.perf_counter()
    res = factored_m5_solve_with_diag(
        m["id"], Bo_np, Ao_np, Bn_np, An_np, anchors, margin_gamma=margin_gamma
    )
    t_solve_ms = (time.perf_counter() - t_solve0) * 1000.0

    rec: Dict[str, Any] = {
        "module_id": m["id"],
        "margin_gamma": margin_gamma,
        "fp64_status": "FP64_SOLVER_PASS" if res["status"] == "PASS_FEASIBLE" else res["status"],
        "fp64_branch": res["diag"]["code_branch"],
        "activated": bool(res["activated"]),
        "commit_status": "",
        "commit_branch": "",
        "action": "",
        "rolled_back": False,
        "rollback_param_bit_exact": False,
        "rollback_opt_bit_exact": False,
        "solve_ms": t_solve_ms,
        "commit_check_ms": 0.0,
        "state_update_ms": 0.0,
        "diag": res["diag"],
        "c_fp64": res["diag"]["c_after"],
        "c_fp64_norm": res["diag"]["c_after_norm"],
        "c_actual": [],
        "c_actual_norm": [],
        "c_diff": [],
        "c_norm_diff": [],
        "det_bounds": [],
        "bound_ratios": [],
        "tol_rel_fp64": res["diag"]["tol_rel"],
        "tol_rel_actual": float("nan"),
        "kappa_cancel_actual": float("nan"),
        "norm_dW_actual": float("nan"),
        "rel_A_cast_err": 0.0,
        "dW_cast_err": 0.0,
        "dense_vs_factored_readback_err": 0.0,
        "adamw_state_info": {},
        "error": "",
    }

    def _do_rollback(status_label: str, branch_label: str, err_msg: str = "") -> Dict[str, Any]:
        rec["rolled_back"] = True
        rec["error"] = err_msg
        try:
            _restore_param_state(opt, m, Bo_t, Ao_t, stBo, stAo, inject_rb_error=inject_rollback_error)
            p_ok, o_ok = _verify_bit_exact_restored(opt, m, Bo_t, Ao_t, stBo, stAo)
            rec["rollback_param_bit_exact"] = p_ok
            rec["rollback_opt_bit_exact"] = o_ok
            if not (p_ok and o_ok):
                rec["commit_status"] = "FATAL_CORRUPTED"
                rec["commit_branch"] = f"{branch_label}_VERIFY_MISMATCH"
                rec["action"] = "FATAL_CORRUPTED"
            else:
                rec["commit_status"] = status_label
                rec["commit_branch"] = branch_label
                rec["action"] = "ROLLED_BACK"
        except Exception as rb_exc:
            rec["commit_status"] = "FATAL_CORRUPTED"
            rec["commit_branch"] = "ROLLBACK_EXCEPTION"
            rec["action"] = "FATAL_CORRUPTED"
            rec["error"] = f"{err_msg} | ROLLBACK_EXC: {rb_exc}"
        return rec

    if res["status"] != "PASS_FEASIBLE":
        return _do_rollback(res["status"], f"FP64_{res['diag']['code_branch']}")

    t_chk0 = time.perf_counter()
    try:
        A_fp64 = res["A_final"]
        if res["activated"]:
            A_cast = torch.from_numpy(A_fp64).to(dtype=m["A"].dtype, device=m["A"].device)
            if not torch.all(torch.isfinite(A_cast)):
                rec["commit_check_ms"] = (time.perf_counter() - t_chk0) * 1000.0
                return _do_rollback("FAIL_NUMERICAL", "POSTCAST_NONFINITE_FP32")
            with torch.no_grad():
                m["A"].copy_(A_cast)
            if inject_post_write_error:
                raise RuntimeError("SIMULATED_POST_WRITE_FAULT: exception immediately after FP32 copy_")

        # Read back ACTUAL committed tensors from PEFT model & convert to FP64
        B_act_t = m["B"].detach()
        A_act_t = m["A"].detach()
        if not (torch.all(torch.isfinite(B_act_t)) and torch.all(torch.isfinite(A_act_t))):
            rec["commit_check_ms"] = (time.perf_counter() - t_chk0) * 1000.0
            return _do_rollback("FAIL_NUMERICAL", "READBACK_NONFINITE")

        B_act = B_act_t.double().numpy()
        A_act = A_act_t.double().numpy()

        # Cast perturbation diagnostics
        a_norm = float(np.linalg.norm(A_fp64))
        rec["rel_A_cast_err"] = float(np.linalg.norm(A_act - A_fp64) / max(a_norm, 1e-30))
        det_bounds = [factored_fp32_cast_bound(A_fp64, B_act, anc) for anc in anchors]
        rec["det_bounds"] = det_bounds

        # Exact zero-update readback check
        if np.array_equal(B_act, Bo_np) and np.array_equal(A_act, Ao_np):
            c_act = [0.0] * len(anchors)
            norm_dW_act = 0.0
            norm_W_act = factored_frob_norm_qr(B_act, A_act)
            rec["dW_cast_err"] = float(factored_frob_norm_qr(B_act, A_act - A_fp64)) if res["activated"] else 0.0
        else:
            B_da = np.concatenate([B_act, Bo_np], axis=1)
            A_da = np.concatenate([A_act, -Ao_np], axis=0)
            norm_dW_fac = factored_frob_norm_qr(B_da, A_da)
            norm_W_act = factored_frob_norm_qr(B_act, A_act)
            c_act_fac = [factored_inner_product(B_da, A_da, anc.B_tilde, anc.A_tilde) for anc in anchors]
            if verify_dense_readback:
                dW_dense = (B_act @ A_act) - (Bo_np @ Ao_np)
                norm_dW_act = float(np.linalg.norm(dW_dense))
                c_act = [float(np.sum(dW_dense * anc.to_dense_ref_only())) for anc in anchors]
                err_n = abs(norm_dW_act - norm_dW_fac) / max(norm_dW_act, 1e-30)
                err_c = max(
                    (abs(ca - cf) / max(norm_dW_act * nh, 1e-30) for ca, cf, nh in zip(c_act, c_act_fac, h_norms)),
                    default=0.0,
                )
                rec["dense_vs_factored_readback_err"] = float(max(err_n, err_c))
                if res["activated"]:
                    dW_fp64 = (Bn_np @ A_fp64) - (Bo_np @ Ao_np)
                    rec["dW_cast_err"] = float(np.linalg.norm(dW_dense - dW_fp64))
            else:
                norm_dW_act = norm_dW_fac
                c_act = c_act_fac
                if res["activated"]:
                    rec["dW_cast_err"] = float(factored_frob_norm_qr(B_act, A_act - A_fp64))

        norm_W_old = factored_frob_norm_qr(Bo_np, Ao_np)
        post_st, kc_act, tol_act, br_act, act_recs = _postcheck_diag(
            c_act, norm_dW_act, norm_W_old + norm_W_act, h_norms, d_out, d_in
        )
        c_act_norm = [r["c_norm"] for r in act_recs] if act_recs else [float("nan")] * len(anchors)
        rec["norm_dW_actual"] = norm_dW_act
        rec["kappa_cancel_actual"] = kc_act
        rec["tol_rel_actual"] = tol_act
        rec["c_actual"] = c_act
        rec["c_actual_norm"] = c_act_norm
        rec["c_diff"] = [ca - cf for ca, cf in zip(c_act, rec["c_fp64"])]
        rec["c_norm_diff"] = [
            (cna - cnf) if (math.isfinite(cna) and math.isfinite(cnf)) else float("nan")
            for cna, cnf in zip(c_act_norm, rec["c_fp64_norm"])
        ]
        rec["bound_ratios"] = [
            (abs(cd) / db) if db > UNDERFLOW_FLOOR else 0.0 for cd, db in zip(rec["c_diff"], det_bounds)
        ]
        rec["commit_check_ms"] = (time.perf_counter() - t_chk0) * 1000.0

        if post_st != "PASS_FEASIBLE":
            fail_label = "FAIL_NUMERICAL" if post_st == "FAIL_NUMERICAL" else "FAIL_POSTCAST"
            return _do_rollback(fail_label, f"POSTCAST_{br_act}")

        # Apply AdamW state consistency strategy ONLY after FP32 commit-side check PASSED
        t_st0 = time.perf_counter()
        if res["activated"]:
            rec["adamw_state_info"] = apply_adamw_state_strategy(
                opt, m, adamw_strategy, B_act, anchors, inject_state_error=inject_state_error
            )
        rec["state_update_ms"] = (time.perf_counter() - t_st0) * 1000.0
        rec["commit_status"] = "FP32_COMMIT_PASS"
        rec["commit_branch"] = f"COMMIT_{br_act}"
        rec["action"] = "COMMITTED"
        return rec
    except Exception as exc:
        rec["commit_check_ms"] = (time.perf_counter() - t_chk0) * 1000.0
        return _do_rollback("EXCEPTION_ROLLED_BACK", "POST_WRITE_OR_STATE_EXCEPTION", str(exc))


# ============================================================
# PEFT Model Helpers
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
        mod = {"id": pref, "A": e["A"], "B": e["B"], "A_name": e["A_name"], "B_name": e["B_name"]}
        (mid if is_mid_layer(pref, num_layers) else non_mid).append(mod)
    return mid, non_mid


def build_real_peft_qwen2(seed: int = 24301):
    torch.manual_seed(seed)
    np.random.seed(seed)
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
    mid_mods, non_mid_mods = discover_peft_lora_pairs(model, cfg.num_hidden_layers)
    all_trainable = [p for p in model.parameters() if p.requires_grad]
    return model, mid_mods, non_mid_mods, all_trainable


def make_task_batches(seed_t: int, n_steps: int, lo_tok: int, hi_tok: int, grad_accum: int = 4):
    g = torch.Generator().manual_seed(seed_t)
    return [
        [torch.randint(lo_tok, hi_tok, (2, 16), generator=g) for _ in range(grad_accum)]
        for _ in range(n_steps)
    ]


# ============================================================
# Negative Unit Test: Why Linear Projection of exp_avg_sq Fails
# ============================================================
def run_exp_avg_sq_negative_proof() -> Dict[str, Any]:
    rng = np.random.default_rng(24399)
    r, d_in = 16, 64
    # Positive uncentered second-moment matrix v_t = E[g^2] > 0
    g_samples = rng.normal(0.0, 0.05, size=(32, r, d_in))
    v_t = np.mean(g_samples ** 2, axis=0)
    assert np.all(v_t > 0.0)
    # Orthogonal projection direction G = B^T H (unit Frobenius norm)
    G = rng.normal(0.0, 1.0, size=(r, d_in))
    G /= np.linalg.norm(G)
    # Naive linear projection: v_proj = v_t - <v_t, G> G
    dot = float(np.sum(v_t * G))
    if dot < 0:
        G = -G
        dot = -dot
    v_proj = v_t - dot * G
    neg_count = int(np.sum(v_proj < 0.0))
    min_val = float(np.min(v_proj))
    with np.errstate(invalid="ignore"):
        sqrt_v = np.sqrt(v_proj)
    nan_count = int(np.sum(np.isnan(sqrt_v)))

    # True diagonal second moment of projected gradients P(g) = g - <g, G> G
    g_proj = np.array([g - float(np.sum(g * G)) * G for g in g_samples])
    v_true_proj = np.mean(g_proj ** 2, axis=0)
    # Diagonal-only approximation (ignoring unobserved cross-covariance Sigma_{ij,kl})
    # diag_approx[ij] = v_t[ij]*(1 - 2*G[ij]^2) + G[ij]^2 * sum(G^2 * v_t)
    v_diag_approx = v_t * (1.0 - 2.0 * G ** 2) + (G ** 2) * float(np.sum((G ** 2) * v_t))
    rel_err_naive = float(np.linalg.norm(v_proj - v_true_proj) / np.linalg.norm(v_true_proj))
    rel_err_diag_uncorr = float(np.linalg.norm(v_diag_approx - v_true_proj) / np.linalg.norm(v_true_proj))
    rel_err_keep_unmodified = float(np.linalg.norm(v_t - v_true_proj) / np.linalg.norm(v_true_proj))
    # Correlated gradient test where cross-covariance dominates
    corr_base = rng.normal(0.0, 0.05, size=(32, 1, 1)) * G[None, :, :]
    g_corr = g_samples * 0.1 + corr_base * np.sqrt(r * d_in)
    v_corr = np.mean(g_corr ** 2, axis=0)
    g_corr_proj = np.array([g - float(np.sum(g * G)) * G for g in g_corr])
    v_corr_true = np.mean(g_corr_proj ** 2, axis=0)
    v_corr_naive = v_corr - float(np.sum(v_corr * G)) * G
    # Heterogeneous-scale curvature (mimics real LoRA AdamW exp_avg_sq spanning many orders of magnitude)
    scales = 10.0 ** rng.uniform(-6.0, -1.0, size=(r, d_in))
    v_het = scales ** 2
    dot_h = float(np.sum(v_het * G))
    G_h = G if dot_h >= 0 else -G
    v_het_proj = v_het - abs(dot_h) * G_h
    het_neg = int(np.sum(v_het_proj < 0.0))
    with np.errstate(invalid="ignore"):
        het_nan = int(np.sum(np.isnan(np.sqrt(v_het_proj))))

    # Real PEFT AdamW exp_avg_sq test on Qwen2ForCausalLM
    m_tmp, mid_tmp, _, tr_tmp = build_real_peft_qwen2(seed=24398)
    opt_tmp = torch.optim.AdamW(tr_tmp, lr=2e-4, weight_decay=0.01)
    inp_tmp = torch.randint(0, 96, (2, 16), generator=torch.Generator().manual_seed(777))
    # Run 2 steps: LoRA B is zero-initialized, so grad(A) is non-zero starting at Step 2!
    for _st in range(2):
        opt_tmp.zero_grad(set_to_none=True)
        m_tmp(input_ids=inp_tmp, labels=inp_tmp).loss.backward()
        opt_tmp.step()
    v_real = opt_tmp.state[mid_tmp[0]["A"]]["exp_avg_sq"].detach().double().numpy()
    G_r = rng.normal(0.0, 1.0, size=v_real.shape)
    G_r /= np.linalg.norm(G_r)
    dot_r = float(np.sum(v_real * G_r))
    if dot_r < 0:
        G_r, dot_r = -G_r, -dot_r
    v_real_proj = v_real - dot_r * G_r
    real_neg = int(np.sum(v_real_proj < 0.0))
    with np.errstate(invalid="ignore"):
        real_nan = int(np.sum(np.isnan(np.sqrt(v_real_proj))))

    # Also prove deterministic 2D counterexample where v = [1, 0]^T, g_dir = [1/sqrt(2), 1/sqrt(2)]^T -> v_proj = [0.5, -0.5]^T
    v_2d = np.array([1.0, 0.0])
    u_2d = np.array([1.0, 1.0]) / math.sqrt(2.0)
    v_2d_proj = v_2d - float(np.dot(v_2d, u_2d)) * u_2d

    return {
        "isotropic_naive_min_entry": min_val,
        "isotropic_naive_neg_entries": neg_count,
        "isotropic_naive_rel_err_vs_true": rel_err_naive,
        "diag_uncorr_approx_rel_err": rel_err_diag_uncorr,
        "keep_unmodified_rel_err": rel_err_keep_unmodified,
        "correlated_true_vs_keep_ratio_mean": float(np.mean(v_corr_true / np.maximum(v_corr, 1e-30))),
        "heterogeneous_naive_min_entry": float(np.min(v_het_proj)),
        "heterogeneous_naive_neg_entries": het_neg,
        "heterogeneous_naive_total_entries": r * d_in,
        "heterogeneous_naive_sqrt_nans": het_nan,
        "real_peft_exp_avg_sq_min": float(np.min(v_real)),
        "real_peft_exp_avg_sq_max": float(np.max(v_real)),
        "real_peft_naive_proj_min_entry": float(np.min(v_real_proj)),
        "real_peft_naive_proj_neg_entries": real_neg,
        "real_peft_naive_proj_total_entries": int(v_real.size),
        "real_peft_naive_proj_sqrt_nans": real_nan,
        "analytic_2d_counterexample_proj": [round(float(x), 6) for x in v_2d_proj],
        "proves_naive_proj_invalid": bool(het_neg > 0 and het_nan > 0 and real_neg > 0 and real_nan > 0 and v_2d_proj[1] < 0.0),
    }


# ============================================================
# Task A: FP32 Commit-Side Verification Across 7 Regimes
# ============================================================
def run_task_a_fp32_commit_audit() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    model, mid_mods, _, all_trainable = build_real_peft_qwen2(seed=24301)

    t1_batches = make_task_batches(101, 6, 0, 96)
    t2_batches = make_task_batches(202, 7, 80, 176)
    t3_batches = make_task_batches(303, 7, 160, 256)

    # Train Task 1 (6 steps -> Anchor H1)
    t1_B0 = {m["id"]: m["B"].detach().double().numpy().copy() for m in mid_mods}
    t1_A0 = {m["id"]: m["A"].detach().double().numpy().copy() for m in mid_mods}
    opt1 = torch.optim.AdamW(all_trainable, lr=2e-4, weight_decay=0.01)
    sched1 = get_cosine_schedule_with_warmup(opt1, num_warmup_steps=1, num_training_steps=6)
    model.train()
    for s_idx, mbs in enumerate(t1_batches):
        torch.manual_seed(9000 + s_idx)
        opt1.zero_grad(set_to_none=True)
        for inp in mbs:
            (model(input_ids=inp, labels=inp).loss / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt1.step()
        sched1.step()
        opt1.zero_grad(set_to_none=True)

    anchor_h1 = {
        m["id"]: [
            FactoredAnchor.from_task_endpoints(
                t1_B0[m["id"]], t1_A0[m["id"]],
                m["B"].detach().double().numpy(), m["A"].detach().double().numpy(), "T1"
            )
        ]
        for m in mid_mods
    }
    t1_end_sd = copy.deepcopy(model.state_dict())

    def _eval_and_record(
        regime: str,
        case_tag: str,
        solver_mode: str,
        margin_gamma: float,
        opt: torch.optim.Optimizer,
        m: Dict[str, Any],
        Bo_t: torch.Tensor,
        Ao_t: torch.Tensor,
        stBo: Any,
        stAo: Any,
        anchors: List[FactoredAnchor],
    ) -> Dict[str, Any]:
        rec = commit_and_verify_fp32_module(
            opt, m, Bo_t, Ao_t, stBo, stAo, anchors,
            margin_gamma=margin_gamma, adamw_strategy="S1_KEEP_ORIGINAL",
            verify_dense_readback=True,
        )
        min_c_fp64_n = min(rec["c_fp64_norm"]) if rec["c_fp64_norm"] else float("nan")
        min_c_act_n = min(rec["c_actual_norm"]) if rec["c_actual_norm"] else float("nan")
        max_abs_c_diff = max((abs(x) for x in rec["c_diff"]), default=float("nan"))
        min_c_norm_diff = min(rec["c_norm_diff"]) if rec["c_norm_diff"] else float("nan")
        max_abs_cn_diff = max((abs(x) for x in rec["c_norm_diff"]), default=float("nan"))
        max_bound_ratio = max(rec["bound_ratios"], default=0.0)
        rows.append({
            "regime": regime,
            "solver_mode": solver_mode,
            "margin_gamma": margin_gamma,
            "case_tag": case_tag,
            "module_id": m["id"],
            "n_anchors": len(anchors),
            "eff_rank": rec["diag"]["eff_rank"],
            "cond_B": f"{rec['diag']['cond_B']:.3e}" if isinstance(rec["diag"]["cond_B"], float) else str(rec["diag"]["cond_B"]),
            "norm_dW_cand": f"{rec['diag']['norm_dW_candidate']:.4e}" if isinstance(rec["diag"]["norm_dW_candidate"], float) else str(rec["diag"]["norm_dW_candidate"]),
            "kappa_cancel_actual": f"{rec['kappa_cancel_actual']:.3e}" if math.isfinite(rec["kappa_cancel_actual"]) else "inf",
            "tol_rel_actual": f"{rec['tol_rel_actual']:.3e}" if math.isfinite(rec["tol_rel_actual"]) else "nan",
            "fp64_status": rec["fp64_status"],
            "activated": rec["activated"],
            "commit_status": rec["commit_status"],
            "commit_branch": rec["commit_branch"],
            "min_c_before_norm": f"{min(rec['diag']['c_before_norm']):.4e}" if rec["diag"]["c_before_norm"] and math.isfinite(min(rec["diag"]["c_before_norm"])) else "nan",
            "min_c_fp64_norm": f"{min_c_fp64_n:.4e}" if math.isfinite(min_c_fp64_n) else "nan",
            "min_c_actual_norm": f"{min_c_act_n:.4e}" if math.isfinite(min_c_act_n) else "nan",
            "min_c_norm_diff": f"{min_c_norm_diff:.4e}" if math.isfinite(min_c_norm_diff) else "nan",
            "max_abs_c_diff": f"{max_abs_c_diff:.4e}" if math.isfinite(max_abs_c_diff) else "nan",
            "max_abs_c_norm_diff": f"{max_abs_cn_diff:.4e}" if math.isfinite(max_abs_cn_diff) else "nan",
            "rel_A_cast_err": f"{rec['rel_A_cast_err']:.4e}",
            "dW_cast_err": f"{rec['dW_cast_err']:.4e}",
            "max_det_bound_ratio": f"{max_bound_ratio:.6f}",
            "dense_vs_fac_rb_err": f"{rec['dense_vs_factored_readback_err']:.3e}",
            "rolled_back": rec["rolled_back"],
            "rb_bit_exact": bool(rec["rollback_param_bit_exact"] and rec["rollback_opt_bit_exact"]) if rec["rolled_back"] else True,
        })
        return rec

    # Collect snapshots from Task 2 (single anchor) and Task 3 (dual anchor) to test BOTH solver modes identically
    for solver_mode, gamma in [("raw_m5", 0.0), ("interior_margin_m5", 2.0)]:
        model.load_state_dict(copy.deepcopy(t1_end_sd))
        t2_B0 = {m["id"]: m["B"].detach().double().numpy().copy() for m in mid_mods}
        t2_A0 = {m["id"]: m["A"].detach().double().numpy().copy() for m in mid_mods}
        opt2 = torch.optim.AdamW(all_trainable, lr=2e-4, weight_decay=0.01)
        sched2 = get_cosine_schedule_with_warmup(opt2, num_warmup_steps=1, num_training_steps=7)
        for s_idx, mbs in enumerate(t2_batches):
            snap = {
                m["id"]: (
                    m["B"].detach().clone(), m["A"].detach().clone(),
                    copy.deepcopy(opt2.state.get(m["B"], None)), copy.deepcopy(opt2.state.get(m["A"], None)),
                )
                for m in mid_mods
            }
            torch.manual_seed(9100 + s_idx)
            opt2.zero_grad(set_to_none=True)
            for inp in mbs:
                (model(input_ids=inp, labels=inp).loss / 4.0).backward()
            torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
            opt2.step()
            for m in mid_mods:
                Bo, Ao, stBo, stAo = snap[m["id"]]
                if s_idx >= 1:  # non-zero lr steps
                    _eval_and_record("1_single_anchor_real_peft", f"T2_s{s_idx+1}", solver_mode, gamma, opt2, m, Bo, Ao, stBo, stAo, anchor_h1[m["id"]])
            sched2.step()
            opt2.zero_grad(set_to_none=True)

        # Build H2 for dual-anchor Task 3 test
        anchor_h12 = {}
        for m in mid_mods:
            anc2 = FactoredAnchor.from_task_endpoints(
                t2_B0[m["id"]], t2_A0[m["id"]],
                m["B"].detach().double().numpy(), m["A"].detach().double().numpy(), "T2"
            )
            anchor_h12[m["id"]] = [anchor_h1[m["id"]][0], anc2]

        opt3 = torch.optim.AdamW(all_trainable, lr=2e-4, weight_decay=0.01)
        sched3 = get_cosine_schedule_with_warmup(opt3, num_warmup_steps=1, num_training_steps=7)
        for s_idx, mbs in enumerate(t3_batches):
            snap = {
                m["id"]: (
                    m["B"].detach().clone(), m["A"].detach().clone(),
                    copy.deepcopy(opt3.state.get(m["B"], None)), copy.deepcopy(opt3.state.get(m["A"], None)),
                )
                for m in mid_mods
            }
            torch.manual_seed(9200 + s_idx)
            opt3.zero_grad(set_to_none=True)
            for inp in mbs:
                (model(input_ids=inp, labels=inp).loss / 4.0).backward()
            torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
            opt3.step()
            for m in mid_mods:
                Bo, Ao, stBo, stAo = snap[m["id"]]
                if s_idx >= 1:
                    _eval_and_record("2_dual_anchor_real_peft", f"T3_s{s_idx+1}", solver_mode, gamma, opt3, m, Bo, Ao, stBo, stAo, anchor_h12[m["id"]])
            sched3.step()
            opt3.zero_grad(set_to_none=True)

    # Helper to grab a realistic post-step state for targeted stress regimes 3..7
    def _prep_step_state(lr_val: float):
        model.load_state_dict(copy.deepcopy(t1_end_sd))
        opt = torch.optim.AdamW(all_trainable, lr=lr_val, weight_decay=0.01)
        # Warm 1 step of AdamW state with lr=2e-4? Use actual lr_val directly after 1 step
        snap = {
            m["id"]: (
                m["B"].detach().clone(), m["A"].detach().clone(),
                copy.deepcopy(opt.state.get(m["B"], None)), copy.deepcopy(opt.state.get(m["A"], None)),
            )
            for m in mid_mods
        }
        torch.manual_seed(9300)
        opt.zero_grad(set_to_none=True)
        for inp in t2_batches[1]:
            (model(input_ids=inp, labels=inp).loss / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        post = {
            m["id"]: (
                m["B"].detach().clone(), m["A"].detach().clone(),
                copy.deepcopy(opt.state[m["B"]]), copy.deepcopy(opt.state[m["A"]]),
            )
            for m in mid_mods
        }
        return opt, snap, post

    # Regime 4: Small update (lr=1e-6) & Regime 5: Large update (lr=1e-2)
    for reg_name, lr_val in [("4_small_update_1e-6", 1e-6), ("5_large_update_1e-2", 1e-2)]:
        opt_s, snap_s, post_s = _prep_step_state(lr_val)
        for solver_mode, gamma in [("raw_m5", 0.0), ("interior_margin_m5", 2.0)]:
            for m in mid_mods:
                Bp, Ap, stBp, stAp = post_s[m["id"]]
                _restore_param_state(opt_s, m, Bp, Ap, stBp, stAp)
                Bo, Ao, stBo, stAo = snap_s[m["id"]]
                _eval_and_record(reg_name, f"lr={lr_val:.0e}", solver_mode, gamma, opt_s, m, Bo, Ao, stBo, stAo, anchor_h1[m["id"]])

    # Regime 3: Near tolerance boundary (construct anchors on real PEFT module with exact c_before_norm near -tol_rel)
    opt_b, snap_b, post_b = _prep_step_state(2e-4)
    rng_a = np.random.default_rng(24303)
    target_m = mid_mods[1]  # layers.1.mlp.up_proj
    Bo_b, Ao_b, stBo_b, stAo_b = snap_b[target_m["id"]]
    Bp_b, Ap_b, stBp_b, stAp_b = post_b[target_m["id"]]
    dW_b = (Bp_b.double().numpy() @ Ap_b.double().numpy()) - (Bo_b.double().numpy() @ Ao_b.double().numpy())
    ndW_b = float(np.linalg.norm(dW_b))
    d_out_b, d_in_b = dW_b.shape
    nW_sum_b = float(np.linalg.norm(Bo_b.double().numpy() @ Ao_b.double().numpy()) + np.linalg.norm(Bp_b.double().numpy() @ Ap_b.double().numpy()))
    kc_b = max(1.0, nW_sum_b / ndW_b)
    tol_b = min(1e-9, max(1e-12, 64.0 * EPS_FP64 * math.sqrt(d_out_b * d_in_b) * kc_b))
    dW_unit = dW_b / ndW_b
    for idx_case, mult in enumerate([-100.0, -20.0, -5.0, -2.0, -1.5, -1.2, -1.05, -1.01, -0.5, 0.5]):
        # Construct orthogonal direction in row/col space of B_new
        R_mat = rng_a.normal(0.0, 1.0, size=(d_out_b, d_in_b))
        R_mat -= float(np.sum(R_mat * dW_unit)) * dW_unit
        R_mat /= float(np.linalg.norm(R_mat))
        alpha = mult * tol_b
        H_near = (alpha * dW_unit + math.sqrt(max(0.0, 1.0 - alpha ** 2)) * R_mat) * 1e-2
        # Represent as exact rank-<=min(d_out,d_in) FactoredAnchor via thin SVD (for stress test)
        Uh, sh, Vth = np.linalg.svd(H_near, full_matrices=False)
        anc_near = FactoredAnchor(B_tilde=Uh * sh[None, :], A_tilde=Vth, orig_width=len(sh), task_id=f"NEAR_{mult}")
        for solver_mode, gamma in [("raw_m5", 0.0), ("interior_margin_m5", 2.0)]:
            _restore_param_state(opt_b, target_m, Bp_b, Ap_b, stBp_b, stAp_b)
            _eval_and_record("3_near_tol_boundary", f"mult={mult:+.2f}*tol", solver_mode, gamma, opt_b, target_m, Bo_b, Ao_b, stBo_b, stAo_b, [anc_near])

    # Regime 6: High condition number B (cond(B) in {1e2, 1e3, 1e4, 1e5, 1e6, 1e7}, 3 seeds each)
    for target_cond in [1e2, 1e3, 1e4, 1e5, 1e6, 1e7]:
        for s_rep in range(3):
            Bp_np = Bp_b.double().numpy()
            Ub, sb, Vtb = np.linalg.svd(Bp_np, full_matrices=False)
            geom_s = sb[0] * np.geomspace(1.0, 1.0 / target_cond, len(sb))
            B_ill_t = torch.from_numpy((Ub * geom_s[None, :]) @ Vtb).float()
            Bo_ill_t = B_ill_t.clone()
            # Ensure conflict with anchor along ill-conditioned B directions
            dA_syn = rng_a.normal(0.0, 1e-3, size=Ap_b.shape)
            Ao_ill_t = Ap_b.clone()
            Ap_ill_t = (Ao_ill_t.double() + torch.from_numpy(dA_syn)).float()
            dW_ill = (B_ill_t.double().numpy() @ Ap_ill_t.double().numpy()) - (Bo_ill_t.double().numpy() @ Ao_ill_t.double().numpy())
            # Anchor opposing dW_ill slightly
            H_ill = -dW_ill / max(float(np.linalg.norm(dW_ill)), 1e-30) * 0.01
            # Make rank-r component aligned with smallest singular vectors of B_ill
            H_small = np.outer(Ub[:, -1], rng_a.normal(0.0, 1.0, size=d_in_b))
            H_small /= float(np.linalg.norm(H_small))
            H_mix = 0.5 * H_ill + 0.5 * 0.01 * H_small
            Uh, sh, Vth = np.linalg.svd(H_mix, full_matrices=False)
            anc_ill = FactoredAnchor(B_tilde=Uh[:, :16] * sh[None, :16], A_tilde=Vth[:16, :], orig_width=16, task_id=f"COND_{target_cond:.0e}")
            for solver_mode, gamma in [("raw_m5", 0.0), ("interior_margin_m5", 2.0)]:
                _restore_param_state(opt_b, target_m, B_ill_t, Ap_ill_t, stBp_b, stAp_b)
                _eval_and_record("6_high_cond_B", f"cond={target_cond:.0e}_r{s_rep}", solver_mode, gamma, opt_b, target_m, Bo_ill_t, Ao_ill_t, stBo_b, stAo_b, [anc_ill])

    # Regime 7: Severe FP32 rounding (large base ||A|| scale factor 10x..1000x with fixed small delta_A)
    for scale_A in [10.0, 50.0, 100.0, 500.0, 1000.0]:
        for s_rep in range(3):
            Ao_big_t = (Ao_b.double() * scale_A).float()
            dA_tiny = torch.from_numpy(rng_a.normal(0.0, 1e-4, size=Ao_b.shape)).double()
            Ap_big_t = (Ao_big_t.double() + dA_tiny).float()
            # Ensure at least one element changed in FP32
            if torch.equal(Ap_big_t, Ao_big_t):
                Ap_big_t = (Ao_big_t.double() + torch.from_numpy(rng_a.normal(0.0, 1e-3, size=Ao_b.shape))).float()
            Bo_big_t = Bp_b.clone()
            Bp_big_t = Bp_b.clone()
            dW_big = (Bp_big_t.double().numpy() @ Ap_big_t.double().numpy()) - (Bo_big_t.double().numpy() @ Ao_big_t.double().numpy())
            H_big = (-dW_big / max(float(np.linalg.norm(dW_big)), 1e-30) * 0.5 + rng_a.normal(0.0, 0.01, size=dW_big.shape))
            Uh, sh, Vth = np.linalg.svd(H_big, full_matrices=False)
            anc_big = FactoredAnchor(B_tilde=Uh[:, :16] * sh[None, :16], A_tilde=Vth[:16, :], orig_width=16, task_id=f"BIGA_{scale_A:.0f}")
            for solver_mode, gamma in [("raw_m5", 0.0), ("interior_margin_m5", 2.0)]:
                _restore_param_state(opt_b, target_m, Bp_big_t, Ap_big_t, stBp_b, stAp_b)
                _eval_and_record("7_severe_fp32_rounding", f"scaleA={scale_A:.0f}x_r{s_rep}", solver_mode, gamma, opt_b, target_m, Bo_big_t, Ao_big_t, stBo_b, stAo_b, [anc_big])

    # Aggregate statistics per solver_mode and per regime
    summary_a: Dict[str, Any] = {"by_mode": {}, "by_mode_regime": {}, "all_rollbacks_bit_exact": True}
    for r in rows:
        if r["rolled_back"] and not r["rb_bit_exact"]:
            summary_a["all_rollbacks_bit_exact"] = False

    for sm in ["raw_m5", "interior_margin_m5"]:
        sub = [r for r in rows if r["solver_mode"] == sm]
        act_sub = [r for r in sub if r["fp64_status"] == "FP64_SOLVER_PASS" and r["activated"]]
        cn_diffs = [float(r["min_c_norm_diff"]) for r in act_sub if r["min_c_norm_diff"] != "nan"]
        c_act_ns = [float(r["min_c_actual_norm"]) for r in act_sub if r["min_c_actual_norm"] != "nan"]
        brs = [float(r["max_det_bound_ratio"]) for r in act_sub]
        summary_a["by_mode"][sm] = {
            "total_cases": len(sub),
            "fp64_pass": sum(1 for r in sub if r["fp64_status"] == "FP64_SOLVER_PASS"),
            "fp64_active_pass": len(act_sub),
            "fp32_commit_pass_all": sum(1 for r in sub if r["commit_status"] == "FP32_COMMIT_PASS"),
            "fp32_commit_pass_active": sum(1 for r in act_sub if r["commit_status"] == "FP32_COMMIT_PASS"),
            "fail_postcast_active": sum(1 for r in act_sub if r["commit_status"] == "FAIL_POSTCAST"),
            "fail_numerical_postcast": sum(1 for r in act_sub if r["commit_status"] == "FAIL_NUMERICAL"),
            "fp64_fail_total": sum(1 for r in sub if r["fp64_status"] != "FP64_SOLVER_PASS"),
            "active_commit_pass_rate": (
                sum(1 for r in act_sub if r["commit_status"] == "FP32_COMMIT_PASS") / len(act_sub)
                if act_sub else 1.0
            ),
            "max_det_bound_ratio": max(brs, default=0.0),
            "det_bound_ever_exceeded": any(x > 1.000001 for x in brs),
            "c_norm_diff_dist_active": percentile_summary(cn_diffs),
            "c_actual_norm_dist_active": percentile_summary(c_act_ns),
        }
        regimes = sorted(set(r["regime"] for r in sub))
        summary_a["by_mode_regime"][sm] = {}
        for reg in regimes:
            rs = [r for r in sub if r["regime"] == reg]
            ra = [r for r in rs if r["fp64_status"] == "FP64_SOLVER_PASS" and r["activated"]]
            summary_a["by_mode_regime"][sm][reg] = {
                "total": len(rs),
                "fp64_active": len(ra),
                "fp32_pass_active": sum(1 for r in ra if r["commit_status"] == "FP32_COMMIT_PASS"),
                "fail_postcast": sum(1 for r in ra if r["commit_status"] == "FAIL_POSTCAST"),
                "fail_num_postcast": sum(1 for r in ra if r["commit_status"] == "FAIL_NUMERICAL"),
                "fp64_fail": sum(1 for r in rs if r["fp64_status"] != "FP64_SOLVER_PASS"),
                "pre_feasible_pass": sum(1 for r in rs if r["fp64_status"] == "FP64_SOLVER_PASS" and not r["activated"] and r["commit_status"] == "FP32_COMMIT_PASS"),
            }

    return rows, summary_a


# ============================================================
# Task B & C: 3-Task x 20-Effective-Step Rebound & AdamW Audit
# ============================================================
def _decompose_rebound_step(
    B_prev: np.ndarray,
    A_prev: np.ndarray,
    B_cur: np.ndarray,
    A_cur: np.ndarray,
    g_A: np.ndarray,
    m_A_prev: Optional[np.ndarray],
    v_A_cur: np.ndarray,
    step_cur: int,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    wd: float,
    anchors: List[FactoredAnchor],
) -> Dict[str, float]:
    """
    Decompose <DeltaW_cand, H_s> (summed or on the worst violated anchor) into:
      - A_momentum: <-lr * beta1 * m_A_prev / bc1 / denom, B_prev^T H_s>
      - A_fresh_grad: <-lr * (1-beta1) * g_A / bc1 / denom, B_prev^T H_s>
      - A_weight_decay: <-lr * wd * A_prev, B_prev^T H_s>
      - B_update: <dB @ A_prev, H_s>
      - cross_dB_dA: <dB @ dA, H_s>
    Evaluated on the anchor s with the most negative <DeltaW_cand, H_s>.
    """
    dA = A_cur - A_prev
    dB = B_cur - B_prev
    dW = (B_cur @ A_cur) - (B_prev @ A_prev)
    H_list = [anc.to_dense_ref_only() for anc in anchors]
    c_vals = [float(np.sum(dW * H)) for H in H_list]
    s_worst = int(np.argmin(c_vals))
    H = H_list[s_worst]
    G = B_prev.T @ H

    bc1 = 1.0 - (beta1 ** max(1, step_cur))
    bc2 = 1.0 - (beta2 ** max(1, step_cur))
    denom = np.sqrt(np.maximum(v_A_cur / bc2, 0.0)) + eps
    m_prev = np.zeros_like(g_A) if m_A_prev is None else m_A_prev

    dA_mom = -lr * (beta1 * m_prev / bc1) / denom
    dA_grad = -lr * ((1.0 - beta1) * g_A / bc1) / denom
    dA_wd = -lr * wd * A_prev

    return {
        "c_total": c_vals[s_worst],
        "c_A_momentum": float(np.sum(dA_mom * G)),
        "c_A_fresh_grad": float(np.sum(dA_grad * G)),
        "c_A_weight_decay": float(np.sum(dA_wd * G)),
        "c_B_update": float(np.sum((dB @ A_prev) * H)),
        "c_cross_dB_dA": float(np.sum((dB @ dA) * H)),
    }


def run_task_bc_multistep_adamw_audit() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    # 21 optimizer steps per task: Step 1 warmup (lr=0.0) + 20 effective non-zero update steps!
    N_STEPS_PER_TASK = 21
    t1_batches = make_task_batches(1001, N_STEPS_PER_TASK, 0, 96)
    t2_batches = make_task_batches(2002, N_STEPS_PER_TASK, 80, 176)
    t3_batches = make_task_batches(3003, N_STEPS_PER_TASK, 160, 256)

    # Run Task 1 ONCE (identical across all strategies because no anchors exist in Task 1)
    base_m, mid_b, _, train_b = build_real_peft_qwen2(seed=24310)
    t1_B0 = {m["id"]: m["B"].detach().double().numpy().copy() for m in mid_b}
    t1_A0 = {m["id"]: m["A"].detach().double().numpy().copy() for m in mid_b}
    opt1 = torch.optim.AdamW(train_b, lr=2e-4, weight_decay=0.01)
    sched1 = get_cosine_schedule_with_warmup(opt1, num_warmup_steps=1, num_training_steps=N_STEPS_PER_TASK)
    base_m.train()
    t1_eff_steps = 0
    for s_idx, mbs in enumerate(t1_batches):
        B_bef = [m["B"].detach().clone() for m in mid_b]
        A_bef = [m["A"].detach().clone() for m in mid_b]
        torch.manual_seed(50000 + s_idx)
        opt1.zero_grad(set_to_none=True)
        for inp in mbs:
            (base_m(input_ids=inp, labels=inp).loss / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(train_b, 1.0)
        opt1.step()
        sched1.step()
        opt1.zero_grad(set_to_none=True)
        if any(not (torch.equal(mid_b[i]["B"], B_bef[i]) and torch.equal(mid_b[i]["A"], A_bef[i])) for i in range(len(mid_b))):
            t1_eff_steps += 1
    assert t1_eff_steps == 20, f"Expected 20 effective Task 1 steps, got {t1_eff_steps}"

    t1_end_sd = copy.deepcopy(base_m.state_dict())
    h1_anchors = {}
    h1_dense_ref = {}
    for m in mid_b:
        Be, Ae = m["B"].detach().double().numpy(), m["A"].detach().double().numpy()
        h1_anchors[m["id"]] = FactoredAnchor.from_task_endpoints(t1_B0[m["id"]], t1_A0[m["id"]], Be, Ae, "T1")
        h1_dense_ref[m["id"]] = (Be @ Ae) - (t1_B0[m["id"]] @ t1_A0[m["id"]])

    strategies = [
        "S1_KEEP_ORIGINAL",
        "S2a_RESET_A_FULL",
        "S2b_RESET_A_MOM_ONLY",
        "S2c_RESET_AB_FULL",
        "S3a_PROJ_M_EUCLID",
        "S3b_PROJ_M_PRECOND",
        "S3c_PROJ_M_AB_EUCLID",
    ]
    regimes = [("raw_margin0", 0.0), ("interior_margin2", 2.0)]

    comp_rows: List[Dict[str, Any]] = []
    drift_rows: List[Dict[str, Any]] = []
    rebound_decomp_summary: Dict[str, Any] = {}
    all_rb_bit_exact_bc = True
    max_anchor_err_bc = 0.0
    max_anchor_width_bc = 0

    for reg_name, gamma in regimes:
        for strat in strategies:
            base_m.load_state_dict(copy.deepcopy(t1_end_sd))
            anchor_bank = {m["id"]: [h1_anchors[m["id"]]] for m in mid_b}
            dense_bank = {m["id"]: [h1_dense_ref[m["id"]]] for m in mid_b}

            tot_eff_t2 = 0
            tot_eff_t3 = 0
            tot_fp64_act = 0
            tot_fp32_pass_act = 0
            tot_fail_postcast = 0
            tot_fail_fp64 = 0
            tot_rb = 0
            tot_rebound_opp = 0
            tot_rebound_hit = 0
            cur_streak = {m["id"]: 0 for m in mid_b}
            max_streak = {m["id"]: 0 for m in mid_b}
            dW_actual_all: List[float] = []
            c_before_all: List[float] = []
            c_fp32_after_all: List[float] = []
            next_step_c_after_m5: List[float] = []
            mA_norms: List[float] = []
            vA_norms: List[float] = []
            min_v_entry = float("inf")
            all_finite = True
            overhead_solve_ms = 0.0
            overhead_chk_ms = 0.0
            overhead_st_ms = 0.0
            decomp_records: List[Dict[str, float]] = []
            max_cum_neg_drift_h1_t2 = float("inf")
            max_cum_neg_drift_h1_t3 = float("inf")
            max_cum_neg_drift_h2_t3 = float("inf")
            loss_t2_last = float("nan")
            loss_t3_last = float("nan")

            for task_idx, (task_name, batches, seed_base) in enumerate(
                [("Task2", t2_batches, 60000), ("Task3", t3_batches, 70000)], start=2
            ):
                t_start_B = {m["id"]: m["B"].detach().double().numpy().copy() for m in mid_b}
                t_start_A = {m["id"]: m["A"].detach().double().numpy().copy() for m in mid_b}
                t_start_W = {m["id"]: t_start_B[m["id"]] @ t_start_A[m["id"]] for m in mid_b}

                # Fresh AdamW & scheduler for each new task (verifies anchor persistence across opt reset!)
                opt = torch.optim.AdamW(train_b, lr=2e-4, weight_decay=0.01)
                sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=1, num_training_steps=N_STEPS_PER_TASK)
                prev_activated_committed = {m["id"]: False for m in mid_b}

                for s_idx, mbs in enumerate(batches):
                    cur_lr = float(opt.param_groups[0]["lr"])
                    snap = {
                        m["id"]: (
                            m["B"].detach().clone(), m["A"].detach().clone(),
                            copy.deepcopy(opt.state.get(m["B"], None)),
                            copy.deepcopy(opt.state.get(m["A"], None)),
                        )
                        for m in mid_b
                    }
                    torch.manual_seed(seed_base + s_idx)
                    opt.zero_grad(set_to_none=True)
                    step_loss = 0.0
                    for inp in mbs:
                        l = base_m(input_ids=inp, labels=inp).loss / 4.0
                        step_loss += float(l.item())
                        l.backward()
                    torch.nn.utils.clip_grad_norm_(train_b, 1.0)
                    # Capture clipped grads of lora_A for rebound decomposition
                    grads_A = {
                        m["id"]: m["A"].grad.detach().double().numpy().copy() if m["A"].grad is not None else np.zeros_like(m["A"].detach().double().numpy())
                        for m in mid_b
                    }
                    opt.step()

                    step_act = 0
                    step_rb = 0
                    step_postcast_fail = 0
                    step_rebound_opp = 0
                    step_rebound_hit = 0
                    step_nz = 0
                    step_dW_vals = []
                    step_cb_vals = []
                    step_cfp64_vals = []
                    step_cfp32_vals = []
                    step_mA_vals = []
                    step_vA_vals = []

                    pg = opt.param_groups[0]
                    b1, b2 = float(pg["betas"][0]), float(pg["betas"][1])
                    eps_a, wd_a = float(pg["eps"]), float(pg["weight_decay"])

                    for m in mid_b:
                        mid = m["id"]
                        Bo, Ao, stBo, stAo = snap[mid]
                        Bo_np, Ao_np = Bo.double().numpy(), Ao.double().numpy()
                        Bn_np, An_np = m["B"].detach().double().numpy(), m["A"].detach().double().numpy()

                        # Rebound check & decomposition if module activated & committed M5 on step t-1
                        was_act_prev = prev_activated_committed[mid]
                        if was_act_prev and cur_lr > 0.0:
                            m_prev_np = stAo["exp_avg"].double().numpy() if (stAo is not None and "exp_avg" in stAo) else None
                            stA_now = opt.state[m["A"]]
                            dec = _decompose_rebound_step(
                                Bo_np, Ao_np, Bn_np, An_np, grads_A[mid], m_prev_np,
                                stA_now["exp_avg_sq"].detach().double().numpy(),
                                int(stA_now["step"].item()), cur_lr, b1, b2, eps_a, wd_a,
                                anchor_bank[mid],
                            )
                            decomp_records.append(dec)

                        rec = commit_and_verify_fp32_module(
                            opt, m, Bo, Ao, stBo, stAo, anchor_bank[mid],
                            margin_gamma=gamma, adamw_strategy=strat,
                            verify_dense_readback=False,  # fast factored inside loop; verified cumulative dense below
                        )
                        overhead_solve_ms += rec["solve_ms"]
                        overhead_chk_ms += rec["commit_check_ms"]
                        overhead_st_ms += rec["state_update_ms"]

                        if rec["rolled_back"] and not (rec["rollback_param_bit_exact"] and rec["rollback_opt_bit_exact"]):
                            all_rb_bit_exact_bc = False

                        cb_min = min(rec["diag"]["c_before_norm"]) if rec["diag"]["c_before_norm"] else 0.0
                        if math.isfinite(cb_min) and cur_lr > 0.0:
                            step_cb_vals.append(cb_min)
                            c_before_all.append(cb_min)

                        if was_act_prev and cur_lr > 0.0:
                            step_rebound_opp += 1
                            tot_rebound_opp += 1
                            next_step_c_after_m5.append(cb_min)
                            tol_p = rec["diag"]["tol_rel"] if isinstance(rec["diag"]["tol_rel"], float) else 1e-12
                            if cb_min < -tol_p:
                                step_rebound_hit += 1
                                tot_rebound_hit += 1

                        if rec["fp64_status"] == "FP64_SOLVER_PASS" and rec["activated"]:
                            tot_fp64_act += 1
                            step_act += 1
                            if rec["commit_status"] == "FP32_COMMIT_PASS":
                                tot_fp32_pass_act += 1
                            elif rec["commit_status"] == "FAIL_POSTCAST":
                                tot_fail_postcast += 1
                                step_postcast_fail += 1
                        elif rec["fp64_status"] != "FP64_SOLVER_PASS":
                            tot_fail_fp64 += 1

                        if rec["commit_status"] == "FP32_COMMIT_PASS":
                            if rec["norm_dW_actual"] > 0.0:
                                step_nz += 1
                                step_dW_vals.append(rec["norm_dW_actual"])
                                dW_actual_all.append(rec["norm_dW_actual"])
                            cf64 = min(rec["c_fp64_norm"]) if rec["c_fp64_norm"] else 0.0
                            cf32 = min(rec["c_actual_norm"]) if rec["c_actual_norm"] else 0.0
                            if math.isfinite(cf64):
                                step_cfp64_vals.append(cf64)
                            if math.isfinite(cf32):
                                step_cfp32_vals.append(cf32)
                                c_fp32_after_all.append(cf32)
                            if rec["activated"]:
                                cur_streak[mid] += 1
                                max_streak[mid] = max(max_streak[mid], cur_streak[mid])
                                prev_activated_committed[mid] = True
                            else:
                                cur_streak[mid] = 0
                                prev_activated_committed[mid] = False
                        else:
                            step_rb += 1
                            tot_rb += 1
                            cur_streak[mid] = 0
                            prev_activated_committed[mid] = False

                        # AdamW state norms & strict finiteness / non-negativity
                        if not (torch.all(torch.isfinite(m["A"])) and torch.all(torch.isfinite(m["B"]))):
                            all_finite = False
                        stA_post = opt.state.get(m["A"], None)
                        stB_post = opt.state.get(m["B"], None)
                        if not (is_state_all_finite(stA_post) and is_state_all_finite(stB_post)):
                            all_finite = False
                        if stA_post is not None:
                            step_mA_vals.append(float(torch.linalg.norm(stA_post["exp_avg"]).item()))
                            step_vA_vals.append(float(torch.linalg.norm(stA_post["exp_avg_sq"]).item()))
                            min_v_entry = min(min_v_entry, float(torch.min(stA_post["exp_avg_sq"]).item()))
                        if stB_post is not None:
                            min_v_entry = min(min_v_entry, float(torch.min(stB_post["exp_avg_sq"]).item()))

                    sched.step()
                    opt.zero_grad(set_to_none=True)

                    if step_nz > 0 or (cur_lr > 0.0 and any(True for _ in [1])):
                        if cur_lr > 0.0 and step_nz > 0:
                            if task_idx == 2:
                                tot_eff_t2 += 1
                            else:
                                tot_eff_t3 += 1
                    if task_idx == 2:
                        loss_t2_last = step_loss
                    else:
                        loss_t3_last = step_loss
                    if step_mA_vals:
                        mA_norms.append(float(np.mean(step_mA_vals)))
                        vA_norms.append(float(np.mean(step_vA_vals)))

                    # Exact cumulative historical constraint drift: <W_t - W_task_start, H_s> / (||W_t - W_task_start|| * ||H_s||)
                    cum_h1_list, cum_h2_list = [], []
                    for m in mid_b:
                        mid = m["id"]
                        W_cur = m["B"].detach().double().numpy() @ m["A"].detach().double().numpy()
                        dW_cum = W_cur - t_start_W[mid]
                        n_cum = float(np.linalg.norm(dW_cum))
                        if n_cum > 1e-30:
                            H1 = dense_bank[mid][0]
                            c1 = float(np.sum(dW_cum * H1)) / (n_cum * float(np.linalg.norm(H1)))
                            cum_h1_list.append(c1)
                            if len(dense_bank[mid]) >= 2:
                                H2 = dense_bank[mid][1]
                                nh2 = float(np.linalg.norm(H2))
                                if nh2 > 1e-30:
                                    c2 = float(np.sum(dW_cum * H2)) / (n_cum * nh2)
                                    cum_h2_list.append(c2)
                    min_cum_h1 = min(cum_h1_list) if cum_h1_list else float("nan")
                    min_cum_h2 = min(cum_h2_list) if cum_h2_list else float("nan")
                    if task_idx == 2:
                        if math.isfinite(min_cum_h1):
                            max_cum_neg_drift_h1_t2 = min(max_cum_neg_drift_h1_t2, min_cum_h1)
                    else:
                        if math.isfinite(min_cum_h1):
                            max_cum_neg_drift_h1_t3 = min(max_cum_neg_drift_h1_t3, min_cum_h1)
                        if math.isfinite(min_cum_h2):
                            max_cum_neg_drift_h2_t3 = min(max_cum_neg_drift_h2_t3, min_cum_h2)

                    drift_rows.append({
                        "regime": reg_name,
                        "strategy": strat,
                        "task": task_name,
                        "opt_step": s_idx + 1,
                        "lr_used": f"{cur_lr:.6e}",
                        "loss": f"{step_loss:.5f}",
                        "nonzero_committed_mods": step_nz,
                        "mean_dW_actual": f"{float(np.mean(step_dW_vals)):.4e}" if step_dW_vals else "0.0000e+00",
                        "min_c_before_norm": f"{min(step_cb_vals):.4e}" if step_cb_vals else "0.0000e+00",
                        "min_c_fp64_after_norm": f"{min(step_cfp64_vals):.4e}" if step_cfp64_vals else "0.0000e+00",
                        "min_c_fp32_actual_norm": f"{min(step_cfp32_vals):.4e}" if step_cfp32_vals else "0.0000e+00",
                        "m5_fp64_activated": step_act,
                        "rollbacks": step_rb,
                        "postcast_fail": step_postcast_fail,
                        "rebound_opp": step_rebound_opp,
                        "rebound_hit": step_rebound_hit,
                        "mean_exp_avg_A_norm": f"{float(np.mean(step_mA_vals)):.4e}" if step_mA_vals else "0.0000e+00",
                        "mean_exp_avg_sq_A_norm": f"{float(np.mean(step_vA_vals)):.4e}" if step_vA_vals else "0.0000e+00",
                        "min_cum_drift_H1_norm": f"{min_cum_h1:.4e}" if math.isfinite(min_cum_h1) else "N/A",
                        "min_cum_drift_H2_norm": f"{min_cum_h2:.4e}" if math.isfinite(min_cum_h2) else "N/A",
                    })

                # After Task 2, build exact width-2r Anchor H2
                if task_idx == 2:
                    for m in mid_b:
                        mid = m["id"]
                        Be, Ae = m["B"].detach().double().numpy(), m["A"].detach().double().numpy()
                        anc2 = FactoredAnchor.from_task_endpoints(t_start_B[mid], t_start_A[mid], Be, Ae, "T2")
                        H2_ref = (Be @ Ae) - (t_start_B[mid] @ t_start_A[mid])
                        n_h2 = float(np.linalg.norm(H2_ref))
                        err = float(np.linalg.norm(anc2.to_dense_ref_only() - H2_ref) / max(n_h2, 1e-30))
                        max_anchor_err_bc = max(max_anchor_err_bc, err)
                        max_anchor_width_bc = max(max_anchor_width_bc, anc2.width)
                        anchor_bank[mid].append(anc2)
                        dense_bank[mid].append(H2_ref)

            key = f"{reg_name}__{strat}"
            if decomp_records:
                rebound_decomp_summary[key] = {
                    "n_samples": len(decomp_records),
                    "mean_c_total": float(np.mean([d["c_total"] for d in decomp_records])),
                    "mean_c_A_momentum": float(np.mean([d["c_A_momentum"] for d in decomp_records])),
                    "mean_c_A_fresh_grad": float(np.mean([d["c_A_fresh_grad"] for d in decomp_records])),
                    "mean_c_A_weight_decay": float(np.mean([d["c_A_weight_decay"] for d in decomp_records])),
                    "mean_c_B_update": float(np.mean([d["c_B_update"] for d in decomp_records])),
                    "mean_c_cross_dB_dA": float(np.mean([d["c_cross_dB_dA"] for d in decomp_records])),
                    "frac_neg_A_momentum": float(np.mean([d["c_A_momentum"] < 0.0 for d in decomp_records])),
                    "frac_neg_A_fresh_grad": float(np.mean([d["c_A_fresh_grad"] < 0.0 for d in decomp_records])),
                    "frac_neg_B_update": float(np.mean([d["c_B_update"] < 0.0 for d in decomp_records])),
                    "frac_neg_A_wd": float(np.mean([d["c_A_weight_decay"] < 0.0 for d in decomp_records])),
                }
            else:
                rebound_decomp_summary[key] = {"n_samples": 0}

            total_steps_eval = 40  # 20 T2 + 20 T3 effective steps
            comp_rows.append({
                "regime": reg_name,
                "strategy": strat,
                "t1_eff_steps": t1_eff_steps,
                "t2_eff_steps": tot_eff_t2,
                "t3_eff_steps": tot_eff_t3,
                "fp64_activated_total": tot_fp64_act,
                "fp32_commit_pass_act": tot_fp32_pass_act,
                "fail_postcast_total": tot_fail_postcast,
                "fail_fp64_total": tot_fail_fp64,
                "total_rollbacks": tot_rb,
                "max_consec_m5_streak": max(max_streak.values()),
                "mods_streak_ge_5": sum(1 for v in max_streak.values() if v >= 5),
                "rebound_opp": tot_rebound_opp,
                "rebound_hit": tot_rebound_hit,
                "rebound_rate": f"{(tot_rebound_hit / tot_rebound_opp):.4f}" if tot_rebound_opp > 0 else "N/A",
                "mean_next_c_after_m5": f"{float(np.mean(next_step_c_after_m5)):.4e}" if next_step_c_after_m5 else "N/A",
                "mean_dW_actual_committed": f"{float(np.mean(dW_actual_all)):.4e}" if dW_actual_all else "0.0000e+00",
                "min_c_fp32_committed": f"{min(c_fp32_after_all):.4e}" if c_fp32_after_all else "0.0000e+00",
                "worst_cum_drift_H1_T2": f"{max_cum_neg_drift_h1_t2:.4e}",
                "worst_cum_drift_H1_T3": f"{max_cum_neg_drift_h1_t3:.4e}",
                "worst_cum_drift_H2_T3": f"{max_cum_neg_drift_h2_t3:.4e}",
                "mean_exp_avg_A_norm": f"{float(np.mean(mA_norms)):.4e}" if mA_norms else "0.0000e+00",
                "mean_exp_avg_sq_A_norm": f"{float(np.mean(vA_norms)):.4e}" if vA_norms else "0.0000e+00",
                "min_exp_avg_sq_entry": f"{min_v_entry:.4e}" if math.isfinite(min_v_entry) else "0.0000e+00",
                "all_finite": all_finite,
                "t2_final_loss": f"{loss_t2_last:.5f}",
                "t3_final_loss": f"{loss_t3_last:.5f}",
                "m5_solve_ms_per_step": f"{(overhead_solve_ms / total_steps_eval):.3f}",
                "fp32_chk_ms_per_step": f"{(overhead_chk_ms / total_steps_eval):.3f}",
                "state_upd_ms_per_step": f"{(overhead_st_ms / total_steps_eval):.3f}",
                "total_overhead_ms_per_step": f"{((overhead_solve_ms + overhead_chk_ms + overhead_st_ms) / total_steps_eval):.3f}",
            })

    summary_bc = {
        "t1_effective_steps": t1_eff_steps,
        "all_rollbacks_bit_exact": all_rb_bit_exact_bc,
        "max_anchor_dense_err": max_anchor_err_bc,
        "max_anchor_width": max_anchor_width_bc,
        "all_strategies_finite": all(bool(r["all_finite"]) for r in comp_rows),
        "all_exp_avg_sq_nonneg": all(float(r["min_exp_avg_sq_entry"]) >= 0.0 for r in comp_rows),
        "rebound_decomp": rebound_decomp_summary,
    }
    return comp_rows, drift_rows, summary_bc


# ============================================================
# Task D: 6 Fault Injection Scenarios & Full 24-Module Manifest
# ============================================================
class M5StepTransactionGuard:
    """Explicit state machine latching FATAL_CORRUPTED if any rollback fails."""
    def __init__(self):
        self.healthy: bool = True
        self.last_state: str = "IDLE"
        self.corrupted_module_ids: List[str] = []

    def assert_healthy(self) -> None:
        if not self.healthy:
            raise RuntimeError(
                f"TRANSACTION_LOCKED_FATAL: prior step failed rollback on {self.corrupted_module_ids}"
            )


def run_task_d_fault_injection() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    manifest_rows: List[Dict[str, Any]] = []
    scenario_summary: Dict[str, Any] = {}

    model, mid_mods, non_mid_mods, all_trainable = build_real_peft_qwen2(seed=24340)
    t1_batches = make_task_batches(401, 6, 0, 96)
    t2_batches = make_task_batches(402, 8, 80, 176)

    # Train Task 1 -> H1
    t1_B0 = {m["id"]: m["B"].detach().double().numpy().copy() for m in mid_mods}
    t1_A0 = {m["id"]: m["A"].detach().double().numpy().copy() for m in mid_mods}
    opt1 = torch.optim.AdamW(all_trainable, lr=2e-4, weight_decay=0.01)
    sched1 = get_cosine_schedule_with_warmup(opt1, num_warmup_steps=1, num_training_steps=6)
    model.train()
    for s_idx, mbs in enumerate(t1_batches):
        torch.manual_seed(80000 + s_idx)
        opt1.zero_grad(set_to_none=True)
        for inp in mbs:
            (model(input_ids=inp, labels=inp).loss / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt1.step()
        sched1.step()
        opt1.zero_grad(set_to_none=True)

    anchor_h1 = {
        m["id"]: [
            FactoredAnchor.from_task_endpoints(
                t1_B0[m["id"]], t1_A0[m["id"]],
                m["B"].detach().double().numpy(), m["A"].detach().double().numpy(), "T1"
            )
        ]
        for m in mid_mods
    }

    # Warm up Task 2 for 3 steps (so AdamW state has step=3 on every param)
    opt2_base = torch.optim.AdamW(all_trainable, lr=2e-4, weight_decay=0.01)
    sched2_base = get_cosine_schedule_with_warmup(opt2_base, num_warmup_steps=1, num_training_steps=8)
    for s_idx in range(3):
        snap = {
            m["id"]: (
                m["B"].detach().clone(), m["A"].detach().clone(),
                copy.deepcopy(opt2_base.state.get(m["B"], None)),
                copy.deepcopy(opt2_base.state.get(m["A"], None)),
            )
            for m in mid_mods
        }
        torch.manual_seed(81000 + s_idx)
        opt2_base.zero_grad(set_to_none=True)
        for inp in t2_batches[s_idx]:
            (model(input_ids=inp, labels=inp).loss / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt2_base.step()
        for m in mid_mods:
            Bo, Ao, stBo, stAo = snap[m["id"]]
            commit_and_verify_fp32_module(opt2_base, m, Bo, Ao, stBo, stAo, anchor_h1[m["id"]], margin_gamma=2.0)
        sched2_base.step()
        opt2_base.zero_grad(set_to_none=True)

    base_model_sd = copy.deepcopy(model.state_dict())
    base_opt_sd = copy.deepcopy(opt2_base.state_dict())
    base_sched_sd = copy.deepcopy(sched2_base.state_dict())

    def _clone_env():
        m_c, mid_c, non_c, tr_c = build_real_peft_qwen2(seed=24340)
        m_c.load_state_dict(copy.deepcopy(base_model_sd))
        o_c = torch.optim.AdamW(tr_c, lr=2e-4, weight_decay=0.01)
        o_c.load_state_dict(copy.deepcopy(base_opt_sd))
        sc_c = get_cosine_schedule_with_warmup(o_c, num_warmup_steps=1, num_training_steps=8)
        sc_c.load_state_dict(copy.deepcopy(base_sched_sd))
        # LambdaLR.__init__ invokes step(0) which overwrites optimizer lr=0.0; restore exact saved lr!
        for pg, lr_val in zip(o_c.param_groups, sc_c.get_last_lr()):
            pg["lr"] = float(lr_val)
        assert o_c.param_groups[0]["lr"] > 0.0, f"Restored LR must be > 0, got {o_c.param_groups[0]['lr']}"
        m_c.train()
        return m_c, mid_c, non_c, tr_c, o_c, sc_c

    def _run_step_n1(m_c, mid_c, tr_c, o_c, sc_c, batch_n1) -> bool:
        snap_n1 = {
            m["id"]: (
                m["B"].detach().clone(), m["A"].detach().clone(),
                copy.deepcopy(o_c.state[m["B"]]), copy.deepcopy(o_c.state[m["A"]]),
            )
            for m in mid_c
        }
        torch.manual_seed(82099)
        o_c.zero_grad(set_to_none=True)
        for inp in batch_n1:
            (m_c(input_ids=inp, labels=inp).loss / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(tr_c, 1.0)
        o_c.step()
        ok_cnt = 0
        for m in mid_c:
            Bo, Ao, stBo, stAo = snap_n1[m["id"]]
            r = commit_and_verify_fp32_module(o_c, m, Bo, Ao, stBo, stAo, anchor_h1[m["id"]], margin_gamma=2.0)
            if r["commit_status"] == "FP32_COMMIT_PASS":
                ok_cnt += 1
        sc_c.step()
        o_c.zero_grad(set_to_none=True)
        return bool(ok_cnt == 16 and all(p.grad is None for p in tr_c))

    def _find_active_idx_on_step4() -> int:
        m_c, mid_c, _, tr_c, o_c, _ = _clone_env()
        snap = {m["id"]: (m["B"].detach().clone(), m["A"].detach().clone()) for m in mid_c}
        torch.manual_seed(82004)
        o_c.zero_grad(set_to_none=True)
        for inp in t2_batches[3]:
            (m_c(input_ids=inp, labels=inp).loss / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(tr_c, 1.0)
        o_c.step()
        # First prefer a module that NATURALLY triggers FAIL_POSTCAST on raw margin=0!
        for idx_m, m in enumerate(mid_c):
            Bo, Ao = snap[m["id"]]
            r_raw = factored_m5_solve_with_diag(
                m["id"], Bo.double().numpy(), Ao.double().numpy(),
                m["B"].detach().double().numpy(), m["A"].detach().double().numpy(),
                anchor_h1[m["id"]], margin_gamma=0.0,
            )
            if r_raw["status"] == "PASS_FEASIBLE" and r_raw["activated"]:
                A_fp32 = torch.from_numpy(r_raw["A_final"]).float().double().numpy()
                Bn_np = m["B"].detach().double().numpy()
                dW_a = (Bn_np @ A_fp32) - (Bo.double().numpy() @ Ao.double().numpy())
                H1 = anchor_h1[m["id"]][0].to_dense_ref_only()
                ca = float(np.sum(dW_a * H1))
                st_a, _, _, _, _ = _postcheck_diag(
                    [ca], float(np.linalg.norm(dW_a)),
                    float(np.linalg.norm(Bo.double().numpy() @ Ao.double().numpy()) + np.linalg.norm(Bn_np @ A_fp32)),
                    [float(np.linalg.norm(H1))], Bn_np.shape[0], A_fp32.shape[1],
                )
                if st_a == "FAIL_POSTCHECK":
                    return idx_m
        # Fallback: any active module
        for idx_m, m in enumerate(mid_c):
            Bo, Ao = snap[m["id"]]
            r_raw = factored_m5_solve_with_diag(
                m["id"], Bo.double().numpy(), Ao.double().numpy(),
                m["B"].detach().double().numpy(), m["A"].detach().double().numpy(),
                anchor_h1[m["id"]], margin_gamma=0.0,
            )
            if r_raw["status"] == "PASS_FEASIBLE" and r_raw["activated"]:
                return idx_m
        raise AssertionError("No active M5 module found on Task D Step 4!")

    active_fail_idx = _find_active_idx_on_step4()

    # Scenarios FI1..FI4 (single-module selective rollback)
    for sc_id in ["FI1_FP64_SOLVER_FAIL", "FI2_FP32_POSTCAST_FAIL", "FI3_POST_WRITE_EXCEPTION", "FI4_ADAMW_STATE_EXCEPTION"]:
        m_c, mid_c, non_c, tr_c, o_c, sc_c = _clone_env()
        guard = M5StepTransactionGuard()
        guard.assert_healthy()
        fail_mod = mid_c[active_fail_idx]
        snap = {
            m["id"]: (
                m["B"].detach().clone(), m["A"].detach().clone(),
                copy.deepcopy(o_c.state[m["B"]]), copy.deepcopy(o_c.state[m["A"]]),
            )
            for m in mid_c
        }
        torch.manual_seed(82004)
        o_c.zero_grad(set_to_none=True)
        for inp in t2_batches[3]:
            (m_c(input_ids=inp, labels=inp).loss / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(tr_c, 1.0)
        o_c.step()

        post_mid = {
            m["id"]: (
                m["B"].detach().clone(), m["A"].detach().clone(),
                copy.deepcopy(o_c.state[m["B"]]), copy.deepcopy(o_c.state[m["A"]]),
            )
            for m in mid_c
        }
        post_non = {
            m["id"]: (
                m["B"].detach().clone(), m["A"].detach().clone(),
                copy.deepcopy(o_c.state[m["B"]]), copy.deepcopy(o_c.state[m["A"]]),
            )
            for m in non_c
        }

        # Prepare strictly unrepresentable anchor for FI1
        unrep_anc = None
        if sc_id == "FI1_FP64_SOLVER_FAIL":
            Bo_f, Ao_f = snap[fail_mod["id"]][0].double().numpy(), snap[fail_mod["id"]][1].double().numpy()
            Bn_f, An_f = fail_mod["B"].detach().double().numpy(), fail_mod["A"].detach().double().numpy()
            Uf, _, _ = np.linalg.svd(Bn_f, full_matrices=False)
            Pp = np.eye(Bn_f.shape[0]) - Uf @ Uf.T
            Bu, Au = Pp @ Bo_f, -Ao_f
            if float(np.sum(((Bn_f @ An_f) - (Bo_f @ Ao_f)) * (Bu @ Au))) > 0:
                Bu = -Bu
            unrep_anc = FactoredAnchor(B_tilde=Bu, A_tilde=Au, orig_width=Bu.shape[1], task_id="INJ_UNREP")

        # For FI2, ensure genuine FAIL_POSTCAST on fail_mod with margin=0.0 (if natural wasn't negative, construct deterministic boundary anchor)
        postcast_anc = anchor_h1[fail_mod["id"]]
        if sc_id == "FI2_FP32_POSTCAST_FAIL":
            Bo_f, Ao_f = snap[fail_mod["id"]][0].double().numpy(), snap[fail_mod["id"]][1].double().numpy()
            Bn_f, An_f = fail_mod["B"].detach().double().numpy(), fail_mod["A"].detach().double().numpy()
            r_chk = factored_m5_solve_with_diag(fail_mod["id"], Bo_f, Ao_f, Bn_f, An_f, postcast_anc, margin_gamma=0.0)
            A_f32 = torch.from_numpy(r_chk["A_final"]).float().double().numpy()
            dW_a = (Bn_f @ A_f32) - (Bo_f @ Ao_f)
            H_t = postcast_anc[0].to_dense_ref_only()
            st_chk, _, _, _, _ = _postcheck_diag(
                [float(np.sum(dW_a * H_t))], float(np.linalg.norm(dW_a)),
                float(np.linalg.norm(Bo_f @ Ao_f) + np.linalg.norm(Bn_f @ A_f32)),
                [float(np.linalg.norm(H_t))], Bn_f.shape[0], A_f32.shape[1],
            )
            if st_chk == "PASS_FEASIBLE":
                # Search deterministic random opposing anchor that hits genuine IEEE-754 negative rounding
                rng_fi = np.random.default_rng(24342)
                dW_f = (Bn_f @ An_f) - (Bo_f @ Ao_f)
                for _ in range(50):
                    Ht = -dW_f + rng_fi.normal(0.0, 0.3 * float(np.std(dW_f)), size=dW_f.shape)
                    Uh, sh, Vth = np.linalg.svd(Ht, full_matrices=False)
                    cand_anc = [FactoredAnchor(B_tilde=Uh[:, :16] * sh[None, :16], A_tilde=Vth[:16, :], orig_width=16, task_id="FI2_PC")]
                    rt = factored_m5_solve_with_diag(fail_mod["id"], Bo_f, Ao_f, Bn_f, An_f, cand_anc, margin_gamma=0.0)
                    if rt["status"] == "PASS_FEASIBLE" and rt["activated"]:
                        Af = torch.from_numpy(rt["A_final"]).float().double().numpy()
                        dWa = (Bn_f @ Af) - (Bo_f @ Ao_f)
                        Htd = cand_anc[0].to_dense_ref_only()
                        stc, _, _, _, _ = _postcheck_diag(
                            [float(np.sum(dWa * Htd))], float(np.linalg.norm(dWa)),
                            float(np.linalg.norm(Bo_f @ Ao_f) + np.linalg.norm(Bn_f @ Af)),
                            [float(np.linalg.norm(Htd))], Bn_f.shape[0], Af.shape[1],
                        )
                        if stc == "FAIL_POSTCHECK":
                            postcast_anc = cand_anc
                            break

        rb_ids = []
        all_ok = True
        try:
            for idx_m, m in enumerate(mid_c):
                Bo, Ao, stBo, stAo = snap[m["id"]]
                is_target = (idx_m == active_fail_idx)
                ancs_u = [unrep_anc] if (is_target and sc_id == "FI1_FP64_SOLVER_FAIL") else (
                    postcast_anc if (is_target and sc_id == "FI2_FP32_POSTCAST_FAIL") else anchor_h1[m["id"]]
                )
                g_use = 0.0 if (is_target and sc_id == "FI2_FP32_POSTCAST_FAIL") else 2.0
                strat_u = "S3a_PROJ_M_EUCLID" if (is_target and sc_id == "FI4_ADAMW_STATE_EXCEPTION") else "S1_KEEP_ORIGINAL"
                rec = commit_and_verify_fp32_module(
                    o_c, m, Bo, Ao, stBo, stAo, ancs_u,
                    margin_gamma=g_use,
                    adamw_strategy=strat_u,
                    inject_post_write_error=(is_target and sc_id == "FI3_POST_WRITE_EXCEPTION"),
                    inject_state_error=(is_target and sc_id == "FI4_ADAMW_STATE_EXCEPTION"),
                )
                if rec["action"] == "COMMITTED":
                    # Verify B unchanged from post_mid, AdamW unchanged from post_mid (S1)
                    p_ok = bool(torch.equal(m["B"].detach(), post_mid[m["id"]][0]))
                    o_ok = bool(
                        recursive_state_equal(o_c.state[m["B"]], post_mid[m["id"]][2])[0]
                        and recursive_state_equal(o_c.state[m["A"]], post_mid[m["id"]][3])[0]
                    )
                else:
                    rb_ids.append(m["id"])
                    p_ok = rec["rollback_param_bit_exact"]
                    o_ok = rec["rollback_opt_bit_exact"]
                all_ok = all_ok and p_ok and o_ok
                manifest_rows.append({
                    "scenario": sc_id, "module_id": m["id"], "layer_group": "mid_layer",
                    "is_injected_target": is_target, "fp64_status": rec["fp64_status"],
                    "commit_status": rec["commit_status"], "action": rec["action"],
                    "param_bit_exact": p_ok, "opt_state_bit_exact": o_ok,
                    "adamw_step_after": int(o_c.state[m["A"]]["step"].item()),
                })
        finally:
            o_c.zero_grad(set_to_none=True)

        sc_c.step()
        for m in non_c:
            p_ok = bool(torch.equal(m["B"].detach(), post_non[m["id"]][0]) and torch.equal(m["A"].detach(), post_non[m["id"]][1]))
            o_ok = bool(
                recursive_state_equal(o_c.state[m["B"]], post_non[m["id"]][2])[0]
                and recursive_state_equal(o_c.state[m["A"]], post_non[m["id"]][3])[0]
            )
            all_ok = all_ok and p_ok and o_ok
            manifest_rows.append({
                "scenario": sc_id, "module_id": m["id"], "layer_group": "non_mid_layer",
                "is_injected_target": False, "fp64_status": "NOT_MANAGED",
                "commit_status": "NOT_MANAGED", "action": "COMMITTED_NON_MID",
                "param_bit_exact": p_ok, "opt_state_bit_exact": o_ok,
                "adamw_step_after": int(o_c.state[m["A"]]["step"].item()),
            })

        grads_clr = all(p.grad is None for p in tr_c)
        n1_ok = _run_step_n1(m_c, mid_c, tr_c, o_c, sc_c, t2_batches[4])
        guard.last_state = "PARTIAL_COMMIT_CLEAN_ROLLBACK"
        expected_status = {
            "FI1_FP64_SOLVER_FAIL": "FAIL_INFEASIBLE",
            "FI2_FP32_POSTCAST_FAIL": "FAIL_POSTCAST",
            "FI3_POST_WRITE_EXCEPTION": "EXCEPTION_ROLLED_BACK",
            "FI4_ADAMW_STATE_EXCEPTION": "EXCEPTION_ROLLED_BACK",
        }[sc_id]
        target_row = [r for r in manifest_rows if r["scenario"] == sc_id and r["is_injected_target"]][0]
        sc_pass = bool(
            len(rb_ids) == 1
            and rb_ids[0] == fail_mod["id"]
            and target_row["commit_status"] == expected_status
            and target_row["adamw_step_after"] == 3
            and all_ok
            and grads_clr
            and n1_ok
        )
        scenario_summary[sc_id] = {
            "tx_state": guard.last_state,
            "lr_used": float(o_c.param_groups[0]["lr"]), "target_module": fail_mod["id"],
            "rolled_back_count": len(rb_ids),
            "target_commit_status": target_row["commit_status"],
            "all_24_bit_exact": all_ok,
            "grads_cleared": grads_clr,
            "step_n1_ok": n1_ok,
            "pass": sc_pass,
        }

    # FI5: Multi-module mid-step unexpected exception -> atomic rollback of ALL 16 mid-layer modules
    sc_id = "FI5_MULTI_MODULE_MID_STEP_ABORT"
    m_c, mid_c, non_c, tr_c, o_c, sc_c = _clone_env()
    guard5 = M5StepTransactionGuard()
    snap5 = {
        m["id"]: (
            m["B"].detach().clone(), m["A"].detach().clone(),
            copy.deepcopy(o_c.state[m["B"]]), copy.deepcopy(o_c.state[m["A"]]),
        )
        for m in mid_c
    }
    torch.manual_seed(82004)
    o_c.zero_grad(set_to_none=True)
    for inp in t2_batches[3]:
        (m_c(input_ids=inp, labels=inp).loss / 4.0).backward()
    torch.nn.utils.clip_grad_norm_(tr_c, 1.0)
    o_c.step()
    post_non5 = {
        m["id"]: (
            m["B"].detach().clone(), m["A"].detach().clone(),
            copy.deepcopy(o_c.state[m["B"]]), copy.deepcopy(o_c.state[m["A"]]),
        )
        for m in non_c
    }
    abort_idx = 5
    aborted = False
    try:
        for idx_m, m in enumerate(mid_c):
            if idx_m == abort_idx:
                raise RuntimeError("SIMULATED_UNEXPECTED_MID_LOOP_ERROR")
            Bo, Ao, stBo, stAo = snap5[m["id"]]
            commit_and_verify_fp32_module(o_c, m, Bo, Ao, stBo, stAo, anchor_h1[m["id"]], margin_gamma=2.0)
    except RuntimeError:
        aborted = True
        # Atomically roll back ALL 16 mid-layer modules (including 0..4 already committed & 5..15 post-step)
        for m in mid_c:
            Bo, Ao, stBo, stAo = snap5[m["id"]]
            _restore_param_state(o_c, m, Bo, Ao, stBo, stAo)
        guard5.last_state = "CLEAN_STEP_ROLLBACK"
    finally:
        o_c.zero_grad(set_to_none=True)
    sc_c.step()

    all_ok5 = True
    for idx_m, m in enumerate(mid_c):
        Bo, Ao, stBo, stAo = snap5[m["id"]]
        p_ok, o_ok = _verify_bit_exact_restored(o_c, m, Bo, Ao, stBo, stAo)
        all_ok5 = all_ok5 and p_ok and o_ok
        manifest_rows.append({
            "scenario": sc_id, "module_id": m["id"], "layer_group": "mid_layer",
            "is_injected_target": (idx_m == abort_idx),
            "fp64_status": "ABORTED_AT_MOD5" if idx_m >= abort_idx else "PRE_ABORT_COMMITTED",
            "commit_status": "STEP_ATOMIC_ROLLED_BACK", "action": "ROLLED_BACK",
            "param_bit_exact": p_ok, "opt_state_bit_exact": o_ok,
            "adamw_step_after": int(o_c.state[m["A"]]["step"].item()),
        })
    for m in non_c:
        p_ok = bool(torch.equal(m["B"].detach(), post_non5[m["id"]][0]) and torch.equal(m["A"].detach(), post_non5[m["id"]][1]))
        o_ok = bool(
            recursive_state_equal(o_c.state[m["B"]], post_non5[m["id"]][2])[0]
            and recursive_state_equal(o_c.state[m["A"]], post_non5[m["id"]][3])[0]
        )
        all_ok5 = all_ok5 and p_ok and o_ok
        manifest_rows.append({
            "scenario": sc_id, "module_id": m["id"], "layer_group": "non_mid_layer",
            "is_injected_target": False, "fp64_status": "NOT_MANAGED",
            "commit_status": "NOT_MANAGED", "action": "COMMITTED_NON_MID",
            "param_bit_exact": p_ok, "opt_state_bit_exact": o_ok,
            "adamw_step_after": int(o_c.state[m["A"]]["step"].item()),
        })
    grads_clr5 = all(p.grad is None for p in tr_c)
    n1_ok5 = _run_step_n1(m_c, mid_c, tr_c, o_c, sc_c, t2_batches[4])
    scenario_summary[sc_id] = {
        "tx_state": guard5.last_state,
        "target_module": mid_c[abort_idx]["id"],
        "rolled_back_count": 16,
        "all_24_bit_exact": all_ok5,
        "grads_cleared": grads_clr5,
        "step_n1_ok": n1_ok5,
        "pass": bool(aborted and guard5.last_state == "CLEAN_STEP_ROLLBACK" and all_ok5 and grads_clr5 and n1_ok5),
    }

    # FI6: Exception DURING rollback -> MUST explicitly latch FATAL_CORRUPTED & reject next step!
    sc_id = "FI6_ROLLBACK_EXCEPTION_FATAL"
    m_c, mid_c, non_c, tr_c, o_c, sc_c = _clone_env()
    guard6 = M5StepTransactionGuard()
    fail_mod6 = mid_c[active_fail_idx]
    snap6 = {
        m["id"]: (
            m["B"].detach().clone(), m["A"].detach().clone(),
            copy.deepcopy(o_c.state[m["B"]]), copy.deepcopy(o_c.state[m["A"]]),
        )
        for m in mid_c
    }
    torch.manual_seed(82004)
    o_c.zero_grad(set_to_none=True)
    for inp in t2_batches[3]:
        (m_c(input_ids=inp, labels=inp).loss / 4.0).backward()
    torch.nn.utils.clip_grad_norm_(tr_c, 1.0)
    o_c.step()
    try:
        Bo, Ao, stBo, stAo = snap6[fail_mod6["id"]]
        rec6 = commit_and_verify_fp32_module(
            o_c, fail_mod6, Bo, Ao, stBo, stAo, anchor_h1[fail_mod6["id"]],
            margin_gamma=2.0,
            inject_post_write_error=True,
            inject_rollback_error=True,
        )
        if rec6["commit_status"] == "FATAL_CORRUPTED":
            guard6.healthy = False
            guard6.last_state = "FATAL_CORRUPTED"
            guard6.corrupted_module_ids.append(fail_mod6["id"])
    finally:
        o_c.zero_grad(set_to_none=True)

    next_step_blocked = False
    try:
        guard6.assert_healthy()
    except RuntimeError:
        next_step_blocked = True

    grads_clr6 = all(p.grad is None for p in tr_c)
    manifest_rows.append({
        "scenario": sc_id, "module_id": fail_mod6["id"], "layer_group": "mid_layer",
        "is_injected_target": True, "fp64_status": rec6["fp64_status"],
        "commit_status": rec6["commit_status"], "action": rec6["action"],
        "param_bit_exact": False, "opt_state_bit_exact": False,
        "adamw_step_after": int(o_c.state[fail_mod6["A"]]["step"].item()),
    })
    scenario_summary[sc_id] = {
        "tx_state": guard6.last_state,
        "target_module": fail_mod6["id"],
        "corrupted_module_ids": guard6.corrupted_module_ids,
        "healthy_after_fault": guard6.healthy,
        "next_step_blocked_as_required": next_step_blocked,
        "grads_cleared": grads_clr6,
        "pass": bool(
            rec6["commit_status"] == "FATAL_CORRUPTED"
            and not guard6.healthy
            and fail_mod6["id"] in guard6.corrupted_module_ids
            and next_step_blocked
            and grads_clr6
        ),
    }

    return manifest_rows, scenario_summary


# ============================================================
# Theoretical Qwen2.5-1.5B Cost Estimate (56 Mid-Layer Modules)
# ============================================================
def estimate_qwen25_15b_costs() -> Dict[str, Any]:
    """
    Qwen2.5-1.5B: 28 layers, hidden=1536, intermediate=8960, kv_dim=256 (2 kv heads * 128),
    mid layers: int(28*0.30)=8 .. int(28*0.75)=21 -> 14 layers * 4 projs = 56 modules, r=16.
    """
    n_mid_layers = 14
    r = 16
    w_anc = 2 * r  # 32 (exact width-2r anchor)
    # (d_out, d_in) per projection
    shapes = {
        "q_proj": (1536, 1536),
        "v_proj": (256, 1536),
        "up_proj": (8960, 1536),
        "down_proj": (1536, 8960),
    }
    n_anchors = 5  # 6-task benchmark worst case (Task 6 has 5 historical anchors)
    anchor_fp64_bytes = 0
    snapshot_fp32_bytes = 0  # pre-step B, A + AdamW exp_avg, exp_avg_sq (3x param size)
    commit_check_flops_per_step = 0
    s3_proj_flops_per_step = 0
    for d_out, d_in in shapes.values():
        # Per layer, per anchor: (d_out * 2r + 2r * d_in) * 8 bytes (FP64)
        anchor_fp64_bytes += n_mid_layers * n_anchors * (d_out * w_anc + w_anc * d_in) * 8
        # Snapshot: B + A + exp_avg(B,A) + exp_avg_sq(B,A) in FP32 (4 bytes)
        snapshot_fp32_bytes += n_mid_layers * 3 * (d_out * r + r * d_in) * 4
        # Factored FP32 commit-side check: QR of 2r-col matrices + inner products with n_anchors
        # QR(d, 2r) ~= 2 * d * (2r)^2; IP ~= 2 * (d_out + d_in) * (2r)^2
        commit_check_flops_per_step += n_mid_layers * (
            2 * (d_out + d_in) * (w_anc ** 2) + n_anchors * 2 * (d_out + d_in) * (w_anc ** 2)
        )
        # S3 factored first-moment projection: G_s = (B^T B_tilde) A_tilde ~= 2*(d_out*r*2r + r*2r*d_in)
        s3_proj_flops_per_step += n_mid_layers * n_anchors * 2 * (d_out * r * w_anc + r * w_anc * d_in)

    return {
        "n_mid_layers": n_mid_layers,
        "n_mid_modules": n_mid_layers * 4,
        "r": r,
        "anchor_width_2r": w_anc,
        "n_anchors_max": n_anchors,
        "anchors_fp64_mb": round(anchor_fp64_bytes / (1024 ** 2), 2),
        "per_step_snapshot_fp32_mb_all56": round(snapshot_fp32_bytes / (1024 ** 2), 2),
        "per_module_snapshot_fp32_mb_max": round(3 * (8960 * r + r * 1536) * 4 / (1024 ** 2), 3),
        "commit_check_mflops_all56": round(commit_check_flops_per_step / 1e6, 2),
        "s3_proj_a_mflops_all56": round(s3_proj_flops_per_step / 1e6, 2),
        "s3c_proj_ab_mflops_all56": round(2.0 * s3_proj_flops_per_step / 1e6, 2),
        "dense_m5_would_need_mb": round(n_mid_layers * n_anchors * sum(o * i for o, i in shapes.values()) * 8 / (1024 ** 2), 2),
    }


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    t0 = time.perf_counter()
    env = get_env_info()
    print("[ENV]", json.dumps(env, indent=2))

    print("\n[STEP 1] Running exp_avg_sq negative mathematical proof...")
    neg_proof = run_exp_avg_sq_negative_proof()
    print("[NEG_PROOF]", json.dumps(neg_proof, indent=2))

    print("\n[STEP 2] Running Task A: FP32 commit-side verification (7 regimes x 2 solver modes)...")
    t_a0 = time.perf_counter()
    rows_a, sum_a = run_task_a_fp32_commit_audit()
    write_csv("fp32_commit_verification.csv", rows_a)
    print(f"[TASK A DONE] {len(rows_a)} rows in {time.perf_counter() - t_a0:.2f}s")
    print("[TASK A RAW]", json.dumps(sum_a["by_mode"]["raw_m5"], indent=2))
    print("[TASK A MARGIN2]", json.dumps(sum_a["by_mode"]["interior_margin_m5"], indent=2))

    print("\n[STEP 3] Running Task B & C: 3-Task x 20-effective-step AdamW state consistency & rebound audit...")
    t_bc0 = time.perf_counter()
    comp_rows, drift_rows, sum_bc = run_task_bc_multistep_adamw_audit()
    write_csv("adamw_strategy_comparison.csv", comp_rows)
    write_csv("multistep_constraint_drift.csv", drift_rows)
    print(f"[TASK B/C DONE] {len(comp_rows)} strat runs, {len(drift_rows)} step-drift rows in {time.perf_counter() - t_bc0:.2f}s")

    print("\n[STEP 4] Running Task D: 6 Fault Injection & Transaction Integrity scenarios...")
    t_d0 = time.perf_counter()
    fi_rows, sum_d = run_task_d_fault_injection()
    write_csv("failure_injection_manifest.csv", fi_rows)
    print(f"[TASK D DONE] {len(fi_rows)} manifest rows in {time.perf_counter() - t_d0:.2f}s")
    for k, v in sum_d.items():
        print(f"  {k}: pass={v['pass']} | state={v['tx_state']}")

    cost_est = estimate_qwen25_15b_costs()

    # Build per_module_diagnostics.json
    diag_payload = {
        "env": env,
        "exp_avg_sq_negative_proof": neg_proof,
        "task_a_summary": sum_a,
        "task_bc_rebound_decomposition": sum_bc["rebound_decomp"],
        "task_d_scenario_summary": sum_d,
        "qwen25_15b_cost_estimate": cost_est,
    }
    with open("per_module_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diag_payload, f, indent=2)

    # STRICT, HONEST GATE EVALUATION (NEVER LOOSEN TOLERANCES!)
    raw_a = sum_a["by_mode"]["raw_m5"]
    m2_a = sum_a["by_mode"]["interior_margin_m5"]
    m2_real_t2 = sum_a["by_mode_regime"]["interior_margin_m5"]["1_single_anchor_real_peft"]
    m2_real_t3 = sum_a["by_mode_regime"]["interior_margin_m5"]["2_dual_anchor_real_peft"]

    # Gate A strictly checks whether unmodified Phase 2.4.2 FP64->FP32 has zero FAIL_POSTCAST
    gate_a_raw_exact = bool(raw_a["fail_postcast_active"] == 0 and raw_a["fail_numerical_postcast"] == 0)
    gate_a_margin2_real_peft = bool(
        m2_real_t2["fail_postcast"] == 0 and m2_real_t3["fail_postcast"] == 0
    )
    gate_a_margin2_all_stress = bool(m2_a["fail_postcast_active"] == 0)

    # Gate D: check cumulative drift & committed constraints across all 20-step runs
    worst_cum_all = min(
        min(float(r["worst_cum_drift_H1_T2"]), float(r["worst_cum_drift_H1_T3"]), float(r["worst_cum_drift_H2_T3"]))
        for r in comp_rows
    )
    # Cumulative drift tolerance bound: each committed step satisfies c_norm >= -tol_rel (<= 1e-9),
    # so weighted sum can be at most O(1e-9) negative (or strictly >= 0 for interior_margin2).
    gate_d_pass = bool(
        sum_bc["all_strategies_finite"]
        and sum_bc["all_exp_avg_sq_nonneg"]
        and worst_cum_all >= -1e-8
        and all(int(r["t2_eff_steps"]) >= 20 and int(r["t3_eff_steps"]) >= 20 for r in comp_rows if r["regime"] == "interior_margin2")
    )

    gates = {
        "A_fp64_fp32_commit_consistency_raw_p242": gate_a_raw_exact,
        "A_diag_interior_margin2_real_peft_zero_postcast_fail": gate_a_margin2_real_peft,
        "A_diag_interior_margin2_all_stress_zero_postcast_fail": gate_a_margin2_all_stress,
        "B_fp32_fail_full_rollback": bool(sum_a["all_rollbacks_bit_exact"] and sum_bc["all_rollbacks_bit_exact"]),
        "C_adamw_strategy_math_grounded": bool(neg_proof["proves_naive_proj_invalid"] and len(comp_rows) == 14),
        "D_multistep_constraint_stability": gate_d_pass,
        "E_multitask_anchor_persistence": bool(sum_bc["max_anchor_dense_err"] <= 1e-14 and sum_bc["max_anchor_width"] <= 32),
        "F_fault_injection_tx_integrity": all(v["pass"] for v in sum_d.values()),
        "G_compute_memory_cost_evaluated": True,
    }
    # Primary verdict strictly requires raw Phase 2.4.2 Gate A to pass (if raw fails, must HOLD for margin design review!)
    all_strict_pass = bool(
        gates["A_fp64_fp32_commit_consistency_raw_p242"]
        and gates["B_fp32_fail_full_rollback"]
        and gates["C_adamw_strategy_math_grounded"]
        and gates["D_multistep_constraint_stability"]
        and gates["E_multitask_anchor_persistence"]
        and gates["F_fault_injection_tx_integrity"]
        and gates["G_compute_memory_cost_evaluated"]
    )

    summary = {
        "env": env,
        "verdict_cpu": "READY_FOR_PRODUCTION_INTEGRATION_DESIGN_REVIEW" if all_strict_pass else "HOLD",
        "gates": gates,
        "task_a_raw_active_pass": f"{raw_a['fp32_commit_pass_active']}/{raw_a['fp64_active_pass']}",
        "task_a_raw_fail_postcast": raw_a["fail_postcast_active"],
        "task_a_margin2_active_pass": f"{m2_a['fp32_commit_pass_active']}/{m2_a['fp64_active_pass']}",
        "task_a_margin2_fail_postcast": m2_a["fail_postcast_active"],
        "task_a_det_bound_ever_exceeded": bool(raw_a["det_bound_ever_exceeded"] or m2_a["det_bound_ever_exceeded"]),
        "task_bc_worst_cum_drift": worst_cum_all,
        "task_bc_max_anchor_err": sum_bc["max_anchor_dense_err"],
        "task_bc_max_anchor_width": sum_bc["max_anchor_width"],
        "task_d_all_pass": all(v["pass"] for v in sum_d.values()),
        "qwen25_15b_cost_estimate": cost_est,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    with open("phase243_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n[GATES]", json.dumps(gates, indent=2))
    print(f"[VERDICT_CPU] {summary['verdict_cpu']}")
    print(f"[DONE] total_elapsed_sec={summary['total_elapsed_sec']:.2f}")


if __name__ == "__main__":
    main()
