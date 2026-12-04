#!/usr/bin/env python3
"""
Phase 2.3.14 — M5 Fail-Closed Verification & Constraint Postcheck Closure (CPU-only).
Standalone CPU transactional harness (NOT production train_loop4.py).
Covers:
  - Task 1: Strict QP fail-closed audit (7 scenarios: feasible, infeasible, non-PSD,
            NaN/Inf lam, unknown status, zero-projection violated, multi-constraint Farkas)
  - Task 2: Post-correction actual effective weight per-anchor recheck (8 scenarios:
            single/multi feasible, single/multi infeasible, near-tol boundary, tiny 1e-10,
            huge 1e+10, zero-corr-but-violated)
  - Task 3: Real multi-module transactional orchestration via M5TransactionalStepManager
            (6 failure scenarios x amsgrad=False/True = 12 cases, recursive full-state check)
  - Task 4: Per-module drift boundary audit on seed=2026/shifting_data routed through the
            strict fail-closed M5TransactionalStepManager (adds per-module max_viol, min_c_norm,
            qp_fail_count, postcheck_fail_count, rollback_count)
"""

import copy
import csv
import itertools
import json
import math
import platform
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

EPS_FP64 = float(np.finfo(np.float64).eps)
UNDERFLOW_FLOOR = 1e-300


def get_env_info() -> Dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": "NONE (CPU)",
        "eps_fp64": EPS_FP64,
    }


def recursive_state_equal(a: Any, b: Any, path: str = "root") -> Tuple[bool, str]:
    if type(a) is not type(b):
        return False, f"{path}: type mismatch ({type(a).__name__} vs {type(b).__name__})"
    if isinstance(a, torch.Tensor):
        if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
            return False, f"{path}: tensor meta mismatch"
        if not torch.equal(a, b):
            diff = float(torch.max(torch.abs(a - b)).item()) if a.numel() > 0 else 0.0
            return False, f"{path}: tensor values differ (max_diff={diff:.3e})"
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
        return False, f"{path}: scalar mismatch ({a!r} vs {b!r})"
    return True, "OK"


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
    K = np.asarray(K_raw, dtype=np.float64)
    b = np.asarray(b_raw, dtype=np.float64).reshape(-1)
    m = len(b)

    if K.shape != (m, m) or not np.all(np.isfinite(K)) or not np.all(np.isfinite(b)):
        return {"status": "FAIL_NUMERICAL", "lam": np.zeros(m), "obj": float("nan")}

    scale_K = float(np.max(np.abs(K))) if m > 0 else 0.0
    raw_sym_err = float(np.max(np.abs(K - K.T))) if m > 0 else 0.0
    if scale_K > 0.0 and raw_sym_err > sym_tol * scale_K:
        return {"status": "FAIL_NUMERICAL", "lam": np.zeros(m), "obj": float("nan")}

    K_sym = 0.5 * (K + K.T)
    eigs = np.linalg.eigvalsh(K_sym) if m > 0 else np.array([0.0])
    min_eig, max_eig = float(np.min(eigs)), float(np.max(eigs))
    if min_eig < -psd_tol * max(abs(max_eig), UNDERFLOW_FLOOR):
        return {"status": "FAIL_NON_PSD", "lam": np.zeros(m), "min_eig": min_eig, "obj": float("nan")}

    scale_b = float(np.linalg.norm(b))
    if scale_K <= UNDERFLOW_FLOOR:
        if np.all(b <= 0.0):
            return {"status": "PASS_FEASIBLE", "lam": np.zeros(m), "obj": 0.0}
        return {"status": "FAIL_INFEASIBLE", "lam": np.zeros(m), "obj": float("nan")}

    b_scale_eff = max(scale_b, UNDERFLOW_FLOOR)
    K_u, b_u = K_sym / scale_K, b / b_scale_eff

    candidates: List[np.ndarray] = [np.zeros(m, dtype=np.float64)]
    for sz in range(1, m + 1):
        for S in itertools.combinations(range(m), sz):
            idx = list(S)
            try:
                lam_S, _, _, _ = np.linalg.lstsq(K_u[np.ix_(idx, idx)], b_u[idx], rcond=1e-12)
            except np.linalg.LinAlgError:
                continue
            if np.all(np.isfinite(lam_S)) and np.all(lam_S >= -1e-9 * max(1.0, float(np.linalg.norm(lam_S)))):
                lam_full = np.zeros(m, dtype=np.float64)
                lam_full[idx] = np.maximum(lam_S, 0.0)
                candidates.append(lam_full)

    best_lam_u, best_obj_u = None, float("inf")
    for lam_u in candidates:
        grad_u = K_u @ lam_u - b_u
        lam_norm_u = float(np.linalg.norm(lam_u))
        scale_g_u = max(1.0, lam_norm_u)
        if (
            float(max(0.0, np.max(-lam_u))) <= 1e-9 * scale_g_u
            and float(max(0.0, np.max(-grad_u))) <= kkt_tol * scale_g_u
            and float(np.max(np.abs(lam_u * grad_u))) <= kkt_tol * scale_g_u * max(1.0, lam_norm_u)
        ):
            obj_u = float(0.5 * lam_u @ (K_u @ lam_u) - b_u @ lam_u)
            if best_lam_u is None or obj_u < best_obj_u - 1e-13 * max(1.0, abs(best_obj_u)):
                best_obj_u, best_lam_u = obj_u, lam_u

    if best_lam_u is None:
        return {"status": "FAIL_INFEASIBLE", "lam": np.zeros(m), "obj": float("nan")}

    lam_real = best_lam_u * (b_scale_eff / scale_K)
    obj_real = float(0.5 * lam_real @ (K_sym @ lam_real) - b @ lam_real)
    return {"status": "PASS_FEASIBLE", "lam": lam_real, "obj": obj_real}


# ============================================================
# Per-Anchor Scale-Grounded Effective-Weight Constraint Recheck (No 1.0 Floor)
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
        return "FAIL_POSTCHECK", []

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
                "anchor_idx": s_idx, "c_abs": float("nan"), "c_norm": float("nan"),
                "c_scale": float("nan"), "tol_rel": float("nan"), "tol_abs": float("nan"),
                "status": "FAIL_POSTCHECK",
            })
            overall = "FAIL_POSTCHECK"
            continue

        max_H = float(np.max(np.abs(H_s)))
        norm_H = float(np.linalg.norm(H_s))
        c_abs = float(np.sum(dW * H_s))

        if max_dW == 0.0 or max_H == 0.0:
            records.append({
                "anchor_idx": s_idx, "c_abs": 0.0, "c_norm": 0.0, "c_scale": 0.0,
                "tol_rel": 0.0, "tol_abs": 0.0, "status": "PASS_FEASIBLE",
            })
            continue

        c_scale = norm_dW * norm_H
        if norm_dW <= UNDERFLOW_FLOOR or norm_H <= UNDERFLOW_FLOOR or c_scale <= UNDERFLOW_FLOOR or not math.isfinite(c_scale):
            records.append({
                "anchor_idx": s_idx, "c_abs": c_abs, "c_norm": float("nan"),
                "c_scale": c_scale, "tol_rel": float("nan"), "tol_abs": float("nan"),
                "status": "FAIL_POSTCHECK",
            })
            overall = "FAIL_POSTCHECK"
            continue

        c_norm = c_abs / c_scale
        kappa_cancel = max(1.0, norm_W_sum / norm_dW)
        if kappa_cancel * EPS_FP64 > 1e-6:
            records.append({
                "anchor_idx": s_idx, "c_abs": c_abs, "c_norm": c_norm,
                "c_scale": c_scale, "tol_rel": float("nan"), "tol_abs": float("nan"),
                "status": "FAIL_POSTCHECK",
            })
            overall = "FAIL_POSTCHECK"
            continue

        tol_rel = min(1e-9, max(1e-12, 64.0 * EPS_FP64 * dim_factor * kappa_cancel))
        tol_abs = tol_rel * c_scale
        st = "PASS_FEASIBLE" if c_norm >= -tol_rel else "FAIL_POSTCHECK"
        if st != "PASS_FEASIBLE":
            overall = "FAIL_POSTCHECK"
        records.append({
            "anchor_idx": s_idx, "c_abs": c_abs, "c_norm": c_norm,
            "c_scale": c_scale, "tol_rel": tol_rel, "tol_abs": tol_abs,
            "status": st,
        })

    return overall, records


# ============================================================
# Fail-Closed M5 Step Solver + Independent Multi-Module Transactional Manager
# ============================================================
def m5_fail_closed_solve(
    B_old: np.ndarray,
    A_old: np.ndarray,
    B_new: np.ndarray,
    A_new: np.ndarray,
    H_list: List[np.ndarray],
    qp_solver_override: Optional[Callable[[np.ndarray, np.ndarray], Dict[str, Any]]] = None,
    delta_A_override: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    rank_rtol: float = 1e-12,
) -> Dict[str, Any]:
    """
    Strictly fail-closed M5 solver distinguishing:
      - PASS_FEASIBLE
      - FAIL_QP (non-PASS_FEASIBLE status, unknown status, non-finite lam, rank-0/unrep infeasibility)
      - FAIL_POSTCHECK (actual dW_final = B_new @ A_final - B_old @ A_old fails per-anchor recheck)
    """
    B_old = np.asarray(B_old, dtype=np.float64)
    A_old = np.asarray(A_old, dtype=np.float64)
    B_new = np.asarray(B_new, dtype=np.float64)
    A_new = np.asarray(A_new, dtype=np.float64)
    H_list = [np.asarray(H, dtype=np.float64) for H in H_list]
    m = len(H_list)

    pre_st, pre_recs = evaluate_per_anchor_postcheck(B_old, A_old, B_new, A_new, H_list)
    dW_cand = (B_new @ A_new) - (B_old @ A_old)
    cand_norm = float(np.linalg.norm(dW_cand))

    if pre_st == "PASS_FEASIBLE" and qp_solver_override is None and delta_A_override is None:
        return {
            "status": "PASS_FEASIBLE",
            "qp_raw_status": "NOT_NEEDED",
            "activated": False,
            "A_final": A_new.copy(),
            "cand_norm": cand_norm,
            "corr_norm": 0.0,
            "corr_ratio": 0.0,
            "pre_recs": pre_recs,
            "post_recs": pre_recs,
        }

    # Direct thin SVD of B_new
    U_b, s_b, Vt_b = np.linalg.svd(B_new, full_matrices=False)
    s_max = float(s_b[0]) if len(s_b) > 0 else 0.0
    if s_max <= UNDERFLOW_FLOOR:
        return {
            "status": "FAIL_QP",
            "qp_raw_status": "FAIL_RANK_DEFICIENT",
            "activated": False,
            "A_final": A_old.copy(),
            "cand_norm": cand_norm,
            "corr_norm": 0.0,
            "corr_ratio": 0.0,
            "pre_recs": pre_recs,
            "post_recs": pre_recs,
        }

    mask = s_b > rank_rtol * s_max
    U_r, s_r, Vt_r = U_b[:, mask], s_b[mask], Vt_b[mask, :]
    Z_list = [U_r.T @ H_s for H_s in H_list]
    z_norms = [float(np.linalg.norm(Z_s)) for Z_s in Z_list]
    h_norms = [float(np.linalg.norm(H_s)) for H_s in H_list]

    # Check if any violated anchor has zero projection onto col(B_new)
    for s_idx, rec in enumerate(pre_recs):
        if rec["status"] != "PASS_FEASIBLE":
            if h_norms[s_idx] > UNDERFLOW_FLOOR and z_norms[s_idx] <= 1e-12 * h_norms[s_idx]:
                return {
                    "status": "FAIL_QP",
                    "qp_raw_status": "FAIL_INFEASIBLE_ZERO_PROJ",
                    "activated": False,
                    "A_final": A_old.copy(),
                    "cand_norm": cand_norm,
                    "corr_norm": 0.0,
                    "corr_ratio": 0.0,
                    "pre_recs": pre_recs,
                    "post_recs": pre_recs,
                }

    active_idx = [i for i in range(m) if h_norms[i] > UNDERFLOW_FLOOR and z_norms[i] > 1e-12 * h_norms[i]]
    if not active_idx or cand_norm <= UNDERFLOW_FLOOR:
        return {
            "status": "FAIL_QP",
            "qp_raw_status": "FAIL_INFEASIBLE",
            "activated": False,
            "A_final": A_old.copy(),
            "cand_norm": cand_norm,
            "corr_norm": 0.0,
            "corr_ratio": 0.0,
            "pre_recs": pre_recs,
            "post_recs": pre_recs,
        }

    m_act = len(active_idx)
    Z_hat = [Z_list[i] / z_norms[i] for i in active_idx]
    K_hat = np.array([[float(np.sum(Z_hat[i] * Z_hat[j])) for j in range(m_act)] for i in range(m_act)])
    b_hat = np.array([-pre_recs[orig_i]["c_abs"] / (z_norms[orig_i] * cand_norm) for orig_i in active_idx])

    solver_fn = qp_solver_override if qp_solver_override is not None else solve_dual_qp_kkt_strict
    qp = solver_fn(K_hat, b_hat)
    qp_status = qp.get("status", "UNKNOWN")
    lam_hat = np.asarray(qp.get("lam", np.full(m_act, np.nan)), dtype=np.float64).reshape(-1)

    # STRICT FAIL-CLOSED GATE: ONLY explicit PASS_FEASIBLE + finite non-negative lam may proceed!
    if (
        qp_status != "PASS_FEASIBLE"
        or lam_hat.shape != (m_act,)
        or not np.all(np.isfinite(lam_hat))
        or np.any(lam_hat < -1e-9 * max(1.0, float(np.linalg.norm(lam_hat))))
    ):
        return {
            "status": "FAIL_QP",
            "qp_raw_status": str(qp_status) if np.all(np.isfinite(lam_hat)) else f"{qp_status}_NONFINITE_LAM",
            "activated": False,
            "A_final": A_old.copy(),
            "cand_norm": cand_norm,
            "corr_norm": 0.0,
            "corr_ratio": 0.0,
            "pre_recs": pre_recs,
            "post_recs": pre_recs,
        }

    Y_sum = sum((float(lam_hat[a_i]) * cand_norm) * Z_hat[a_i] for a_i in range(m_act))
    delta_A = Vt_r.T @ (Y_sum / s_r[:, None])
    if delta_A_override is not None:
        delta_A = delta_A_override(delta_A)

    if not np.all(np.isfinite(delta_A)):
        return {
            "status": "FAIL_QP",
            "qp_raw_status": "NONFINITE_DELTA_A",
            "activated": False,
            "A_final": A_old.copy(),
            "cand_norm": cand_norm,
            "corr_norm": 0.0,
            "corr_ratio": 0.0,
            "pre_recs": pre_recs,
            "post_recs": pre_recs,
        }

    A_final = A_new + delta_A
    corr_norm = float(np.linalg.norm(B_new @ delta_A))
    corr_ratio = corr_norm / cand_norm if cand_norm > UNDERFLOW_FLOOR else 0.0

    # MANDATORY POST-CORRECTION EFFECTIVE WEIGHT CONSTRAINT RECHECK
    post_st, post_recs = evaluate_per_anchor_postcheck(B_old, A_old, B_new, A_final, H_list)
    if post_st != "PASS_FEASIBLE":
        return {
            "status": "FAIL_POSTCHECK",
            "qp_raw_status": qp_status,
            "activated": False,
            "A_final": A_old.copy(),
            "cand_norm": cand_norm,
            "corr_norm": corr_norm,
            "corr_ratio": corr_ratio,
            "pre_recs": pre_recs,
            "post_recs": post_recs,
        }

    return {
        "status": "PASS_FEASIBLE",
        "qp_raw_status": qp_status,
        "activated": True,
        "A_final": A_final,
        "cand_norm": cand_norm,
        "corr_norm": corr_norm,
        "corr_ratio": corr_ratio,
        "pre_recs": pre_recs,
        "post_recs": post_recs,
    }


class M5TransactionalStepManager:
    """
    Standalone CPU multi-module transactional manager for a SINGLE shared AdamW optimizer.
    Snapshots per-module (B, A) and per-parameter opt.state[param] BEFORE opt.step(),
    applies fail-closed M5 per module AFTER opt.step(), and selectively rolls back ONLY
    failed modules' params and opt.state without touching committed modules.
    """

    def __init__(self, modules: List[Dict[str, Any]], optimizer: torch.optim.Optimizer):
        self.modules = modules
        self.optimizer = optimizer

    def snapshot_before_step(self) -> Dict[str, Any]:
        return {
            "B": [m["B"].detach().clone() for m in self.modules],
            "A": [m["A"].detach().clone() for m in self.modules],
            "state_B": [copy.deepcopy(self.optimizer.state.get(m["B"], None)) for m in self.modules],
            "state_A": [copy.deepcopy(self.optimizer.state.get(m["A"], None)) for m in self.modules],
        }

    def _restore_module(self, idx: int, snap: Dict[str, Any]) -> None:
        m = self.modules[idx]
        with torch.no_grad():
            m["B"].copy_(snap["B"][idx])
            m["A"].copy_(snap["A"][idx])
        if snap["state_B"][idx] is None:
            self.optimizer.state.pop(m["B"], None)
        else:
            self.optimizer.state[m["B"]] = copy.deepcopy(snap["state_B"][idx])
        if snap["state_A"][idx] is None:
            self.optimizer.state.pop(m["A"], None)
        else:
            self.optimizer.state[m["A"]] = copy.deepcopy(snap["state_A"][idx])

    def commit_or_rollback_after_step(
        self,
        snap: Dict[str, Any],
        H_all: List[List[np.ndarray]],
        qp_overrides: Optional[Dict[int, Callable]] = None,
        delta_overrides: Optional[Dict[int, Callable]] = None,
    ) -> List[Dict[str, Any]]:
        qp_overrides = qp_overrides or {}
        delta_overrides = delta_overrides or {}
        outcomes = []
        for idx, m in enumerate(self.modules):
            res = m5_fail_closed_solve(
                snap["B"][idx].numpy(),
                snap["A"][idx].numpy(),
                m["B"].detach().numpy(),
                m["A"].detach().numpy(),
                H_all[idx],
                qp_solver_override=qp_overrides.get(idx),
                delta_A_override=delta_overrides.get(idx),
            )
            if res["status"] == "PASS_FEASIBLE":
                with torch.no_grad():
                    m["A"].copy_(torch.from_numpy(res["A_final"]))
                res["rollback"] = False
            else:
                self._restore_module(idx, snap)
                res["rollback"] = True
            outcomes.append(res)
        self.optimizer.zero_grad(set_to_none=True)
        return outcomes


# ============================================================
# Task 1: QP Fail-Closed Audit (7 Scenarios)
# ============================================================
def run_task1_qp_fail_closed() -> List[Dict[str, Any]]:
    d_out, d_in, r = 24, 24, 6
    rows = []

    scenarios = [
        ("01_feasible_qp", "PASS_FEASIBLE", False),
        ("02_infeasible_qp", "FAIL_QP", True),
        ("03_non_psd_qp", "FAIL_QP", True),
        ("04_nan_inf_lam", "FAIL_QP", True),
        ("05_unknown_status", "FAIL_QP", True),
        ("06_zero_projection_violated", "FAIL_QP", True),
        ("07_multi_constraint_farkas", "FAIL_QP", True),
    ]

    for sc_name, exp_status, exp_rb in scenarios:
        torch.manual_seed(23141)
        rng = np.random.default_rng(23141)
        B = torch.nn.Parameter(torch.randn(d_out, r, dtype=torch.float64) * 0.2)
        A = torch.nn.Parameter(torch.randn(r, d_in, dtype=torch.float64) * 0.2)
        mods = [{"id": "mod0", "B": B, "A": A}]
        opt = torch.optim.AdamW([B, A], lr=1e-2)
        X = torch.randn(8, d_in, dtype=torch.float64)
        Y = torch.randn(8, d_out, dtype=torch.float64)

        # Warm-up step 1
        torch.nn.functional.mse_loss(X @ (B @ A).T, Y).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

        mgr = M5TransactionalStepManager(mods, opt)
        snap = mgr.snapshot_before_step()
        W_old = (snap["B"][0] @ snap["A"][0]).clone()

        # Step 2 candidate
        torch.nn.functional.mse_loss(X @ (B @ A).T, Y).backward()
        opt.step()

        Bn = B.detach().numpy()
        An = A.detach().numpy()
        Bo = snap["B"][0].numpy()
        Ao = snap["A"][0].numpy()
        dW_c = (Bn @ An) - (Bo @ Ao)
        U_n, _, _ = np.linalg.svd(Bn, full_matrices=False)
        P_n = U_n @ U_n.T
        P_perp = np.eye(d_out) - P_n

        H_rep = P_n @ (-dW_c + 0.4 * rng.standard_normal((d_out, d_in)) * np.linalg.norm(dW_c) / 24.0)
        H_list = [H_rep]
        qp_ovr = {}

        if sc_name == "02_infeasible_qp":
            qp_ovr[0] = lambda K, b: solve_dual_qp_kkt_strict(np.array([[0.0]]), np.array([1.0]))
        elif sc_name == "03_non_psd_qp":
            qp_ovr[0] = lambda K, b: solve_dual_qp_kkt_strict(np.array([[-1.0]]), np.array([-1.0]))
        elif sc_name == "04_nan_inf_lam":
            qp_ovr[0] = lambda K, b: {"status": "PASS_FEASIBLE", "lam": np.array([np.nan])}
        elif sc_name == "05_unknown_status":
            qp_ovr[0] = lambda K, b: {"status": "MYSTERY_STATUS", "lam": np.array([0.5])}
        elif sc_name == "06_zero_projection_violated":
            H_list = [P_perp @ (-dW_c)]
        elif sc_name == "07_multi_constraint_farkas":
            u_par = P_n @ rng.standard_normal((d_out, d_in)) * 0.05
            u_perp = P_perp @ (-dW_c)
            u_perp *= (3.0 * abs(float(np.sum(dW_c * u_par))) / max(1e-12, abs(float(np.sum(dW_c * u_perp)))) + 1.0)
            H_list = [u_par + u_perp, -u_par + u_perp]

        out = mgr.commit_or_rollback_after_step(snap, [H_list], qp_overrides=qp_ovr)[0]
        W_after = (B @ A).detach()

        if exp_rb:
            no_partial = (
                torch.equal(B.detach(), snap["B"][0])
                and torch.equal(A.detach(), snap["A"][0])
                and torch.equal(W_after, W_old)
                and recursive_state_equal(opt.state[B], snap["state_B"][0])[0]
                and recursive_state_equal(opt.state[A], snap["state_A"][0])[0]
            )
        else:
            no_partial = (not torch.equal(A.detach(), snap["A"][0]))

        indep_st, _ = evaluate_per_anchor_postcheck(Bo, Ao, B.detach().numpy(), A.detach().numpy(), H_list)
        passed = bool(out["status"] == exp_status and out["rollback"] == exp_rb and no_partial and indep_st == "PASS_FEASIBLE")
        rows.append({
            "scenario": sc_name,
            "expected_status": exp_status,
            "actual_status": out["status"],
            "qp_raw_status": out["qp_raw_status"],
            "rollback": out["rollback"],
            "bit_exact_no_partial_update": no_partial,
            "indep_committed_postcheck": indep_st,
            "passed": passed,
        })
    return rows


# ============================================================
# Task 2: Post-Correction Effective-Weight Recheck (8 Scenarios)
# ============================================================
def run_task2_postcheck_closure() -> List[Dict[str, Any]]:
    d_out, d_in, r = 24, 24, 6
    rows = []
    scenarios = [
        ("01_single_anchor_feasible", "PASS_FEASIBLE", False),
        ("02_multi_anchor_feasible", "PASS_FEASIBLE", False),
        ("03_single_anchor_infeasible", "FAIL_QP", True),
        ("04_multi_anchor_farkas_infeasible", "FAIL_QP", True),
        ("05_near_tol_boundary_violated", "FAIL_POSTCHECK", True),
        ("06_tiny_scale_1e10", "PASS_FEASIBLE", False),
        ("07_huge_scale_1e10", "PASS_FEASIBLE", False),
        ("08_zero_corr_but_violated", "FAIL_POSTCHECK", True),
    ]

    for sc_name, exp_status, exp_rb in scenarios:
        torch.manual_seed(23142)
        rng = np.random.default_rng(23142)
        scale = 1e-10 if sc_name == "06_tiny_scale_1e10" else (1e10 if sc_name == "07_huge_scale_1e10" else 1.0)
        B = torch.nn.Parameter(torch.randn(d_out, r, dtype=torch.float64) * 0.2 * scale)
        A = torch.nn.Parameter(torch.randn(r, d_in, dtype=torch.float64) * 0.2)
        mods = [{"id": "mod0", "B": B, "A": A}]
        opt = torch.optim.AdamW([B, A], lr=1e-2 * (scale if scale < 1.0 else 1.0))
        X = torch.randn(8, d_in, dtype=torch.float64)
        Y = torch.randn(8, d_out, dtype=torch.float64) * scale

        # Warm-up step 1
        torch.nn.functional.mse_loss((X @ (B @ A).T) / scale, Y / scale).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

        mgr = M5TransactionalStepManager(mods, opt)
        snap = mgr.snapshot_before_step()

        # Step 2 candidate
        torch.nn.functional.mse_loss((X @ (B @ A).T) / scale, Y / scale).backward()
        opt.step()

        Bo, Ao = snap["B"][0].numpy(), snap["A"][0].numpy()
        Bn, An = B.detach().numpy(), A.detach().numpy()
        dW_c = (Bn @ An) - (Bo @ Ao)
        U_n, _, _ = np.linalg.svd(Bn, full_matrices=False)
        P_n = U_n @ U_n.T
        P_perp = np.eye(d_out) - P_n

        H1 = P_n @ (-dW_c + 0.4 * rng.standard_normal((d_out, d_in)) * np.linalg.norm(dW_c) / 24.0)
        H2 = P_n @ (-0.7 * dW_c + 0.5 * rng.standard_normal((d_out, d_in)) * np.linalg.norm(dW_c) / 24.0)
        H_list = [H1]
        d_ovr = {}

        if sc_name == "02_multi_anchor_feasible":
            H_list = [H1, H2]
        elif sc_name == "03_single_anchor_infeasible":
            H_list = [P_perp @ (-dW_c)]
        elif sc_name == "04_multi_anchor_farkas_infeasible":
            u_par = P_n @ rng.standard_normal((d_out, d_in)) * 0.05
            u_perp = P_perp @ (-dW_c)
            u_perp *= (3.0 * abs(float(np.sum(dW_c * u_par))) / max(1e-12, abs(float(np.sum(dW_c * u_perp)))) + 1.0)
            H_list = [u_par + u_perp, -u_par + u_perp]
        elif sc_name == "05_near_tol_boundary_violated":
            # Shrink delta_A slightly (0.999999) so c_norm_after is ~ -1e-6 (just past tol_rel ~ 1e-11)
            d_ovr[0] = lambda dA: dA * 0.999999
        elif sc_name == "08_zero_corr_but_violated":
            d_ovr[0] = lambda dA: np.zeros_like(dA)

        out = mgr.commit_or_rollback_after_step(snap, [H_list], delta_overrides=d_ovr)[0]
        rb_exact = True
        if exp_rb:
            rb_exact = (
                torch.equal(B.detach(), snap["B"][0])
                and torch.equal(A.detach(), snap["A"][0])
                and recursive_state_equal(opt.state[B], snap["state_B"][0])[0]
                and recursive_state_equal(opt.state[A], snap["state_A"][0])[0]
            )
        indep_st, _ = evaluate_per_anchor_postcheck(Bo, Ao, B.detach().numpy(), A.detach().numpy(), H_list)

        min_pre_abs = min(x["c_abs"] for x in out["pre_recs"])
        min_pre_norm = min(x["c_norm"] for x in out["pre_recs"])
        min_post_abs = min(x["c_abs"] for x in out["post_recs"])
        min_post_norm = min(x["c_norm"] for x in out["post_recs"])
        passed = bool(out["status"] == exp_status and out["rollback"] == exp_rb and rb_exact and indep_st == "PASS_FEASIBLE")
        rows.append({
            "scenario": sc_name,
            "expected": exp_status,
            "actual": out["status"],
            "min_c_abs_before": f"{min_pre_abs:.3e}",
            "min_c_norm_before": f"{min_pre_norm:.5f}",
            "min_c_abs_after_cand": f"{min_post_abs:.3e}",
            "min_c_norm_after_cand": f"{min_post_norm:.3e}",
            "rollback": out["rollback"],
            "rollback_bit_exact": rb_exact,
            "indep_committed_postcheck": indep_st,
            "passed": passed,
        })
    return rows


# ============================================================
# Task 3: Real Multi-Module Transactional Regression via M5TransactionalStepManager
# ============================================================
def run_task3_real_multimodule_tx() -> List[Dict[str, Any]]:
    d_out, d_in, r = 20, 20, 4
    n_mod = 4
    scenarios = [
        ("01_first_module_fails", {0: "INFEASIBLE"}),
        ("02_middle_module_fails", {1: "INFEASIBLE"}),
        ("03_last_module_fails", {3: "INFEASIBLE"}),
        ("04_multi_consecutive_fail", {1: "INFEASIBLE", 2: "INFEASIBLE"}),
        ("05_qp_fail", {2: "QP_NON_PSD"}),
        ("06_postcheck_fail", {2: "POSTCHECK_ZERO_CORR"}),
    ]
    rows = []

    for amsgrad in [False, True]:
        for sc_name, fail_specs in scenarios:
            torch.manual_seed(23143)
            rng = np.random.default_rng(23143)
            mods = [
                {
                    "id": f"layer_{8+i}.q_proj",
                    "B": torch.nn.Parameter(torch.randn(d_out, r, dtype=torch.float64) * 0.2),
                    "A": torch.nn.Parameter(torch.randn(r, d_in, dtype=torch.float64) * 0.2),
                }
                for i in range(n_mod)
            ]
            opt = torch.optim.AdamW([p for m in mods for p in (m["B"], m["A"])], lr=1e-2, amsgrad=amsgrad)
            X = torch.randn(8, d_in, dtype=torch.float64)
            Ys = [torch.randn(8, d_out, dtype=torch.float64) for _ in range(n_mod)]

            # Warm-up step 1
            for i, m in enumerate(mods):
                torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Ys[i]).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

            mgr = M5TransactionalStepManager(mods, opt)
            snap = mgr.snapshot_before_step()

            # Step 2 candidate
            for i, m in enumerate(mods):
                torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Ys[i]).backward()
            opt.step()

            # Capture post-step optimizer state BEFORE selective rollback to verify committed modules stay untouched
            post_state_B = [copy.deepcopy(opt.state[m["B"]]) for m in mods]
            post_state_A = [copy.deepcopy(opt.state[m["A"]]) for m in mods]
            post_B = [m["B"].detach().clone() for m in mods]

            H_all = []
            qp_ovr, d_ovr = {}, {}
            for i, m in enumerate(mods):
                Bo, Ao = snap["B"][i].numpy(), snap["A"][i].numpy()
                Bn, An = m["B"].detach().numpy(), m["A"].detach().numpy()
                dW_c = (Bn @ An) - (Bo @ Ao)
                U_n, _, _ = np.linalg.svd(Bn, full_matrices=False)
                P_n = U_n @ U_n.T
                P_perp = np.eye(d_out) - P_n
                spec = fail_specs.get(i, "OK")
                if spec == "INFEASIBLE":
                    H_all.append([P_perp @ (-dW_c)])
                else:
                    H_all.append([P_n @ (-dW_c + 0.4 * rng.standard_normal((d_out, d_in)) * np.linalg.norm(dW_c) / 20.0)])
                    if spec == "QP_NON_PSD":
                        qp_ovr[i] = lambda K, b: solve_dual_qp_kkt_strict(np.array([[-1.0]]), np.array([-1.0]))
                    elif spec == "POSTCHECK_ZERO_CORR":
                        d_ovr[i] = lambda dA: np.zeros_like(dA)

            outcomes = mgr.commit_or_rollback_after_step(snap, H_all, qp_overrides=qp_ovr, delta_overrides=d_ovr)

            fail_ok, commit_ok, indep_ok = True, True, True
            for i, m in enumerate(mods):
                if i in fail_specs:
                    if not (
                        outcomes[i]["rollback"]
                        and torch.equal(m["B"].detach(), snap["B"][i])
                        and torch.equal(m["A"].detach(), snap["A"][i])
                        and recursive_state_equal(opt.state[m["B"]], snap["state_B"][i])[0]
                        and recursive_state_equal(opt.state[m["A"]], snap["state_A"][i])[0]
                    ):
                        fail_ok = False
                else:
                    if not (
                        (not outcomes[i]["rollback"])
                        and torch.equal(m["B"].detach(), post_B[i])
                        and (not torch.equal(m["A"].detach(), snap["A"][i]))
                        and recursive_state_equal(opt.state[m["B"]], post_state_B[i])[0]
                        and recursive_state_equal(opt.state[m["A"]], post_state_A[i])[0]
                    ):
                        commit_ok = False
                st_c, _ = evaluate_per_anchor_postcheck(
                    snap["B"][i].numpy(), snap["A"][i].numpy(),
                    m["B"].detach().numpy(), m["A"].detach().numpy(), H_all[i]
                )
                if st_c != "PASS_FEASIBLE":
                    indep_ok = False

            grads_cleared = all(m["A"].grad is None and m["B"].grad is None for m in mods)
            passed = bool(fail_ok and commit_ok and indep_ok and grads_cleared)
            rows.append({
                "amsgrad": amsgrad,
                "scenario": sc_name,
                "n_failed": len(fail_specs),
                "n_committed": n_mod - len(fail_specs),
                "fail_A_B_and_opt_exact": fail_ok,
                "commit_A_B_and_opt_retained": commit_ok,
                "indep_all_postcheck_pass": indep_ok,
                "grads_cleared": grads_cleared,
                "passed": passed,
            })
    return rows


# ============================================================
# Task 4: Per-Module Drift Boundary Audit Through Fail-Closed M5TransactionalStepManager
# ============================================================
def run_task4_drift_with_fail_closed() -> List[Dict[str, Any]]:
    seed = 2026
    d_out, d_in, r = 20, 20, 4
    n_mod = 4
    n_steps = 200
    angles_deg = [30.0, 120.0, 150.0]

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 100)

    mods = []
    for m_i in range(n_mod):
        U_m, _, Vt_m = np.linalg.svd(rng.standard_normal((d_out, r)), full_matrices=False)
        B_init = torch.nn.Parameter(torch.from_numpy(U_m @ np.diag(np.full(r, 0.25)) @ Vt_m))
        A_init = torch.nn.Parameter(torch.from_numpy(rng.standard_normal((r, d_in)) * 0.2))
        mods.append({"id": f"layer_{8+m_i}.q_proj", "B": B_init, "A": A_init})

    opt = torch.optim.AdamW([p for m in mods for p in (m["B"], m["A"])], lr=5e-3, weight_decay=1e-2)
    mgr = M5TransactionalStepManager(mods, opt)

    _ = torch.from_numpy(rng.standard_normal((16, d_in)) * 0.5)
    W_stars = [torch.from_numpy(rng.standard_normal((d_out, d_in)) * 0.3) for _ in range(n_mod)]
    rng_eval = np.random.default_rng(999000 + seed)
    X_eval = torch.from_numpy(rng_eval.standard_normal((64, d_in)) * 0.5)
    Y_eval = [X_eval @ W_stars[m_i].T for m_i in range(n_mod)]

    H_all = []
    for m_i in range(n_mod):
        W0 = (mods[m_i]["B"] @ mods[m_i]["A"]).detach().numpy()
        d_dir = W_stars[m_i].numpy() - W0
        d_dir /= max(1e-12, float(np.linalg.norm(d_dir)))
        U_b, _, _ = np.linalg.svd(mods[m_i]["B"].detach().numpy(), full_matrices=False)
        P_b = U_b @ U_b.T
        d_rep = P_b @ d_dir
        d_rep /= max(1e-12, float(np.linalg.norm(d_rep)))
        Hs = []
        for ang in angles_deg:
            rad = math.radians(ang)
            orth = P_b @ rng.standard_normal((d_out, d_in))
            orth -= float(np.sum(orth * d_rep)) * d_rep
            orth /= max(1e-12, float(np.linalg.norm(orth)))
            Hs.append(math.cos(rad) * d_rep + math.sin(rad) * orth)
        H_all.append(Hs)

    def _mod_eval(m_i: int) -> float:
        with torch.no_grad():
            return float(torch.nn.functional.mse_loss(X_eval @ (mods[m_i]["B"] @ mods[m_i]["A"]).T, Y_eval[m_i]).item())

    init_eval = [_mod_eval(i) for i in range(n_mod)]
    init_W = [float(torch.linalg.norm(mods[i]["B"] @ mods[i]["A"]).item()) for i in range(n_mod)]
    init_A = [float(torch.linalg.norm(mods[i]["A"]).item()) for i in range(n_mod)]
    init_B = [float(torch.linalg.norm(mods[i]["B"]).item()) for i in range(n_mod)]

    qp_fails = [0] * n_mod
    post_fails = [0] * n_mod
    rollbacks = [0] * n_mod
    max_viol_abs = [0.0] * n_mod
    min_c_norm = [float("inf")] * n_mod
    silent_viols = [0] * n_mod

    for step in range(1, n_steps + 1):
        X_cur = torch.from_numpy(rng.standard_normal((16, d_in)) * 0.5)
        Y_cur = [X_cur @ W_stars[m_i].T for m_i in range(n_mod)]
        snap = mgr.snapshot_before_step()
        for m_i in range(n_mod):
            torch.nn.functional.mse_loss(X_cur @ (mods[m_i]["B"] @ mods[m_i]["A"]).T, Y_cur[m_i]).backward()
        opt.step()

        outcomes = mgr.commit_or_rollback_after_step(snap, H_all)
        for m_i, out in enumerate(outcomes):
            if out["status"] == "FAIL_QP":
                qp_fails[m_i] += 1
            elif out["status"] == "FAIL_POSTCHECK":
                post_fails[m_i] += 1
            if out["rollback"]:
                rollbacks[m_i] += 1
            st_c, recs_c = evaluate_per_anchor_postcheck(
                snap["B"][m_i].numpy(), snap["A"][m_i].numpy(),
                mods[m_i]["B"].detach().numpy(), mods[m_i]["A"].detach().numpy(), H_all[m_i]
            )
            if st_c != "PASS_FEASIBLE":
                silent_viols[m_i] += 1
            for r_c in recs_c:
                max_viol_abs[m_i] = max(max_viol_abs[m_i], max(0.0, -r_c["c_abs"]))
                min_c_norm[m_i] = min(min_c_norm[m_i], r_c["c_norm"])

    rows = []
    for m_i in range(n_mod):
        a_f = float(torch.linalg.norm(mods[m_i]["A"]).item())
        b_f = float(torch.linalg.norm(mods[m_i]["B"]).item())
        w_f = float(torch.linalg.norm(mods[m_i]["B"] @ mods[m_i]["A"]).item())
        ev_f = _mod_eval(m_i)
        rows.append({
            "module_id": mods[m_i]["id"],
            "n_steps": n_steps,
            "qp_fail_count": qp_fails[m_i],
            "postcheck_fail_count": post_fails[m_i],
            "rollback_count": rollbacks[m_i],
            "silent_violations": silent_viols[m_i],
            "max_constraint_viol_abs": f"{max_viol_abs[m_i]:.3e}",
            "min_c_norm_after": f"{min_c_norm[m_i]:.3e}",
            "init_A_norm": round(init_A[m_i], 4),
            "final_A_norm": round(a_f, 4),
            "init_B_norm": round(init_B[m_i], 4),
            "final_B_norm": round(b_f, 4),
            "final_AB_ratio": round(a_f / max(b_f, 1e-12), 3),
            "init_W_eff_norm": round(init_W[m_i], 4),
            "final_W_eff_norm": round(w_f, 4),
            "init_eval_loss": round(init_eval[m_i], 5),
            "final_eval_loss": round(ev_f, 5),
            "eval_delta": round(ev_f - init_eval[m_i], 5),
        })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    print("[ENV]", json.dumps(get_env_info(), indent=2))

    t1 = run_task1_qp_fail_closed()
    with open("task1_qp_fail_closed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t1[0].keys()))
        w.writeheader()
        w.writerows(t1)
    print(f"[TASK1 QP FAIL-CLOSED] pass={sum(x['passed'] for x in t1)}/{len(t1)}")

    t2 = run_task2_postcheck_closure()
    with open("task2_postcheck_closure.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t2[0].keys()))
        w.writeheader()
        w.writerows(t2)
    print(f"[TASK2 POSTCHECK CLOSURE] pass={sum(x['passed'] for x in t2)}/{len(t2)}")

    t3 = run_task3_real_multimodule_tx()
    with open("task3_real_multimodule_tx.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t3[0].keys()))
        w.writeheader()
        w.writerows(t3)
    print(f"[TASK3 REAL MULTIMODULE TX] pass={sum(x['passed'] for x in t3)}/{len(t3)}")

    t4 = run_task4_drift_with_fail_closed()
    with open("task4_drift_fail_closed_per_module.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t4[0].keys()))
        w.writeheader()
        w.writerows(t4)
    print(
        f"[TASK4 DRIFT FAIL-CLOSED] modules={len(t4)} "
        f"total_qp_fails={sum(x['qp_fail_count'] for x in t4)} "
        f"total_post_fails={sum(x['postcheck_fail_count'] for x in t4)} "
        f"total_rollbacks={sum(x['rollback_count'] for x in t4)} "
        f"total_silent_viol={sum(x['silent_violations'] for x in t4)}"
    )

    print(f"[DONE] total_elapsed_sec={time.perf_counter() - t0:.2f}")


if __name__ == "__main__":
    main()
