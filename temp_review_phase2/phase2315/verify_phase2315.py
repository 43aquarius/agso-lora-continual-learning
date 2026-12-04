#!/usr/bin/env python3
"""
Phase 2.3.15 — Exception-Safe Fail-Closed Transaction Audit (CPU-only).
Standalone CPU transactional harness (NOT production train_loop4.py).
Single consistent transaction policy: PER_MODULE_ISOLATED_EXCEPTION_SAFE
(except pre-loop post-opt.step() failure which rolls back all modules before any commit).
Covers:
  - Task 1: QP Solver Exception & Malformed-Return Fail-Closed (9 cases)
  - Task 2: Numerical Operation Exceptions (SVD, lstsq, delta_A, postcheck, NaN/Inf, dim error, manager-escape = 7 cases)
  - Task 3: Multi-Module Exception Transactions + Next-Step Recovery (8 scenarios)
  - Task 4: Gradient Accumulation Exception Boundaries (pre-opt.step, post-opt.step, mid-M5, last-M5, baseline = 5 scenarios)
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


class CustomQPException(Exception):
    """Custom exception for Task 1/3 fault injection."""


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
# Core Dual QP Solver (with optional lstsq_fn injection for Task 2)
# ============================================================
def solve_dual_qp_kkt_strict(
    K_raw: np.ndarray,
    b_raw: np.ndarray,
    sym_tol: float = 1e-8,
    psd_tol: float = 1e-10,
    kkt_tol: float = 1e-8,
    lstsq_fn: Optional[Callable] = None,
) -> Dict[str, Any]:
    K = np.asarray(K_raw, dtype=np.float64)
    b = np.asarray(b_raw, dtype=np.float64).reshape(-1)
    m = len(b)

    if K.shape != (m, m) or not np.all(np.isfinite(K)) or not np.all(np.isfinite(b)):
        return {"status": "FAIL_NUMERICAL", "lam": np.zeros(m), "obj": float("nan")}

    scale_K = float(np.max(np.abs(K))) if m > 0 else 0.0
    if scale_K > 0.0 and float(np.max(np.abs(K - K.T))) > sym_tol * scale_K:
        return {"status": "FAIL_NUMERICAL", "lam": np.zeros(m), "obj": float("nan")}

    K_sym = 0.5 * (K + K.T)
    eigs = np.linalg.eigvalsh(K_sym) if m > 0 else np.array([0.0])
    min_eig, max_eig = float(np.min(eigs)), float(np.max(eigs))
    if min_eig < -psd_tol * max(abs(max_eig), UNDERFLOW_FLOOR):
        return {"status": "FAIL_NON_PSD", "lam": np.zeros(m), "obj": float("nan")}

    scale_b = float(np.linalg.norm(b))
    if scale_K <= UNDERFLOW_FLOOR:
        if np.all(b <= 0.0):
            return {"status": "PASS_FEASIBLE", "lam": np.zeros(m), "obj": 0.0}
        return {"status": "FAIL_INFEASIBLE", "lam": np.zeros(m), "obj": float("nan")}

    b_scale_eff = max(scale_b, UNDERFLOW_FLOOR)
    K_u, b_u = K_sym / scale_K, b / b_scale_eff
    _lstsq = lstsq_fn if lstsq_fn is not None else np.linalg.lstsq

    candidates: List[np.ndarray] = [np.zeros(m, dtype=np.float64)]
    for sz in range(1, m + 1):
        for S in itertools.combinations(range(m), sz):
            idx = list(S)
            lam_S, _, _, _ = _lstsq(K_u[np.ix_(idx, idx)], b_u[idx], rcond=1e-12)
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
        if H_s.shape != dW.shape:
            raise ValueError(f"Anchor {s_idx} shape {H_s.shape} != dW shape {dW.shape}")
        if not np.all(np.isfinite(H_s)):
            records.append({"anchor_idx": s_idx, "c_abs": float("nan"), "c_norm": float("nan"), "status": "FAIL_POSTCHECK"})
            overall = "FAIL_POSTCHECK"
            continue
        max_H = float(np.max(np.abs(H_s)))
        norm_H = float(np.linalg.norm(H_s))
        c_abs = float(np.sum(dW * H_s))
        if max_dW == 0.0 or max_H == 0.0:
            records.append({"anchor_idx": s_idx, "c_abs": 0.0, "c_norm": 0.0, "status": "PASS_FEASIBLE"})
            continue
        c_scale = norm_dW * norm_H
        if norm_dW <= UNDERFLOW_FLOOR or norm_H <= UNDERFLOW_FLOOR or c_scale <= UNDERFLOW_FLOOR or not math.isfinite(c_scale):
            records.append({"anchor_idx": s_idx, "c_abs": c_abs, "c_norm": float("nan"), "status": "FAIL_POSTCHECK"})
            overall = "FAIL_POSTCHECK"
            continue
        c_norm = c_abs / c_scale
        kappa_cancel = max(1.0, norm_W_sum / norm_dW)
        if kappa_cancel * EPS_FP64 > 1e-6:
            records.append({"anchor_idx": s_idx, "c_abs": c_abs, "c_norm": c_norm, "status": "FAIL_POSTCHECK"})
            overall = "FAIL_POSTCHECK"
            continue
        tol_rel = min(1e-9, max(1e-12, 64.0 * EPS_FP64 * dim_factor * kappa_cancel))
        st = "PASS_FEASIBLE" if c_norm >= -tol_rel else "FAIL_POSTCHECK"
        if st != "PASS_FEASIBLE":
            overall = "FAIL_POSTCHECK"
        records.append({"anchor_idx": s_idx, "c_abs": c_abs, "c_norm": c_norm, "status": st})
    return overall, records


# ============================================================
# Exception-Safe Fail-Closed M5 Solver & Transactional Manager
# ============================================================
def _fail_record(
    status: str,
    stage: str,
    exc_type: str,
    exc_msg: str,
    module_id: str,
    A_old: np.ndarray,
) -> Dict[str, Any]:
    return {
        "status": status,
        "module_id": module_id,
        "exception_stage": stage,
        "exception_type": exc_type,
        "exception_msg": exc_msg,
        "activated": False,
        "A_final": A_old.copy(),
    }


def m5_exception_safe_solve(
    module_id: str,
    B_old: np.ndarray,
    A_old: np.ndarray,
    B_new: np.ndarray,
    A_new: np.ndarray,
    H_list: List[np.ndarray],
    qp_solver_override: Optional[Callable] = None,
    svd_override: Optional[Callable] = None,
    delta_A_override: Optional[Callable] = None,
    postcheck_override: Optional[Callable] = None,
    rank_rtol: float = 1e-12,
) -> Dict[str, Any]:
    B_old = np.asarray(B_old, dtype=np.float64)
    A_old = np.asarray(A_old, dtype=np.float64)
    B_new = np.asarray(B_new, dtype=np.float64)
    A_new = np.asarray(A_new, dtype=np.float64)
    H_list = [np.asarray(H, dtype=np.float64) for H in H_list]
    m = len(H_list)

    # Stage 1: Pre-check
    try:
        pre_st, pre_recs = evaluate_per_anchor_postcheck(B_old, A_old, B_new, A_new, H_list)
        dW_cand = (B_new @ A_new) - (B_old @ A_old)
        cand_norm = float(np.linalg.norm(dW_cand))
    except Exception as exc:
        return _fail_record("FAIL_NUMERICAL_EXCEPTION", "PRECHECK", type(exc).__name__, str(exc), module_id, A_old)

    if (
        pre_st == "PASS_FEASIBLE"
        and qp_solver_override is None
        and svd_override is None
        and delta_A_override is None
        and postcheck_override is None
    ):
        return {
            "status": "PASS_FEASIBLE",
            "module_id": module_id,
            "exception_stage": "NONE",
            "exception_type": "NONE",
            "exception_msg": "",
            "activated": False,
            "A_final": A_new.copy(),
        }

    # Stage 2: Direct SVD of B_new
    try:
        _svd = svd_override if svd_override is not None else (lambda M: np.linalg.svd(M, full_matrices=False))
        U_b, s_b, Vt_b = _svd(B_new)
    except Exception as exc:
        return _fail_record("FAIL_NUMERICAL_EXCEPTION", "SVD", type(exc).__name__, str(exc), module_id, A_old)

    s_max = float(s_b[0]) if len(s_b) > 0 else 0.0
    if s_max <= UNDERFLOW_FLOOR:
        return _fail_record("FAIL_QP", "RANK_CHECK", "RankDeficient", "B_new has rank 0", module_id, A_old)

    mask = s_b > rank_rtol * s_max
    U_r, s_r, Vt_r = U_b[:, mask], s_b[mask], Vt_b[mask, :]

    # Stage 3: Build normalized Dual QP
    try:
        Z_list = [U_r.T @ H_s for H_s in H_list]
        z_norms = [float(np.linalg.norm(Z_s)) for Z_s in Z_list]
        h_norms = [float(np.linalg.norm(H_s)) for H_s in H_list]
        for s_idx, rec in enumerate(pre_recs):
            if rec["status"] != "PASS_FEASIBLE" and h_norms[s_idx] > UNDERFLOW_FLOOR and z_norms[s_idx] <= 1e-12 * h_norms[s_idx]:
                return _fail_record("FAIL_QP", "PROJECTION", "InfeasibleZeroProj", "B_new^T H_s == 0", module_id, A_old)

        active_idx = [i for i in range(m) if h_norms[i] > UNDERFLOW_FLOOR and z_norms[i] > 1e-12 * h_norms[i]]
        if not active_idx or cand_norm <= UNDERFLOW_FLOOR:
            return _fail_record("FAIL_QP", "QP_BUILD", "Infeasible", "No representable active anchors", module_id, A_old)

        m_act = len(active_idx)
        Z_hat = [Z_list[i] / z_norms[i] for i in active_idx]
        K_hat = np.array([[float(np.sum(Z_hat[i] * Z_hat[j])) for j in range(m_act)] for i in range(m_act)])
        b_hat = np.array([-pre_recs[orig_i]["c_abs"] / (z_norms[orig_i] * cand_norm) for orig_i in active_idx])
    except Exception as exc:
        return _fail_record("FAIL_NUMERICAL_EXCEPTION", "QP_BUILD", type(exc).__name__, str(exc), module_id, A_old)

    # Stage 4: QP Solve (strict try/except + schema/type/shape/finite validation)
    try:
        solver_fn = qp_solver_override if qp_solver_override is not None else solve_dual_qp_kkt_strict
        qp = solver_fn(K_hat, b_hat)
    except Exception as exc:
        return _fail_record("FAIL_QP_EXCEPTION", "QP_SOLVE", type(exc).__name__, str(exc), module_id, A_old)

    if not isinstance(qp, dict):
        return _fail_record("FAIL_QP_MALFORMED", "QP_VALIDATE", type(qp).__name__, f"Expected dict, got {type(qp).__name__}", module_id, A_old)
    if "status" not in qp or "lam" not in qp:
        return _fail_record("FAIL_QP_MALFORMED", "QP_VALIDATE", "KeyError", f"Missing keys in {list(qp.keys())}", module_id, A_old)
    if qp["status"] != "PASS_FEASIBLE":
        return _fail_record("FAIL_QP", "QP_VALIDATE", "QPStatusFail", str(qp["status"]), module_id, A_old)

    try:
        lam_hat = np.asarray(qp["lam"], dtype=np.float64).reshape(-1)
    except Exception as exc:
        return _fail_record("FAIL_QP_MALFORMED", "QP_VALIDATE", type(exc).__name__, str(exc), module_id, A_old)

    if lam_hat.shape != (m_act,) or not np.all(np.isfinite(lam_hat)) or np.any(lam_hat < -1e-9 * max(1.0, float(np.linalg.norm(lam_hat)))):
        return _fail_record(
            "FAIL_QP_MALFORMED", "QP_VALIDATE", "InvalidMultiplier",
            f"shape={lam_hat.shape}, expected=({m_act},), finite={bool(np.all(np.isfinite(lam_hat)))}",
            module_id, A_old,
        )

    # Stage 5: delta_A reconstruction
    try:
        Y_sum = sum((float(lam_hat[a_i]) * cand_norm) * Z_hat[a_i] for a_i in range(m_act))
        delta_A = Vt_r.T @ (Y_sum / s_r[:, None])
        if delta_A_override is not None:
            delta_A = delta_A_override(delta_A)
        if not np.all(np.isfinite(delta_A)):
            return _fail_record("FAIL_NUMERICAL_EXCEPTION", "DELTA_A", "NonFiniteDeltaA", "delta_A contains NaN/Inf", module_id, A_old)
        A_final = A_new + delta_A
    except Exception as exc:
        return _fail_record("FAIL_NUMERICAL_EXCEPTION", "DELTA_A", type(exc).__name__, str(exc), module_id, A_old)

    # Stage 6: Mandatory Post-Correction Constraint Recheck
    try:
        _post = postcheck_override if postcheck_override is not None else evaluate_per_anchor_postcheck
        post_st, _ = _post(B_old, A_old, B_new, A_final, H_list)
    except Exception as exc:
        return _fail_record("FAIL_POSTCHECK_EXCEPTION", "POSTCHECK", type(exc).__name__, str(exc), module_id, A_old)

    if post_st != "PASS_FEASIBLE":
        return _fail_record("FAIL_POSTCHECK", "POSTCHECK", "ConstraintViolated", str(post_st), module_id, A_old)

    return {
        "status": "PASS_FEASIBLE",
        "module_id": module_id,
        "exception_stage": "NONE",
        "exception_type": "NONE",
        "exception_msg": "",
        "activated": True,
        "A_final": A_final,
    }


class ExceptionSafeM5TransactionManager:
    """
    Standalone CPU exception-safe transactional manager for a SINGLE shared AdamW optimizer.
    Policy: PER_MODULE_ISOLATED_EXCEPTION_SAFE.
      - Each module executes inside its own try/except boundary; ANY exception (including one
        escaping the solver or inside the manager itself) triggers bit-exact rollback of that
        module's (B, A, opt.state[B], opt.state[A]) while committed modules remain intact.
      - A finally block guarantees optimizer.zero_grad(set_to_none=True) always runs.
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

    def restore_module(self, idx: int, snap: Dict[str, Any]) -> None:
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

    def restore_all_modules(self, snap: Dict[str, Any]) -> None:
        for idx in range(len(self.modules)):
            self.restore_module(idx, snap)

    def commit_or_rollback_after_step(
        self,
        snap: Dict[str, Any],
        H_all: List[List[np.ndarray]],
        qp_overrides: Optional[Dict[int, Callable]] = None,
        svd_overrides: Optional[Dict[int, Callable]] = None,
        delta_overrides: Optional[Dict[int, Callable]] = None,
        postcheck_overrides: Optional[Dict[int, Callable]] = None,
        manager_fault_idx: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        qp_overrides = qp_overrides or {}
        svd_overrides = svd_overrides or {}
        delta_overrides = delta_overrides or {}
        postcheck_overrides = postcheck_overrides or {}
        outcomes = []
        try:
            for idx, m in enumerate(self.modules):
                try:
                    if manager_fault_idx == idx:
                        raise RuntimeError("Injected uncaught exception inside TransactionManager loop")
                    res = m5_exception_safe_solve(
                        m["id"],
                        snap["B"][idx].numpy(),
                        snap["A"][idx].numpy(),
                        m["B"].detach().numpy(),
                        m["A"].detach().numpy(),
                        H_all[idx],
                        qp_solver_override=qp_overrides.get(idx),
                        svd_override=svd_overrides.get(idx),
                        delta_A_override=delta_overrides.get(idx),
                        postcheck_override=postcheck_overrides.get(idx),
                    )
                    if res["status"] == "PASS_FEASIBLE":
                        with torch.no_grad():
                            m["A"].copy_(torch.from_numpy(res["A_final"]))
                        res["rollback"] = False
                    else:
                        self.restore_module(idx, snap)
                        res["rollback"] = True
                except Exception as exc:
                    # Manager-level safety net: guarantee rollback even on unexpected uncaught exception!
                    self.restore_module(idx, snap)
                    res = _fail_record(
                        "FAIL_MANAGER_EXCEPTION", "MANAGER_LOOP",
                        type(exc).__name__, str(exc), m["id"], snap["A"][idx].numpy(),
                    )
                    res["rollback"] = True
                outcomes.append(res)
        finally:
            self.optimizer.zero_grad(set_to_none=True)
        return outcomes

    def run_grad_accum_step(
        self,
        microbatches: List[Tuple[torch.Tensor, List[torch.Tensor]]],
        H_all_fn: Callable[[Dict[str, Any]], List[List[np.ndarray]]],
        pre_step_fault_micro_idx: Optional[int] = None,
        post_step_pre_m5_fault: bool = False,
        m5_qp_overrides: Optional[Dict[int, Callable]] = None,
    ) -> Dict[str, Any]:
        """
        Full gradient-accumulation step with explicit pre-opt.step() vs post-opt.step() boundaries.
        """
        snap = self.snapshot_before_step()
        opt_step_executed = False
        try:
            self.optimizer.zero_grad(set_to_none=True)
            n_mb = len(microbatches)
            for mb_idx, (X_mb, Ys_mb) in enumerate(microbatches):
                if pre_step_fault_micro_idx == mb_idx:
                    raise RuntimeError(f"Injected pre-opt.step() failure at microbatch {mb_idx}")
                for m_i, m in enumerate(self.modules):
                    loss = torch.nn.functional.mse_loss(X_mb @ (m["B"] @ m["A"]).T, Ys_mb[m_i]) / float(n_mb)
                    loss.backward()

            self.optimizer.step()
            opt_step_executed = True

            if post_step_pre_m5_fault:
                raise RuntimeError("Injected post-opt.step() failure before M5 loop")

            H_all = H_all_fn(snap)
            outcomes = self.commit_or_rollback_after_step(snap, H_all, qp_overrides=m5_qp_overrides)
            return {
                "step_phase": "POST_OPT_M5",
                "opt_step_executed": True,
                "pre_step_aborted": False,
                "global_rollback": False,
                "outcomes": outcomes,
            }
        except Exception as exc:
            if opt_step_executed:
                # opt.step() mutated params & opt state before M5 ran -> rollback ALL modules!
                self.restore_all_modules(snap)
                self.optimizer.zero_grad(set_to_none=True)
                return {
                    "step_phase": "POST_OPT_PRE_M5_ABORT",
                    "opt_step_executed": True,
                    "pre_step_aborted": False,
                    "global_rollback": True,
                    "exception_type": type(exc).__name__,
                    "exception_msg": str(exc),
                    "outcomes": [],
                }
            else:
                # Exception occurred BEFORE opt.step() -> do NOT touch untouched params/opt; just clear grads!
                self.optimizer.zero_grad(set_to_none=True)
                return {
                    "step_phase": "PRE_OPT_STEP_ABORT",
                    "opt_step_executed": False,
                    "pre_step_aborted": True,
                    "global_rollback": False,
                    "exception_type": type(exc).__name__,
                    "exception_msg": str(exc),
                    "outcomes": [],
                }


# ============================================================
# Helper: Setup 1-module or 4-module warmed-up problem
# ============================================================
def _setup_problem(n_mod: int, seed: int, d_out: int = 20, d_in: int = 20, r: int = 4):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mods = [
        {
            "id": f"layer_{8+i}.q_proj",
            "B": torch.nn.Parameter(torch.randn(d_out, r, dtype=torch.float64) * 0.2),
            "A": torch.nn.Parameter(torch.randn(r, d_in, dtype=torch.float64) * 0.2),
        }
        for i in range(n_mod)
    ]
    opt = torch.optim.AdamW([p for m in mods for p in (m["B"], m["A"])], lr=1e-2, amsgrad=True)
    X = torch.randn(8, d_in, dtype=torch.float64)
    Ys = [torch.randn(8, d_out, dtype=torch.float64) for _ in range(n_mod)]
    # Warm-up step 1
    for i, m in enumerate(mods):
        torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Ys[i]).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    return mods, opt, X, Ys, rng


def _make_rep_anchors(mods, snap, rng, d_out=20, d_in=20):
    H_all = []
    for i, m in enumerate(mods):
        Bo, Ao = snap["B"][i].numpy(), snap["A"][i].numpy()
        Bn, An = m["B"].detach().numpy(), m["A"].detach().numpy()
        dW_c = (Bn @ An) - (Bo @ Ao)
        U_n, _, _ = np.linalg.svd(Bn, full_matrices=False)
        P_n = U_n @ U_n.T
        H_rep = P_n @ (-dW_c + 0.4 * rng.standard_normal((d_out, d_in)) * max(1e-12, float(np.linalg.norm(dW_c))) / float(d_out))
        H_all.append([H_rep])
    return H_all


def _raise(exc_obj: Exception):
    def _fn(*args, **kwargs):
        raise exc_obj
    return _fn


# ============================================================
# Task 1: 9 QP Solver Exceptions & Malformed Returns
# ============================================================
def run_task1_qp_exceptions() -> List[Dict[str, Any]]:
    cases = [
        ("01_LinAlgError", _raise(np.linalg.LinAlgError("SVD did not converge")), "FAIL_QP_EXCEPTION"),
        ("02_FloatingPointError", _raise(FloatingPointError("invalid fp op")), "FAIL_QP_EXCEPTION"),
        ("03_RuntimeError", _raise(RuntimeError("internal solver crash")), "FAIL_QP_EXCEPTION"),
        ("04_CustomQPException", _raise(CustomQPException("custom qp failure")), "FAIL_QP_EXCEPTION"),
        ("05_return_None", lambda K, b: None, "FAIL_QP_MALFORMED"),
        ("06_return_wrong_type", lambda K, b: ["not_a_dict"], "FAIL_QP_MALFORMED"),
        ("07_missing_status", lambda K, b: {"lam": np.array([0.1])}, "FAIL_QP_MALFORMED"),
        ("08_missing_lam", lambda K, b: {"status": "PASS_FEASIBLE"}, "FAIL_QP_MALFORMED"),
        ("09_wrong_dim_lam", lambda K, b: {"status": "PASS_FEASIBLE", "lam": np.array([0.1, 0.2, 0.3])}, "FAIL_QP_MALFORMED"),
    ]
    rows = []
    for cname, fn, exp_st in cases:
        mods, opt, X, Ys, rng = _setup_problem(1, 23151)
        mgr = ExceptionSafeM5TransactionManager(mods, opt)
        snap = mgr.snapshot_before_step()
        torch.nn.functional.mse_loss(X @ (mods[0]["B"] @ mods[0]["A"]).T, Ys[0]).backward()
        opt.step()
        H_all = _make_rep_anchors(mods, snap, rng)

        out = mgr.commit_or_rollback_after_step(snap, H_all, qp_overrides={0: fn})[0]
        rb_exact = (
            out["rollback"]
            and torch.equal(mods[0]["B"].detach(), snap["B"][0])
            and torch.equal(mods[0]["A"].detach(), snap["A"][0])
            and recursive_state_equal(opt.state[mods[0]["B"]], snap["state_B"][0])[0]
            and recursive_state_equal(opt.state[mods[0]["A"]], snap["state_A"][0])[0]
            and mods[0]["A"].grad is None and mods[0]["B"].grad is None
        )
        passed = bool(out["status"] == exp_st and rb_exact and out["exception_type"] != "NONE")
        rows.append({
            "case": cname,
            "module_id": out["module_id"],
            "expected_status": exp_st,
            "actual_status": out["status"],
            "exception_stage": out["exception_stage"],
            "exception_type": out["exception_type"],
            "rollback_bit_exact": rb_exact,
            "passed": passed,
        })
    return rows


# ============================================================
# Task 2: 7 Other Numerical Operation Exceptions
# ============================================================
def run_task2_numerical_exceptions() -> List[Dict[str, Any]]:
    cases = [
        ("01_svd_exception", "FAIL_NUMERICAL_EXCEPTION", "SVD"),
        ("02_lstsq_exception", "FAIL_QP_EXCEPTION", "QP_SOLVE"),
        ("03_delta_A_override_exception", "FAIL_NUMERICAL_EXCEPTION", "DELTA_A"),
        ("04_postcheck_exception", "FAIL_POSTCHECK_EXCEPTION", "POSTCHECK"),
        ("05_delta_A_nan_inf", "FAIL_NUMERICAL_EXCEPTION", "DELTA_A"),
        ("06_mid_matrix_dim_error", "FAIL_NUMERICAL_EXCEPTION", "PRECHECK"),
        ("07_manager_escape_exception", "FAIL_MANAGER_EXCEPTION", "MANAGER_LOOP"),
    ]
    rows = []
    for cname, exp_st, exp_stage in cases:
        mods, opt, X, Ys, rng = _setup_problem(1, 23152)
        mgr = ExceptionSafeM5TransactionManager(mods, opt)
        snap = mgr.snapshot_before_step()
        torch.nn.functional.mse_loss(X @ (mods[0]["B"] @ mods[0]["A"]).T, Ys[0]).backward()
        opt.step()
        H_all = _make_rep_anchors(mods, snap, rng)

        qp_o, svd_o, dA_o, post_o, mgr_fault = {}, {}, {}, {}, None
        if cname == "01_svd_exception":
            svd_o[0] = _raise(np.linalg.LinAlgError("SVD failed to converge"))
        elif cname == "02_lstsq_exception":
            qp_o[0] = lambda K, b: solve_dual_qp_kkt_strict(K, b, lstsq_fn=_raise(np.linalg.LinAlgError("lstsq failed")))
        elif cname == "03_delta_A_override_exception":
            dA_o[0] = _raise(RuntimeError("delta_A reconstruction failure"))
        elif cname == "04_postcheck_exception":
            post_o[0] = _raise(ValueError("postcheck failure"))
        elif cname == "05_delta_A_nan_inf":
            dA_o[0] = lambda dA: np.full_like(dA, np.nan)
        elif cname == "06_mid_matrix_dim_error":
            H_all = [[np.ones((5, 5), dtype=np.float64)]]
        elif cname == "07_manager_escape_exception":
            mgr_fault = 0

        out = mgr.commit_or_rollback_after_step(
            snap, H_all,
            qp_overrides=qp_o, svd_overrides=svd_o, delta_overrides=dA_o,
            postcheck_overrides=post_o, manager_fault_idx=mgr_fault,
        )[0]
        rb_exact = (
            out["rollback"]
            and torch.equal(mods[0]["B"].detach(), snap["B"][0])
            and torch.equal(mods[0]["A"].detach(), snap["A"][0])
            and recursive_state_equal(opt.state[mods[0]["B"]], snap["state_B"][0])[0]
            and recursive_state_equal(opt.state[mods[0]["A"]], snap["state_A"][0])[0]
            and mods[0]["A"].grad is None and mods[0]["B"].grad is None
        )
        passed = bool(out["status"] == exp_st and out["exception_stage"] == exp_stage and rb_exact)
        rows.append({
            "case": cname,
            "module_id": out["module_id"],
            "expected_status": exp_st,
            "actual_status": out["status"],
            "exception_stage": out["exception_stage"],
            "exception_type": out["exception_type"],
            "rollback_bit_exact": rb_exact,
            "passed": passed,
        })
    return rows


# ============================================================
# Task 3: 8 Multi-Module Exception Transactions + Next-Step Recovery
# ============================================================
def run_task3_multimodule_exception_tx() -> List[Dict[str, Any]]:
    scenarios = [
        ("01_first_mod_exc", {0: ("QP", RuntimeError("mod0 crash"))}),
        ("02_mid_mod_exc", {1: ("SVD", np.linalg.LinAlgError("mod1 svd crash"))}),
        ("03_last_mod_exc", {3: ("QP", FloatingPointError("mod3 fp crash"))}),
        ("04_multi_consec_exc", {1: ("QP", RuntimeError("mod1")), 2: ("POST", ValueError("mod2"))}),
        ("05_one_exc_others_commit", {2: ("QP", CustomQPException("mod2 custom"))}),
        ("06_after_prev_commit_next_exc", {1: ("MGR", RuntimeError("mod1 manager escape"))}),
        ("07_qp_exc_in_multimod", {2: ("QP", np.linalg.LinAlgError("mod2 qp"))}),
        ("08_postcheck_exc_in_multimod", {2: ("POST", ValueError("mod2 postcheck"))}),
    ]
    rows = []
    for sc_name, faults in scenarios:
        mods, opt, X, Ys, rng = _setup_problem(4, 23153)
        mgr = ExceptionSafeM5TransactionManager(mods, opt)
        snap = mgr.snapshot_before_step()

        for i, m in enumerate(mods):
            torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Ys[i]).backward()
        opt.step()

        post_state_B = [copy.deepcopy(opt.state[m["B"]]) for m in mods]
        post_state_A = [copy.deepcopy(opt.state[m["A"]]) for m in mods]
        post_B = [m["B"].detach().clone() for m in mods]
        H_all = _make_rep_anchors(mods, snap, rng)

        qp_o, svd_o, post_o, mgr_fault = {}, {}, {}, None
        for idx_f, (kind, exc) in faults.items():
            if kind == "QP":
                qp_o[idx_f] = _raise(exc)
            elif kind == "SVD":
                svd_o[idx_f] = _raise(exc)
            elif kind == "POST":
                post_o[idx_f] = _raise(exc)
            elif kind == "MGR":
                mgr_fault = idx_f

        outcomes = mgr.commit_or_rollback_after_step(
            snap, H_all, qp_overrides=qp_o, svd_overrides=svd_o,
            postcheck_overrides=post_o, manager_fault_idx=mgr_fault,
        )

        fail_ok, commit_ok = True, True
        for i, m in enumerate(mods):
            if i in faults:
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

        grads_cleared = all(m["A"].grad is None and m["B"].grad is None for m in mods)

        # Verify NEXT training step (Step N+1) runs cleanly across all 4 modules!
        snap_next = mgr.snapshot_before_step()
        for i, m in enumerate(mods):
            torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Ys[i]).backward()
        opt.step()
        H_next = _make_rep_anchors(mods, snap_next, rng)
        out_next = mgr.commit_or_rollback_after_step(snap_next, H_next)
        next_step_all_pass = all(o["status"] == "PASS_FEASIBLE" and not o["rollback"] for o in out_next)

        passed = bool(fail_ok and commit_ok and grads_cleared and next_step_all_pass)
        rows.append({
            "scenario": sc_name,
            "n_failed": len(faults),
            "n_committed": 4 - len(faults),
            "fail_state_exact": fail_ok,
            "commit_state_exact": commit_ok,
            "grads_cleared": grads_cleared,
            "next_step_recovered": next_step_all_pass,
            "passed": passed,
        })
    return rows


# ============================================================
# Task 4: Gradient Accumulation Exception Boundaries (5 Scenarios)
# ============================================================
def run_task4_grad_accum_exceptions() -> List[Dict[str, Any]]:
    scenarios = [
        "01_exc_before_opt_step_mb2",
        "02_exc_right_after_opt_step",
        "03_exc_after_first_mod_m5",
        "04_exc_at_last_mod_m5",
        "05_normal_2mb_baseline",
    ]
    rows = []
    for sc in scenarios:
        mods, opt, X, Ys, rng = _setup_problem(4, 23154)
        mgr = ExceptionSafeM5TransactionManager(mods, opt)
        pre_snap = mgr.snapshot_before_step()
        mbs = [(X[:4], [y[:4] for y in Ys]), (X[4:], [y[4:] for y in Ys])]

        pre_fault, post_fault, qp_o = None, False, None
        if sc == "01_exc_before_opt_step_mb2":
            pre_fault = 1
        elif sc == "02_exc_right_after_opt_step":
            post_fault = True
        elif sc == "03_exc_after_first_mod_m5":
            qp_o = {1: _raise(RuntimeError("mod1 fail after mod0 committed"))}
        elif sc == "04_exc_at_last_mod_m5":
            qp_o = {3: _raise(RuntimeError("mod3 fail at end"))}

        res = mgr.run_grad_accum_step(
            mbs,
            lambda s: _make_rep_anchors(mods, s, rng),
            pre_step_fault_micro_idx=pre_fault,
            post_step_pre_m5_fault=post_fault,
            m5_qp_overrides=qp_o,
        )

        grads_cleared = all(m["A"].grad is None and m["B"].grad is None for m in mods)
        steps_A = [int(opt.state[m["A"]]["step"].item()) for m in mods]

        if sc == "01_exc_before_opt_step_mb2":
            state_ok = (
                res["pre_step_aborted"]
                and not res["opt_step_executed"]
                and not res["global_rollback"]
                and steps_A == [1, 1, 1, 1]
                and all(torch.equal(mods[i]["A"].detach(), pre_snap["A"][i]) for i in range(4))
            )
        elif sc == "02_exc_right_after_opt_step":
            state_ok = (
                res["opt_step_executed"]
                and res["global_rollback"]
                and steps_A == [1, 1, 1, 1]
                and all(
                    torch.equal(mods[i]["A"].detach(), pre_snap["A"][i])
                    and torch.equal(mods[i]["B"].detach(), pre_snap["B"][i])
                    and recursive_state_equal(opt.state[mods[i]["A"]], pre_snap["state_A"][i])[0]
                    for i in range(4)
                )
            )
        elif sc == "03_exc_after_first_mod_m5":
            state_ok = (steps_A == [2, 1, 2, 2] and torch.equal(mods[1]["A"].detach(), pre_snap["A"][1]))
        elif sc == "04_exc_at_last_mod_m5":
            state_ok = (steps_A == [2, 2, 2, 1] and torch.equal(mods[3]["A"].detach(), pre_snap["A"][3]))
        else:
            state_ok = (steps_A == [2, 2, 2, 2])

        # Verify NEXT normal grad-accum step succeeds cleanly
        res_next = mgr.run_grad_accum_step(mbs, lambda s: _make_rep_anchors(mods, s, rng))
        next_ok = (
            res_next["step_phase"] == "POST_OPT_M5"
            and all(o["status"] == "PASS_FEASIBLE" and not o["rollback"] for o in res_next["outcomes"])
        )
        steps_after_next = [int(opt.state[m["A"]]["step"].item()) for m in mods]

        passed = bool(grads_cleared and state_ok and next_ok)
        rows.append({
            "scenario": sc,
            "step_phase": res["step_phase"],
            "opt_step_executed": res["opt_step_executed"],
            "steps_after_fault": str(steps_A),
            "steps_after_next_step": str(steps_after_next),
            "grads_cleared": grads_cleared,
            "state_policy_verified": state_ok,
            "next_step_recovered": next_ok,
            "passed": passed,
        })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    print("[ENV]", json.dumps(get_env_info(), indent=2))

    t1 = run_task1_qp_exceptions()
    with open("task1_qp_exceptions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t1[0].keys()))
        w.writeheader()
        w.writerows(t1)
    print(f"[TASK1 QP EXCEPTIONS] pass={sum(x['passed'] for x in t1)}/{len(t1)}")

    t2 = run_task2_numerical_exceptions()
    with open("task2_numerical_exceptions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t2[0].keys()))
        w.writeheader()
        w.writerows(t2)
    print(f"[TASK2 NUMERICAL EXCEPTIONS] pass={sum(x['passed'] for x in t2)}/{len(t2)}")

    t3 = run_task3_multimodule_exception_tx()
    with open("task3_multimodule_exception_tx.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t3[0].keys()))
        w.writeheader()
        w.writerows(t3)
    print(f"[TASK3 MULTIMODULE EXC TX] pass={sum(x['passed'] for x in t3)}/{len(t3)}")

    t4 = run_task4_grad_accum_exceptions()
    with open("task4_grad_accum_exceptions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t4[0].keys()))
        w.writeheader()
        w.writerows(t4)
    print(f"[TASK4 GRAD-ACCUM EXC] pass={sum(x['passed'] for x in t4)}/{len(t4)}")

    print(f"[DONE] total_elapsed_sec={time.perf_counter() - t0:.2f}")


if __name__ == "__main__":
    main()
