#!/usr/bin/env python3
"""
Phase 2.3.16 — Strict Shape Validation & Complete Transaction State Verification (CPU-only).
Standalone CPU transactional harness (NOT production train_loop4.py).
Covers:
  - Task 1: Strict 1D QP multiplier shape validation (no pre-reshape; 7 test cases on m_act=2)
  - Task 2: Exact post-step & post-M5 A/B and optimizer state verification on committed & failed modules (8 scenarios)
  - Task 3: Full recursive state assertions on all 6 gradient-accumulation scenarios + Step N+1 recovery
  - Task 4: Extra transaction boundary audits (H_all_fn exception, manager-loop exception,
            restore_module fatal escalation, zero_grad all paths + KeyboardInterrupt propagation,
            unrelated param in shared optimizer exposure)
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


class CriticalRollbackError(RuntimeError):
    """Raised when restoring module state itself fails; MUST NOT be swallowed."""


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
        return False, f"{path}: scalar mismatch ({a!r} vs {b!r})"
    return True, "OK"


# ============================================================
# Core Dual QP Solver & Per-Anchor Postcheck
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
    candidates: List[np.ndarray] = [np.zeros(m, dtype=np.float64)]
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
    return {"status": "PASS_FEASIBLE", "lam": lam_real, "obj": float(0.5 * lam_real @ (K_sym @ lam_real) - b @ lam_real)}


def evaluate_per_anchor_postcheck(
    B_old: np.ndarray,
    A_old: np.ndarray,
    B_new: np.ndarray,
    A_final: np.ndarray,
    H_list: List[np.ndarray],
) -> Tuple[str, List[Dict[str, Any]]]:
    W_old, W_new = B_old @ A_old, B_new @ A_final
    dW = W_new - W_old
    if not np.all(np.isfinite(dW)):
        return "FAIL_POSTCHECK", []
    max_dW = float(np.max(np.abs(dW)))
    norm_dW = float(np.linalg.norm(dW))
    norm_W_sum = float(np.linalg.norm(W_old) + np.linalg.norm(W_new))
    dim_factor = math.sqrt(float(dW.shape[0] * dW.shape[1]))
    records, overall = [], "PASS_FEASIBLE"
    for s_idx, H_s in enumerate(H_list):
        if H_s.shape != dW.shape:
            raise ValueError(f"Anchor {s_idx} shape mismatch")
        if not np.all(np.isfinite(H_s)):
            records.append({"anchor_idx": s_idx, "c_abs": float("nan"), "c_norm": float("nan"), "status": "FAIL_POSTCHECK"})
            overall = "FAIL_POSTCHECK"
            continue
        max_H, norm_H = float(np.max(np.abs(H_s))), float(np.linalg.norm(H_s))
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
# Strict 1D-Shape-Validated Fail-Closed M5 Solver & Transaction Manager
# ============================================================
def _fail(status: str, stage: str, exc_type: str, exc_msg: str, module_id: str, A_old: np.ndarray) -> Dict[str, Any]:
    return {
        "status": status, "module_id": module_id,
        "exception_stage": stage, "exception_type": exc_type, "exception_msg": exc_msg,
        "activated": False, "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old),
    }


def m5_strict_solve(
    module_id: str,
    B_old: np.ndarray,
    A_old: np.ndarray,
    B_new: np.ndarray,
    A_new: np.ndarray,
    H_list: List[np.ndarray],
    qp_solver_override: Optional[Callable] = None,
    svd_override: Optional[Callable] = None,
    postcheck_override: Optional[Callable] = None,
    rank_rtol: float = 1e-12,
) -> Dict[str, Any]:
    B_old = np.asarray(B_old, dtype=np.float64)
    A_old = np.asarray(A_old, dtype=np.float64)
    B_new = np.asarray(B_new, dtype=np.float64)
    A_new = np.asarray(A_new, dtype=np.float64)
    H_list = [np.asarray(H, dtype=np.float64) for H in H_list]
    m = len(H_list)

    try:
        pre_st, pre_recs = evaluate_per_anchor_postcheck(B_old, A_old, B_new, A_new, H_list)
        dW_cand = (B_new @ A_new) - (B_old @ A_old)
        cand_norm = float(np.linalg.norm(dW_cand))
    except Exception as exc:
        return _fail("FAIL_NUMERICAL_EXCEPTION", "PRECHECK", type(exc).__name__, str(exc), module_id, A_old)

    if pre_st == "PASS_FEASIBLE" and qp_solver_override is None and svd_override is None and postcheck_override is None:
        return {
            "status": "PASS_FEASIBLE", "module_id": module_id,
            "exception_stage": "NONE", "exception_type": "NONE", "exception_msg": "",
            "activated": False, "A_final": A_new.copy(), "delta_A": np.zeros_like(A_new),
        }

    try:
        _svd = svd_override if svd_override is not None else (lambda M: np.linalg.svd(M, full_matrices=False))
        U_b, s_b, Vt_b = _svd(B_new)
    except Exception as exc:
        return _fail("FAIL_NUMERICAL_EXCEPTION", "SVD", type(exc).__name__, str(exc), module_id, A_old)

    s_max = float(s_b[0]) if len(s_b) > 0 else 0.0
    if s_max <= UNDERFLOW_FLOOR:
        return _fail("FAIL_QP", "RANK_CHECK", "RankDeficient", "rank 0", module_id, A_old)

    mask = s_b > rank_rtol * s_max
    U_r, s_r, Vt_r = U_b[:, mask], s_b[mask], Vt_b[mask, :]

    Z_list = [U_r.T @ H_s for H_s in H_list]
    z_norms = [float(np.linalg.norm(Z_s)) for Z_s in Z_list]
    h_norms = [float(np.linalg.norm(H_s)) for H_s in H_list]
    for s_idx, rec in enumerate(pre_recs):
        if rec["status"] != "PASS_FEASIBLE" and h_norms[s_idx] > UNDERFLOW_FLOOR and z_norms[s_idx] <= 1e-12 * h_norms[s_idx]:
            return _fail("FAIL_QP", "PROJECTION", "InfeasibleZeroProj", "B_new^T H == 0", module_id, A_old)

    active_idx = [i for i in range(m) if h_norms[i] > UNDERFLOW_FLOOR and z_norms[i] > 1e-12 * h_norms[i]]
    if not active_idx or cand_norm <= UNDERFLOW_FLOOR:
        return _fail("FAIL_QP", "QP_BUILD", "Infeasible", "no active representable anchors", module_id, A_old)

    m_act = len(active_idx)
    Z_hat = [Z_list[i] / z_norms[i] for i in active_idx]
    K_hat = np.array([[float(np.sum(Z_hat[i] * Z_hat[j])) for j in range(m_act)] for i in range(m_act)])
    b_hat = np.array([-pre_recs[orig_i]["c_abs"] / (z_norms[orig_i] * cand_norm) for orig_i in active_idx])

    try:
        solver_fn = qp_solver_override if qp_solver_override is not None else solve_dual_qp_kkt_strict
        qp = solver_fn(K_hat, b_hat)
    except Exception as exc:
        return _fail("FAIL_QP_EXCEPTION", "QP_SOLVE", type(exc).__name__, str(exc), module_id, A_old)

    if not isinstance(qp, dict) or "status" not in qp or "lam" not in qp:
        return _fail("FAIL_QP_MALFORMED", "QP_VALIDATE", "SchemaError", "Missing dict/status/lam", module_id, A_old)
    if qp["status"] != "PASS_FEASIBLE":
        return _fail("FAIL_QP", "QP_VALIDATE", "QPStatusFail", str(qp["status"]), module_id, A_old)

    # STRICT 1D SHAPE VALIDATION — NO PRE-RESHAPE!
    try:
        lam_hat = np.asarray(qp["lam"], dtype=np.float64)
    except Exception as exc:
        return _fail("FAIL_QP_MALFORMED", "QP_VALIDATE", type(exc).__name__, str(exc), module_id, A_old)

    if lam_hat.ndim != 1 or lam_hat.shape != (m_act,):
        return _fail(
            "FAIL_QP_MALFORMED", "QP_VALIDATE", "StrictShapeMismatch",
            f"ndim={lam_hat.ndim}, shape={lam_hat.shape}, expected 1D ({m_act},)", module_id, A_old,
        )
    if not np.all(np.isfinite(lam_hat)):
        return _fail("FAIL_QP_MALFORMED", "QP_VALIDATE", "NonFiniteMultiplier", "lam contains NaN/Inf", module_id, A_old)
    if np.any(lam_hat < -1e-9 * max(1.0, float(np.linalg.norm(lam_hat)))):
        return _fail("FAIL_QP_MALFORMED", "QP_VALIDATE", "NegativeMultiplier", "lam < 0", module_id, A_old)

    Y_sum = sum((float(lam_hat[a_i]) * cand_norm) * Z_hat[a_i] for a_i in range(m_act))
    delta_A = Vt_r.T @ (Y_sum / s_r[:, None])
    if not np.all(np.isfinite(delta_A)):
        return _fail("FAIL_NUMERICAL_EXCEPTION", "DELTA_A", "NonFiniteDeltaA", "delta_A NaN/Inf", module_id, A_old)
    A_final = A_new + delta_A

    try:
        _post = postcheck_override if postcheck_override is not None else evaluate_per_anchor_postcheck
        post_st, _ = _post(B_old, A_old, B_new, A_final, H_list)
    except Exception as exc:
        return _fail("FAIL_POSTCHECK_EXCEPTION", "POSTCHECK", type(exc).__name__, str(exc), module_id, A_old)

    if post_st != "PASS_FEASIBLE":
        return _fail("FAIL_POSTCHECK", "POSTCHECK", "ConstraintViolated", str(post_st), module_id, A_old)

    return {
        "status": "PASS_FEASIBLE", "module_id": module_id,
        "exception_stage": "NONE", "exception_type": "NONE", "exception_msg": "",
        "activated": True, "A_final": A_final, "delta_A": delta_A,
    }


class StrictM5TransactionManager:
    """
    Standalone CPU transactional manager for a SINGLE shared AdamW optimizer.
    - Never catches BaseException (KeyboardInterrupt / SystemExit propagate cleanly).
    - If restore_module() itself raises, escalates immediately as CriticalRollbackError.
    - Supports scoped LoRA-only grad clearing (zero_grad_scope='lora_only') vs
      whole-optimizer zero_grad (zero_grad_scope='optimizer') so Task 4 can expose the exact difference!
    """

    def __init__(
        self,
        modules: List[Dict[str, Any]],
        optimizer: torch.optim.Optimizer,
        zero_grad_scope: str = "optimizer",
        faulty_restore_idx: Optional[int] = None,
    ):
        self.modules = modules
        self.optimizer = optimizer
        self.zero_grad_scope = zero_grad_scope
        self.faulty_restore_idx = faulty_restore_idx

    def _clear_grads(self) -> None:
        if self.zero_grad_scope == "lora_only":
            for m in self.modules:
                m["A"].grad = None
                m["B"].grad = None
        else:
            self.optimizer.zero_grad(set_to_none=True)

    def snapshot_before_step(self) -> Dict[str, Any]:
        return {
            "B": [m["B"].detach().clone() for m in self.modules],
            "A": [m["A"].detach().clone() for m in self.modules],
            "state_B": [copy.deepcopy(self.optimizer.state.get(m["B"], None)) for m in self.modules],
            "state_A": [copy.deepcopy(self.optimizer.state.get(m["A"], None)) for m in self.modules],
        }

    def restore_module(self, idx: int, snap: Dict[str, Any]) -> None:
        try:
            if self.faulty_restore_idx == idx:
                raise RuntimeError(f"Injected restore_module failure on idx={idx}")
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
        except Exception as exc:
            raise CriticalRollbackError(f"FATAL: rollback failed for module idx={idx}: {exc}") from exc

    def restore_all_modules(self, snap: Dict[str, Any]) -> None:
        for idx in range(len(self.modules)):
            self.restore_module(idx, snap)

    def commit_or_rollback_after_step(
        self,
        snap: Dict[str, Any],
        H_all: List[List[np.ndarray]],
        qp_overrides: Optional[Dict[int, Callable]] = None,
        svd_overrides: Optional[Dict[int, Callable]] = None,
        postcheck_overrides: Optional[Dict[int, Callable]] = None,
        manager_fault_idx: Optional[int] = None,
        manager_base_exc_idx: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        qp_overrides = qp_overrides or {}
        svd_overrides = svd_overrides or {}
        postcheck_overrides = postcheck_overrides or {}
        outcomes = []
        try:
            for idx, m in enumerate(self.modules):
                if manager_base_exc_idx == idx:
                    raise KeyboardInterrupt("Simulated SIGINT — MUST NOT be swallowed")
                try:
                    if manager_fault_idx == idx:
                        raise RuntimeError("Injected exception inside manager loop")
                    res = m5_strict_solve(
                        m["id"],
                        snap["B"][idx].numpy(), snap["A"][idx].numpy(),
                        m["B"].detach().numpy(), m["A"].detach().numpy(),
                        H_all[idx],
                        qp_solver_override=qp_overrides.get(idx),
                        svd_override=svd_overrides.get(idx),
                        postcheck_override=postcheck_overrides.get(idx),
                    )
                    if res["status"] == "PASS_FEASIBLE":
                        with torch.no_grad():
                            m["A"].copy_(torch.from_numpy(res["A_final"]))
                        res["rollback"] = False
                    else:
                        self.restore_module(idx, snap)
                        res["rollback"] = True
                except CriticalRollbackError:
                    raise
                except Exception as exc:
                    self.restore_module(idx, snap)
                    res = _fail(
                        "FAIL_MANAGER_EXCEPTION", "MANAGER_LOOP",
                        type(exc).__name__, str(exc), m["id"], snap["A"][idx].numpy(),
                    )
                    res["rollback"] = True
                outcomes.append(res)
        finally:
            self._clear_grads()
        return outcomes

    def run_grad_accum_step(
        self,
        microbatches: List[Tuple[torch.Tensor, List[torch.Tensor]]],
        H_all_fn: Callable[[Dict[str, Any]], List[List[np.ndarray]]],
        pre_step_fault_mb: Optional[int] = None,
        post_step_pre_m5_fault: bool = False,
        m5_qp_overrides: Optional[Dict[int, Callable]] = None,
        post_step_hook: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        snap = self.snapshot_before_step()
        opt_step_executed = False
        try:
            self._clear_grads()
            n_mb = len(microbatches)
            for mb_idx, (X_mb, Ys_mb) in enumerate(microbatches):
                if pre_step_fault_mb == mb_idx:
                    raise RuntimeError(f"Pre-opt.step() fault at microbatch {mb_idx}")
                for m_i, m in enumerate(self.modules):
                    loss = torch.nn.functional.mse_loss(X_mb @ (m["B"] @ m["A"]).T, Ys_mb[m_i]) / float(n_mb)
                    loss.backward()
            self.optimizer.step()
            opt_step_executed = True
            if post_step_hook is not None:
                post_step_hook()
            if post_step_pre_m5_fault:
                raise RuntimeError("Post-opt.step() pre-M5 fault")
            H_all = H_all_fn(snap)
            outcomes = self.commit_or_rollback_after_step(snap, H_all, qp_overrides=m5_qp_overrides)
            return {"step_phase": "POST_OPT_M5", "opt_step_executed": True, "global_rollback": False, "outcomes": outcomes, "snap": snap}
        except CriticalRollbackError:
            raise
        except Exception as exc:
            if opt_step_executed:
                self.restore_all_modules(snap)
                self._clear_grads()
                return {"step_phase": "POST_OPT_PRE_M5_ABORT", "opt_step_executed": True, "global_rollback": True, "exc": str(exc), "outcomes": [], "snap": snap}
            else:
                self._clear_grads()
                return {"step_phase": "PRE_OPT_STEP_ABORT", "opt_step_executed": False, "global_rollback": False, "exc": str(exc), "outcomes": [], "snap": snap}


def _setup(n_mod: int, seed: int, d_out: int = 20, d_in: int = 20, r: int = 4, extra_param: bool = False):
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
    params = [p for m in mods for p in (m["B"], m["A"])]
    P_other = None
    if extra_param:
        P_other = torch.nn.Parameter(torch.randn(4, 4, dtype=torch.float64))
        params.append(P_other)
    opt = torch.optim.AdamW(params, lr=1e-2, amsgrad=True)
    X = torch.randn(8, d_in, dtype=torch.float64)
    Ys = [torch.randn(8, d_out, dtype=torch.float64) for _ in range(n_mod)]
    for i, m in enumerate(mods):
        torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Ys[i]).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    return mods, opt, X, Ys, rng, P_other


def _make_anchors(mods, snap, rng, m_anchors: int = 1, feasible_already: bool = False, d_out: int = 20, d_in: int = 20):
    H_all = []
    for i, m in enumerate(mods):
        Bo, Ao = snap["B"][i].numpy(), snap["A"][i].numpy()
        Bn, An = m["B"].detach().numpy(), m["A"].detach().numpy()
        dW_c = (Bn @ An) - (Bo @ Ao)
        U_n, _, _ = np.linalg.svd(Bn, full_matrices=False)
        P_n = U_n @ U_n.T
        Hs = []
        for a in range(m_anchors):
            sign = 1.0 if feasible_already else -1.0
            noise = rng.standard_normal((d_out, d_in)) * max(1e-12, float(np.linalg.norm(dW_c))) / float(d_out)
            Hs.append(P_n @ (sign * (1.0 - 0.2 * a) * dW_c + 0.35 * noise))
        H_all.append(Hs)
    return H_all


def _raise(exc: Exception):
    def _f(*args, **kwargs):
        raise exc
    return _f


# ============================================================
# Task 1: Strict 1D Shape Validation (7 Cases on m_act = 2)
# ============================================================
def run_task1_strict_shape() -> List[Dict[str, Any]]:
    def _real_lam(K, b):
        return solve_dual_qp_kkt_strict(K, b)["lam"]

    cases = [
        ("01_valid_1d_m2", lambda K, b: {"status": "PASS_FEASIBLE", "lam": _real_lam(K, b)}, "PASS_FEASIBLE", False),
        ("02_col_2d_m2x1", lambda K, b: {"status": "PASS_FEASIBLE", "lam": _real_lam(K, b).reshape(-1, 1)}, "FAIL_QP_MALFORMED", True),
        ("03_row_2d_1xm2", lambda K, b: {"status": "PASS_FEASIBLE", "lam": _real_lam(K, b).reshape(1, -1)}, "FAIL_QP_MALFORMED", True),
        ("04_3d_m2x1x1", lambda K, b: {"status": "PASS_FEASIBLE", "lam": _real_lam(K, b).reshape(-1, 1, 1)}, "FAIL_QP_MALFORMED", True),
        ("05_wrong_len_1d_3", lambda K, b: {"status": "PASS_FEASIBLE", "lam": np.array([0.1, 0.2, 0.3])}, "FAIL_QP_MALFORMED", True),
        ("06_nan_inf_1d", lambda K, b: {"status": "PASS_FEASIBLE", "lam": np.array([np.nan, 0.1])}, "FAIL_QP_MALFORMED", True),
        ("07_empty_1d", lambda K, b: {"status": "PASS_FEASIBLE", "lam": np.array([])}, "FAIL_QP_MALFORMED", True),
    ]
    rows = []
    for cname, fn, exp_st, exp_rb in cases:
        mods, opt, X, Ys, rng, _ = _setup(1, 23161)
        mgr = StrictM5TransactionManager(mods, opt)
        snap = mgr.snapshot_before_step()
        torch.nn.functional.mse_loss(X @ (mods[0]["B"] @ mods[0]["A"]).T, Ys[0]).backward()
        opt.step()
        H_all = _make_anchors(mods, snap, rng, m_anchors=2)
        out = mgr.commit_or_rollback_after_step(snap, H_all, qp_overrides={0: fn})[0]
        rb_exact = True
        if exp_rb:
            rb_exact = (
                out["rollback"]
                and torch.equal(mods[0]["B"].detach(), snap["B"][0])
                and torch.equal(mods[0]["A"].detach(), snap["A"][0])
                and recursive_state_equal(opt.state[mods[0]["B"]], snap["state_B"][0])[0]
                and recursive_state_equal(opt.state[mods[0]["A"]], snap["state_A"][0])[0]
            )
        passed = bool(out["status"] == exp_st and out["rollback"] == exp_rb and rb_exact)
        rows.append({
            "case": cname, "expected": exp_st, "actual": out["status"],
            "reason": out["exception_msg"] or "ACCEPTED_1D",
            "rollback": out["rollback"], "bit_exact_rollback": rb_exact, "passed": passed,
        })
    return rows


# ============================================================
# Task 2: Exact post_A, post_B, post_state[A, B] Verification (8 Scenarios)
# ============================================================
def run_task2_exact_commit_state() -> List[Dict[str, Any]]:
    scenarios = [
        ("01_first_mod_fails", {0: ("QP", RuntimeError("mod0"))}),
        ("02_mid_mod_fails", {1: ("QP", RuntimeError("mod1"))}),
        ("03_last_mod_fails", {3: ("QP", RuntimeError("mod3"))}),
        ("04_multi_consec_fails", {1: ("QP", RuntimeError("m1")), 2: ("POST", ValueError("m2"))}),
        ("05_prev_commit_next_fail", {1: ("MGR", RuntimeError("m1_mgr"))}),
        ("06_qp_exception", {2: ("QP", np.linalg.LinAlgError("qp_la"))}),
        ("07_svd_exception", {2: ("SVD", np.linalg.LinAlgError("svd_la"))}),
        ("08_postcheck_exception", {2: ("POST", ValueError("post_val"))}),
    ]
    rows = []
    for sc_name, faults in scenarios:
        mods, opt, X, Ys, rng, _ = _setup(4, 23162)
        mgr = StrictM5TransactionManager(mods, opt)
        snap = mgr.snapshot_before_step()

        for i, m in enumerate(mods):
            torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Ys[i]).backward()
        opt.step()

        # Save EXACT post-opt.step() A, B, state[A], state[B] BEFORE M5!
        post_A = [m["A"].detach().clone() for m in mods]
        post_B = [m["B"].detach().clone() for m in mods]
        post_state_A = [copy.deepcopy(opt.state[m["A"]]) for m in mods]
        post_state_B = [copy.deepcopy(opt.state[m["B"]]) for m in mods]

        # Make non-failing modules have feasible-already anchors on even indices and active-M5 on odd indices
        # so we test BOTH exact A == post_A AND exact A == post_A + delta_A!
        H_all = []
        for i in range(4):
            h_i = _make_anchors([mods[i]], {"B": [snap["B"][i]], "A": [snap["A"][i]]}, rng, m_anchors=1, feasible_already=(i not in faults and i % 2 == 0))[0]
            H_all.append(h_i)

        qp_o, svd_o, post_o, mgr_f = {}, {}, {}, None
        for idx_f, (kind, exc) in faults.items():
            if kind == "QP":
                qp_o[idx_f] = _raise(exc)
            elif kind == "SVD":
                svd_o[idx_f] = _raise(exc)
            elif kind == "POST":
                post_o[idx_f] = _raise(exc)
            elif kind == "MGR":
                mgr_f = idx_f

        outcomes = mgr.commit_or_rollback_after_step(
            snap, H_all, qp_overrides=qp_o, svd_overrides=svd_o,
            postcheck_overrides=post_o, manager_fault_idx=mgr_f,
        )

        fail_ok, commit_A_exact, commit_B_exact, commit_opt_exact = True, True, True, True
        for i, m in enumerate(mods):
            if i in faults:
                if not (
                    outcomes[i]["rollback"]
                    and torch.equal(m["A"].detach(), snap["A"][i])
                    and torch.equal(m["B"].detach(), snap["B"][i])
                    and recursive_state_equal(opt.state[m["A"]], snap["state_A"][i])[0]
                    and recursive_state_equal(opt.state[m["B"]], snap["state_B"][i])[0]
                ):
                    fail_ok = False
            else:
                expected_A = post_A[i] + torch.from_numpy(outcomes[i]["delta_A"])
                if not torch.equal(m["A"].detach(), expected_A):
                    commit_A_exact = False
                if not torch.equal(m["B"].detach(), post_B[i]):
                    commit_B_exact = False
                if not (
                    recursive_state_equal(opt.state[m["A"]], post_state_A[i])[0]
                    and recursive_state_equal(opt.state[m["B"]], post_state_B[i])[0]
                ):
                    commit_opt_exact = False

        grads_ok = all(m["A"].grad is None and m["B"].grad is None for m in mods)
        passed = bool(fail_ok and commit_A_exact and commit_B_exact and commit_opt_exact and grads_ok)
        rows.append({
            "scenario": sc_name,
            "fail_exact": fail_ok,
            "commit_A_exact_match": commit_A_exact,
            "commit_B_exact_match": commit_B_exact,
            "commit_opt_A_B_exact_match": commit_opt_exact,
            "grads_cleared": grads_ok,
            "passed": passed,
        })
    return rows


# ============================================================
# Task 3: Full Recursive State Assertions on 6 Grad-Accum Scenarios
# ============================================================
def run_task3_grad_accum_full() -> List[Dict[str, Any]]:
    scenarios = [
        ("01_mb2_before_opt_step", 1, False, None, []),
        ("02_after_opt_step_before_m5", None, True, None, [0, 1, 2, 3]),
        ("03_first_mod_m5_fail", None, False, {0: _raise(RuntimeError("m0"))}, [0]),
        ("04_mid_mod_m5_fail", None, False, {1: _raise(RuntimeError("m1"))}, [1]),
        ("05_last_mod_m5_fail", None, False, {3: _raise(RuntimeError("m3"))}, [3]),
        ("06_normal_2mb_baseline", None, False, None, []),
    ]
    rows = []
    for sc_name, pre_mb, post_f, qp_o, expected_rb_indices in scenarios:
        mods, opt, X, Ys, rng, _ = _setup(4, 23163)
        mgr = StrictM5TransactionManager(mods, opt)
        pre_snap = mgr.snapshot_before_step()
        mbs = [(X[:4], [y[:4] for y in Ys]), (X[4:], [y[4:] for y in Ys])]

        post_cap: Dict[str, Any] = {}
        def _cap_post():
            post_cap["A"] = [m["A"].detach().clone() for m in mods]
            post_cap["B"] = [m["B"].detach().clone() for m in mods]
            post_cap["state_A"] = [copy.deepcopy(opt.state[m["A"]]) for m in mods]
            post_cap["state_B"] = [copy.deepcopy(opt.state[m["B"]]) for m in mods]

        res = mgr.run_grad_accum_step(
            mbs,
            lambda s: _make_anchors(mods, s, rng, m_anchors=1),
            pre_step_fault_mb=pre_mb,
            post_step_pre_m5_fault=post_f,
            m5_qp_overrides=qp_o,
            post_step_hook=_cap_post,
        )

        all_A_B_ok, all_opt_ok = True, True
        for i, m in enumerate(mods):
            if sc_name == "01_mb2_before_opt_step" or i in expected_rb_indices:
                if not (
                    torch.equal(m["A"].detach(), pre_snap["A"][i])
                    and torch.equal(m["B"].detach(), pre_snap["B"][i])
                ):
                    all_A_B_ok = False
                if not (
                    recursive_state_equal(opt.state[m["A"]], pre_snap["state_A"][i])[0]
                    and recursive_state_equal(opt.state[m["B"]], pre_snap["state_B"][i])[0]
                ):
                    all_opt_ok = False
            else:
                expected_A = post_cap["A"][i] + torch.from_numpy(res["outcomes"][i]["delta_A"])
                if not (
                    torch.equal(m["A"].detach(), expected_A)
                    and torch.equal(m["B"].detach(), post_cap["B"][i])
                ):
                    all_A_B_ok = False
                if not (
                    recursive_state_equal(opt.state[m["A"]], post_cap["state_A"][i])[0]
                    and recursive_state_equal(opt.state[m["B"]], post_cap["state_B"][i])[0]
                ):
                    all_opt_ok = False

        grads_ok = all(m["A"].grad is None and m["B"].grad is None for m in mods)
        steps_after = [int(opt.state[m["A"]]["step"].item()) for m in mods]

        # Step N+1 recovery
        res_next = mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng, m_anchors=1))
        next_ok = (
            res_next["step_phase"] == "POST_OPT_M5"
            and all(o["status"] == "PASS_FEASIBLE" and not o["rollback"] for o in res_next["outcomes"])
        )
        passed = bool(all_A_B_ok and all_opt_ok and grads_ok and next_ok)
        rows.append({
            "scenario": sc_name,
            "step_phase": res["step_phase"],
            "all_A_B_exact": all_A_B_ok,
            "all_opt_state_keys_exact": all_opt_ok,
            "grads_cleared": grads_ok,
            "steps_after_fault": str(steps_after),
            "next_step_recovered": next_ok,
            "passed": passed,
        })
    return rows


# ============================================================
# Task 4: Extra Transaction Boundary Audits (5 Boundaries + SIGINT)
# ============================================================
def run_task4_extra_boundaries() -> List[Dict[str, Any]]:
    rows = []

    # 1) H_all_fn() raises after opt.step() -> full rollback of all 4 modules + grads cleared
    mods, opt, X, Ys, rng, _ = _setup(4, 23164)
    mgr = StrictM5TransactionManager(mods, opt)
    pre_snap = mgr.snapshot_before_step()
    mbs = [(X[:4], [y[:4] for y in Ys]), (X[4:], [y[4:] for y in Ys])]
    res1 = mgr.run_grad_accum_step(mbs, _raise(RuntimeError("H_all_fn boom")))
    ok1 = (
        res1["global_rollback"]
        and all(
            torch.equal(mods[i]["A"].detach(), pre_snap["A"][i])
            and torch.equal(mods[i]["B"].detach(), pre_snap["B"][i])
            and recursive_state_equal(opt.state[mods[i]["A"]], pre_snap["state_A"][i])[0]
            and recursive_state_equal(opt.state[mods[i]["B"]], pre_snap["state_B"][i])[0]
            for i in range(4)
        )
        and all(m["A"].grad is None and m["B"].grad is None for m in mods)
    )
    rows.append({"boundary": "01_H_all_fn_raises", "expected": "GLOBAL_ROLLBACK_EXACT", "actual": res1["step_phase"], "note": "All 4 modules + opt states restored bit-exact", "passed": ok1})

    # 2) Manager loop raises on mod 1 -> mod 1 restored, others committed
    mods, opt, X, Ys, rng, _ = _setup(4, 23164)
    mgr = StrictM5TransactionManager(mods, opt)
    snap = mgr.snapshot_before_step()
    for i, m in enumerate(mods):
        torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Ys[i]).backward()
    opt.step()
    H_all = _make_anchors(mods, snap, rng)
    out2 = mgr.commit_or_rollback_after_step(snap, H_all, manager_fault_idx=1)
    ok2 = (
        out2[1]["status"] == "FAIL_MANAGER_EXCEPTION"
        and out2[1]["rollback"]
        and torch.equal(mods[1]["A"].detach(), snap["A"][1])
        and all(not out2[i]["rollback"] for i in [0, 2, 3])
        and all(m["A"].grad is None for m in mods)
    )
    rows.append({"boundary": "02_manager_loop_raises", "expected": "FAIL_MANAGER_EXCEPTION_AND_ROLLBACK", "actual": out2[1]["status"], "note": "Mod 1 rolled back bit-exact; mods 0,2,3 committed", "passed": ok2})

    # 3) restore_module() itself raises -> MUST NOT be swallowed; escalates as CriticalRollbackError!
    mods, opt, X, Ys, rng, _ = _setup(2, 23164)
    mgr = StrictM5TransactionManager(mods, opt, faulty_restore_idx=0)
    snap = mgr.snapshot_before_step()
    for i, m in enumerate(mods):
        torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Ys[i]).backward()
    opt.step()
    H_all = _make_anchors(mods, snap, rng)
    escalated = False
    try:
        mgr.commit_or_rollback_after_step(snap, H_all, qp_overrides={0: _raise(RuntimeError("trigger rollback"))})
    except CriticalRollbackError:
        escalated = True
    grads_cleared_even_on_fatal = all(m["A"].grad is None and m["B"].grad is None for m in mods)
    rows.append({"boundary": "03_restore_module_raises", "expected": "RAISE_CriticalRollbackError", "actual": "CriticalRollbackError" if escalated else "SWALLOWED", "note": f"Fatal rollback failure escalated immediately; finally cleared grads={grads_cleared_even_on_fatal}", "passed": bool(escalated and grads_cleared_even_on_fatal)})

    # 4) KeyboardInterrupt MUST NOT be swallowed (BaseException propagation) + grads cleared by finally
    mods, opt, X, Ys, rng, _ = _setup(2, 23164)
    mgr = StrictM5TransactionManager(mods, opt)
    snap = mgr.snapshot_before_step()
    for i, m in enumerate(mods):
        torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Ys[i]).backward()
    opt.step()
    H_all = _make_anchors(mods, snap, rng)
    kb_propagated = False
    try:
        mgr.commit_or_rollback_after_step(snap, H_all, manager_base_exc_idx=0)
    except KeyboardInterrupt:
        kb_propagated = True
    grads_after_kb = all(m["A"].grad is None and m["B"].grad is None for m in mods)
    rows.append({"boundary": "04_KeyboardInterrupt_not_swallowed", "expected": "PROPAGATE_KeyboardInterrupt", "actual": "KeyboardInterrupt" if kb_propagated else "SWALLOWED", "note": f"BaseException propagated cleanly; finally cleared grads={grads_after_kb}", "passed": bool(kb_propagated and grads_after_kb)})

    # 5A) Unrelated param in shared optimizer with zero_grad_scope='optimizer' -> EXPOSES LIMITATION!
    mods, opt, X, Ys, rng, P_other = _setup(2, 23164, extra_param=True)
    mgr_opt = StrictM5TransactionManager(mods, opt, zero_grad_scope="optimizer")
    snap = mgr_opt.snapshot_before_step()
    for i, m in enumerate(mods):
        torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Ys[i]).backward()
    (P_other ** 2).sum().backward()
    P_other_grad_before = P_other.grad.detach().clone()
    opt.step()
    H_all = _make_anchors(mods, snap, rng)
    mgr_opt.commit_or_rollback_after_step(snap, H_all)
    opt_wiped_unrelated = (P_other.grad is None)
    rows.append({"boundary": "05a_unrelated_param_optimizer_zero_grad", "expected": "EXPOSES_UNRELATED_GRAD_WIPE", "actual": "WIPED_UNRELATED_GRAD" if opt_wiped_unrelated else "PRESERVED", "note": "LIMITATION CONFIRMED: optimizer.zero_grad() wipes non-LoRA P_other.grad in shared optimizer", "passed": opt_wiped_unrelated})

    # 5B) Scoped zero_grad_scope='lora_only' -> preserves unrelated P_other.grad while clearing LoRA grads!
    mods, opt, X, Ys, rng, P_other = _setup(2, 23164, extra_param=True)
    mgr_scoped = StrictM5TransactionManager(mods, opt, zero_grad_scope="lora_only")
    snap = mgr_scoped.snapshot_before_step()
    for i, m in enumerate(mods):
        torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Ys[i]).backward()
    (P_other ** 2).sum().backward()
    P_other_grad_before = P_other.grad.detach().clone()
    opt.step()
    H_all = _make_anchors(mods, snap, rng)
    mgr_scoped.commit_or_rollback_after_step(snap, H_all)
    lora_cleared = all(m["A"].grad is None and m["B"].grad is None for m in mods)
    unrelated_preserved = (P_other.grad is not None and torch.equal(P_other.grad, P_other_grad_before))
    rows.append({"boundary": "05b_unrelated_param_scoped_lora_only", "expected": "PRESERVES_UNRELATED_GRAD", "actual": "PRESERVED" if unrelated_preserved else "WIPED", "note": "Scoped LoRA-only grad clear cleans LoRA grads without touching unrelated P_other.grad", "passed": bool(lora_cleared and unrelated_preserved)})

    return rows


def main() -> None:
    t0 = time.perf_counter()
    print("[ENV]", json.dumps(get_env_info(), indent=2))

    for name, fn, fname in [
        ("TASK1 STRICT SHAPE", run_task1_strict_shape, "task1_strict_shape_validation.csv"),
        ("TASK2 EXACT COMMIT", run_task2_exact_commit_state, "task2_exact_commit_state.csv"),
        ("TASK3 GRAD-ACCUM FULL", run_task3_grad_accum_full, "task3_grad_accum_full_state.csv"),
        ("TASK4 EXTRA BOUNDARIES", run_task4_extra_boundaries, "task4_extra_boundaries.csv"),
    ]:
        rows = fn()
        with open(fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"[{name}] pass={sum(x['passed'] for x in rows)}/{len(rows)}")

    print(f"[DONE] total_elapsed_sec={time.perf_counter() - t0:.2f}")


if __name__ == "__main__":
    main()
