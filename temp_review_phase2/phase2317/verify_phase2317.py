#!/usr/bin/env python3
"""
Phase 2.3.17 — Fatal Rollback & Whole-Step Interruption Safety Audit (CPU-only).
Standalone CPU transactional harness (NOT production train_loop4.py).
Covers:
  - Task 1: Whole-step finally-guaranteed managed-LoRA grad cleanup across Exception,
            KeyboardInterrupt, SystemExit, CriticalRollbackError, and cleanup-error chaining
  - Task 2 & Task 3: Compound exception & interruption audit (Scenarios A-F) with explicit
            interruption policy, honest partial-commit limitation, and FATAL_ROLLBACK_FAILURE tagging
  - Task 4: Explicit +Inf, -Inf, and NaN multiplier rejection tests (fixing naming consistency)
  - Task 5: Step N+1 recovery for clean rollbacks vs hard CorruptedTransactionStateError refusal
            on FATAL_ROLLBACK_FAILURE (requiring process termination / re-initialization)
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
    """Raised when rollback itself fails; model/optimizer state is corrupted and must terminate."""

    def __init__(self, msg: str, failed_modules: List[int], trigger_exc: Optional[BaseException] = None):
        super().__init__(msg)
        self.failed_modules = failed_modules
        self.trigger_exc = trigger_exc


class CorruptedTransactionStateError(RuntimeError):
    """Raised if caller attempts Step N+1 after a FATAL_ROLLBACK_FAILURE."""


class CleanupAfterExceptionError(RuntimeError):
    """Raised if finally-cleanup fails while another exception is active, preserving both."""

    def __init__(self, orig_exc: BaseException, cleanup_exc: BaseException):
        super().__init__(f"Cleanup failed ({type(cleanup_exc).__name__}: {cleanup_exc}) after ({type(orig_exc).__name__}: {orig_exc})")
        self.orig_exc = orig_exc
        self.cleanup_exc = cleanup_exc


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
# Core Dual QP Solver & Per-Anchor Postcheck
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
        return {"status": "FAIL_NON_PSD", "lam": np.zeros(m), "obj": float("nan")}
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


def evaluate_per_anchor_postcheck(B_old, A_old, B_new, A_final, H_list):
    W_old, W_new = B_old @ A_old, B_new @ A_final
    dW = W_new - W_old
    if not np.all(np.isfinite(dW)):
        return "FAIL_POSTCHECK", []
    max_dW, norm_dW = float(np.max(np.abs(dW))), float(np.linalg.norm(dW))
    norm_W_sum = float(np.linalg.norm(W_old) + np.linalg.norm(W_new))
    dim_factor = math.sqrt(float(dW.shape[0] * dW.shape[1]))
    recs, overall = [], "PASS_FEASIBLE"
    for s_idx, H_s in enumerate(H_list):
        max_H, norm_H = float(np.max(np.abs(H_s))), float(np.linalg.norm(H_s))
        c_abs = float(np.sum(dW * H_s))
        if max_dW == 0.0 or max_H == 0.0:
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


def m5_strict_solve(module_id, B_old, A_old, B_new, A_new, H_list, qp_override=None):
    B_old, A_old = np.asarray(B_old, dtype=np.float64), np.asarray(A_old, dtype=np.float64)
    B_new, A_new = np.asarray(B_new, dtype=np.float64), np.asarray(A_new, dtype=np.float64)
    H_list = [np.asarray(H, dtype=np.float64) for H in H_list]
    m = len(H_list)
    pre_st, pre_recs = evaluate_per_anchor_postcheck(B_old, A_old, B_new, A_new, H_list)
    dW_cand = (B_new @ A_new) - (B_old @ A_old)
    cand_norm = float(np.linalg.norm(dW_cand))
    if pre_st == "PASS_FEASIBLE" and qp_override is None:
        return {"status": "PASS_FEASIBLE", "A_final": A_new.copy(), "delta_A": np.zeros_like(A_new), "msg": "ALREADY_FEASIBLE"}

    U_b, s_b, Vt_b = np.linalg.svd(B_new, full_matrices=False)
    s_max = float(s_b[0]) if len(s_b) > 0 else 0.0
    if s_max <= UNDERFLOW_FLOOR:
        return {"status": "FAIL_QP", "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old), "msg": "RANK_0"}
    mask = s_b > 1e-12 * s_max
    U_r, s_r, Vt_r = U_b[:, mask], s_b[mask], Vt_b[mask, :]
    Z_list = [U_r.T @ H_s for H_s in H_list]
    z_norms = [float(np.linalg.norm(Z_s)) for Z_s in Z_list]
    h_norms = [float(np.linalg.norm(H_s)) for H_s in H_list]
    active_idx = [i for i in range(m) if h_norms[i] > UNDERFLOW_FLOOR and z_norms[i] > 1e-12 * h_norms[i]]
    if not active_idx or cand_norm <= UNDERFLOW_FLOOR:
        return {"status": "FAIL_QP", "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old), "msg": "INFEASIBLE"}

    m_act = len(active_idx)
    Z_hat = [Z_list[i] / z_norms[i] for i in active_idx]
    K_hat = np.array([[float(np.sum(Z_hat[i] * Z_hat[j])) for j in range(m_act)] for i in range(m_act)])
    b_hat = np.array([-pre_recs[orig_i]["c_abs"] / (z_norms[orig_i] * cand_norm) for orig_i in active_idx])

    solver_fn = qp_override if qp_override is not None else solve_dual_qp_kkt_strict
    try:
        qp = solver_fn(K_hat, b_hat)
    except Exception as exc:
        return {"status": "FAIL_QP_EXCEPTION", "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old), "msg": f"{type(exc).__name__}: {exc}"}

    if not isinstance(qp, dict) or "status" not in qp or "lam" not in qp:
        return {"status": "FAIL_QP_MALFORMED", "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old), "msg": "SCHEMA_ERROR"}
    if qp["status"] != "PASS_FEASIBLE":
        return {"status": "FAIL_QP", "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old), "msg": str(qp["status"])}

    lam_hat = np.asarray(qp["lam"], dtype=np.float64)
    if lam_hat.ndim != 1 or lam_hat.shape != (m_act,):
        return {"status": "FAIL_QP_MALFORMED", "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old), "msg": f"SHAPE_{lam_hat.shape}"}
    if not np.all(np.isfinite(lam_hat)):
        kind = "NAN" if np.any(np.isnan(lam_hat)) else ("POS_INF" if np.any(np.isposinf(lam_hat)) else "NEG_INF")
        return {"status": "FAIL_QP_MALFORMED", "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old), "msg": f"NONFINITE_{kind}"}
    if np.any(lam_hat < -1e-9 * max(1.0, float(np.linalg.norm(lam_hat)))):
        return {"status": "FAIL_QP_MALFORMED", "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old), "msg": "NEGATIVE_LAM"}

    Y_sum = sum((float(lam_hat[a_i]) * cand_norm) * Z_hat[a_i] for a_i in range(m_act))
    delta_A = Vt_r.T @ (Y_sum / s_r[:, None])
    A_final = A_new + delta_A
    post_st, _ = evaluate_per_anchor_postcheck(B_old, A_old, B_new, A_final, H_list)
    if post_st != "PASS_FEASIBLE":
        return {"status": "FAIL_POSTCHECK", "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old), "msg": post_st}
    return {"status": "PASS_FEASIBLE", "A_final": A_final, "delta_A": delta_A, "msg": "OK"}


# ============================================================
# Whole-Step Interruption-Safe & Fatal-Rollback-Aware Transaction Manager
# ============================================================
class WholeStepSafeM5Manager:
    """
    Standalone CPU transactional manager (NOT production train_loop4.py).
    Explicit Interruption & Fatal Rollback Policy:
      1) Entire run_grad_accum_step() is wrapped in outer try/finally that ALWAYS clears
         managed LoRA gradients (lora_only) without wiping unrelated optimizer parameters,
         and without overwriting an active original exception if cleanup itself fails.
      2) Pre-opt.step() Exception or KeyboardInterrupt/SystemExit: do NOT rollback untouched
         params/opt; clear grads in finally; re-raise BaseException (never swallowed).
      3) Post-opt.step(), Pre-M5 Exception or KeyboardInterrupt/SystemExit: attempt global
         restore_all_modules(snap); if restore fails -> mark corrupted_state=True and raise
         CriticalRollbackError; if restore succeeds -> re-raise BaseException (or return abort on Exception).
      4) Mid-M5-loop KeyboardInterrupt/SystemExit: roll back remaining UNCOMMITTED modules
         [idx .. n-1] so no unverified opt.step() weights remain, record explicit
         interrupted_partial_commit metadata (committed vs rolled_back), and re-raise BaseException.
         (Limitation: per-module isolated commits are NOT globally atomic across an interrupt.)
      5) Any restore_module() failure sets self.corrupted_state=True, records corrupted_modules,
         raises CriticalRollbackError, and blocks all future steps with CorruptedTransactionStateError.
    """

    def __init__(
        self,
        modules: List[Dict[str, Any]],
        optimizer: torch.optim.Optimizer,
        faulty_restore_idx: Optional[int] = None,
        faulty_cleanup: bool = False,
    ):
        self.modules = modules
        self.optimizer = optimizer
        self.faulty_restore_idx = faulty_restore_idx
        self.faulty_cleanup = faulty_cleanup
        self.corrupted_state = False
        self.corrupted_modules: List[int] = []
        self.last_interrupt_report: Optional[Dict[str, Any]] = None

    def _clear_managed_lora_grads(self, in_finally: bool = False) -> None:
        if in_finally and self.faulty_cleanup:
            raise RuntimeError("Injected cleanup failure inside finally")
        for m in self.modules:
            m["A"].grad = None
            m["B"].grad = None

    def snapshot_before_step(self) -> Dict[str, Any]:
        return {
            "B": [m["B"].detach().clone() for m in self.modules],
            "A": [m["A"].detach().clone() for m in self.modules],
            "state_B": [copy.deepcopy(self.optimizer.state.get(m["B"], None)) for m in self.modules],
            "state_A": [copy.deepcopy(self.optimizer.state.get(m["A"], None)) for m in self.modules],
        }

    def restore_module(self, idx: int, snap: Dict[str, Any], trigger_exc: Optional[BaseException] = None) -> None:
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
            self.corrupted_state = True
            if idx not in self.corrupted_modules:
                self.corrupted_modules.append(idx)
            raise CriticalRollbackError(
                f"FATAL_ROLLBACK_FAILURE on module idx={idx}: {exc}",
                failed_modules=[idx],
                trigger_exc=trigger_exc,
            ) from exc

    def restore_indices_best_effort(self, indices: List[int], snap: Dict[str, Any], trigger_exc: Optional[BaseException] = None) -> None:
        """Attempts to restore every index in `indices`; if any fail, records ALL failed indices and raises CriticalRollbackError."""
        failed: List[int] = []
        first_err: Optional[Exception] = None
        for idx in indices:
            try:
                self.restore_module(idx, snap, trigger_exc=trigger_exc)
            except CriticalRollbackError as cre:
                failed.append(idx)
                if first_err is None:
                    first_err = cre
        if failed:
            self.corrupted_state = True
            for i in failed:
                if i not in self.corrupted_modules:
                    self.corrupted_modules.append(i)
            raise CriticalRollbackError(
                f"FATAL_ROLLBACK_FAILURE on modules {failed}",
                failed_modules=failed,
                trigger_exc=trigger_exc,
            ) from first_err

    def run_grad_accum_step(
        self,
        microbatches: List[Tuple[torch.Tensor, List[torch.Tensor]]],
        H_all_fn: Callable[[Dict[str, Any]], List[List[np.ndarray]]],
        pre_step_fault: Optional[Tuple[int, BaseException]] = None,
        post_step_hook: Optional[Callable[[], None]] = None,
        m5_qp_overrides: Optional[Dict[int, Callable]] = None,
        m5_loop_interrupt_idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        if self.corrupted_state:
            raise CorruptedTransactionStateError(
                f"Refusing to run step: manager is in FATAL_ROLLBACK_FAILURE state (corrupted_modules={self.corrupted_modules}). Must terminate/re-init."
            )

        snap = self.snapshot_before_step()
        opt_step_executed = False
        m5_qp_overrides = m5_qp_overrides or {}
        committed_indices: List[int] = []
        active_exc: Optional[BaseException] = None
        self.last_interrupt_report = None

        try:
            self._clear_managed_lora_grads()
            n_mb = len(microbatches)
            for mb_idx, (X_mb, Ys_mb) in enumerate(microbatches):
                if pre_step_fault is not None and pre_step_fault[0] == mb_idx:
                    raise pre_step_fault[1]
                for m_i, m in enumerate(self.modules):
                    loss = torch.nn.functional.mse_loss(X_mb @ (m["B"] @ m["A"]).T, Ys_mb[m_i]) / float(n_mb)
                    loss.backward()

            self.optimizer.step()
            opt_step_executed = True

            if post_step_hook is not None:
                post_step_hook()

            H_all = H_all_fn(snap)

            # Per-module M5 loop
            outcomes = []
            for idx, m in enumerate(self.modules):
                if m5_loop_interrupt_idx == idx:
                    raise KeyboardInterrupt(f"Simulated SIGINT inside M5 loop at module idx={idx}")
                res = m5_strict_solve(
                    m["id"],
                    snap["B"][idx].numpy(), snap["A"][idx].numpy(),
                    m["B"].detach().numpy(), m["A"].detach().numpy(),
                    H_all[idx],
                    qp_override=m5_qp_overrides.get(idx),
                )
                if res["status"] == "PASS_FEASIBLE":
                    with torch.no_grad():
                        m["A"].copy_(torch.from_numpy(res["A_final"]))
                    res["rollback"] = False
                    committed_indices.append(idx)
                else:
                    self.restore_module(idx, snap)
                    res["rollback"] = True
                outcomes.append(res)

            return {
                "step_phase": "POST_OPT_M5_COMPLETE",
                "opt_step_executed": True,
                "outcomes": outcomes,
                "committed_indices": committed_indices,
                "snap": snap,
            }

        except CriticalRollbackError as cre:
            active_exc = cre
            raise
        except Exception as exc:
            active_exc = exc
            if opt_step_executed:
                # Roll back all uncommitted modules (all modules if before M5 loop)
                uncommitted = [i for i in range(len(self.modules)) if i not in committed_indices]
                self.restore_indices_best_effort(uncommitted, snap, trigger_exc=exc)
                return {
                    "step_phase": "POST_OPT_EXCEPTION_ROLLED_BACK",
                    "opt_step_executed": True,
                    "rolled_back_indices": uncommitted,
                    "committed_indices": committed_indices,
                    "exc_type": type(exc).__name__,
                    "exc_msg": str(exc),
                    "snap": snap,
                }
            else:
                return {
                    "step_phase": "PRE_OPT_EXCEPTION_ABORTED",
                    "opt_step_executed": False,
                    "rolled_back_indices": [],
                    "committed_indices": [],
                    "exc_type": type(exc).__name__,
                    "exc_msg": str(exc),
                    "snap": snap,
                }
        except BaseException as bexc:
            # KeyboardInterrupt / SystemExit — NEVER swallowed!
            active_exc = bexc
            if not opt_step_executed:
                self.last_interrupt_report = {
                    "phase": "PRE_OPT_STEP_INTERRUPT",
                    "committed_indices": [],
                    "rolled_back_indices": [],
                    "partial_commit": False,
                }
            else:
                uncommitted = [i for i in range(len(self.modules)) if i not in committed_indices]
                self.restore_indices_best_effort(uncommitted, snap, trigger_exc=bexc)
                self.last_interrupt_report = {
                    "phase": "MID_M5_LOOP_INTERRUPT" if committed_indices else "POST_OPT_PRE_M5_INTERRUPT",
                    "committed_indices": list(committed_indices),
                    "rolled_back_indices": uncommitted,
                    "partial_commit": len(committed_indices) > 0,
                }
            raise
        finally:
            try:
                self._clear_managed_lora_grads(in_finally=True)
            except Exception as cleanup_exc:
                if active_exc is not None:
                    raise CleanupAfterExceptionError(active_exc, cleanup_exc) from active_exc
                raise


def _setup(n_mod: int, seed: int, d_out: int = 20, d_in: int = 20, r: int = 4):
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
    for i, m in enumerate(mods):
        torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Ys[i]).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    mbs = [(X[:4], [y[:4] for y in Ys]), (X[4:], [y[4:] for y in Ys])]
    return mods, opt, mbs, rng


def _make_anchors(mods, snap, rng, m_anchors: int = 1, d_out: int = 20, d_in: int = 20):
    H_all = []
    for i, m in enumerate(mods):
        Bo, Ao = snap["B"][i].numpy(), snap["A"][i].numpy()
        Bn, An = m["B"].detach().numpy(), m["A"].detach().numpy()
        dW_c = (Bn @ An) - (Bo @ Ao)
        U_n, _, _ = np.linalg.svd(Bn, full_matrices=False)
        P_n = U_n @ U_n.T
        Hs = []
        for a in range(m_anchors):
            noise = rng.standard_normal((d_out, d_in)) * max(1e-12, float(np.linalg.norm(dW_c))) / float(d_out)
            Hs.append(P_n @ (-(1.0 - 0.2 * a) * dW_c + 0.35 * noise))
        H_all.append(Hs)
    return H_all


def _raise(exc: BaseException):
    def _f(*args, **kwargs):
        raise exc
    return _f


# ============================================================
# Tasks 1, 2, 3, 5: Compound Exception, Fatal Rollback & Interruption Suite
# ============================================================
def run_compound_and_interrupt_suite() -> List[Dict[str, Any]]:
    rows = []

    # --- Scenario A: H_all_fn() raises RuntimeError -> restore_module(1) raises RuntimeError -> FATAL_ROLLBACK_FAILURE ---
    mods, opt, mbs, rng = _setup(4, 23171)
    mgr = WholeStepSafeM5Manager(mods, opt, faulty_restore_idx=1)
    fatal_raised, failed_mods = False, []
    try:
        mgr.run_grad_accum_step(mbs, _raise(RuntimeError("H_all_fn failed")))
    except CriticalRollbackError as cre:
        fatal_raised = True
        failed_mods = cre.failed_modules
    grads_cleared = all(m["A"].grad is None and m["B"].grad is None for m in mods)
    refused_next = False
    try:
        mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng))
    except CorruptedTransactionStateError:
        refused_next = True
    rows.append({
        "scenario": "A_Hall_fn_then_restore_fails",
        "classification": "FATAL_ROLLBACK_FAILURE",
        "exception_behavior": f"CriticalRollbackError(failed={failed_mods})" if fatal_raised else "WRONG",
        "grads_cleared": grads_cleared,
        "partial_commit": False,
        "unrecovered_modules": str(mgr.corrupted_modules),
        "next_step_policy": "REFUSED_CORRUPTED" if refused_next else "ERR_ALLOWED",
        "verdict": "FATAL" if (fatal_raised and grads_cleared and mgr.corrupted_state and refused_next) else "FAIL",
    })

    # --- Scenario B: post_step_hook() raises RuntimeError -> global rollback fails on idx=2 -> FATAL_ROLLBACK_FAILURE ---
    mods, opt, mbs, rng = _setup(4, 23172)
    mgr = WholeStepSafeM5Manager(mods, opt, faulty_restore_idx=2)
    fatal_raised, failed_mods = False, []
    try:
        mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng), post_step_hook=_raise(RuntimeError("post_step_hook failed")))
    except CriticalRollbackError as cre:
        fatal_raised = True
        failed_mods = cre.failed_modules
    grads_cleared = all(m["A"].grad is None and m["B"].grad is None for m in mods)
    refused_next = False
    try:
        mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng))
    except CorruptedTransactionStateError:
        refused_next = True
    rows.append({
        "scenario": "B_post_step_hook_then_restore_fails",
        "classification": "FATAL_ROLLBACK_FAILURE",
        "exception_behavior": f"CriticalRollbackError(failed={failed_mods})" if fatal_raised else "WRONG",
        "grads_cleared": grads_cleared,
        "partial_commit": False,
        "unrecovered_modules": str(mgr.corrupted_modules),
        "next_step_policy": "REFUSED_CORRUPTED" if refused_next else "ERR_ALLOWED",
        "verdict": "FATAL" if (fatal_raised and grads_cleared and mgr.corrupted_state and refused_next) else "FAIL",
    })

    # --- Scenario C: MB2 KeyboardInterrupt before opt.step() ---
    mods, opt, mbs, rng = _setup(4, 23173)
    mgr = WholeStepSafeM5Manager(mods, opt)
    pre_snap = mgr.snapshot_before_step()
    kb_raised = False
    try:
        mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng), pre_step_fault=(1, KeyboardInterrupt("MB2 SIGINT")))
    except KeyboardInterrupt:
        kb_raised = True
    grads_cleared = all(m["A"].grad is None and m["B"].grad is None for m in mods)
    state_unchanged = all(
        torch.equal(mods[i]["A"].detach(), pre_snap["A"][i])
        and torch.equal(mods[i]["B"].detach(), pre_snap["B"][i])
        and recursive_state_equal(opt.state[mods[i]["A"]], pre_snap["state_A"][i])[0]
        and recursive_state_equal(opt.state[mods[i]["B"]], pre_snap["state_B"][i])[0]
        for i in range(4)
    )
    res_next = mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng))
    next_ok = (
        res_next["step_phase"] == "POST_OPT_M5_COMPLETE"
        and [int(opt.state[m["A"]]["step"].item()) for m in mods] == [2, 2, 2, 2]
        and all(m["A"].grad is None for m in mods)
    )
    rows.append({
        "scenario": "C_mb2_KeyboardInterrupt_pre_opt",
        "classification": "CLEAN_PRE_STEP_INTERRUPT",
        "exception_behavior": "KeyboardInterrupt_PROPAGATED" if kb_raised else "SWALLOWED",
        "grads_cleared": grads_cleared,
        "partial_commit": False,
        "unrecovered_modules": "[]",
        "next_step_policy": "STEP_N+1_RECOVERED" if next_ok else "FAILED",
        "verdict": "PASS" if (kb_raised and grads_cleared and state_unchanged and next_ok) else "FAIL",
    })

    # --- Scenario D: KeyboardInterrupt after opt.step(), before M5 ---
    mods, opt, mbs, rng = _setup(4, 23174)
    mgr = WholeStepSafeM5Manager(mods, opt)
    pre_snap = mgr.snapshot_before_step()
    kb_raised = False
    try:
        mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng), post_step_hook=_raise(KeyboardInterrupt("POST_OPT SIGINT")))
    except KeyboardInterrupt:
        kb_raised = True
    grads_cleared = all(m["A"].grad is None and m["B"].grad is None for m in mods)
    all_restored = all(
        torch.equal(mods[i]["A"].detach(), pre_snap["A"][i])
        and torch.equal(mods[i]["B"].detach(), pre_snap["B"][i])
        and recursive_state_equal(opt.state[mods[i]["A"]], pre_snap["state_A"][i])[0]
        and recursive_state_equal(opt.state[mods[i]["B"]], pre_snap["state_B"][i])[0]
        for i in range(4)
    )
    res_next = mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng))
    next_ok = (
        res_next["step_phase"] == "POST_OPT_M5_COMPLETE"
        and [int(opt.state[m["A"]]["step"].item()) for m in mods] == [2, 2, 2, 2]
        and all(m["A"].grad is None for m in mods)
    )
    rows.append({
        "scenario": "D_post_opt_pre_m5_KeyboardInterrupt",
        "classification": "GLOBAL_ROLLBACK_ON_INTERRUPT",
        "exception_behavior": "KeyboardInterrupt_PROPAGATED" if kb_raised else "SWALLOWED",
        "grads_cleared": grads_cleared,
        "partial_commit": False,
        "unrecovered_modules": "[]",
        "next_step_policy": "STEP_N+1_RECOVERED" if next_ok else "FAILED",
        "verdict": "PASS" if (kb_raised and grads_cleared and all_restored and next_ok) else "FAIL",
    })

    # --- Scenario E: KeyboardInterrupt inside M5 module loop at idx=2 (mods 0,1 committed; mods 2,3 rolled back -> PARTIAL COMMIT documented!) ---
    mods, opt, mbs, rng = _setup(4, 23175)
    mgr = WholeStepSafeM5Manager(mods, opt)
    pre_snap = mgr.snapshot_before_step()
    kb_raised = False
    try:
        mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng), m5_loop_interrupt_idx=2)
    except KeyboardInterrupt:
        kb_raised = True
    grads_cleared = all(m["A"].grad is None and m["B"].grad is None for m in mods)
    steps_after = [int(opt.state[m["A"]]["step"].item()) for m in mods]
    uncommitted_restored = all(
        torch.equal(mods[i]["A"].detach(), pre_snap["A"][i])
        and torch.equal(mods[i]["B"].detach(), pre_snap["B"][i])
        and recursive_state_equal(opt.state[mods[i]["A"]], pre_snap["state_A"][i])[0]
        and recursive_state_equal(opt.state[mods[i]["B"]], pre_snap["state_B"][i])[0]
        for i in [2, 3]
    )
    rep = mgr.last_interrupt_report or {}
    partial_documented = bool(rep.get("partial_commit") is True and rep.get("committed_indices") == [0, 1] and rep.get("rolled_back_indices") == [2, 3])
    rows.append({
        "scenario": "E_mid_m5_loop_KeyboardInterrupt",
        "classification": "PARTIAL_COMMIT_INTERRUPTED",
        "exception_behavior": "KeyboardInterrupt_PROPAGATED" if kb_raised else "SWALLOWED",
        "grads_cleared": grads_cleared,
        "partial_commit": True,
        "unrecovered_modules": f"committed=[0,1];rolled_back=[2,3];steps={steps_after}",
        "next_step_policy": "NOT_GLOBALLY_ATOMIC_DOCUMENTED",
        "verdict": "PASS" if (kb_raised and grads_cleared and uncommitted_restored and partial_documented and steps_after == [2, 2, 1, 1]) else "FAIL",
    })

    # --- Scenario F: M5 rollback itself fails on idx=1 -> FATAL_ROLLBACK_FAILURE ---
    mods, opt, mbs, rng = _setup(4, 23176)
    mgr = WholeStepSafeM5Manager(mods, opt, faulty_restore_idx=1)
    fatal_raised, failed_mods = False, []
    try:
        mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng), m5_qp_overrides={1: _raise(RuntimeError("mod1 QP fail"))})
    except CriticalRollbackError as cre:
        fatal_raised = True
        failed_mods = cre.failed_modules
    grads_cleared = all(m["A"].grad is None and m["B"].grad is None for m in mods)
    refused_next = False
    try:
        mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng))
    except CorruptedTransactionStateError:
        refused_next = True
    rows.append({
        "scenario": "F_m5_rollback_restore_fails",
        "classification": "FATAL_ROLLBACK_FAILURE",
        "exception_behavior": f"CriticalRollbackError(failed={failed_mods})" if fatal_raised else "WRONG",
        "grads_cleared": grads_cleared,
        "partial_commit": True,
        "unrecovered_modules": str(mgr.corrupted_modules),
        "next_step_policy": "REFUSED_CORRUPTED" if refused_next else "ERR_ALLOWED",
        "verdict": "FATAL" if (fatal_raised and grads_cleared and mgr.corrupted_state and refused_next) else "FAIL",
    })

    # --- Scenario G: Cleanup error chaining (finally fails while RuntimeError is active -> preserves BOTH!) ---
    mods, opt, mbs, rng = _setup(2, 23177)
    mgr = WholeStepSafeM5Manager(mods, opt, faulty_cleanup=True)
    chained_ok = False
    try:
        mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng), pre_step_fault=(0, ValueError("orig_mb0_err")))
    except CleanupAfterExceptionError as cae:
        chained_ok = (isinstance(cae.orig_exc, ValueError) and isinstance(cae.cleanup_exc, RuntimeError) and cae.__cause__ is cae.orig_exc)
    rows.append({
        "scenario": "G_cleanup_failure_preserves_orig_exc",
        "classification": "CLEANUP_CHAINED_PRESERVED",
        "exception_behavior": "CleanupAfterExceptionError(__cause__=ValueError)" if chained_ok else "OVERWRITTEN",
        "grads_cleared": False,
        "partial_commit": False,
        "unrecovered_modules": "[]",
        "next_step_policy": "N/A",
        "verdict": "PASS" if chained_ok else "FAIL",
    })

    return rows


# ============================================================
# Task 4: Explicit +Inf, -Inf, and NaN Multiplier Rejection Tests
# ============================================================
def run_task4_inf_nan_tests() -> List[Dict[str, Any]]:
    def _real_lam(K, b):
        return solve_dual_qp_kkt_strict(K, b)["lam"]

    cases = [
        ("01_valid_1d_m2", lambda K, b: {"status": "PASS_FEASIBLE", "lam": _real_lam(K, b)}, "PASS_FEASIBLE", False),
        ("02_pos_inf_1d", lambda K, b: {"status": "PASS_FEASIBLE", "lam": np.array([np.inf, 0.1])}, "FAIL_QP_MALFORMED", True),
        ("03_neg_inf_1d", lambda K, b: {"status": "PASS_FEASIBLE", "lam": np.array([-np.inf, 0.1])}, "FAIL_QP_MALFORMED", True),
        ("04_nan_1d", lambda K, b: {"status": "PASS_FEASIBLE", "lam": np.array([np.nan, 0.1])}, "FAIL_QP_MALFORMED", True),
    ]
    rows = []
    for cname, fn, exp_st, exp_rb in cases:
        mods, opt, mbs, rng = _setup(1, 23178)
        mgr = WholeStepSafeM5Manager(mods, opt)
        pre_snap = mgr.snapshot_before_step()
        res = mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng, m_anchors=2), m5_qp_overrides={0: fn})
        out = res["outcomes"][0]
        rb_exact = True
        if exp_rb:
            rb_exact = (
                out["rollback"]
                and torch.equal(mods[0]["A"].detach(), pre_snap["A"][0])
                and torch.equal(mods[0]["B"].detach(), pre_snap["B"][0])
                and recursive_state_equal(opt.state[mods[0]["A"]], pre_snap["state_A"][0])[0]
                and recursive_state_equal(opt.state[mods[0]["B"]], pre_snap["state_B"][0])[0]
                and mods[0]["A"].grad is None and mods[0]["B"].grad is None
            )
        passed = bool(out["status"] == exp_st and out["rollback"] == exp_rb and rb_exact)
        rows.append({
            "case": cname,
            "expected": exp_st,
            "actual": out["status"],
            "detail": out["msg"],
            "rollback": out["rollback"],
            "bit_exact_rollback": rb_exact,
            "verdict": "PASS" if passed else "FAIL",
        })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    print("[ENV]", json.dumps(get_env_info(), indent=2))

    r_comp = run_compound_and_interrupt_suite()
    with open("task1_2_3_5_compound_and_interrupt.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r_comp[0].keys()))
        w.writeheader()
        w.writerows(r_comp)
    n_pass = sum(x["verdict"] == "PASS" for x in r_comp)
    n_fatal = sum(x["verdict"] == "FATAL" for x in r_comp)
    n_fail = sum(x["verdict"] == "FAIL" for x in r_comp)
    print(f"[TASKS 1/2/3/5 COMPOUND & INTERRUPT] PASS={n_pass} FATAL={n_fatal} FAIL={n_fail}")

    r_inf = run_task4_inf_nan_tests()
    with open("task4_inf_nan_multipliers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r_inf[0].keys()))
        w.writeheader()
        w.writerows(r_inf)
    print(f"[TASK4 INF/NAN] PASS={sum(x['verdict']=='PASS' for x in r_inf)}/{len(r_inf)}")

    print(f"[DONE] total_elapsed_sec={time.perf_counter() - t0:.2f}")


if __name__ == "__main__":
    main()
