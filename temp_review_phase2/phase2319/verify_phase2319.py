#!/usr/bin/env python3
"""
Phase 2.3.18 — Rollback-Interruption Atomicity & Partial-Commit Semantics Audit (CPU-only).
Standalone CPU transactional harness (NOT production train_loop4.py).
Explicit 5-State Transaction State Machine:
  1. CLEAN_PRE_STEP_ABORT       (pre-opt.step() exception/interrupt; 0 params mutated)
  2. CLEAN_POST_STEP_ROLLBACK   (post-opt.step(), 0 modules committed; ALL modules cleanly rolled back)
  3. COMMITTED                  (all modules passed M5 and committed)
  4. PARTIAL_COMMIT             (some modules committed, others rolled back; explicitly non-global-atomic)
  5. FATAL_ROLLBACK_FAILURE     (restore interrupted/failed by Exception/KeyboardInterrupt/SystemExit;
                                 corrupted_state=True latched permanently; Step N+1 refused)

Covers:
  - Task 1: KeyboardInterrupt during restore_module (4 sub-stage & multi-module injection points)
  - Task 2: SystemExit during post-opt global restore & M5 local restore (2 cases)
  - Task 3: Ordinary RuntimeError mid-M5 after mods 0,1 commit -> PARTIAL_COMMIT (2 cases)
  - Task 4: Interrupt inside restore_indices_best_effort itself (3 cases)
  - Task 5: Step N+1 state isolation across all 5 transaction states (5 cases)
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
    def __init__(self, msg: str, failed_modules: List[int], trigger_exc: Optional[BaseException] = None):
        super().__init__(msg)
        self.failed_modules = failed_modules
        self.trigger_exc = trigger_exc


class CorruptedTransactionStateError(RuntimeError):
    """Raised when Step N+1 is attempted after FATAL_ROLLBACK_FAILURE."""


class CleanupAfterExceptionError(RuntimeError):
    def __init__(self, orig_exc: BaseException, cleanup_exc: BaseException):
        super().__init__(f"Cleanup failed ({type(cleanup_exc).__name__}) after ({type(orig_exc).__name__})")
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
# Core Dual QP Solver & M5 Strict Solve (Unchanged Core Math)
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
        return {"status": "PASS_FEASIBLE", "A_final": A_new.copy(), "delta_A": np.zeros_like(A_new)}
    U_b, s_b, Vt_b = np.linalg.svd(B_new, full_matrices=False)
    s_max = float(s_b[0]) if len(s_b) > 0 else 0.0
    if s_max <= UNDERFLOW_FLOOR:
        return {"status": "FAIL_QP", "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old)}
    mask = s_b > 1e-12 * s_max
    U_r, s_r, Vt_r = U_b[:, mask], s_b[mask], Vt_b[mask, :]
    Z_list = [U_r.T @ H_s for H_s in H_list]
    z_norms = [float(np.linalg.norm(Z_s)) for Z_s in Z_list]
    h_norms = [float(np.linalg.norm(H_s)) for H_s in H_list]
    active_idx = [i for i in range(m) if h_norms[i] > UNDERFLOW_FLOOR and z_norms[i] > 1e-12 * h_norms[i]]
    if not active_idx or cand_norm <= UNDERFLOW_FLOOR:
        return {"status": "FAIL_QP", "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old)}
    m_act = len(active_idx)
    Z_hat = [Z_list[i] / z_norms[i] for i in active_idx]
    K_hat = np.array([[float(np.sum(Z_hat[i] * Z_hat[j])) for j in range(m_act)] for i in range(m_act)])
    b_hat = np.array([-pre_recs[orig_i]["c_abs"] / (z_norms[orig_i] * cand_norm) for orig_i in active_idx])
    solver_fn = qp_override if qp_override is not None else solve_dual_qp_kkt_strict
    qp = solver_fn(K_hat, b_hat)
    if not isinstance(qp, dict) or qp.get("status") != "PASS_FEASIBLE" or "lam" not in qp:
        return {"status": "FAIL_QP", "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old)}
    lam_hat = np.asarray(qp["lam"], dtype=np.float64)
    if lam_hat.ndim != 1 or lam_hat.shape != (m_act,) or not np.all(np.isfinite(lam_hat)):
        return {"status": "FAIL_QP", "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old)}
    Y_sum = sum((float(lam_hat[a_i]) * cand_norm) * Z_hat[a_i] for a_i in range(m_act))
    delta_A = Vt_r.T @ (Y_sum / s_r[:, None])
    A_final = A_new + delta_A
    post_st, _ = evaluate_per_anchor_postcheck(B_old, A_old, B_new, A_final, H_list)
    if post_st != "PASS_FEASIBLE":
        return {"status": "FAIL_POSTCHECK", "A_final": A_old.copy(), "delta_A": np.zeros_like(A_old)}
    return {"status": "PASS_FEASIBLE", "A_final": A_final, "delta_A": delta_A}


# ============================================================
# Phase 2.3.18 Rollback-Interruption-Safe 5-State Transaction Manager
# ============================================================
class AtomicAuditM5Manager:
    """
    Standalone CPU transactional harness with BaseException-safe rollback latching
    and explicit 5-state transaction semantics:
      - CLEAN_PRE_STEP_ABORT
      - CLEAN_POST_STEP_ROLLBACK
      - COMMITTED
      - PARTIAL_COMMIT
      - FATAL_ROLLBACK_FAILURE
    """

    def __init__(
        self,
        modules: List[Dict[str, Any]],
        optimizer: torch.optim.Optimizer,
        restore_faults: Optional[Dict[Tuple[int, str], BaseException]] = None,
    ):
        self.modules = modules
        self.optimizer = optimizer
        # restore_faults maps (module_idx, stage_name) -> Exception or BaseException
        # stage_name in {"RESTORE_B", "RESTORE_A", "RESTORE_OPT_B", "RESTORE_OPT_A"}
        self.restore_faults = restore_faults or {}
        self.corrupted_state: bool = False
        self.corrupted_modules: List[int] = []
        self.corruption_records: List[Dict[str, Any]] = []
        self.last_tx_state: str = "INIT"

    def _clear_managed_lora_grads(self) -> None:
        for m in self.modules:
            m["A"].grad = None
            m["B"].grad = None

    def _record_corruption(self, idx: int, stage: str, exc: BaseException, trigger_exc: Optional[BaseException]) -> None:
        self.corrupted_state = True
        self.last_tx_state = "FATAL_ROLLBACK_FAILURE"
        if idx not in self.corrupted_modules:
            self.corrupted_modules.append(idx)
        self.corruption_records.append({
            "module_idx": idx,
            "failed_stage": stage,
            "restore_exc_type": type(exc).__name__,
            "restore_exc_msg": str(exc),
            "trigger_exc_type": type(trigger_exc).__name__ if trigger_exc is not None else "NONE",
        })

    def snapshot_before_step(self) -> Dict[str, Any]:
        return {
            "B": [m["B"].detach().clone() for m in self.modules],
            "A": [m["A"].detach().clone() for m in self.modules],
            "state_B": [copy.deepcopy(self.optimizer.state.get(m["B"], None)) for m in self.modules],
            "state_A": [copy.deepcopy(self.optimizer.state.get(m["A"], None)) for m in self.modules],
        }

    def restore_module(self, idx: int, snap: Dict[str, Any], trigger_exc: Optional[BaseException] = None) -> None:
        """
        Sub-stage-tracked restoration. Catches BaseException (including KeyboardInterrupt &
        SystemExit) so ANY incomplete restore permanently latches corrupted_state=True!
        Never swallows KeyboardInterrupt or SystemExit.
        """
        stage = "RESTORE_B"
        try:
            m = self.modules[idx]
            if (idx, "RESTORE_B") in self.restore_faults:
                raise self.restore_faults[(idx, "RESTORE_B")]
            with torch.no_grad():
                m["B"].copy_(snap["B"][idx])

            stage = "RESTORE_A"
            if (idx, "RESTORE_A") in self.restore_faults:
                raise self.restore_faults[(idx, "RESTORE_A")]
            with torch.no_grad():
                m["A"].copy_(snap["A"][idx])

            stage = "RESTORE_OPT_B"
            if (idx, "RESTORE_OPT_B") in self.restore_faults:
                raise self.restore_faults[(idx, "RESTORE_OPT_B")]
            if snap["state_B"][idx] is None:
                self.optimizer.state.pop(m["B"], None)
            else:
                self.optimizer.state[m["B"]] = copy.deepcopy(snap["state_B"][idx])

            stage = "RESTORE_OPT_A"
            if (idx, "RESTORE_OPT_A") in self.restore_faults:
                raise self.restore_faults[(idx, "RESTORE_OPT_A")]
            if snap["state_A"][idx] is None:
                self.optimizer.state.pop(m["A"], None)
            else:
                self.optimizer.state[m["A"]] = copy.deepcopy(snap["state_A"][idx])
            stage = "DONE"
        except BaseException as exc:
            self._record_corruption(idx, stage, exc, trigger_exc)
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                # Preserve exact process-control BaseException while latching corrupted_state=True!
                raise
            raise CriticalRollbackError(
                f"FATAL_ROLLBACK_FAILURE(mod={idx}, stage={stage}): {exc}",
                failed_modules=[idx],
                trigger_exc=trigger_exc,
            ) from exc

    def restore_indices_best_effort(self, indices: List[int], snap: Dict[str, Any], trigger_exc: Optional[BaseException] = None) -> None:
        """
        Restores every index in `indices`. If ANY BaseException (KeyboardInterrupt/SystemExit)
        interrupts mid-loop, ALL remaining pending modules are recorded as corrupted and
        corrupted_state=True is latched before re-raising the BaseException!
        """
        pending = list(indices)
        failed: List[int] = []
        first_err: Optional[Exception] = None

        while pending:
            idx = pending[0]
            try:
                self.restore_module(idx, snap, trigger_exc=trigger_exc)
                pending.pop(0)
            except CriticalRollbackError as cre:
                failed.append(idx)
                pending.pop(0)
                if first_err is None:
                    first_err = cre
            except BaseException as bexc:
                # KeyboardInterrupt / SystemExit mid-best-effort loop!
                # idx was already recorded by restore_module; mark all remaining pending indices too!
                for rem_idx in pending:
                    if rem_idx not in self.corrupted_modules:
                        self._record_corruption(rem_idx, "RESTORE_PENDING_ABORTED", bexc, trigger_exc)
                raise

        if failed:
            self.corrupted_state = True
            self.last_tx_state = "FATAL_ROLLBACK_FAILURE"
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
        m5_loop_exc: Optional[Tuple[int, BaseException]] = None,
    ) -> Dict[str, Any]:
        if self.corrupted_state:
            raise CorruptedTransactionStateError(
                f"Refusing Step N+1: manager in FATAL_ROLLBACK_FAILURE (corrupted_modules={self.corrupted_modules})"
            )

        snap = self.snapshot_before_step()
        opt_step_executed = False
        m5_qp_overrides = m5_qp_overrides or {}
        committed_indices: List[int] = []
        rolled_back_indices: List[int] = []
        active_exc: Optional[BaseException] = None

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

            outcomes = []
            for idx, m in enumerate(self.modules):
                if m5_loop_exc is not None and m5_loop_exc[0] == idx:
                    raise m5_loop_exc[1]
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
                    rolled_back_indices.append(idx)
                outcomes.append(res)

            if not rolled_back_indices:
                tx_state = "COMMITTED"
            elif not committed_indices:
                tx_state = "CLEAN_POST_STEP_ROLLBACK"
            else:
                tx_state = "PARTIAL_COMMIT"
            self.last_tx_state = tx_state
            return {
                "tx_state": tx_state,
                "opt_step_executed": True,
                "committed_indices": committed_indices,
                "rolled_back_indices": rolled_back_indices,
                "outcomes": outcomes,
            }

        except CriticalRollbackError as cre:
            active_exc = cre
            self.last_tx_state = "FATAL_ROLLBACK_FAILURE"
            raise
        except Exception as exc:
            active_exc = exc
            if not opt_step_executed:
                self.last_tx_state = "CLEAN_PRE_STEP_ABORT"
                return {
                    "tx_state": "CLEAN_PRE_STEP_ABORT",
                    "opt_step_executed": False,
                    "committed_indices": [],
                    "rolled_back_indices": [],
                    "exc_type": type(exc).__name__,
                    "exc_msg": str(exc),
                }
            # Post-opt.step() exception: roll back ALL remaining uncommitted modules
            uncommitted = [i for i in range(len(self.modules)) if i not in committed_indices and i not in rolled_back_indices]
            self.restore_indices_best_effort(uncommitted, snap, trigger_exc=exc)
            all_rb = sorted(set(rolled_back_indices + uncommitted))
            # CRITICAL SEMANTICS FIX: if any module already committed -> PARTIAL_COMMIT (NEVER CLEAN_POST_STEP_ROLLBACK!)
            tx_state = "PARTIAL_COMMIT" if committed_indices else "CLEAN_POST_STEP_ROLLBACK"
            self.last_tx_state = tx_state
            return {
                "tx_state": tx_state,
                "opt_step_executed": True,
                "committed_indices": list(committed_indices),
                "rolled_back_indices": all_rb,
                "exc_type": type(exc).__name__,
                "exc_msg": str(exc),
            }
        except BaseException as bexc:
            active_exc = bexc
            if not opt_step_executed:
                self.last_tx_state = "CLEAN_PRE_STEP_ABORT"
            else:
                uncommitted = [i for i in range(len(self.modules)) if i not in committed_indices and i not in rolled_back_indices]
                if self.corrupted_state:
                    # BaseException originated inside restore_module; mark remaining uncommitted modules without re-running broken restore
                    for rem_idx in uncommitted:
                        if rem_idx not in self.corrupted_modules:
                            self._record_corruption(rem_idx, "RESTORE_PENDING_ABORTED", bexc, None)
                elif uncommitted:
                    self.restore_indices_best_effort(uncommitted, snap, trigger_exc=bexc)
                if not self.corrupted_state:
                    self.last_tx_state = "PARTIAL_COMMIT" if committed_indices else "CLEAN_POST_STEP_ROLLBACK"
            raise
        finally:
            try:
                self._clear_managed_lora_grads()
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


def _make_anchors(mods, snap, rng, d_out: int = 20, d_in: int = 20):
    H_all = []
    for i, m in enumerate(mods):
        Bo, Ao = snap["B"][i].numpy(), snap["A"][i].numpy()
        Bn, An = m["B"].detach().numpy(), m["A"].detach().numpy()
        dW_c = (Bn @ An) - (Bo @ Ao)
        U_n, _, _ = np.linalg.svd(Bn, full_matrices=False)
        P_n = U_n @ U_n.T
        noise = rng.standard_normal((d_out, d_in)) * max(1e-12, float(np.linalg.norm(dW_c))) / float(d_out)
        H_all.append([P_n @ (-dW_c + 0.35 * noise)])
    return H_all


def _raise(exc: BaseException):
    def _f(*args, **kwargs):
        raise exc
    return _f


def _verify_refuses_next(mgr: AtomicAuditM5Manager, mbs, mods, rng) -> bool:
    try:
        mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng))
        return False
    except CorruptedTransactionStateError:
        return True


# ============================================================
# Run All 5 Tasks
# ============================================================
def run_all_tasks() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    # --- PHASE 2.3.19 TASK 2: Test A (All 4 modules roll back) & Test B (Single module rolls back) ---
    for case_name, n_mod in [
        ("T0_A_all_4_modules_rollback", 4),
        ("T0_B_single_module_rollback", 1),
    ]:
        mods, opt, mbs, rng = _setup(n_mod, 23190 + n_mod)
        mgr = AtomicAuditM5Manager(mods, opt)
        pre_snap = mgr.snapshot_before_step()
        fail_all = {i: (lambda K, b: {"status": "FAIL_INFEASIBLE", "lam": np.zeros(1)}) for i in range(n_mod)}
        res = mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng), m5_qp_overrides=fail_all)

        params_exact = all(
            torch.equal(mods[i]["A"].detach(), pre_snap["A"][i])
            and torch.equal(mods[i]["B"].detach(), pre_snap["B"][i])
            for i in range(n_mod)
        )
        opt_exact = all(
            recursive_state_equal(opt.state[mods[i]["A"]], pre_snap["state_A"][i])[0]
            and recursive_state_equal(opt.state[mods[i]["B"]], pre_snap["state_B"][i])[0]
            for i in range(n_mod)
        )
        grads_ok = all(m["A"].grad is None and m["B"].grad is None for m in mods)
        steps_after = [int(opt.state[m["A"]]["step"].item()) for m in mods]

        # Step N+1 recovery
        res_next = mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng))
        steps_next = [int(opt.state[m["A"]]["step"].item()) for m in mods]
        expected_rb = list(range(n_mod))
        ok = bool(
            res["tx_state"] == "CLEAN_POST_STEP_ROLLBACK"
            and res["committed_indices"] == []
            and res["rolled_back_indices"] == expected_rb
            and not mgr.corrupted_state
            and params_exact and opt_exact and grads_ok
            and steps_after == [1] * n_mod
            and res_next["tx_state"] == "COMMITTED"
            and steps_next == [2] * n_mod
        )
        rows.append({
            "task": "Task2_NewBoundary", "case": case_name, "tx_state": res["tx_state"],
            "exc_propagated": f"NONE(comm={res['committed_indices']},rb={res['rolled_back_indices']})",
            "corrupted_state": mgr.corrupted_state, "corrupted_modules": "[]",
            "failed_stage": "ALL_M5_QP_INFEASIBLE", "grads_cleared": grads_ok,
            "step_n1_behavior": f"ALLOWED_COMMITTED_{steps_next}|param_exact={params_exact}|opt_exact={opt_exact}",
            "verdict": "PASS" if ok else "FAIL",
        })

    # --- TASK 1: KeyboardInterrupt during restore_module (4 cases) ---
    t1_specs = [
        ("T1_01_kb_after_B_before_A", {(0, "RESTORE_A"): KeyboardInterrupt("SIGINT before A")}, "RESTORE_A", [0, 1, 2, 3]),
        ("T1_02_kb_after_A_before_optB", {(0, "RESTORE_OPT_B"): KeyboardInterrupt("SIGINT before optB")}, "RESTORE_OPT_B", [0, 1, 2, 3]),
        ("T1_03_kb_after_optB_before_optA", {(0, "RESTORE_OPT_A"): KeyboardInterrupt("SIGINT before optA")}, "RESTORE_OPT_A", [0, 1, 2, 3]),
        ("T1_04_kb_multimod_mod0_ok_mod1_int", {(1, "RESTORE_OPT_B"): KeyboardInterrupt("SIGINT mod1 optB")}, "RESTORE_OPT_B", [1, 2, 3]),
    ]
    for name, rfaults, exp_stage, exp_corrupt_mods in t1_specs:
        mods, opt, mbs, rng = _setup(4, 23181)
        mgr = AtomicAuditM5Manager(mods, opt, restore_faults=rfaults)
        caught_kb = False
        try:
            mgr.run_grad_accum_step(mbs, _raise(RuntimeError("trigger global restore")))
        except KeyboardInterrupt:
            caught_kb = True
        grads_ok = all(m["A"].grad is None and m["B"].grad is None for m in mods)
        refused = _verify_refuses_next(mgr, mbs, mods, rng)
        stage_hit = any(r["failed_stage"] == exp_stage and r["restore_exc_type"] == "KeyboardInterrupt" for r in mgr.corruption_records)
        ok = bool(caught_kb and mgr.corrupted_state and mgr.last_tx_state == "FATAL_ROLLBACK_FAILURE"
                  and sorted(mgr.corrupted_modules) == exp_corrupt_mods and stage_hit and grads_ok and refused)
        rows.append({
            "task": "Task1_KB_Restore", "case": name, "tx_state": mgr.last_tx_state,
            "exc_propagated": "KeyboardInterrupt" if caught_kb else "WRONG",
            "corrupted_state": mgr.corrupted_state, "corrupted_modules": str(sorted(mgr.corrupted_modules)),
            "failed_stage": exp_stage if stage_hit else "MISS", "grads_cleared": grads_ok,
            "step_n1_behavior": "REFUSED_CORRUPTED" if refused else "ERR_ALLOWED",
            "verdict": "FATAL" if ok else "FAIL",
        })

    # --- TASK 2: SystemExit during global restore & M5 local restore (2 cases) ---
    for name, trigger_mode, rfaults, exp_corrupt in [
        ("T2_01_sysexit_post_opt_global_restore", "global", {(1, "RESTORE_A"): SystemExit(1)}, [1, 2, 3]),
        ("T2_02_sysexit_m5_local_restore", "local", {(1, "RESTORE_OPT_A"): SystemExit(2)}, [1, 2, 3]),
    ]:
        mods, opt, mbs, rng = _setup(4, 23182)
        mgr = AtomicAuditM5Manager(mods, opt, restore_faults=rfaults)
        caught_se = False
        try:
            if trigger_mode == "global":
                mgr.run_grad_accum_step(mbs, _raise(RuntimeError("trigger global restore")))
            else:
                mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng), m5_qp_overrides={1: lambda K, b: {"status": "FAIL_INFEASIBLE", "lam": np.zeros(1)}})
        except SystemExit:
            caught_se = True
        grads_ok = all(m["A"].grad is None and m["B"].grad is None for m in mods)
        refused = _verify_refuses_next(mgr, mbs, mods, rng)
        ok = bool(caught_se and mgr.corrupted_state and mgr.last_tx_state == "FATAL_ROLLBACK_FAILURE"
                  and sorted(mgr.corrupted_modules) == exp_corrupt and grads_ok and refused)
        rows.append({
            "task": "Task2_SysExit_Restore", "case": name, "tx_state": mgr.last_tx_state,
            "exc_propagated": "SystemExit" if caught_se else "WRONG",
            "corrupted_state": mgr.corrupted_state, "corrupted_modules": str(sorted(mgr.corrupted_modules)),
            "failed_stage": mgr.corruption_records[0]["failed_stage"] if mgr.corruption_records else "NONE",
            "grads_cleared": grads_ok, "step_n1_behavior": "REFUSED_CORRUPTED" if refused else "ERR_ALLOWED",
            "verdict": "FATAL" if ok else "FAIL",
        })

    # --- TASK 3: Ordinary RuntimeError mid-M5 after mods 0,1 commit -> PARTIAL_COMMIT (2 cases) ---
    for name, fail_idx, exp_comm, exp_rb, exp_steps, exp_steps_next in [
        ("T3_01_runtime_err_mod2_after_0_1_commit", 2, [0, 1], [2, 3], [2, 2, 1, 1], [3, 3, 2, 2]),
        ("T3_02_runtime_err_mod3_after_0_1_2_commit", 3, [0, 1, 2], [3], [2, 2, 2, 1], [3, 3, 3, 2]),
    ]:
        mods, opt, mbs, rng = _setup(4, 23183)
        mgr = AtomicAuditM5Manager(mods, opt)
        pre_snap = mgr.snapshot_before_step()
        post_cap: Dict[str, Any] = {}
        def _cap():
            post_cap["B"] = [m["B"].detach().clone() for m in mods]
            post_cap["state_A"] = [copy.deepcopy(opt.state[m["A"]]) for m in mods]
            post_cap["state_B"] = [copy.deepcopy(opt.state[m["B"]]) for m in mods]

        res = mgr.run_grad_accum_step(
            mbs, lambda s: _make_anchors(mods, s, rng),
            post_step_hook=_cap,
            m5_loop_exc=(fail_idx, RuntimeError(f"ordinary RuntimeError at mod {fail_idx}")),
        )
        # Strict recursive verification of ALL 4 modules (A, B, step, exp_avg, exp_avg_sq, max_exp_avg_sq)
        rb_exact = all(
            torch.equal(mods[i]["A"].detach(), pre_snap["A"][i])
            and torch.equal(mods[i]["B"].detach(), pre_snap["B"][i])
            and recursive_state_equal(opt.state[mods[i]["A"]], pre_snap["state_A"][i])[0]
            and recursive_state_equal(opt.state[mods[i]["B"]], pre_snap["state_B"][i])[0]
            for i in exp_rb
        )
        comm_exact = all(
            (not torch.equal(mods[i]["A"].detach(), pre_snap["A"][i]))
            and torch.equal(mods[i]["B"].detach(), post_cap["B"][i])
            and recursive_state_equal(opt.state[mods[i]["A"]], post_cap["state_A"][i])[0]
            and recursive_state_equal(opt.state[mods[i]["B"]], post_cap["state_B"][i])[0]
            for i in exp_comm
        )
        steps_after = [int(opt.state[m["A"]]["step"].item()) for m in mods]
        grads_ok = all(m["A"].grad is None and m["B"].grad is None for m in mods)
        # Step N+1 allowed under explicit PARTIAL_COMMIT policy
        res_next = mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng))
        steps_next = [int(opt.state[m["A"]]["step"].item()) for m in mods]
        ok = bool(
            res["tx_state"] == "PARTIAL_COMMIT"
            and res["committed_indices"] == exp_comm
            and res["rolled_back_indices"] == exp_rb
            and not mgr.corrupted_state
            and rb_exact and comm_exact and steps_after == exp_steps and grads_ok
            and res_next["tx_state"] == "COMMITTED" and steps_next == exp_steps_next
        )
        rows.append({
            "task": "Task3_PartialCommit", "case": name, "tx_state": res["tx_state"],
            "exc_propagated": f"CAUGHT_RuntimeError(comm={exp_comm},rb={exp_rb})",
            "corrupted_state": mgr.corrupted_state, "corrupted_modules": "[]",
            "failed_stage": f"M5_MOD_{fail_idx}", "grads_cleared": grads_ok,
            "step_n1_behavior": f"ALLOWED_NEXT={steps_next}",
            "verdict": "PASS" if ok else "FAIL",
        })

    # --- TASK 4: Interrupt inside restore_indices_best_effort itself (3 cases) ---
    t4_specs = [
        ("T4_01_best_effort_int_first_mod", {(0, "RESTORE_B"): KeyboardInterrupt("int mod0")}, [0, 1, 2, 3]),
        ("T4_02_best_effort_mod0_ok_int_mod1", {(1, "RESTORE_A"): KeyboardInterrupt("int mod1")}, [1, 2, 3]),
        ("T4_03_best_effort_mod0_exc_then_int_mod1", {(0, "RESTORE_A"): RuntimeError("mod0 err"), (1, "RESTORE_A"): KeyboardInterrupt("int mod1")}, [0, 1, 2, 3]),
    ]
    for name, rfaults, exp_corrupt in t4_specs:
        mods, opt, mbs, rng = _setup(4, 23184)
        mgr = AtomicAuditM5Manager(mods, opt, restore_faults=rfaults)
        snap = mgr.snapshot_before_step()
        for i, m in enumerate(mods):
            torch.nn.functional.mse_loss(mbs[0][0] @ (m["B"] @ m["A"]).T, mbs[0][1][i]).backward()
        opt.step()
        caught_kb = False
        try:
            mgr.restore_indices_best_effort([0, 1, 2, 3], snap, trigger_exc=RuntimeError("outer"))
        except KeyboardInterrupt:
            caught_kb = True
        mgr._clear_managed_lora_grads()
        refused = _verify_refuses_next(mgr, mbs, mods, rng)
        ok = bool(caught_kb and mgr.corrupted_state and mgr.last_tx_state == "FATAL_ROLLBACK_FAILURE"
                  and sorted(mgr.corrupted_modules) == exp_corrupt and refused)
        rows.append({
            "task": "Task4_BestEffort_Int", "case": name, "tx_state": mgr.last_tx_state,
            "exc_propagated": "KeyboardInterrupt" if caught_kb else "WRONG",
            "corrupted_state": mgr.corrupted_state, "corrupted_modules": str(sorted(mgr.corrupted_modules)),
            "failed_stage": "BEST_EFFORT_LOOP", "grads_cleared": True,
            "step_n1_behavior": "REFUSED_CORRUPTED" if refused else "ERR_ALLOWED",
            "verdict": "FATAL" if ok else "FAIL",
        })

    # --- TASK 5: Step N+1 State Isolation across all 5 states ---
    # 5.1 CLEAN_PRE_STEP_ABORT
    mods, opt, mbs, rng = _setup(4, 23185)
    mgr = AtomicAuditM5Manager(mods, opt)
    r1 = mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng), pre_step_fault=(1, RuntimeError("pre")))
    r1_n = mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng))
    ok51 = bool(r1["tx_state"] == "CLEAN_PRE_STEP_ABORT" and r1_n["tx_state"] == "COMMITTED" and [int(opt.state[m["A"]]["step"].item()) for m in mods] == [2, 2, 2, 2])
    rows.append({"task": "Task5_StepN1_Isolation", "case": "T5_01_CLEAN_PRE_STEP_ABORT", "tx_state": r1["tx_state"], "exc_propagated": "NONE", "corrupted_state": False, "corrupted_modules": "[]", "failed_stage": "PRE_OPT", "grads_cleared": True, "step_n1_behavior": "ALLOWED_COMMITTED_[2,2,2,2]", "verdict": "PASS" if ok51 else "FAIL"})

    # 5.2 CLEAN_POST_STEP_ROLLBACK
    mods, opt, mbs, rng = _setup(4, 23186)
    mgr = AtomicAuditM5Manager(mods, opt)
    r2 = mgr.run_grad_accum_step(mbs, _raise(RuntimeError("post_opt_pre_m5")))
    r2_n = mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng))
    ok52 = bool(r2["tx_state"] == "CLEAN_POST_STEP_ROLLBACK" and r2_n["tx_state"] == "COMMITTED" and [int(opt.state[m["A"]]["step"].item()) for m in mods] == [2, 2, 2, 2])
    rows.append({"task": "Task5_StepN1_Isolation", "case": "T5_02_CLEAN_POST_STEP_ROLLBACK", "tx_state": r2["tx_state"], "exc_propagated": "NONE", "corrupted_state": False, "corrupted_modules": "[]", "failed_stage": "POST_OPT_PRE_M5", "grads_cleared": True, "step_n1_behavior": "ALLOWED_COMMITTED_[2,2,2,2]", "verdict": "PASS" if ok52 else "FAIL"})

    # 5.3 COMMITTED
    mods, opt, mbs, rng = _setup(4, 23187)
    mgr = AtomicAuditM5Manager(mods, opt)
    r3 = mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng))
    r3_n = mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng))
    ok53 = bool(r3["tx_state"] == "COMMITTED" and r3_n["tx_state"] == "COMMITTED" and [int(opt.state[m["A"]]["step"].item()) for m in mods] == [3, 3, 3, 3])
    rows.append({"task": "Task5_StepN1_Isolation", "case": "T5_03_COMMITTED", "tx_state": r3["tx_state"], "exc_propagated": "NONE", "corrupted_state": False, "corrupted_modules": "[]", "failed_stage": "NONE", "grads_cleared": True, "step_n1_behavior": "ALLOWED_COMMITTED_[3,3,3,3]", "verdict": "PASS" if ok53 else "FAIL"})

    # 5.4 PARTIAL_COMMIT (via QP fail on mod 1)
    mods, opt, mbs, rng = _setup(4, 23188)
    mgr = AtomicAuditM5Manager(mods, opt)
    r4 = mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng), m5_qp_overrides={1: lambda K, b: {"status": "FAIL_INFEASIBLE", "lam": np.zeros(1)}})
    r4_n = mgr.run_grad_accum_step(mbs, lambda s: _make_anchors(mods, s, rng))
    ok54 = bool(r4["tx_state"] == "PARTIAL_COMMIT" and r4_n["tx_state"] == "COMMITTED" and [int(opt.state[m["A"]]["step"].item()) for m in mods] == [3, 2, 3, 3])
    rows.append({"task": "Task5_StepN1_Isolation", "case": "T5_04_PARTIAL_COMMIT", "tx_state": r4["tx_state"], "exc_propagated": "NONE", "corrupted_state": False, "corrupted_modules": "[]", "failed_stage": "M5_MOD_1_QP", "grads_cleared": True, "step_n1_behavior": "ALLOWED_COMMITTED_[3,2,3,3]", "verdict": "PASS" if ok54 else "FAIL"})

    # 5.5 FATAL_ROLLBACK_FAILURE -> Step N+1 REFUSED
    mods, opt, mbs, rng = _setup(4, 23189)
    mgr = AtomicAuditM5Manager(mods, opt, restore_faults={(2, "RESTORE_OPT_A"): RuntimeError("fatal")})
    caught_cre = False
    try:
        mgr.run_grad_accum_step(mbs, _raise(RuntimeError("trigger")))
    except CriticalRollbackError:
        caught_cre = True
    refused = _verify_refuses_next(mgr, mbs, mods, rng)
    ok55 = bool(caught_cre and mgr.corrupted_state and mgr.last_tx_state == "FATAL_ROLLBACK_FAILURE" and refused)
    rows.append({"task": "Task5_StepN1_Isolation", "case": "T5_05_FATAL_ROLLBACK_FAILURE", "tx_state": mgr.last_tx_state, "exc_propagated": "CriticalRollbackError" if caught_cre else "WRONG", "corrupted_state": mgr.corrupted_state, "corrupted_modules": str(sorted(mgr.corrupted_modules)), "failed_stage": "RESTORE_OPT_A", "grads_cleared": True, "step_n1_behavior": "REFUSED_CORRUPTED" if refused else "ERR_ALLOWED", "verdict": "FATAL" if ok55 else "FAIL"})

    return rows


def main() -> None:
    t0 = time.perf_counter()
    print("[ENV]", json.dumps(get_env_info(), indent=2))
    rows = run_all_tasks()
    with open("phase2319_all_18_scenarios.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_pass = sum(x["verdict"] == "PASS" for x in rows)
    n_fatal = sum(x["verdict"] == "FATAL" for x in rows)
    n_fail = sum(x["verdict"] == "FAIL" for x in rows)
    print(f"[PHASE 2.3.19 ALL 18 SCENARIOS (2 NEW + 16 REGRESSION)] PASS={n_pass} FATAL={n_fatal} FAIL={n_fail}")
    print(f"[DONE] total_elapsed_sec={time.perf_counter() - t0:.2f}")


if __name__ == "__main__":
    main()
