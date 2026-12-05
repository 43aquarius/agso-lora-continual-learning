"""
Self-contained BaseException-safe M5TransactionalStepManager (Phase 2.5.1-R1).

Transaction sequence:
  COVERAGE_CHECK -> PREPARE -> SNAPSHOT -> optimizer.step() -> M5 solve ->
  FP32 writeback -> FP32 readback -> postcheck -> optional AdamW state sync ->
  scheduler.step() [+ optional scaler.update()] -> COMMIT ->
  finally: optimizer.zero_grad(set_to_none=True)

Key Phase 2.5.1-R1 remediations over Phase 2.5.1:
  1. STRICT TRANSACTION PARAMETER COVERAGE VALIDATION (Fix 1):
     Before ANY gradient clip, snapshot, or optimizer.step(), execute_step()
     verifies exact identity-set equality across:
       - all A/B parameters in (mid_mods + non_mid_mods),
       - all parameters in all_trainable,
       - all parameters across optimizer.param_groups,
     with zero duplicate module_ids and zero duplicate parameter objects.
     Any mismatch raises TransactionCoverageError immediately with ZERO mutation.
  2. POST-MUTATION & PARTIAL-MUTATION FAULT INJECTION HOOKS (Fix 6, TX13/TX14):
     Supports injecting RuntimeError *after* real optimizer.step() (or via a
     partial-parameter custom optimizer wrapper) and *after* real scheduler.step()
     + scaler.update(), proving true rollback of mutated live state (including
     uninitialized step=0 empty optimizer.state).
  3. Retains Phase 2.5.1 TX7 best-effort N-1 rollback fix, manager-owned
     FATAL_CORRUPTED latching, BaseException re-raise, locked scheduler rules,
     and explicit optimizer.zero_grad(set_to_none=True).
"""

import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from .adamw_sync import VALID_STRATEGIES, apply_adamw_state_strategy
from .m5_math import (
    DEFAULT_MARGIN_GAMMA,
    DEFAULT_MAX_MARGIN_ITERS,
    DEFAULT_MAX_MARGIN_SHIFT_RATIO,
    FactoredAnchor,
    factored_frob_norm_qr,
    factored_inner_product,
    factored_m5_solve_certified,
    postcheck_diag,
)


class FatalTransactionError(RuntimeError):
    """Raised directly by M5TransactionalStepManager when locked in FATAL_CORRUPTED."""


class TransactionCoverageError(ValueError):
    """Raised before optimizer.step() when managed modules, all_trainable, and optimizer params disagree."""


def validate_transaction_coverage(
    opt: torch.optim.Optimizer,
    mid_mods: List[Dict[str, Any]],
    non_mid_mods: List[Dict[str, Any]],
    all_trainable: List[torch.nn.Parameter],
) -> Dict[str, Any]:
    """
    Strictly validates that:
      1. mid_mods + non_mid_mods have unique module_ids and unique A/B param objects.
      2. all_trainable has unique param objects.
      3. optimizer.param_groups have unique param objects.
      4. All three param object identity sets are non-empty and 100% equal.
    Raises TransactionCoverageError on any mismatch WITHOUT mutating any state.
    """
    all_mods = list(mid_mods) + list(non_mid_mods)
    seen_mod_ids = set()
    dup_mod_ids: List[str] = []
    managed_ids = set()
    dup_managed_count = 0

    for m in all_mods:
        if "id" not in m or "A" not in m or "B" not in m:
            raise TransactionCoverageError(f"Malformed module descriptor missing id/A/B keys: {list(m.keys())}")
        mid = str(m["id"])
        if mid in seen_mod_ids:
            dup_mod_ids.append(mid)
        seen_mod_ids.add(mid)
        for key in ("A", "B"):
            p = m[key]
            if not isinstance(p, torch.Tensor):
                raise TransactionCoverageError(f"Module {mid}[{key!r}] is not a torch.Tensor")
            pid = id(p)
            if pid in managed_ids:
                dup_managed_count += 1
            managed_ids.add(pid)

    if dup_mod_ids:
        raise TransactionCoverageError(
            f"Duplicate module_ids in mid_mods + non_mid_mods: {sorted(set(dup_mod_ids))}"
        )
    if dup_managed_count > 0:
        raise TransactionCoverageError(
            f"Duplicate parameter objects detected across mid_mods + non_mid_mods (count={dup_managed_count})"
        )

    trainable_ids = set()
    dup_trainable_count = 0
    for p in all_trainable:
        if not isinstance(p, torch.Tensor):
            raise TransactionCoverageError("Non-tensor object passed in all_trainable")
        pid = id(p)
        if pid in trainable_ids:
            dup_trainable_count += 1
        trainable_ids.add(pid)
    if dup_trainable_count > 0:
        raise TransactionCoverageError(
            f"Duplicate parameter objects detected in all_trainable (count={dup_trainable_count})"
        )

    opt_ids = set()
    dup_opt_count = 0
    for g_idx, pg in enumerate(opt.param_groups):
        for p in pg.get("params", []):
            if not isinstance(p, torch.Tensor):
                raise TransactionCoverageError(f"Non-tensor object in optimizer.param_groups[{g_idx}]")
            pid = id(p)
            if pid in opt_ids:
                dup_opt_count += 1
            opt_ids.add(pid)
    if dup_opt_count > 0:
        raise TransactionCoverageError(
            f"Duplicate parameter objects detected across optimizer.param_groups (count={dup_opt_count})"
        )

    if len(managed_ids) == 0 or len(trainable_ids) == 0 or len(opt_ids) == 0:
        raise TransactionCoverageError(
            f"Empty parameter set rejected: managed={len(managed_ids)}, "
            f"all_trainable={len(trainable_ids)}, optimizer={len(opt_ids)}"
        )

    if not (managed_ids == trainable_ids == opt_ids):
        in_opt_not_managed = len(opt_ids - managed_ids)
        in_managed_not_opt = len(managed_ids - opt_ids)
        in_train_not_managed = len(trainable_ids - managed_ids)
        in_managed_not_train = len(managed_ids - trainable_ids)
        in_opt_not_train = len(opt_ids - trainable_ids)
        in_train_not_opt = len(trainable_ids - opt_ids)
        raise TransactionCoverageError(
            "Transaction parameter coverage mismatch before optimizer.step(): "
            f"managed_mods={len(all_mods)} (params={len(managed_ids)}), "
            f"all_trainable={len(trainable_ids)}, optimizer={len(opt_ids)} | "
            f"opt-managed={in_opt_not_managed}, managed-opt={in_managed_not_opt}, "
            f"train-managed={in_train_not_managed}, managed-train={in_managed_not_train}, "
            f"opt-train={in_opt_not_train}, train-opt={in_train_not_opt}"
        )

    return {
        "managed_modules": len(all_mods),
        "mid_modules": len(mid_mods),
        "non_mid_modules": len(non_mid_mods),
        "managed_params": len(managed_ids),
        "trainable_params": len(trainable_ids),
        "optimizer_params": len(opt_ids),
    }


def fast_clone_obj(obj: Any) -> Any:
    if obj is None or isinstance(obj, (int, float, bool, str)):
        return obj
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: fast_clone_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [fast_clone_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(fast_clone_obj(v) for v in obj)
    return obj


def _clone_to_device(obj: Any, device: torch.device) -> Any:
    if obj is None or isinstance(obj, (int, float, bool, str)):
        return obj
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device=device).clone()
    if isinstance(obj, dict):
        return {k: _clone_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_to_device(v, device) for v in obj)
    return obj


def recursive_state_equal(a: Any, b: Any, path: str = "root") -> Tuple[bool, str]:
    if type(a) is not type(b):
        return False, f"{path}: type mismatch ({type(a).__name__} vs {type(b).__name__})"
    if isinstance(a, torch.Tensor):
        ac, bc = a.detach().cpu(), b.detach().cpu()
        if ac.shape != bc.shape or ac.dtype != bc.dtype:
            return False, f"{path}: tensor meta mismatch ({ac.shape}/{ac.dtype} vs {bc.shape}/{bc.dtype})"
        if not torch.equal(ac, bc):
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
    if isinstance(a, float) and math.isnan(a) and isinstance(b, float) and math.isnan(b):
        return True, "OK"
    if a != b:
        return False, f"{path}: scalar mismatch ({a!r} vs {b!r})"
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


def _opt_state_bytes(st: Any) -> int:
    if isinstance(st, torch.Tensor):
        return int(st.numel() * st.element_size())
    if isinstance(st, dict):
        return sum(_opt_state_bytes(v) for v in st.values())
    if isinstance(st, (list, tuple)):
        return sum(_opt_state_bytes(v) for v in st)
    return 0


class MockStatefulGradScaler:
    """
    MOCK GradScaler ONLY for CPU-only transaction plumbing tests.
    NOT equivalent to real CUDA torch.amp.GradScaler (Scheme A omits GradScaler in production).
    """

    def __init__(self, init_scale: float = 65536.0, growth_tracker: int = 10):
        self._scale = float(init_scale)
        self._growth_tracker = int(growth_tracker)

    def update(self, new_scale: Optional[float] = None) -> None:
        if new_scale is not None:
            self._scale = float(new_scale)
        self._growth_tracker += 1

    def state_dict(self) -> Dict[str, Any]:
        return {"scale": self._scale, "growth_tracker": self._growth_tracker}

    def load_state_dict(self, sd: Dict[str, Any]) -> None:
        self._scale = float(sd["scale"])
        self._growth_tracker = int(sd["growth_tracker"])


class M5TransactionalStepManager:
    """BaseException-safe single-step transaction manager with strict coverage & FATAL latching."""

    def __init__(
        self,
        margin_gamma: float = DEFAULT_MARGIN_GAMMA,
        max_margin_iters: int = DEFAULT_MAX_MARGIN_ITERS,
        max_margin_shift_ratio: Optional[float] = DEFAULT_MAX_MARGIN_SHIFT_RATIO,
        adamw_strategy: str = "S1_KEEP_ORIGINAL",
        use_m5: bool = True,
        verify_dense_readback: bool = False,
    ):
        if adamw_strategy not in VALID_STRATEGIES:
            raise ValueError(f"Invalid adamw_strategy={adamw_strategy}")
        self.margin_gamma = float(margin_gamma)
        self.max_margin_iters = int(max_margin_iters)
        self.max_margin_shift_ratio = max_margin_shift_ratio
        self.adamw_strategy = adamw_strategy
        self.use_m5 = bool(use_m5)
        self.verify_dense_readback = bool(verify_dense_readback)

        self.state: str = "IDLE"
        self.healthy: bool = True
        self.corrupted_module_ids: List[str] = []
        self.last_error: Optional[str] = None
        self.last_snapshot_bytes: int = 0

    def _latch_fatal(self, mod_ids: List[str], reason: str) -> None:
        self.healthy = False
        self.state = "FATAL_CORRUPTED"
        for mid in mod_ids:
            if mid not in self.corrupted_module_ids:
                self.corrupted_module_ids.append(mid)
        self.last_error = reason

    @staticmethod
    def _restore_single(
        opt: torch.optim.Optimizer,
        m: Dict[str, Any],
        snap_entry: Tuple[torch.Tensor, torch.Tensor, Any, Any],
        rb_fault: Optional[BaseException] = None,
    ) -> Tuple[bool, Optional[BaseException]]:
        Bo_cpu, Ao_cpu, stBo_cpu, stAo_cpu = snap_entry
        dev_B, dev_A = m["B"].device, m["A"].device
        try:
            if rb_fault is not None:
                with torch.no_grad():
                    m["B"].copy_(Bo_cpu.to(device=dev_B))  # simulate partial restore before failure
                raise rb_fault
            with torch.no_grad():
                m["B"].copy_(Bo_cpu.to(device=dev_B))
                m["A"].copy_(Ao_cpu.to(device=dev_A))
            if stBo_cpu is None:
                opt.state.pop(m["B"], None)
                b_absent_ok = (m["B"] not in opt.state)
            else:
                opt.state[m["B"]] = _clone_to_device(stBo_cpu, dev_B)
                b_absent_ok = recursive_state_equal(opt.state.get(m["B"], None), stBo_cpu)[0]
            if stAo_cpu is None:
                opt.state.pop(m["A"], None)
                a_absent_ok = (m["A"] not in opt.state)
            else:
                opt.state[m["A"]] = _clone_to_device(stAo_cpu, dev_A)
                a_absent_ok = recursive_state_equal(opt.state.get(m["A"], None), stAo_cpu)[0]
            p_ok = bool(
                torch.equal(m["B"].detach().cpu(), Bo_cpu)
                and torch.equal(m["A"].detach().cpu(), Ao_cpu)
            )
            return bool(p_ok and b_absent_ok and a_absent_ok), None
        except BaseException as exc:
            return False, exc

    def _restore_all_best_effort(
        self,
        opt: torch.optim.Optimizer,
        mods: List[Dict[str, Any]],
        snaps: Dict[str, Tuple[torch.Tensor, torch.Tensor, Any, Any]],
        sched: Optional[Any],
        sched_sd: Optional[Dict[str, Any]],
        pg_lrs: List[float],
        scaler: Optional[Any],
        scaler_sd: Optional[Dict[str, Any]],
        skip_ids: Optional[set] = None,
        rb_fault_map: Optional[Dict[str, BaseException]] = None,
    ) -> Tuple[List[str], Optional[BaseException]]:
        failed_ids: List[str] = []
        first_base_exc: Optional[BaseException] = None
        for m in mods:
            mid = m["id"]
            if skip_ids and mid in skip_ids:
                continue
            fault = rb_fault_map.get(mid, None) if rb_fault_map else None
            ok, exc = self._restore_single(opt, m, snaps[mid], rb_fault=fault)
            if not ok:
                failed_ids.append(mid)
                if exc is not None and not isinstance(exc, Exception) and first_base_exc is None:
                    first_base_exc = exc
        if sched is not None and sched_sd is not None:
            try:
                sched.load_state_dict(fast_clone_obj(sched_sd))
                for pg, lr_v in zip(opt.param_groups, pg_lrs):
                    pg["lr"] = float(lr_v)
                if not (
                    recursive_state_equal(sched.state_dict(), sched_sd)[0]
                    and all(float(pg["lr"]) == float(lr_v) for pg, lr_v in zip(opt.param_groups, pg_lrs))
                ):
                    failed_ids.append("__SCHEDULER__")
            except BaseException as exc:
                failed_ids.append("__SCHEDULER__")
                if not isinstance(exc, Exception) and first_base_exc is None:
                    first_base_exc = exc
        if scaler is not None and scaler_sd is not None:
            try:
                scaler.load_state_dict(fast_clone_obj(scaler_sd))
                if not recursive_state_equal(scaler.state_dict(), scaler_sd)[0]:
                    failed_ids.append("__GRAD_SCALER__")
            except BaseException as exc:
                failed_ids.append("__GRAD_SCALER__")
                if not isinstance(exc, Exception) and first_base_exc is None:
                    first_base_exc = exc
        return failed_ids, first_base_exc

    def _escalate_single_rollback_fatal(
        self,
        failed_mid: str,
        reason: str,
        rb_exc: Optional[BaseException],
        opt: torch.optim.Optimizer,
        all_mods: List[Dict[str, Any]],
        snaps: Dict[str, Tuple[torch.Tensor, torch.Tensor, Any, Any]],
        scheduler: Optional[Any],
        sched_sd: Optional[Dict[str, Any]],
        pg_lrs: List[float],
        scaler: Optional[Any],
        scaler_sd: Optional[Dict[str, Any]],
        rb_fault_map: Optional[Dict[str, BaseException]] = None,
    ) -> None:
        """
        TX7 FIX: Isolate damage when a single-module rollback fails by attempting
        best-effort rollback of ALL remaining N-1 non-corrupted modules + scheduler +
        pg_lrs + scaler BEFORE latching FATAL_CORRUPTED and raising.
        """
        extra_failed, extra_base = self._restore_all_best_effort(
            opt, all_mods, snaps, scheduler, sched_sd, pg_lrs, scaler, scaler_sd,
            skip_ids={failed_mid}, rb_fault_map=rb_fault_map,
        )
        all_corrupted = [failed_mid] + [x for x in extra_failed if x != failed_mid]
        self._latch_fatal(all_corrupted, reason)
        if rb_exc is not None and not isinstance(rb_exc, Exception):
            raise rb_exc
        if extra_base is not None:
            raise extra_base
        raise FatalTransactionError(self.last_error)

    def execute_step(
        self,
        opt: torch.optim.Optimizer,
        scheduler: Optional[Any],
        mid_mods: List[Dict[str, Any]],
        non_mid_mods: List[Dict[str, Any]],
        all_trainable: List[torch.nn.Parameter],
        anchor_bank: Any,
        clip_grad_norm: float = 1.0,
        pre_step_grad_fn: Optional[Callable[[], None]] = None,
        scaler: Optional[Any] = None,
        # Optional fault injection hooks (for tests only)
        inject_opt_step_fault: Optional[BaseException] = None,
        inject_opt_step_post_fault: Optional[BaseException] = None,
        inject_opt_step_callable: Optional[Callable[[torch.optim.Optimizer], None]] = None,
        inject_sched_step_fault: Optional[BaseException] = None,
        inject_sched_step_post_fault: Optional[BaseException] = None,
        on_post_mutation_observe: Optional[Callable[[Dict[str, Any]], None]] = None,
        inject_solver_fault: Optional[Dict[str, BaseException]] = None,
        inject_copy_fault: Optional[Dict[str, BaseException]] = None,
        inject_readback_fault: Optional[Dict[str, BaseException]] = None,
        inject_opt_state_fault: Optional[Dict[str, BaseException]] = None,
        inject_mid_loop_fault: Optional[Tuple[int, BaseException]] = None,
        inject_rollback_fault: Optional[Dict[str, BaseException]] = None,
        anchor_override: Optional[Dict[str, List[FactoredAnchor]]] = None,
        gamma_override: Optional[Dict[str, float]] = None,
        max_shift_override: Optional[Dict[str, Optional[float]]] = None,
    ) -> Dict[str, Any]:
        """
        Executes a single optimizer-step transaction on ALREADY-ACCUMULATED gradients.
        Raises TransactionCoverageError BEFORE mutating any state if parameter coverage
        disagrees across (mid_mods + non_mid_mods), all_trainable, and optimizer.param_groups.
        Once coverage passes, always clears gradients via opt.zero_grad(set_to_none=True) in finally:.
        """
        # 0. Unified manager-owned FATAL entry guard
        if not self.healthy or self.state == "FATAL_CORRUPTED":
            raise FatalTransactionError(
                f"M5TransactionalStepManager locked in FATAL_CORRUPTED; "
                f"corrupted={self.corrupted_module_ids}; last_error={self.last_error}"
            )

        # 1. STRICT PARAMETER COVERAGE INTEGRITY GUARD (Fix 1 — runs BEFORE any mutation!)
        cov_info = validate_transaction_coverage(opt, mid_mods, non_mid_mods, all_trainable)

        self.state = "PREPARE"
        all_mods = list(mid_mods) + list(non_mid_mods)
        snaps: Dict[str, Tuple[torch.Tensor, torch.Tensor, Any, Any]] = {}
        sched_sd = None
        pg_lrs = [float(pg["lr"]) for pg in opt.param_groups]
        scaler_sd = None
        module_records: List[Dict[str, Any]] = []
        rolled_back_ids: List[str] = []
        scheduler_advanced = False

        try:
            if pre_step_grad_fn is not None:
                pre_step_grad_fn()
            torch.nn.utils.clip_grad_norm_(all_trainable, clip_grad_norm)

            # 2. SNAPSHOT (CPU-resident full snapshot for mid + non-mid)
            self.state = "SNAPSHOT"
            snap_bytes = 0
            for m in all_mods:
                Bo_c = m["B"].detach().cpu().clone()
                Ao_c = m["A"].detach().cpu().clone()
                # Use explicit membership test so defaultdict(dict) never creates phantom entries
                stBo_raw = opt.state[m["B"]] if (m["B"] in opt.state) else None
                stAo_raw = opt.state[m["A"]] if (m["A"] in opt.state) else None
                stBo_c = fast_clone_obj(stBo_raw)
                stAo_c = fast_clone_obj(stAo_raw)
                snaps[m["id"]] = (Bo_c, Ao_c, stBo_c, stAo_c)
                snap_bytes += int(Bo_c.numel() * Bo_c.element_size() + Ao_c.numel() * Ao_c.element_size())
                snap_bytes += _opt_state_bytes(stBo_c) + _opt_state_bytes(stAo_c)
            self.last_snapshot_bytes = snap_bytes
            sched_sd = fast_clone_obj(scheduler.state_dict()) if scheduler is not None else None
            pg_lrs = [float(pg["lr"]) for pg in opt.param_groups]
            scaler_sd = fast_clone_obj(scaler.state_dict()) if scaler is not None else None

            # 3. OPTIMIZER_STEP
            self.state = "OPTIMIZER_STEP"
            if inject_opt_step_callable is not None:
                inject_opt_step_callable(opt)
            elif inject_opt_step_post_fault is not None:
                # Real optimizer.step() executes FIRST, mutating weights & AdamW state, THEN fault raises!
                opt.step()
                if on_post_mutation_observe is not None:
                    on_post_mutation_observe({
                        "phase": "POST_OPTIMIZER_STEP",
                        "opt_state_count": len(opt.state),
                    })
                raise inject_opt_step_post_fault
            elif inject_opt_step_fault is not None:
                if all_mods:
                    with torch.no_grad():
                        all_mods[0]["A"].add_(1.2345)
                raise inject_opt_step_fault
            else:
                opt.step()

            # 4. M5 SOLVE + FP32 WRITEBACK + FP32 READBACK + POSTCHECK + OPTIONAL ADAMW STATE SYNC
            if self.use_m5:
                self.state = "M5_SOLVE"
                for idx_m, m in enumerate(mid_mods):
                    if inject_mid_loop_fault is not None and idx_m == inject_mid_loop_fault[0]:
                        raise inject_mid_loop_fault[1]

                    mid = m["id"]
                    Bo_c, Ao_c, _, _ = snaps[mid]
                    ancs = (
                        anchor_override[mid]
                        if (anchor_override is not None and mid in anchor_override)
                        else anchor_bank[mid]
                    )
                    if not ancs:
                        module_records.append({
                            "module_id": mid, "fp64_status": "FP64_SOLVER_PASS",
                            "commit_status": "FP32_COMMIT_PASS", "action": "COMMITTED",
                            "branch": "NO_ANCHORS", "activated": False,
                            "solve_ms": 0.0, "chk_ms": 0.0, "st_ms": 0.0,
                            "margin_shift_ratio": 0.0, "c_act_norm_min": float("nan"),
                            "norm_dW_act": float("nan"),
                        })
                        continue

                    gamma = gamma_override[mid] if (gamma_override and mid in gamma_override) else self.margin_gamma
                    max_sh = (
                        max_shift_override[mid]
                        if (max_shift_override and mid in max_shift_override)
                        else self.max_margin_shift_ratio
                    )
                    s_fault = inject_solver_fault.get(mid) if inject_solver_fault else None
                    cp_fault = inject_copy_fault.get(mid) if inject_copy_fault else None
                    rd_fault = inject_readback_fault.get(mid) if inject_readback_fault else None
                    os_fault = inject_opt_state_fault.get(mid) if inject_opt_state_fault else None
                    rb_fault = inject_rollback_fault.get(mid) if inject_rollback_fault else None

                    try:
                        t0 = time.perf_counter()
                        Bo_np, Ao_np = Bo_c.double().numpy(), Ao_c.double().numpy()
                        Bn_np = m["B"].detach().cpu().double().numpy()
                        An_np = m["A"].detach().cpu().double().numpy()
                        res = factored_m5_solve_certified(
                            mid, Bo_np, Ao_np, Bn_np, An_np, ancs,
                            margin_gamma=gamma,
                            max_margin_iters=self.max_margin_iters,
                            max_margin_shift_ratio=max_sh,
                            inject_solver_error=s_fault,
                        )
                        solve_ms = (time.perf_counter() - t0) * 1000.0

                        if res["status"] != "PASS_FEASIBLE":
                            ok, rb_exc = self._restore_single(opt, m, snaps[mid], rb_fault=rb_fault)
                            if not ok:
                                self._escalate_single_rollback_fatal(
                                    mid, f"Rollback failed after {res['status']}: {rb_exc}", rb_exc,
                                    opt, all_mods, snaps, scheduler, sched_sd, pg_lrs, scaler, scaler_sd,
                                    rb_fault_map=inject_rollback_fault,
                                )
                            rolled_back_ids.append(mid)
                            module_records.append({
                                "module_id": mid, "fp64_status": res["status"],
                                "commit_status": res["status"], "action": "ROLLED_BACK",
                                "branch": res["diag"]["code_branch"], "activated": False,
                                "solve_ms": solve_ms, "chk_ms": 0.0, "st_ms": 0.0,
                                "margin_shift_ratio": res["diag"]["margin_shift_ratio"],
                                "c_act_norm_min": float("nan"), "norm_dW_act": 0.0, "res": res,
                            })
                            continue

                        # FP32 WRITEBACK
                        t1 = time.perf_counter()
                        A_fp64 = res["A_final"]
                        if res["activated"]:
                            A_cast = torch.from_numpy(A_fp64).to(dtype=m["A"].dtype, device=m["A"].device)
                            if not bool(torch.all(torch.isfinite(A_cast)).item()):
                                raise RuntimeError("POSTCAST_NONFINITE_FP32")
                            with torch.no_grad():
                                if cp_fault is not None:
                                    m["A"].copy_(A_cast)  # wrote before fault
                                    raise cp_fault
                                m["A"].copy_(A_cast)

                        # FP32 READBACK (authoritative!)
                        if rd_fault is not None:
                            raise rd_fault
                        B_act_t, A_act_t = m["B"].detach(), m["A"].detach()
                        if not (bool(torch.all(torch.isfinite(B_act_t)).item()) and bool(torch.all(torch.isfinite(A_act_t)).item())):
                            raise RuntimeError("READBACK_NONFINITE")
                        B_act = B_act_t.cpu().double().numpy()
                        A_act = A_act_t.cpu().double().numpy()
                        h_norms = [a.frob_norm_qr() for a in ancs]
                        if np.array_equal(B_act, Bo_np) and np.array_equal(A_act, Ao_np):
                            c_act = [0.0] * len(ancs)
                            norm_dW_act = 0.0
                            norm_W_act = factored_frob_norm_qr(B_act, A_act)
                        else:
                            B_da = np.concatenate([B_act, Bo_np], axis=1)
                            A_da = np.concatenate([A_act, -Ao_np], axis=0)
                            if self.verify_dense_readback:
                                dW_d = (B_act @ A_act) - (Bo_np @ Ao_np)
                                norm_dW_act = float(np.linalg.norm(dW_d))
                                c_act = [float(np.sum(dW_d * a.to_dense_ref_only())) for a in ancs]
                            else:
                                norm_dW_act = factored_frob_norm_qr(B_da, A_da)
                                c_act = [factored_inner_product(B_da, A_da, a.B_tilde, a.A_tilde) for a in ancs]
                            norm_W_act = factored_frob_norm_qr(B_act, A_act)
                        norm_W_old = factored_frob_norm_qr(Bo_np, Ao_np)
                        post_st, _, tol_act, br_act, act_recs = postcheck_diag(
                            c_act, norm_dW_act, norm_W_old + norm_W_act, h_norms, B_act.shape[0], A_act.shape[1]
                        )
                        chk_ms = (time.perf_counter() - t1) * 1000.0
                        c_act_norms = [r["c_norm"] for r in act_recs] if act_recs else []
                        c_act_min = min(c_act_norms) if c_act_norms else float("nan")

                        if post_st != "PASS_FEASIBLE":
                            lbl = "FAIL_NUMERICAL" if post_st == "FAIL_NUMERICAL" else "FAIL_POSTCAST"
                            ok, rb_exc = self._restore_single(opt, m, snaps[mid], rb_fault=rb_fault)
                            if not ok:
                                self._escalate_single_rollback_fatal(
                                    mid, f"Rollback failed after {lbl}: {rb_exc}", rb_exc,
                                    opt, all_mods, snaps, scheduler, sched_sd, pg_lrs, scaler, scaler_sd,
                                    rb_fault_map=inject_rollback_fault,
                                )
                            rolled_back_ids.append(mid)
                            module_records.append({
                                "module_id": mid, "fp64_status": "FP64_SOLVER_PASS",
                                "commit_status": lbl, "action": "ROLLED_BACK",
                                "branch": f"POSTCAST_{br_act}", "activated": bool(res["activated"]),
                                "solve_ms": solve_ms, "chk_ms": chk_ms, "st_ms": 0.0,
                                "margin_shift_ratio": res["diag"]["margin_shift_ratio"],
                                "c_act_norm_min": c_act_min, "norm_dW_act": 0.0, "tol_act": tol_act, "res": res,
                            })
                            continue

                        # OPTIONAL ADAMW STATE SYNC (only affects future steps!)
                        t2 = time.perf_counter()
                        st_info = {}
                        if res["activated"]:
                            st_info = apply_adamw_state_strategy(
                                opt, m, self.adamw_strategy, ancs, inject_state_error=os_fault
                            )
                        st_ms = (time.perf_counter() - t2) * 1000.0
                        module_records.append({
                            "module_id": mid, "fp64_status": "FP64_SOLVER_PASS",
                            "commit_status": "FP32_COMMIT_PASS", "action": "COMMITTED",
                            "branch": res["diag"]["code_branch"], "activated": bool(res["activated"]),
                            "solve_ms": solve_ms, "chk_ms": chk_ms, "st_ms": st_ms,
                            "margin_shift_ratio": res["diag"]["margin_shift_ratio"],
                            "c_act_norm_min": c_act_min, "norm_dW_act": norm_dW_act,
                            "tol_act": tol_act, "res": res, "st_info": st_info,
                        })
                    except FatalTransactionError:
                        raise
                    except Exception as mod_exc:
                        ok, rb_exc = self._restore_single(opt, m, snaps[mid], rb_fault=rb_fault)
                        if not ok:
                            self._escalate_single_rollback_fatal(
                                mid, f"Rollback failed after {mod_exc!r}: {rb_exc!r}", rb_exc,
                                opt, all_mods, snaps, scheduler, sched_sd, pg_lrs, scaler, scaler_sd,
                                rb_fault_map=inject_rollback_fault,
                            )
                        rolled_back_ids.append(mid)
                        module_records.append({
                            "module_id": mid, "fp64_status": "EXCEPTION",
                            "commit_status": "EXCEPTION_ROLLED_BACK", "action": "ROLLED_BACK",
                            "branch": "MODULE_EXCEPTION", "activated": False,
                            "error": str(mod_exc), "solve_ms": 0.0, "chk_ms": 0.0, "st_ms": 0.0,
                            "margin_shift_ratio": float("nan"), "c_act_norm_min": float("nan"), "norm_dW_act": 0.0,
                        })

            # 5. LOCKED SCHEDULER SEMANTICS (Section 6.4 — now guaranteed complete coverage!)
            all_modules_restored = (len(rolled_back_ids) == len(all_mods) and len(all_mods) > 0)
            if not all_modules_restored:
                self.state = "SCHEDULER_STEP"
                if inject_sched_step_fault is not None:
                    raise inject_sched_step_fault
                if scheduler is not None:
                    scheduler.step()
                    scheduler_advanced = True
                if scaler is not None:
                    scaler.update()
                if inject_sched_step_post_fault is not None:
                    if on_post_mutation_observe is not None:
                        on_post_mutation_observe({
                            "phase": "POST_SCHEDULER_STEP",
                            "sched_last_epoch": getattr(scheduler, "last_epoch", None),
                            "pg_lrs": [float(pg["lr"]) for pg in opt.param_groups],
                            "scaler_sd": fast_clone_obj(scaler.state_dict()) if scaler is not None else None,
                        })
                    raise inject_sched_step_post_fault

            if all_modules_restored:
                self.state = "CLEAN_STEP_ROLLBACK"
            elif rolled_back_ids:
                self.state = "PARTIAL_COMMIT_CLEAN_ROLLBACK"
            else:
                self.state = "COMMITTED_ALL"
            return {
                "tx_state": self.state,
                "rolled_back_ids": rolled_back_ids,
                "all_modules_restored": all_modules_restored,
                "scheduler_advanced": scheduler_advanced,
                "snapshot_bytes": self.last_snapshot_bytes,
                "coverage": cov_info,
                "module_records": module_records,
                "aborted_error": None,
            }

        except FatalTransactionError:
            raise
        except BaseException as step_exc:
            # Whole-step atomic abort (optimizer.step / scheduler.step / mid-loop / BaseException)
            if snaps:
                failed_ids, rb_base_exc = self._restore_all_best_effort(
                    opt, all_mods, snaps, scheduler, sched_sd, pg_lrs, scaler, scaler_sd,
                    rb_fault_map=inject_rollback_fault,
                )
            else:
                failed_ids, rb_base_exc = [], None
            if failed_ids:
                self._latch_fatal(
                    failed_ids,
                    f"Whole-step rollback failed on {failed_ids} during {type(step_exc).__name__}: {step_exc}",
                )
                if rb_base_exc is not None:
                    raise rb_base_exc from step_exc
                if not isinstance(step_exc, Exception):
                    raise
                raise FatalTransactionError(self.last_error) from step_exc
            self.state = "CLEAN_STEP_ROLLBACK"
            self.last_error = f"{type(step_exc).__name__}: {step_exc}"
            if not isinstance(step_exc, Exception):
                # NEVER swallow KeyboardInterrupt or SystemExit!
                raise
            return {
                "tx_state": self.state,
                "rolled_back_ids": [m["id"] for m in all_mods],
                "all_modules_restored": True,
                "scheduler_advanced": False,
                "snapshot_bytes": self.last_snapshot_bytes,
                "coverage": cov_info,
                "module_records": [],
                "aborted_error": self.last_error,
            }
        finally:
            # Explicit set_to_none=True (also PyTorch's current default)
            opt.zero_grad(set_to_none=True)
