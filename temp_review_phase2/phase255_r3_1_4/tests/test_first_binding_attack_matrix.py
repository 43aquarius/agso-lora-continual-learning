"""Phase 2.5.5-R3.1.4 Sections 8 & 11: First-Binding Attack Matrix (G1-G7, I), Construction & Standalone Separation."""

from __future__ import annotations

import threading
import unittest
from typing import List
from unittest import mock

from diagnostics import cleanup_state_machine as csm_mod
from diagnostics.cleanup_state_machine import (
    CleanupState,
    CleanupStateMachine,
    OrderedRLock,
    OwnerLockBindingError,
    StateMachineOwnershipError,
    UninitializedStateMachineError,
)
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import (
    assert_all_gates_unblocked,
    assert_all_locks_released,
    assert_all_threads_exited,
)


class TestFirstBindingAttackMatrix(unittest.TestCase):
    """Covers G1-G7, Attack I (constructor pollution), standalone separation, and half-init fail-closed."""

    def test_g1_production_without_owner_lock_rejected_at_construction(self) -> None:
        """G1: CleanupStateMachine() MUST fail immediately; no unbound production instance can exist."""
        with self.assertRaises(OwnerLockBindingError):
            CleanupStateMachine()
        with self.assertRaises(OwnerLockBindingError):
            CleanupStateMachine(owner_lock=None, standalone_test_mode=False)

    def test_g2_no_deferred_binding_entry_points_exist(self) -> None:
        """G2: bind_owner_lock, _bind_owner_lock_once, _binding_lock, _init_hook, _pre_commit_hook do not exist."""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine
        real_lock = bm._coord_lock

        for forbidden in ("bind_owner_lock", "_bind_owner_lock_once", "_binding_lock"):
            self.assertFalse(hasattr(sm, forbidden), f"Forbidden deferred-binding attr still exists: {forbidden}")
            self.assertFalse(hasattr(CleanupStateMachine, forbidden))

        # Calling non-existent bind_owner_lock fails cleanly with AttributeError and zero side effects
        fake_lock = OrderedRLock(level=1, name="g2_fake_lock")
        with self.assertRaises(AttributeError):
            sm.bind_owner_lock(fake_lock)  # type: ignore[attr-defined]

        self.assertIs(sm.owner_lock, real_lock)
        self.assertEqual(sm.state, CleanupState.IDLE)
        self.assertEqual(sm.history(), [])

    def test_g3_16_threads_concurrent_attack_all_fail_zero_winners(self) -> None:
        """G3: 16 threads attack production state machine concurrently; ALL 16 MUST fail (0 winners)."""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine
        real_lock = bm._coord_lock
        orig_lock_id = id(real_lock)

        num_threads = 16
        barrier = threading.Barrier(num_threads)
        attacker_successes: List[str] = []
        attacker_failures: List[int] = []
        res_lock = threading.Lock()

        def attacker(idx: int) -> None:
            fake_lock = OrderedRLock(level=1, name=f"g3_attacker_{idx}")
            barrier.wait(timeout=5.0)
            failed_all = True
            # 1) Try calling removed bind_owner_lock / _bind_owner_lock_once
            for meth in ("bind_owner_lock", "_bind_owner_lock_once"):
                try:
                    getattr(sm, meth)(fake_lock)
                    failed_all = False
                    with res_lock:
                        attacker_successes.append(f"T{idx}:{meth}")
                except (AttributeError, OwnerLockBindingError, TypeError):
                    pass
            # 2) Try normal attribute assignment
            for attr, val in [
                ("_owner_lock", fake_lock),
                ("owner_lock", fake_lock),
                ("_owner_bound", False),
                ("_standalone_test_mode", True),
                ("standalone_test_mode", True),
            ]:
                try:
                    setattr(sm, attr, val)
                    failed_all = False
                    with res_lock:
                        attacker_successes.append(f"T{idx}:setattr:{attr}")
                except AttributeError:
                    pass
            # 3) Try normal attribute deletion
            for attr in ("_owner_lock", "_owner_bound", "_standalone_test_mode", "_initialized", "_lock"):
                try:
                    delattr(sm, attr)
                    failed_all = False
                    with res_lock:
                        attacker_successes.append(f"T{idx}:delattr:{attr}")
                except AttributeError:
                    pass
            # 4) Try mutating state while holding fake_lock
            with fake_lock.hold(timeout=1.0):
                try:
                    sm.abort(f"g3_attack_{idx}")
                    failed_all = False
                    with res_lock:
                        attacker_successes.append(f"T{idx}:abort")
                except StateMachineOwnershipError:
                    pass

            if failed_all:
                with res_lock:
                    attacker_failures.append(idx)

        threads = [threading.Thread(target=attacker, args=(i,), name=f"g3_atk_{i}") for i in range(num_threads)]
        for t in threads:
            t.start()
        assert_all_threads_exited(threads, timeout=10.0)

        # ALL 16 attackers MUST fail; ZERO attackers gain ownership!
        self.assertEqual(attacker_successes, [])
        self.assertEqual(len(attacker_failures), num_threads)
        self.assertIs(sm.owner_lock, real_lock)
        self.assertEqual(id(sm.owner_lock), orig_lock_id)
        self.assertEqual(sm.state, CleanupState.IDLE)
        self.assertEqual(sm.history(), [])

    def test_g6_constructor_failure_injection_and_half_initialized_fail_closed(self) -> None:
        """G6: Controlled failure injection during __init__ (no production hooks!) leaves half-init object unusable."""
        real_lock = OrderedRLock(level=1, name="g6_real_lock")

        # 1) Raw __new__ bypass
        raw_sm = CleanupStateMachine.__new__(CleanupStateMachine)
        self.assertFalse(raw_sm.is_initialized)
        self.assertFalse(raw_sm.is_owner_bound)

        # 2) Exception injected during internal Level 2 OrderedRLock construction (via unittest.mock.patch)
        captured: List[CleanupStateMachine] = []
        orig_init = CleanupStateMachine.__init__

        def _capture_on_fail(self_obj: CleanupStateMachine, **kwargs) -> None:
            captured.append(self_obj)
            orig_init(self_obj, **kwargs)

        with mock.patch.object(OrderedRLock, "__init__", side_effect=RuntimeError("injected_internal_lock_crash")):
            with mock.patch.object(CleanupStateMachine, "__init__", _capture_on_fail):
                with self.assertRaises(RuntimeError):
                    CleanupStateMachine(owner_lock=real_lock)

        self.assertEqual(len(captured), 1)
        half_sm = captured[0]
        self.assertFalse(half_sm.is_initialized)
        self.assertFalse(half_sm.is_owner_bound)

        # Both raw_sm and half_sm MUST fail closed on every operation
        for broken in (raw_sm, half_sm):
            with real_lock.hold():
                for fn in [
                    lambda b=broken: b.owner_lock,
                    lambda b=broken: b.state,
                    lambda b=broken: b.is_corrupted,
                    lambda b=broken: b.history(),
                    lambda b=broken: b.transition(CleanupState.ACQUIRING, "half"),
                    lambda b=broken: b.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "half"),
                    lambda b=broken: b.assert_state_is(CleanupState.IDLE, "half"),
                    lambda b=broken: b.abort("half"),
                    lambda b=broken: b.reset_to_idle("half"),
                    lambda b=broken: b.inject_state_for_test("BOGUS"),
                ]:
                    with self.assertRaises(UninitializedStateMachineError):
                        fn()

    def test_g7_legitimate_production_cleanup_end_to_end(self) -> None:
        """G7: Normal BoundaryManager construction, auth, cleanup, lock/gate restoration all pass."""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]

        self.assertTrue(bm.is_initialized)
        self.assertIs(bm.state_machine.owner_lock, bm._coord_lock)
        self.assertIs(bm.state_machine.owner_lock, bm.coord_lock)
        self.assertFalse(bm.state_machine.is_standalone_test_mode)

        tok, audit = bm.acquire_authorization("cuda:0")
        self.assertIsNotNone(tok)
        self.assertTrue(audit["granted"])

        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertTrue(res["executed"])
        self.assertTrue(res["succeeded"])
        self.assertEqual(harness.clear_api_call_count, 1)
        self.assertEqual(harness.clear_api_succeeded_count, 1)
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)

    def test_attack_i_constructor_parameter_pollution_rejected(self) -> None:
        """Attack I: Every invalid constructor parameter combination fails closed."""
        l1 = OrderedRLock(level=1, name="atkI_L1")
        l2 = OrderedRLock(level=2, name="atkI_L2")

        # 1) Both owner_lock and standalone_test_mode=True
        with self.assertRaises(ValueError):
            CleanupStateMachine(owner_lock=l1, standalone_test_mode=True)

        # 2) Missing owner_lock in production mode
        with self.assertRaises(OwnerLockBindingError):
            CleanupStateMachine()

        # 3) Level 2 lock as owner_lock
        with self.assertRaises(ValueError):
            CleanupStateMachine(owner_lock=l2)

        # 4) Wrong type as owner_lock (threading.RLock, int, str, callable)
        for bad_lock in (threading.RLock(), 1, "lock", lambda: None):
            with self.assertRaises(ValueError):
                CleanupStateMachine(owner_lock=bad_lock)  # type: ignore[arg-type]

        # 5) Non-bool standalone_test_mode (e.g. 1, "True")
        with self.assertRaises(TypeError):
            CleanupStateMachine(standalone_test_mode=1)  # type: ignore[arg-type]

        # 6) Removed/unknown callable hook parameters MUST raise TypeError
        with self.assertRaises(TypeError):
            CleanupStateMachine(owner_lock=l1, _init_hook=lambda sm: None)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            CleanupStateMachine(owner_lock=l1, _pre_commit_hook=lambda: None)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            CleanupStateMachine(owner_lock=l1, extra_unknown=123)  # type: ignore[call-arg]

    def test_standalone_and_production_strict_separation(self) -> None:
        """Standalone test mode works independently and cannot convert to/from production mode."""
        sa = CleanupStateMachine(standalone_test_mode=True)
        self.assertTrue(sa.is_initialized)
        self.assertTrue(sa.is_standalone_test_mode)
        self.assertFalse(sa.is_owner_bound)
        self.assertIsNone(sa.owner_lock)

        # Standalone can run transitions for isolated unit tests
        self.assertEqual(sa.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "sa_ok"), CleanupState.ACQUIRING)
        self.assertEqual(sa.abort("sa_done"), CleanupState.ABORTED)
        self.assertEqual(sa.reset_to_idle("sa_reset"), CleanupState.IDLE)

        # Standalone cannot be converted to production
        l1 = OrderedRLock(level=1, name="sa_convert_L1")
        with self.assertRaises(AttributeError):
            sa._owner_lock = l1  # type: ignore[misc]
        with self.assertRaises(AttributeError):
            sa._standalone_test_mode = False  # type: ignore[misc]
        self.assertFalse(hasattr(sa, "bind_owner_lock"))

        # Sealed against subclassing
        with self.assertRaises(TypeError):
            class EvilSM(CleanupStateMachine):
                pass


if __name__ == "__main__":
    unittest.main()
