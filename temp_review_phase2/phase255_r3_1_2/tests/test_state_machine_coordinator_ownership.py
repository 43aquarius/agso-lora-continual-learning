"""Section 5.B: CleanupStateMachine coordinator ownership & lock-hierarchy verification."""

from __future__ import annotations

import threading
import unittest

from diagnostics.cleanup_state_machine import (
    CleanupState,
    CleanupStateMachine,
    LockOrderViolationError,
    StateMachineOwnershipError,
)
from diagnostics.workspace_clear_adapter import make_v3_env
from tests._helpers import assert_all_locks_released, assert_all_threads_exited


class TestStateMachineCoordinatorOwnership(unittest.TestCase):
    def test_unbound_production_mode_refuses_mutations(self) -> None:
        sm = CleanupStateMachine()  # standalone_test_mode=False, owner_lock=None
        with self.assertRaises(StateMachineOwnershipError):
            sm.transition(CleanupState.ACQUIRING, "no_owner")
        with self.assertRaises(StateMachineOwnershipError):
            sm.abort("no_owner")
        with self.assertRaises(StateMachineOwnershipError):
            sm.reset_to_idle("no_owner")
        self.assertEqual(sm.state, CleanupState.IDLE)

    def test_mutators_without_holding_coord_lock_are_rejected(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine

        # 1. transition() without _coord_lock -> StateMachineOwnershipError
        with self.assertRaises(StateMachineOwnershipError):
            sm.transition(CleanupState.ACQUIRING, "unowned")
        # 2. transition_or_raise() without _coord_lock -> StateMachineOwnershipError
        with self.assertRaises(StateMachineOwnershipError):
            sm.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "unowned")
        # 3. abort() without _coord_lock -> StateMachineOwnershipError
        with self.assertRaises(StateMachineOwnershipError):
            sm.abort("unowned")
        # 4. reset_to_idle() without _coord_lock -> StateMachineOwnershipError
        with self.assertRaises(StateMachineOwnershipError):
            sm.reset_to_idle("unowned")

        self.assertEqual(sm.state, CleanupState.IDLE)
        self.assertEqual(sm.history(), [])
        assert_all_locks_released(bm)

    def test_valid_transitions_succeed_inside_coord_lock(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine

        with bm._coord_lock.hold(timeout=2.0):
            sm.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "ok1")
            sm.transition_or_raise(CleanupState.ACQUIRING, CleanupState.VALIDATING, "ok2")
            sm.abort("test_abort")
            sm.reset_to_idle("test_reset")
        self.assertEqual(sm.state, CleanupState.IDLE)
        assert_all_locks_released(bm)

    def test_cross_thread_direct_mutation_rejected_while_owner_holds_coord_lock(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine

        owner_ready = threading.Event()
        attacker_done = threading.Event()
        attacker_excs = []

        def _attacker() -> None:
            assert owner_ready.wait(timeout=3.0)
            for fn in (
                lambda: sm.transition(CleanupState.ABORTED, "cross_thread"),
                lambda: sm.abort("cross_thread_abort"),
                lambda: sm.reset_to_idle("cross_thread_reset"),
            ):
                try:
                    fn()
                except StateMachineOwnershipError as exc:
                    attacker_excs.append(type(exc).__name__)
            # Read-only state/history inspection is safe and does not invert lock order
            _ = sm.state
            _ = sm.history()
            attacker_done.set()

        t = threading.Thread(target=_attacker, name="sm_cross_thread_attacker")
        t.start()
        with bm._coord_lock.hold(timeout=2.0):
            sm.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "owner_holds")
            owner_ready.set()
            assert attacker_done.wait(timeout=3.0)
            self.assertEqual(sm.state, CleanupState.ACQUIRING)
            sm.abort("done")
            sm.reset_to_idle("done")
        assert_all_threads_exited([t], timeout=3.0)
        self.assertEqual(attacker_excs, ["StateMachineOwnershipError"] * 3)
        assert_all_locks_released(bm)

    def test_nested_lock_acquisition_never_allows_level2_to_level1_inversion(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine

        # Holding Level 2 sm._lock and attempting Level 1 _coord_lock MUST raise LockOrderViolationError
        with sm._lock.hold(timeout=1.0):
            with self.assertRaises(LockOrderViolationError):
                bm._coord_lock.acquire(timeout=1.0)
        assert_all_locks_released(bm)


if __name__ == "__main__":
    unittest.main()
