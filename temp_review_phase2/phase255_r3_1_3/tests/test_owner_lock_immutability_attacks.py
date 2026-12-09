"""Phase 2.5.5-R3.1.3 Section 3.3: Attack Tests A-G for Immutable Owner Lock Binding."""

from __future__ import annotations

import threading
import unittest
from typing import List, Tuple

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


class TestOwnerLockImmutabilityAttacks(unittest.TestCase):
    """Verify owner_lock cannot be rebound, forged, downgraded, subclassed, or half-initialized."""

    def test_attack_a_duplicate_binding_rejected_and_identity_preserved(self) -> None:
        """Attack A: Re-calling bind_owner_lock() on a bound production instance fails (new lock & same lock)."""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine
        orig_lock = sm.owner_lock
        orig_id = id(orig_lock)

        # Production owner_lock must be the EXACT same object as BoundaryManager._coord_lock
        self.assertIs(orig_lock, bm._coord_lock)
        self.assertTrue(sm.is_owner_bound)
        self.assertFalse(sm.is_standalone_test_mode)

        # Attempt 1: rebind with a different Level 1 lock
        new_lock = OrderedRLock(level=1, name="replacement_level1_lock")
        with self.assertRaises(OwnerLockBindingError):
            sm.bind_owner_lock(new_lock)
        self.assertIs(sm.owner_lock, orig_lock)
        self.assertEqual(id(sm.owner_lock), orig_id)

        # Attempt 2: rebind with the exact same lock is ALSO rejected (strict single-assignment)
        with self.assertRaises(OwnerLockBindingError):
            sm.bind_owner_lock(orig_lock)
        self.assertIs(sm.owner_lock, orig_lock)
        self.assertEqual(id(sm.owner_lock), orig_id)

    def test_attack_b_forged_coord_lock_cannot_bind_or_pass_ownership(self) -> None:
        """Attack B: Attacker's Level 1 OrderedRLock cannot be bound or pass ownership verification."""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine
        real_lock = bm._coord_lock
        attacker_lock = OrderedRLock(level=1, name="attacker_forged_coord_lock")

        with self.assertRaises(OwnerLockBindingError):
            sm.bind_owner_lock(attacker_lock)

        self.assertIs(sm.owner_lock, real_lock)
        self.assertIsNot(sm.owner_lock, attacker_lock)

        with attacker_lock.hold():
            self.assertTrue(attacker_lock.is_held_by_current_thread())
            self.assertFalse(real_lock.is_held_by_current_thread())
            with self.assertRaises(StateMachineOwnershipError):
                sm.abort("attack_b_hijack")
        self.assertEqual(sm.state, CleanupState.IDLE)

    def test_attack_c_lockless_rebind_while_thread_a_holds_real_coord_lock(self) -> None:
        """Attack C: Thread B without real _coord_lock attempts rebind while Thread A actively uses state machine."""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine
        real_lock = bm._coord_lock
        attacker_lock = OrderedRLock(level=1, name="thread_b_attacker_lock")

        a_ready = threading.Event()
        b_done = threading.Event()
        b_errors: List[Exception] = []
        a_observed_states: List[object] = []

        def thread_a() -> None:
            with real_lock.hold():
                sm.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "a_acquiring")
                a_ready.set()
                self.assertTrue(b_done.wait(timeout=5.0))
                # State and owner lock must be 100% untouched by Thread B's attack
                a_observed_states.append(sm.state)
                self.assertIs(sm.owner_lock, real_lock)
                sm.abort("a_cleanup_done")
                sm.reset_to_idle("a_reset")

        def thread_b() -> None:
            self.assertTrue(a_ready.wait(timeout=5.0))
            try:
                sm.bind_owner_lock(attacker_lock)
            except Exception as exc:
                b_errors.append(exc)
            finally:
                b_done.set()

        ta = threading.Thread(target=thread_a, name="attack_c_owner_A")
        tb = threading.Thread(target=thread_b, name="attack_c_attacker_B")
        ta.start()
        tb.start()
        assert_all_threads_exited([ta, tb], timeout=10.0)

        self.assertEqual(len(b_errors), 1)
        self.assertIsInstance(b_errors[0], OwnerLockBindingError)
        self.assertEqual(a_observed_states, [CleanupState.ACQUIRING])
        self.assertIs(sm.owner_lock, real_lock)
        self.assertEqual(sm.state, CleanupState.IDLE)
        assert_all_locks_released(bm)

    def test_attack_d_holding_forged_lock_rejected_on_all_mutators(self) -> None:
        """Attack D: Thread B holding a forged Level 1 lock is rejected on EVERY mutating method."""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine
        forged_lock = OrderedRLock(level=1, name="forged_level1")
        refusals: List[str] = []

        def thread_b() -> None:
            with forged_lock.hold():
                for name, fn in [
                    ("transition", lambda: sm.transition(CleanupState.ACQUIRING, "forged")),
                    ("transition_or_raise", lambda: sm.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "forged")),
                    ("assert_state_is", lambda: sm.assert_state_is(CleanupState.IDLE, "forged")),
                    ("abort", lambda: sm.abort("forged")),
                    ("reset_to_idle", lambda: sm.reset_to_idle("forged")),
                    ("inject_state_for_test", lambda: sm.inject_state_for_test("BOGUS")),
                ]:
                    try:
                        fn()
                    except StateMachineOwnershipError:
                        refusals.append(name)

        tb = threading.Thread(target=thread_b, name="attack_d_forged_B")
        tb.start()
        assert_all_threads_exited([tb], timeout=5.0)

        self.assertEqual(
            refusals,
            ["transition", "transition_or_raise", "assert_state_is", "abort", "reset_to_idle", "inject_state_for_test"],
        )
        self.assertEqual(sm.state, CleanupState.IDLE)
        self.assertEqual(sm.history(), [])

    def test_attack_e_production_mode_downgrade_and_subclass_blocked(self) -> None:
        """Attack E: Cannot downgrade production mode to standalone_test_mode, mutate/delete attrs, or subclass."""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine
        real_lock = bm._coord_lock
        forged_lock = OrderedRLock(level=1, name="forged_attr_lock")

        # Direct attribute mutation attempts must all fail with AttributeError
        for attr, val in [
            ("_standalone_test_mode", True),
            ("standalone_test_mode", True),
            ("_owner_lock", forged_lock),
            ("owner_lock", forged_lock),
            ("_owner_bound", False),
            ("_initialized", False),
        ]:
            with self.assertRaises(AttributeError):
                setattr(sm, attr, val)

        # Direct attribute deletion attempts must all fail with AttributeError
        for attr in ("_owner_lock", "_standalone_test_mode", "_owner_bound", "_initialized", "_binding_lock", "_lock"):
            with self.assertRaises(AttributeError):
                delattr(sm, attr)

        # Constructing with both owner_lock and standalone_test_mode=True is refused
        with self.assertRaises(ValueError):
            CleanupStateMachine(owner_lock=real_lock, standalone_test_mode=True)

        # Standalone test instance cannot be rebound into a production instance
        standalone_sm = CleanupStateMachine(standalone_test_mode=True)
        self.assertTrue(standalone_sm.is_standalone_test_mode)
        self.assertFalse(standalone_sm.is_owner_bound)
        with self.assertRaises(OwnerLockBindingError):
            standalone_sm.bind_owner_lock(forged_lock)

        # Subclassing CleanupStateMachine to weaken ownership invariants is sealed
        with self.assertRaises(TypeError):
            class EvilStateMachine(CleanupStateMachine):
                def _require_owner_lock(self, op_name: str) -> None:
                    return

        # Original production state machine remains intact
        self.assertIs(sm.owner_lock, real_lock)
        self.assertFalse(sm.is_standalone_test_mode)
        self.assertTrue(sm.is_owner_bound)

    def test_attack_f_half_initialized_object_cannot_execute_operations(self) -> None:
        """Attack F: Exception during construction or __new__ bypass leaves object unusable (fail-closed)."""
        captured: List[CleanupStateMachine] = []

        def _failing_hook(instance: CleanupStateMachine) -> None:
            captured.append(instance)
            raise RuntimeError("injected_constructor_crash")

        real_lock = OrderedRLock(level=1, name="half_init_lock")
        with self.assertRaises(RuntimeError):
            CleanupStateMachine(owner_lock=real_lock, _init_hook=_failing_hook)

        self.assertEqual(len(captured), 1)
        half_sm = captured[0]
        self.assertFalse(half_sm.is_initialized)
        self.assertFalse(half_sm.is_owner_bound)

        # Also test raw __new__ bypass
        raw_sm = CleanupStateMachine.__new__(CleanupStateMachine)
        self.assertFalse(raw_sm.is_initialized)

        for broken in (half_sm, raw_sm):
            with real_lock.hold():
                with self.assertRaises(UninitializedStateMachineError):
                    _ = broken.state
                with self.assertRaises(UninitializedStateMachineError):
                    broken.history()
                with self.assertRaises(UninitializedStateMachineError):
                    broken.transition(CleanupState.ACQUIRING, "half_init")
                with self.assertRaises(UninitializedStateMachineError):
                    broken.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "half_init")
                with self.assertRaises(UninitializedStateMachineError):
                    broken.assert_state_is(CleanupState.IDLE, "half_init")
                with self.assertRaises(UninitializedStateMachineError):
                    broken.abort("half_init")
                with self.assertRaises(UninitializedStateMachineError):
                    broken.reset_to_idle("half_init")
                with self.assertRaises(UninitializedStateMachineError):
                    broken.bind_owner_lock(real_lock)

    def test_attack_g_cross_thread_racing_bind_zero_toctou(self) -> None:
        """Attack G: 16 threads race to bind distinct Level 1 locks; exactly 1 wins with zero TOCTOU."""
        num_threads = 16
        sm = CleanupStateMachine()  # Deferred-bind production instance (unbound)
        self.assertTrue(sm.is_initialized)
        self.assertFalse(sm.is_owner_bound)
        self.assertFalse(sm.is_standalone_test_mode)

        # Unbound production instance refuses mutation before binding
        with self.assertRaises(StateMachineOwnershipError):
            sm.transition(CleanupState.ACQUIRING, "unbound")

        barrier = threading.Barrier(num_threads)
        candidates = [OrderedRLock(level=1, name=f"race_cand_{i}") for i in range(num_threads)]
        winners: List[Tuple[int, OrderedRLock]] = []
        losers: List[Tuple[int, Exception]] = []
        res_lock = threading.Lock()

        def racer(idx: int) -> None:
            barrier.wait(timeout=5.0)
            try:
                sm.bind_owner_lock(candidates[idx])
                with res_lock:
                    winners.append((idx, candidates[idx]))
            except OwnerLockBindingError as exc:
                with res_lock:
                    losers.append((idx, exc))

        threads = [threading.Thread(target=racer, args=(i,), name=f"bind_racer_{i}") for i in range(num_threads)]
        for t in threads:
            t.start()
        assert_all_threads_exited(threads, timeout=10.0)

        self.assertEqual(len(winners), 1)
        self.assertEqual(len(losers), num_threads - 1)
        winner_idx, winner_lock = winners[0]
        self.assertIs(sm.owner_lock, winner_lock)
        self.assertTrue(sm.is_owner_bound)

        # Only the winning lock can mutate; every losing lock is rejected
        for i, cand in enumerate(candidates):
            with cand.hold():
                if i == winner_idx:
                    sm.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "winner_ok")
                    sm.abort("winner_abort")
                    sm.reset_to_idle("winner_reset")
                else:
                    with self.assertRaises(StateMachineOwnershipError):
                        sm.transition(CleanupState.ACQUIRING, "loser_blocked")
        self.assertEqual(sm.state, CleanupState.IDLE)

    def test_production_cleanup_still_works_end_to_end_with_immutable_owner(self) -> None:
        """Sanity check: legitimate BoundaryManager clear succeeds with immutable owner_lock."""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]
        tok, _ = bm.acquire_authorization("cuda:0")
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
        self.assertIs(bm.state_machine.owner_lock, bm._coord_lock)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)


if __name__ == "__main__":
    unittest.main()
