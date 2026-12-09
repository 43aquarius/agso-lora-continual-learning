"""Tests for Section 7: Unified CleanupStateMachine transitions, fail-closed unknown, and recovery."""

from __future__ import annotations

import unittest

from diagnostics.cleanup_state_machine import CleanupState, CleanupStateMachine
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import assert_all_locks_released


class TestCleanupStateMachine(unittest.TestCase):
    def test_full_valid_lifecycle_transitions(self) -> None:
        sm = CleanupStateMachine()
        self.assertEqual(sm.state, CleanupState.IDLE)
        self.assertEqual(sm.transition(CleanupState.ACQUIRING, "start"), CleanupState.ACQUIRING)
        self.assertEqual(sm.transition(CleanupState.VALIDATING, "check"), CleanupState.VALIDATING)
        self.assertEqual(sm.transition(CleanupState.QUIESCING, "quiesce"), CleanupState.QUIESCING)
        self.assertEqual(sm.transition(CleanupState.CRITICAL_SECTION, "enter_cs"), CleanupState.CRITICAL_SECTION)
        self.assertEqual(sm.transition(CleanupState.CLEARING, "clear"), CleanupState.CLEARING)
        self.assertEqual(sm.transition(CleanupState.COMPLETED, "done"), CleanupState.COMPLETED)
        self.assertEqual(sm.reset_to_idle("release"), CleanupState.IDLE)

    def test_illegal_transition_and_unknown_state_go_to_aborted(self) -> None:
        sm = CleanupStateMachine()
        # Illegal jump IDLE -> CLEARING MUST transition to ABORTED
        st = sm.transition(CleanupState.CLEARING, "illegal_jump")
        self.assertEqual(st, CleanupState.ABORTED)
        self.assertEqual(sm.state, CleanupState.ABORTED)
        sm.reset_to_idle("recover")
        self.assertEqual(sm.state, CleanupState.IDLE)

        # Unknown state object MUST transition to ABORTED (fail-closed)
        st2 = sm.transition("BOGUS_UNKNOWN_STATE", "unknown_input")
        self.assertEqual(st2, CleanupState.ABORTED)
        self.assertEqual(sm.state, CleanupState.ABORTED)

    def test_boundary_manager_drives_state_machine_through_all_states(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        token, auth = bm.acquire_authorization("cuda:0")
        self.assertTrue(auth["granted"])
        self.assertIn(bm.state_machine.state, (CleanupState.VALIDATING, CleanupState.QUIESCING))

        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=token,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertTrue(res["executed"])
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        states_visited = [h["to"] for h in bm.state_machine.history()]
        for expected in [
            CleanupState.ACQUIRING.value,
            CleanupState.VALIDATING.value,
            CleanupState.QUIESCING.value,
            CleanupState.CRITICAL_SECTION.value,
            CleanupState.CLEARING.value,
            CleanupState.COMPLETED.value,
            CleanupState.IDLE.value,
        ]:
            self.assertIn(expected, states_visited)
        assert_all_locks_released(bm)

    def test_unsafe_path_records_aborted_and_resets_to_idle(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=True)
        bm = env["boundary_manager"]
        token, auth = bm.acquire_authorization("cuda:0")
        self.assertIsNone(token)
        self.assertFalse(auth["granted"])
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        states_visited = [h["to"] for h in bm.state_machine.history()]
        self.assertIn(CleanupState.ABORTED.value, states_visited)
        assert_all_locks_released(bm)


if __name__ == "__main__":
    unittest.main()
