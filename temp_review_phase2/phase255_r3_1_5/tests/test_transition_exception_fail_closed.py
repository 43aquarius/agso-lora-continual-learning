"""R3.1.5 Test A11: Exceptions at any stage of state transition roll back atomically and fail closed."""

from __future__ import annotations

import unittest
from unittest import mock

from diagnostics.cleanup_state_machine import CleanupState, CleanupStateMachine
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import assert_all_gates_unblocked, assert_all_locks_released


class TestTransitionExceptionFailClosed(unittest.TestCase):
    def test_a11_history_write_exception_rolls_back_state_atomically(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine

        with bm.coord_lock.hold():
            with mock.patch.object(
                CleanupStateMachine,
                "_write_history_atomic",
                side_effect=RuntimeError("injected_history_write_failure"),
            ):
                with self.assertRaises(RuntimeError):
                    sm.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "atomic_test")

        # Both _state and _history MUST remain rolled back to (IDLE, [])
        self.assertEqual(sm.state, CleanupState.IDLE)
        self.assertEqual(sm.history(), [])
        self.assertFalse(sm.is_corrupted)

    def test_a11_state_write_exception_rolls_back_atomically(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine

        with bm.coord_lock.hold():
            with mock.patch.object(
                CleanupStateMachine,
                "_write_state_atomic",
                side_effect=RuntimeError("injected_state_write_failure"),
            ):
                with self.assertRaises(RuntimeError):
                    sm.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "state_fail")

        self.assertEqual(sm.state, CleanupState.IDLE)
        self.assertEqual(sm.history(), [])

    def test_a11_record_build_exception_leaves_state_and_history_unchanged(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine

        with bm.coord_lock.hold():
            with mock.patch.object(
                CleanupStateMachine,
                "_build_transition_record",
                side_effect=RuntimeError("injected_record_build_failure"),
            ):
                with self.assertRaises(RuntimeError):
                    sm.transition(CleanupState.ACQUIRING, "rec_fail")

        self.assertEqual(sm.state, CleanupState.IDLE)
        self.assertEqual(sm.history(), [])

    def test_a11_pre_clear_hook_exception_blocks_clear_api_and_restores_cleanly(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]
        tok, audit = bm.acquire_authorization("cuda:0")
        self.assertTrue(audit["granted"])

        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=lambda: (_ for _ in ()).throw(RuntimeError("a11_pre_clear_boom")),
        )
        self.assertFalse(res["succeeded"])
        self.assertFalse(res["clear_api_invoked"])
        self.assertEqual(harness.clear_api_call_count, 0)
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)
