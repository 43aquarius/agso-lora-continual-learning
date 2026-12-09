"""Section 5.C: Invalid state transitions MUST block clear_fn() with clear_api_call_count == 0."""

from __future__ import annotations

import unittest

from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import assert_all_gates_unblocked, assert_all_locks_released


class TestInvalidStateTransitionBlocksClear(unittest.TestCase):
    def test_corrupted_state_before_validating_blocks_clear(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        with bm._coord_lock.hold(timeout=2.0):
            bm.state_machine.inject_state_for_test("UNKNOWN_BOGUS", mark_corrupted=True)
        tok, auth = bm.acquire_authorization("cuda:0")
        self.assertIsNone(tok)
        self.assertFalse(auth["granted"])
        self.assertEqual(env["harness"].clear_api_call_count, 0)
        assert_all_locks_released(bm)

    def test_validating_state_corrupted_before_quiescing_blocks_clear(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok, auth = bm.acquire_authorization("cuda:0")
        self.assertTrue(auth["granted"])

        # Corrupt state while still in VALIDATING before entering cleanup_critical_section
        with bm._coord_lock.hold(timeout=2.0):
            bm.state_machine.abort("injected_abort_in_validating")

        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertFalse(res["executed"])
        self.assertFalse(res["clear_api_invoked"])
        self.assertEqual(res["status"], "REFUSED_INVALID_STATE_TRANSITION")
        self.assertEqual(env["harness"].clear_api_call_count, 0)
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)

    def test_aborted_inside_critical_section_blocks_transition_to_clearing_and_clear_fn(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok, _ = bm.acquire_authorization("cuda:0")

        def _abort_in_cs() -> None:
            bm.abort_active_state("unexpected_abort_before_clearing")

        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=_abort_in_cs,
        )
        self.assertFalse(res["executed"])
        self.assertFalse(res["clear_api_invoked"])
        self.assertEqual(res["status"], "REFUSED_INVALID_STATE_TRANSITION")
        self.assertEqual(env["harness"].clear_api_call_count, 0)
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)

    def test_unknown_state_injected_inside_critical_section_blocks_clear_fn(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok, _ = bm.acquire_authorization("cuda:0")

        def _inject_unknown() -> None:
            bm.state_machine.inject_state_for_test("UNKNOWN_STATE_X", mark_corrupted=True)

        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=_inject_unknown,
        )
        self.assertFalse(res["executed"])
        self.assertFalse(res["clear_api_invoked"])
        self.assertEqual(res["status"], "REFUSED_INVALID_STATE_TRANSITION")
        self.assertEqual(env["harness"].clear_api_call_count, 0)
        # Corrupted state must NOT silently reset to IDLE (fail-closed stays ABORTED until explicit recovery)
        self.assertEqual(bm.state_machine.state, CleanupState.ABORTED)
        self.assertTrue(bm.state_machine.is_corrupted)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)

    def test_abnormal_transition_return_value_blocks_clear_fn(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok, _ = bm.acquire_authorization("cuda:0")

        orig_fn = bm.transition_state_or_raise

        def _bad_return(expected_from, target, reason=""):
            if target == CleanupState.CLEARING:
                return CleanupState.ABORTED  # simulate broken return value
            return orig_fn(expected_from, target, reason)

        bm.transition_state_or_raise = _bad_return  # type: ignore[method-assign]
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "REFUSED_INVALID_STATE_TRANSITION")
        self.assertEqual(env["harness"].clear_api_call_count, 0)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)

    def test_transition_raising_runtime_error_blocks_clear_fn(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok, _ = bm.acquire_authorization("cuda:0")

        def _exploding_transition(expected_from, target, reason=""):
            raise RuntimeError("injected_transition_boom")

        bm.transition_state_or_raise = _exploding_transition  # type: ignore[method-assign]
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertFalse(res["executed"])
        self.assertEqual(env["harness"].clear_api_call_count, 0)
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)


if __name__ == "__main__":
    unittest.main()
