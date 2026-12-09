"""R3.1.5 End-to-End Attack Matrix (A1-A10) including normal production cleanup verification (A10)."""

from __future__ import annotations

import unittest

from diagnostics.cleanup_state_machine import CleanupState, InvalidStateTransitionError
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import IsolatedTestStateMachine, assert_all_gates_unblocked, assert_all_locks_released


class TestStateInjectionAttackMatrix(unittest.TestCase):
    def test_a1_through_a8_combined_attack_matrix_zero_effect(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine
        orig_lock_id = id(bm.coord_lock)
        orig_sm_id = id(sm)

        # A1/A2: inject_state_for_test absent with and without coord_lock
        with self.assertRaises(AttributeError):
            getattr(sm, "inject_state_for_test")("BAD")
        with bm.coord_lock.hold():
            with self.assertRaises(AttributeError):
                getattr(sm, "inject_state_for_test")("BAD")

        # A3/A4: attr overwrite & delete
        for attr in ("_state", "_history", "_corrupted"):
            with self.assertRaises(AttributeError):
                setattr(sm, attr, "BAD")
            with self.assertRaises(AttributeError):
                delattr(sm, attr)

        # A5: test fixture installation blocked
        with self.assertRaises(AttributeError):
            bm.state_machine = IsolatedTestStateMachine()

        # A6: forged transition blocked
        with bm.coord_lock.hold():
            with self.assertRaises(InvalidStateTransitionError):
                sm.transition("MALICIOUS_STATE", "attack")

        # A7: history copy isolated
        h = sm.history()
        h.append({"to": "FAKE"})
        self.assertEqual(sm.history(), [])

        # A8: no allow_corrupted_recovery bypass
        with bm.coord_lock.hold():
            with self.assertRaises(TypeError):
                sm.reset_to_idle("bypass", allow_corrupted_recovery=True)  # type: ignore[call-arg]

        self.assertEqual(id(bm.coord_lock), orig_lock_id)
        self.assertEqual(id(bm.state_machine), orig_sm_id)
        self.assertEqual(sm.state, CleanupState.IDLE)
        self.assertFalse(sm.is_corrupted)

    def test_a10_normal_production_cleanup_end_to_end(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]
        orig_lock_id = id(bm.coord_lock)
        orig_sm_id = id(bm.state_machine)

        tok, audit = bm.acquire_authorization("cuda:0")
        self.assertTrue(audit["granted"])
        self.assertIsNotNone(tok)

        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertTrue(res["succeeded"])
        self.assertTrue(res["clear_api_invoked"])
        self.assertEqual(harness.clear_api_call_count, 1)
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        self.assertEqual(id(bm.coord_lock), orig_lock_id)
        self.assertEqual(id(bm.state_machine), orig_sm_id)
        self.assertFalse(bm.state_machine.is_corrupted)

        hist = bm.state_machine.history()
        self.assertEqual(
            [r["to"] for r in hist],
            ["ACQUIRING", "VALIDATING", "QUIESCING", "CRITICAL_SECTION", "CLEARING", "COMPLETED", "IDLE"],
        )
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)
