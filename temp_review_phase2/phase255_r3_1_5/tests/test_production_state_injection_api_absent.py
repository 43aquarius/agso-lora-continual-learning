"""R3.1.5 Tests A1 & A2: Production CleanupStateMachine has zero test-injection APIs."""

from __future__ import annotations

import inspect
import unittest

from diagnostics.cleanup_state_machine import CleanupState, CleanupStateMachine
from diagnostics.workspace_clear_adapter import make_v3_env


class TestProductionStateInjectionApiAbsent(unittest.TestCase):
    FORBIDDEN_NAMES = (
        "inject_state_for_test",
        "_inject_state_for_test",
        "inject_state",
        "force_state",
        "set_state",
        "reset_state",
        "restore_state",
        "override_state",
        "mark_corrupted",
        "clear_corrupted",
        "set_corrupted",
        "bind_owner_lock",
        "_bind_owner_lock_once",
    )

    def test_a1_with_real_coord_lock_injection_api_absent_and_state_preserved(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine
        orig_state = sm.state
        orig_hist = sm.history()

        for name in self.FORBIDDEN_NAMES:
            self.assertFalse(hasattr(CleanupStateMachine, name), f"Class still exposes {name}")
            self.assertFalse(hasattr(sm, name), f"Instance still exposes {name}")

        with bm.coord_lock.hold():
            with self.assertRaises(AttributeError):
                getattr(sm, "inject_state_for_test")("MALICIOUS_STATE")

        self.assertEqual(sm.state, orig_state)
        self.assertEqual(sm.history(), orig_hist)
        self.assertFalse(sm.is_corrupted)
        self.assertEqual(env["harness"].clear_api_call_count, 0)

    def test_a2_without_coord_lock_injection_api_absent(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        sm = env["boundary_manager"].state_machine
        with self.assertRaises(AttributeError):
            getattr(sm, "inject_state_for_test")("MALICIOUS_STATE")
        self.assertEqual(sm.state, CleanupState.IDLE)
        self.assertEqual(sm.history(), [])

    def test_reset_to_idle_has_no_allow_corrupted_recovery_param(self) -> None:
        sig = inspect.signature(CleanupStateMachine.reset_to_idle)
        self.assertNotIn("allow_corrupted_recovery", sig.parameters)
