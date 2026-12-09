"""R3.1.6 Section 10.1 & A14: R3.1.5 state write boundary, history atomicity, and corrupted latch regression."""

from __future__ import annotations

import unittest
from unittest import mock
from diagnostics.cleanup_state_machine import (
    CleanupState,
    CleanupStateMachine,
    CorruptedStateMachineError,
    InvalidStateTransitionError,
)
from diagnostics.workspace_clear_adapter import make_v3_env


class TestR315Regression(unittest.TestCase):
    def test_r315_invariants_preserved(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine

        self.assertFalse(hasattr(sm, "inject_state_for_test"))
        with bm.coord_lock.hold():
            with self.assertRaises(InvalidStateTransitionError):
                sm.transition("UNKNOWN", "r315_reg")
            self.assertEqual(sm.state, CleanupState.IDLE)
            self.assertEqual(sm.history(), [])

            with mock.patch.object(CleanupStateMachine, "_write_history_atomic", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    sm.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "atomic")
            self.assertEqual(sm.state, CleanupState.IDLE)
            self.assertEqual(sm.history(), [])

        object.__setattr__(sm, "_corrupted", True)
        with bm.coord_lock.hold():
            with self.assertRaises(CorruptedStateMachineError):
                sm.reset_to_idle("blocked")
