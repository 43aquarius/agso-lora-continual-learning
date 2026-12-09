"""R3.1.5 Test A6: Illegal/unknown transitions fail closed with zero state/history/corrupted mutation."""

from __future__ import annotations

from enum import Enum
import unittest

from diagnostics.cleanup_state_machine import CleanupState, InvalidStateTransitionError
from diagnostics.workspace_clear_adapter import make_v3_env


class _FakeStateEnum(str, Enum):
    IDLE = "IDLE"
    MALICIOUS = "MALICIOUS"


class TestIllegalTransitionAtomicity(unittest.TestCase):
    def test_a6_forged_and_disallowed_transitions_leave_state_and_history_untouched(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine

        # Move legally to ACQUIRING first so we test non-empty history preservation too
        with bm.coord_lock.hold():
            sm.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "legit_step")
            snap_state = sm.state
            snap_history = sm.history()

            bad_targets = [
                "UNKNOWN_STATE",
                "MALICIOUS_STATE",
                _FakeStateEnum.MALICIOUS,
                _FakeStateEnum.IDLE,
                None,
                12345,
                object(),
                CleanupState.CLEARING,
                CleanupState.COMPLETED,
                CleanupState.IDLE,
            ]
            for bad in bad_targets:
                with self.assertRaises(InvalidStateTransitionError):
                    sm.transition(bad, "bad_target")
                self.assertEqual(sm.state, snap_state)
                self.assertEqual(sm.history(), snap_history)
                self.assertFalse(sm.is_corrupted)

            # Mismatched expected_from in transition_or_raise
            with self.assertRaises(InvalidStateTransitionError):
                sm.transition_or_raise(CleanupState.IDLE, CleanupState.VALIDATING, "wrong_expected")
            self.assertEqual(sm.state, snap_state)
            self.assertEqual(sm.history(), snap_history)
            self.assertFalse(sm.is_corrupted)

            # Clean abort and reset
            sm.abort("test_done")
            sm.reset_to_idle("test_reset")
        self.assertEqual(sm.state, CleanupState.IDLE)
