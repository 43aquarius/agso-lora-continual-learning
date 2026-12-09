"""R3.1.5: Production state writes are restricted exclusively to verified transitions."""

from __future__ import annotations

import unittest

from diagnostics.cleanup_state_machine import (
    CleanupState,
    InvalidStateTransitionError,
    StateMachineOwnershipError,
)
from diagnostics.workspace_clear_adapter import make_v3_env


class TestProductionStateWriteGuard(unittest.TestCase):
    def test_holding_real_coord_lock_still_blocks_disallowed_transitions(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine

        with bm.coord_lock.hold():
            # IDLE -> CLEARING is forbidden even while holding real coord_lock
            with self.assertRaises(InvalidStateTransitionError):
                sm.transition(CleanupState.CLEARING, "bypass_attempt")
            with self.assertRaises(InvalidStateTransitionError):
                sm.transition("MALICIOUS_STATE", "string_bypass")
            with self.assertRaises(InvalidStateTransitionError):
                sm.transition_or_raise(CleanupState.IDLE, CleanupState.COMPLETED, "skip_all")

        self.assertEqual(sm.state, CleanupState.IDLE)
        self.assertEqual(sm.history(), [])
        self.assertFalse(sm.is_corrupted)

    def test_without_coord_lock_all_mutators_rejected(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        sm = env["boundary_manager"].state_machine

        for fn in (
            lambda: sm.transition(CleanupState.ACQUIRING, "no_lock"),
            lambda: sm.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "no_lock"),
            lambda: sm.assert_state_is(CleanupState.IDLE, "no_lock"),
            lambda: sm.abort("no_lock"),
            lambda: sm.reset_to_idle("no_lock"),
        ):
            with self.assertRaises(StateMachineOwnershipError):
                fn()

        self.assertEqual(sm.state, CleanupState.IDLE)
        self.assertEqual(sm.history(), [])
