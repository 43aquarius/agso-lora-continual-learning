"""R3.1.5 Test A8: Corrupted state is terminal fail-closed and cannot be bypassed or cleared."""

from __future__ import annotations

import unittest

from diagnostics.cleanup_state_machine import (
    CleanupState,
    CorruptedStateMachineError,
)
from diagnostics.workspace_clear_adapter import make_v3_env


class TestCorruptedStateAuthorization(unittest.TestCase):
    def test_a8_corrupted_flag_cannot_be_set_cleared_or_bypassed(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine

        # Normal attribute writes/deletes to _corrupted / is_corrupted blocked
        with self.assertRaises(AttributeError):
            sm._corrupted = True
        with self.assertRaises(AttributeError):
            sm._corrupted = False
        with self.assertRaises(AttributeError):
            del sm._corrupted

        # Simulate internal integrity corruption in test via low-level CPython object.__setattr__
        # (only to verify terminal fail-closed response if corruption ever occurs).
        object.__setattr__(sm, "_corrupted", True)
        self.assertTrue(sm.is_corrupted)

        # Even with real coord_lock held, EVERY operation fails closed with CorruptedStateMachineError
        with bm.coord_lock.hold():
            for fn in (
                lambda: sm.transition(CleanupState.ACQUIRING, "try_move"),
                lambda: sm.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "try_move"),
                lambda: sm.assert_state_is(CleanupState.IDLE, "try_assert"),
                lambda: sm.abort("try_abort"),
                lambda: sm.reset_to_idle("try_reset"),
            ):
                with self.assertRaises(CorruptedStateMachineError):
                    fn()
            # Passing legacy allow_corrupted_recovery=True MUST raise TypeError (removed)
            with self.assertRaises(TypeError):
                sm.reset_to_idle("bypass", allow_corrupted_recovery=True)  # type: ignore[call-arg]

        # BoundaryManager.acquire_authorization also refuses corrupted state machine
        tok, audit = bm.acquire_authorization("cuda:0")
        self.assertIsNone(tok)
        self.assertFalse(audit["granted"])
        self.assertTrue(sm.is_corrupted)
