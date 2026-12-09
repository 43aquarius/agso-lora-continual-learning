"""R3.1.5 Test A7: Transition history is immutable, defensive-copied, and strictly consistent with state."""

from __future__ import annotations

import unittest

from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.workspace_clear_adapter import make_v3_env


class TestHistoryIntegrity(unittest.TestCase):
    def test_a7_history_storage_is_immutable_and_copy_mutation_isolated(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine

        with bm.coord_lock.hold():
            sm.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "step1")
            sm.abort("step2")
            sm.reset_to_idle("step3")

        # Internal _history is an immutable tuple (no .append/.clear)
        internal_hist = object.__getattribute__(sm, "_history")
        self.assertIsInstance(internal_hist, tuple)
        self.assertFalse(hasattr(internal_hist, "append"))
        self.assertFalse(hasattr(internal_hist, "clear"))

        # Returned history() is a fresh copy; mutating it does NOT affect internal history
        h_copy = sm.history()
        self.assertEqual(len(h_copy), 3)
        h_copy.append({"from": "FAKE", "to": "FAKE", "reason": "injected"})
        h_copy[0]["to"] = "POISONED"
        h_copy.clear()

        h_fresh = sm.history()
        self.assertEqual(len(h_fresh), 3)
        self.assertEqual([r["to"] for r in h_fresh], ["ACQUIRING", "ABORTED", "IDLE"])
        self.assertEqual(h_fresh[-1]["to"], sm.state.value)

        # Direct attribute overwrite / delete of _history and history blocked
        with self.assertRaises(AttributeError):
            sm._history = []
        with self.assertRaises(AttributeError):
            del sm._history
        with self.assertRaises(AttributeError):
            sm.history = lambda: []
