"""R3.1.5 Tests A3 & A4: All core state & ownership attributes are protected against write and delete."""

from __future__ import annotations

import unittest

from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.workspace_clear_adapter import make_v3_env


class TestProductionStateMachineAttributeGuard(unittest.TestCase):
    PROTECTED_FIELDS = (
        "_state",
        "state",
        "_history",
        "history",
        "_corrupted",
        "is_corrupted",
        "_owner_lock",
        "owner_lock",
        "_owner_bound",
        "_standalone_test_mode",
        "_initialized",
        "_lock",
    )

    def test_a3_and_a4_attribute_overwrite_and_delete_all_blocked(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        sm = env["boundary_manager"].state_machine

        for field in self.PROTECTED_FIELDS:
            with self.assertRaises(AttributeError, msg=f"setattr({field}) must fail"):
                setattr(sm, field, "TAMPERED")
            with self.assertRaises(AttributeError, msg=f"delattr({field}) must fail"):
                delattr(sm, field)

        self.assertEqual(sm.state, CleanupState.IDLE)
        self.assertEqual(sm.history(), [])
        self.assertFalse(sm.is_corrupted)
