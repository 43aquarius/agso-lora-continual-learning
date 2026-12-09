"""R3.1.5 Test A5: Isolated test fixtures cannot be installed onto production BoundaryManager."""

from __future__ import annotations

import unittest

from diagnostics.cleanup_state_machine import (
    CleanupStateMachine,
    UninitializedStateMachineError,
)
from diagnostics.workspace_clear_adapter import make_v3_env
from tests._helpers import IsolatedTestStateMachine


class TestTestFixtureProductionIsolation(unittest.TestCase):
    def test_a5_isolated_fixture_and_standalone_cannot_be_installed_on_bm(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        orig_sm = bm.state_machine

        iso = IsolatedTestStateMachine()
        iso.inject_state("MALICIOUS_STATE", mark_corrupted=True)
        self.assertNotIsInstance(iso, CleanupStateMachine)

        standalone = CleanupStateMachine(standalone_test_mode=True)
        self.assertTrue(standalone.is_standalone_test_mode)

        for candidate in (iso, standalone):
            with self.assertRaises(AttributeError):
                bm.state_machine = candidate
            with self.assertRaises(AttributeError):
                bm._state_machine = candidate

        # Subclassing CleanupStateMachine is sealed
        with self.assertRaises(TypeError):
            class _EvilSM(CleanupStateMachine):
                pass

        self.assertIs(bm.state_machine, orig_sm)
        self.assertFalse(bm.state_machine.is_standalone_test_mode)

        # Defense-in-depth: even if _state_machine were forced to a standalone/fixture via low-level bypass,
        # _require_initialized() refuses to operate on it.
        env2 = make_v3_env(unmanaged_external_streams_possible=False)
        bm2 = env2["boundary_manager"]
        object.__setattr__(bm2, "_state_machine", iso)
        with self.assertRaises(UninitializedStateMachineError):
            bm2.acquire_authorization("cuda:0")
