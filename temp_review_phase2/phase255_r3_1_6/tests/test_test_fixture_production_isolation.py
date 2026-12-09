"""R3.1.6 A9: Test fixtures / doubles / subclasses cannot enter production BoundaryManager."""

from __future__ import annotations

import unittest
from diagnostics.stream_registry import ManagedStreamRegistry
from diagnostics.worker_registry import ManagedWorkerRegistry
from diagnostics.workspace_clear_authorization import TransactionCoordinator, WorkspaceClearBoundaryManager
from tests._helpers import (
    IsolatedTestStateMachine,
    IsolatedTestStreamRegistry,
    IsolatedTestTransactionCoordinator,
    IsolatedTestWorkerRegistry,
)


class TestTestFixtureProductionIsolation(unittest.TestCase):
    def test_a9_production_bm_rejects_test_doubles_at_construction_and_setattr(self) -> None:
        wr = ManagedWorkerRegistry()
        sr = ManagedStreamRegistry(unmanaged_external_streams_possible=False)
        tx = TransactionCoordinator()

        with self.assertRaises(TypeError):
            WorkspaceClearBoundaryManager(IsolatedTestWorkerRegistry(), sr, tx)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            WorkspaceClearBoundaryManager(wr, IsolatedTestStreamRegistry(), tx)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            WorkspaceClearBoundaryManager(wr, sr, IsolatedTestTransactionCoordinator())  # type: ignore[arg-type]

        bm = WorkspaceClearBoundaryManager(wr, sr, tx)
        for attr, fake in (
            ("worker_registry", IsolatedTestWorkerRegistry()),
            ("stream_registry", IsolatedTestStreamRegistry()),
            ("tx_coordinator", IsolatedTestTransactionCoordinator()),
            ("state_machine", IsolatedTestStateMachine()),
        ):
            with self.assertRaises(AttributeError):
                setattr(bm, attr, fake)
