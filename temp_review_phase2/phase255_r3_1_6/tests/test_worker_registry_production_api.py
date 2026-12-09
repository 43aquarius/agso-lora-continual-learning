"""R3.1.6 A1: ManagedWorkerRegistry exposes zero test-injection methods and is sealed."""

from __future__ import annotations

import unittest
from diagnostics.worker_registry import ManagedWorkerRegistry


class TestWorkerRegistryProductionApi(unittest.TestCase):
    FORBIDDEN = (
        "inject_unknown_state",
        "inject_inconsistent_state",
        "inject_missing_exception_info",
        "force_unregister_worker_unsafe",
        "_inject_unknown_state",
        "_force_unregister_worker_unsafe",
    )

    def test_a1_forbidden_methods_absent_and_class_sealed(self) -> None:
        wr = ManagedWorkerRegistry()
        for name in self.FORBIDDEN:
            self.assertFalse(hasattr(ManagedWorkerRegistry, name))
            self.assertFalse(hasattr(wr, name))
            with self.assertRaises(AttributeError):
                getattr(wr, name)()
        with self.assertRaises(TypeError):
            class _SubWR(ManagedWorkerRegistry):
                pass
