"""R3.1.6 A5: ManagedStreamRegistry has zero bypass_admission_for_test or equivalent parameters."""

from __future__ import annotations

import inspect
import unittest
from diagnostics.stream_registry import ManagedStreamRegistry


class TestStreamRegistryNoBypass(unittest.TestCase):
    METHODS = (
        "register_stream",
        "replace_stream",
        "unregister_stream",
        "update_stream_capture_probe",
        "set_unmanaged_external_streams_possible",
    )
    FORBIDDEN_SUBSTRINGS = ("bypass", "for_test", "skip_gate", "skip_admission", "force_", "override")

    def test_a5_no_bypass_params_in_signatures_and_class_sealed(self) -> None:
        for mname in self.METHODS:
            fn = getattr(ManagedStreamRegistry, mname)
            params = list(inspect.signature(fn).parameters.keys())
            for p in params:
                for bad in self.FORBIDDEN_SUBSTRINGS:
                    self.assertNotIn(bad, p, f"{mname} still has forbidden param {p}")
        with self.assertRaises(TypeError):
            class _SubSR(ManagedStreamRegistry):
                pass
