"""R3.1.6 A6 & A7: Stream registration, replacement, unregistration, and probe updates blocked when gate closed."""

from __future__ import annotations

import unittest
from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env


class TestStreamRegistryAdmissionIntegrity(unittest.TestCase):
    def test_a6_a7_all_external_mutations_blocked_when_gate_closed(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sr = bm.stream_registry

        sr.register_stream("s0", object(), device_str="cuda:0")
        tok, audit = bm.acquire_authorization("cuda:0")
        self.assertTrue(audit["granted"])

        with self.assertRaises(StreamAdmissionError):
            sr.register_stream("s1", object(), device_str="cuda:0")
        with self.assertRaises(StreamAdmissionError):
            sr.replace_stream("s0", object(), device_str="cuda:0")
        with self.assertRaises(StreamAdmissionError):
            sr.unregister_stream("s0")
        with self.assertRaises(StreamAdmissionError):
            sr.update_stream_capture_probe("s0", lambda: True)
        with self.assertRaises(StreamAdmissionError):
            sr.set_unmanaged_external_streams_possible(True)

        # Legacy keyword bypass_admission_for_test raises TypeError
        with self.assertRaises(TypeError):
            sr.register_stream("s1", object(), bypass_admission_for_test=True)  # type: ignore[call-arg]

        self.assertEqual(set(sr._streams.keys()), {"s0"})
        bm.revoke_active_boundary("done")
