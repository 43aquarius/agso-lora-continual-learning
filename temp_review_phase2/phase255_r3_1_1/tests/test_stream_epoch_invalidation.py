"""Tests for Problem A: Stream mutations invalidate boundary epoch and token."""

from __future__ import annotations

import unittest

from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import assert_all_locks_released


class TestStreamEpochInvalidation(unittest.TestCase):
    def test_register_replace_unregister_advance_epoch_and_version(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sr = env["stream_registry"]

        e0 = bm.epoch
        v0 = sr.stream_version

        sr.register_stream("s1", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        self.assertGreater(bm.epoch, e0)
        self.assertGreater(sr.stream_version, v0)

        e1, v1 = bm.epoch, sr.stream_version
        sr.replace_stream("s1", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        self.assertGreater(bm.epoch, e1)
        self.assertGreater(sr.stream_version, v1)

        e2, v2 = bm.epoch, sr.stream_version
        sr.update_stream_capture_probe("s1", lambda: True)
        self.assertGreater(bm.epoch, e2)
        self.assertGreater(sr.stream_version, v2)

        e3, v3 = bm.epoch, sr.stream_version
        sr.unregister_stream("s1")
        self.assertGreater(bm.epoch, e3)
        self.assertGreater(sr.stream_version, v3)
        assert_all_locks_released(bm)

    def test_bypass_stream_mutation_after_authorization_invalidates_token(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sr = env["stream_registry"]
        harness = env["harness"]

        token, auth = bm.acquire_authorization("cuda:0")
        self.assertIsNotNone(token)
        self.assertTrue(auth["granted"])

        # Simulate a forced/bypassed stream registration after authorization
        sr.register_stream(
            "s_bypass",
            object(),
            device_str="cuda:0",
            is_capturing_fn=lambda: False,
            bypass_admission_for_test=True,
        )

        val = bm.validate_token(token, "cuda:0")
        self.assertFalse(val["valid"])
        reason_str = str(val.get("reason", ""))
        self.assertTrue(
            any(k in reason_str for k in ("epoch", "stream_version", "revoked", "mismatch", "inactive", "invalid")),
            f"Unexpected reason: {val}",
        )

        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=token,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertFalse(res["executed"])
        self.assertEqual(harness.clear_api_call_count, 0)
        assert_all_locks_released(bm)

    def test_untrusted_stream_registry_blocks_clear(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sr = env["stream_registry"]

        sr.set_registry_trusted(False, "external_cuda_stream_detected")
        token, auth = bm.acquire_authorization("cuda:0")
        self.assertIsNone(token)
        self.assertFalse(auth["granted"])
        self.assertEqual(env["harness"].clear_api_call_count, 0)
        assert_all_locks_released(bm)

    def test_all_stream_mutations_blocked_during_active_boundary(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sr = env["stream_registry"]
        sr.register_stream("s0", object(), device_str="cuda:0", is_capturing_fn=lambda: False)

        token, auth = bm.acquire_authorization("cuda:0")
        self.assertTrue(auth["granted"])

        with self.assertRaises(StreamAdmissionError):
            sr.register_stream("s1", object())
        with self.assertRaises(StreamAdmissionError):
            sr.replace_stream("s0", object())
        with self.assertRaises(StreamAdmissionError):
            sr.unregister_stream("s0")
        with self.assertRaises(StreamAdmissionError):
            sr.update_stream_capture_probe("s0", lambda: True)
        with self.assertRaises(StreamAdmissionError):
            sr.set_unmanaged_external_streams_possible(True)

        bm.revoke_active_boundary("done")
        assert_all_locks_released(bm)


if __name__ == "__main__":
    unittest.main()
