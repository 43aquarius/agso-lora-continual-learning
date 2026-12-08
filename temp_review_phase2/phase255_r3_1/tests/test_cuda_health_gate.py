"""Unit tests for CUDA synchronize & health gate (Section 5 & 7)."""

import sys
import unittest
from pathlib import Path

R3_1_ROOT = Path(__file__).resolve().parents[1]
if str(R3_1_ROOT) not in sys.path:
    sys.path.insert(0, str(R3_1_ROOT))

from diagnostics.fault_injection_tests import make_env
from diagnostics.workspace_clear_adapter import safe_clear_cublas_workspaces_v2


class TestCudaHealthGate(unittest.TestCase):
    def test_01_sync_success_and_healthy_allows_clear(self):
        wr, sr, tx, bm, h = make_env()
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertTrue(res["succeeded"])
        self.assertGreaterEqual(h.sync_call_count, 1)
        self.assertEqual(h.clear_api_call_count, 1)

    def test_02_sync_raises_blocks_clear_zero_calls(self):
        wr, sr, tx, bm, h = make_env()
        h.sync_exception = RuntimeError("CUDA error: device-side assert triggered")
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "REFUSED_CUDA_SYNC_FAILED")
        self.assertIn("device-side assert", res["error"])
        self.assertEqual(h.clear_api_call_count, 0)

    def test_03_cuda_unhealthy_state_blocks_clear(self):
        wr, sr, tx, bm, h = make_env()
        h.health_probe = lambda dev: {"healthy": False, "state": "POISONED", "reason": "sticky_cuda_error"}
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "REFUSED_CUDA_UNHEALTHY")
        self.assertEqual(h.clear_api_call_count, 0)

    def test_04_cuda_health_probe_missing_blocks_clear(self):
        wr, sr, tx, bm, h = make_env()
        h.health_probe = None
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "REFUSED_CUDA_HEALTH_UNKNOWN")
        self.assertEqual(h.clear_api_call_count, 0)

    def test_05_cuda_health_probe_raises_blocks_clear(self):
        wr, sr, tx, bm, h = make_env()
        def _bad_health(dev):
            raise RuntimeError("cuda_context_lost")
        h.health_probe = _bad_health
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "REFUSED_CUDA_UNHEALTHY")
        self.assertEqual(h.clear_api_call_count, 0)

    def test_06_managed_stream_sync_failure_blocks_clear(self):
        wr, sr, tx, bm, h = make_env()
        def _stream_sync_boom():
            raise RuntimeError("stream_sync_illegal_access")
        sr.register_stream("s_bad", object(), device_str="cuda:0", is_capturing_fn=lambda: False, synchronize_fn=_stream_sync_boom)
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "REFUSED_MANAGED_STREAM_SYNC_FAILED")
        self.assertEqual(h.clear_api_call_count, 0)


if __name__ == "__main__":
    unittest.main()
