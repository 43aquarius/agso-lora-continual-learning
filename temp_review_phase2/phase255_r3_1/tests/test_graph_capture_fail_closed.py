"""Unit tests for strict three-state Fail-Closed CUDA Graph Capture detection (Section 3.2 & 7)."""

import sys
import unittest
from pathlib import Path

R3_1_ROOT = Path(__file__).resolve().parents[1]
if str(R3_1_ROOT) not in sys.path:
    sys.path.insert(0, str(R3_1_ROOT))

from diagnostics.fault_injection_tests import make_env
from diagnostics.stream_registry import GraphCaptureState
from diagnostics.workspace_clear_adapter import safe_clear_cublas_workspaces_v2


class TestGraphCaptureFailClosed(unittest.TestCase):
    def test_01_not_capturing_allows_clear(self):
        wr, sr, tx, bm, h = make_env()
        h.graph_capture_probe = lambda: False
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertTrue(res["succeeded"])
        self.assertEqual(h.clear_api_call_count, 1)

    def test_02_capturing_true_refuses_and_zero_calls(self):
        wr, sr, tx, bm, h = make_env()
        h.graph_capture_probe = lambda: True
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "REFUSED_GRAPH_CAPTURE_CAPTURING")
        self.assertEqual(h.clear_api_call_count, 0)

    def test_03_probe_missing_refuses_unknown_and_zero_calls(self):
        wr, sr, tx, bm, h = make_env()
        h.graph_capture_probe = None
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "REFUSED_GRAPH_CAPTURE_UNKNOWN")
        self.assertEqual(h.clear_api_call_count, 0)

    def test_04_probe_raises_exception_fail_closed_zero_calls(self):
        wr, sr, tx, bm, h = make_env()
        def _raise():
            raise RuntimeError("cudaStreamIsCapturing failed")
        h.graph_capture_probe = _raise
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "REFUSED_GRAPH_CAPTURE_UNKNOWN")
        self.assertEqual(h.clear_api_call_count, 0)

    def test_05_probe_invalid_return_types_fail_closed(self):
        for bad_val in (None, 0, 1, "False", [], {}):
            wr, sr, tx, bm, h = make_env()
            h.graph_capture_probe = lambda v=bad_val: v
            tok, _ = bm.acquire_authorization("cuda:0")
            res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
            self.assertFalse(res["executed"], f"bad_val={bad_val!r}")
            self.assertEqual(res["status"], "REFUSED_GRAPH_CAPTURE_UNKNOWN")
            self.assertEqual(h.clear_api_call_count, 0)

    def test_06_multi_stream_any_capturing_refuses(self):
        wr, sr, tx, bm, h = make_env()
        sr.register_stream("s_ok", object(), device_str="cuda:0", is_capturing_fn=lambda: False, synchronize_fn=lambda: None)
        sr.register_stream("s_cap", object(), device_str="cuda:0", is_capturing_fn=lambda: True, synchronize_fn=lambda: None)
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "REFUSED_GRAPH_CAPTURE_CAPTURING")
        self.assertEqual(h.clear_api_call_count, 0)

    def test_07_multi_stream_any_unknown_refuses(self):
        wr, sr, tx, bm, h = make_env()
        sr.register_stream("s_ok", object(), device_str="cuda:0", is_capturing_fn=lambda: False, synchronize_fn=lambda: None)
        sr.register_stream("s_unk", object(), device_str="cuda:0", is_capturing_fn=None, synchronize_fn=lambda: None)
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "REFUSED_GRAPH_CAPTURE_UNKNOWN")
        self.assertEqual(h.clear_api_call_count, 0)

    def test_08_untrusted_stream_registry_refuses(self):
        wr, sr, tx, bm, h = make_env()
        sr.set_registry_trusted(False, "corrupted_stream_table")
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "REFUSED_GRAPH_CAPTURE_UNKNOWN")
        self.assertEqual(h.clear_api_call_count, 0)

    def test_09_unmanaged_external_streams_possible_refuses(self):
        wr, sr, tx, bm, h = make_env()
        sr.set_unmanaged_external_streams_possible(True)
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "REFUSED_GRAPH_CAPTURE_UNKNOWN")
        self.assertEqual(h.clear_api_call_count, 0)


if __name__ == "__main__":
    unittest.main()
