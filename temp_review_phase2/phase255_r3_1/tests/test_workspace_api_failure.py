"""Unit tests for Workspace API unavailability, runtime failure, and separation from empty_cache."""

import sys
import unittest
from pathlib import Path

R3_1_ROOT = Path(__file__).resolve().parents[1]
if str(R3_1_ROOT) not in sys.path:
    sys.path.insert(0, str(R3_1_ROOT))

from diagnostics.fault_injection_tests import make_env
from diagnostics.workspace_clear_adapter import safe_clear_cublas_workspaces_v2


class TestWorkspaceApiFailure(unittest.TestCase):
    def test_01_api_absent_blocked_and_never_calls_empty_cache(self):
        wr, sr, tx, bm, h = make_env()
        h.api_present = False
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(
            boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend(), run_empty_cache=True
        )
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "BLOCKED_CUBLAS_WORKSPACE_CLEAR_API_UNAVAILABLE")
        self.assertEqual(h.clear_api_call_count, 0)
        self.assertEqual(h.empty_cache_call_count, 0)

    def test_02_api_not_callable_blocked(self):
        wr, sr, tx, bm, h = make_env()
        h.api_callable = False
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "BLOCKED_CUBLAS_WORKSPACE_CLEAR_API_UNAVAILABLE")
        self.assertEqual(h.clear_api_call_count, 0)

    def test_03_api_raises_records_failure_without_faking_success(self):
        wr, sr, tx, bm, h = make_env()
        h.api_exception = RuntimeError("internal_cublas_clear_failure")
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(
            boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend(), run_empty_cache=True
        )
        self.assertTrue(res["executed"])
        self.assertFalse(res["succeeded"])
        self.assertFalse(res["real_workspace_released"])
        self.assertEqual(res["status"], "FAIL_WORKSPACE_CLEAR")
        self.assertIn("internal_cublas_clear_failure", res["error"])
        self.assertEqual(h.empty_cache_call_count, 0)

    def test_04_workspace_clear_separated_from_empty_cache(self):
        wr, sr, tx, bm, h = make_env(initial_allocated=18743296, initial_reserved=44040192)
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(
            boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend(), run_empty_cache=False
        )
        self.assertTrue(res["succeeded"])
        self.assertTrue(res["real_workspace_released"])
        self.assertEqual(h.clear_api_call_count, 1)
        self.assertEqual(h.empty_cache_call_count, 0)
        self.assertEqual(res["workspace_clear_result"]["stats_after_clear_before_empty_cache"]["allocated_bytes"], 0)
        self.assertEqual(res["workspace_clear_result"]["stats_after_clear_before_empty_cache"]["reserved_bytes"], 44040192)
        self.assertIsNone(res["empty_cache_result"])

    def test_05_noop_clear_not_reported_as_real_release(self):
        wr, sr, tx, bm, h = make_env(initial_allocated=0, initial_reserved=0)
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertTrue(res["succeeded"])
        self.assertFalse(res["real_workspace_released"])
        self.assertTrue(res["workspace_clear_result"]["was_noop"])
        self.assertEqual(res["status"], "PASS_NOOP_ALREADY_EMPTY")


if __name__ == "__main__":
    unittest.main()
