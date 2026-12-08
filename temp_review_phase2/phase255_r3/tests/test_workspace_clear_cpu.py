"""Section 4 CPU preflight unit tests for Phase 2.5.5-R3 workspace clear adapter.

Covers all 9 mandatory CPU tests before touching Kaggle GPU:
  1. API capability detection
  2. Fail-closed stop when API is absent
  3. Exception recording when clear API raises
  4. Idempotency on repeated clear calls
  5. Pre/post allocator statistics schema validation
  6. Rejection when concurrent worker threads or active transaction are present
  7. Safe stop when sticky CUDA error flag is set (or CUDA graph capture active)
  8. Unchanged original 8.0 MiB acceptance calculation
  9. Fail-closed: workspace clear failure never fakes P5 PASS
"""

import sys
import unittest
from pathlib import Path

R3_ROOT = Path(__file__).resolve().parents[1]
if str(R3_ROOT) not in sys.path:
    sys.path.insert(0, str(R3_ROOT))

from diagnostics.workspace_clear_adapter import (
    CLEANUP_DELTA_THRESHOLD_MIB,
    evaluate_original_8mib_acceptance,
    inspect_cublas_workspace_clear_capability,
    safe_clear_cublas_workspaces,
)
from diagnostics.workspace_snapshot_audit import parse_workspace_snapshot


class TestWorkspaceClearCPU(unittest.TestCase):
    def test_01_capability_detection(self):
        cap = inspect_cublas_workspace_clear_capability()
        self.assertIn("torch_version", cap)
        self.assertIn("api_exists", cap)
        self.assertIn("api_callable", cap)
        self.assertTrue(cap["is_private_internal_api"])

    def test_02_api_unavailable_fail_closed(self):
        # On CPU-only build, _cuda_clearCublasWorkspaces is absent
        cap = inspect_cublas_workspace_clear_capability()
        if not cap["api_exists"]:
            res = safe_clear_cublas_workspaces(authorized_boundary=True, capture_snapshots=False)
            self.assertFalse(res["executed"])
            self.assertFalse(res["succeeded"])
            self.assertEqual(res["status"], "BLOCKED_CUBLAS_WORKSPACE_CLEAR_API_UNAVAILABLE")

    def test_03_api_exception_recorded(self):
        def _boom():
            raise RuntimeError("simulated_cublas_clear_error")

        res = safe_clear_cublas_workspaces(
            authorized_boundary=True, capture_snapshots=False, clear_fn_override=_boom
        )
        self.assertTrue(res["executed"])
        self.assertFalse(res["succeeded"])
        self.assertEqual(res["status"], "FAIL_WORKSPACE_CLEAR")
        self.assertIn("simulated_cublas_clear_error", res["error"])

    def test_04_idempotency_repeated_calls(self):
        calls = []

        def _ok():
            calls.append(1)

        r1 = safe_clear_cublas_workspaces(authorized_boundary=True, capture_snapshots=False, clear_fn_override=_ok)
        r2 = safe_clear_cublas_workspaces(authorized_boundary=True, capture_snapshots=False, clear_fn_override=_ok)
        self.assertTrue(r1["succeeded"] and r2["succeeded"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(r2["deltas"]["allocated_freed_total_bytes"], 0)

    def test_05_stats_schema_and_snapshot_classification(self):
        r = safe_clear_cublas_workspaces(authorized_boundary=True, capture_snapshots=False, clear_fn_override=lambda: None)
        for key in ("stats_before_clear", "stats_after_clear_before_empty_cache", "stats_after_empty_cache", "deltas"):
            self.assertIn(key, r)
        fake_snap = {
            "segments": [{
                "device": 0, "total_size": 44040192, "allocated_size": 18743296,
                "blocks": [
                    {"state": "active_allocated", "size": 9175040, "requested_size": 8519680, "frames": [{"filename": "", "line": 0, "name": "at::cuda::setWorkspaceForHandle"}]},
                    {"state": "active_allocated", "size": 8519680, "requested_size": 8519680, "frames": [{"filename": "", "line": 0, "name": "at::cuda::setWorkspaceForHandle"}, {"filename": "", "line": 0, "name": "at::cuda::getCUDABlasLtWorkspace"}]},
                    {"state": "active_allocated", "size": 1048576, "requested_size": 1048576, "frames": [{"filename": "", "line": 0, "name": "at::cuda::getCUDABlasLtWorkspace"}]},
                ],
            }]
        }
        p = parse_workspace_snapshot(fake_snap, device_index=0)
        self.assertTrue(p["has_cublas_workspace"] and p["has_cublaslt_workspace"])
        self.assertEqual(p["workspace_total_bytes"], 18743296)
        self.assertEqual(p["unexplained_bytes"], 0)

    def test_06_reject_concurrent_threads_or_active_tx_or_unauthorized(self):
        r_thr = safe_clear_cublas_workspaces(authorized_boundary=True, active_worker_threads=1, capture_snapshots=False, clear_fn_override=lambda: None)
        self.assertFalse(r_thr["executed"])
        self.assertIn("no_active_worker_threads", r_thr["failed_guards"])

        r_tx = safe_clear_cublas_workspaces(authorized_boundary=True, active_transaction=True, capture_snapshots=False, clear_fn_override=lambda: None)
        self.assertFalse(r_tx["executed"])
        self.assertIn("no_active_transaction", r_tx["failed_guards"])

        r_unauth = safe_clear_cublas_workspaces(authorized_boundary=False, capture_snapshots=False, clear_fn_override=lambda: None)
        self.assertFalse(r_unauth["executed"])
        self.assertIn("authorized_boundary", r_unauth["failed_guards"])

    def test_07_reject_sticky_cuda_error_or_graph_capture(self):
        r_sticky = safe_clear_cublas_workspaces(authorized_boundary=True, cuda_context_poisoned=True, capture_snapshots=False, clear_fn_override=lambda: None)
        self.assertFalse(r_sticky["executed"])
        self.assertIn("no_sticky_cuda_error", r_sticky["failed_guards"])

        r_graph = safe_clear_cublas_workspaces(authorized_boundary=True, force_graph_capture_flag=True, capture_snapshots=False, clear_fn_override=lambda: None)
        self.assertFalse(r_graph["executed"])
        self.assertIn("not_in_cuda_graph_capture", r_graph["failed_guards"])

    def test_08_original_8mib_threshold_unchanged(self):
        self.assertEqual(CLEANUP_DELTA_THRESHOLD_MIB, 8.0)
        ev_pass = evaluate_original_8mib_acceptance(0, 0)
        self.assertTrue(ev_pass["passed"])
        self.assertFalse(ev_pass["threshold_modified"])
        ev_fail = evaluate_original_8mib_acceptance(18743296, 0)
        self.assertFalse(ev_fail["passed"])
        self.assertEqual(ev_fail["cleanup_delta_mib"], 17.875)

    def test_09_clear_failure_never_fakes_p5_pass(self):
        ev = evaluate_original_8mib_acceptance(0, 0, workspace_clear_succeeded=False)
        self.assertFalse(ev["passed"])


if __name__ == "__main__":
    unittest.main()
