"""Unit tests for worker thread join timeout, join exception, and worker error handling (Section 4 & 7)."""

import sys
import threading
import unittest
from pathlib import Path

R3_1_ROOT = Path(__file__).resolve().parents[1]
if str(R3_1_ROOT) not in sys.path:
    sys.path.insert(0, str(R3_1_ROOT))

from diagnostics.fault_injection_tests import make_env
from diagnostics.worker_registry import WorkerExitState
from diagnostics.workspace_clear_adapter import run_guarded_worker_and_clear


class TestWorkerJoinTimeout(unittest.TestCase):
    def test_01_worker_joins_cleanly_allows_clear(self):
        wr, sr, tx, bm, h = make_env()
        res = run_guarded_worker_and_clear(
            boundary_manager=bm,
            worker_target=lambda: None,
            join_timeout=2.0,
            device_str="cuda:0",
            backend=h.build_backend(),
        )
        self.assertTrue(res["passed"])
        self.assertEqual(res["worker_join_result"]["exit_state"], WorkerExitState.JOINED)
        self.assertEqual(h.clear_api_call_count, 1)

    def test_02_worker_timeout_marks_still_running_and_blocks_clear(self):
        wr, sr, tx, bm, h = make_env()
        release_evt = threading.Event()
        try:
            res = run_guarded_worker_and_clear(
                boundary_manager=bm,
                worker_target=lambda: release_evt.wait(timeout=3.0),
                join_timeout=0.05,
                device_str="cuda:0",
                backend=h.build_backend(),
            )
            self.assertFalse(res["passed"])
            self.assertFalse(res["clear_attempted"])
            self.assertEqual(res["status"], "WORKER_STILL_RUNNING")
            self.assertEqual(res["worker_join_result"]["exit_state"], WorkerExitState.ALIVE)
            self.assertTrue(res["worker_join_result"]["is_alive"])
            self.assertEqual(h.clear_api_call_count, 0)
        finally:
            release_evt.set()

    def test_03_worker_join_exception_blocks_clear(self):
        wr, sr, tx, bm, h = make_env()
        def _bad_join(thread_obj, timeout):
            raise RuntimeError("simulated_join_exception")

        res = run_guarded_worker_and_clear(
            boundary_manager=bm,
            worker_target=lambda: None,
            join_timeout=1.0,
            device_str="cuda:0",
            backend=h.build_backend(),
            join_fn_override=_bad_join,
        )
        self.assertFalse(res["passed"])
        self.assertFalse(res["clear_attempted"])
        self.assertEqual(res["status"], "WORKER_JOIN_FAILED")
        self.assertEqual(res["worker_join_result"]["exit_state"], WorkerExitState.JOIN_FAILED)
        self.assertEqual(h.clear_api_call_count, 0)

    def test_04_worker_raises_exception_blocks_clear(self):
        wr, sr, tx, bm, h = make_env()
        def _crash():
            raise ValueError("worker_cuda_op_failed")

        res = run_guarded_worker_and_clear(
            boundary_manager=bm,
            worker_target=_crash,
            join_timeout=2.0,
            device_str="cuda:0",
            backend=h.build_backend(),
        )
        self.assertFalse(res["passed"])
        self.assertFalse(res["clear_attempted"])
        self.assertEqual(res["status"], "FAIL_WORKER_EXCEPTION")
        self.assertIn("worker_cuda_op_failed", res["worker_join_result"]["worker_error"])
        self.assertEqual(h.clear_api_call_count, 0)


if __name__ == "__main__":
    unittest.main()
