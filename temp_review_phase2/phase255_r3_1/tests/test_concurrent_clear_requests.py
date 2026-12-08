"""Unit tests for concurrent clear requests verifying mutual exclusion (no overlapping clears)."""

import sys
import threading
import unittest
from pathlib import Path

R3_1_ROOT = Path(__file__).resolve().parents[1]
if str(R3_1_ROOT) not in sys.path:
    sys.path.insert(0, str(R3_1_ROOT))

from diagnostics.fault_injection_tests import make_env
from diagnostics.workspace_clear_adapter import safe_clear_cublas_workspaces_v2


class TestConcurrentClearRequests(unittest.TestCase):
    def test_01_concurrent_threads_never_overlap_clear_execution(self):
        wr, sr, tx, bm, h = make_env()
        h.clear_sleep_sec = 0.04
        be = h.build_backend()
        n_threads = 8
        barrier = threading.Barrier(n_threads)
        outcomes = []
        lock = threading.Lock()

        def _req():
            barrier.wait()
            tok, info = bm.acquire_authorization("cuda:0")
            if tok is None:
                with lock:
                    outcomes.append(("rejected", info["reason"]))
                return
            r = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=be)
            with lock:
                outcomes.append(("executed", r["status"]))

        threads = [threading.Thread(target=_req) for _ in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        executed = [x for x in outcomes if x[0] == "executed"]
        rejected = [x for x in outcomes if x[0] == "rejected"]
        self.assertEqual(len(outcomes), n_threads)
        self.assertGreaterEqual(len(executed), 1)
        self.assertGreaterEqual(len(rejected), 1)
        self.assertEqual(h.max_observed_clear_concurrency, 1)
        self.assertEqual(h.clear_api_call_count, len(executed))


if __name__ == "__main__":
    unittest.main()
