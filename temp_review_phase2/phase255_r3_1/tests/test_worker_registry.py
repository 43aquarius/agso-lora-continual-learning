"""Unit tests for ManagedWorkerRegistry admission control, races, and inconsistent/unknown states."""

import sys
import threading
import unittest
from pathlib import Path

R3_1_ROOT = Path(__file__).resolve().parents[1]
if str(R3_1_ROOT) not in sys.path:
    sys.path.insert(0, str(R3_1_ROOT))

from diagnostics.fault_injection_tests import make_env
from diagnostics.worker_registry import WorkerAdmissionError
from diagnostics.workspace_clear_adapter import safe_clear_cublas_workspaces_v2


class TestWorkerRegistry(unittest.TestCase):
    def test_01_worker_alive_before_authorization_blocks_boundary(self):
        wr, sr, tx, bm, h = make_env()
        evt = threading.Event()
        wid, _ = wr.start_managed_worker(lambda: evt.wait(timeout=2.0), name="pre_auth_worker")
        try:
            tok, info = bm.acquire_authorization("cuda:0")
            self.assertIsNone(tok)
            self.assertFalse(info["granted"])
            self.assertIn("WORKER_STILL_RUNNING", info["reason"])
            self.assertEqual(h.clear_api_call_count, 0)
        finally:
            evt.set()
            wr.join_worker(wid, timeout=2.0)

    def test_02_new_worker_blocked_during_active_clear_boundary(self):
        wr, sr, tx, bm, h = make_env()
        tok, info = bm.acquire_authorization("cuda:0")
        self.assertIsNotNone(tok)
        with self.assertRaises(WorkerAdmissionError):
            wr.start_managed_worker(lambda: None, name="blocked_during_boundary")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertTrue(res["succeeded"])
        self.assertEqual(h.clear_api_call_count, 1)

    def test_03_worker_exited_without_explicit_join_still_blocked(self):
        wr, sr, tx, bm, h = make_env()
        done = threading.Event()
        wid, t = wr.start_managed_worker(lambda: done.set(), name="unjoined_worker")
        done.wait(timeout=2.0)
        t.join(timeout=2.0)  # Joined directly on Thread, NOT via registry.join_worker
        tok, info = bm.acquire_authorization("cuda:0")
        self.assertIsNone(tok)
        self.assertIn("WORKER_NOT_JOINED", info["reason"])
        self.assertEqual(h.clear_api_call_count, 0)

    def test_04_inconsistent_registry_blocks_clear(self):
        wr, sr, tx, bm, h = make_env()
        tok, _ = bm.acquire_authorization("cuda:0")
        wr.inject_inconsistent_state("ghost_w1")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "REFUSED_WORKER_REGISTRY_INCONSISTENT")
        self.assertEqual(h.clear_api_call_count, 0)

    def test_05_unknown_worker_state_blocks_clear(self):
        wr, sr, tx, bm, h = make_env()
        tok, _ = bm.acquire_authorization("cuda:0")
        wr.inject_unknown_state(True)
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "REFUSED_WORKER_STATE_UNKNOWN")
        self.assertEqual(h.clear_api_call_count, 0)

    def test_06_worker_unregisters_in_finally_on_exception(self):
        wr, sr, tx, bm, h = make_env()
        def _boom():
            raise RuntimeError("boom_inside_worker")
        wid, _ = wr.start_managed_worker(_boom, name="crashing_worker")
        jr = wr.join_worker(wid, timeout=2.0)
        self.assertEqual(jr.status_code, "WORKER_EXITED_WITH_ERROR")
        st = wr.inspect_state()
        self.assertEqual(len(st["alive_workers"]), 0)
        self.assertEqual(len(st["errored_workers"]), 1)


if __name__ == "__main__":
    unittest.main()
