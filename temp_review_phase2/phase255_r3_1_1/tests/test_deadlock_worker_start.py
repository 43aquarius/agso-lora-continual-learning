"""Deterministic deadlock tests: concurrent worker start/exit vs acquire_authorization."""

from __future__ import annotations

import threading
import unittest

from diagnostics.worker_registry import WorkerAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import assert_all_locks_released, assert_all_threads_exited


class TestDeadlockWorkerStart(unittest.TestCase):
    def test_concurrent_worker_start_and_acquire_authorization_no_deadlock(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        wr = env["worker_registry"]
        backend = env["backend"]

        errors = []
        stop_evt = threading.Event()
        barrier = threading.Barrier(4)

        def _auth_loop() -> None:
            try:
                barrier.wait(timeout=3.0)
                for _ in range(50):
                    tok, _ = bm.acquire_authorization("cuda:0", lock_timeout=2.0)
                    if tok is not None:
                        safe_clear_cublas_workspaces_v3(
                            boundary_manager=bm,
                            token=tok,
                            device_str="cuda:0",
                            backend=backend,
                        )
            except BaseException as exc:
                errors.append(exc)

        def _worker_loop(idx: int) -> None:
            try:
                barrier.wait(timeout=3.0)
                for i in range(50):
                    if stop_evt.is_set():
                        break
                    try:
                        wid, _ = wr.start_managed_worker(lambda: None, name=f"dw_{idx}_{i}")
                        wr.join_worker(wid, timeout=2.0)
                    except WorkerAdmissionError:
                        pass
            except BaseException as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=_auth_loop, name="auth_0"),
            threading.Thread(target=_auth_loop, name="auth_1"),
            threading.Thread(target=_worker_loop, args=(0,), name="worker_starter_0"),
            threading.Thread(target=_worker_loop, args=(1,), name="worker_starter_1"),
        ]
        for t in threads:
            t.start()
        assert_all_threads_exited(threads, timeout=15.0)
        self.assertEqual(errors, [])
        assert_all_locks_released(bm)


if __name__ == "__main__":
    unittest.main()
