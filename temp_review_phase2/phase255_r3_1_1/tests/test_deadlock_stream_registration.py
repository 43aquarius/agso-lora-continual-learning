"""Deterministic deadlock tests: concurrent stream registration/mutation vs acquire_authorization."""

from __future__ import annotations

import threading
import unittest

from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import assert_all_locks_released, assert_all_threads_exited


class TestDeadlockStreamRegistration(unittest.TestCase):
    def test_concurrent_stream_registration_and_acquire_authorization_no_deadlock(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sr = env["stream_registry"]
        backend = env["backend"]

        errors = []
        barrier = threading.Barrier(4)

        def _auth_loop() -> None:
            try:
                barrier.wait(timeout=3.0)
                for _ in range(60):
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

        def _stream_loop(idx: int) -> None:
            try:
                barrier.wait(timeout=3.0)
                for i in range(60):
                    sid = f"ds_{idx}_{i % 4}"
                    try:
                        sr.register_stream(sid, object(), device_str="cuda:0", is_capturing_fn=lambda: False)
                        sr.update_stream_capture_probe(sid, lambda: False)
                        sr.unregister_stream(sid)
                    except StreamAdmissionError:
                        pass
            except BaseException as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=_auth_loop, name="sr_auth_0"),
            threading.Thread(target=_auth_loop, name="sr_auth_1"),
            threading.Thread(target=_stream_loop, args=(0,), name="sr_mut_0"),
            threading.Thread(target=_stream_loop, args=(1,), name="sr_mut_1"),
        ]
        for t in threads:
            t.start()
        assert_all_threads_exited(threads, timeout=15.0)
        self.assertEqual(errors, [])
        assert_all_locks_released(bm)


if __name__ == "__main__":
    unittest.main()
