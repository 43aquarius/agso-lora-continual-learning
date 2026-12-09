"""Tests for multi-axis concurrent state mutations (tx + worker + stream + revoke + clear)."""

from __future__ import annotations

import threading
import unittest

from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.worker_registry import WorkerAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from diagnostics.workspace_clear_authorization import TransactionAdmissionError
from tests._helpers import assert_all_locks_released, assert_all_threads_exited


class TestConcurrentStateMutation(unittest.TestCase):
    def test_all_mutations_simultaneous_with_clear_and_revoke(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tx = env["tx_coordinator"]
        wr = env["worker_registry"]
        sr = env["stream_registry"]
        harness = env["harness"]
        backend = env["backend"]

        errors = []
        executed_ok = []
        barrier = threading.Barrier(5)

        def _clear_actor() -> None:
            try:
                barrier.wait(timeout=3.0)
                for _ in range(40):
                    tok, _ = bm.acquire_authorization("cuda:0", lock_timeout=2.0)
                    if tok is not None:
                        r = safe_clear_cublas_workspaces_v3(
                            boundary_manager=bm,
                            token=tok,
                            device_str="cuda:0",
                            backend=backend,
                        )
                        if r["executed"]:
                            executed_ok.append(1)
            except BaseException as exc:
                errors.append(("clear", exc))

        def _tx_actor() -> None:
            try:
                barrier.wait(timeout=3.0)
                for _ in range(50):
                    try:
                        tid = tx.begin_transaction()
                        tx.end_transaction(tid)
                    except TransactionAdmissionError:
                        pass
            except BaseException as exc:
                errors.append(("tx", exc))

        def _worker_actor() -> None:
            try:
                barrier.wait(timeout=3.0)
                for i in range(30):
                    try:
                        wid, _ = wr.start_managed_worker(lambda: None, name=f"cmw_{i}")
                        wr.join_worker(wid, timeout=2.0)
                    except WorkerAdmissionError:
                        pass
            except BaseException as exc:
                errors.append(("worker", exc))

        def _stream_actor() -> None:
            try:
                barrier.wait(timeout=3.0)
                for i in range(50):
                    sid = f"cms_{i % 3}"
                    try:
                        sr.register_stream(sid, object(), device_str="cuda:0", is_capturing_fn=lambda: False)
                        sr.unregister_stream(sid)
                    except StreamAdmissionError:
                        pass
            except BaseException as exc:
                errors.append(("stream", exc))

        def _revoke_actor() -> None:
            try:
                barrier.wait(timeout=3.0)
                for _ in range(40):
                    bm.revoke_active_boundary("concurrent_revoker", lock_timeout=2.0)
            except BaseException as exc:
                errors.append(("revoke", exc))

        threads = [
            threading.Thread(target=_clear_actor, name="cm_clear"),
            threading.Thread(target=_tx_actor, name="cm_tx"),
            threading.Thread(target=_worker_actor, name="cm_worker"),
            threading.Thread(target=_stream_actor, name="cm_stream"),
            threading.Thread(target=_revoke_actor, name="cm_revoke"),
        ]
        for t in threads:
            t.start()
        assert_all_threads_exited(threads, timeout=20.0)
        self.assertEqual(errors, [])
        # Exact 1-to-1 invariant between reported clear_executed and actual harness.clear_api_call_count
        self.assertEqual(harness.clear_api_call_count, len(executed_ok))
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)


if __name__ == "__main__":
    unittest.main()
