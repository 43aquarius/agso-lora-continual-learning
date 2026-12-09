"""Phase 2.5.5-R3.1.2 self-contained lock-order & deadlock verification tests."""
from __future__ import annotations

import threading
import time
import unittest

from diagnostics.cleanup_state_machine import (
    CleanupState,
    LockOrderViolationError,
    OrderedRLock,
)
from diagnostics.workspace_clear_adapter import (
    make_v3_env,
    safe_clear_cublas_workspaces_v3,
)
from tests._helpers import (
    assert_all_gates_unblocked,
    assert_all_locks_released,
    assert_all_threads_exited,
)


class TestLockOrderAndDeadlockR312(unittest.TestCase):
    """Verify strict 2-level lock hierarchy (Level 1 -> Level 2 leaves) and deadlock freedom on R3.1.2."""

    def test_01_lock_hierarchy_levels_and_reverse_rejection(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        wr = env["worker_registry"]
        sr = env["stream_registry"]
        tx = env["tx_coordinator"]

        self.assertEqual(bm._coord_lock.level, 1)
        self.assertEqual(wr._lock.level, 2)
        self.assertEqual(sr._lock.level, 2)
        self.assertEqual(tx._lock.level, 2)
        self.assertEqual(bm.state_machine._lock.level, 2)
        self.assertIs(bm.state_machine._owner_lock, bm._coord_lock)

        # Valid descending order: Level 1 -> each Level 2 leaf independently
        with bm._coord_lock.hold(timeout=1.0):
            self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
            for leaf in (wr._lock, sr._lock, tx._lock):
                with leaf.hold(timeout=1.0):
                    self.assertTrue(leaf.is_held_by_current_thread())

        # Reverse order: Level 2 -> Level 1 must raise LockOrderViolationError
        for leaf in (wr._lock, sr._lock, tx._lock, bm.state_machine._lock):
            with leaf.hold(timeout=1.0):
                with self.assertRaises(LockOrderViolationError):
                    bm._coord_lock.acquire()

        # Peer-level nesting (Level 2 -> different Level 2) must also be rejected
        with wr._lock.hold(timeout=1.0):
            with self.assertRaises(LockOrderViolationError):
                sr._lock.acquire()
            with self.assertRaises(LockOrderViolationError):
                _ = bm.state_machine.state

        assert_all_locks_released(bm)

    def test_02_concurrent_worker_start_and_cleanup_no_deadlock(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        wr = env["worker_registry"]
        errors: list[str] = []
        stop = threading.Event()

        def worker_loop() -> None:
            idx = 0
            while not stop.is_set() and idx < 60:
                idx += 1
                try:
                    wid, _ = wr.start_managed_worker(
                        target=lambda: time.sleep(0.0002),
                        name=f"dl-w-{idx}",
                    )
                    wr.join_worker(wid, timeout=1.0)
                except RuntimeError:
                    time.sleep(0.0002)
                except Exception as exc:  # pragma: no cover
                    errors.append(f"worker_loop: {type(exc).__name__}: {exc}")

        def clear_loop() -> None:
            for _ in range(30):
                try:
                    tok, _ = bm.acquire_authorization("cuda:0")
                    if tok is not None:
                        safe_clear_cublas_workspaces_v3(
                            boundary_manager=bm,
                            token=tok,
                            device_str="cuda:0",
                            backend=env["backend"],
                            lock_timeout=0.05,
                        )
                except Exception as exc:  # pragma: no cover
                    errors.append(f"clear_loop: {type(exc).__name__}: {exc}")

        t1 = threading.Thread(target=worker_loop)
        t2 = threading.Thread(target=clear_loop)
        t1.start()
        t2.start()
        t2.join(timeout=10.0)
        stop.set()
        assert_all_threads_exited([t1, t2], timeout=10.0)
        self.assertEqual(errors, [])
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)

    def test_03_concurrent_stream_registration_and_cleanup_no_deadlock(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sr = env["stream_registry"]
        errors: list[str] = []
        stop = threading.Event()

        def stream_loop() -> None:
            idx = 0
            while not stop.is_set() and idx < 80:
                idx += 1
                name = f"dl-s-{idx}"
                try:
                    sr.register_stream(name, stream_obj=object())
                    sr.unregister_stream(name)
                except RuntimeError:
                    time.sleep(0.0001)
                except Exception as exc:  # pragma: no cover
                    errors.append(f"stream_loop: {type(exc).__name__}: {exc}")

        def clear_loop() -> None:
            for _ in range(30):
                try:
                    tok, _ = bm.acquire_authorization("cuda:0")
                    if tok is not None:
                        safe_clear_cublas_workspaces_v3(
                            boundary_manager=bm,
                            token=tok,
                            device_str="cuda:0",
                            backend=env["backend"],
                            lock_timeout=0.05,
                        )
                except Exception as exc:  # pragma: no cover
                    errors.append(f"clear_loop: {type(exc).__name__}: {exc}")

        t1 = threading.Thread(target=stream_loop)
        t2 = threading.Thread(target=clear_loop)
        t1.start()
        t2.start()
        t2.join(timeout=10.0)
        stop.set()
        assert_all_threads_exited([t1, t2], timeout=10.0)
        self.assertEqual(errors, [])
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)

    def test_04_concurrent_transaction_start_and_cleanup_no_deadlock(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tx = env["tx_coordinator"]
        errors: list[str] = []
        stop = threading.Event()

        def tx_loop() -> None:
            idx = 0
            while not stop.is_set() and idx < 80:
                idx += 1
                try:
                    tx_id = tx.begin_transaction()
                    try:
                        time.sleep(0.0001)
                    finally:
                        tx.end_transaction(tx_id)
                except RuntimeError:
                    time.sleep(0.0001)
                except Exception as exc:  # pragma: no cover
                    errors.append(f"tx_loop: {type(exc).__name__}: {exc}")

        def clear_loop() -> None:
            for _ in range(30):
                try:
                    tok, _ = bm.acquire_authorization("cuda:0")
                    if tok is not None:
                        safe_clear_cublas_workspaces_v3(
                            boundary_manager=bm,
                            token=tok,
                            device_str="cuda:0",
                            backend=env["backend"],
                            lock_timeout=0.05,
                        )
                except Exception as exc:  # pragma: no cover
                    errors.append(f"clear_loop: {type(exc).__name__}: {exc}")

        t1 = threading.Thread(target=tx_loop)
        t2 = threading.Thread(target=clear_loop)
        t1.start()
        t2.start()
        t2.join(timeout=10.0)
        stop.set()
        assert_all_threads_exited([t1, t2], timeout=10.0)
        self.assertEqual(errors, [])
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)

    def test_05_ordered_rlock_release_without_ownership_fails_safely(self) -> None:
        lock = OrderedRLock(name="test_lock", level=1)
        with self.assertRaises(RuntimeError):
            lock.release()
        self.assertTrue(lock.acquire(timeout=0.1))
        lock.release()


if __name__ == "__main__":
    unittest.main()
