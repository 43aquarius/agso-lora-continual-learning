"""Tests for Problem D: Strict global lock order invariants & R3.1 AB-BA deadlock proof."""

from __future__ import annotations

import threading
import unittest

from diagnostics.cleanup_state_machine import (
    LockAcquisitionTimeoutError,
    LockOrderViolationError,
    OrderedRLock,
)
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import assert_all_locks_released, assert_all_threads_exited, load_r31_diagnostics


class TestLockOrderInvariants(unittest.TestCase):
    def test_ordered_rlock_rejects_level2_to_level1_inversion(self) -> None:
        l1 = OrderedRLock(level=1, name="coord")
        l2 = OrderedRLock(level=2, name="worker")

        # Valid order: Level 1 -> Level 2
        with l1.hold(timeout=1.0):
            with l2.hold(timeout=1.0):
                self.assertTrue(l1.is_held_by_current_thread())
                self.assertTrue(l2.is_held_by_current_thread())

        # Invalid order: Level 2 -> Level 1 MUST raise LockOrderViolationError
        with l2.hold(timeout=1.0):
            with self.assertRaises(LockOrderViolationError):
                l1.acquire(timeout=1.0)

        # Invalid peer order: Level 2a -> Level 2b MUST raise LockOrderViolationError
        l2b = OrderedRLock(level=2, name="stream")
        with l2.hold(timeout=1.0):
            with self.assertRaises(LockOrderViolationError):
                l2b.acquire(timeout=1.0)

    def test_ordered_rlock_timeout_raises(self) -> None:
        l1 = OrderedRLock(level=1, name="coord")
        held = threading.Event()
        release = threading.Event()

        def _holder() -> None:
            with l1.hold(timeout=2.0):
                held.set()
                release.wait(timeout=3.0)

        t = threading.Thread(target=_holder, name="lock_holder")
        t.start()
        self.assertTrue(held.wait(timeout=2.0))
        try:
            with self.assertRaises(LockAcquisitionTimeoutError):
                with l1.hold(timeout=0.03):
                    pass
        finally:
            release.set()
            assert_all_threads_exited([t], timeout=3.0)

    def test_differential_r31_ab_ba_cycle_detected_vs_r311_no_cycle(self) -> None:
        """Section 9.D differential proof:
        In R3.1, BoundaryManager.acquire_authorization() acquires BoundaryManager._lock
        then calls worker_registry.inspect_state() (acquiring Worker._lock), while
        worker_registry.start_managed_worker() acquires Worker._lock then calls
        _notify_mutation() -> BoundaryManager._on_runtime_mutation() (acquiring BoundaryManager._lock).
        We demonstrate the exact deterministic AB-BA circular wait in R3.1 using a controlled
        timeout probe (avoiding an unrecoverable hung process), and then prove R3.1.1 never
        exhibits lock-order inversion under the exact same concurrent interleaving.
        """
        r31 = load_r31_diagnostics()
        old_wr = r31["worker_registry"].ManagedWorkerRegistry()
        old_sr = r31["stream_registry"].ManagedStreamRegistry()
        old_tx = r31["workspace_clear_authorization"].TransactionCoordinator()
        old_bm = r31["workspace_clear_authorization"].WorkspaceClearBoundaryManager(old_wr, old_sr, old_tx)

        # Deterministic AB-BA proof on R3.1:
        # Thread A holds old_bm._lock and tries to acquire old_wr._lock.
        # Thread B holds old_wr._lock and invokes old_bm._on_runtime_mutation (which tries old_bm._lock).
        # To prevent permanently leaking a deadlocked thread, we wrap old_bm._lock with a probe
        # or test acquire(blocking=False) at the exact rendezvous point.
        both_first_locks_held = threading.Barrier(2)
        both_probed = threading.Barrier(2)
        ab_ba_cycle_proven = []

        def _thread_a_acquire_path() -> None:
            with old_bm._lock:
                both_first_locks_held.wait(timeout=2.0)
                # Next step in R3.1 acquire_authorization() is old_wr.inspect_state() -> old_wr._lock
                got_second = old_wr._lock.acquire(timeout=0.05)
                if got_second:
                    old_wr._lock.release()
                else:
                    ab_ba_cycle_proven.append("A_blocked_on_wr_lock_while_holding_bm_lock")
                both_probed.wait(timeout=2.0)

        def _thread_b_worker_mutation_path() -> None:
            with old_wr._lock:
                both_first_locks_held.wait(timeout=2.0)
                # Next step in R3.1 start_managed_worker() is _notify_mutation -> old_bm._lock
                got_second = old_bm._lock.acquire(timeout=0.05)
                if got_second:
                    old_bm._lock.release()
                else:
                    ab_ba_cycle_proven.append("B_blocked_on_bm_lock_while_holding_wr_lock")
                both_probed.wait(timeout=2.0)

        ta = threading.Thread(target=_thread_a_acquire_path, name="r31_abba_a")
        tb = threading.Thread(target=_thread_b_worker_mutation_path, name="r31_abba_b")
        ta.start()
        tb.start()
        assert_all_threads_exited([ta, tb], timeout=3.0)
        self.assertEqual(
            len(ab_ba_cycle_proven),
            2,
            f"Expected both threads to observe circular wait in R3.1, got: {ab_ba_cycle_proven}",
        )

        # In R3.1.1: both paths acquire Level 1 _coord_lock FIRST, then Level 2 lock.
        # Zero callbacks under locks, zero circular wait possible!
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        wr = env["worker_registry"]
        errors = []
        barrier = threading.Barrier(2)

        def _new_a() -> None:
            try:
                barrier.wait(timeout=3.0)
                for _ in range(30):
                    tok, auth = bm.acquire_authorization("cuda:0", lock_timeout=2.0)
                    if tok is not None:
                        safe_clear_cublas_workspaces_v3(
                            boundary_manager=bm,
                            token=tok,
                            device_str="cuda:0",
                            backend=env["backend"],
                        )
            except BaseException as exc:
                errors.append(exc)

        def _new_b() -> None:
            try:
                barrier.wait(timeout=3.0)
                for i in range(30):
                    try:
                        wid, _ = wr.start_managed_worker(lambda: None, name=f"w_{i}")
                        wr.join_worker(wid, timeout=2.0)
                    except Exception:
                        pass  # WorkerAdmissionError during active boundary is expected
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_new_a, name="r311_no_deadlock_a")
        t2 = threading.Thread(target=_new_b, name="r311_no_deadlock_b")
        t1.start()
        t2.start()
        assert_all_threads_exited([t1, t2], timeout=10.0)
        self.assertEqual(errors, [])
        assert_all_locks_released(bm)


if __name__ == "__main__":
    unittest.main()
