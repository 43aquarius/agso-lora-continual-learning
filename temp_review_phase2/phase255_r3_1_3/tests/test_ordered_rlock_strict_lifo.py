"""Phase 2.5.5-R3.1.3 Section 4.3: Strict LIFO Release Tests A-F for OrderedRLock."""

from __future__ import annotations

import random
import threading
import unittest
from typing import List

from diagnostics.cleanup_state_machine import (
    LockOrderViolationError,
    LockReleaseOrderError,
    OrderedRLock,
    held_lock_stack_snapshot,
)
from tests._helpers import FIXED_SEED, assert_all_threads_exited


class _FaultyRLock:
    """Wrapper around threading.RLock to deterministically inject an error during underlying release()."""

    def __init__(self) -> None:
        self._inner = threading.RLock()
        self.fail_next_release = False

    def acquire(self, *args, **kwargs) -> bool:
        return self._inner.acquire(*args, **kwargs)

    def release(self) -> None:
        if self.fail_next_release:
            self.fail_next_release = False
            raise OSError("injected_underlying_rlock_release_failure")
        self._inner.release()


class TestOrderedRLockStrictLIFO(unittest.TestCase):
    """Verify OrderedRLock enforces strict LIFO release, recursion depth, cross-thread safety, and atomicity."""

    def test_a_standard_reverse_release_blocked_without_side_effects(self) -> None:
        """Test A: Acquire L1, acquire L2, attempt L1.release() -> LockReleaseOrderError; both remain held."""
        l1 = OrderedRLock(level=1, name="testA_L1")
        l2 = OrderedRLock(level=2, name="testA_L2")

        self.assertTrue(l1.acquire(timeout=1.0))
        self.assertTrue(l2.acquire(timeout=1.0))
        snap_before = held_lock_stack_snapshot()
        self.assertEqual(snap_before, [(1, "testA_L1", id(l1)), (2, "testA_L2", id(l2))])

        # Non-LIFO release MUST raise LockReleaseOrderError (subclass of LockOrderViolationError)
        with self.assertRaises(LockReleaseOrderError):
            l1.release()

        # Stack MUST be unchanged and BOTH locks MUST still be held (probe from another thread)
        self.assertEqual(held_lock_stack_snapshot(), snap_before)
        self.assertTrue(l1.is_held_by_current_thread())
        self.assertTrue(l2.is_held_by_current_thread())
        self.assertEqual(l1.recursion_depth_for_current_thread(), 1)
        self.assertEqual(l2.recursion_depth_for_current_thread(), 1)

        # Verify from a separate thread that underlying RLock of L1 was NOT released
        other_could_acquire = []

        def probe() -> None:
            ok1 = l1.acquire(timeout=0.02)
            if ok1:
                l1.release()
            ok2 = l2.acquire(timeout=0.02)
            if ok2:
                l2.release()
            other_could_acquire.append((ok1, ok2))

        tp = threading.Thread(target=probe, name="testA_probe")
        tp.start()
        assert_all_threads_exited([tp], timeout=5.0)
        self.assertEqual(other_could_acquire, [(False, False)])

        # Proper LIFO release succeeds cleanly
        l2.release()
        self.assertEqual(held_lock_stack_snapshot(), [(1, "testA_L1", id(l1))])
        l1.release()
        self.assertEqual(held_lock_stack_snapshot(), [])
        self.assertFalse(l1.is_held_by_current_thread())
        self.assertFalse(l2.is_held_by_current_thread())

    def test_b_recursive_reentrancy_and_recursion_depth(self) -> None:
        """Test B: Same thread acquires same lock twice; 1st release keeps depth=1, 2nd releases fully."""
        l1 = OrderedRLock(level=1, name="testB_L1")
        self.assertTrue(l1.acquire(timeout=1.0))
        self.assertTrue(l1.acquire(timeout=1.0))
        self.assertEqual(l1.recursion_depth_for_current_thread(), 2)
        self.assertEqual(held_lock_stack_snapshot(), [(1, "testB_L1", id(l1)), (1, "testB_L1", id(l1))])

        # 1st release: still held (depth 1)
        l1.release()
        self.assertTrue(l1.is_held_by_current_thread())
        self.assertEqual(l1.recursion_depth_for_current_thread(), 1)
        self.assertEqual(held_lock_stack_snapshot(), [(1, "testB_L1", id(l1))])

        # Other thread still cannot acquire
        probe_res = []
        t = threading.Thread(target=lambda: probe_res.append(l1.acquire(timeout=0.02)))
        t.start()
        assert_all_threads_exited([t], timeout=5.0)
        self.assertEqual(probe_res, [False])

        # 2nd (final) release: completely released
        l1.release()
        self.assertFalse(l1.is_held_by_current_thread())
        self.assertEqual(l1.recursion_depth_for_current_thread(), 0)
        self.assertEqual(held_lock_stack_snapshot(), [])

        # Other thread can now acquire cleanly
        probe_res2 = []

        def probe2() -> None:
            ok = l1.acquire(timeout=0.2)
            if ok:
                l1.release()
            probe_res2.append(ok)

        t2 = threading.Thread(target=probe2)
        t2.start()
        assert_all_threads_exited([t2], timeout=5.0)
        self.assertEqual(probe_res2, [True])

    def test_c_nested_recursion_blocks_non_top_release(self) -> None:
        """Test C: L1 -> L1 -> L2; releasing non-top L1 fails; then L2 -> L1 -> L1 succeeds."""
        l1 = OrderedRLock(level=1, name="testC_L1")
        l2 = OrderedRLock(level=2, name="testC_L2")

        l1.acquire()
        l1.acquire()
        l2.acquire()
        expected_stack = [(1, "testC_L1", id(l1)), (1, "testC_L1", id(l1)), (2, "testC_L2", id(l2))]
        self.assertEqual(held_lock_stack_snapshot(), expected_stack)

        # Attempt to release L1 while L2 is on top MUST fail
        with self.assertRaises(LockReleaseOrderError):
            l1.release()
        self.assertEqual(held_lock_stack_snapshot(), expected_stack)
        self.assertEqual(l1.recursion_depth_for_current_thread(), 2)
        self.assertEqual(l2.recursion_depth_for_current_thread(), 1)

        # Proper LIFO unwind: L2 -> L1 -> L1
        l2.release()
        self.assertEqual(l1.recursion_depth_for_current_thread(), 2)
        l1.release()
        self.assertEqual(l1.recursion_depth_for_current_thread(), 1)
        l1.release()
        self.assertEqual(l1.recursion_depth_for_current_thread(), 0)
        self.assertEqual(held_lock_stack_snapshot(), [])

    def test_d_cross_thread_erroneous_release_rejected(self) -> None:
        """Test D: Thread A holds lock; Thread B attempts release -> RuntimeError (not LockReleaseOrderError)."""
        l1 = OrderedRLock(level=1, name="testD_L1")
        a_held = threading.Event()
        b_done = threading.Event()
        b_exc: List[Exception] = []
        a_ok: List[bool] = []

        def thread_a() -> None:
            l1.acquire()
            a_held.set()
            self.assertTrue(b_done.wait(timeout=5.0))
            self.assertTrue(l1.is_held_by_current_thread())
            l1.release()
            a_ok.append(not l1.is_held_by_current_thread())

        def thread_b() -> None:
            self.assertTrue(a_held.wait(timeout=5.0))
            try:
                l1.release()
            except Exception as exc:
                b_exc.append(exc)
            finally:
                b_done.set()

        ta = threading.Thread(target=thread_a, name="testD_A")
        tb = threading.Thread(target=thread_b, name="testD_B")
        ta.start()
        tb.start()
        assert_all_threads_exited([ta, tb], timeout=5.0)

        self.assertEqual(len(b_exc), 1)
        self.assertIsInstance(b_exc[0], RuntimeError)
        self.assertNotIsInstance(b_exc[0], LockReleaseOrderError)
        self.assertEqual(a_ok, [True])

    def test_e_exception_atomicity_on_underlying_release_failure(self) -> None:
        """Test E: Underlying RLock.release() failure leaves thread lock stack untouched; retry succeeds."""
        l1 = OrderedRLock(level=1, name="testE_L1")
        faulty = _FaultyRLock()
        # Controlled test-only injection via object.__setattr__ (normal setattr is blocked)
        with self.assertRaises(AttributeError):
            l1._lock = faulty  # type: ignore[misc]
        object.__setattr__(l1, "_lock", faulty)

        self.assertTrue(l1.acquire(timeout=1.0))
        snap = held_lock_stack_snapshot()
        self.assertEqual(snap, [(1, "testE_L1", id(l1))])

        faulty.fail_next_release = True
        with self.assertRaises(OSError):
            l1.release()

        # Stack MUST remain identical to before failed release, and lock still held
        self.assertEqual(held_lock_stack_snapshot(), snap)
        self.assertTrue(l1.is_held_by_current_thread())

        # Subsequent normal release succeeds cleanly
        l1.release()
        self.assertEqual(held_lock_stack_snapshot(), [])
        self.assertFalse(l1.is_held_by_current_thread())

    def test_f_multi_level_lock_stress_deterministic(self) -> None:
        """Test F: 8 threads x 250 ops with valid acquire/release, recursion, and intentional non-LIFO."""
        l1 = OrderedRLock(level=1, name="stress_L1")
        l2 = OrderedRLock(level=2, name="stress_L2")
        l3 = OrderedRLock(level=3, name="stress_L3")

        num_threads = 8
        ops_per_thread = 250
        barrier = threading.Barrier(num_threads)
        errors: List[str] = []
        stats_lock = threading.Lock()
        stats = {"valid_cycles": 0, "lifo_violations_blocked": 0, "order_violations_blocked": 0}

        def worker(tid: int) -> None:
            rng = random.Random(FIXED_SEED + tid)
            barrier.wait(timeout=5.0)
            local_valid = 0
            local_lifo = 0
            local_order = 0
            try:
                for _ in range(ops_per_thread):
                    mode = rng.randrange(4)
                    if mode == 0:
                        # Valid L1 -> L2 -> L3 LIFO unwind
                        with l1.hold(timeout=5.0):
                            with l2.hold(timeout=5.0):
                                with l3.hold(timeout=5.0):
                                    local_valid += 1
                    elif mode == 1:
                        # Recursive L1 -> L1 -> L2 + intentional non-LIFO L1.release()
                        l1.acquire(timeout=5.0)
                        try:
                            l1.acquire(timeout=5.0)
                            try:
                                l2.acquire(timeout=5.0)
                                try:
                                    try:
                                        l1.release()
                                        errors.append(f"T{tid}: non-LIFO L1.release() unexpectedly succeeded!")
                                    except LockReleaseOrderError:
                                        local_lifo += 1
                                finally:
                                    l2.release()
                            finally:
                                l1.release()
                        finally:
                            l1.release()
                        local_valid += 1
                    elif mode == 2:
                        # Intentional acquire-order violation L2 -> L1
                        with l2.hold(timeout=5.0):
                            try:
                                l1.acquire(timeout=0.1)
                                l1.release()
                                errors.append(f"T{tid}: reverse acquire L2->L1 unexpectedly succeeded!")
                            except LockOrderViolationError:
                                local_order += 1
                    else:
                        # L1 -> L3 + intentional non-LIFO L1.release()
                        l1.acquire(timeout=5.0)
                        try:
                            l3.acquire(timeout=5.0)
                            try:
                                try:
                                    l1.release()
                                    errors.append(f"T{tid}: non-LIFO L1.release() under L3 succeeded!")
                                except LockReleaseOrderError:
                                    local_lifo += 1
                            finally:
                                l3.release()
                        finally:
                            l1.release()
                        local_valid += 1

                if held_lock_stack_snapshot():
                    errors.append(f"T{tid}: non-empty lock stack residue {held_lock_stack_snapshot()}")
            except Exception as exc:
                errors.append(f"T{tid}: unexpected {type(exc).__name__}: {exc}")
            finally:
                with stats_lock:
                    stats["valid_cycles"] += local_valid
                    stats["lifo_violations_blocked"] += local_lifo
                    stats["order_violations_blocked"] += local_order

        threads = [threading.Thread(target=worker, args=(i,), name=f"lifo_stress_{i}") for i in range(num_threads)]
        for t in threads:
            t.start()
        assert_all_threads_exited(threads, timeout=15.0)

        self.assertEqual(errors, [])
        self.assertGreater(stats["valid_cycles"], 0)
        self.assertGreater(stats["lifo_violations_blocked"], 0)
        self.assertGreater(stats["order_violations_blocked"], 0)


if __name__ == "__main__":
    unittest.main()
