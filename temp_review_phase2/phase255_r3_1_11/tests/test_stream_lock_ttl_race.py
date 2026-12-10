"""Phase 2.5.5-R3.1.10 Deterministic True Underlying Level 2 Stream Lock-Contention TTL Race Suite (Task B).

Proves with a test-only underlying lock proxy wrapping the real `threading.RLock` inside
`ManagedStreamRegistry._lock` (ZERO production API changes, ZERO `time.sleep()`, preserving
real `OrderedRLock` lock-order and LIFO checks, and restoring the original `_lock` in `finally`)
that:
1. An independent holder thread genuinely holds the underlying Level 2 `threading.RLock`.
2. The cleanup thread enters real `cleanup_critical_section()`, holds Level 1 `_coord_lock`,
   calls `sr.unregister_stream_authorized()`, and enters `OrderedRLock.acquire()`'s real path.
3. Inside the underlying lock's `acquire()` path, a REAL non-blocking probe
   `real_lock.acquire(blocking=False)` returns `False`.
4. ONLY AFTER `acquire(blocking=False)` returns `False` are
   `CLEANUP_NONBLOCKING_L2_PROBE_FAILED` and `CONTENDED_LOCK_CONFIRMED` emitted.
5. The cleanup thread immediately enters the REAL blocking `real_lock.acquire(...)`.
6. Only upon receiving `contended_lock_confirmed` does the holder advance the test clock and
   then release the real Level 2 lock.
7. Upon acquiring the real Level 2 lock, post-L2-lock TTL re-verification refuses the pop
   fail-closed when `now >= expires_at_monotonic`, preserving all 13 post-condition invariants.
"""

from __future__ import annotations

import threading
import unittest
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import diagnostics.workspace_clear_authorization as auth_mod
from diagnostics.cleanup_state_machine import (
    CleanupState,
    LockOrderViolationError,
    held_lock_stack_snapshot,
)
from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env
from tests._helpers import assert_all_threads_exited, assert_full_clean_state


class _ControlledClock:
    def __init__(self, initial: float = 1000.0) -> None:
        self._lock = threading.Lock()
        self._now = float(initial)

    def now(self) -> float:
        with self._lock:
            return self._now

    def set(self, value: float) -> None:
        with self._lock:
            self._now = float(value)


class _EventRecorder:
    def __init__(self) -> None:
        self._mu = threading.Lock()
        self._events: List[Dict[str, Any]] = []

    def record(self, name: str, **extra: Any) -> Dict[str, Any]:
        with self._mu:
            entry: Dict[str, Any] = {
                "seq": len(self._events) + 1,
                "event": name,
                "thread_ident": threading.get_ident(),
                "thread_name": threading.current_thread().name,
            }
            if extra:
                entry.update(extra)
            self._events.append(entry)
            return entry

    def snapshot(self) -> List[Dict[str, Any]]:
        with self._mu:
            return [dict(e) for e in self._events]

    def index_of(self, name: str) -> int:
        with self._mu:
            for i, e in enumerate(self._events):
                if e["event"] == name:
                    return i
            raise KeyError(f"Event {name!r} not recorded")


class _ContentionObservingRLockProxy:
    """Test-only proxy wrapping the real `threading.RLock` inside `OrderedRLock._lock`.

    - Delegates ALL mutual exclusion strictly to `real_lock` (never fakes acquire/release).
    - Preserves `OrderedRLock` lock-order and LIFO stack checks (which execute before/after `_lock`).
    - For the designated `cleanup_thread_ident`, executes a REAL non-blocking probe
      `real_lock.acquire(blocking=False)` first; ONLY when that probe returns `False` does it
      record `CLEANUP_NONBLOCKING_L2_PROBE_FAILED` + `CONTENDED_LOCK_CONFIRMED` and signal
      `contended_lock_confirmed`, then enters the REAL blocking `real_lock.acquire(...)`.
    """

    def __init__(
        self,
        real_lock: Any,
        *,
        cleanup_thread_ident: int,
        contended_lock_confirmed: threading.Event,
        recorder: _EventRecorder,
    ) -> None:
        self._real_lock = real_lock
        self._cleanup_thread_ident = cleanup_thread_ident
        self._contended_lock_confirmed = contended_lock_confirmed
        self._recorder = recorder
        self.nonblocking_probe_observed_false = False
        self.blocking_acquire_succeeded = False

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if blocking and threading.get_ident() == self._cleanup_thread_ident:
            # 1. REAL non-blocking probe against the underlying threading.RLock
            probe_ok = self._real_lock.acquire(blocking=False)
            if probe_ok:
                # Lock was NOT contended; return immediately without faking contention
                return True
            self.nonblocking_probe_observed_false = True
            self._recorder.record("CLEANUP_NONBLOCKING_L2_PROBE_FAILED", probe_result=False)
            self._recorder.record("CONTENDED_LOCK_CONFIRMED", probe_result=False)
            self._contended_lock_confirmed.set()

            # 2. REAL blocking acquire against the underlying threading.RLock
            if timeout is None or timeout < 0:
                ok = self._real_lock.acquire(blocking=True)
            else:
                ok = self._real_lock.acquire(blocking=True, timeout=timeout)
            if ok:
                self.blocking_acquire_succeeded = True
                self._recorder.record("CLEANUP_ACQUIRED_LEVEL2")
            return ok

        if timeout is None or timeout < 0:
            return self._real_lock.acquire(blocking=blocking)
        return self._real_lock.acquire(blocking=blocking, timeout=timeout)

    def release(self) -> None:
        self._real_lock.release()


class TestStreamLockTtlRaceR3110(unittest.TestCase):
    def _run_true_contention_scenario(
        self,
        *,
        initial_time: float,
        ttl_seconds: float,
        clock_during_wait: float,
        expect_delete: bool,
        stream_id: str,
    ) -> List[Dict[str, Any]]:
        clock = _ControlledClock(initial_time)
        threads_before = threading.active_count()
        recorder = _EventRecorder()

        with patch.object(auth_mod.time, "monotonic", side_effect=clock.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            sr = bm.stream_registry
            sr.register_stream(stream_id, object(), device_str="cuda:0", is_capturing_fn=lambda: False)
            v0 = sr.version
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=ttl_seconds)
            cap = bm.issue_internal_cleanup_capability(tok)

            l2_held_by_holder = threading.Event()
            contended_lock_confirmed = threading.Event()
            l2_released_by_holder = threading.Event()
            holder_thread_ident: List[Optional[int]] = [None]
            cleanup_thread_ident = threading.get_ident()

            def _l2_holder() -> None:
                holder_thread_ident[0] = threading.get_ident()
                with sr._lock.hold(timeout=5.0):
                    recorder.record("L2_LOCK_ACQUIRED_BY_HOLDER")
                    l2_held_by_holder.set()
                    # Wait strictly until cleanup thread proves REAL non-blocking probe failed
                    self.assertTrue(
                        contended_lock_confirmed.wait(timeout=5.0),
                        "Holder timed out waiting for real non-blocking L2 lock contention confirmation",
                    )
                    clock.set(clock_during_wait)
                    recorder.record("CLOCK_ADVANCED_TO_EXPIRY", clock_value=clock_during_wait)
                recorder.record("L2_LOCK_RELEASED_BY_HOLDER")
                l2_released_by_holder.set()

            t_holder = threading.Thread(target=_l2_holder, name=f"l2_holder_{stream_id}")

            real_rlock = sr._lock._lock
            proxy = _ContentionObservingRLockProxy(
                real_rlock,
                cleanup_thread_ident=cleanup_thread_ident,
                contended_lock_confirmed=contended_lock_confirmed,
                recorder=recorder,
            )

            unreg_deleted = False
            unreg_refused = False

            object.__setattr__(sr._lock, "_lock", proxy)
            try:
                with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
                    self.assertTrue(bm._coord_lock.is_held_by_current_thread())
                    recorder.record("CLEANUP_ENTERED_LEVEL1")
                    t_holder.start()
                    self.assertTrue(l2_held_by_holder.wait(timeout=5.0))

                    try:
                        unreg_deleted = sr.unregister_stream_authorized(stream_id, cleanup_capability=cap)
                        bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
                        bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")
                    except StreamAdmissionError:
                        unreg_refused = True
                        recorder.record("POST_L2_TTL_RECHECK_FAILED")
                        if stream_id in sr._streams:
                            recorder.record("STREAM_REMAINS_PRESENT", stream_version=sr.version)
                        bm.abort_active_state("l2_lock_wait_ttl_expired")
                recorder.record("CLEANUP_FINISHED")
            finally:
                object.__setattr__(sr._lock, "_lock", real_rlock)

            assert_all_threads_exited([t_holder], timeout=5.0)
            self.assertTrue(l2_released_by_holder.is_set())

            # Prove REAL underlying lock contention occurred in the cleanup thread
            self.assertTrue(proxy.nonblocking_probe_observed_false)
            self.assertTrue(proxy.blocking_acquire_succeeded)
            self.assertIsNotNone(holder_thread_ident[0])
            self.assertNotEqual(holder_thread_ident[0], cleanup_thread_ident)

            # Verify strict causal ordering of events
            idx_holder_acq = recorder.index_of("L2_LOCK_ACQUIRED_BY_HOLDER")
            idx_probe_fail = recorder.index_of("CLEANUP_NONBLOCKING_L2_PROBE_FAILED")
            idx_contended = recorder.index_of("CONTENDED_LOCK_CONFIRMED")
            idx_clock_adv = recorder.index_of("CLOCK_ADVANCED_TO_EXPIRY")
            idx_holder_rel = recorder.index_of("L2_LOCK_RELEASED_BY_HOLDER")
            idx_cleanup_l2 = recorder.index_of("CLEANUP_ACQUIRED_LEVEL2")
            idx_finished = recorder.index_of("CLEANUP_FINISHED")

            self.assertLess(idx_holder_acq, idx_probe_fail)
            self.assertLess(idx_probe_fail, idx_contended)
            self.assertLess(idx_contended, idx_clock_adv)
            self.assertLess(idx_clock_adv, idx_cleanup_l2)
            # Note: holder releases real_rlock right before recording L2_LOCK_RELEASED_BY_HOLDER,
            # so CLEANUP_ACQUIRED_LEVEL2 can interleave with L2_LOCK_RELEASED_BY_HOLDER logging,
            # but CLOCK_ADVANCED_TO_EXPIRY is strictly BEFORE both real release and CLEANUP_ACQUIRED_LEVEL2.
            self.assertLess(idx_clock_adv, idx_holder_rel)
            self.assertLess(idx_cleanup_l2, idx_finished)

            if expect_delete:
                self.assertTrue(unreg_deleted)
                self.assertFalse(unreg_refused)
                self.assertNotIn(stream_id, sr._streams)
                self.assertEqual(sr.version, v0 + 1)
            else:
                idx_recheck_fail = recorder.index_of("POST_L2_TTL_RECHECK_FAILED")
                idx_present = recorder.index_of("STREAM_REMAINS_PRESENT")
                self.assertLess(idx_cleanup_l2, idx_recheck_fail)
                self.assertLess(idx_recheck_fail, idx_present)
                self.assertLess(idx_present, idx_finished)
                self.assertFalse(unreg_deleted)
                self.assertTrue(unreg_refused)
                self.assertIn(stream_id, sr._streams)
                self.assertEqual(sr.version, v0)

            # Complete 13-item post-condition assertions
            self.assertIn(tok.token_id, bm._consumed_tokens)
            self.assertFalse(bm.verify_internal_cleanup_capability(cap))
            with self.assertRaises(StreamAdmissionError):
                sr.unregister_stream_authorized(stream_id, cleanup_capability=cap)
            assert_full_clean_state(bm)
            self.assertFalse(bm._coord_lock.is_held_by_current_thread())
            self.assertFalse(sr._lock.is_held_by_current_thread())
            self.assertEqual(held_lock_stack_snapshot(), [])
            self.assertEqual(threading.active_count(), threads_before)
            self.assertIs(sr._lock._lock, real_rlock)
            return recorder.snapshot()

    def test_ttl_expiry_while_waiting_for_level2_stream_lock_refuses_unregister(self) -> None:
        """Primary Task B test: REAL underlying L2 lock contention + TTL expiry during wait -> MUST refuse."""
        events = self._run_true_contention_scenario(
            initial_time=1000.0,
            ttl_seconds=5.0,
            clock_during_wait=1008.0,
            expect_delete=False,
            stream_id="s_l2_expired_main",
        )
        event_names = [e["event"] for e in events]
        for req in [
            "L2_LOCK_ACQUIRED_BY_HOLDER",
            "CLEANUP_ENTERED_LEVEL1",
            "CLEANUP_NONBLOCKING_L2_PROBE_FAILED",
            "CONTENDED_LOCK_CONFIRMED",
            "CLOCK_ADVANCED_TO_EXPIRY",
            "L2_LOCK_RELEASED_BY_HOLDER",
            "CLEANUP_ACQUIRED_LEVEL2",
            "POST_L2_TTL_RECHECK_FAILED",
            "STREAM_REMAINS_PRESENT",
            "CLEANUP_FINISHED",
        ]:
            self.assertIn(req, event_names)

    def test_b1_level2_lock_wait_does_not_expire_allows_unregister(self) -> None:
        """B1: REAL L2 lock contention finishes while TTL is still valid (now < expires_at) -> MUST succeed."""
        self._run_true_contention_scenario(
            initial_time=2000.0,
            ttl_seconds=5.0,
            clock_during_wait=2004.5,
            expect_delete=True,
            stream_id="s_l2_still_valid",
        )

    def test_b2_exact_boundary_upon_acquiring_level2_lock_refuses_unregister(self) -> None:
        """B2: REAL L2 lock contention where clock reaches exact boundary (now == expires_at) -> MUST refuse."""
        self._run_true_contention_scenario(
            initial_time=3000.0,
            ttl_seconds=5.0,
            clock_during_wait=3005.0,
            expect_delete=False,
            stream_id="s_l2_exact_boundary",
        )

    def test_b3_already_expired_upon_acquiring_level2_lock_refuses_unregister(self) -> None:
        """B3: REAL L2 lock contention where clock is far past expiry -> MUST refuse."""
        self._run_true_contention_scenario(
            initial_time=4000.0,
            ttl_seconds=5.0,
            clock_during_wait=5000.0,
            expect_delete=False,
            stream_id="s_l2_already_expired",
        )

    def test_b4_uncontended_normal_unregister_deletes_once_and_bumps_version_once(self) -> None:
        """B4: Uncontended legitimate unregister deletes once, bumps version once; second call returns False."""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_b4", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        v0 = bm.stream_registry.version
        tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=30.0)
        cap = bm.issue_internal_cleanup_capability(tok)
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            self.assertTrue(bm.stream_registry.unregister_stream_authorized("s_b4", cleanup_capability=cap))
            self.assertFalse(bm.stream_registry.unregister_stream_authorized("s_b4", cleanup_capability=cap))
            bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
            bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")
        self.assertNotIn("s_b4", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0 + 1)
        assert_full_clean_state(bm)
        self.assertEqual(held_lock_stack_snapshot(), [])

    def test_b5_two_threads_racing_same_capability_single_authorized_outcome(self) -> None:
        """B5: Owner inside CS and contender thread racing with identical capability -> single delete, zero split-brain."""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_b5", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        v0 = bm.stream_registry.version
        tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=30.0)
        cap = bm.issue_internal_cleanup_capability(tok)

        cs_entered = threading.Event()
        contender_refused = [False]
        contender_deleted = [False]

        def _contender() -> None:
            self.assertTrue(cs_entered.wait(timeout=5.0))
            try:
                contender_deleted[0] = bm.stream_registry.unregister_stream_authorized("s_b5", cleanup_capability=cap)
            except StreamAdmissionError:
                contender_refused[0] = True

        t_c = threading.Thread(target=_contender, name="b5_contender")
        t_c.start()

        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            cs_entered.set()
            self.assertTrue(bm.stream_registry.unregister_stream_authorized("s_b5", cleanup_capability=cap))
            bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
            bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")

        assert_all_threads_exited([t_c], timeout=5.0)
        self.assertTrue(contender_refused[0])
        self.assertFalse(contender_deleted[0])
        self.assertNotIn("s_b5", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0 + 1)
        assert_full_clean_state(bm)
        self.assertEqual(held_lock_stack_snapshot(), [])

    def test_b6_proxy_preserves_ordered_rlock_order_violation_check(self) -> None:
        """B6: Verify test-only underlying lock proxy NEVER bypasses OrderedRLock L2->L1 lock-order enforcement."""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sr = bm.stream_registry
        real_rlock = sr._lock._lock
        proxy = _ContentionObservingRLockProxy(
            real_rlock,
            cleanup_thread_ident=-1,
            contended_lock_confirmed=threading.Event(),
            recorder=_EventRecorder(),
        )
        object.__setattr__(sr._lock, "_lock", proxy)
        try:
            with sr._lock.hold(timeout=2.0):
                with self.assertRaises(LockOrderViolationError):
                    bm._coord_lock.acquire(timeout=1.0)
        finally:
            object.__setattr__(sr._lock, "_lock", real_rlock)
        self.assertEqual(held_lock_stack_snapshot(), [])
        self.assertIs(sr._lock._lock, real_rlock)


if __name__ == "__main__":
    unittest.main()
