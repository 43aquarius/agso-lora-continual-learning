"""Phase 2.5.5-R3.1.9 Deterministic Level 2 Stream Lock-Wait TTL Expiry Race Suite (Problem B).

Proves with deterministic Event/Barrier synchronization (ZERO time.sleep() race guessing) that
if TTL expires while `execute_authorized_stream_unregister()` is blocked waiting to acquire
Level 2 `ManagedStreamRegistry._lock`, the post-Level-2-lock re-verification refuses the pop
fail-closed and preserves stream existence, stream version, lock ordering, and full state hygiene.
"""

from __future__ import annotations

import threading
import unittest
from unittest.mock import patch

import diagnostics.workspace_clear_authorization as auth_mod
from diagnostics.cleanup_state_machine import CleanupState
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


class TestStreamLockTtlRaceR319(unittest.TestCase):
    def _run_level2_lock_wait_scenario(
        self,
        *,
        initial_time: float,
        ttl_seconds: float,
        clock_during_wait: float,
        expect_delete: bool,
        stream_id: str,
    ) -> None:
        clock = _ControlledClock(initial_time)
        threads_before = threading.active_count()

        with patch.object(auth_mod.time, "monotonic", side_effect=clock.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            sr = bm.stream_registry
            sr.register_stream(stream_id, object(), device_str="cuda:0", is_capturing_fn=lambda: False)
            v0 = sr.version
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=ttl_seconds)
            cap = bm.issue_internal_cleanup_capability(tok)

            l2_held = threading.Event()
            cleanup_waiting_for_l2 = threading.Event()
            clock_updated = threading.Event()
            release_l2 = threading.Event()
            l2_released = threading.Event()
            events_log = []
            log_mu = threading.Lock()

            def _record(ev: str) -> None:
                with log_mu:
                    events_log.append(ev)

            # Real independent thread holding Level 2 StreamRegistry._lock
            def _l2_holder() -> None:
                with sr._lock.hold(timeout=5.0):
                    _record("l2_acquired_by_holder")
                    l2_held.set()
                    self.assertTrue(cleanup_waiting_for_l2.wait(timeout=5.0))
                    # Advance test clock WHILE holder still owns Level 2 lock and cleanup thread is waiting!
                    clock.set(clock_during_wait)
                    _record(f"clock_advanced_to_{clock_during_wait}")
                    clock_updated.set()
                    self.assertTrue(release_l2.wait(timeout=5.0))
                _record("l2_released_by_holder")
                l2_released.set()

            t_holder = threading.Thread(target=_l2_holder, name=f"l2_holder_{stream_id}")
            orig_hold = sr._lock.hold

            def _signaling_hold(*args, **kwargs):
                if threading.current_thread() is not t_holder:
                    _record("cleanup_entering_l2_wait")
                    cleanup_waiting_for_l2.set()
                    self.assertTrue(clock_updated.wait(timeout=5.0))
                    release_l2.set()
                return orig_hold(*args, **kwargs)

            unreg_deleted = False
            unreg_refused = False

            with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
                t_holder.start()
                self.assertTrue(l2_held.wait(timeout=5.0))
                with patch.object(sr._lock, "hold", side_effect=_signaling_hold):
                    try:
                        unreg_deleted = sr.unregister_stream_authorized(stream_id, cleanup_capability=cap)
                        bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
                        bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")
                    except StreamAdmissionError:
                        unreg_refused = True
                        bm.abort_active_state("l2_lock_wait_ttl_expired")

            assert_all_threads_exited([t_holder], timeout=5.0)
            self.assertTrue(l2_released.is_set())

            if expect_delete:
                self.assertTrue(unreg_deleted)
                self.assertFalse(unreg_refused)
                self.assertNotIn(stream_id, sr._streams)
                self.assertEqual(sr.version, v0 + 1)
            else:
                self.assertFalse(unreg_deleted)
                self.assertTrue(unreg_refused)
                self.assertIn(stream_id, sr._streams)
                self.assertEqual(sr.version, v0)

            # Full post-condition table assertions
            self.assertIn(tok.token_id, bm._consumed_tokens)
            self.assertFalse(bm.verify_internal_cleanup_capability(cap))
            with self.assertRaises(StreamAdmissionError):
                sr.unregister_stream_authorized(stream_id, cleanup_capability=cap)
            assert_full_clean_state(bm)
            self.assertEqual(threading.active_count(), threads_before)

    def test_ttl_expiry_while_waiting_for_level2_stream_lock_refuses_unregister(self) -> None:
        """Primary P1-B test: TTL expires while waiting for Level 2 StreamRegistry._lock -> MUST refuse."""
        self._run_level2_lock_wait_scenario(
            initial_time=1000.0,
            ttl_seconds=5.0,
            clock_during_wait=1008.0,
            expect_delete=False,
            stream_id="s_l2_expired_main",
        )

    def test_b1_level2_lock_wait_does_not_expire_allows_unregister(self) -> None:
        """B1: Level 2 lock wait finishes while TTL is still valid (now < expires_at) -> MUST succeed."""
        self._run_level2_lock_wait_scenario(
            initial_time=2000.0,
            ttl_seconds=5.0,
            clock_during_wait=2004.5,
            expect_delete=True,
            stream_id="s_l2_still_valid",
        )

    def test_b2_exact_boundary_upon_acquiring_level2_lock_refuses_unregister(self) -> None:
        """B2: Clock reaches exact boundary (now == expires_at) upon acquiring Level 2 lock -> MUST refuse."""
        self._run_level2_lock_wait_scenario(
            initial_time=3000.0,
            ttl_seconds=5.0,
            clock_during_wait=3005.0,
            expect_delete=False,
            stream_id="s_l2_exact_boundary",
        )

    def test_b3_already_expired_upon_acquiring_level2_lock_refuses_unregister(self) -> None:
        """B3: Clock already far past expiry upon acquiring Level 2 lock -> MUST refuse."""
        self._run_level2_lock_wait_scenario(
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


if __name__ == "__main__":
    unittest.main()
