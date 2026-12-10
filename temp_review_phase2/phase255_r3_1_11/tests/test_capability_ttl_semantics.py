"""Phase 2.5.5-R3.1.8 Deterministic Capability TTL Semantics Test Suite (Task A3).

Adopts Option 2 (Strict Fail-Closed End-to-End TTL):
- Valid strictly when `time.monotonic() < expires_at_monotonic`.
- Exact boundary (`now == expires_at_monotonic`) and past expiry (`now > expires_at_monotonic`)
  are refused fail-closed BOTH before entering `cleanup_critical_section()` AND atomically
  under Level 1 `_coord_lock` before every `execute_authorized_stream_unregister()`.
- Uses test-side `unittest.mock.patch` on `diagnostics.workspace_clear_authorization.time.monotonic`
  with ZERO `time.sleep()` primary synchronization and ZERO production clock hooks.
"""

from __future__ import annotations

import inspect
import threading
import unittest
from unittest.mock import patch

import diagnostics.workspace_clear_authorization as auth_mod
from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from diagnostics.workspace_clear_authorization import (
    CriticalSectionRefusedError,
    WorkspaceClearBoundaryManager,
)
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

    def advance(self, delta: float) -> float:
        with self._lock:
            self._now += float(delta)
            return self._now


class TestCapabilityTtlSemantics(unittest.TestCase):
    def test_ttl_01_expired_1s_before_cs_entry_refused(self) -> None:
        """A3-1: Token expired 1.0s before entering critical section MUST be refused fail-closed."""
        clock = _ControlledClock(1000.0)
        with patch.object(auth_mod.time, "monotonic", side_effect=clock.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            bm.stream_registry.register_stream("s_t1", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
            tok, meta = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)
            self.assertTrue(meta["granted"])
            self.assertEqual(tok.expires_at_monotonic, 1005.0)

            clock.set(1006.0)  # 1.0s past expiry
            with self.assertRaises(CriticalSectionRefusedError) as ctx:
                with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
                    self.fail("Must not enter CS with expired token")
            self.assertEqual(ctx.exception.status, "REFUSED_UNAUTHORIZED")
            self.assertEqual(ctx.exception.reason, "token_expired")
            self.assertIn("s_t1", bm.stream_registry._streams)
            assert_full_clean_state(bm)

    def test_ttl_02_exact_boundary_now_equals_expires_at_refused_fail_closed(self) -> None:
        """A3-2: Exact boundary (now == expires_at_monotonic) MUST be refused fail-closed."""
        clock = _ControlledClock(2000.0)
        with patch.object(auth_mod.time, "monotonic", side_effect=clock.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            bm.stream_registry.register_stream("s_t2", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)  # expires_at == 2005.0
            cap = bm.issue_internal_cleanup_capability(tok)

            clock.set(2005.0)  # exact boundary
            val = bm.validate_token(tok, "cuda:0")
            self.assertFalse(val["valid"])
            self.assertEqual(val["reason"], "token_expired")

            with self.assertRaises(CriticalSectionRefusedError) as ctx:
                with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
                    self.fail("Exact boundary must not enter CS")
            self.assertEqual(ctx.exception.status, "REFUSED_UNAUTHORIZED")
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_t2", cleanup_capability=cap)
            self.assertIn("s_t2", bm.stream_registry._streams)
            assert_full_clean_state(bm)

    def test_ttl_03_valid_before_cs_entry_allowed(self) -> None:
        """A3-3: Strictly before expiry (now < expires_at_monotonic) MUST allow CS entry and authorized unregister."""
        clock = _ControlledClock(3000.0)
        with patch.object(auth_mod.time, "monotonic", side_effect=clock.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            bm.stream_registry.register_stream("s_t3", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)  # expires_at == 3005.0
            cap = bm.issue_internal_cleanup_capability(tok)

            clock.set(3004.999)  # strictly before boundary
            with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
                self.assertTrue(bm.verify_internal_cleanup_capability(cap))
                self.assertTrue(bm.stream_registry.unregister_stream_authorized("s_t3", cleanup_capability=cap))
                bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "clear")
                bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "done")
            self.assertNotIn("s_t3", bm.stream_registry._streams)
            assert_full_clean_state(bm)

    def test_ttl_04_expired_after_entering_cs_refuses_stream_unregister_option2(self) -> None:
        """A3-4: Under Option 2, TTL expiring AFTER entering CS MUST refuse new authorized stream unregisters."""
        clock = _ControlledClock(4000.0)
        with patch.object(auth_mod.time, "monotonic", side_effect=clock.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            bm.stream_registry.register_stream("s_before_exp", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
            bm.stream_registry.register_stream("s_after_exp", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)  # expires_at == 4005.0
            cap = bm.issue_internal_cleanup_capability(tok)

            with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
                # Before expiry: allowed
                clock.set(4004.0)
                self.assertTrue(bm.verify_internal_cleanup_capability(cap))
                self.assertTrue(bm.stream_registry.unregister_stream_authorized("s_before_exp", cleanup_capability=cap))

                # At exact boundary (4005.0): Option 2 refuses fail-closed
                clock.set(4005.0)
                self.assertFalse(bm.verify_internal_cleanup_capability(cap))
                with self.assertRaises(StreamAdmissionError):
                    bm.stream_registry.unregister_stream_authorized("s_after_exp", cleanup_capability=cap)

                # Well past expiry (4100.0): still refused
                clock.set(4100.0)
                self.assertFalse(bm.verify_internal_cleanup_capability(cap))
                with self.assertRaises(StreamAdmissionError):
                    bm.stream_registry.unregister_stream_authorized("s_after_exp", cleanup_capability=cap)

                bm.abort_active_state("ttl_expired_inside_cs")

            self.assertNotIn("s_before_exp", bm.stream_registry._streams)
            self.assertIn("s_after_exp", bm.stream_registry._streams)
            assert_full_clean_state(bm)

    def test_ttl_05_ttl_expiry_vs_stream_unregister_deterministic_both_orders(self) -> None:
        """A3-5: Deterministic Barrier/Event control of both orders between TTL expiry and stream unregister."""
        # Order A: Unregister executes first (now < expires_at), then clock advances past expiry
        clock_a = _ControlledClock(5000.0)
        with patch.object(auth_mod.time, "monotonic", side_effect=clock_a.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            bm.stream_registry.register_stream("s_ord_a", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)
            cap = bm.issue_internal_cleanup_capability(tok)
            unreg_done = threading.Event()
            clock_advanced = threading.Event()

            def _clock_driver_a() -> None:
                self.assertTrue(unreg_done.wait(timeout=5.0))
                clock_a.set(5005.0)
                clock_advanced.set()

            t_clk = threading.Thread(target=_clock_driver_a, name="ttl_ord_a_clk")
            t_clk.start()
            with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
                self.assertTrue(bm.stream_registry.unregister_stream_authorized("s_ord_a", cleanup_capability=cap))
                unreg_done.set()
                self.assertTrue(clock_advanced.wait(timeout=5.0))
                # Subsequent verify after expiry MUST be False
                self.assertFalse(bm.verify_internal_cleanup_capability(cap))
                bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
                bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")
            assert_all_threads_exited([t_clk], timeout=5.0)
            self.assertNotIn("s_ord_a", bm.stream_registry._streams)
            assert_full_clean_state(bm)

        # Order B: Clock expires first (now >= expires_at), then unregister attempts inside CS -> MUST refuse
        clock_b = _ControlledClock(5100.0)
        with patch.object(auth_mod.time, "monotonic", side_effect=clock_b.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            bm.stream_registry.register_stream("s_ord_b", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)
            cap = bm.issue_internal_cleanup_capability(tok)
            cs_ready = threading.Event()
            expired_now = threading.Event()

            def _clock_driver_b() -> None:
                self.assertTrue(cs_ready.wait(timeout=5.0))
                clock_b.set(5105.0)
                expired_now.set()

            t_clk_b = threading.Thread(target=_clock_driver_b, name="ttl_ord_b_clk")
            t_clk_b.start()
            with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
                cs_ready.set()
                self.assertTrue(expired_now.wait(timeout=5.0))
                with self.assertRaises(StreamAdmissionError):
                    bm.stream_registry.unregister_stream_authorized("s_ord_b", cleanup_capability=cap)
                bm.abort_active_state("expired_before_unregister")
            assert_all_threads_exited([t_clk_b], timeout=5.0)
            self.assertIn("s_ord_b", bm.stream_registry._streams)
            assert_full_clean_state(bm)

    def test_ttl_06_ttl_expiry_vs_revocation_deterministic_linearization(self) -> None:
        """A3-6: TTL expiry racing with revoke_active_boundary linearizes cleanly under Level 1 _coord_lock."""
        clock = _ControlledClock(6000.0)
        with patch.object(auth_mod.time, "monotonic", side_effect=clock.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            bm.stream_registry.register_stream("s_t6", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)
            cap = bm.issue_internal_cleanup_capability(tok)

            barrier = threading.Barrier(2)
            outcomes = {"revoked": None, "cs_refused": False, "unreg_refused": False}

            def _expire_and_revoke() -> None:
                barrier.wait(timeout=5.0)
                clock.set(6005.0)
                outcomes["revoked"] = bm.revoke_active_boundary("ttl_race_revoke")

            def _expire_and_enter_cs() -> None:
                barrier.wait(timeout=5.0)
                clock.set(6005.0)
                try:
                    with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
                        try:
                            bm.stream_registry.unregister_stream_authorized("s_t6", cleanup_capability=cap)
                        except StreamAdmissionError:
                            outcomes["unreg_refused"] = True
                        bm.abort_active_state("expired_in_race")
                except CriticalSectionRefusedError:
                    outcomes["cs_refused"] = True

            t1 = threading.Thread(target=_expire_and_revoke, name="ttl6_rev")
            t2 = threading.Thread(target=_expire_and_enter_cs, name="ttl6_cs")
            t1.start()
            t2.start()
            assert_all_threads_exited([t1, t2], timeout=5.0)

            self.assertTrue(outcomes["cs_refused"] or outcomes["unreg_refused"])
            self.assertIn("s_t6", bm.stream_registry._streams)
            assert_full_clean_state(bm)

    def test_ttl_07_expired_token_reentering_cs_refused(self) -> None:
        """A3-7: An expired token rejected once MUST also be refused on any subsequent CS entry attempt."""
        clock = _ControlledClock(7000.0)
        with patch.object(auth_mod.time, "monotonic", side_effect=clock.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=2.0)
            clock.set(7003.0)

            for _ in range(3):
                with self.assertRaises(CriticalSectionRefusedError) as ctx:
                    with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
                        self.fail("Expired token must never enter CS")
                self.assertEqual(ctx.exception.status, "REFUSED_UNAUTHORIZED")
            assert_full_clean_state(bm)

    def test_ttl_08_expired_capability_replayed_in_another_transaction_refused(self) -> None:
        """A3-8: Capability from an expired/completed transaction MUST be refused inside a brand-new active CS."""
        clock = _ControlledClock(8000.0)
        with patch.object(auth_mod.time, "monotonic", side_effect=clock.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            bm.stream_registry.register_stream("s_t8", object(), device_str="cuda:0", is_capturing_fn=lambda: False)

            # Tx 1: mint cap1 then let it expire
            tok1, _ = bm.acquire_authorization("cuda:0", ttl_seconds=2.0)
            cap1 = bm.issue_internal_cleanup_capability(tok1)
            clock.set(8005.0)
            with self.assertRaises(CriticalSectionRefusedError):
                with bm.cleanup_critical_section(tok1, "cuda:0", current_stream_probe_fn=lambda: False):
                    pass

            # Tx 2: fresh valid authorization with a distinct cleanup_tx_id
            tok2, _ = bm.acquire_authorization("cuda:0", ttl_seconds=10.0)
            cap2 = bm.issue_internal_cleanup_capability(tok2)
            self.assertNotEqual(tok1.cleanup_tx_id, tok2.cleanup_tx_id)
            self.assertNotEqual(cap1.cleanup_tx_id, cap2.cleanup_tx_id)

            with bm.cleanup_critical_section(tok2, "cuda:0", current_stream_probe_fn=lambda: False):
                self.assertFalse(bm.verify_internal_cleanup_capability(cap1))
                with self.assertRaises(StreamAdmissionError):
                    bm.stream_registry.unregister_stream_authorized("s_t8", cleanup_capability=cap1)
                self.assertIn("s_t8", bm.stream_registry._streams)
                # Fresh cap2 still works legitimately
                self.assertTrue(bm.stream_registry.unregister_stream_authorized("s_t8", cleanup_capability=cap2))
                bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
                bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")

            self.assertNotIn("s_t8", bm.stream_registry._streams)
            assert_full_clean_state(bm)

    def test_ttl_09_issue_capability_refused_when_token_expired(self) -> None:
        """Minting a capability after token TTL expiry MUST be refused fail-closed."""
        clock = _ControlledClock(9000.0)
        with patch.object(auth_mod.time, "monotonic", side_effect=clock.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=3.0)
            clock.set(9003.0)
            with self.assertRaises(CriticalSectionRefusedError) as ctx:
                bm.issue_internal_cleanup_capability(tok)
            self.assertEqual(ctx.exception.reason, "token_expired")
            bm.revoke_active_boundary("cleanup_after_expired_issue")
            assert_full_clean_state(bm)

    def test_ttl_10_no_clock_override_or_time_provider_in_production_signatures(self) -> None:
        """Verify zero clock_override / time_provider_for_test parameters exist in production APIs."""
        forbidden = {"clock_override", "time_provider_for_test", "time_provider", "fake_clock", "test_clock"}
        targets = [
            WorkspaceClearBoundaryManager.__init__,
            WorkspaceClearBoundaryManager.acquire_authorization,
            WorkspaceClearBoundaryManager.cleanup_critical_section,
            WorkspaceClearBoundaryManager.issue_internal_cleanup_capability,
            WorkspaceClearBoundaryManager.verify_internal_cleanup_capability,
            WorkspaceClearBoundaryManager.execute_authorized_stream_unregister,
            safe_clear_cublas_workspaces_v3,
        ]
        for fn in targets:
            params = set(inspect.signature(fn).parameters.keys())
            self.assertTrue(params.isdisjoint(forbidden), f"Forbidden clock param in {fn}: {params & forbidden}")


if __name__ == "__main__":
    unittest.main()
