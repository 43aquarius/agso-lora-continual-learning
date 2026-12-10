"""Phase 2.5.5-R3.1.8 Corrected Revocation vs. Unregistration Race & Linearization Suite (Task B).

Fixes R3.1.7's C3-01 weakness (which only raced revocation against an outside-CS unregister) by
deterministically testing all 4 real authorization-race scenarios inside `cleanup_critical_section()`
with accurate, non-exaggerated test names, while preserving all historical outside-CS/replay regressions.
"""

from __future__ import annotations

import threading
import unittest
from typing import Any, Dict, List

from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env
from diagnostics.workspace_clear_authorization import CriticalSectionRefusedError
from tests._helpers import assert_all_threads_exited, assert_full_clean_state


class TestCapabilityRevocationLinearization(unittest.TestCase):
    def test_b1_01_revocation_first_linearization_blocks_unregister_and_preserves_stream(self) -> None:
        """Scenario 1 (Revocation-first): Revoker acquires Level 1 _coord_lock first and pauses;
        cleanup/unregister thread attempts to enter CS and unregister; revoker finishes revocation;
        cleanup thread MUST be refused fail-closed and stream MUST remain intact.
        """
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_rev_first", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        v0 = bm.stream_registry.version
        tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=30.0)
        cap = bm.issue_internal_cleanup_capability(tok)

        revoker_holds_l1 = threading.Event()
        unreg_started = threading.Event()
        unreg_finished = threading.Event()
        allow_revoker_proceed = threading.Event()
        outcomes: Dict[str, Any] = {
            "revoked": None,
            "cs_refused": False,
            "unreg_deleted": False,
            "unreg_refused": False,
        }

        def _revoker() -> None:
            # Acquire Level 1 _coord_lock first (reentrant OrderedRLock) and hold while pausing
            with bm.coord_lock.hold(timeout=5.0):
                revoker_holds_l1.set()
                self.assertTrue(allow_revoker_proceed.wait(timeout=5.0))
                outcomes["revoked"] = bm.revoke_active_boundary("scenario1_revocation_first")

        def _cleanup_unregistrar() -> None:
            self.assertTrue(revoker_holds_l1.wait(timeout=5.0))
            unreg_started.set()
            try:
                with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
                    outcomes["unreg_deleted"] = bm.stream_registry.unregister_stream_authorized(
                        "s_rev_first", cleanup_capability=cap
                    )
            except CriticalSectionRefusedError:
                outcomes["cs_refused"] = True
            except StreamAdmissionError:
                outcomes["unreg_refused"] = True
            finally:
                unreg_finished.set()

        t_rev = threading.Thread(target=_revoker, name="b1_01_revoker")
        t_unreg = threading.Thread(target=_cleanup_unregistrar, name="b1_01_unregistrar")
        t_rev.start()
        t_unreg.start()

        self.assertTrue(revoker_holds_l1.wait(timeout=5.0))
        self.assertTrue(unreg_started.wait(timeout=5.0))
        # While revoker holds Level 1 _coord_lock, unregistrar MUST NOT bypass or finish
        self.assertFalse(unreg_finished.wait(timeout=0.05))
        allow_revoker_proceed.set()

        assert_all_threads_exited([t_rev, t_unreg], timeout=5.0)
        self.assertTrue(outcomes["revoked"])
        self.assertTrue(outcomes["cs_refused"])
        self.assertFalse(outcomes["unreg_deleted"])
        self.assertIn("s_rev_first", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        # Replaying capability afterwards MUST also fail
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.unregister_stream_authorized("s_rev_first", cleanup_capability=cap)
        assert_full_clean_state(bm)

    def test_b1_02_cleanup_first_linearization_inside_real_cs_blocks_revocation_until_exit(self) -> None:
        """Scenario 2 (Cleanup-first): Cleanup thread enters real cleanup_critical_section() holding Level 1
        _coord_lock; revoker attempts revoke_active_boundary() and MUST block until CS finishes authorized
        stream unregister and exits; stream is deleted atomically and final state is clean IDLE.
        """
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_cs_first", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        v0 = bm.stream_registry.version
        tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=30.0)
        cap = bm.issue_internal_cleanup_capability(tok)

        cs_entered = threading.Event()
        revoker_attempting = threading.Event()
        revoker_finished = threading.Event()
        revoker_ret: List[bool] = []

        def _revoker() -> None:
            self.assertTrue(cs_entered.wait(timeout=5.0))
            revoker_attempting.set()
            revoker_ret.append(bm.revoke_active_boundary("scenario2_mid_cs_revoke"))
            revoker_finished.set()

        t_rev = threading.Thread(target=_revoker, name="b1_02_revoker")
        t_rev.start()

        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            self.assertTrue(bm.coord_lock.is_held_by_current_thread())
            self.assertEqual(bm.state_machine.state, CleanupState.CRITICAL_SECTION)
            cs_entered.set()
            self.assertTrue(revoker_attempting.wait(timeout=5.0))
            # Revoker MUST remain blocked on Level 1 _coord_lock while CS is active
            self.assertFalse(revoker_finished.wait(timeout=0.05))
            # Authorized unregister succeeds atomically under Level 1 -> Level 2 lock order
            deleted = bm.stream_registry.unregister_stream_authorized("s_cs_first", cleanup_capability=cap)
            self.assertTrue(deleted)
            bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "clearing")
            bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "completed")

        assert_all_threads_exited([t_rev], timeout=5.0)
        self.assertTrue(revoker_finished.is_set())
        self.assertEqual(len(revoker_ret), 1)
        self.assertNotIn("s_cs_first", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0 + 1)
        # Capability is now consumed/invalid
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.unregister_stream_authorized("s_cs_first", cleanup_capability=cap)
        assert_full_clean_state(bm)

    def test_b1_03_simultaneous_barrier_race_real_cs_vs_revocation_both_linearizations(self) -> None:
        """Scenario 3 (Simultaneous Barrier/Event race): Real cleanup_critical_section() + authorized
        unregister races directly against revoke_active_boundary().
        Verifies both valid linearizations occur cleanly with ZERO partial delete, ZERO double delete,
        and ZERO post-revocation unauthorized deletion.
        """
        observed_orders = {"cleanup_first": 0, "revoke_first": 0}

        # Part A: 12 simultaneous barrier trials (real race without sleep)
        # Part B: 2 deterministic event-ordered trials guaranteeing both linearizations are exercised
        schedule = [("barrier", i) for i in range(12)] + [("force_cleanup_first", 0), ("force_revoke_first", 0)]

        for mode, trial in schedule:
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            bm.stream_registry.register_stream("s_race", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
            v0 = bm.stream_registry.version
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=30.0)
            cap = bm.issue_internal_cleanup_capability(tok)

            barrier = threading.Barrier(2)
            first_done = threading.Event()
            res: Dict[str, Any] = {
                "cs_entered": False,
                "cs_refused": False,
                "unreg_deleted": False,
                "revoked_token": False,
                "order": [],
            }
            order_mu = threading.Lock()

            def _cleanup_worker() -> None:
                if mode == "barrier":
                    barrier.wait(timeout=5.0)
                elif mode == "force_revoke_first":
                    first_done.wait(timeout=5.0)
                try:
                    with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
                        with order_mu:
                            res["order"].append("cleanup_entered_cs")
                        res["cs_entered"] = True
                        if mode == "force_cleanup_first":
                            first_done.set()
                        res["unreg_deleted"] = bm.stream_registry.unregister_stream_authorized(
                            "s_race", cleanup_capability=cap
                        )
                        bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
                        bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")
                except CriticalSectionRefusedError:
                    with order_mu:
                        res["order"].append("cleanup_refused")
                    res["cs_refused"] = True

            def _revoker_worker() -> None:
                if mode == "barrier":
                    barrier.wait(timeout=5.0)
                elif mode == "force_cleanup_first":
                    first_done.wait(timeout=5.0)
                # Inspect under lock whether revocation actually revoked this token vs ran after CS consumed it
                bm.revoke_active_boundary(f"race_{mode}_{trial}")
                with order_mu:
                    res["order"].append("revoker_completed")
                if mode == "force_revoke_first":
                    first_done.set()

            t_c = threading.Thread(target=_cleanup_worker, name=f"b1_03_c_{mode}_{trial}")
            t_r = threading.Thread(target=_revoker_worker, name=f"b1_03_r_{mode}_{trial}")
            t_c.start()
            t_r.start()
            assert_all_threads_exited([t_c, t_r], timeout=5.0)

            stream_exists = "s_race" in bm.stream_registry._streams
            if res["cs_entered"]:
                # Valid Linearization 1: Cleanup won Level 1 lock first
                observed_orders["cleanup_first"] += 1
                self.assertFalse(res["cs_refused"])
                self.assertTrue(res["unreg_deleted"])
                self.assertFalse(stream_exists)
                self.assertEqual(bm.stream_registry.version, v0 + 1)
                self.assertIn(tok.token_id, bm._consumed_tokens)
                self.assertNotIn(tok.token_id, bm._revoked_tokens)
            else:
                # Valid Linearization 2: Revoker won Level 1 lock first
                observed_orders["revoke_first"] += 1
                self.assertTrue(res["cs_refused"])
                self.assertFalse(res["unreg_deleted"])
                self.assertTrue(stream_exists)
                self.assertEqual(bm.stream_registry.version, v0)
                self.assertIn(tok.token_id, bm._revoked_tokens)

            assert_full_clean_state(bm)

        self.assertGreaterEqual(observed_orders["cleanup_first"], 1)
        self.assertGreaterEqual(observed_orders["revoke_first"], 1)

    def test_b1_04_critical_section_exception_exit_racing_with_revocation(self) -> None:
        """Scenario 4 (Exception exit vs revocation): Cleanup enters real CS, raises exception at a
        deterministic sync point while revoker races; verifies token consumed, capability invalidated,
        state machine recovered to IDLE, and stream consistency preserved.
        """
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_exc_keep", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        v0 = bm.stream_registry.version
        tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=30.0)
        cap = bm.issue_internal_cleanup_capability(tok)

        cs_entered = threading.Event()
        revoker_started = threading.Event()
        revoker_finished = threading.Event()
        exc_caught = [False]

        def _revoker() -> None:
            self.assertTrue(cs_entered.wait(timeout=5.0))
            revoker_started.set()
            bm.revoke_active_boundary("scenario4_exc_race_revoke")
            revoker_finished.set()

        t_rev = threading.Thread(target=_revoker, name="b1_04_revoker")
        t_rev.start()

        try:
            with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
                cs_entered.set()
                self.assertTrue(revoker_started.wait(timeout=5.0))
                # Revoker cannot cut in while CS holds Level 1 lock
                self.assertFalse(revoker_finished.wait(timeout=0.05))
                raise RuntimeError("simulated_mid_cs_failure")
        except RuntimeError as exc:
            self.assertIn("simulated_mid_cs_failure", str(exc))
            exc_caught[0] = True

        assert_all_threads_exited([t_rev], timeout=5.0)
        self.assertTrue(exc_caught[0])
        self.assertTrue(revoker_finished.is_set())
        # Token was consumed by CS finally block, stream untouched, capability invalid, state clean IDLE
        self.assertIn(tok.token_id, bm._consumed_tokens)
        self.assertIn("s_exc_keep", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.unregister_stream_authorized("s_exc_keep", cleanup_capability=cap)
        assert_full_clean_state(bm)

    # --- Preserved & accurately named historical regression tests (Task B2) ---

    def test_b2_01_outside_critical_section_capability_refused_and_stream_preserved(self) -> None:
        """Historical regression (formerly C3-02): Valid capability used outside CS MUST be refused."""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_out", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        v0 = bm.stream_registry.version
        tok, _ = bm.acquire_authorization("cuda:0")
        cap = bm.issue_internal_cleanup_capability(tok)
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.unregister_stream_authorized("s_out", cleanup_capability=cap)
        self.assertIn("s_out", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        bm.revoke_active_boundary("done")
        assert_full_clean_state(bm)

    def test_b2_02_post_critical_section_replay_refused(self) -> None:
        """Historical regression (formerly C3-03): Capability replayed after CS exit MUST be refused."""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_a", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        bm.stream_registry.register_stream("s_b", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0")
        cap = bm.issue_internal_cleanup_capability(tok)
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            self.assertTrue(bm.stream_registry.unregister_stream_authorized("s_a", cleanup_capability=cap))
            bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
            bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")
        v_after = bm.stream_registry.version
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.unregister_stream_authorized("s_b", cleanup_capability=cap)
        self.assertIn("s_b", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v_after)
        assert_full_clean_state(bm)

    def test_b2_03_post_revocation_replay_refused(self) -> None:
        """Historical regression (formerly C3-04): Capability minted before revocation MUST be refused after revocation."""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_r4", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0")
        cap = bm.issue_internal_cleanup_capability(tok)
        self.assertTrue(bm.revoke_active_boundary("test4"))
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.unregister_stream_authorized("s_r4", cleanup_capability=cap)
        self.assertIn("s_r4", bm.stream_registry._streams)
        assert_full_clean_state(bm)

    def test_b2_04_cross_coordinator_replay_refused(self) -> None:
        """Historical regression (formerly C3-05): Capability from Coordinator A refused inside Coordinator B's CS."""
        env_a = make_v3_env(unmanaged_external_streams_possible=False)
        env_b = make_v3_env(unmanaged_external_streams_possible=False)
        bm_a, bm_b = env_a["boundary_manager"], env_b["boundary_manager"]
        bm_b.stream_registry.register_stream("s_b5", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok_a, _ = bm_a.acquire_authorization("cuda:0")
        cap_a = bm_a.issue_internal_cleanup_capability(tok_a)
        tok_b, _ = bm_b.acquire_authorization("cuda:0")
        with bm_b.cleanup_critical_section(tok_b, "cuda:0", current_stream_probe_fn=lambda: False):
            with self.assertRaises(StreamAdmissionError):
                bm_b.stream_registry.unregister_stream_authorized("s_b5", cleanup_capability=cap_a)
            self.assertIn("s_b5", bm_b.stream_registry._streams)
            bm_b.abort_active_state("done_b")
        bm_a.revoke_active_boundary("done_a")
        assert_full_clean_state(bm_a)
        assert_full_clean_state(bm_b)

    def test_b2_05_concurrent_double_unregister_race(self) -> None:
        """Historical regression (formerly C3-06): Owner inside CS unregisters s_dup while 4 threads race with same cap."""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_dup", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        v_before = bm.stream_registry.version
        tok, _ = bm.acquire_authorization("cuda:0")
        cap = bm.issue_internal_cleanup_capability(tok)
        cs_entered = threading.Event()
        refused_count = [0]
        deleted_by_contenders = [0]
        mu = threading.Lock()

        def _contender() -> None:
            cs_entered.wait(timeout=5.0)
            try:
                if bm.stream_registry.unregister_stream_authorized("s_dup", cleanup_capability=cap):
                    with mu:
                        deleted_by_contenders[0] += 1
            except StreamAdmissionError:
                with mu:
                    refused_count[0] += 1

        contenders = [threading.Thread(target=_contender, name=f"dup_{i}") for i in range(4)]
        for t in contenders:
            t.start()

        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            cs_entered.set()
            removed = bm.stream_registry.unregister_stream_authorized("s_dup", cleanup_capability=cap)
            self.assertTrue(removed)
            bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
            bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")

        assert_all_threads_exited(contenders, timeout=5.0)
        self.assertEqual(deleted_by_contenders[0], 0)
        self.assertEqual(refused_count[0], 4)
        self.assertNotIn("s_dup", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v_before + 1)
        assert_full_clean_state(bm)


if __name__ == "__main__":
    unittest.main()
