"""R3.1.7 Deterministic TOCTOU & Linearization Attack Suite (Task C3, 7 deterministic barrier tests)."""

from __future__ import annotations

import threading
import unittest
from typing import List

from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env
from tests._helpers import assert_all_threads_exited, assert_full_clean_state


class TestCapabilityToctou(unittest.TestCase):
    def test_c3_01_revoke_vs_stream_unregister_strict_linearization(self) -> None:
        """Test 1: Deterministic barrier race between revocation and authorized unregister.

        Linearization invariant:
        - If revoke runs first: unregister MUST raise StreamAdmissionError and stream MUST remain intact.
        - If unregister runs inside active CS: revoke MUST return False (blocked until CS exits),
          and after CS exits, boundary is cleanly released.
        Neither order can ever delete a stream after revocation has succeeded.
        """
        for trial in range(10):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            bm.stream_registry.register_stream("s_lin", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
            tok, _ = bm.acquire_authorization("cuda:0")
            cap = bm.issue_internal_cleanup_capability(tok)
            barrier = threading.Barrier(2)
            outcomes = {"revoked": None, "unreg_deleted": False, "unreg_refused": False}

            def _revoker() -> None:
                barrier.wait(timeout=5.0)
                outcomes["revoked"] = bm.revoke_active_boundary(f"race_revoke_{trial}")

            def _unregistrar() -> None:
                barrier.wait(timeout=5.0)
                # Attempt outside critical section (or racing with revoke) — MUST ALWAYS be refused
                try:
                    outcomes["unreg_deleted"] = bm.stream_registry.unregister_stream_authorized(
                        "s_lin", cleanup_capability=cap
                    )
                except StreamAdmissionError:
                    outcomes["unreg_refused"] = True

            t1 = threading.Thread(target=_revoker, name=f"lin_rev_{trial}")
            t2 = threading.Thread(target=_unregistrar, name=f"lin_unreg_{trial}")
            t1.start()
            t2.start()
            assert_all_threads_exited([t1, t2], timeout=5.0)

            self.assertTrue(outcomes["revoked"])
            self.assertTrue(outcomes["unreg_refused"])
            self.assertFalse(outcomes["unreg_deleted"])
            self.assertIn("s_lin", bm.stream_registry._streams)
            assert_full_clean_state(bm)

    def test_c3_02_outside_critical_section_capability_refused_and_stream_preserved(self) -> None:
        """Test 2: Valid capability obtained before CS entry MUST be refused outside CS."""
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

    def test_c3_03_post_critical_section_replay_refused(self) -> None:
        """Test 3: Capability used legitimately inside CS MUST be refused once CS exits."""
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

    def test_c3_04_post_revocation_replay_refused(self) -> None:
        """Test 4: Capability minted before revocation MUST be refused after revocation."""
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

    def test_c3_05_cross_coordinator_replay_refused(self) -> None:
        """Test 5: Capability minted by Coordinator A MUST be refused by Coordinator B even inside B's CS."""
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

    def test_c3_06_concurrent_double_unregister_race(self) -> None:
        """Test 6: Owner inside CS unregisters s_dup while 4 concurrent threads attempt to double-unregister with same cap."""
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

    def test_c3_07_mid_critical_section_revocation_linearized_and_no_split_brain(self) -> None:
        """Test 7: Another thread attempts revoke_active_boundary() while owner is inside active CS.

        Because Level 1 `_coord_lock` is held continuously by `cleanup_critical_section`, the revoker
        blocks until CS completes and exits; the owner's authorized stream unregister executes atomically
        inside the valid CS, and the subsequent revoke sees an already-completed/idle boundary cleanly.
        """
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_mid", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0")
        cap = bm.issue_internal_cleanup_capability(tok)
        cs_entered = threading.Event()
        revoker_started = threading.Event()
        revoker_finished = threading.Event()
        revoker_result: List[bool] = []

        def _revoker() -> None:
            cs_entered.wait(timeout=5.0)
            revoker_started.set()
            revoker_result.append(bm.revoke_active_boundary("mid_cs_revoke"))
            revoker_finished.set()

        t_rev = threading.Thread(target=_revoker, name="mid_cs_revoker")
        t_rev.start()

        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            cs_entered.set()
            self.assertTrue(revoker_started.wait(timeout=5.0))
            # Revoker MUST NOT complete while CS holds Level 1 _coord_lock
            self.assertFalse(revoker_finished.wait(timeout=0.05))
            # Authorized unregister inside CS succeeds atomically while boundary is guaranteed unrevoked
            self.assertTrue(bm.stream_registry.unregister_stream_authorized("s_mid", cleanup_capability=cap))
            bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
            bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")

        assert_all_threads_exited([t_rev], timeout=5.0)
        self.assertTrue(revoker_finished.is_set())
        self.assertNotIn("s_mid", bm.stream_registry._streams)
        # Replaying cap after CS + revoke MUST fail
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.unregister_stream_authorized("s_mid", cleanup_capability=cap)
        assert_full_clean_state(bm)
