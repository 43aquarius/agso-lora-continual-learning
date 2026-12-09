"""R3.1.7 InternalCleanupCapability Replay, Revocation & Cross-Coordinator Attacks (6 suites)."""

from __future__ import annotations

import threading
import unittest

from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env
from tests._helpers import assert_all_threads_exited, assert_full_clean_state


class TestCapabilityReplay(unittest.TestCase):
    def test_01_post_critical_section_replay_refused(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s1", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        bm.stream_registry.register_stream("s2", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0")
        cap = bm.issue_internal_cleanup_capability(tok)
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            self.assertTrue(bm.stream_registry.unregister_stream_authorized("s1", cleanup_capability=cap))
            bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
            bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")
        # After critical section exits, replaying cap must fail
        self.assertFalse(bm.verify_internal_cleanup_capability(cap))
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.unregister_stream_authorized("s2", cleanup_capability=cap)
        self.assertIn("s2", bm.stream_registry._streams)
        assert_full_clean_state(bm)

    def test_02_post_revocation_replay_refused(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_rev", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0")
        cap = bm.issue_internal_cleanup_capability(tok)
        self.assertTrue(bm.revoke_active_boundary("explicit_revoke"))
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.unregister_stream_authorized("s_rev", cleanup_capability=cap)
        self.assertIn("s_rev", bm.stream_registry._streams)
        assert_full_clean_state(bm)

    def test_03_stale_capability_from_prior_epoch_refused_in_new_critical_section(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_ep", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok1, _ = bm.acquire_authorization("cuda:0")
        old_cap = bm.issue_internal_cleanup_capability(tok1)
        bm.revoke_active_boundary("epoch1_done")

        tok2, _ = bm.acquire_authorization("cuda:0")
        with bm.cleanup_critical_section(tok2, "cuda:0", current_stream_probe_fn=lambda: False):
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_ep", cleanup_capability=old_cap)
            self.assertIn("s_ep", bm.stream_registry._streams)
            bm.abort_active_state("done")
        assert_full_clean_state(bm)

    def test_04_cross_coordinator_capability_replay_refused(self) -> None:
        env_a = make_v3_env(unmanaged_external_streams_possible=False)
        env_b = make_v3_env(unmanaged_external_streams_possible=False)
        bm_a, bm_b = env_a["boundary_manager"], env_b["boundary_manager"]
        bm_b.stream_registry.register_stream("s_b", object(), device_str="cuda:0", is_capturing_fn=lambda: False)

        tok_a, _ = bm_a.acquire_authorization("cuda:0")
        cap_a = bm_a.issue_internal_cleanup_capability(tok_a)
        tok_b, _ = bm_b.acquire_authorization("cuda:0")

        with bm_b.cleanup_critical_section(tok_b, "cuda:0", current_stream_probe_fn=lambda: False):
            with self.assertRaises(StreamAdmissionError):
                bm_b.stream_registry.unregister_stream_authorized("s_b", cleanup_capability=cap_a)
            bm_b.abort_active_state("done_b")
        bm_a.revoke_active_boundary("done_a")
        self.assertIn("s_b", bm_b.stream_registry._streams)
        assert_full_clean_state(bm_a)
        assert_full_clean_state(bm_b)

    def test_05_cross_thread_capability_replay_refused_after_cs(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_ct", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0")
        cap = bm.issue_internal_cleanup_capability(tok)
        entered = threading.Event()
        release = threading.Event()
        other_err = []

        def _other_thread() -> None:
            entered.wait(timeout=5.0)
            # Blocks on Level 1 _coord_lock until owner exits CS, then MUST be refused
            try:
                bm.stream_registry.unregister_stream_authorized("s_ct", cleanup_capability=cap)
            except StreamAdmissionError as exc:
                other_err.append(str(exc))

        t = threading.Thread(target=_other_thread, name="replay_other_thread")
        t.start()
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            entered.set()
            release.wait(timeout=0.05)
            bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
            bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")
        assert_all_threads_exited([t], timeout=5.0)
        self.assertEqual(len(other_err), 1)
        self.assertIn("s_ct", bm.stream_registry._streams)
        assert_full_clean_state(bm)

    def test_06_replay_after_aborted_critical_section_refused(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_ab", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0")
        cap = bm.issue_internal_cleanup_capability(tok)
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            bm.abort_active_state("simulated_failure")
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.unregister_stream_authorized("s_ab", cleanup_capability=cap)
        self.assertIn("s_ab", bm.stream_registry._streams)
        assert_full_clean_state(bm)
