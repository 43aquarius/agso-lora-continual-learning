"""R3.1.7 InternalCleanupCapability Atomicity & Authorization Boundary Tests (16 cases)."""

from __future__ import annotations

import threading
import unittest

from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.stream_registry import InternalCleanupCapability, StreamAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env
from diagnostics.workspace_clear_authorization import CriticalSectionRefusedError
from tests._helpers import assert_full_clean_state


class TestCapabilityAtomicity(unittest.TestCase):
    def test_01_outside_critical_section_capability_refused(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s1", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0")
        cap = bm.issue_internal_cleanup_capability(tok)
        self.assertFalse(bm.verify_internal_cleanup_capability(cap))
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.unregister_stream_authorized("s1", cleanup_capability=cap)
        self.assertIn("s1", bm.stream_registry._streams)
        bm.revoke_active_boundary("done")
        assert_full_clean_state(bm)

    def test_02_genuine_capability_inside_real_critical_section_succeeds(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_legit", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        v_before = bm.stream_registry.version
        tok, _ = bm.acquire_authorization("cuda:0")
        cap = bm.issue_internal_cleanup_capability(tok)
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            self.assertTrue(bm.verify_internal_cleanup_capability(cap))
            removed = bm.stream_registry.unregister_stream_authorized("s_legit", cleanup_capability=cap)
            self.assertTrue(removed)
            self.assertNotIn("s_legit", bm.stream_registry._streams)
            self.assertEqual(bm.stream_registry.version, v_before + 1)
            # Second call for already-removed stream returns False without phantom version bump
            removed2 = bm.stream_registry.unregister_stream_authorized("s_legit", cleanup_capability=cap)
            self.assertFalse(removed2)
            self.assertEqual(bm.stream_registry.version, v_before + 1)
            bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "test_clear")
            bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "test_done")
        assert_full_clean_state(bm)

    def test_03_boolean_true_instead_of_capability_refused(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_bool", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0")
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_bool", cleanup_capability=True)  # type: ignore[arg-type]
            self.assertIn("s_bool", bm.stream_registry._streams)
            bm.abort_active_state("abort")
        assert_full_clean_state(bm)

    def test_04_none_capability_refused(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_none", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0")
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_none", cleanup_capability=None)  # type: ignore[arg-type]
            self.assertIn("s_none", bm.stream_registry._streams)
            bm.abort_active_state("abort")
        assert_full_clean_state(bm)

    def test_05_forged_nonce_capability_refused_inside_cs(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_nonce", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0")
        forged = InternalCleanupCapability(
            token_id=tok.token_id, coordinator_id=bm.coordinator_id, epoch=tok.epoch, _issuer_nonce="bad_nonce"
        )
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_nonce", cleanup_capability=forged)
            self.assertIn("s_nonce", bm.stream_registry._streams)
            bm.abort_active_state("abort")
        assert_full_clean_state(bm)

    def test_06_wrong_epoch_capability_refused_inside_cs(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_ep", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0")
        cap = bm.issue_internal_cleanup_capability(tok)
        wrong_ep = InternalCleanupCapability(
            token_id=cap.token_id, coordinator_id=cap.coordinator_id, epoch=cap.epoch + 1, _issuer_nonce=cap._issuer_nonce
        )
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_ep", cleanup_capability=wrong_ep)
            self.assertIn("s_ep", bm.stream_registry._streams)
            bm.abort_active_state("abort")
        assert_full_clean_state(bm)

    def test_07_wrong_token_id_capability_refused_inside_cs(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_tid", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0")
        cap = bm.issue_internal_cleanup_capability(tok)
        wrong_tid = InternalCleanupCapability(
            token_id="tok-forged", coordinator_id=cap.coordinator_id, epoch=cap.epoch, _issuer_nonce=cap._issuer_nonce
        )
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_tid", cleanup_capability=wrong_tid)
            self.assertIn("s_tid", bm.stream_registry._streams)
            bm.abort_active_state("abort")
        assert_full_clean_state(bm)

    def test_08_wrong_coordinator_id_capability_refused_inside_cs(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_cid", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0")
        cap = bm.issue_internal_cleanup_capability(tok)
        wrong_cid = InternalCleanupCapability(
            token_id=cap.token_id, coordinator_id="coord-other", epoch=cap.epoch, _issuer_nonce=cap._issuer_nonce
        )
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_cid", cleanup_capability=wrong_cid)
            self.assertIn("s_cid", bm.stream_registry._streams)
            bm.abort_active_state("abort")
        assert_full_clean_state(bm)

    def test_09_direct_atomic_helper_refused_without_coordinator_flag(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_priv", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry._atomic_unregister_under_coordinator_lock("s_priv")
        self.assertIn("s_priv", bm.stream_registry._streams)
        assert_full_clean_state(bm)

    def test_10_direct_atomic_helper_refused_even_when_holding_coord_lock(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_lock", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        with bm._coord_lock.hold():
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry._atomic_unregister_under_coordinator_lock("s_lock")
        self.assertIn("s_lock", bm.stream_registry._streams)
        assert_full_clean_state(bm)

    def test_11_spoofing_atomic_flag_or_in_cs_flag_blocked_by_setattr(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        for attr in ("_atomic_unregister_active", "_in_critical_section", "_boundary_active", "_active_owner_thread_id"):
            with self.assertRaises(AttributeError):
                setattr(bm, attr, True)
            with self.assertRaises(AttributeError):
                delattr(bm, attr)
        assert_full_clean_state(bm)

    def test_12_capability_subclassing_and_mutation_blocked(self) -> None:
        with self.assertRaises(TypeError):
            type("EvilCap", (InternalCleanupCapability,), {})
        cap = InternalCleanupCapability("t", "c", 1, "n")
        with self.assertRaises(AttributeError):
            cap.token_id = "mutated"  # type: ignore[misc]

    def test_13_issue_capability_with_inactive_or_forged_token_refused(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        with self.assertRaises(CriticalSectionRefusedError):
            bm.issue_internal_cleanup_capability(object())
        assert_full_clean_state(bm)

    def test_14_unbound_stream_registry_refuses_authorized_unregister(self) -> None:
        from diagnostics.stream_registry import ManagedStreamRegistry

        sr = ManagedStreamRegistry()
        sr.register_stream("s_unbound", object(), device_str="cuda:0")
        cap = InternalCleanupCapability("t", "c", 1, "n")
        with self.assertRaises(StreamAdmissionError):
            sr.unregister_stream_authorized("s_unbound", cleanup_capability=cap)
        self.assertIn("s_unbound", sr._streams)

    def test_15_holding_coord_lock_does_not_allow_outside_cs_capability_use(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_hold", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0")
        cap = bm.issue_internal_cleanup_capability(tok)
        with bm._coord_lock.hold():
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_hold", cleanup_capability=cap)
        self.assertIn("s_hold", bm.stream_registry._streams)
        bm.revoke_active_boundary("done")
        assert_full_clean_state(bm)

    def test_16_regular_unregister_still_blocked_inside_active_boundary(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_reg", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0")
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream("s_reg")
            self.assertIn("s_reg", bm.stream_registry._streams)
            bm.abort_active_state("abort")
        assert_full_clean_state(bm)
