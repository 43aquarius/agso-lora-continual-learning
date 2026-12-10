"""Phase 2.5.5-R3.1.8 Complete 24-Attack Capability Atomic Authorization Suite (Task C).

Covers all 24 attacks specified in Section 4. Every single attack test verifies BOTH:
1. Expected fail-closed refusal/exception.
2. Post-attack system state consistency (stream preserved, version unchanged, boundary/state machine clean).
"""

from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import diagnostics.workspace_clear_authorization as auth_mod
from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.stream_registry import InternalCleanupCapability, ManagedStreamRegistry, StreamAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env
from diagnostics.workspace_clear_authorization import (
    CriticalSectionRefusedError,
    WorkspaceClearBoundaryManager,
)
from tests._helpers import assert_all_threads_exited, assert_full_clean_state


class TestCapabilityAttacks24(unittest.TestCase):
    def _setup_stream_and_auth(self, stream_id: str = "s_atk"):
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream(stream_id, object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        v0 = bm.stream_registry.version
        tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=30.0)
        cap = bm.issue_internal_cleanup_capability(tok)
        return env, bm, tok, cap, v0

    def test_atk_01_use_capability_outside_critical_section(self) -> None:
        _, bm, _, cap, v0 = self._setup_stream_and_auth("s_01")
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.unregister_stream_authorized("s_01", cleanup_capability=cap)
        self.assertIn("s_01", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        bm.revoke_active_boundary("cleanup")
        assert_full_clean_state(bm)

    def test_atk_02_use_capability_outside_cs_while_holding_coord_lock(self) -> None:
        _, bm, _, cap, v0 = self._setup_stream_and_auth("s_02")
        with bm.coord_lock.hold(timeout=5.0):
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_02", cleanup_capability=cap)
        self.assertIn("s_02", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        bm.revoke_active_boundary("cleanup")
        assert_full_clean_state(bm)

    def test_atk_03_forged_capability_object(self) -> None:
        _, bm, tok, _, v0 = self._setup_stream_and_auth("s_03")
        forged = InternalCleanupCapability(
            token_id=tok.token_id,
            coordinator_id=bm.coordinator_id,
            epoch=tok.epoch,
            cleanup_tx_id=tok.cleanup_tx_id,
            expires_at_monotonic=tok.expires_at_monotonic,
            _issuer_nonce="forged_nonce_0000",
        )
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_03", cleanup_capability=forged)
            bm.abort_active_state("atk03")
        self.assertIn("s_03", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        assert_full_clean_state(bm)

    def test_atk_04_wrong_nonce(self) -> None:
        _, bm, tok, cap, v0 = self._setup_stream_and_auth("s_04")
        bad = InternalCleanupCapability(
            token_id=cap.token_id,
            coordinator_id=cap.coordinator_id,
            epoch=cap.epoch,
            cleanup_tx_id=cap.cleanup_tx_id,
            expires_at_monotonic=cap.expires_at_monotonic,
            _issuer_nonce=cap._issuer_nonce + "x",
        )
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_04", cleanup_capability=bad)
            bm.abort_active_state("atk04")
        self.assertIn("s_04", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        assert_full_clean_state(bm)

    def test_atk_05_wrong_epoch(self) -> None:
        _, bm, tok, cap, v0 = self._setup_stream_and_auth("s_05")
        bad = InternalCleanupCapability(
            token_id=cap.token_id,
            coordinator_id=cap.coordinator_id,
            epoch=cap.epoch + 1,
            cleanup_tx_id=cap.cleanup_tx_id,
            expires_at_monotonic=cap.expires_at_monotonic,
            _issuer_nonce=cap._issuer_nonce,
        )
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_05", cleanup_capability=bad)
            bm.abort_active_state("atk05")
        self.assertIn("s_05", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        assert_full_clean_state(bm)

    def test_atk_06_wrong_token_id(self) -> None:
        _, bm, tok, cap, v0 = self._setup_stream_and_auth("s_06")
        bad = InternalCleanupCapability(
            token_id="tok-fake-999",
            coordinator_id=cap.coordinator_id,
            epoch=cap.epoch,
            cleanup_tx_id=cap.cleanup_tx_id,
            expires_at_monotonic=cap.expires_at_monotonic,
            _issuer_nonce=cap._issuer_nonce,
        )
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_06", cleanup_capability=bad)
            bm.abort_active_state("atk06")
        self.assertIn("s_06", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        assert_full_clean_state(bm)

    def test_atk_07_wrong_coordinator_id(self) -> None:
        _, bm, tok, cap, v0 = self._setup_stream_and_auth("s_07")
        bad = InternalCleanupCapability(
            token_id=cap.token_id,
            coordinator_id="coord-foreign",
            epoch=cap.epoch,
            cleanup_tx_id=cap.cleanup_tx_id,
            expires_at_monotonic=cap.expires_at_monotonic,
            _issuer_nonce=cap._issuer_nonce,
        )
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_07", cleanup_capability=bad)
            bm.abort_active_state("atk07")
        self.assertIn("s_07", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        assert_full_clean_state(bm)

    def test_atk_08_cross_thread_replay(self) -> None:
        _, bm, tok, cap, v0 = self._setup_stream_and_auth("s_08")
        cs_entered = threading.Event()
        refused = [False]

        def _other_thread() -> None:
            cs_entered.wait(timeout=5.0)
            try:
                bm.stream_registry.unregister_stream_authorized("s_08", cleanup_capability=cap)
            except StreamAdmissionError:
                refused[0] = True

        t = threading.Thread(target=_other_thread, name="atk08_other")
        t.start()
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            cs_entered.set()
            bm.abort_active_state("atk08")
        assert_all_threads_exited([t], timeout=5.0)
        self.assertTrue(refused[0])
        self.assertIn("s_08", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        assert_full_clean_state(bm)

    def test_atk_09_replay_after_critical_section_exit(self) -> None:
        _, bm, tok, cap, v0 = self._setup_stream_and_auth("s_09")
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
            bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.unregister_stream_authorized("s_09", cleanup_capability=cap)
        self.assertIn("s_09", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        assert_full_clean_state(bm)

    def test_atk_10_replay_after_revocation(self) -> None:
        _, bm, _, cap, v0 = self._setup_stream_and_auth("s_10")
        self.assertTrue(bm.revoke_active_boundary("atk10_revoke"))
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.unregister_stream_authorized("s_10", cleanup_capability=cap)
        self.assertIn("s_10", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        assert_full_clean_state(bm)

    def test_atk_11_replay_after_ttl_expiry(self) -> None:
        now = [1000.0]
        with patch.object(auth_mod.time, "monotonic", side_effect=lambda: now[0]):
            _, bm, tok, cap, v0 = self._setup_stream_and_auth("s_11")
            with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
                now[0] = 2000.0  # past 30s TTL
                with self.assertRaises(StreamAdmissionError):
                    bm.stream_registry.unregister_stream_authorized("s_11", cleanup_capability=cap)
                bm.abort_active_state("atk11_expired")
            self.assertIn("s_11", bm.stream_registry._streams)
            self.assertEqual(bm.stream_registry.version, v0)
            assert_full_clean_state(bm)

    def test_atk_12_old_capability_used_in_new_transaction(self) -> None:
        _, bm, tok1, cap1, v0 = self._setup_stream_and_auth("s_12")
        with bm.cleanup_critical_section(tok1, "cuda:0", current_stream_probe_fn=lambda: False):
            bm.abort_active_state("tx1_done")
        tok2, _ = bm.acquire_authorization("cuda:0", ttl_seconds=30.0)
        with bm.cleanup_critical_section(tok2, "cuda:0", current_stream_probe_fn=lambda: False):
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_12", cleanup_capability=cap1)
            bm.abort_active_state("tx2_done")
        self.assertIn("s_12", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        assert_full_clean_state(bm)

    def test_atk_13_concurrent_double_unregister(self) -> None:
        _, bm, tok, cap, v0 = self._setup_stream_and_auth("s_13")
        cs_entered = threading.Event()
        refused = [0]
        mu = threading.Lock()

        def _contender() -> None:
            cs_entered.wait(timeout=5.0)
            try:
                bm.stream_registry.unregister_stream_authorized("s_13", cleanup_capability=cap)
            except StreamAdmissionError:
                with mu:
                    refused[0] += 1

        threads = [threading.Thread(target=_contender, name=f"atk13_{i}") for i in range(3)]
        for t in threads:
            t.start()
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            cs_entered.set()
            self.assertTrue(bm.stream_registry.unregister_stream_authorized("s_13", cleanup_capability=cap))
            # Second call by owner returns False (already deleted, no double version bump)
            self.assertFalse(bm.stream_registry.unregister_stream_authorized("s_13", cleanup_capability=cap))
            bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
            bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")
        assert_all_threads_exited(threads, timeout=5.0)
        self.assertEqual(refused[0], 3)
        self.assertEqual(bm.stream_registry.version, v0 + 1)
        assert_full_clean_state(bm)

    def test_atk_14_direct_call_internal_atomic_unregister(self) -> None:
        _, bm, tok, _, v0 = self._setup_stream_and_auth("s_14")
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry._atomic_unregister_under_coordinator_lock("s_14")
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            # Even inside CS, direct call without _atomic_unregister_active is refused
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry._atomic_unregister_under_coordinator_lock("s_14")
            bm.abort_active_state("atk14")
        self.assertIn("s_14", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        assert_full_clean_state(bm)

    def test_atk_15_forge_atomic_unregister_active(self) -> None:
        _, bm, _, _, v0 = self._setup_stream_and_auth("s_15")
        with self.assertRaises(AttributeError):
            bm._atomic_unregister_active = True  # type: ignore[misc]
        self.assertFalse(bm._atomic_unregister_active)
        self.assertIn("s_15", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        bm.revoke_active_boundary("cleanup")
        assert_full_clean_state(bm)

    def test_atk_16_forge_in_critical_section(self) -> None:
        _, bm, _, cap, v0 = self._setup_stream_and_auth("s_16")
        with self.assertRaises(AttributeError):
            bm._in_critical_section = True  # type: ignore[misc]
        self.assertFalse(bm._in_critical_section)
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.unregister_stream_authorized("s_16", cleanup_capability=cap)
        self.assertIn("s_16", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        bm.revoke_active_boundary("cleanup")
        assert_full_clean_state(bm)

    def test_atk_17_replace_coordinator_on_stream_registry(self) -> None:
        _, bm, _, cap, v0 = self._setup_stream_and_auth("s_17")
        fake_coord = SimpleNamespace(
            _is_authorized_atomic_unregister_in_progress=lambda: True,
            execute_authorized_stream_unregister=lambda c, sid: True,
        )
        with self.assertRaises(AttributeError):
            bm.stream_registry._coordinator = fake_coord  # type: ignore[assignment]
        self.assertIs(bm.stream_registry._coordinator, bm)
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.unregister_stream_authorized("s_17", cleanup_capability=cap)
        self.assertIn("s_17", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        bm.revoke_active_boundary("cleanup")
        assert_full_clean_state(bm)

    def test_atk_18_replace_stream_registry_on_boundary_manager(self) -> None:
        _, bm, _, _, v0 = self._setup_stream_and_auth("s_18")
        other_sr = ManagedStreamRegistry(unmanaged_external_streams_possible=False)
        with self.assertRaises(AttributeError):
            bm.stream_registry = other_sr  # type: ignore[misc]
        self.assertIsNot(bm.stream_registry, other_sr)
        self.assertIn("s_18", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        bm.revoke_active_boundary("cleanup")
        assert_full_clean_state(bm)

    def test_atk_19_modify_protected_object_attributes(self) -> None:
        _, bm, _, _, v0 = self._setup_stream_and_auth("s_19")
        for attr, val in [
            ("_active_token_id", "tok-hacked"),
            ("_active_cleanup_tx_id", "ctx-hacked"),
            ("_active_token_expires_at_monotonic", 9e12),
            ("_boundary_active", False),
            ("_secret_nonce", "hacked"),
            ("_epoch", 999),
        ]:
            with self.assertRaises(AttributeError, msg=f"Modifying {attr} must fail"):
                setattr(bm, attr, val)
        self.assertIn("s_19", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        bm.revoke_active_boundary("cleanup")
        assert_full_clean_state(bm)

    def test_atk_20_delete_protected_object_attributes(self) -> None:
        _, bm, _, _, v0 = self._setup_stream_and_auth("s_20")
        for attr in ("_coord_lock", "_state_machine", "_active_token_id", "_active_cleanup_tx_id", "_secret_nonce"):
            with self.assertRaises(AttributeError, msg=f"Deleting {attr} must fail"):
                delattr(bm, attr)
        for attr in ("_lock", "_coordinator", "_streams", "_admission_blocked"):
            with self.assertRaises(AttributeError, msg=f"Deleting StreamRegistry.{attr} must fail"):
                delattr(bm.stream_registry, attr)
        self.assertIn("s_20", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        bm.revoke_active_boundary("cleanup")
        assert_full_clean_state(bm)

    def test_atk_21_subclass_override_bypass(self) -> None:
        for cls in (InternalCleanupCapability, ManagedStreamRegistry, WorkspaceClearBoundaryManager):
            with self.assertRaises(TypeError):
                type(f"Evil_{cls.__name__}", (cls,), {})

    def test_atk_22_object_alias_and_duck_typing_bypass(self) -> None:
        _, bm, tok, cap, v0 = self._setup_stream_and_auth("s_22")
        duck_cap = SimpleNamespace(
            token_id=cap.token_id,
            coordinator_id=cap.coordinator_id,
            epoch=cap.epoch,
            cleanup_tx_id=cap.cleanup_tx_id,
            expires_at_monotonic=cap.expires_at_monotonic,
            _issuer_nonce=cap._issuer_nonce,
        )
        with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
            self.assertFalse(bm.verify_internal_cleanup_capability(duck_cap))
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_22", cleanup_capability=duck_cap)  # type: ignore[arg-type]
            bm.abort_active_state("atk22")
        self.assertIn("s_22", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        assert_full_clean_state(bm)

    def test_atk_23_lock_holder_state_forgery(self) -> None:
        _, bm, _, _, v0 = self._setup_stream_and_auth("s_23")
        fake_lock = SimpleNamespace(is_held_by_current_thread=lambda: True)
        with self.assertRaises(AttributeError):
            bm._coord_lock = fake_lock  # type: ignore[assignment]
        with self.assertRaises(AttributeError):
            bm._active_owner_thread_id = threading.get_ident()  # type: ignore[misc]
        self.assertFalse(bm._is_authorized_atomic_unregister_in_progress())
        self.assertIn("s_23", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        bm.revoke_active_boundary("cleanup")
        assert_full_clean_state(bm)

    def test_atk_24_dynamic_attribute_injection_bypass(self) -> None:
        _, bm, _, cap, v0 = self._setup_stream_and_auth("s_24")
        # Injecting arbitrary non-protected attributes cannot grant authorization or bypass capability checks
        bm.bypass_auth = True  # type: ignore[attr-defined]
        bm.force_allow_unregister = True  # type: ignore[attr-defined]
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.unregister_stream_authorized("s_24", cleanup_capability=cap)
        self.assertIn("s_24", bm.stream_registry._streams)
        self.assertEqual(bm.stream_registry.version, v0)
        bm.revoke_active_boundary("cleanup")
        assert_full_clean_state(bm)


if __name__ == "__main__":
    unittest.main()
