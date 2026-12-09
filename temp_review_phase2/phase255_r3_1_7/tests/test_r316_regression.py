"""R3.1.7 Regression Suite for R3.1.4, R3.1.5, and R3.1.6 Security Invariants."""

from __future__ import annotations

import unittest

from diagnostics.cleanup_state_machine import CleanupState, CleanupStateMachine, OrderedRLock
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import assert_full_clean_state


class TestR316Regression(unittest.TestCase):
    def test_01_r315_cleanup_state_machine_no_inject_and_atomic_history(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        sm = env["boundary_manager"].state_machine
        self.assertFalse(hasattr(sm, "inject_state_for_test"))
        self.assertFalse(hasattr(sm, "_mark_corrupted_internal"))
        self.assertIsInstance(sm._history, tuple)
        self.assertIsInstance(sm.history(), list)
        with self.assertRaises(AttributeError):
            sm._state = CleanupState.CLEARING

    def test_02_r314_owner_lock_construction_binding_enforced(self) -> None:
        with self.assertRaises(Exception):
            CleanupStateMachine()  # Missing owner_lock without standalone_test_mode must fail
        lock = OrderedRLock(level=1, name="owner")
        sm = CleanupStateMachine(owner_lock=lock)
        self.assertTrue(sm.is_owner_bound)
        self.assertFalse(sm.is_standalone_test_mode)
        self.assertIs(sm.owner_lock, lock)

    def test_03_r316_legitimate_full_lifecycle_and_clear(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_reg1", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tx = bm.tx_coordinator.begin_transaction()
        bm.tx_coordinator.end_transaction(tx)
        self.assertEqual(len(bm.tx_coordinator.history()), 2)

        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"]
        )
        self.assertTrue(res["succeeded"])
        self.assertEqual(env["harness"].clear_api_call_count, 1)
        assert_full_clean_state(bm)

    def test_04_token_replay_after_successful_clear_refused(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok, _ = bm.acquire_authorization("cuda:0")
        res1 = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"]
        )
        self.assertTrue(res1["succeeded"])
        res2 = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"]
        )
        self.assertFalse(res2["succeeded"])
        self.assertEqual(env["harness"].clear_api_call_count, 1)
        assert_full_clean_state(bm)
