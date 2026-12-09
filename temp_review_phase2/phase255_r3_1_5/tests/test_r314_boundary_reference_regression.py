"""R3.1.5 Sections 11.2-11.4 & A12: BoundaryManager Ref Immutability, Strict LIFO, and Cleanup Transaction Regression."""

from __future__ import annotations

import threading
import unittest

from diagnostics.cleanup_state_machine import (
    CleanupState,
    LockOrderViolationError,
    LockReleaseOrderError,
    OrderedRLock,
)
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import assert_all_gates_unblocked, assert_all_locks_released


class TestR314BoundaryReferenceRegression(unittest.TestCase):
    def test_boundary_manager_refs_immutable(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        orig_lock = bm.coord_lock
        orig_sm = bm.state_machine
        self.assertIs(orig_sm.owner_lock, orig_lock)

        for attr in ("_coord_lock", "coord_lock", "_state_machine", "state_machine"):
            with self.assertRaises(AttributeError):
                setattr(bm, attr, object())
            with self.assertRaises(AttributeError):
                delattr(bm, attr)

        self.assertIs(bm.coord_lock, orig_lock)
        self.assertIs(bm.state_machine, orig_sm)

    def test_ordered_rlock_strict_lifo_and_reverse_acquire(self) -> None:
        l1 = OrderedRLock(level=1, name="reg_L1")
        l2 = OrderedRLock(level=2, name="reg_L2")
        l1.acquire()
        l2.acquire()
        with self.assertRaises(LockReleaseOrderError):
            l1.release()
        l2.release()
        l1.release()

        l2.acquire()
        with self.assertRaises(LockOrderViolationError):
            l1.acquire()
        l2.release()

        # Cross-thread release rejected
        l1.acquire()
        err = []

        def _other() -> None:
            try:
                l1.release()
            except RuntimeError as exc:
                err.append(exc)

        t = threading.Thread(target=_other)
        t.start()
        t.join(timeout=5.0)
        l1.release()
        self.assertEqual(len(err), 1)

    def test_token_revocation_replay_and_fi15_api_exception_split(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]

        # Token revocation blocks clear
        tok1, _ = bm.acquire_authorization("cuda:0")
        bm.revoke_active_boundary("revoked_by_test")
        res1 = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok1, device_str="cuda:0", backend=env["backend"])
        self.assertFalse(res1["succeeded"])
        self.assertEqual(harness.clear_api_call_count, 0)

        # FI-15 split on clear API exception
        env2 = make_v3_env(unmanaged_external_streams_possible=False)
        bm2 = env2["boundary_manager"]
        h2 = env2["harness"]
        h2.api_exception = RuntimeError("api_boom")
        tok2, _ = bm2.acquire_authorization("cuda:0")
        res2 = safe_clear_cublas_workspaces_v3(boundary_manager=bm2, token=tok2, device_str="cuda:0", backend=env2["backend"])
        self.assertTrue(res2["clear_api_invoked"])
        self.assertFalse(res2["succeeded"])
        self.assertEqual(h2.clear_api_call_count, 1)
        self.assertEqual(h2.clear_api_succeeded_count, 0)
        self.assertEqual(bm2.state_machine.state, CleanupState.IDLE)

        # Token replay blocked
        res3 = safe_clear_cublas_workspaces_v3(boundary_manager=bm2, token=tok2, device_str="cuda:0", backend=env2["backend"])
        self.assertFalse(res3["succeeded"])
        self.assertEqual(h2.clear_api_call_count, 1)
        assert_all_locks_released(bm2)
        assert_all_gates_unblocked(bm2)
