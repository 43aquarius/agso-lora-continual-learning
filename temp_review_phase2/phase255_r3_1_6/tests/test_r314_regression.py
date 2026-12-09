"""R3.1.6 Sections 10.2-10.4 & A14: R3.1.4 owner lock, BM refs, OrderedRLock LIFO, and cleanup transaction regression."""

from __future__ import annotations

import unittest
from diagnostics.cleanup_state_machine import (
    CleanupState,
    CleanupStateMachine,
    LockReleaseOrderError,
    OrderedRLock,
    OwnerLockBindingError,
)
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import assert_all_gates_unblocked, assert_all_locks_released


class TestR314Regression(unittest.TestCase):
    def test_r314_and_lifo_and_cleanup_preserved(self) -> None:
        with self.assertRaises(OwnerLockBindingError):
            CleanupStateMachine()
        self.assertFalse(hasattr(CleanupStateMachine, "bind_owner_lock"))

        l1, l2 = OrderedRLock(1, "L1"), OrderedRLock(2, "L2")
        l1.acquire()
        l2.acquire()
        with self.assertRaises(LockReleaseOrderError):
            l1.release()
        l2.release()
        l1.release()

        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        for attr in ("_coord_lock", "coord_lock", "_state_machine", "state_machine"):
            with self.assertRaises(AttributeError):
                setattr(bm, attr, object())

        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"]
        )
        self.assertTrue(res["succeeded"])
        # Replay blocked
        res2 = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"]
        )
        self.assertFalse(res2["succeeded"])
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)
