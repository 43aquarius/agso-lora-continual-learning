"""Phase 2.5.5-R3.1.4 Section 10: Strict LIFO & Cleanup Transaction Regression on R3.1.4 Diagnostics."""

from __future__ import annotations

import threading
import unittest
from typing import List

from diagnostics.cleanup_state_machine import (
    CleanupState,
    LockOrderViolationError,
    LockReleaseOrderError,
    OrderedRLock,
    StateMachineOwnershipError,
    held_lock_stack_snapshot,
)
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import (
    assert_all_gates_unblocked,
    assert_all_locks_released,
    assert_all_threads_exited,
)


class _FaultyRLock:
    def __init__(self) -> None:
        self._inner = threading.RLock()
        self.fail_next_release = False

    def acquire(self, *args, **kwargs) -> bool:
        return self._inner.acquire(*args, **kwargs)

    def release(self) -> None:
        if self.fail_next_release:
            self.fail_next_release = False
            raise OSError("r314_injected_underlying_release_error")
        self._inner.release()


class TestR313LifoAndCleanupRegression(unittest.TestCase):
    """Full regression of R3.1.3 LIFO invariants and R3.1.2/R3.1.3 cleanup transaction safety on R3.1.4."""

    def test_01_lifo_non_top_release_rejected_before_underlying_release(self) -> None:
        l1 = OrderedRLock(level=1, name="reg_L1")
        l2 = OrderedRLock(level=2, name="reg_L2")
        l1.acquire()
        l1.acquire()
        l2.acquire()
        snap = held_lock_stack_snapshot()
        with self.assertRaises(LockReleaseOrderError):
            l1.release()
        self.assertEqual(held_lock_stack_snapshot(), snap)
        self.assertEqual(l1.recursion_depth_for_current_thread(), 2)
        self.assertEqual(l2.recursion_depth_for_current_thread(), 1)
        l2.release()
        l1.release()
        l1.release()
        self.assertEqual(held_lock_stack_snapshot(), [])

    def test_02_underlying_release_failure_preserves_stack_and_cross_thread_rejected(self) -> None:
        l1 = OrderedRLock(level=1, name="reg_fault_L1")
        faulty = _FaultyRLock()
        object.__setattr__(l1, "_lock", faulty)
        l1.acquire()
        snap = held_lock_stack_snapshot()

        # Cross-thread release rejected with RuntimeError (not LockReleaseOrderError)
        other_exc: List[Exception] = []
        t = threading.Thread(target=lambda: other_exc.append(self._capture_release(l1)))
        t.start()
        assert_all_threads_exited([t], timeout=5.0)
        self.assertIsInstance(other_exc[0], RuntimeError)
        self.assertNotIsInstance(other_exc[0], LockReleaseOrderError)

        # Underlying release failure preserves stack
        faulty.fail_next_release = True
        with self.assertRaises(OSError):
            l1.release()
        self.assertEqual(held_lock_stack_snapshot(), snap)
        l1.release()
        self.assertEqual(held_lock_stack_snapshot(), [])

    @staticmethod
    def _capture_release(lk: OrderedRLock) -> Exception:
        try:
            lk.release()
            return AssertionError("unexpectedly succeeded")
        except Exception as exc:
            return exc

    def test_03_reverse_acquire_order_rejected(self) -> None:
        l1 = OrderedRLock(level=1, name="rev_L1")
        l2 = OrderedRLock(level=2, name="rev_L2")
        with l2.hold():
            with self.assertRaises(LockOrderViolationError):
                l1.acquire(timeout=0.1)
        self.assertEqual(held_lock_stack_snapshot(), [])

    def test_04_lock_timeout_isolation_and_illegal_transition_block_clear(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]
        in_cs = threading.Event()
        b_done = threading.Event()
        observed: List[object] = []
        b_status: List[str] = []

        tok, _ = bm.acquire_authorization("cuda:0")

        def hook() -> None:
            in_cs.set()
            self.assertTrue(b_done.wait(timeout=5.0))
            observed.append(bm.state_machine.state)

        def competitor() -> None:
            self.assertTrue(in_cs.wait(timeout=5.0))
            r = safe_clear_cublas_workspaces_v3(
                boundary_manager=bm,
                token=tok,
                device_str="cuda:0",
                backend=env["backend"],
                lock_timeout=0.02,
            )
            b_status.append(r["status"])
            b_done.set()

        tb = threading.Thread(target=competitor)
        tb.start()
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=hook,
        )
        assert_all_threads_exited([tb], timeout=5.0)
        self.assertEqual(b_status, ["REFUSED_LOCK_TIMEOUT"])
        self.assertEqual(observed, [CleanupState.CRITICAL_SECTION])
        self.assertTrue(res["succeeded"])
        self.assertEqual(harness.clear_api_call_count, 1)

        # Illegal transition inside CS blocks clear_fn (0 additional calls)
        tok2, _ = bm.acquire_authorization("cuda:0")
        res2 = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok2,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=lambda: bm.state_machine.abort("injected_abort"),
        )
        self.assertFalse(res2["executed"])
        self.assertEqual(harness.clear_api_call_count, 1)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)

    def test_05_token_revocation_replay_worker_timeout_and_fi15_split(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        wr = env["worker_registry"]
        harness = env["harness"]

        # Token revocation blocks clear
        tok, _ = bm.acquire_authorization("cuda:0")
        bm.revoke_token_if_active(tok, reason="test_revoke")
        r_rev = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertFalse(r_rev["executed"])
        self.assertEqual(harness.clear_api_call_count, 0)

        # Worker join timeout blocks authorization
        started = threading.Event()
        gate = threading.Event()
        wid, _ = wr.start_managed_worker(target=lambda: (started.set(), gate.wait(5.0)), name="r314_reg_w")
        started.wait(5.0)
        try:
            jr = wr.join_worker(wid, timeout=0.02)
            self.assertTrue(jr.is_alive)
            tok_w, audit_w = bm.acquire_authorization("cuda:0")
            self.assertIsNone(tok_w)
            self.assertFalse(audit_w["granted"])
        finally:
            gate.set()
            wr.join_worker(wid, timeout=5.0)

        # FI-15: clear API exception records call_count==1, succeeded_count==0
        harness.api_exception = RuntimeError("fi15_r314_boom")
        tok3, _ = bm.acquire_authorization("cuda:0")
        r_fi15 = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok3,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertTrue(r_fi15["clear_api_invoked"])
        self.assertFalse(r_fi15["succeeded"])
        self.assertEqual(harness.clear_api_call_count, 1)
        self.assertEqual(harness.clear_api_succeeded_count, 0)
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)

        # Replay of consumed token refused
        harness.api_exception = None
        r_rep = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok3,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertFalse(r_rep["executed"])
        self.assertEqual(harness.clear_api_call_count, 1)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)


if __name__ == "__main__":
    unittest.main()
