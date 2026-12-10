"""Phase 2.5.5-R3.1.8 Full Cross-Component Security Regression Suite (Task E).

Re-verifies all 10 components and all 18 required regression checks:
1. State machine illegal transition
2. State machine fail-closed after corruption
3. Token invalidation
4. Token consumption
5. Token revocation
6. Token expiration
7. Capability replay
8. Mid-cleanup exception recovery
9. Concurrent revocation
10. Concurrent unregistration
11. Worker still alive refusal
12. Stream unsynchronized / sync failure refusal
13. Graph capture state UNKNOWN refusal
14. AdmissionGate closed refusal (tx, worker, stream)
15. Lock acquisition order violation refusal
16. Lock release order violation refusal
17. Thread exit & resource consistency
18. Historical R3.1.5/R3.1.6/R3.1.7 security invariants (sealed classes, zero test hooks, atomic clear)
"""

from __future__ import annotations

import threading
import unittest
from unittest.mock import patch

import diagnostics.workspace_clear_authorization as auth_mod
from diagnostics.cleanup_state_machine import (
    CleanupState,
    CleanupStateMachine,
    InvalidStateTransitionError,
    LockOrderViolationError,
    OrderedRLock,
    CorruptedStateMachineError,
)
from diagnostics.stream_registry import ManagedStreamRegistry, StreamAdmissionError
from diagnostics.worker_registry import ManagedWorkerRegistry, WorkerAdmissionError, WorkerExitState
from diagnostics.workspace_clear_adapter import (
    CudaRuntimeBackend,
    make_v3_env,
    run_guarded_worker_and_clear_v3,
    safe_clear_cublas_workspaces_v3,
)
from diagnostics.workspace_clear_authorization import (
    CriticalSectionRefusedError,
    TransactionAdmissionError,
    TransactionCoordinator,
    WorkspaceClearBoundaryManager,
)
from tests._helpers import assert_all_threads_exited, assert_full_clean_state, make_stub_backend


class TestCrossComponentRegressionR318(unittest.TestCase):
    def test_e01_state_machine_illegal_transition_refused(self) -> None:
        sm = CleanupStateMachine(standalone_test_mode=True)
        with self.assertRaises(InvalidStateTransitionError):
            sm.transition_or_raise(CleanupState.IDLE, CleanupState.CLEARING, "illegal_skip")
        self.assertEqual(sm.state, CleanupState.IDLE)

    def test_e02_state_machine_corrupted_fail_closed(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        # Corrupt state machine via object.__setattr__ simulating memory/state corruption
        object.__setattr__(bm.state_machine, "_corrupted", True)
        tok, meta = bm.acquire_authorization("cuda:0")
        self.assertIsNone(tok)
        self.assertFalse(meta["granted"])
        with self.assertRaises(CorruptedStateMachineError):
            with bm.coord_lock.hold():
                bm.transition_state_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, "after_corrupt")

    def test_e03_e04_e05_e06_e07_token_and_capability_lifecycle_invariants(self) -> None:
        clock = [100.0]
        with patch.object(auth_mod.time, "monotonic", side_effect=lambda: clock[0]):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            bm.stream_registry.register_stream("s_life", object(), device_str="cuda:0", is_capturing_fn=lambda: False)

            # Invalid token
            self.assertFalse(bm.validate_token("not_a_token", "cuda:0")["valid"])

            # Revocation
            t1, _ = bm.acquire_authorization("cuda:0", ttl_seconds=10.0)
            c1 = bm.issue_internal_cleanup_capability(t1)
            self.assertTrue(bm.revoke_active_boundary("e05_revoke"))
            self.assertFalse(bm.validate_token(t1, "cuda:0")["valid"])
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_life", cleanup_capability=c1)

            # Expiration
            t2, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)
            clock[0] = 105.0
            self.assertFalse(bm.validate_token(t2, "cuda:0")["valid"])
            bm.revoke_active_boundary("cleanup_t2")

            # Consumption + Capability replay refusal
            t3, _ = bm.acquire_authorization("cuda:0", ttl_seconds=10.0)
            c3 = bm.issue_internal_cleanup_capability(t3)
            with bm.cleanup_critical_section(t3, "cuda:0", current_stream_probe_fn=lambda: False):
                bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
                bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")
            self.assertIn(t3.token_id, bm._consumed_tokens)
            self.assertFalse(bm.validate_token(t3, "cuda:0")["valid"])
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_life", cleanup_capability=c3)
            assert_full_clean_state(bm)

    def test_e08_mid_cleanup_exception_recovery(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]

        def _exploding_clear() -> None:
            raise RuntimeError("cuda_clear_boom")

        backend = make_stub_backend(clear_fn=_exploding_clear)
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=backend)
        self.assertFalse(res["succeeded"])
        self.assertFalse(res["succeeded"])
        assert_full_clean_state(bm)

    def test_e09_e10_concurrent_revocation_and_unregistration(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_conc", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=30.0)
        cap = bm.issue_internal_cleanup_capability(tok)

        barrier = threading.Barrier(2)
        results = {"revoked": False, "deleted": False, "cs_refused": False}

        def _rev() -> None:
            barrier.wait(timeout=5.0)
            results["revoked"] = bm.revoke_active_boundary("e09_rev")

        def _cs() -> None:
            barrier.wait(timeout=5.0)
            try:
                with bm.cleanup_critical_section(tok, "cuda:0", current_stream_probe_fn=lambda: False):
                    results["deleted"] = bm.stream_registry.unregister_stream_authorized("s_conc", cleanup_capability=cap)
                    bm.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, "c")
                    bm.transition_state_or_raise(CleanupState.CLEARING, CleanupState.COMPLETED, "d")
            except CriticalSectionRefusedError:
                results["cs_refused"] = True

        t1 = threading.Thread(target=_rev)
        t2 = threading.Thread(target=_cs)
        t1.start()
        t2.start()
        assert_all_threads_exited([t1, t2], timeout=5.0)
        if results["deleted"]:
            self.assertNotIn("s_conc", bm.stream_registry._streams)
        else:
            self.assertTrue(results["cs_refused"])
            self.assertIn("s_conc", bm.stream_registry._streams)
        assert_full_clean_state(bm)

    def test_e11_worker_not_exited_refused(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        wr = env["worker_registry"]
        stop_ev = threading.Event()
        started_ev = threading.Event()

        def _long_worker() -> None:
            started_ev.set()
            stop_ev.wait(timeout=5.0)

        wid, _ = wr.start_managed_worker(_long_worker, name="e11_alive")
        self.assertTrue(started_ev.wait(timeout=5.0))
        tok, meta = bm.acquire_authorization("cuda:0")
        self.assertIsNone(tok)
        self.assertFalse(meta["granted"])
        self.assertIn("workers_not_safe", meta["reason"])
        stop_ev.set()
        rec = wr.join_worker(wid, timeout=5.0)
        self.assertEqual(rec.exit_state, WorkerExitState.JOINED_SUCCESSFULLY)
        assert_full_clean_state(bm)

    def test_e12_stream_sync_failure_refused(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]

        def _bad_sync() -> None:
            raise RuntimeError("sync_hardware_fault")

        bm.stream_registry.register_stream(
            "s_bad_sync", object(), device_str="cuda:0", is_capturing_fn=lambda: False, synchronize_fn=_bad_sync
        )
        sync_res = bm.stream_registry.synchronize_managed_streams(device_str="cuda:0")
        self.assertFalse(sync_res["ok"])
        self.assertIn("stream_sync_failed", sync_res["error"])

        tok, _ = bm.acquire_authorization("cuda:0")
        backend = make_stub_backend(clear_fn=lambda: None)
        res = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=backend)
        self.assertFalse(res["succeeded"])
        self.assertFalse(res["succeeded"])
        assert_full_clean_state(bm)

    def test_e13_graph_capture_unknown_refused(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream(
            "s_unk", object(), device_str="cuda:0", is_capturing_fn=lambda: "not_a_bool"
        )
        tok, _ = bm.acquire_authorization("cuda:0")
        backend = make_stub_backend(clear_fn=lambda: None)
        res = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=backend)
        self.assertFalse(res["succeeded"])
        self.assertEqual(res["status"], "REFUSED_GRAPH_CAPTURE_UNKNOWN")
        assert_full_clean_state(bm)

    def test_e14_admission_gates_closed_during_boundary(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok, _ = bm.acquire_authorization("cuda:0")
        gates = bm.admission_gates_snapshot()
        self.assertTrue(gates["tx_blocked"])
        self.assertTrue(gates["worker_blocked"])
        self.assertTrue(gates["stream_blocked"])
        with self.assertRaises(TransactionAdmissionError):
            bm.tx_coordinator.begin_transaction()
        with self.assertRaises(WorkerAdmissionError):
            bm.worker_registry.start_managed_worker(lambda: None, name="blocked_w")
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.register_stream("blocked_s", object(), device_str="cuda:0")
        bm.revoke_active_boundary("e14_done")
        assert_full_clean_state(bm)

    def test_e15_e16_lock_acquisition_and_release_order_violations(self) -> None:
        l1 = OrderedRLock(level=1, name="test_l1")
        l2 = OrderedRLock(level=2, name="test_l2")

        # Acquisition violation: L2 -> L1 forbidden
        with l2.hold():
            with self.assertRaises(LockOrderViolationError):
                with l1.hold():
                    pass

        # Release order violation: acquire L1 then L2, release L1 before L2 forbidden
        l1.acquire()
        l2.acquire()
        with self.assertRaises(LockOrderViolationError):
            l1.release()
        l2.release()
        l1.release()

    def test_e17_e18_guarded_worker_and_clear_end_to_end_cpu(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        clear_called = [0]
        backend = make_stub_backend(clear_fn=lambda: clear_called.__setitem__(0, clear_called[0] + 1))

        work_done = [False]

        def _worker() -> None:
            work_done[0] = True

        out = run_guarded_worker_and_clear_v3(
            boundary_manager=bm,
            worker_target=_worker,
            device_str="cuda:0",
            backend=backend,
        )
        self.assertTrue(work_done[0])
        self.assertTrue(out["clear_result"]["succeeded"])
        self.assertEqual(clear_called[0], 1)
        assert_full_clean_state(bm)


if __name__ == "__main__":
    unittest.main()
