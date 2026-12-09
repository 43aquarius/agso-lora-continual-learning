"""R3.1.7 Cross-Component Security & Exception/Transaction Recovery Suite (16 cases covering Task D)."""

from __future__ import annotations

import threading
import unittest

from diagnostics.cleanup_state_machine import CleanupState, CleanupStateMachine, OrderedRLock
from diagnostics.stream_registry import InternalCleanupCapability, ManagedStreamRegistry, StreamAdmissionError
from diagnostics.worker_registry import ManagedWorkerRegistry, WorkerAdmissionError, WorkerExitState
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from diagnostics.workspace_clear_authorization import (
    TransactionAdmissionError,
    TransactionCoordinator,
    WorkspaceClearBoundaryManager,
)
from tests._helpers import (
    FaultyStreamDouble,
    FaultyTxDouble,
    FaultyWorkerDouble,
    SynchronizedTestBackend,
    assert_full_clean_state,
)


class TestCrossComponentSecurity(unittest.TestCase):
    def test_01_boundary_manager_rejects_duck_typed_worker_double(self) -> None:
        with self.assertRaises(TypeError):
            WorkspaceClearBoundaryManager(FaultyWorkerDouble(), ManagedStreamRegistry(), TransactionCoordinator())  # type: ignore[arg-type]

    def test_02_boundary_manager_rejects_duck_typed_stream_double(self) -> None:
        with self.assertRaises(TypeError):
            WorkspaceClearBoundaryManager(ManagedWorkerRegistry(), FaultyStreamDouble(), TransactionCoordinator())  # type: ignore[arg-type]

    def test_03_boundary_manager_rejects_duck_typed_tx_double(self) -> None:
        with self.assertRaises(TypeError):
            WorkspaceClearBoundaryManager(ManagedWorkerRegistry(), ManagedStreamRegistry(), FaultyTxDouble())  # type: ignore[arg-type]

    def test_04_all_six_security_classes_reject_subclassing(self) -> None:
        for cls in (
            ManagedWorkerRegistry,
            ManagedStreamRegistry,
            InternalCleanupCapability,
            TransactionCoordinator,
            WorkspaceClearBoundaryManager,
            CleanupStateMachine,
        ):
            with self.assertRaises(TypeError):
                type(f"Evil_{cls.__name__}", (cls,), {})

    def test_05_boundary_manager_immutable_component_references(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        for attr in ("_coord_lock", "_state_machine", "state_machine", "worker_registry", "stream_registry", "tx_coordinator"):
            with self.assertRaises(AttributeError):
                setattr(bm, attr, object())
            with self.assertRaises(AttributeError):
                delattr(bm, attr)
        assert_full_clean_state(bm)

    def test_06_state_machine_rejects_arbitrary_state_and_history_tamper(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        for attr in ("_state", "_history", "_corrupted", "_owner_lock"):
            with self.assertRaises(AttributeError):
                setattr(bm.state_machine, attr, "POISON")
            with self.assertRaises(AttributeError):
                delattr(bm.state_machine, attr)
        assert_full_clean_state(bm)

    def test_07_tx_coordinator_rejects_bypass_and_history_tamper(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok, _ = bm.acquire_authorization("cuda:0")
        with self.assertRaises(TransactionAdmissionError):
            bm.tx_coordinator.begin_transaction()
        with self.assertRaises(TypeError):
            bm.tx_coordinator.begin_transaction(bypass_admission_for_test=True)  # type: ignore[call-arg]
        with self.assertRaises(AttributeError):
            setattr(bm.tx_coordinator, "_history", ("FORGED",))
        bm.revoke_active_boundary("done")
        assert_full_clean_state(bm)

    def test_08_stream_registry_blocks_all_external_mutations_when_gate_closed(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s0", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        tok, _ = bm.acquire_authorization("cuda:0")
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.register_stream("s1", object(), device_str="cuda:0")
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.replace_stream("s0", object(), device_str="cuda:0")
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.unregister_stream("s0")
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.update_stream_capture_probe("s0", lambda: False)
        with self.assertRaises(StreamAdmissionError):
            bm.stream_registry.set_unmanaged_external_streams_possible(True)
        bm.revoke_active_boundary("done")
        assert_full_clean_state(bm)

    def test_09_holding_coord_lock_grants_no_injection_or_bypass(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_hl", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        with bm._coord_lock.hold():
            with self.assertRaises(AttributeError):
                bm.state_machine._state = CleanupState.CLEARING
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry._atomic_unregister_under_coordinator_lock("s_hl")
            with self.assertRaises(AttributeError):
                bm.worker_registry._workers = {}
        assert_full_clean_state(bm)

    def test_10_active_transaction_blocks_authorization_fail_closed(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tx = bm.tx_coordinator.begin_transaction()
        tok, _ = bm.acquire_authorization("cuda:0")
        self.assertIsNone(tok)
        bm.tx_coordinator.end_transaction(tx)
        assert_full_clean_state(bm)

    def test_11_unmanaged_external_streams_possible_blocks_clear_fail_closed(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=True)
        bm = env["boundary_manager"]
        tok, _ = bm.acquire_authorization("cuda:0")
        self.assertIsNone(tok)
        assert_full_clean_state(bm)

    def test_12_capturing_stream_blocks_clear_fail_closed(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_cap", object(), device_str="cuda:0", is_capturing_fn=lambda: True)
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"]
        )
        self.assertFalse(res["succeeded"])
        self.assertEqual(env["harness"].clear_api_call_count, 0)
        assert_full_clean_state(bm)

    def test_13_missing_capture_probe_blocks_clear_fail_closed(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_unk", object(), device_str="cuda:0")
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm, token=tok, device_str="cuda:0", backend=env["backend"]
        )
        self.assertFalse(res["succeeded"])
        self.assertEqual(env["harness"].clear_api_call_count, 0)
        assert_full_clean_state(bm)

    def test_14_clear_api_exception_recovers_cleanly_and_subsequent_clear_succeeds(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok1, _ = bm.acquire_authorization("cuda:0")
        bad_backend = SynchronizedTestBackend(env["backend"], on_clear_raise=RuntimeError("cuda_err"))
        res1 = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm, token=tok1, device_str="cuda:0", backend=bad_backend  # type: ignore[arg-type]
        )
        self.assertFalse(res1["succeeded"])
        assert_full_clean_state(bm)

        # Subsequent legitimate clear succeeds cleanly
        tok2, _ = bm.acquire_authorization("cuda:0")
        res2 = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm, token=tok2, device_str="cuda:0", backend=env["backend"]
        )
        self.assertTrue(res2["succeeded"])
        self.assertEqual(env["harness"].clear_api_call_count, 1)
        assert_full_clean_state(bm)

    def test_15_ordered_rlock_strict_lifo_and_level_inversion_rejected(self) -> None:
        l1 = OrderedRLock(level=1, name="L1")
        l2 = OrderedRLock(level=2, name="L2")
        with l2.hold():
            with self.assertRaises(Exception):
                with l1.hold():
                    pass
        # Valid L1 -> L2 with reentrancy succeeds
        with l1.hold():
            with l1.hold():
                with l2.hold():
                    pass

    def test_16_worker_join_exception_and_recovery_keep_history_consistent(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        wid, th = bm.worker_registry.start_managed_worker(lambda: (_ for _ in ()).throw(ValueError("boom")), name="w_v")
        jres = bm.worker_registry.join_worker(wid, timeout=2.0)
        th.join(timeout=2.0)
        self.assertEqual(jres.exit_state, WorkerExitState.JOINED_WITH_EXCEPTION)
        tok, _ = bm.acquire_authorization("cuda:0")
        self.assertIsNone(tok)
        assert_full_clean_state(bm)
