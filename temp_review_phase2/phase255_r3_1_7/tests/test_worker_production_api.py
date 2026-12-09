"""R3.1.7 WorkerRegistry Production API & Injection Attacks (12 attack cases)."""

from __future__ import annotations

import inspect
import threading
import unittest

from diagnostics.worker_registry import ManagedWorkerRegistry, WorkerAdmissionError, WorkerExitState
from diagnostics.workspace_clear_adapter import make_v3_env
from tests._helpers import assert_full_clean_state


class TestWorkerProductionApi(unittest.TestCase):
    def test_01_join_fn_override_removed_from_signature(self) -> None:
        sig = inspect.signature(ManagedWorkerRegistry.join_worker)
        self.assertNotIn("join_fn_override", sig.parameters)
        for p in sig.parameters:
            self.assertNotIn("override", p)
            self.assertNotIn("hook", p)
            self.assertNotIn("bypass", p)
            self.assertNotIn("test", p)
        self.assertNotIn(inspect.Parameter.VAR_KEYWORD, [p.kind for p in sig.parameters.values()])

    def test_02_passing_join_fn_override_raises_type_error(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        wid, th = bm.worker_registry.start_managed_worker(lambda: None, name="w_join_ov")
        with self.assertRaises(TypeError):
            bm.worker_registry.join_worker(wid, timeout=1.0, join_fn_override=lambda t, to: None)  # type: ignore[call-arg]
        res = bm.worker_registry.join_worker(wid, timeout=2.0)
        th.join(timeout=2.0)
        self.assertEqual(res.exit_state, WorkerExitState.JOINED_SUCCESSFULLY)
        assert_full_clean_state(bm)

    def test_03_all_legacy_inject_methods_absent(self) -> None:
        wr = ManagedWorkerRegistry()
        for name in (
            "inject_unknown_state",
            "inject_inconsistent_state",
            "inject_missing_exception_info",
            "force_unregister_worker_unsafe",
            "set_state",
            "reset_state",
        ):
            self.assertFalse(hasattr(wr, name), f"Forbidden method {name} still exists")

    def test_04_subclassing_blocked(self) -> None:
        with self.assertRaises(TypeError):
            type("EvilWorkerRegistry", (ManagedWorkerRegistry,), {})

    def test_05_protected_attributes_cannot_be_overwritten_or_deleted(self) -> None:
        wr = ManagedWorkerRegistry()
        for attr in ("_lock", "_coordinator", "_workers", "_state_trusted", "_admission_blocked", "_block_reason", "_version", "_initialized"):
            with self.assertRaises(AttributeError):
                setattr(wr, attr, "TAMPERED")
            with self.assertRaises(AttributeError):
                delattr(wr, attr)

    def test_06_real_thread_join_executed_and_timeout_fail_closed(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        gate = threading.Event()
        wid, th = bm.worker_registry.start_managed_worker(lambda: gate.wait(timeout=2.0), name="w_timeout")
        try:
            res = bm.worker_registry.join_worker(wid, timeout=0.05)
            self.assertEqual(res.exit_state, WorkerExitState.ALIVE)
            self.assertTrue(res.is_alive)
            self.assertFalse(bm.worker_registry.inspect_state()["all_workers_safe"])
            tok, audit = bm.acquire_authorization("cuda:0")
            self.assertIsNone(tok)
            self.assertIsNotNone(audit.get("reason"))
        finally:
            gate.set()
            res2 = bm.worker_registry.join_worker(wid, timeout=2.0)
            th.join(timeout=2.0)
        self.assertEqual(res2.exit_state, WorkerExitState.JOINED_SUCCESSFULLY)
        assert_full_clean_state(bm)

    def test_07_worker_exception_captured_and_blocks_cleanup(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]

        def _fail() -> None:
            raise RuntimeError("worker_boom")

        wid, th = bm.worker_registry.start_managed_worker(_fail, name="w_exc")
        res = bm.worker_registry.join_worker(wid, timeout=2.0)
        th.join(timeout=2.0)
        self.assertEqual(res.exit_state, WorkerExitState.JOINED_WITH_EXCEPTION)
        self.assertEqual(res.worker_exception_type, "RuntimeError")
        tok, _ = bm.acquire_authorization("cuda:0")
        self.assertIsNone(tok)
        assert_full_clean_state(bm)

    def test_08_closed_gate_blocks_new_worker_start(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok, _ = bm.acquire_authorization("cuda:0")
        self.assertIsNotNone(tok)
        with self.assertRaises(WorkerAdmissionError):
            bm.worker_registry.start_managed_worker(lambda: None, name="w_blocked")
        bm.revoke_active_boundary("done")
        assert_full_clean_state(bm)

    def test_09_unknown_worker_id_join_returns_unknown_fail_closed(self) -> None:
        wr = ManagedWorkerRegistry()
        res = wr.join_worker("nonexistent_wid", timeout=0.1)
        self.assertEqual(res.exit_state, WorkerExitState.UNKNOWN)

    def test_10_holding_coord_lock_does_not_enable_worker_injection(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        with bm._coord_lock.hold():
            with self.assertRaises(AttributeError):
                setattr(bm.worker_registry, "_workers", {})
            with self.assertRaises(AttributeError):
                getattr(bm.worker_registry, "inject_unknown_state")()
        assert_full_clean_state(bm)

    def test_11_start_managed_worker_has_no_bypass_params(self) -> None:
        sig = inspect.signature(ManagedWorkerRegistry.start_managed_worker)
        for p in sig.parameters:
            self.assertNotIn("bypass", p)
            self.assertNotIn("override", p)
            self.assertNotIn("hook", p)

    def test_12_legitimate_worker_lifecycle_and_clear_succeed(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        wid, th = bm.worker_registry.start_managed_worker(lambda: None, name="w_ok")
        res = bm.worker_registry.join_worker(wid, timeout=2.0)
        th.join(timeout=2.0)
        self.assertEqual(res.exit_state, WorkerExitState.JOINED_SUCCESSFULLY)
        tok, _ = bm.acquire_authorization("cuda:0")
        self.assertIsNotNone(tok)
        bm.revoke_active_boundary("ok")
        assert_full_clean_state(bm)
