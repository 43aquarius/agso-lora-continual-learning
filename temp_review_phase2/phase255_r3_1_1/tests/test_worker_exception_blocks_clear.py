"""Tests for Problem C: Errored worker MUST block cleanup (Before R3.1 vs After R3.1.1)."""

from __future__ import annotations

import unittest

from diagnostics.worker_registry import WorkerExitState
from diagnostics.workspace_clear_adapter import (
    make_v3_env,
    run_guarded_worker_and_clear_v3,
    safe_clear_cublas_workspaces_v3,
)
from tests._helpers import assert_all_locks_released, load_r31_diagnostics, make_r31_backend


class TestWorkerExceptionBlocksClear(unittest.TestCase):
    def test_errored_and_joined_worker_blocks_authorization_and_clear(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        wr = env["worker_registry"]
        harness = env["harness"]

        def _boom() -> None:
            raise RuntimeError("cuda_worker_kernel_fault")

        wid, _ = wr.start_managed_worker(_boom, name="errored_worker")
        jres = wr.join_worker(wid, timeout=5.0)
        self.assertFalse(jres.is_alive)
        self.assertEqual(jres.exit_state, WorkerExitState.JOINED_WITH_EXCEPTION)
        self.assertIsNotNone(jres.worker_exception_type)

        state = wr.inspect_state()
        self.assertFalse(state["all_workers_safe"])
        self.assertIn(wid, [w["worker_id"] for w in state["errored_workers"]])

        token, auth = bm.acquire_authorization("cuda:0")
        self.assertIsNone(token)
        self.assertFalse(auth["granted"])
        self.assertEqual(harness.clear_api_call_count, 0)
        assert_all_locks_released(bm)

    def test_guarded_worker_exception_refuses_clear(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]

        res = run_guarded_worker_and_clear_v3(
            boundary_manager=bm,
            worker_target=lambda: (_ for _ in ()).throw(ValueError("bad_grad")),
            join_timeout=5.0,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertFalse(res["passed"])
        self.assertEqual(res["worker_join_result"]["exit_state"], WorkerExitState.JOINED_WITH_EXCEPTION.value)
        self.assertEqual(harness.clear_api_call_count, 0)
        assert_all_locks_released(bm)

    def test_normal_worker_allows_clear_once(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]

        res = run_guarded_worker_and_clear_v3(
            boundary_manager=bm,
            worker_target=lambda: None,
            join_timeout=5.0,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertTrue(res["passed"])
        self.assertEqual(res["worker_join_result"]["exit_state"], WorkerExitState.JOINED_SUCCESSFULLY.value)
        self.assertEqual(harness.clear_api_call_count, 1)
        assert_all_locks_released(bm)

    def test_differential_before_r31_vs_after_r311_errored_worker(self) -> None:
        """Section 9.C differential proof:
        In R3.1, inspect_state() set all_joined=True even when a worker exited with
        an unhandled exception (after join), so BoundaryManager authorized cleanup!
        In R3.1.1, explicit WorkerExitState.JOINED_WITH_EXCEPTION sets all_workers_safe=False
        and refuses authorization with clear_api_call_count == 0.
        """
        r31 = load_r31_diagnostics()
        old_wr = r31["worker_registry"].ManagedWorkerRegistry()
        old_tx = r31["workspace_clear_authorization"].TransactionCoordinator()
        old_sr = r31["stream_registry"].ManagedStreamRegistry()
        old_bm = r31["workspace_clear_authorization"].WorkspaceClearBoundaryManager(old_wr, old_sr, old_tx)
        old_backend, old_calls = make_r31_backend(r31)

        old_wid, _ = old_wr.start_managed_worker(
            lambda: (_ for _ in ()).throw(RuntimeError("r31_worker_crash")),
            name="r31_crashed_worker",
        )
        old_wr.join_worker(old_wid, timeout=5.0)
        old_state = old_wr.inspect_state()
        # Defect C in R3.1: errored_workers is non-empty, yet all_joined is True and authorization succeeds!
        self.assertIn(old_wid, [w["worker_id"] for w in old_state["errored_workers"]])
        self.assertTrue(old_state["all_joined"])
        old_tok, old_auth = old_bm.acquire_authorization("cuda:0")
        self.assertTrue(old_auth["granted"], "Expected R3.1 defect: errored worker still authorized")
        old_res = r31["workspace_clear_adapter"].safe_clear_cublas_workspaces_v2(
            boundary_manager=old_bm,
            token=old_tok,
            device_str="cuda:0",
            backend=old_backend,
        )
        self.assertTrue(old_res["executed"])
        self.assertEqual(old_calls["clear"], 1)

        # In R3.1.1: same errored worker is classified JOINED_WITH_EXCEPTION and blocks clear
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        wr = env["worker_registry"]
        harness = env["harness"]
        wid, _ = wr.start_managed_worker(
            lambda: (_ for _ in ()).throw(RuntimeError("r311_worker_crash")),
            name="r311_crashed_worker",
        )
        wr.join_worker(wid, timeout=5.0)
        tok, auth = bm.acquire_authorization("cuda:0")
        self.assertIsNone(tok)
        self.assertFalse(auth["granted"])
        self.assertEqual(harness.clear_api_call_count, 0)
        assert_all_locks_released(bm)


if __name__ == "__main__":
    unittest.main()
