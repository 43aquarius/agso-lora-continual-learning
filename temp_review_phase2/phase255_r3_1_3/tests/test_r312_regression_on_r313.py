"""Phase 2.5.5-R3.1.3 Section 5: Explicit Regression Verification of R3.1.2 Safety Invariants."""

from __future__ import annotations

import threading
import time
import unittest
from typing import List

from diagnostics.cleanup_state_machine import (
    CleanupState,
    InvalidStateTransitionError,
    LockOrderViolationError,
    StateMachineOwnershipError,
)
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import (
    assert_all_gates_unblocked,
    assert_all_locks_released,
    assert_all_threads_exited,
)


class TestR312RegressionOnR313(unittest.TestCase):
    """Explicitly verify all 10 Section 5 regression invariants on R3.1.3 diagnostics."""

    def test_01_lock_timeout_thread_cannot_mutate_shared_state_machine(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]

        a_in_cs = threading.Event()
        b_finished = threading.Event()
        a_state_after_b: List[object] = []
        b_res_box: List[dict] = []

        tok_a, _ = bm.acquire_authorization("cuda:0")

        def hook_inside_cs() -> None:
            a_in_cs.set()
            self.assertTrue(b_finished.wait(timeout=5.0))
            a_state_after_b.append(bm.state_machine.state)

        def thread_b() -> None:
            self.assertTrue(a_in_cs.wait(timeout=5.0))
            res_b = safe_clear_cublas_workspaces_v3(
                boundary_manager=bm,
                token=tok_a,
                device_str="cuda:0",
                backend=env["backend"],
                lock_timeout=0.02,
            )
            b_res_box.append(res_b)
            b_finished.set()

        tb = threading.Thread(target=thread_b, name="reg01_timeout_B")
        tb.start()
        res_a = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok_a,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=hook_inside_cs,
        )
        assert_all_threads_exited([tb], timeout=5.0)

        self.assertEqual(b_res_box[0]["status"], "REFUSED_LOCK_TIMEOUT")
        self.assertEqual(a_state_after_b, [CleanupState.CRITICAL_SECTION])
        self.assertTrue(res_a["executed"])
        self.assertTrue(res_a["succeeded"])
        self.assertEqual(harness.clear_api_call_count, 1)
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)

    def test_02_coord_lock_ownership_check_still_active(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        with self.assertRaises(StateMachineOwnershipError):
            bm.state_machine.transition(CleanupState.ACQUIRING, "unheld")
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)

    def test_03_and_04_illegal_transition_fails_and_blocks_clear_fn(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]
        tok, _ = bm.acquire_authorization("cuda:0")

        def corrupt_to_aborted() -> None:
            bm.state_machine.abort("injected_abort_in_cs")

        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=corrupt_to_aborted,
        )
        self.assertFalse(res["executed"])
        self.assertFalse(res["succeeded"])
        self.assertEqual(harness.clear_api_call_count, 0)
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)

    def test_05_unauthorized_token_refused_with_zero_clear_calls(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token="forged-token-xyz",
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertFalse(res["executed"])
        self.assertEqual(harness.clear_api_call_count, 0)
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)

    def test_06_unjoined_running_worker_blocks_authorization_not_all_joined(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        wr = env["worker_registry"]
        release_worker = threading.Event()
        started = threading.Event()

        def slow_worker() -> None:
            started.set()
            release_worker.wait(timeout=5.0)

        wid, _ = wr.start_managed_worker(target=slow_worker, name="reg06_worker")
        self.assertTrue(started.wait(timeout=5.0))
        try:
            join_res = wr.join_worker(wid, timeout=0.02)
            self.assertTrue(join_res.is_alive)
            self.assertEqual(join_res.exit_state.value, 'ALIVE')
            state = wr.inspect_state()
            self.assertFalse(state["all_joined"])
            tok, audit = bm.acquire_authorization("cuda:0")
            self.assertIsNone(tok)
            self.assertFalse(audit["granted"])
        finally:
            release_worker.set()
            wr.join_worker(wid, timeout=5.0)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)

    def test_07_boundary_worker_tx_lock_order_enforced(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        wr = env["worker_registry"]
        tx = env["tx_coordinator"]

        with wr._lock.hold():
            with self.assertRaises(LockOrderViolationError):
                bm._coord_lock.acquire()
        with tx._lock.hold():
            with self.assertRaises(LockOrderViolationError):
                bm._coord_lock.acquire()
        assert_all_locks_released(bm)

    def test_08_transaction_exception_path_leaves_no_lock_residue(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tx = env["tx_coordinator"]
        tx_id = tx.begin_transaction()
        try:
            raise RuntimeError("simulated_tx_failure")
        except RuntimeError:
            tx.end_transaction(tx_id)
        self.assertEqual(tx.inspect_state()["active_count"], 0)
        tok, _ = bm.acquire_authorization("cuda:0")
        self.assertIsNotNone(tok)
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertTrue(res["succeeded"])
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)

    def test_09_repeated_clear_calls_do_not_corrupt_state(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]
        for i in range(5):
            tok, _ = bm.acquire_authorization("cuda:0")
            res = safe_clear_cublas_workspaces_v3(
                boundary_manager=bm,
                token=tok,
                device_str="cuda:0",
                backend=env["backend"],
            )
            self.assertTrue(res["succeeded"], f"iter {i} failed")
            # Reusing consumed token must refuse cleanly without corrupting state
            res_dup = safe_clear_cublas_workspaces_v3(
                boundary_manager=bm,
                token=tok,
                device_str="cuda:0",
                backend=env["backend"],
            )
            self.assertFalse(res_dup["executed"])
            self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        self.assertEqual(harness.clear_api_call_count, 5)
        self.assertEqual(harness.clear_api_succeeded_count, 5)

    def test_10_fi15_call_count_and_success_count_strictly_separated(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]
        harness.api_exception = RuntimeError("fi15_injected_clear_error")

        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertTrue(res["clear_api_invoked"])
        self.assertFalse(res["succeeded"])
        self.assertEqual(harness.clear_api_call_count, 1)
        self.assertEqual(harness.clear_api_succeeded_count, 0)
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)


if __name__ == "__main__":
    unittest.main()
