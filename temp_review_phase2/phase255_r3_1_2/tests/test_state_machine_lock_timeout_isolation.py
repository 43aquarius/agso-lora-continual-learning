"""Section 5.A: Deterministic lock-timeout state-machine isolation & Before(R3.1.1) vs After(R3.1.2) proof."""

from __future__ import annotations

import threading
import unittest

from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import (
    assert_all_gates_unblocked,
    assert_all_locks_released,
    assert_all_threads_exited,
    load_r311_diagnostics,
)


class TestStateMachineLockTimeoutIsolation(unittest.TestCase):
    def test_thread_b_lock_timeout_does_not_corrupt_thread_a_critical_section(self) -> None:
        """Section 2 & 5.A deterministic 2-thread test:
        Thread A holds _coord_lock in CRITICAL_SECTION and pauses via Event.
        Thread B attempts cleanup with 20ms lock_timeout -> times out cleanly.
        Verify Thread B did NOT mutate shared state machine, Thread A completes
        CRITICAL_SECTION -> CLEARING -> COMPLETED -> IDLE cleanly with clear_api_call_count == 1,
        zero illegal transitions, all threads exited, all locks released.
        """
        env = make_v3_env(unmanaged_external_streams_possible=False, lock_timeout_seconds=5.0)
        bm = env["boundary_manager"]
        harness = env["harness"]
        backend = env["backend"]

        a_entered_cs = threading.Event()
        b_finished_timeout = threading.Event()
        a_state_after_b = []
        b_res_holder = []

        tok_a, auth_a = bm.acquire_authorization("cuda:0")
        self.assertTrue(auth_a["granted"])
        self.assertEqual(bm.state_machine.state, CleanupState.VALIDATING)

        def _a_inside_cs() -> None:
            self.assertEqual(bm.state_machine.state, CleanupState.CRITICAL_SECTION)
            a_entered_cs.set()
            assert b_finished_timeout.wait(timeout=3.0), "Thread B did not finish lock timeout"
            a_state_after_b.append(bm.state_machine.state)

        def _thread_b() -> None:
            assert a_entered_cs.wait(timeout=3.0)
            res_b = safe_clear_cublas_workspaces_v3(
                boundary_manager=bm,
                token=tok_a,
                device_str="cuda:0",
                backend=backend,
                lock_timeout=0.02,
            )
            b_res_holder.append(res_b)
            b_finished_timeout.set()

        tb = threading.Thread(target=_thread_b, name="r312_timeout_B")
        tb.start()
        res_a = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok_a,
            device_str="cuda:0",
            backend=backend,
            inside_critical_section_hook=_a_inside_cs,
        )
        assert_all_threads_exited([tb], timeout=5.0)

        # Thread B refused locally without touching shared state machine or calling clear_fn
        self.assertEqual(len(b_res_holder), 1)
        self.assertEqual(b_res_holder[0]["status"], "REFUSED_LOCK_TIMEOUT")
        self.assertFalse(b_res_holder[0]["executed"])
        self.assertFalse(b_res_holder[0]["clear_api_invoked"])

        # Thread A still saw CRITICAL_SECTION after B's timeout!
        self.assertEqual(a_state_after_b, [CleanupState.CRITICAL_SECTION])
        self.assertTrue(res_a["executed"])
        self.assertTrue(res_a["succeeded"])
        self.assertEqual(res_a["status"], "PASS_WORKSPACE_CLEARED")
        self.assertEqual(harness.clear_api_call_count, 1)
        self.assertEqual(harness.max_observed_clear_concurrency, 1)
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)

        # Zero illegal transitions or ABORTED entries in state machine history!
        hist = bm.state_machine.history()
        states_seq = [h["to"] for h in hist]
        self.assertEqual(
            states_seq,
            ["ACQUIRING", "VALIDATING", "QUIESCING", "CRITICAL_SECTION", "CLEARING", "COMPLETED", "IDLE"],
        )
        self.assertFalse(any("illegal" in str(h["reason"]) or h["to"] == "ABORTED" for h in hist))
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)

    def test_differential_before_r311_corrupted_state_vs_after_r312_isolated(self) -> None:
        """Before/After proof comparing R3.1.1 (corrupted to IDLE -> ABORTED -> illegal clear) vs R3.1.2 (clean)."""
        r311 = load_r311_diagnostics()
        old_env = r311["workspace_clear_adapter"].make_v3_env(unmanaged_external_streams_possible=False)
        old_bm = old_env["boundary_manager"]
        old_tok, _ = old_bm.acquire_authorization("cuda:0")

        old_a_in = threading.Event()
        old_b_done = threading.Event()
        old_a_saw = []

        def _old_inside() -> None:
            old_a_in.set()
            assert old_b_done.wait(timeout=3.0)
            old_a_saw.append(old_bm.state_machine.state.value)

        def _old_b() -> None:
            assert old_a_in.wait(timeout=3.0)
            r311["workspace_clear_adapter"].safe_clear_cublas_workspaces_v3(
                boundary_manager=old_bm,
                token=old_tok,
                device_str="cuda:0",
                backend=old_env["backend"],
                lock_timeout=0.02,
            )
            old_b_done.set()

        t_old = threading.Thread(target=_old_b, name="old_r311_B")
        t_old.start()
        r311["workspace_clear_adapter"].safe_clear_cublas_workspaces_v3(
            boundary_manager=old_bm,
            token=old_tok,
            device_str="cuda:0",
            backend=old_env["backend"],
            inside_critical_section_hook=_old_inside,
        )
        assert_all_threads_exited([t_old], timeout=5.0)
        # In R3.1.1: Thread B corrupted Thread A's state to IDLE and caused illegal_transition!
        self.assertEqual(old_a_saw, ["IDLE"])
        self.assertTrue(any("illegal_transition" in str(h["reason"]) for h in old_bm.state_machine.history()))

        # In R3.1.2: Thread B's timeout leaves Thread A completely untouched
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok, _ = bm.acquire_authorization("cuda:0")
        a_in = threading.Event()
        b_done = threading.Event()
        a_saw = []

        def _new_inside() -> None:
            a_in.set()
            assert b_done.wait(timeout=3.0)
            a_saw.append(bm.state_machine.state.value)

        def _new_b() -> None:
            assert a_in.wait(timeout=3.0)
            safe_clear_cublas_workspaces_v3(
                boundary_manager=bm,
                token=tok,
                device_str="cuda:0",
                backend=env["backend"],
                lock_timeout=0.02,
            )
            b_done.set()

        t_new = threading.Thread(target=_new_b, name="new_r312_B")
        t_new.start()
        safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=_new_inside,
        )
        assert_all_threads_exited([t_new], timeout=5.0)
        self.assertEqual(a_saw, ["CRITICAL_SECTION"])
        self.assertFalse(any("illegal_transition" in str(h["reason"]) for h in bm.state_machine.history()))
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)

    def test_acquire_authorization_lock_timeout_does_not_mutate_shared_state(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False, lock_timeout_seconds=5.0)
        bm = env["boundary_manager"]
        tok_a, _ = bm.acquire_authorization("cuda:0")

        a_in = threading.Event()
        b_done = threading.Event()
        b_auth_res = []
        a_state_after = []

        def _inside() -> None:
            a_in.set()
            assert b_done.wait(timeout=3.0)
            a_state_after.append(bm.state_machine.state)

        def _b_acquire() -> None:
            assert a_in.wait(timeout=3.0)
            t2, info2 = bm.acquire_authorization("cuda:0", lock_timeout=0.02)
            b_auth_res.append((t2, info2))
            b_done.set()

        tb = threading.Thread(target=_b_acquire, name="r312_acq_timeout_B")
        tb.start()
        res_a = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok_a,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=_inside,
        )
        assert_all_threads_exited([tb], timeout=5.0)
        self.assertIsNone(b_auth_res[0][0])
        self.assertFalse(b_auth_res[0][1]["granted"])
        self.assertIn("lock_timeout", b_auth_res[0][1]["reason"])
        self.assertEqual(a_state_after, [CleanupState.CRITICAL_SECTION])
        self.assertTrue(res_a["succeeded"])
        self.assertEqual(env["harness"].clear_api_call_count, 1)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)


if __name__ == "__main__":
    unittest.main()
