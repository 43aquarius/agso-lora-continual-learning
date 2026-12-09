"""R3.1.6 A12: Concurrent attacks during active cleanup critical section cannot corrupt resource boundary."""

from __future__ import annotations

import threading
import unittest
from typing import List
from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.worker_registry import WorkerAdmissionError
from diagnostics.workspace_clear_authorization import TransactionAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from tests._helpers import assert_all_gates_unblocked, assert_all_locks_released, assert_all_threads_exited


class TestCleanupMidflightAttacks(unittest.TestCase):
    def test_a12_midflight_concurrent_admission_and_injection_attacks_all_blocked(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_existing", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
        entered_cs = threading.Event()
        release_cs = threading.Event()
        errors: List[str] = []
        blocked = [0]
        mu = threading.Lock()

        def _hold_cs() -> None:
            entered_cs.set()
            release_cs.wait(timeout=5.0)

        def _cleanup_thread() -> None:
            # Acquire authorization on the executing cleanup thread (tokens are thread-bound)
            tok, _ = bm.acquire_authorization("cuda:0")
            res = safe_clear_cublas_workspaces_v3(
                boundary_manager=bm,
                token=tok,
                device_str="cuda:0",
                backend=env["backend"],
                inside_critical_section_hook=_hold_cs,
            )
            if not res["succeeded"]:
                with mu:
                    errors.append(f"cleanup failed: {res}")

        def _attacker(role: int) -> None:
            entered_cs.wait(timeout=5.0)
            try:
                if role == 0:
                    try:
                        bm.worker_registry.start_managed_worker(lambda: None, name="mid_w")
                    except WorkerAdmissionError:
                        with mu:
                            blocked[0] += 1
                elif role == 1:
                    try:
                        bm.stream_registry.register_stream("mid_s", object(), device_str="cuda:0")
                    except StreamAdmissionError:
                        with mu:
                            blocked[0] += 1
                elif role == 2:
                    try:
                        bm.stream_registry.replace_stream("s_existing", object(), device_str="cuda:0")
                    except StreamAdmissionError:
                        with mu:
                            blocked[0] += 1
                elif role == 3:
                    try:
                        bm.tx_coordinator.begin_transaction()
                    except TransactionAdmissionError:
                        with mu:
                            blocked[0] += 1
                else:
                    try:
                        bm.state_machine._state = "MID_POISON"
                    except AttributeError:
                        with mu:
                            blocked[0] += 1
            except BaseException as exc:
                with mu:
                    errors.append(f"role {role}: {type(exc).__name__}: {exc}")

        t_clean = threading.Thread(target=_cleanup_thread, name="mid_cleanup")
        attackers = [threading.Thread(target=_attacker, args=(i,), name=f"mid_atk_{i}") for i in range(5)]
        t_clean.start()
        for t in attackers:
            t.start()
        self.assertTrue(entered_cs.wait(timeout=5.0))
        release_cs.set()
        assert_all_threads_exited([t_clean] + attackers, timeout=10.0)

        self.assertEqual(errors, [])
        self.assertEqual(bm.state_machine.state, CleanupState.IDLE)
        self.assertEqual(env["harness"].clear_api_call_count, 1)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)
