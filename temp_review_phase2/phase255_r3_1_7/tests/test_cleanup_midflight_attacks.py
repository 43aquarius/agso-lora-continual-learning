"""R3.1.7 Midflight Cleanup Attacks (Refactored WITHOUT any production hook, using isolated SynchronizedTestBackend)."""

from __future__ import annotations

import threading
import unittest
from typing import List

from diagnostics.cleanup_state_machine import CleanupState
from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.worker_registry import WorkerAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from diagnostics.workspace_clear_authorization import TransactionAdmissionError
from tests._helpers import SynchronizedTestBackend, assert_all_threads_exited, assert_full_clean_state


class TestCleanupMidflightAttacks(unittest.TestCase):
    def test_midflight_concurrent_attacks_without_production_hooks(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        bm.stream_registry.register_stream("s_existing", object(), device_str="cuda:0", is_capturing_fn=lambda: False)

        entered_cs = threading.Event()
        release_cs = threading.Event()
        errors: List[str] = []
        blocked = [0]
        mu = threading.Lock()

        # Coordinate deterministic midflight hold strictly via test-side SynchronizedTestBackend (zero production hooks!)
        sync_backend = SynchronizedTestBackend(
            env["backend"],
            on_clear_enter=lambda: (entered_cs.set(), release_cs.wait(timeout=5.0)),
        )

        def _cleanup_thread() -> None:
            tok, _ = bm.acquire_authorization("cuda:0")
            res = safe_clear_cublas_workspaces_v3(
                boundary_manager=bm,
                token=tok,
                device_str="cuda:0",
                backend=sync_backend,  # type: ignore[arg-type]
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
                        tx = bm.tx_coordinator.begin_transaction()
                        # Only reachable AFTER cleanup critical section exited and reopened AdmissionGate
                        bm.tx_coordinator.end_transaction(tx)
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
        assert_full_clean_state(bm)
