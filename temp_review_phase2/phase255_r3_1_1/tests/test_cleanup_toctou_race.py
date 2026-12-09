"""Tests for Problem B: Deterministic TOCTOU race proof (Before R3.1 vs After R3.1.1)."""

from __future__ import annotations

from diagnostics.cleanup_state_machine import LockAcquisitionTimeoutError

import threading
import unittest

from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.worker_registry import WorkerAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from diagnostics.workspace_clear_authorization import TransactionAdmissionError
from tests._helpers import assert_all_locks_released, assert_all_threads_exited, load_r31_diagnostics, make_r31_backend


class TestCleanupToctouRace(unittest.TestCase):
    def test_differential_before_r31_has_toctou_window_after_r311_blocks_it(self) -> None:
        """Section 9.B differential proof:
        1. In R3.1, validate_token() releases BoundaryManager._lock BEFORE clear_fn() runs.
           We deterministically pause right after validate_token() (via clear_fn hook)
           and revoke the boundary from another thread: R3.1 STILL executes clear_fn()
           on a revoked boundary!
        2. In R3.1.1, cleanup_critical_section() holds _coord_lock continuously across
           final validation and clear_fn(). An attacker thread trying to revoke or start
           a transaction/worker/stream during clear_fn() is blocked on _coord_lock until
           clear_fn() finishes, and cannot observe or penetrate the critical section.
        """
        # --- BEFORE (R3.1): prove TOCTOU window exists ---
        r31 = load_r31_diagnostics()
        old_wr = r31["worker_registry"].ManagedWorkerRegistry()
        old_tx = r31["workspace_clear_authorization"].TransactionCoordinator()
        old_sr = r31["stream_registry"].ManagedStreamRegistry()
        old_bm = r31["workspace_clear_authorization"].WorkspaceClearBoundaryManager(old_wr, old_sr, old_tx)

        r31_entered_clear = threading.Event()
        r31_revoked_mid_flight = threading.Event()
        r31_clear_saw_revoked = []

        def _r31_hooked_clear() -> None:
            r31_entered_clear.set()
            # Wait for attacker thread to revoke boundary WHILE we are in clear_fn!
            assert r31_revoked_mid_flight.wait(timeout=3.0), "Attacker failed to revoke during R3.1 TOCTOU window"
            # Check if token is now invalid even though clear_fn is executing
            v = old_bm.validate_token(old_token, "cuda:0")
            r31_clear_saw_revoked.append(not v["valid"])

        old_backend, _old_calls = make_r31_backend(r31, clear_hook=_r31_hooked_clear)
        old_token, old_auth = old_bm.acquire_authorization("cuda:0")
        self.assertTrue(old_auth["granted"])

        def _r31_attacker() -> None:
            assert r31_entered_clear.wait(timeout=3.0)
            old_bm.revoke_active_boundary("toctou_race_revocation")
            r31_revoked_mid_flight.set()

        t_old = threading.Thread(target=_r31_attacker, name="r31_toctou_attacker")
        t_old.start()
        old_res = r31["workspace_clear_adapter"].safe_clear_cublas_workspaces_v2(
            boundary_manager=old_bm,
            token=old_token,
            device_str="cuda:0",
            backend=old_backend,
        )
        assert_all_threads_exited([t_old], timeout=3.0)
        # Proof of R3.1 defect B: clear executed even though boundary was revoked mid-flight!
        self.assertTrue(old_res["executed"])
        self.assertEqual(r31_clear_saw_revoked, [True], "Expected R3.1 TOCTOU: token revoked while clear_fn ran")

        # --- AFTER (R3.1.1): prove TOCTOU window is eliminated ---
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tx = env["tx_coordinator"]
        wr = env["worker_registry"]
        sr = env["stream_registry"]
        harness = env["harness"]

        entered_cs = threading.Event()
        allow_clear_finish = threading.Event()
        attacker_finished_before_cs_exit = []
        attacker_errors = []

        def _inside_cs() -> None:
            entered_cs.set()
            # Hold the critical section for 80ms; attacker MUST NOT be able to acquire
            # _coord_lock or mutate state until we exit.
            allow_clear_finish.wait(timeout=0.08)

        def _r311_attacker() -> None:
            assert entered_cs.wait(timeout=3.0)
            # Try to revoke while clear_fn is inside critical section with short timeout:
            # MUST fail/timeout because _coord_lock is held continuously by cleanup_critical_section!
            try:
                revoked = bm.revoke_active_boundary("attacker_revoke", lock_timeout=0.02)
                attacker_finished_before_cs_exit.append(revoked)
            except LockAcquisitionTimeoutError:
                attacker_finished_before_cs_exit.append(False)
            allow_clear_finish.set()

        token, auth = bm.acquire_authorization("cuda:0")
        self.assertTrue(auth["granted"])
        t_new = threading.Thread(target=_r311_attacker, name="r311_toctou_attacker")
        t_new.start()
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=token,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=_inside_cs,
        )
        assert_all_threads_exited([t_new], timeout=3.0)
        self.assertTrue(res["executed"])
        self.assertEqual(harness.clear_api_call_count, 1)
        # Attacker could NOT revoke during critical section (lock_timeout prevented penetration)
        self.assertEqual(attacker_finished_before_cs_exit, [False])
        assert_all_locks_released(bm)

    def test_revocation_before_critical_section_blocks_clear(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]

        token, auth = bm.acquire_authorization("cuda:0")
        self.assertTrue(auth["granted"])

        def _revoke_just_before_cs() -> None:
            bm.revoke_active_boundary("revoked_before_cs")

        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=token,
            device_str="cuda:0",
            backend=env["backend"],
            pre_critical_section_hook=_revoke_just_before_cs,
        )
        self.assertFalse(res["executed"])
        self.assertEqual(harness.clear_api_call_count, 0)
        assert_all_locks_released(bm)

    def test_mutations_cannot_penetrate_critical_section(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tx = env["tx_coordinator"]
        wr = env["worker_registry"]
        sr = env["stream_registry"]
        harness = env["harness"]

        entered = threading.Event()
        mut_blocked_flags = {"tx": False, "worker": False, "stream": False}
        events = []

        def _inside_cs() -> None:
            events.append("cs_enter")
            entered.set()
            # Give competitor threads time to block on _coord_lock
            threading.Event().wait(0.05)
            events.append("cs_exit")

        def _try_tx() -> None:
            entered.wait(timeout=3.0)
            # Will block on _coord_lock until cs_exit, then run AFTER clear_fn finished
            tx_id = tx.begin_transaction()
            events.append("tx_after_cs")
            tx.end_transaction(tx_id)
            mut_blocked_flags["tx"] = True

        def _try_worker() -> None:
            entered.wait(timeout=3.0)
            wid, _ = wr.start_managed_worker(lambda: None)
            events.append("worker_after_cs")
            wr.join_worker(wid, timeout=2.0)
            mut_blocked_flags["worker"] = True

        def _try_stream() -> None:
            entered.wait(timeout=3.0)
            sr.register_stream("s_after", object(), is_capturing_fn=lambda: False)
            events.append("stream_after_cs")
            mut_blocked_flags["stream"] = True

        token, _ = bm.acquire_authorization("cuda:0")
        threads = [
            threading.Thread(target=_try_tx, name="cs_tx"),
            threading.Thread(target=_try_worker, name="cs_worker"),
            threading.Thread(target=_try_stream, name="cs_stream"),
        ]
        for t in threads:
            t.start()

        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=token,
            device_str="cuda:0",
            backend=env["backend"],
            inside_critical_section_hook=_inside_cs,
        )
        assert_all_threads_exited(threads, timeout=5.0)
        self.assertTrue(res["executed"])
        self.assertEqual(harness.clear_api_call_count, 1)
        # All three competitor operations MUST occur strictly AFTER cs_exit
        cs_exit_idx = events.index("cs_exit")
        for ev in ("tx_after_cs", "worker_after_cs", "stream_after_cs"):
            self.assertGreater(events.index(ev), cs_exit_idx, f"{ev} penetrated critical section! events={events}")
        assert_all_locks_released(bm)


if __name__ == "__main__":
    unittest.main()
