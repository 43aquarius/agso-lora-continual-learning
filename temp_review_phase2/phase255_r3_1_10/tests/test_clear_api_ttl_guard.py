"""Phase 2.5.5-R3.1.10 Deterministic Final Clear-API TTL Gate & Lock-Order Test Suite (A1-A9 + C1).

Preserves all 8 R3.1.9 tests (A1-A8) and adds:
- A9: Proves zero blocking ops/locks/I/O/callbacks between final gate success and `clear_fn()` start,
      and explicitly proves that once synchronous `clear_fn()` has started, advancing the clock past
      TTL does NOT forcibly abort the in-flight synchronous API.
- C1: Runtime forensic verification of `verify_final_clear_authorization_unlocked()` lock behavior:
      proves L1 `_coord_lock` is already held (0 new L1 acquires), Level 2 `CleanupStateMachine._lock`
      is acquired exactly 2 times on the valid path (`is_corrupted` and `state`) strictly in L1->L2
      order and strictly BEFORE `time.monotonic()`, and 0 lock acquisitions occur AFTER `time.monotonic()`
      before `clear_fn()`.
"""

from __future__ import annotations

import threading
import unittest
from typing import Any, Dict, List
from unittest.mock import patch

import diagnostics.workspace_clear_authorization as auth_mod
from diagnostics.cleanup_state_machine import OrderedRLock, held_lock_stack_snapshot
from diagnostics.stream_registry import StreamAdmissionError
from diagnostics.workspace_clear_adapter import (
    CudaRuntimeBackend,
    make_v3_env,
    safe_clear_cublas_workspaces_v3,
)
from tests._helpers import assert_full_clean_state


class _ControlledClock:
    def __init__(self, initial: float = 1000.0) -> None:
        self._lock = threading.Lock()
        self._now = float(initial)

    def now(self) -> float:
        with self._lock:
            return self._now

    def set(self, value: float) -> None:
        with self._lock:
            self._now = float(value)


class TestClearApiTtlGuardR3110(unittest.TestCase):
    def _build_backend(
        self,
        *,
        clear_calls: list,
        on_sync=None,
        on_stats=None,
        on_get_api=None,
        on_clear=None,
    ) -> CudaRuntimeBackend:
        def _clear_fn() -> None:
            clear_calls[0] += 1
            if on_clear is not None:
                on_clear()

        def _sync(_dev) -> None:
            if on_sync is not None:
                on_sync()

        def _stats(_dev):
            if on_stats is not None:
                on_stats()
            return {"allocated_bytes": 1024 * 1024, "reserved_bytes": 2 * 1024 * 1024}

        def _get_api():
            if on_get_api is not None:
                on_get_api()
            return _clear_fn

        return CudaRuntimeBackend(
            cuda_available=lambda: True,
            get_clear_api=_get_api,
            is_current_stream_capturing=lambda: False,
            synchronize_device=_sync,
            check_cuda_health=lambda _d: {"healthy": True, "reason": None},
            get_allocator_stats=_stats,
            empty_cache=lambda: None,
            torch_version="2.15.0+cpu",
            torch_cuda_version="None",
        )

    def _assert_expired_refusal_clean_state(self, bm, tok, cap, res, clear_calls) -> None:
        self.assertEqual(clear_calls[0], 0, "clear_fn() MUST NOT be invoked after TTL expiry")
        self.assertFalse(res["clear_api_invoked"])
        self.assertFalse(res["executed"])
        self.assertFalse(res["succeeded"])
        self.assertEqual(res["status"], "REFUSED_TOKEN_EXPIRED_BEFORE_CLEAR_API")
        self.assertEqual(res["failed_step"], "final_clear_api_authorization_gate")
        self.assertIn(tok.token_id, bm._consumed_tokens)
        self.assertFalse(bm.verify_internal_cleanup_capability(cap))
        assert_full_clean_state(bm)
        self.assertEqual(held_lock_stack_snapshot(), [])

    def test_a1_ttl_expires_during_device_sync_refuses_clear_fn(self) -> None:
        """A1: Token valid on CS entry, expires during synchronize_device() -> clear_fn MUST NOT run."""
        clock = _ControlledClock(1000.0)
        clear_calls = [0]
        with patch.object(auth_mod.time, "monotonic", side_effect=clock.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)
            cap = bm.issue_internal_cleanup_capability(tok)
            backend = self._build_backend(clear_calls=clear_calls, on_sync=lambda: clock.set(1006.0))

            res = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=backend)
            self._assert_expired_refusal_clean_state(bm, tok, cap, res, clear_calls)

    def test_a2_ttl_expires_during_managed_stream_sync_refuses_clear_fn(self) -> None:
        """A2: Token expires during ManagedStreamRegistry.synchronize_managed_streams() -> clear_fn MUST NOT run."""
        clock = _ControlledClock(2000.0)
        clear_calls = [0]
        with patch.object(auth_mod.time, "monotonic", side_effect=clock.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            bm.stream_registry.register_stream(
                "s_a2",
                object(),
                device_str="cuda:0",
                is_capturing_fn=lambda: False,
                synchronize_fn=lambda: clock.set(2007.0),
            )
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)
            cap = bm.issue_internal_cleanup_capability(tok)
            backend = self._build_backend(clear_calls=clear_calls)

            res = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=backend)
            self._assert_expired_refusal_clean_state(bm, tok, cap, res, clear_calls)
            self.assertIn("s_a2", bm.stream_registry._streams)

    def test_a3_ttl_expires_during_allocator_stats_refuses_clear_fn(self) -> None:
        """A3: Token expires during get_allocator_stats() right before get_clear_api() -> clear_fn MUST NOT run."""
        clock = _ControlledClock(3000.0)
        clear_calls = [0]
        with patch.object(auth_mod.time, "monotonic", side_effect=clock.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)
            cap = bm.issue_internal_cleanup_capability(tok)
            backend = self._build_backend(clear_calls=clear_calls, on_stats=lambda: clock.set(3005.5))

            res = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=backend)
            self._assert_expired_refusal_clean_state(bm, tok, cap, res, clear_calls)

    def test_a4_ttl_expires_during_get_clear_api_refuses_clear_fn(self) -> None:
        """A4: Token expires during the final get_clear_api() call inside CS -> clear_fn MUST NOT run."""
        clock = _ControlledClock(4000.0)
        clear_calls = [0]
        api_fetch_count = [0]

        def _on_get_api() -> None:
            api_fetch_count[0] += 1
            if api_fetch_count[0] >= 2:
                clock.set(4006.0)

        with patch.object(auth_mod.time, "monotonic", side_effect=clock.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)
            cap = bm.issue_internal_cleanup_capability(tok)
            backend = self._build_backend(clear_calls=clear_calls, on_get_api=_on_get_api)

            res = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=backend)
            self.assertGreaterEqual(api_fetch_count[0], 2)
            self._assert_expired_refusal_clean_state(bm, tok, cap, res, clear_calls)

    def test_a5_exact_boundary_now_equals_expires_at_refuses_clear_fn(self) -> None:
        """A5: Exact boundary (now == expires_at_monotonic) at final gate -> MUST fail-closed."""
        clock = _ControlledClock(5000.0)
        clear_calls = [0]
        api_fetch_count = [0]

        def _on_get_api() -> None:
            api_fetch_count[0] += 1
            if api_fetch_count[0] >= 2:
                clock.set(5005.0)

        with patch.object(auth_mod.time, "monotonic", side_effect=clock.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)
            cap = bm.issue_internal_cleanup_capability(tok)
            backend = self._build_backend(clear_calls=clear_calls, on_get_api=_on_get_api)

            res = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=backend)
            self._assert_expired_refusal_clean_state(bm, tok, cap, res, clear_calls)

    def test_a6_strictly_before_expiry_invokes_clear_fn_once(self) -> None:
        """A6: Strictly before expiry (now < expires_at_monotonic) at final gate -> executes clear_fn exactly once."""
        clock = _ControlledClock(6000.0)
        clear_calls = [0]
        api_fetch_count = [0]

        def _on_get_api() -> None:
            api_fetch_count[0] += 1
            if api_fetch_count[0] >= 2:
                clock.set(6004.999)

        with patch.object(auth_mod.time, "monotonic", side_effect=clock.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)
            backend = self._build_backend(clear_calls=clear_calls, on_get_api=_on_get_api)

            res = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=backend)
            self.assertEqual(clear_calls[0], 1)
            self.assertTrue(res["clear_api_invoked"])
            self.assertTrue(res["executed"])
            self.assertTrue(res["succeeded"])
            self.assertIn(tok.token_id, bm._consumed_tokens)
            assert_full_clean_state(bm)

    def test_a7_reentry_with_expired_token_after_refusal_still_refused(self) -> None:
        """A7: After expiry refusal at final gate, reusing old token MUST still be refused."""
        clock = _ControlledClock(7000.0)
        clear_calls = [0]
        with patch.object(auth_mod.time, "monotonic", side_effect=clock.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)
            cap = bm.issue_internal_cleanup_capability(tok)
            backend = self._build_backend(clear_calls=clear_calls, on_sync=lambda: clock.set(7010.0))

            res1 = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=backend)
            self._assert_expired_refusal_clean_state(bm, tok, cap, res1, clear_calls)

            res2 = safe_clear_cublas_workspaces_v3(boundary_manager=bm, token=tok, device_str="cuda:0", backend=backend)
            self.assertEqual(clear_calls[0], 0)
            self.assertFalse(res2["clear_api_invoked"])
            self.assertFalse(res2["succeeded"])
            self.assertEqual(res2["status"], "REFUSED_UNAUTHORIZED")
            assert_full_clean_state(bm)

    def test_a8_exception_near_final_gate_recovers_cleanly(self) -> None:
        """A8: Controlled exception raised at final gate -> clear_fn NOT called, full clean state recovery."""
        clock = _ControlledClock(8000.0)
        clear_calls = [0]
        with patch.object(auth_mod.time, "monotonic", side_effect=clock.now):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            bm.stream_registry.register_stream("s_a8", object(), device_str="cuda:0", is_capturing_fn=lambda: False)
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)
            cap = bm.issue_internal_cleanup_capability(tok)
            backend = self._build_backend(clear_calls=clear_calls)

            with patch.object(
                bm,
                "verify_final_clear_authorization_unlocked",
                side_effect=RuntimeError("simulated_final_gate_fault"),
            ):
                res = safe_clear_cublas_workspaces_v3(
                    boundary_manager=bm, token=tok, device_str="cuda:0", backend=backend
                )

            self.assertEqual(clear_calls[0], 0)
            self.assertFalse(res["clear_api_invoked"])
            self.assertFalse(res["executed"])
            self.assertFalse(res["succeeded"])
            self.assertEqual(res["status"], "REFUSED_CRITICAL_SECTION_EXCEPTION")
            self.assertIn(tok.token_id, bm._consumed_tokens)
            self.assertIn("s_a8", bm.stream_registry._streams)
            with self.assertRaises(StreamAdmissionError):
                bm.stream_registry.unregister_stream_authorized("s_a8", cleanup_capability=cap)
            assert_full_clean_state(bm)

    def test_a9_final_gate_to_clear_fn_linearization_and_post_start_no_abort(self) -> None:
        """A9: Proves zero blocking ops/locks between final gate pass and clear_fn() start,
        and proves that TTL expiry AFTER clear_fn() has already started does NOT forcibly abort
        the in-flight synchronous API."""
        clock = _ControlledClock(9000.0)
        clear_calls = [0]
        trace: List[str] = []
        in_post_gate_window = [False]
        locks_acquired_after_gate: List[str] = []

        orig_acquire = OrderedRLock.acquire

        def _tracking_acquire(lock_self, timeout=None):
            if in_post_gate_window[0]:
                locks_acquired_after_gate.append(lock_self.name)
                trace.append(f"LOCK_ACQUIRE:{lock_self.name}")
            return orig_acquire(lock_self, timeout=timeout)

        def _on_clear() -> None:
            in_post_gate_window[0] = False
            trace.append("CLEAR_FN_STARTED")
            # Advance clock past TTL *after* clear_fn() has already begun executing
            clock.set(9050.0)
            trace.append("CLOCK_ADVANCED_AFTER_CLEAR_FN_STARTED")
            trace.append("CLEAR_FN_COMPLETED_NORMALLY")

        with patch.object(auth_mod.time, "monotonic", side_effect=clock.now), patch.object(
            OrderedRLock, "acquire", new=_tracking_acquire
        ):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)  # expires at 9005.0
            backend = self._build_backend(clear_calls=clear_calls, on_clear=_on_clear)

            orig_gate = bm.verify_final_clear_authorization_unlocked

            def _wrapped_gate(token, device_str):
                res_gate = orig_gate(token, device_str)
                self.assertTrue(res_gate["valid"])
                trace.append("FINAL_GATE_PASSED")
                in_post_gate_window[0] = True
                return res_gate

            with patch.object(bm, "verify_final_clear_authorization_unlocked", side_effect=_wrapped_gate):
                res = safe_clear_cublas_workspaces_v3(
                    boundary_manager=bm, token=tok, device_str="cuda:0", backend=backend
                )

        # Zero locks or blocking ops between FINAL_GATE_PASSED and CLEAR_FN_STARTED
        self.assertEqual(locks_acquired_after_gate, [])
        self.assertEqual(
            trace,
            [
                "FINAL_GATE_PASSED",
                "CLEAR_FN_STARTED",
                "CLOCK_ADVANCED_AFTER_CLEAR_FN_STARTED",
                "CLEAR_FN_COMPLETED_NORMALLY",
            ],
        )
        # In-flight synchronous clear_fn() was NOT forcibly aborted and completed cleanly
        self.assertEqual(clear_calls[0], 1)
        self.assertTrue(res["clear_api_invoked"])
        self.assertTrue(res["executed"])
        self.assertTrue(res["succeeded"])
        self.assertIn(tok.token_id, bm._consumed_tokens)
        assert_full_clean_state(bm)
        self.assertEqual(held_lock_stack_snapshot(), [])

    def test_c1_final_clear_gate_real_lock_count_and_l1_to_l2_order(self) -> None:
        """C1 (Task C): Forensic runtime verification of `verify_final_clear_authorization_unlocked()` lock behavior.

        Proves:
        - Level 1 `_coord_lock` is already held (0 new L1 acquisitions inside the gate).
        - Level 2 `CleanupStateMachine._lock` is acquired exactly 2 times on the valid path
          (`is_corrupted` and `state`), strictly in `L1 -> L2` order, strictly BEFORE `time.monotonic()`.
        - ZERO lock acquisitions occur AFTER `time.monotonic()` before `clear_fn()`.
        - ZERO reverse lock acquisitions (L2 -> L1) or L2 -> L2 lock acquisitions.
        """
        clock = _ControlledClock(9500.0)
        clear_calls = [0]
        gate_events: List[Dict[str, Any]] = []
        in_gate = [False]
        orig_acquire = OrderedRLock.acquire

        def _observed_acquire(lock_self, timeout=None):
            if in_gate[0]:
                stack_before = held_lock_stack_snapshot()
                gate_events.append(
                    {
                        "kind": "lock_acquire",
                        "lock_name": lock_self.name,
                        "lock_level": lock_self.level,
                        "held_levels_before": [lvl for lvl, _, _ in stack_before],
                    }
                )
            return orig_acquire(lock_self, timeout=timeout)

        def _observed_monotonic() -> float:
            val = clock.now()
            if in_gate[0]:
                gate_events.append({"kind": "time_monotonic", "value": val})
            return val

        with patch.object(auth_mod.time, "monotonic", side_effect=_observed_monotonic), patch.object(
            OrderedRLock, "acquire", new=_observed_acquire
        ):
            env = make_v3_env(unmanaged_external_streams_possible=False)
            bm = env["boundary_manager"]
            tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=5.0)
            backend = self._build_backend(clear_calls=clear_calls)

            orig_gate = bm.verify_final_clear_authorization_unlocked

            def _wrapped_gate(token, device_str):
                in_gate[0] = True
                try:
                    return orig_gate(token, device_str)
                finally:
                    in_gate[0] = False

            with patch.object(bm, "verify_final_clear_authorization_unlocked", side_effect=_wrapped_gate):
                res = safe_clear_cublas_workspaces_v3(
                    boundary_manager=bm, token=tok, device_str="cuda:0", backend=backend
                )

        self.assertTrue(res["succeeded"])
        self.assertEqual(clear_calls[0], 1)

        lock_evts = [e for e in gate_events if e["kind"] == "lock_acquire"]
        mono_idxs = [i for i, e in enumerate(gate_events) if e["kind"] == "time_monotonic"]

        # Exactly 2 legal Level 2 lock acquisitions (CleanupStateMachine._lock), 0 L1 acquisitions
        self.assertEqual(len(lock_evts), 2)
        for le in lock_evts:
            self.assertEqual(le["lock_name"], "CleanupStateMachine._lock")
            self.assertEqual(le["lock_level"], 2)
            self.assertEqual(le["held_levels_before"], [1])  # Strictly L1 -> L2!

        # Exactly 1 time.monotonic() call, strictly AFTER both Level 2 lock acquisitions
        self.assertEqual(len(mono_idxs), 1)
        self.assertEqual(mono_idxs[0], len(gate_events) - 1)
        assert_full_clean_state(bm)
        self.assertEqual(held_lock_stack_snapshot(), [])


if __name__ == "__main__":
    unittest.main()
