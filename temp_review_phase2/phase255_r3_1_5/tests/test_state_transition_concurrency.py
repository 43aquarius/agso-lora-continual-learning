"""R3.1.5 Test A9: 16-thread concurrent legal transitions, illegal transitions, test API calls, and attr attacks."""

from __future__ import annotations

import threading
import unittest
from typing import List

from diagnostics.cleanup_state_machine import CleanupState, InvalidStateTransitionError
from diagnostics.workspace_clear_adapter import make_v3_env
from tests._helpers import assert_all_gates_unblocked, assert_all_locks_released, assert_all_threads_exited


class TestStateTransitionConcurrency(unittest.TestCase):
    def test_a9_16_threads_concurrent_state_pollution_and_legal_cycles(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sm = bm.state_machine
        barrier = threading.Barrier(16)
        errors: List[str] = []
        err_lock = threading.Lock()
        blocked_attacks = [0]

        def _worker(tid: int) -> None:
            try:
                barrier.wait(timeout=5.0)
                for r in range(50):
                    role = tid % 4
                    if role == 0:
                        # Legal cycle under real coord_lock
                        with bm.coord_lock.hold(timeout=5.0):
                            if sm.state == CleanupState.IDLE:
                                sm.transition_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING, f"t{tid}_r{r}")
                                sm.abort(f"t{tid}_abort")
                                sm.reset_to_idle(f"t{tid}_reset")
                    elif role == 1:
                        # Illegal transition under real coord_lock
                        with bm.coord_lock.hold(timeout=5.0):
                            for bad in ("MALICIOUS", None, CleanupState.CLEARING):
                                try:
                                    sm.transition(bad, "illegal")
                                    with err_lock:
                                        errors.append(f"Illegal transition succeeded: {bad!r}")
                                except InvalidStateTransitionError:
                                    with err_lock:
                                        blocked_attacks[0] += 1
                    elif role == 2:
                        # Test injection API & attribute attacks
                        for attr in ("_state", "_history", "_corrupted"):
                            try:
                                setattr(sm, attr, "POISON")
                                with err_lock:
                                    errors.append(f"setattr({attr}) succeeded")
                            except AttributeError:
                                with err_lock:
                                    blocked_attacks[0] += 1
                        try:
                            getattr(sm, "inject_state_for_test")("POISON")
                            with err_lock:
                                errors.append("inject_state_for_test existed")
                        except AttributeError:
                            with err_lock:
                                blocked_attacks[0] += 1
                    else:
                        # Read state + mutate returned history copy
                        st = sm.state
                        if not isinstance(st, CleanupState):
                            with err_lock:
                                errors.append(f"Non-enum state observed: {st!r}")
                        h = sm.history()
                        h.clear()
            except BaseException as exc:
                with err_lock:
                    errors.append(f"t{tid}: {type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=_worker, args=(i,), name=f"a9_t{i}") for i in range(16)]
        for t in threads:
            t.start()
        assert_all_threads_exited(threads, timeout=15.0)

        self.assertEqual(errors, [])
        self.assertGreater(blocked_attacks[0], 0)
        self.assertEqual(sm.state, CleanupState.IDLE)
        self.assertFalse(sm.is_corrupted)
        hist = sm.history()
        self.assertTrue(all(r["to"] in {s.value for s in CleanupState} for r in hist))
        if hist:
            self.assertEqual(hist[-1]["to"], sm.state.value)
        self.assertEqual(env["harness"].clear_api_call_count, 0)
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)
