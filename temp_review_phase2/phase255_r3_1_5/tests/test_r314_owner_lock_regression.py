"""R3.1.5 Section 11.1 & A12: Full R3.1.4 Owner Lock & Construction Regression."""

from __future__ import annotations

import threading
import unittest
from typing import List
from unittest import mock

from diagnostics.cleanup_state_machine import (
    CleanupState,
    CleanupStateMachine,
    OrderedRLock,
    OwnerLockBindingError,
    UninitializedStateMachineError,
)
from tests._helpers import assert_all_threads_exited


class TestR314OwnerLockRegression(unittest.TestCase):
    def test_unbound_production_rejected_and_no_deferred_binding(self) -> None:
        with self.assertRaises(OwnerLockBindingError):
            CleanupStateMachine()
        with self.assertRaises(OwnerLockBindingError):
            CleanupStateMachine(owner_lock=None, standalone_test_mode=False)
        for removed in ("bind_owner_lock", "_bind_owner_lock_once", "_binding_lock", "_init_hook", "_pre_commit_hook"):
            self.assertFalse(hasattr(CleanupStateMachine, removed))

    def test_16_thread_owner_lock_hijack_zero_winners(self) -> None:
        real_lock = OrderedRLock(level=1, name="r314_reg_real")
        sm = CleanupStateMachine(owner_lock=real_lock)
        barrier = threading.Barrier(16)
        winners: List[int] = []

        def _attack(tid: int) -> None:
            barrier.wait(timeout=5.0)
            fake = OrderedRLock(level=1, name=f"fake_{tid}")
            try:
                sm._owner_lock = fake
                winners.append(tid)
            except AttributeError:
                pass
            try:
                sm.owner_lock = fake
                winners.append(tid)
            except AttributeError:
                pass

        threads = [threading.Thread(target=_attack, args=(i,)) for i in range(16)]
        for t in threads:
            t.start()
        assert_all_threads_exited(threads)
        self.assertEqual(winners, [])
        self.assertIs(sm.owner_lock, real_lock)

    def test_standalone_mode_isolated_and_half_init_fail_closed(self) -> None:
        s = CleanupStateMachine(standalone_test_mode=True)
        self.assertTrue(s.is_standalone_test_mode)
        self.assertIsNone(s.owner_lock)
        s.transition(CleanupState.ACQUIRING, "standalone_ok")
        self.assertEqual(s.state, CleanupState.ACQUIRING)
        with self.assertRaises(AttributeError):
            s._standalone_test_mode = False

        raw = CleanupStateMachine.__new__(CleanupStateMachine)
        self.assertFalse(raw.is_initialized)
        with self.assertRaises(UninitializedStateMachineError):
            _ = raw.state

        real_lock = OrderedRLock(level=1, name="half_init_real")
        captured: List[CleanupStateMachine] = []
        orig_init = CleanupStateMachine.__init__

        def _cap(self_obj: CleanupStateMachine, **kw) -> None:
            captured.append(self_obj)
            orig_init(self_obj, **kw)

        with mock.patch.object(OrderedRLock, "__init__", side_effect=RuntimeError("boom")):
            with mock.patch.object(CleanupStateMachine, "__init__", _cap):
                with self.assertRaises(RuntimeError):
                    CleanupStateMachine(owner_lock=real_lock)
        self.assertFalse(captured[0].is_initialized)
        with self.assertRaises(UninitializedStateMachineError):
            _ = captured[0].state
