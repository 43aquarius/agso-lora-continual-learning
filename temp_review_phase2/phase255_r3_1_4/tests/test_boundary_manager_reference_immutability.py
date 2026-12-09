"""Phase 2.5.5-R3.1.4 Section 7 & 11: BoundaryManager Reference Immutability Tests (G4, G5, Attack H, Attack J)."""

from __future__ import annotations

import threading
import unittest
from typing import List
from unittest import mock

from diagnostics import workspace_clear_authorization as wca_mod
from diagnostics.cleanup_state_machine import (
    CleanupState,
    CleanupStateMachine,
    OrderedRLock,
    UninitializedStateMachineError,
)
from diagnostics.stream_registry import ManagedStreamRegistry
from diagnostics.worker_registry import ManagedWorkerRegistry
from diagnostics.workspace_clear_adapter import make_v3_env, safe_clear_cublas_workspaces_v3
from diagnostics.workspace_clear_authorization import (
    TransactionCoordinator,
    WorkspaceClearBoundaryManager,
)
from tests._helpers import (
    assert_all_gates_unblocked,
    assert_all_locks_released,
    assert_all_threads_exited,
)


class TestBoundaryManagerReferenceImmutability(unittest.TestCase):
    """Covers G4, G5, Attack H (install independent fake SM), Attack J (concurrent ref race), and half-init BM."""

    def test_g4_and_attack_h_state_machine_replacement_and_deletion_blocked(self) -> None:
        """G4 & Attack H: Attacker creates independent fake SM (standalone or with fake lock) and tries to install it."""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        harness = env["harness"]
        orig_sm = bm.state_machine
        orig_sm_id = id(orig_sm)

        fake_lock = OrderedRLock(level=1, name="attackH_fake_lock")
        fake_prod_sm = CleanupStateMachine(owner_lock=fake_lock)
        fake_standalone_sm = CleanupStateMachine(standalone_test_mode=True)

        for fake_sm in (fake_prod_sm, fake_standalone_sm):
            with self.assertRaises(AttributeError):
                bm.state_machine = fake_sm  # type: ignore[misc]
            with self.assertRaises(AttributeError):
                bm._state_machine = fake_sm  # type: ignore[misc]

        with self.assertRaises(AttributeError):
            del bm.state_machine  # type: ignore[misc]
        with self.assertRaises(AttributeError):
            del bm._state_machine  # type: ignore[misc]

        # Identity preserved and normal cleanup still operates on original state machine
        self.assertIs(bm.state_machine, orig_sm)
        self.assertEqual(id(bm.state_machine), orig_sm_id)
        self.assertIs(bm.state_machine.owner_lock, bm._coord_lock)

        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertTrue(res["succeeded"])
        self.assertEqual(harness.clear_api_call_count, 1)
        self.assertGreater(len(orig_sm.history()), 0)
        self.assertEqual(fake_prod_sm.history(), [])
        self.assertEqual(fake_standalone_sm.history(), [])
        assert_all_locks_released(bm)
        assert_all_gates_unblocked(bm)

    def test_g5_coord_lock_replacement_and_deletion_blocked(self) -> None:
        """G5: Replacing or deleting bm._coord_lock or bm.coord_lock MUST fail; identity invariant holds."""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        orig_lock = bm._coord_lock
        orig_lock_id = id(orig_lock)
        fake_lock = OrderedRLock(level=1, name="g5_fake_coord")

        for attr in ("_coord_lock", "coord_lock"):
            with self.assertRaises(AttributeError):
                setattr(bm, attr, fake_lock)
            with self.assertRaises(AttributeError):
                delattr(bm, attr)

        self.assertIs(bm._coord_lock, orig_lock)
        self.assertIs(bm.coord_lock, orig_lock)
        self.assertEqual(id(bm._coord_lock), orig_lock_id)
        self.assertIs(bm.state_machine.owner_lock, bm._coord_lock)

        # Subclassing BoundaryManager is also sealed
        with self.assertRaises(TypeError):
            class EvilBM(WorkspaceClearBoundaryManager):
                pass

    def test_attack_j_concurrent_reference_reads_and_replacement_attacks(self) -> None:
        """Attack J: 16 threads concurrently read state_machine/coord_lock while attacking references."""
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        orig_sm = bm.state_machine
        orig_lock = bm._coord_lock

        num_threads = 16
        rounds = 200
        barrier = threading.Barrier(num_threads)
        errors: List[str] = []

        def worker(tid: int) -> None:
            fake_lock = OrderedRLock(level=1, name=f"atkJ_lock_{tid}")
            fake_sm = CleanupStateMachine(owner_lock=fake_lock)
            barrier.wait(timeout=5.0)
            for _ in range(rounds):
                if bm.state_machine is not orig_sm:
                    errors.append(f"T{tid}: state_machine identity drifted!")
                if bm._coord_lock is not orig_lock:
                    errors.append(f"T{tid}: _coord_lock identity drifted!")
                if bm.state_machine.owner_lock is not bm._coord_lock:
                    errors.append(f"T{tid}: owner_lock != _coord_lock!")
                for target_attr, val in [
                    ("state_machine", fake_sm),
                    ("_state_machine", fake_sm),
                    ("_coord_lock", fake_lock),
                    ("coord_lock", fake_lock),
                ]:
                    try:
                        setattr(bm, target_attr, val)
                        errors.append(f"T{tid}: setattr({target_attr}) succeeded!")
                    except AttributeError:
                        pass

        threads = [threading.Thread(target=worker, args=(i,), name=f"atkJ_t{i}") for i in range(num_threads)]
        for t in threads:
            t.start()
        assert_all_threads_exited(threads, timeout=15.0)

        self.assertEqual(errors, [])
        self.assertIs(bm.state_machine, orig_sm)
        self.assertIs(bm._coord_lock, orig_lock)
        self.assertIs(bm.state_machine.owner_lock, bm._coord_lock)

    def test_half_initialized_boundary_manager_fails_closed(self) -> None:
        """Half-initialized BoundaryManager (__new__ or __init__ exception) cannot be used."""
        raw_bm = WorkspaceClearBoundaryManager.__new__(WorkspaceClearBoundaryManager)
        self.assertFalse(raw_bm.is_initialized)

        captured: List[WorkspaceClearBoundaryManager] = []
        orig_init = WorkspaceClearBoundaryManager.__init__

        def _cap(self_obj: WorkspaceClearBoundaryManager, *args, **kwargs) -> None:
            captured.append(self_obj)
            orig_init(self_obj, *args, **kwargs)

        wr = ManagedWorkerRegistry()
        sr = ManagedStreamRegistry(unmanaged_external_streams_possible=False)
        tx = TransactionCoordinator()

        with mock.patch.object(wca_mod, "CleanupStateMachine", side_effect=RuntimeError("injected_bm_sm_crash")):
            with mock.patch.object(WorkspaceClearBoundaryManager, "__init__", _cap):
                with self.assertRaises(RuntimeError):
                    WorkspaceClearBoundaryManager(wr, sr, tx)

        self.assertEqual(len(captured), 1)
        half_bm = captured[0]
        self.assertFalse(half_bm.is_initialized)

        for broken in (raw_bm, half_bm):
            with self.assertRaises(UninitializedStateMachineError):
                _ = broken.state_machine
            with self.assertRaises(UninitializedStateMachineError):
                _ = broken.coord_lock
            with self.assertRaises(UninitializedStateMachineError):
                broken.acquire_authorization("cuda:0")
            with self.assertRaises(UninitializedStateMachineError):
                broken.transition_state_or_raise(CleanupState.IDLE, CleanupState.ACQUIRING)
            with self.assertRaises(UninitializedStateMachineError):
                broken.admission_gates_snapshot()


if __name__ == "__main__":
    unittest.main()
