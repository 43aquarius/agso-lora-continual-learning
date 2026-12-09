"""Phase 2.5.5-R3.1.8 Additional Structural & Security Audit Utilities.

Verifies:
1. Class sealing (__init_subclass__) across all 6 production security classes.
2. Atomic capability delegation (StreamRegistry.unregister_stream_authorized delegates directly to
   WorkspaceClearBoundaryManager.execute_authorized_stream_unregister without split verify+lock).
3. Absence of join_fn_override / pre_critical_section_hook / inside_critical_section_hook across
   all production signatures.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diagnostics.cleanup_state_machine import CleanupStateMachine
from diagnostics.stream_registry import InternalCleanupCapability, ManagedStreamRegistry
from diagnostics.worker_registry import ManagedWorkerRegistry
from diagnostics.workspace_clear_adapter import (
    run_guarded_worker_and_clear_v3,
    safe_clear_cublas_workspaces_v3,
)
from diagnostics.workspace_clear_authorization import (
    TransactionCoordinator,
    WorkspaceClearBoundaryManager,
)


def run_structural_audit() -> Dict[str, Any]:
    sealed_classes = [
        ManagedWorkerRegistry,
        ManagedStreamRegistry,
        InternalCleanupCapability,
        TransactionCoordinator,
        WorkspaceClearBoundaryManager,
        CleanupStateMachine,
    ]
    sealing_results: Dict[str, bool] = {}
    for cls in sealed_classes:
        try:
            type(f"_Sub_{cls.__name__}", (cls,), {})
            sealing_results[cls.__name__] = False
        except TypeError:
            sealing_results[cls.__name__] = True

    forbidden_params = {
        "join_fn_override",
        "pre_critical_section_hook",
        "inside_critical_section_hook",
        "bypass_admission_for_test",
        "clock_override",
        "time_provider_for_test",
    }
    checked_callables = {
        "ManagedWorkerRegistry.join_worker": ManagedWorkerRegistry.join_worker,
        "safe_clear_cublas_workspaces_v3": safe_clear_cublas_workspaces_v3,
        "run_guarded_worker_and_clear_v3": run_guarded_worker_and_clear_v3,
        "TransactionCoordinator.begin_transaction": TransactionCoordinator.begin_transaction,
        "ManagedStreamRegistry.register_stream": ManagedStreamRegistry.register_stream,
        "ManagedStreamRegistry.replace_stream": ManagedStreamRegistry.replace_stream,
        "ManagedStreamRegistry.unregister_stream": ManagedStreamRegistry.unregister_stream,
        "ManagedStreamRegistry.update_stream_capture_probe": ManagedStreamRegistry.update_stream_capture_probe,
        "ManagedStreamRegistry.set_unmanaged_external_streams_possible": ManagedStreamRegistry.set_unmanaged_external_streams_possible,
        "WorkspaceClearBoundaryManager.acquire_authorization": WorkspaceClearBoundaryManager.acquire_authorization,
        "WorkspaceClearBoundaryManager.cleanup_critical_section": WorkspaceClearBoundaryManager.cleanup_critical_section,
        "WorkspaceClearBoundaryManager.issue_internal_cleanup_capability": WorkspaceClearBoundaryManager.issue_internal_cleanup_capability,
        "WorkspaceClearBoundaryManager.execute_authorized_stream_unregister": WorkspaceClearBoundaryManager.execute_authorized_stream_unregister,
        "WorkspaceClearBoundaryManager.verify_internal_cleanup_capability": WorkspaceClearBoundaryManager.verify_internal_cleanup_capability,
    }
    signature_violations: List[str] = []
    for name, fn in checked_callables.items():
        sig = inspect.signature(fn)
        for pname in sig.parameters:
            if pname in forbidden_params:
                signature_violations.append(f"{name}:{pname}")

    # Verify unregister_stream_authorized delegates directly to execute_authorized_stream_unregister
    src_unreg = inspect.getsource(ManagedStreamRegistry.unregister_stream_authorized)
    atomic_delegation_verified = (
        "execute_authorized_stream_unregister" in src_unreg
        and "verify_internal_cleanup_capability" not in src_unreg
        and "self._lock.hold" not in src_unreg
    )

    return {
        "all_classes_sealed": all(sealing_results.values()),
        "sealing_results": sealing_results,
        "signature_violations": signature_violations,
        "atomic_capability_delegation_verified": atomic_delegation_verified,
        "passed": (
            all(sealing_results.values())
            and len(signature_violations) == 0
            and atomic_delegation_verified
        ),
    }


def main() -> int:
    res = run_structural_audit()
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
