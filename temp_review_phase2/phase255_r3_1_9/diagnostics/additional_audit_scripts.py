"""Phase 2.5.5-R3.1.9 Additional Structural & Security Audit Utilities.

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
        "WorkspaceClearBoundaryManager.verify_final_clear_authorization_unlocked": WorkspaceClearBoundaryManager.verify_final_clear_authorization_unlocked,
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

    import ast as _ast, textwrap as _tw

    def _call_lines(fn_obj, target_name: str) -> List[int]:
        tree = _ast.parse(_tw.dedent(inspect.getsource(fn_obj)))
        lines: List[int] = []
        for node in _ast.walk(tree):
            if isinstance(node, _ast.Call):
                if isinstance(node.func, _ast.Attribute) and node.func.attr == target_name:
                    lines.append(node.lineno)
                elif isinstance(node.func, _ast.Name) and node.func.id == target_name:
                    lines.append(node.lineno)
        return sorted(lines)

    l2_hold_lines = _call_lines(ManagedStreamRegistry._atomic_unregister_under_coordinator_lock, "hold")
    reverify_lines = _call_lines(ManagedStreamRegistry._atomic_unregister_under_coordinator_lock, "_verify_internal_cleanup_capability_lockfree_under_l2")
    pop_lines = _call_lines(ManagedStreamRegistry._atomic_unregister_under_coordinator_lock, "pop")
    post_l2_lock_reverify = bool(
        l2_hold_lines and reverify_lines and pop_lines and (l2_hold_lines[0] < reverify_lines[0] < pop_lines[0])
    )

    get_api_lines = _call_lines(safe_clear_cublas_workspaces_v3, "get_clear_api")
    final_gate_lines = _call_lines(safe_clear_cublas_workspaces_v3, "verify_final_clear_authorization_unlocked")
    clear_call_lines = _call_lines(safe_clear_cublas_workspaces_v3, "clear_fn")
    final_clear_gate_verified = bool(
        get_api_lines and final_gate_lines and clear_call_lines and (get_api_lines[-1] < final_gate_lines[0] < clear_call_lines[0])
    )

    return {
        "all_classes_sealed": all(sealing_results.values()),
        "post_l2_lock_reverify_verified": post_l2_lock_reverify,
        "final_clear_gate_verified": final_clear_gate_verified,
        "sealing_results": sealing_results,
        "signature_violations": signature_violations,
        "atomic_capability_delegation_verified": atomic_delegation_verified,
        "passed": (
            all(sealing_results.values())
            and len(signature_violations) == 0
            and atomic_delegation_verified
            and post_l2_lock_reverify
            and final_clear_gate_verified
        ),
    }


def main() -> int:
    res = run_structural_audit()
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
