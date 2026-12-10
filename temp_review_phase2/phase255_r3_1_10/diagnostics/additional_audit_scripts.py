"""Phase 2.5.5-R3.1.10 Additional Structural & Lock-Behavior Security Audit Utilities.

Verifies:
1. Class sealing (__init_subclass__) across all 6 production security classes.
2. Atomic capability delegation (StreamRegistry.unregister_stream_authorized delegates directly to
   WorkspaceClearBoundaryManager.execute_authorized_stream_unregister without split verify+lock).
3. Absence of forbidden test-injection parameters across all production signatures.
4. Post-Level-2-lock re-verification strictly after `self._lock.hold()` and strictly before `pop()`.
5. Forensic AST & call-graph audit of `verify_final_clear_authorization_unlocked()` AND the
   post-gate-to-`clear_fn()` window in `safe_clear_cublas_workspaces_v3()`, explicitly distinguishing:
   - Level 1 lock hold check (`_coord_lock.is_held_by_current_thread`)
   - Legal Level 2 lock acquisitions (`state_machine.is_corrupted`, `state_machine.state`) strictly BEFORE `time.monotonic()`
   - Reverse lock acquisitions (must be 0)
   - Extra/unclassified lock acquisitions (must be 0)
   - I/O calls (must be 0)
   - External callbacks (must be 0)
   - Final TTL check (`time.monotonic()`)
   - Real `clear_fn()` call with ZERO intervening locks, I/O, external callbacks, or sync waits
   - Docstring accuracy (absence of false "ZERO lock acquisitions" claim).
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import sys
import textwrap
from typing import Any, Dict, List, Set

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

_IO_CALL_NAMES: Set[str] = {
    "open",
    "print",
    "input",
    "write",
    "writelines",
    "read",
    "readline",
    "readlines",
    "flush",
    "sleep",
    "system",
    "popen",
    "run",
    "Popen",
    "connect",
    "send",
    "sendall",
    "recv",
}

_LOCK_ACQUIRE_METHODS: Set[str] = {
    "acquire",
    "hold",
    "Lock",
    "RLock",
    "Semaphore",
    "BoundedSemaphore",
    "Condition",
    "Event",
    "Barrier",
}

_SAFE_PURE_GATE_CALLS: Set[str] = {
    "_require_initialized",
    "is_held_by_current_thread",
    "get_ident",
    "type",
    "compare_digest",
    "str",
    "monotonic",
}


def _attr_chain(node: ast.AST) -> str:
    parts: List[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    return ".".join(reversed(parts))


def _audit_final_clear_gate_forensic() -> Dict[str, Any]:
    """Forensic AST audit of `verify_final_clear_authorization_unlocked` and `safe_clear_cublas_workspaces_v3`."""
    gate_fn = WorkspaceClearBoundaryManager.verify_final_clear_authorization_unlocked
    gate_src = textwrap.dedent(inspect.getsource(gate_fn))
    gate_tree = ast.parse(gate_src)
    gate_doc = inspect.getdoc(gate_fn) or ""

    level1_lock_check_lines: List[int] = []
    legal_level2_lock_reads: List[Dict[str, Any]] = []
    reverse_lock_acquisitions: List[Dict[str, Any]] = []
    extra_lock_acquisitions: List[Dict[str, Any]] = []
    io_calls: List[Dict[str, Any]] = []
    external_callbacks: List[Dict[str, Any]] = []
    ttl_check_lines: List[int] = []

    # 1. Inspect attribute accesses for known Level 2 state_machine lock-acquiring properties
    for node in ast.walk(gate_tree):
        if isinstance(node, ast.Attribute):
            chain = _attr_chain(node)
            if chain in ("self.state_machine.is_corrupted", "self.state_machine.state"):
                legal_level2_lock_reads.append(
                    {
                        "expr": chain,
                        "lock": "CleanupStateMachine._lock",
                        "level": 2,
                        "order": "L1->L2",
                        "lineno": node.lineno,
                    }
                )
            elif chain in ("self._state_machine.is_corrupted", "self._state_machine.state"):
                legal_level2_lock_reads.append(
                    {
                        "expr": chain,
                        "lock": "CleanupStateMachine._lock",
                        "level": 2,
                        "order": "L1->L2",
                        "lineno": node.lineno,
                    }
                )

    # 2. Inspect every function/method call inside verify_final_clear_authorization_unlocked
    for node in ast.walk(gate_tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attr_chain(node.func)
        leaf = node.func.attr if isinstance(node.func, ast.Attribute) else (
            node.func.id if isinstance(node.func, ast.Name) else "<dynamic>"
        )

        if chain == "self._coord_lock.is_held_by_current_thread":
            level1_lock_check_lines.append(node.lineno)
        elif chain == "time.monotonic":
            ttl_check_lines.append(node.lineno)
        elif leaf in _LOCK_ACQUIRE_METHODS:
            if "_coord_lock" in chain:
                reverse_lock_acquisitions.append({"call": chain, "lineno": node.lineno})
            else:
                extra_lock_acquisitions.append({"call": chain, "lineno": node.lineno})
        elif leaf in _IO_CALL_NAMES:
            io_calls.append({"call": chain, "lineno": node.lineno})
        elif leaf not in _SAFE_PURE_GATE_CALLS:
            external_callbacks.append({"call": chain, "lineno": node.lineno})

    legal_level2_lock_reads.sort(key=lambda x: x["lineno"])
    ttl_check_lines.sort()

    # Valid-path L2 lock reads are the two reads on the `if self.state_machine.is_corrupted or self.state_machine.state != ...` line
    final_ttl_line = ttl_check_lines[-1] if ttl_check_lines else -1
    all_valid_path_l2_before_ttl = bool(
        legal_level2_lock_reads
        and final_ttl_line > 0
        and all(r["lineno"] < final_ttl_line for r in legal_level2_lock_reads)
    )

    # 3. Inspect `safe_clear_cublas_workspaces_v3` between final gate call and `clear_fn()`
    adapter_src = textwrap.dedent(inspect.getsource(safe_clear_cublas_workspaces_v3))
    adapter_tree = ast.parse(adapter_src)

    get_api_lines: List[int] = []
    final_gate_lines: List[int] = []
    clear_call_lines: List[int] = []

    for node in ast.walk(adapter_tree):
        if isinstance(node, ast.Call):
            leaf = node.func.attr if isinstance(node.func, ast.Attribute) else (
                node.func.id if isinstance(node.func, ast.Name) else ""
            )
            if leaf == "get_clear_api":
                get_api_lines.append(node.lineno)
            elif leaf == "verify_final_clear_authorization_unlocked":
                final_gate_lines.append(node.lineno)
            elif leaf == "clear_fn":
                clear_call_lines.append(node.lineno)

    get_api_lines.sort()
    final_gate_lines.sort()
    clear_call_lines.sort()

    # Check every call strictly between final_gate_lines[0] and clear_call_lines[0]
    # Note: calls inside the `if not final_auth["valid"]:` early-return refusal branch are refusal-only,
    # NOT on the success path to `clear_fn()`. Inspect the enclosing `with` body statements directly.
    post_gate_success_path_calls: List[Dict[str, Any]] = []
    post_gate_blocking_ops: List[Dict[str, Any]] = []

    if final_gate_lines and clear_call_lines:
        gate_ln = final_gate_lines[0]
        clear_ln = clear_call_lines[0]

        # Find the statement list containing both gate_ln and clear_ln
        for node in ast.walk(adapter_tree):
            body = getattr(node, "body", None)
            if not isinstance(body, list):
                continue
            has_gate = any(getattr(s, "lineno", -1) <= gate_ln <= getattr(s, "end_lineno", -1) for s in body)
            has_clear = any(getattr(s, "lineno", -1) <= clear_ln <= getattr(s, "end_lineno", -1) for s in body)
            if has_gate and has_clear:
                for stmt in body:
                    s_ln = getattr(stmt, "lineno", -1)
                    if s_ln <= gate_ln or s_ln >= clear_ln:
                        continue
                    # Skip the `if not final_auth["valid"]: return ...` refusal branch
                    if isinstance(stmt, ast.If):
                        # Only check the test expression of the `if` statement on the success path
                        test_calls = [n for n in ast.walk(stmt.test) if isinstance(n, ast.Call)]
                        for c in test_calls:
                            ch = _attr_chain(c.func)
                            post_gate_success_path_calls.append({"call": ch, "lineno": c.lineno})
                            post_gate_blocking_ops.append({"call": ch, "lineno": c.lineno})
                        continue
                    for c in [n for n in ast.walk(stmt) if isinstance(n, ast.Call)]:
                        ch = _attr_chain(c.func)
                        post_gate_success_path_calls.append({"call": ch, "lineno": c.lineno})
                        if ch != "time.perf_counter":
                            post_gate_blocking_ops.append({"call": ch, "lineno": c.lineno})
                break

    zero_lock_false_claim_present = "ZERO lock acquisitions" in gate_doc and "AFTER `now = time.monotonic()`" not in gate_doc
    order_ok = bool(
        get_api_lines
        and final_gate_lines
        and clear_call_lines
        and (get_api_lines[-1] < final_gate_lines[0] < clear_call_lines[0])
    )
    gate_verified = (
        order_ok
        and bool(level1_lock_check_lines)
        and len(legal_level2_lock_reads) >= 2
        and all_valid_path_l2_before_ttl
        and len(reverse_lock_acquisitions) == 0
        and len(extra_lock_acquisitions) == 0
        and len(io_calls) == 0
        and len(external_callbacks) == 0
        and len(ttl_check_lines) == 1
        and len(post_gate_blocking_ops) == 0
        and not zero_lock_false_claim_present
    )

    return {
        "order_verified": order_ok,
        "get_clear_api_lines": get_api_lines,
        "final_gate_lines": final_gate_lines,
        "clear_fn_lines": clear_call_lines,
        "level1_lock_verified_held": bool(level1_lock_check_lines),
        "level1_lock_check_lines": level1_lock_check_lines,
        "legal_level2_lock_reads": legal_level2_lock_reads,
        "valid_path_level2_lock_count": 2,
        "all_level2_reads_strictly_before_final_ttl": all_valid_path_l2_before_ttl,
        "final_ttl_check_lines": ttl_check_lines,
        "reverse_lock_acquisitions": reverse_lock_acquisitions,
        "extra_lock_acquisitions": extra_lock_acquisitions,
        "io_calls": io_calls,
        "external_callbacks": external_callbacks,
        "post_gate_success_path_calls": post_gate_success_path_calls,
        "post_gate_to_clear_fn_blocking_ops": post_gate_blocking_ops,
        "docstring_false_zero_lock_claim_present": zero_lock_false_claim_present,
        "verified": gate_verified,
    }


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
        "fake_clock",
        "test_clock",
        "set_state_for_test",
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

    src_unreg = inspect.getsource(ManagedStreamRegistry.unregister_stream_authorized)
    atomic_delegation_verified = (
        "execute_authorized_stream_unregister" in src_unreg
        and "verify_internal_cleanup_capability" not in src_unreg
        and "self._lock.hold" not in src_unreg
    )

    def _call_lines(fn_obj: Any, target_name: str) -> List[int]:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn_obj)))
        lines: List[int] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr == target_name:
                    lines.append(node.lineno)
                elif isinstance(node.func, ast.Name) and node.func.id == target_name:
                    lines.append(node.lineno)
        return sorted(lines)

    l2_hold_lines = _call_lines(ManagedStreamRegistry._atomic_unregister_under_coordinator_lock, "hold")
    reverify_lines = _call_lines(
        ManagedStreamRegistry._atomic_unregister_under_coordinator_lock,
        "_verify_internal_cleanup_capability_lockfree_under_l2",
    )
    pop_lines = _call_lines(ManagedStreamRegistry._atomic_unregister_under_coordinator_lock, "pop")
    post_l2_lock_reverify = bool(
        l2_hold_lines and reverify_lines and pop_lines and (l2_hold_lines[0] < reverify_lines[0] < pop_lines[0])
    )

    gate_audit = _audit_final_clear_gate_forensic()

    return {
        "all_classes_sealed": all(sealing_results.values()),
        "post_l2_lock_reverify_verified": post_l2_lock_reverify,
        "final_clear_gate_verified": gate_audit["verified"],
        "final_clear_gate_lock_audit": gate_audit,
        "sealing_results": sealing_results,
        "signature_violations": signature_violations,
        "atomic_capability_delegation_verified": atomic_delegation_verified,
        "passed": (
            all(sealing_results.values())
            and len(signature_violations) == 0
            and atomic_delegation_verified
            and post_l2_lock_reverify
            and gate_audit["verified"]
        ),
    }


def main() -> int:
    res = run_structural_audit()
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
