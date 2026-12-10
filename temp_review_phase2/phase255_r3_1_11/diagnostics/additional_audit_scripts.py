"""Phase 2.5.5-R3.1.11 Control-Flow-Aware Forensic AST & Structural Security Auditor.

Fixes R3.1.10's AST conditional-branch bypass (`if isinstance(stmt, ast.If): continue`) by
implementing a fail-closed control-flow analyzer for the window between
`verify_final_clear_authorization_unlocked()` and `clear_fn()`, as well as inside
`verify_final_clear_authorization_unlocked()` itself.

Capabilities:
1. Class sealing (__init_subclass__) across all 6 production security classes.
2. Atomic capability delegation & post-Level-2-lock re-verification ordering.
3. Forbidden test-injection parameter signature scanning.
4. Full Control-Flow Forensic AST Audit (`audit_post_gate_control_flow_source`):
   - Handles `if`, `if/else`, `if/elif/else`, nested `if`, `try/except/else/finally`,
     `with`, `for`, `while`, ternary `ast.IfExp`, short-circuit `ast.BoolOp`,
     local variable aliases, dynamic calls (`getattr()()`, subscript calls, unknown callables),
     and marks unsupported constructs (`match`, `async with/for`, `yield`, `await`) as `UNSUPPORTED`.
   - Recognizes ONLY the exact AST-verified authorization refusal branch
     (`if not <auth_var>["valid"]: ...` with empty `orelse`, 100% terminating paths via
     `return`/`raise`, zero fall-through to `clear_fn()`, and strictly allowlisted refusal ops).
   - Categorizes findings into:
     `LOCK_OPERATION`, `IO_OPERATION`, `CUDA_SYNC_OPERATION`, `DYNAMIC_CALL`,
     `EXTERNAL_CALLBACK`, `REFUSAL_BRANCH_FALLTHROUGH`, `REFUSAL_BRANCH_UNSAFE_OP`,
     `POST_TTL_GATE_VIOLATION`, `UNSUPPORTED_CONTROL_FLOW`.
   - Fails closed whenever any unprovable or unknown operation/control-flow is encountered.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import sys
import textwrap
from typing import Any, Dict, List, Optional, Set, Tuple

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

_LOCK_CALL_NAMES: Set[str] = {
    "acquire",
    "hold",
    "wait",
    "join",
    "Lock",
    "RLock",
    "OrderedRLock",
    "Semaphore",
    "BoundedSemaphore",
    "Condition",
    "Event",
    "Barrier",
}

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
    "call",
    "check_call",
    "check_output",
    "connect",
    "send",
    "sendall",
    "recv",
    "urlopen",
    "get",  # only when on requests/http/urllib; handled specially below
    "post",
}

_CUDA_SYNC_CALL_NAMES: Set[str] = {
    "synchronize",
    "synchronize_device",
    "synchronize_managed_streams",
    "empty_cache",
    "ipc_collect",
    "check_cuda_health",
    "get_allocator_stats",
    "get_clear_api",
    "wait_stream",
    "wait_event",
}

_DYNAMIC_BUILTINS: Set[str] = {
    "getattr",
    "eval",
    "exec",
    "__import__",
    "import_module",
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

# Strict minimal allowlist for operations strictly inside the verified refusal branch
_ALLOWED_REFUSAL_BRANCH_CHAINS: Set[str] = {
    "str",
    "boundary_manager.abort_active_state",
    "_refuse",
}

# Strict minimal allowlist for operations on the post-gate success path before clear_fn()
_ALLOWED_POST_GATE_SUCCESS_CHAINS: Set[str] = {
    "time.perf_counter",
    "clear_fn",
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
    return ""


def _resolve_alias(chain: str, aliases: Dict[str, str]) -> str:
    if not chain:
        return ""
    head, *rest = chain.split(".")
    if head in aliases:
        target = aliases[head]
        return ".".join([target] + rest) if rest else target
    return chain


def _classify_call(node: ast.Call, aliases: Dict[str, str]) -> Dict[str, Any]:
    """Classify any ast.Call node into a concrete security risk category (fail-closed)."""
    # 1. Dynamic call patterns: getattr(...)(), funcs[0](), (expr)()
    if isinstance(node.func, ast.Call):
        inner_chain = _attr_chain(node.func.func)
        return {
            "category": "DYNAMIC_CALL",
            "call": f"{inner_chain or '<call>'}(...)()",
            "ast_node": type(node).__name__,
            "lineno": node.lineno,
            "reason": f"Dynamic invocation via nested call ({inner_chain or 'unknown'}) cannot be proven non-blocking",
        }
    if isinstance(node.func, ast.Subscript):
        return {
            "category": "DYNAMIC_CALL",
            "call": "<subscript>()",
            "ast_node": type(node).__name__,
            "lineno": node.lineno,
            "reason": "Dynamic subscript call cannot be statically verified",
        }
    if not isinstance(node.func, (ast.Name, ast.Attribute)):
        return {
            "category": "DYNAMIC_CALL",
            "call": "<dynamic_expr>()",
            "ast_node": type(node).__name__,
            "lineno": node.lineno,
            "reason": "Dynamic callable expression cannot be statically verified",
        }

    raw_chain = _attr_chain(node.func)
    resolved_chain = _resolve_alias(raw_chain, aliases)
    leaf = resolved_chain.split(".")[-1] if resolved_chain else ""
    root = resolved_chain.split(".")[0] if resolved_chain else ""

    # Exact allowed pure ops on post-gate success path
    if resolved_chain in _ALLOWED_POST_GATE_SUCCESS_CHAINS:
        return {
            "category": "ALLOWED_PURE_OP",
            "call": resolved_chain,
            "ast_node": type(node).__name__,
            "lineno": node.lineno,
            "reason": "Explicitly allowlisted pure timing or target clear_fn call",
        }

    # Dynamic builtins
    if leaf in _DYNAMIC_BUILTINS:
        return {
            "category": "DYNAMIC_CALL",
            "call": resolved_chain or raw_chain,
            "ast_node": type(node).__name__,
            "lineno": node.lineno,
            "reason": f"Dynamic reflection/execution builtin '{leaf}' is prohibited",
        }

    # Lock & synchronization primitives
    if leaf in _LOCK_CALL_NAMES or root == "threading":
        return {
            "category": "LOCK_OPERATION",
            "call": resolved_chain or raw_chain,
            "ast_node": type(node).__name__,
            "lineno": node.lineno,
            "reason": f"Lock or thread-wait primitive '{resolved_chain}' detected",
        }

    # CUDA/C++ synchronization operations
    if leaf in _CUDA_SYNC_CALL_NAMES or "cuda" in resolved_chain.lower():
        return {
            "category": "CUDA_SYNC_OPERATION",
            "call": resolved_chain or raw_chain,
            "ast_node": type(node).__name__,
            "lineno": node.lineno,
            "reason": f"CUDA/runtime synchronization call '{resolved_chain}' detected",
        }

    # I/O & sleep operations
    if (
        (leaf in _IO_CALL_NAMES and leaf != "get")
        or (leaf == "get" and root in {"requests", "http", "urllib", "session"})
        or root in {"subprocess", "socket", "urllib", "requests", "os", "shutil", "pathlib"}
    ):
        return {
            "category": "IO_OPERATION",
            "call": resolved_chain or raw_chain,
            "ast_node": type(node).__name__,
            "lineno": node.lineno,
            "reason": f"Blocking I/O or sleep operation '{resolved_chain}' detected",
        }

    # If the callee was bound from a local variable alias to an unknown/dynamic source
    if raw_chain and raw_chain.split(".")[0] in aliases and aliases[raw_chain.split(".")[0]] == "<DYNAMIC>":
        return {
            "category": "DYNAMIC_CALL",
            "call": raw_chain,
            "ast_node": type(node).__name__,
            "lineno": node.lineno,
            "reason": f"Indirect call through dynamic local variable '{raw_chain}' cannot be verified",
        }

    # Fail-closed: any other function or method call is classified as EXTERNAL_CALLBACK / UNKNOWN
    return {
        "category": "EXTERNAL_CALLBACK",
        "call": resolved_chain or raw_chain or "<unknown>",
        "ast_node": type(node).__name__,
        "lineno": node.lineno,
        "reason": f"Unverified external/helper call '{resolved_chain or raw_chain}' rejected fail-closed",
    }


def _block_always_terminates(stmts: List[ast.stmt]) -> bool:
    """Return True ONLY if every reachable path through `stmts` terminates via Return or Raise."""
    for stmt in stmts:
        if isinstance(stmt, (ast.Return, ast.Raise)):
            return True
        if isinstance(stmt, ast.If):
            if stmt.orelse and _block_always_terminates(stmt.body) and _block_always_terminates(stmt.orelse):
                return True
        elif isinstance(stmt, ast.Try):
            if stmt.finalbody and _block_always_terminates(stmt.finalbody):
                return True
            body_or_else_term = _block_always_terminates(stmt.body) or (
                bool(stmt.orelse) and _block_always_terminates(stmt.orelse)
            )
            handlers_term = all(_block_always_terminates(h.body) for h in stmt.handlers)
            if body_or_else_term and handlers_term:
                return True
        elif isinstance(stmt, ast.With):
            if _block_always_terminates(stmt.body):
                return True
    return False


def _is_negated_auth_valid_test(test: ast.expr, auth_var: str) -> bool:
    """Strictly verify AST shape of `not <auth_var>["valid"]` or `not <auth_var>.get("valid")`."""
    if not isinstance(test, ast.UnaryOp) or not isinstance(test.op, ast.Not):
        return False
    op = test.operand
    if isinstance(op, ast.Subscript):
        if isinstance(op.value, ast.Name) and op.value.id == auth_var:
            sl = op.slice
            if isinstance(sl, ast.Constant) and sl.value == "valid":
                return True
    if isinstance(op, ast.Call) and isinstance(op.func, ast.Attribute):
        if (
            isinstance(op.func.value, ast.Name)
            and op.func.value.id == auth_var
            and op.func.attr == "get"
            and len(op.args) >= 1
            and isinstance(op.args[0], ast.Constant)
            and op.args[0].value == "valid"
        ):
            return True
    return False


def _audit_refusal_branch_body(
    stmts: List[ast.stmt], auth_var: str, aliases: Dict[str, str]
) -> List[Dict[str, Any]]:
    """Verify that the authorization-refusal branch contains ZERO hidden dangerous ops."""
    findings: List[Dict[str, Any]] = []
    allowed_chains = set(_ALLOWED_REFUSAL_BRANCH_CHAINS) | {f"{auth_var}.get"}
    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                raw_chain = _attr_chain(node.func)
                resolved = _resolve_alias(raw_chain, aliases)
                if resolved in allowed_chains:
                    continue
                cls = _classify_call(node, aliases)
                findings.append(
                    {
                        "category": "REFUSAL_BRANCH_UNSAFE_OP",
                        "underlying_category": cls["category"],
                        "call": cls["call"],
                        "ast_node": type(node).__name__,
                        "lineno": node.lineno,
                        "reason": f"Unapproved operation inside authorization refusal branch: {cls['reason']}",
                    }
                )
    return findings


def _audit_expr_calls(
    expr: Optional[ast.AST],
    aliases: Dict[str, str],
    findings: List[Dict[str, Any]],
    *,
    allow_clear_fn: bool = False,
    context_label: str = "expr",
) -> None:
    """Walk an expression (including IfExp, BoolOp, comprehensions, NamedExpr) and flag all non-allowed calls."""
    if expr is None:
        return
    for node in ast.walk(expr):
        if isinstance(node, (ast.Yield, ast.YieldFrom, ast.Await)):
            findings.append(
                {
                    "category": "UNSUPPORTED_CONTROL_FLOW",
                    "call": type(node).__name__,
                    "ast_node": type(node).__name__,
                    "lineno": getattr(node, "lineno", -1),
                    "reason": f"Unsupported async/generator expression in {context_label}",
                }
            )
        elif isinstance(node, ast.Call):
            cls = _classify_call(node, aliases)
            if cls["category"] == "ALLOWED_PURE_OP":
                if cls["call"] == "clear_fn" and not allow_clear_fn:
                    continue
                continue
            cls["context"] = context_label
            findings.append(cls)


def _update_aliases_from_assign(stmt: ast.stmt, aliases: Dict[str, str]) -> None:
    """Track simple local alias bindings like `fn = time.sleep` or `cb = get_cb()`."""
    target_names: List[str] = []
    value: Optional[ast.expr] = None
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
        target_names = [stmt.targets[0].id]
        value = stmt.value
    elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        target_names = [stmt.target.id]
        value = stmt.value
    if not target_names or value is None:
        return
    rhs_chain = _attr_chain(value)
    for tname in target_names:
        if rhs_chain:
            aliases[tname] = _resolve_alias(rhs_chain, aliases)
        elif isinstance(value, (ast.Constant, ast.Dict, ast.List, ast.Tuple, ast.Set)):
            aliases.pop(tname, None)
        else:
            aliases[tname] = "<DYNAMIC>"


def _contains_clear_fn_call(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _attr_chain(sub.func) == "clear_fn":
            return True
    return False


def _audit_stmt_list_to_clear_fn(
    stmts: List[ast.stmt],
    *,
    auth_var: str,
    aliases: Dict[str, str],
    findings: List[Dict[str, Any]],
    refusal_branches_verified: List[int],
    stop_at_clear_fn: bool = True,
) -> bool:
    """Recursively audit every reachable statement on the path from final gate to `clear_fn()`.

    Returns True if `clear_fn()` was reached and scanning stopped.
    """
    local_aliases = dict(aliases)
    for stmt in stmts:
        # Stop immediately upon reaching the `clear_fn()` statement itself
        if stop_at_clear_fn and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            if _attr_chain(stmt.value.func) == "clear_fn":
                return True

        # 1. Special handling ONLY for the strictly verified authorization refusal branch
        if isinstance(stmt, ast.If):
            if _is_negated_auth_valid_test(stmt.test, auth_var):
                # Must terminate unconditionally on all paths inside body, and must have no dangerous ops
                if not _block_always_terminates(stmt.body):
                    findings.append(
                        {
                            "category": "REFUSAL_BRANCH_FALLTHROUGH",
                            "call": f"if not {auth_var}['valid']",
                            "ast_node": "If",
                            "lineno": stmt.lineno,
                            "reason": "Authorization refusal branch does not unconditionally terminate and may fall through to clear_fn()",
                        }
                    )
                ref_findings = _audit_refusal_branch_body(stmt.body, auth_var, local_aliases)
                findings.extend(ref_findings)
                if not ref_findings and _block_always_terminates(stmt.body):
                    refusal_branches_verified.append(stmt.lineno)
                # If `orelse` exists on the refusal branch, `orelse` IS the success path and MUST be audited!
                if stmt.orelse:
                    reached = _audit_stmt_list_to_clear_fn(
                        stmt.orelse,
                        auth_var=auth_var,
                        aliases=local_aliases,
                        findings=findings,
                        refusal_branches_verified=refusal_branches_verified,
                        stop_at_clear_fn=stop_at_clear_fn,
                    )
                    if reached:
                        return True
                continue

            # Any other `if` / `if-else` / `if-elif-else` / nested `if`: audit test + BOTH branches!
            _audit_expr_calls(stmt.test, local_aliases, findings, context_label="if_test")
            reached_body = _audit_stmt_list_to_clear_fn(
                stmt.body,
                auth_var=auth_var,
                aliases=local_aliases,
                findings=findings,
                refusal_branches_verified=refusal_branches_verified,
                stop_at_clear_fn=stop_at_clear_fn,
            )
            reached_else = False
            if stmt.orelse:
                reached_else = _audit_stmt_list_to_clear_fn(
                    stmt.orelse,
                    auth_var=auth_var,
                    aliases=local_aliases,
                    findings=findings,
                    refusal_branches_verified=refusal_branches_verified,
                    stop_at_clear_fn=stop_at_clear_fn,
                )
            if reached_body or reached_else:
                return True
            continue

        # 2. Try / Except / Else / Finally
        if isinstance(stmt, ast.Try):
            contains_clear = stop_at_clear_fn and _contains_clear_fn_call(stmt)
            reached = _audit_stmt_list_to_clear_fn(
                stmt.body,
                auth_var=auth_var,
                aliases=local_aliases,
                findings=findings,
                refusal_branches_verified=refusal_branches_verified,
                stop_at_clear_fn=stop_at_clear_fn,
            )
            # Always audit `finally` (even if try contains clear_fn, a lock/callback in finally is flagged)
            if stmt.finalbody:
                _audit_stmt_list_to_clear_fn(
                    stmt.finalbody,
                    auth_var=auth_var,
                    aliases=local_aliases,
                    findings=findings,
                    refusal_branches_verified=refusal_branches_verified,
                    stop_at_clear_fn=False,
                )
            if contains_clear and reached:
                return True
            for handler in stmt.handlers:
                _audit_stmt_list_to_clear_fn(
                    handler.body,
                    auth_var=auth_var,
                    aliases=local_aliases,
                    findings=findings,
                    refusal_branches_verified=refusal_branches_verified,
                    stop_at_clear_fn=stop_at_clear_fn,
                )
            if stmt.orelse:
                _audit_stmt_list_to_clear_fn(
                    stmt.orelse,
                    auth_var=auth_var,
                    aliases=local_aliases,
                    findings=findings,
                    refusal_branches_verified=refusal_branches_verified,
                    stop_at_clear_fn=stop_at_clear_fn,
                )
            continue

        # 3. With statement (context managers can acquire locks or I/O!)
        if isinstance(stmt, ast.With):
            for item in stmt.items:
                _audit_expr_calls(item.context_expr, local_aliases, findings, context_label="with_context")
            reached = _audit_stmt_list_to_clear_fn(
                stmt.body,
                auth_var=auth_var,
                aliases=local_aliases,
                findings=findings,
                refusal_branches_verified=refusal_branches_verified,
                stop_at_clear_fn=stop_at_clear_fn,
            )
            if reached:
                return True
            continue

        # 4. Loops (`for`, `while`)
        if isinstance(stmt, ast.For):
            _audit_expr_calls(stmt.iter, local_aliases, findings, context_label="for_iter")
            _audit_stmt_list_to_clear_fn(
                stmt.body,
                auth_var=auth_var,
                aliases=local_aliases,
                findings=findings,
                refusal_branches_verified=refusal_branches_verified,
                stop_at_clear_fn=stop_at_clear_fn,
            )
            if stmt.orelse:
                _audit_stmt_list_to_clear_fn(
                    stmt.orelse,
                    auth_var=auth_var,
                    aliases=local_aliases,
                    findings=findings,
                    refusal_branches_verified=refusal_branches_verified,
                    stop_at_clear_fn=stop_at_clear_fn,
                )
            continue

        if isinstance(stmt, ast.While):
            _audit_expr_calls(stmt.test, local_aliases, findings, context_label="while_test")
            _audit_stmt_list_to_clear_fn(
                stmt.body,
                auth_var=auth_var,
                aliases=local_aliases,
                findings=findings,
                refusal_branches_verified=refusal_branches_verified,
                stop_at_clear_fn=stop_at_clear_fn,
            )
            if stmt.orelse:
                _audit_stmt_list_to_clear_fn(
                    stmt.orelse,
                    auth_var=auth_var,
                    aliases=local_aliases,
                    findings=findings,
                    refusal_branches_verified=refusal_branches_verified,
                    stop_at_clear_fn=stop_at_clear_fn,
                )
            continue

        # 5. Simple statements (Assign, AnnAssign, AugAssign, Expr, Return, Raise, Pass, Assert, Delete)
        if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            _audit_expr_calls(getattr(stmt, "value", None), local_aliases, findings, context_label="assign_value")
            _update_aliases_from_assign(stmt, local_aliases)
            continue
        if isinstance(stmt, ast.Expr):
            _audit_expr_calls(stmt.value, local_aliases, findings, context_label="expr_stmt")
            continue
        if isinstance(stmt, (ast.Return, ast.Raise)):
            _audit_expr_calls(getattr(stmt, "value", None), local_aliases, findings, context_label="return_or_raise")
            _audit_expr_calls(getattr(stmt, "exc", None), local_aliases, findings, context_label="return_or_raise")
            continue
        if isinstance(stmt, ast.Assert):
            _audit_expr_calls(stmt.test, local_aliases, findings, context_label="assert")
            _audit_expr_calls(stmt.msg, local_aliases, findings, context_label="assert")
            continue
        if isinstance(stmt, (ast.Pass, ast.Break, ast.Continue, ast.Delete)):
            continue

        # 6. Any unsupported/unknown control-flow syntax (Match, AsyncWith, AsyncFor, FunctionDef, ClassDef, etc.) -> FAIL CLOSED
        findings.append(
            {
                "category": "UNSUPPORTED_CONTROL_FLOW",
                "call": type(stmt).__name__,
                "ast_node": type(stmt).__name__,
                "lineno": getattr(stmt, "lineno", -1),
                "reason": f"Unsupported control-flow statement '{type(stmt).__name__}' between final gate and clear_fn() rejected fail-closed",
            }
        )
    return False


def _audit_gate_function_source(gate_source: str) -> Dict[str, Any]:
    """Forensic AST audit of `verify_final_clear_authorization_unlocked` including post-TTL check."""
    gate_tree = ast.parse(textwrap.dedent(gate_source))
    fn_defs = [n for n in ast.walk(gate_tree) if isinstance(n, ast.FunctionDef)]
    gate_doc = ast.get_docstring(fn_defs[0]) if fn_defs else ""
    gate_doc = gate_doc or ""

    level1_lock_check_lines: List[int] = []
    legal_level2_lock_reads: List[Dict[str, Any]] = []
    reverse_lock_acquisitions: List[Dict[str, Any]] = []
    extra_lock_acquisitions: List[Dict[str, Any]] = []
    io_calls: List[Dict[str, Any]] = []
    external_callbacks: List[Dict[str, Any]] = []
    ttl_check_lines: List[int] = []
    post_ttl_gate_violations: List[Dict[str, Any]] = []

    for node in ast.walk(gate_tree):
        if isinstance(node, ast.Attribute):
            chain = _attr_chain(node)
            if chain in (
                "self.state_machine.is_corrupted",
                "self.state_machine.state",
                "self._state_machine.is_corrupted",
                "self._state_machine.state",
            ):
                legal_level2_lock_reads.append(
                    {
                        "expr": chain,
                        "lock": "CleanupStateMachine._lock",
                        "level": 2,
                        "order": "L1->L2",
                        "lineno": node.lineno,
                    }
                )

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
        elif leaf in _LOCK_CALL_NAMES:
            if "_coord_lock" in chain:
                reverse_lock_acquisitions.append({"call": chain, "lineno": node.lineno})
            else:
                extra_lock_acquisitions.append({"call": chain, "lineno": node.lineno})
        elif leaf in _IO_CALL_NAMES and leaf != "get":
            io_calls.append({"call": chain, "lineno": node.lineno})
        elif leaf not in _SAFE_PURE_GATE_CALLS:
            external_callbacks.append({"call": chain, "lineno": node.lineno})

    legal_level2_lock_reads.sort(key=lambda x: x["lineno"])
    ttl_check_lines.sort()
    final_ttl_line = ttl_check_lines[-1] if ttl_check_lines else -1

    # Explicitly check EVERY call strictly AFTER `final_ttl_line` inside the gate function (T19/T20)
    if final_ttl_line > 0:
        for node in ast.walk(gate_tree):
            if isinstance(node, ast.Call) and node.lineno > final_ttl_line:
                cls = _classify_call(node, {})
                post_ttl_gate_violations.append(
                    {
                        "category": "POST_TTL_GATE_VIOLATION",
                        "underlying_category": cls["category"],
                        "call": cls["call"],
                        "ast_node": type(node).__name__,
                        "lineno": node.lineno,
                        "reason": f"Operation after final time.monotonic() inside gate: {cls['reason']}",
                    }
                )
            elif isinstance(node, ast.Attribute) and node.lineno > final_ttl_line:
                chain = _attr_chain(node)
                if chain in ("self.state_machine.is_corrupted", "self.state_machine.state"):
                    post_ttl_gate_violations.append(
                        {
                            "category": "POST_TTL_GATE_VIOLATION",
                            "underlying_category": "LOCK_OPERATION",
                            "call": chain,
                            "ast_node": "Attribute",
                            "lineno": node.lineno,
                            "reason": "Level 2 state_machine lock read occurred AFTER final time.monotonic()",
                        }
                    )

    all_l2_before_ttl = bool(
        legal_level2_lock_reads
        and final_ttl_line > 0
        and all(r["lineno"] < final_ttl_line for r in legal_level2_lock_reads)
    )
    zero_lock_false_claim = (
        "ZERO lock acquisitions" in gate_doc and "AFTER `now = time.monotonic()`" not in gate_doc
    )

    return {
        "level1_lock_verified_held": bool(level1_lock_check_lines),
        "level1_lock_check_lines": level1_lock_check_lines,
        "legal_level2_lock_reads": legal_level2_lock_reads,
        "valid_path_level2_lock_count": 2 if len(legal_level2_lock_reads) >= 2 else len(legal_level2_lock_reads),
        "all_level2_reads_strictly_before_final_ttl": all_l2_before_ttl,
        "final_ttl_check_lines": ttl_check_lines,
        "reverse_lock_acquisitions": reverse_lock_acquisitions,
        "extra_lock_acquisitions": extra_lock_acquisitions,
        "io_calls": io_calls,
        "external_callbacks": external_callbacks,
        "post_ttl_gate_violations": post_ttl_gate_violations,
        "docstring_false_zero_lock_claim_present": zero_lock_false_claim,
    }


def audit_post_gate_control_flow_source(
    adapter_source: str,
    gate_source: Optional[str] = None,
) -> Dict[str, Any]:
    """Run full fail-closed control-flow AST audit on arbitrary adapter (and optional gate) Python source."""
    adapter_tree = ast.parse(textwrap.dedent(adapter_source))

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

    findings: List[Dict[str, Any]] = []
    refusal_branches_verified: List[int] = []
    clear_fn_reached = False
    auth_var = "final_auth"

    if not final_gate_lines or not clear_call_lines:
        findings.append(
            {
                "category": "UNSUPPORTED_CONTROL_FLOW",
                "call": "missing_gate_or_clear_fn",
                "ast_node": "Module",
                "lineno": 1,
                "reason": "Could not locate both verify_final_clear_authorization_unlocked and clear_fn in adapter source",
            }
        )
    else:
        gate_ln = final_gate_lines[0]
        clear_ln = clear_call_lines[0]
        enclosing_body: Optional[List[ast.stmt]] = None

        # Find the innermost statement list containing both gate_ln and clear_ln
        best_span = 10**9
        for node in ast.walk(adapter_tree):
            body = getattr(node, "body", None)
            if not isinstance(body, list) or not body:
                continue
            has_gate = any(getattr(s, "lineno", -1) <= gate_ln <= getattr(s, "end_lineno", -1) for s in body)
            has_clear = any(getattr(s, "lineno", -1) <= clear_ln <= getattr(s, "end_lineno", -1) for s in body)
            if has_gate and has_clear:
                span = (getattr(body[-1], "end_lineno", 0) or 0) - (getattr(body[0], "lineno", 0) or 0)
                if span < best_span:
                    best_span = span
                    enclosing_body = body

        if enclosing_body is None:
            findings.append(
                {
                    "category": "UNSUPPORTED_CONTROL_FLOW",
                    "call": "non_linear_gate_to_clear_fn",
                    "ast_node": "Module",
                    "lineno": gate_ln,
                    "reason": "Gate and clear_fn do not share an auditable enclosing block",
                }
            )
        else:
            # Collect local aliases defined BEFORE gate_ln in the same block, and detect auth_var name
            pre_aliases: Dict[str, str] = {}
            post_gate_stmts: List[ast.stmt] = []
            seen_gate = False
            for stmt in enclosing_body:
                s_start = getattr(stmt, "lineno", -1)
                s_end = getattr(stmt, "end_lineno", -1)
                if not seen_gate:
                    if s_start <= gate_ln <= s_end:
                        seen_gate = True
                        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                            auth_var = stmt.targets[0].id
                        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                            auth_var = stmt.target.id
                    else:
                        _update_aliases_from_assign(stmt, pre_aliases)
                else:
                    post_gate_stmts.append(stmt)

            clear_fn_reached = _audit_stmt_list_to_clear_fn(
                post_gate_stmts,
                auth_var=auth_var,
                aliases=pre_aliases,
                findings=findings,
                refusal_branches_verified=refusal_branches_verified,
                stop_at_clear_fn=True,
            )

    order_ok = bool(
        final_gate_lines
        and clear_call_lines
        and (final_gate_lines[0] < clear_call_lines[0])
        and (not get_api_lines or get_api_lines[-1] < final_gate_lines[0])
    )

    gate_info: Dict[str, Any] = {}
    gate_ok = True
    if gate_source is not None:
        gate_info = _audit_gate_function_source(gate_source)
        gate_ok = (
            gate_info["level1_lock_verified_held"]
            and len(gate_info["legal_level2_lock_reads"]) >= 2
            and gate_info["all_level2_reads_strictly_before_final_ttl"]
            and len(gate_info["reverse_lock_acquisitions"]) == 0
            and len(gate_info["extra_lock_acquisitions"]) == 0
            and len(gate_info["io_calls"]) == 0
            and len(gate_info["external_callbacks"]) == 0
            and len(gate_info["final_ttl_check_lines"]) == 1
            and len(gate_info["post_ttl_gate_violations"]) == 0
            and not gate_info["docstring_false_zero_lock_claim_present"]
        )

    verified = order_ok and clear_fn_reached and len(findings) == 0 and gate_ok

    out: Dict[str, Any] = {
        "order_verified": order_ok,
        "clear_fn_reached_via_cfg": clear_fn_reached,
        "auth_var_detected": auth_var,
        "verified_refusal_branch_lines": refusal_branches_verified,
        "get_clear_api_lines": get_api_lines,
        "final_gate_lines": final_gate_lines,
        "clear_fn_lines": clear_call_lines,
        "post_gate_to_clear_fn_blocking_ops": findings,
        "verified": verified,
    }
    if gate_info:
        out.update(gate_info)
    return out


def _audit_final_clear_gate_forensic() -> Dict[str, Any]:
    adapter_src = inspect.getsource(safe_clear_cublas_workspaces_v3)
    gate_src = inspect.getsource(WorkspaceClearBoundaryManager.verify_final_clear_authorization_unlocked)
    return audit_post_gate_control_flow_source(adapter_src, gate_source=gate_src)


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
