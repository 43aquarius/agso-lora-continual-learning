"""Phase 2.5.5-R3.1.12 Targeted AST Control-Flow & Auth Data-Flow Closure Auditor.

Imports the read-only production modules directly from `phase255_r3_1_11/` (zero duplication)
and closes the 3 remaining concrete AST auditor gaps identified in R3.1.11:

1. Multi-branch path completion: reaching `clear_fn()` in ONE branch of an `if`/`elif`/`else`
   (e.g., `if cond: clear_fn(); time.sleep(1); clear_fn()`) NEVER stops auditing remaining
   fall-through paths. Statements after a branch are skipped ONLY when ALL reachable paths
   have already reached `clear_fn()` or unconditionally terminated (`return`/`raise`).
2. `final_auth` data-flow integrity: tracks `auth_var` and any local aliases (`auth_alias = final_auth`),
   rejecting fail-closed (`AUTH_RESULT_TAMPERED`) any direct reassignment (`final_auth = ...`),
   subscript/attribute mutation (`final_auth["valid"] = True`, `auth_alias["valid"] = True`),
   deletion (`del final_auth`, `del final_auth["valid"]`), mutating dict method (`final_auth.update(...)`),
   or passing `final_auth` / its alias to any unverified external call (`modify_auth_result(final_auth)`).
3. Implicit `with` context manager execution: rejects fail-closed (`IMPLICIT_CONTEXT_MANAGER`)
   any unverified `with <expr>:` in the post-gate-to-`clear_fn()` window—even when `<expr>` is a
   bare variable/attribute with no explicit `ast.Call`—because Python implicitly invokes
   `__enter__()` and `__exit__()`.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Resolve read-only R3.1.11 production modules without duplicating them in R3.1.12
_THIS_DIR = Path(__file__).resolve().parent
_R12_ROOT = _THIS_DIR.parent
_R11_ROOT = _R12_ROOT.parent / "phase255_r3_1_11"
if str(_R11_ROOT) not in sys.path:
    sys.path.append(str(_R11_ROOT))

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
    "get",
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

_ALLOWED_REFUSAL_BRANCH_CHAINS: Set[str] = {
    "str",
    "boundary_manager.abort_active_state",
    "_refuse",
}

_ALLOWED_POST_GATE_SUCCESS_CHAINS: Set[str] = {
    "time.perf_counter",
    "clear_fn",
}

_AUTH_MUTATING_METHODS: Set[str] = {
    "update",
    "pop",
    "popitem",
    "clear",
    "setdefault",
}

# Strict empty allowlist for `with` context managers in the post-gate window (none needed in production)
_ALLOWED_POST_GATE_CONTEXT_MANAGERS: Set[str] = set()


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


def _root_name(node: ast.AST) -> str:
    cur = node
    while isinstance(cur, (ast.Attribute, ast.Subscript)):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else ""


def _classify_call(node: ast.Call, aliases: Dict[str, str]) -> Dict[str, Any]:
    """Classify any ast.Call node into a concrete security risk category (fail-closed)."""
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

    if resolved_chain in _ALLOWED_POST_GATE_SUCCESS_CHAINS:
        return {
            "category": "ALLOWED_PURE_OP",
            "call": resolved_chain,
            "ast_node": type(node).__name__,
            "lineno": node.lineno,
            "reason": "Explicitly allowlisted pure timing or target clear_fn call",
        }

    if leaf in _DYNAMIC_BUILTINS:
        return {
            "category": "DYNAMIC_CALL",
            "call": resolved_chain or raw_chain,
            "ast_node": type(node).__name__,
            "lineno": node.lineno,
            "reason": f"Dynamic reflection/execution builtin '{leaf}' is prohibited",
        }

    if leaf in _LOCK_CALL_NAMES or root == "threading":
        return {
            "category": "LOCK_OPERATION",
            "call": resolved_chain or raw_chain,
            "ast_node": type(node).__name__,
            "lineno": node.lineno,
            "reason": f"Lock or thread-wait primitive '{resolved_chain}' detected",
        }

    if leaf in _CUDA_SYNC_CALL_NAMES or "cuda" in resolved_chain.lower():
        return {
            "category": "CUDA_SYNC_OPERATION",
            "call": resolved_chain or raw_chain,
            "ast_node": type(node).__name__,
            "lineno": node.lineno,
            "reason": f"CUDA/runtime synchronization call '{resolved_chain}' detected",
        }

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

    if raw_chain and raw_chain.split(".")[0] in aliases and aliases[raw_chain.split(".")[0]] == "<DYNAMIC>":
        return {
            "category": "DYNAMIC_CALL",
            "call": raw_chain,
            "ast_node": type(node).__name__,
            "lineno": node.lineno,
            "reason": f"Indirect call through dynamic local variable '{raw_chain}' cannot be verified",
        }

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


def _check_auth_tamper_in_expr(
    expr: Optional[ast.AST],
    auth_vars: Set[str],
    findings: List[Dict[str, Any]],
    context_label: str,
) -> None:
    """Detect mutating calls on `auth_vars` or passing `auth_vars` to any unverified call, or NamedExpr reassignment."""
    if expr is None:
        return
    for node in ast.walk(expr):
        if isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
            if node.target.id in auth_vars:
                findings.append(
                    {
                        "category": "AUTH_RESULT_TAMPERED",
                        "call": f"{node.target.id} := ...",
                        "ast_node": "NamedExpr",
                        "lineno": node.lineno,
                        "context": context_label,
                        "reason": f"Authorization variable '{node.target.id}' reassigned via walrus expression",
                    }
                )
        elif isinstance(node, ast.Call):
            # Check mutating dict methods on any auth_var (e.g. final_auth.update(...))
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id in auth_vars and node.func.attr in _AUTH_MUTATING_METHODS:
                    findings.append(
                        {
                            "category": "AUTH_RESULT_TAMPERED",
                            "call": f"{node.func.value.id}.{node.func.attr}(...)",
                            "ast_node": "Call",
                            "lineno": node.lineno,
                            "context": context_label,
                            "reason": f"Mutating method '{node.func.attr}' called on authorization result '{node.func.value.id}'",
                        }
                    )
            # Check passing any auth_var as argument/keyword to an external call
            chain = _attr_chain(node.func)
            if chain not in _ALLOWED_POST_GATE_SUCCESS_CHAINS:
                arg_nodes: List[ast.AST] = list(node.args) + [kw.value for kw in node.keywords]
                for arg in arg_nodes:
                    for sub in ast.walk(arg):
                        if isinstance(sub, ast.Name) and sub.id in auth_vars:
                            findings.append(
                                {
                                    "category": "AUTH_RESULT_TAMPERED",
                                    "call": f"{chain or '<call>'}({sub.id})",
                                    "ast_node": "Call",
                                    "lineno": node.lineno,
                                    "context": context_label,
                                    "reason": f"Authorization result '{sub.id}' passed to unverified call '{chain or '<call>'}'",
                                }
                            )
                            break


def _check_auth_tamper_on_assign_or_delete(
    stmt: ast.stmt,
    auth_vars: Set[str],
    findings: List[Dict[str, Any]],
) -> None:
    """Fix 2: Track aliases of `final_auth` and reject reassignment, field mutation, or deletion."""
    if isinstance(stmt, ast.Delete):
        for target in stmt.targets:
            root = _root_name(target)
            if root in auth_vars:
                findings.append(
                    {
                        "category": "AUTH_RESULT_TAMPERED",
                        "call": f"del {root}",
                        "ast_node": "Delete",
                        "lineno": stmt.lineno,
                        "reason": f"Deletion targeting authorization result '{root}' is prohibited",
                    }
                )
        return

    targets: List[ast.AST] = []
    value: Optional[ast.expr] = None
    if isinstance(stmt, ast.Assign):
        targets = list(stmt.targets)
        value = stmt.value
    elif isinstance(stmt, ast.AnnAssign):
        targets = [stmt.target]
        value = stmt.value
    elif isinstance(stmt, ast.AugAssign):
        targets = [stmt.target]
        value = stmt.value

    # Check if RHS aliases an existing auth_var (e.g. `auth_alias = final_auth`)
    rhs_is_auth_alias = isinstance(value, ast.Name) and value.id in auth_vars

    for tgt in targets:
        if isinstance(tgt, ast.Name):
            if tgt.id in auth_vars:
                findings.append(
                    {
                        "category": "AUTH_RESULT_TAMPERED",
                        "call": f"{tgt.id} = ...",
                        "ast_node": type(stmt).__name__,
                        "lineno": stmt.lineno,
                        "reason": f"Direct reassignment of authorization result variable '{tgt.id}' is prohibited",
                    }
                )
            elif rhs_is_auth_alias:
                auth_vars.add(tgt.id)
        elif isinstance(tgt, (ast.Subscript, ast.Attribute)):
            root = _root_name(tgt)
            if root in auth_vars:
                findings.append(
                    {
                        "category": "AUTH_RESULT_TAMPERED",
                        "call": f"{root}[...] = ..." if isinstance(tgt, ast.Subscript) else f"{root}.attr = ...",
                        "ast_node": type(tgt).__name__,
                        "lineno": stmt.lineno,
                        "reason": f"In-place mutation of authorization result '{root}' is prohibited",
                    }
                )
        elif isinstance(tgt, (ast.Tuple, ast.List)):
            for elt in ast.walk(tgt):
                if isinstance(elt, ast.Name) and elt.id in auth_vars:
                    findings.append(
                        {
                            "category": "AUTH_RESULT_TAMPERED",
                            "call": f"{elt.id} = ...",
                            "ast_node": type(stmt).__name__,
                            "lineno": stmt.lineno,
                            "reason": f"Unpacking reassignment of authorization result '{elt.id}' is prohibited",
                        }
                    )


def _audit_expr_calls(
    expr: Optional[ast.AST],
    aliases: Dict[str, str],
    auth_vars: Set[str],
    findings: List[Dict[str, Any]],
    *,
    allow_clear_fn: bool = False,
    context_label: str = "expr",
) -> None:
    if expr is None:
        return
    _check_auth_tamper_in_expr(expr, auth_vars, findings, context_label)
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
    auth_vars: Set[str],
    aliases: Dict[str, str],
    findings: List[Dict[str, Any]],
    refusal_branches_verified: List[int],
    clear_fn_hits: List[int],
    stop_at_clear_fn: bool = True,
) -> str:
    """Recursively audit every reachable path from final gate to `clear_fn()`.

    Fix 1: Returns `"ALL_DONE"` ONLY if EVERY reachable path through `stmts` has already
    reached `clear_fn()` or unconditionally terminated (`return`/`raise`). Returns `"FALLTHROUGH"`
    if ANY reachable path can still fall through to subsequent statements before hitting `clear_fn()`.
    """
    local_aliases = dict(aliases)
    local_auth_vars = set(auth_vars)

    for stmt in stmts:
        # Unconditional clear_fn() statement completes this path
        if stop_at_clear_fn and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            if _attr_chain(stmt.value.func) == "clear_fn":
                clear_fn_hits.append(stmt.lineno)
                return "ALL_DONE"

        # 1. Conditional branches
        if isinstance(stmt, ast.If):
            if _is_negated_auth_valid_test(stmt.test, auth_var):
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
                if stmt.orelse:
                    else_state = _audit_stmt_list_to_clear_fn(
                        stmt.orelse,
                        auth_var=auth_var,
                        auth_vars=local_auth_vars,
                        aliases=local_aliases,
                        findings=findings,
                        refusal_branches_verified=refusal_branches_verified,
                        clear_fn_hits=clear_fn_hits,
                        stop_at_clear_fn=stop_at_clear_fn,
                    )
                    if else_state == "ALL_DONE":
                        return "ALL_DONE"
                continue

            # Non-refusal `if` / `if-else` / `if-elif-else` / nested `if`:
            # Audit condition + BOTH branches independently.
            _audit_expr_calls(stmt.test, local_aliases, local_auth_vars, findings, context_label="if_test")
            body_state = _audit_stmt_list_to_clear_fn(
                stmt.body,
                auth_var=auth_var,
                auth_vars=local_auth_vars,
                aliases=local_aliases,
                findings=findings,
                refusal_branches_verified=refusal_branches_verified,
                clear_fn_hits=clear_fn_hits,
                stop_at_clear_fn=stop_at_clear_fn,
            )
            if stmt.orelse:
                else_state = _audit_stmt_list_to_clear_fn(
                    stmt.orelse,
                    auth_var=auth_var,
                    auth_vars=local_auth_vars,
                    aliases=local_aliases,
                    findings=findings,
                    refusal_branches_verified=refusal_branches_verified,
                    clear_fn_hits=clear_fn_hits,
                    stop_at_clear_fn=stop_at_clear_fn,
                )
            else:
                else_state = "FALLTHROUGH"

            # Fix 1: ONLY stop auditing subsequent statements if BOTH branches are ALL_DONE!
            if body_state == "ALL_DONE" and else_state == "ALL_DONE":
                return "ALL_DONE"
            continue

        # 2. Try / Except / Else / Finally
        if isinstance(stmt, ast.Try):
            contains_clear = stop_at_clear_fn and _contains_clear_fn_call(stmt)
            body_state = _audit_stmt_list_to_clear_fn(
                stmt.body,
                auth_var=auth_var,
                auth_vars=local_auth_vars,
                aliases=local_aliases,
                findings=findings,
                refusal_branches_verified=refusal_branches_verified,
                clear_fn_hits=clear_fn_hits,
                stop_at_clear_fn=stop_at_clear_fn,
            )
            if stmt.finalbody:
                _audit_stmt_list_to_clear_fn(
                    stmt.finalbody,
                    auth_var=auth_var,
                    auth_vars=local_auth_vars,
                    aliases=local_aliases,
                    findings=findings,
                    refusal_branches_verified=refusal_branches_verified,
                    clear_fn_hits=clear_fn_hits,
                    stop_at_clear_fn=False,
                )
            if contains_clear and body_state == "ALL_DONE":
                return "ALL_DONE"
            for handler in stmt.handlers:
                _audit_stmt_list_to_clear_fn(
                    handler.body,
                    auth_var=auth_var,
                    auth_vars=local_auth_vars,
                    aliases=local_aliases,
                    findings=findings,
                    refusal_branches_verified=refusal_branches_verified,
                    clear_fn_hits=clear_fn_hits,
                    stop_at_clear_fn=stop_at_clear_fn,
                )
            if stmt.orelse:
                _audit_stmt_list_to_clear_fn(
                    stmt.orelse,
                    auth_var=auth_var,
                    auth_vars=local_auth_vars,
                    aliases=local_aliases,
                    findings=findings,
                    refusal_branches_verified=refusal_branches_verified,
                    clear_fn_hits=clear_fn_hits,
                    stop_at_clear_fn=stop_at_clear_fn,
                )
            continue

        # 3. With statement (Fix 3: Fail-closed on ANY unverified context manager's implicit __enter__/__exit__)
        if isinstance(stmt, ast.With):
            for item in stmt.items:
                ctx_chain = _resolve_alias(_attr_chain(item.context_expr), local_aliases)
                if ctx_chain not in _ALLOWED_POST_GATE_CONTEXT_MANAGERS:
                    findings.append(
                        {
                            "category": "IMPLICIT_CONTEXT_MANAGER",
                            "call": f"with {ctx_chain or '<expr>'}: (__enter__/__exit__)",
                            "ast_node": "With",
                            "lineno": stmt.lineno,
                            "reason": (
                                f"Unverified context manager '{ctx_chain or '<expr>'}' implicitly invokes "
                                "__enter__()/__exit__() and is rejected fail-closed"
                            ),
                        }
                    )
                _audit_expr_calls(
                    item.context_expr, local_aliases, local_auth_vars, findings, context_label="with_context"
                )
            body_state = _audit_stmt_list_to_clear_fn(
                stmt.body,
                auth_var=auth_var,
                auth_vars=local_auth_vars,
                aliases=local_aliases,
                findings=findings,
                refusal_branches_verified=refusal_branches_verified,
                clear_fn_hits=clear_fn_hits,
                stop_at_clear_fn=stop_at_clear_fn,
            )
            if body_state == "ALL_DONE":
                return "ALL_DONE"
            continue

        # 4. Loops (`for`, `while`) — may execute 0 times, so always FALLTHROUGH unless body terminates unconditionally (still audit rest!)
        if isinstance(stmt, ast.For):
            _audit_expr_calls(stmt.iter, local_aliases, local_auth_vars, findings, context_label="for_iter")
            _audit_stmt_list_to_clear_fn(
                stmt.body,
                auth_var=auth_var,
                auth_vars=local_auth_vars,
                aliases=local_aliases,
                findings=findings,
                refusal_branches_verified=refusal_branches_verified,
                clear_fn_hits=clear_fn_hits,
                stop_at_clear_fn=stop_at_clear_fn,
            )
            if stmt.orelse:
                _audit_stmt_list_to_clear_fn(
                    stmt.orelse,
                    auth_var=auth_var,
                    auth_vars=local_auth_vars,
                    aliases=local_aliases,
                    findings=findings,
                    refusal_branches_verified=refusal_branches_verified,
                    clear_fn_hits=clear_fn_hits,
                    stop_at_clear_fn=stop_at_clear_fn,
                )
            continue

        if isinstance(stmt, ast.While):
            _audit_expr_calls(stmt.test, local_aliases, local_auth_vars, findings, context_label="while_test")
            _audit_stmt_list_to_clear_fn(
                stmt.body,
                auth_var=auth_var,
                auth_vars=local_auth_vars,
                aliases=local_aliases,
                findings=findings,
                refusal_branches_verified=refusal_branches_verified,
                clear_fn_hits=clear_fn_hits,
                stop_at_clear_fn=stop_at_clear_fn,
            )
            if stmt.orelse:
                _audit_stmt_list_to_clear_fn(
                    stmt.orelse,
                    auth_var=auth_var,
                    auth_vars=local_auth_vars,
                    aliases=local_aliases,
                    findings=findings,
                    refusal_branches_verified=refusal_branches_verified,
                    clear_fn_hits=clear_fn_hits,
                    stop_at_clear_fn=stop_at_clear_fn,
                )
            continue

        # 5. Simple statements (with Fix 2 auth tamper checks)
        if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            _audit_expr_calls(
                getattr(stmt, "value", None), local_aliases, local_auth_vars, findings, context_label="assign_value"
            )
            _check_auth_tamper_on_assign_or_delete(stmt, local_auth_vars, findings)
            _update_aliases_from_assign(stmt, local_aliases)
            continue
        if isinstance(stmt, ast.Delete):
            _check_auth_tamper_on_assign_or_delete(stmt, local_auth_vars, findings)
            continue
        if isinstance(stmt, ast.Expr):
            _audit_expr_calls(stmt.value, local_aliases, local_auth_vars, findings, context_label="expr_stmt")
            continue
        if isinstance(stmt, (ast.Return, ast.Raise)):
            _audit_expr_calls(
                getattr(stmt, "value", None), local_aliases, local_auth_vars, findings, context_label="return_or_raise"
            )
            _audit_expr_calls(
                getattr(stmt, "exc", None), local_aliases, local_auth_vars, findings, context_label="return_or_raise"
            )
            return "ALL_DONE"
        if isinstance(stmt, ast.Assert):
            _audit_expr_calls(stmt.test, local_aliases, local_auth_vars, findings, context_label="assert")
            _audit_expr_calls(stmt.msg, local_aliases, local_auth_vars, findings, context_label="assert")
            continue
        if isinstance(stmt, (ast.Pass, ast.Break, ast.Continue)):
            continue

        # 6. Unsupported syntax -> fail-closed
        findings.append(
            {
                "category": "UNSUPPORTED_CONTROL_FLOW",
                "call": type(stmt).__name__,
                "ast_node": type(stmt).__name__,
                "lineno": getattr(stmt, "lineno", -1),
                "reason": f"Unsupported control-flow statement '{type(stmt).__name__}' between final gate and clear_fn() rejected fail-closed",
            }
        )
    return "FALLTHROUGH"


def _audit_gate_function_source(gate_source: str) -> Dict[str, Any]:
    gate_tree = ast.parse(textwrap.dedent(gate_source))
    fn_defs = [n for n in ast.walk(gate_tree) if isinstance(n, ast.FunctionDef)]
    gate_doc = (ast.get_docstring(fn_defs[0]) if fn_defs else "") or ""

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
    """Run fail-closed control-flow & auth data-flow AST audit on adapter (and optional gate) source."""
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
    clear_fn_hits: List[int] = []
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

            end_state = _audit_stmt_list_to_clear_fn(
                post_gate_stmts,
                auth_var=auth_var,
                auth_vars={auth_var},
                aliases=pre_aliases,
                findings=findings,
                refusal_branches_verified=refusal_branches_verified,
                clear_fn_hits=clear_fn_hits,
                stop_at_clear_fn=True,
            )
            clear_fn_reached = bool(clear_fn_hits) and (end_state == "ALL_DONE")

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
        "clear_fn_hit_lines": clear_fn_hits,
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
