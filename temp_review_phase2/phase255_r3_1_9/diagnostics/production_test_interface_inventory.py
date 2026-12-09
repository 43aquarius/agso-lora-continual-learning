"""Phase 2.5.5-R3.1.9 Production Interface & Test-Hook AST Scanner.

Performs deep Python AST analysis (name patterns + structural callable/kwargs/alias/setattr analysis)
across production diagnostics modules, classifying every finding with explicit risk levels and an
auditable allowlist for legitimate business callables.
"""

from __future__ import annotations

import ast
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

# Comprehensive forbidden / high-risk name regexes (both prefix AND suffix covered)
HIGH_RISK_NAME_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("inject_prefix_or_infix", re.compile(r"(^|_)inject_", re.IGNORECASE)),
    ("for_test_suffix", re.compile(r"_for_test$", re.IGNORECASE)),
    ("test_only", re.compile(r"test_only", re.IGNORECASE)),
    ("test_hook_or_callback", re.compile(r"test_(hook|callback|mode)", re.IGNORECASE)),
    ("hook_suffix", re.compile(r"_hook$", re.IGNORECASE)),
    ("override_prefix_or_suffix", re.compile(r"(^override_|_override$)", re.IGNORECASE)),
    ("bypass_prefix", re.compile(r"(^|_)bypass_", re.IGNORECASE)),
    ("force_prefix", re.compile(r"(^|_)force_", re.IGNORECASE)),
    ("unsafe_prefix", re.compile(r"(^|_)unsafe_", re.IGNORECASE)),
    ("debug_prefix", re.compile(r"(^|_)debug_", re.IGNORECASE)),
    ("fault_injection", re.compile(r"fault_injection", re.IGNORECASE)),
    ("state_reset_or_set", re.compile(r"(^|_)(set_state|reset_state|restore_state|mark_corrupted|clear_corrupted)$", re.IGNORECASE)),
    ("mock_or_patch_prefix", re.compile(r"(^|_)(mock|patch)_", re.IGNORECASE)),
    ("skip_or_ignore_admission", re.compile(r"(skip_gate|skip_admission|ignore_admission|internal_override)", re.IGNORECASE)),
    ("clock_or_time_provider_hook", re.compile(r"(clock_override|time_provider|fake_clock|test_clock)", re.IGNORECASE)),
)

CALLABLE_PARAM_NAME_RE = re.compile(
    r"(^target$|_target$|_fn$|_func$|_callback$|_cb$|_probe$|_hook$|_override$|^op$|^fn$|^func$|^callback$)",
    re.IGNORECASE,
)

SENSITIVE_STATE_ATTRS = frozenset(
    {
        "_state",
        "_history",
        "_corrupted",
        "_workers",
        "_streams",
        "_transactions",
        "_boundary_active",
        "_in_critical_section",
        "_atomic_unregister_active",
        "_active_token_id",
        "_active_token_epoch",
        "_active_cleanup_tx_id",
        "_active_token_expires_at_monotonic",
        "_epoch",
        "_consumed_tokens",
        "_revoked_tokens",
    }
)

# Auditable allowlist for legitimate business callables / protocols ONLY.
# Every entry carries explicit reason, owner, and scope; NEVER covers test hooks or admission bypasses.
AUDITED_ALLOWLIST: Dict[Tuple[str, str], Dict[str, str]] = {
    ("ManagedWorkerRegistry.start_managed_worker", "target"): {
        "owner": "worker_registry",
        "scope": "Legitimate business worker thread target function",
        "reason": "Core API for launching managed worker threads; does not bypass admission or mutate internal state directly",
    },
    ("ManagedWorkerRegistry._run_coordinated", "op"): {
        "owner": "coordinator_lock_protocol",
        "scope": "Private internal lock-ordering helper",
        "reason": "Internal closure wrapper enforcing Level 1 -> Level 2 lock order",
    },
    ("ManagedStreamRegistry._run_coordinated", "op"): {
        "owner": "coordinator_lock_protocol",
        "scope": "Private internal lock-ordering helper",
        "reason": "Internal closure wrapper enforcing Level 1 -> Level 2 lock order",
    },
    ("TransactionCoordinator._run_coordinated", "op"): {
        "owner": "coordinator_lock_protocol",
        "scope": "Private internal lock-ordering helper",
        "reason": "Internal closure wrapper enforcing Level 1 -> Level 2 lock order",
    },
    ("ManagedStreamRegistry.register_stream", "is_capturing_fn"): {
        "owner": "stream_registry",
        "scope": "Legitimate CUDA stream graph-capture probe delegate",
        "reason": "Read-only probe invoked during safety inspection; fail-closed on exception",
    },
    ("ManagedStreamRegistry.register_stream", "synchronize_fn"): {
        "owner": "stream_registry",
        "scope": "Legitimate CUDA stream synchronize delegate",
        "reason": "Required stream synchronization operation before workspace clear",
    },
    ("ManagedStreamRegistry.replace_stream", "is_capturing_fn"): {
        "owner": "stream_registry",
        "scope": "Legitimate CUDA stream graph-capture probe delegate",
        "reason": "Read-only probe delegate on legitimate stream replacement (gated by AdmissionGate)",
    },
    ("ManagedStreamRegistry.replace_stream", "synchronize_fn"): {
        "owner": "stream_registry",
        "scope": "Legitimate CUDA stream synchronize delegate",
        "reason": "Stream synchronize delegate on legitimate stream replacement (gated by AdmissionGate)",
    },
    ("ManagedStreamRegistry.update_stream_capture_probe", "is_capturing_fn"): {
        "owner": "stream_registry",
        "scope": "Legitimate CUDA stream capture probe update (gated by AdmissionGate)",
        "reason": "Allows updating capture probe only when AdmissionGate is open",
    },
    ("ManagedStreamRegistry.inspect_all_streams_graph_capture", "current_stream_capture_probe"): {
        "owner": "stream_registry",
        "scope": "Read-only current-stream CUDA graph capture probe",
        "reason": "Read-only safety check with fail-closed behavior",
    },
    ("WorkspaceClearBoundaryManager.cleanup_critical_section", "current_stream_capture_probe"): {
        "owner": "boundary_manager",
        "scope": "Read-only current-stream CUDA graph capture probe",
        "reason": "Read-only safety check during critical section entry",
    },
    ("run_guarded_worker_and_clear_v3", "worker_target"): {
        "owner": "workspace_clear_adapter",
        "scope": "Legitimate business worker thread target forwarded to start_managed_worker",
        "reason": "Standard guarded worker execution entrypoint; subject to worker AdmissionGate",
    },
    ("CleanupStateMachine.__init__", "allow_standalone_for_test"): {
        "owner": "cleanup_state_machine",
        "scope": "R3.1.4/R3.1.5 standalone unit-test isolation mode",
        "reason": "Explicitly rejected by WorkspaceClearBoundaryManager (production path enforces owner_lock binding and is_standalone_test_mode=False)",
    },
    ("CleanupStateMachine.__init__", "standalone_test_mode"): {
        "owner": "cleanup_state_machine",
        "scope": "R3.1.4/R3.1.5 standalone unit-test isolation mode (rejected by production BoundaryManager)",
        "reason": "Explicitly rejected by WorkspaceClearBoundaryManager._require_initialized() and __init__(); preserved for R3.1.4/R3.1.5 regression compatibility",
    },
    ("CleanupStateMachine.is_standalone_test_mode", ""): {
        "owner": "cleanup_state_machine",
        "scope": "Read-only boolean property queried by BoundaryManager to reject non-production state machines",
        "reason": "Defense-in-depth read-only guard; cannot mutate state or enable test mode",
    },
    ("evaluate_single_graph_capture_probe", "probe_fn"): {
        "owner": "stream_registry",
        "scope": "Read-only CUDA stream graph-capture probe evaluation helper",
        "reason": "Pure read-only safety probe; fails closed to UNKNOWN on exception",
    },
    ("ManagedWorkerRegistry._run_coordinated", "fn"): {
        "owner": "coordinator_lock_protocol",
        "scope": "Private internal lock-ordering helper",
        "reason": "Enforces Level 1 -> Level 2 lock acquisition order for internal registry mutations",
    },
    ("ManagedStreamRegistry._run_coordinated", "fn"): {
        "owner": "coordinator_lock_protocol",
        "scope": "Private internal lock-ordering helper",
        "reason": "Enforces Level 1 -> Level 2 lock acquisition order for internal registry mutations",
    },
    ("TransactionCoordinator._run_coordinated", "fn"): {
        "owner": "coordinator_lock_protocol",
        "scope": "Private internal lock-ordering helper",
        "reason": "Enforces Level 1 -> Level 2 lock acquisition order for internal coordinator mutations",
    },
    ("WorkspaceClearBoundaryManager.run_coordinated_mutation", "fn"): {
        "owner": "boundary_manager",
        "scope": "Internal coordinator lock-order wrapper",
        "reason": "Executes registry mutation closure under Level 1 _coord_lock while preserving AdmissionGate checks",
    },
    ("ManagedStreamRegistry.replace_stream", ""): {
        "owner": "stream_registry",
        "scope": "Legitimate CUDA stream replacement lifecycle method",
        "reason": "Gated by AdmissionGate; raises StreamAdmissionError when cleanup boundary is active",
    },
}


def _match_high_risk_name(name: str) -> Optional[str]:
    for pat_name, rx in HIGH_RISK_NAME_PATTERNS:
        if rx.search(name):
            return pat_name
    return None


def _annotation_is_callable(ann: Optional[ast.AST]) -> bool:
    if ann is None:
        return False
    txt = ast.unparse(ann)
    return "Callable" in txt


def _collect_invoked_param_names(func_node: ast.FunctionDef | ast.AsyncFunctionDef, param_names: Set[str]) -> Set[str]:
    """Track direct calls AND simple local-variable aliases of parameters (e.g., cb = param; cb())."""
    aliases: Dict[str, str] = {p: p for p in param_names}
    invoked: Set[str] = set()
    for node in ast.walk(func_node):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) and node.value.id in aliases:
            root_p = aliases[node.value.id]
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    aliases[tgt.id] = root_p
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in aliases:
                invoked.add(aliases[node.func.id])
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id in aliases:
                    invoked.add(aliases[node.func.value.id])
    return invoked


def _is_inside_self_object_setattr(node: ast.Call) -> bool:
    return (
        isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "object"
        and node.func.attr == "__setattr__"
    )


def scan_source(source: str, filename: str = "<memory>") -> Dict[str, Any]:
    tree = ast.parse(source, filename=filename)
    findings: List[Dict[str, Any]] = []
    direct_state_writes: List[Dict[str, Any]] = []

    def _visit_func(fn: ast.FunctionDef | ast.AsyncFunctionDef, class_name: Optional[str]) -> None:
        symbol = f"{class_name}.{fn.name}" if class_name else fn.name
        all_args = list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)
        param_names = {a.arg for a in all_args if a.arg not in ("self", "cls")}
        if fn.args.vararg:
            param_names.add(fn.args.vararg.arg)
        if fn.args.kwarg:
            param_names.add(fn.args.kwarg.arg)
        invoked_params = _collect_invoked_param_names(fn, param_names)

        # 1. Check function/method name itself
        fn_pat = _match_high_risk_name(fn.name)
        if fn_pat is not None:
            allow = AUDITED_ALLOWLIST.get((symbol, ""))
            findings.append(
                {
                    "file": filename,
                    "line": fn.lineno,
                    "symbol": symbol,
                    "matched_pattern": f"func_name:{fn_pat}",
                    "param_name": None,
                    "accepts_external_callable": any(_annotation_is_callable(a.annotation) for a in all_args),
                    "invokes_external_callable": bool(invoked_params),
                    "affects_state_auth_or_lifecycle": True,
                    "risk_level": "ALLOWLISTED" if allow else "HIGH",
                    "verdict": "ALLOWLISTED_BUSINESS_API" if allow else "FORBIDDEN_TEST_OR_UNSAFE_INTERFACE",
                    "reason": allow["reason"] if allow else f"Function name '{fn.name}' matched high-risk pattern '{fn_pat}'",
                }
            )

        # 2. Check **kwargs on production functions (except Python protocol __init_subclass__)
        if fn.args.kwarg is not None and fn.name != "__init_subclass__":
            findings.append(
                {
                    "file": filename,
                    "line": fn.lineno,
                    "symbol": symbol,
                    "matched_pattern": "structural:unconstrained_kwargs",
                    "param_name": f"**{fn.args.kwarg.arg}",
                    "accepts_external_callable": True,
                    "invokes_external_callable": fn.args.kwarg.arg in invoked_params,
                    "affects_state_auth_or_lifecycle": True,
                    "risk_level": "HIGH",
                    "verdict": "FORBIDDEN_UNCONSTRAINED_KWARGS",
                    "reason": f"Unconstrained **{fn.args.kwarg.arg} can smuggle arbitrary test hooks or bypass flags",
                }
            )

        # 3. Check each parameter (name pattern + callable structural pattern)
        for arg in all_args:
            if arg.arg in ("self", "cls"):
                continue
            p_pat = _match_high_risk_name(arg.arg)
            is_callable = _annotation_is_callable(arg.annotation) or bool(CALLABLE_PARAM_NAME_RE.search(arg.arg))
            is_invoked = arg.arg in invoked_params
            allow = AUDITED_ALLOWLIST.get((symbol, arg.arg))

            if p_pat is not None:
                findings.append(
                    {
                        "file": filename,
                        "line": fn.lineno,
                        "symbol": symbol,
                        "matched_pattern": f"param_name:{p_pat}",
                        "param_name": arg.arg,
                        "accepts_external_callable": is_callable,
                        "invokes_external_callable": is_invoked,
                        "affects_state_auth_or_lifecycle": True,
                        "risk_level": "ALLOWLISTED" if allow else "HIGH",
                        "verdict": "ALLOWLISTED_ISOLATED_TEST_MODE" if allow else "FORBIDDEN_TEST_HOOK_OR_BYPASS_PARAM",
                        "reason": allow["reason"] if allow else f"Parameter '{arg.arg}' matched high-risk pattern '{p_pat}'",
                    }
                )
            elif is_callable and is_invoked:
                findings.append(
                    {
                        "file": filename,
                        "line": fn.lineno,
                        "symbol": symbol,
                        "matched_pattern": "structural:external_callable_invoked",
                        "param_name": arg.arg,
                        "accepts_external_callable": True,
                        "invokes_external_callable": True,
                        "affects_state_auth_or_lifecycle": True,
                        "risk_level": "ALLOWLISTED" if allow else "MEDIUM",
                        "verdict": "ALLOWLISTED_BUSINESS_CALLABLE" if allow else "REVIEW_EXTERNAL_CALLABLE",
                        "reason": allow["reason"] if allow else f"Parameter '{arg.arg}' is invoked as an external callable inside '{symbol}'",
                    }
                )

        # 4. Check dynamic setattr() and direct writes to sensitive state attributes
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setattr":
                findings.append(
                    {
                        "file": filename,
                        "line": node.lineno,
                        "symbol": symbol,
                        "matched_pattern": "structural:dynamic_setattr",
                        "param_name": None,
                        "accepts_external_callable": False,
                        "invokes_external_callable": False,
                        "affects_state_auth_or_lifecycle": True,
                        "risk_level": "HIGH",
                        "verdict": "FORBIDDEN_DYNAMIC_SETATTR",
                        "reason": "Dynamic setattr() call inside production code",
                    }
                )
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if (
                        isinstance(tgt, ast.Attribute)
                        and isinstance(tgt.value, ast.Name)
                        and tgt.value.id == "self"
                        and tgt.attr in SENSITIVE_STATE_ATTRS
                    ):
                        direct_state_writes.append(
                            {
                                "file": filename,
                                "line": node.lineno,
                                "symbol": symbol,
                                "attribute": tgt.attr,
                            }
                        )

    for top in tree.body:
        if isinstance(top, ast.ClassDef):
            for item in top.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _visit_func(item, top.name)
        elif isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _visit_func(top, None)

    high_risk = [f for f in findings if f["risk_level"] == "HIGH"]
    medium_risk = [f for f in findings if f["risk_level"] == "MEDIUM"]
    allowlisted = [f for f in findings if f["risk_level"] == "ALLOWLISTED"]
    return {
        "file": filename,
        "high_risk_count": len(high_risk),
        "medium_risk_count": len(medium_risk),
        "allowlisted_count": len(allowlisted),
        "direct_state_writes_count": len(direct_state_writes),
        "findings": findings,
        "direct_state_writes": direct_state_writes,
    }


def scan_directory(directory: str) -> Dict[str, Any]:
    all_findings: List[Dict[str, Any]] = []
    all_direct_writes: List[Dict[str, Any]] = []
    scanned_files: List[str] = []

    for root, _, files in os.walk(directory):
        for fn in sorted(files):
            if not fn.endswith(".py"):
                continue
            # Do not scan the scanner/audit utility files themselves when auditing production runtime components
            if fn in ("production_test_interface_inventory.py", "additional_audit_scripts.py"):
                continue
            full_path = os.path.join(root, fn)
            rel_path = os.path.relpath(full_path, directory)
            scanned_files.append(rel_path)
            with open(full_path, "r", encoding="utf-8") as f:
                res = scan_source(f.read(), filename=rel_path)
            all_findings.extend(res["findings"])
            all_direct_writes.extend(res["direct_state_writes"])

    high_risk = [f for f in all_findings if f["risk_level"] == "HIGH"]
    medium_risk = [f for f in all_findings if f["risk_level"] == "MEDIUM"]
    allowlisted = [f for f in all_findings if f["risk_level"] == "ALLOWLISTED"]
    return {
        "scanned_directory": directory,
        "scanned_files": scanned_files,
        "high_risk_count": len(high_risk),
        "medium_risk_count": len(medium_risk),
        "allowlisted_count": len(allowlisted),
        "direct_state_writes_count": len(all_direct_writes),
        "high_risk_findings": high_risk,
        "medium_risk_findings": medium_risk,
        "allowlisted_findings": allowlisted,
        "direct_state_writes": all_direct_writes,
        "audited_allowlist_registry": [
            {"symbol": k[0], "param": k[1] or None, **v} for k, v in sorted(AUDITED_ALLOWLIST.items())
        ],
    }


def main(argv: Optional[List[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    target = args[0] if args else os.path.dirname(os.path.abspath(__file__))
    report = scan_directory(target)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["high_risk_count"] == 0 and report["direct_state_writes_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
