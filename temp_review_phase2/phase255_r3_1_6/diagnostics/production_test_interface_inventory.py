"""AST + Pattern Inventory Scanner for Production Test-Injection & Admission-Bypass Surfaces (Phase 2.5.5-R3.1.6)."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

FORBIDDEN_NAME_SUBSTRINGS = (
    "inject_",
    "_for_test",
    "test_only",
    "bypass_",
    "force_",
    "unsafe_",
    "override_",
    "set_state",
    "reset_state",
    "restore_state",
    "mark_corrupted",
    "clear_corrupted",
    "fault_injection",
    "debug_hook",
    "skip_gate",
    "skip_admission",
    "ignore_admission",
    "internal_override",
)

DIRECT_STATE_WRITE_PATTERNS = (
    "self._state =",
    "self._history =",
    "self._corrupted =",
    "self._workers =",
    "self._streams =",
    "self._transactions =",
)


def scan_diagnostics_dir(target_dir: Path) -> Dict[str, Any]:
    target_dir = target_dir.resolve()
    findings: List[Dict[str, Any]] = []
    direct_writes: List[Dict[str, Any]] = []

    for py_file in sorted(target_dir.glob("*.py")):
        if py_file.name == "production_test_interface_inventory.py":
            continue
        source = py_file.read_text(encoding="utf-8")
        lines = source.splitlines()

        # 1. AST scan for function/method names and parameter names
        tree = ast.parse(source, filename=py_file.name)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_name = node.name
                for sub in FORBIDDEN_NAME_SUBSTRINGS:
                    if sub in fn_name:
                        findings.append({
                            "kind": "method_or_function",
                            "file": f"diagnostics/{py_file.name}",
                            "line": node.lineno,
                            "name": fn_name,
                            "matched_rule": sub,
                            "visibility": "private" if fn_name.startswith("_") else "public",
                        })
                        break
                all_args = list(node.args.args) + list(node.args.kwonlyargs)
                for arg in all_args:
                    for sub in FORBIDDEN_NAME_SUBSTRINGS:
                        if sub in arg.arg:
                            findings.append({
                                "kind": "parameter",
                                "file": f"diagnostics/{py_file.name}",
                                "line": node.lineno,
                                "name": f"{fn_name}({arg.arg})",
                                "matched_rule": sub,
                                "visibility": "private" if fn_name.startswith("_") else "public",
                            })
                            break

        # 2. Direct internal state attribute write pattern scan
        for lineno, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            for pat in DIRECT_STATE_WRITE_PATTERNS:
                if pat in stripped:
                    direct_writes.append({
                        "file": f"diagnostics/{py_file.name}",
                        "line": lineno,
                        "pattern": pat,
                        "text": stripped,
                    })

    return {
        "scanned_dir": target_dir.name,
        "forbidden_interface_findings_count": len(findings),
        "forbidden_interface_findings": findings,
        "direct_state_writes_count": len(direct_writes),
        "direct_state_writes": direct_writes,
    }


def main() -> int:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    result = scan_diagnostics_dir(target)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
