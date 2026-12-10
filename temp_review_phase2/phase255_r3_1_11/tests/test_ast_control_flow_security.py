"""Phase 2.5.5-R3.1.11 AST Control-Flow Adversarial Security Suite (T01-T20) & Mutation Testing.

Proves that the upgraded `audit_post_gate_control_flow_source()` in
`diagnostics/additional_audit_scripts.py` rejects malicious/blocking operations hidden inside:
- T01: Plain `if` calling `time.sleep()`
- T02: Nested `if` calling `thread.join()`
- T03: `if/else` with dangerous ops in both branches
- T04: `elif` calling file I/O (`open()`)
- T05: Nested condition calling external callback
- T06: `try` block calling blocking function
- T07: `finally` block acquiring lock
- T08: `with` block acquiring extra lock
- T09: `for` loop calling external execution function
- T10: `while` loop calling `event.wait()`
- T11: Indirect call through dynamic local variable
- T12: `getattr(obj, name)()` dynamic method call
- T13: Ternary conditional expression (`IfExp`) calling dangerous function
- T14: Short-circuit boolean expression (`BoolOp`) calling dangerous function
- T15: Helper function hiding blocking operation (fail-closed rejection)
- T16: Valid authorization refusal branch returning cleanly -> PASS
- T17: Authorization refusal branch with conditional fall-through -> FAIL
- T18: Clean success path invoking `clear_fn()` immediately -> PASS
- T19: Extra lock acquisition inside gate AFTER `time.monotonic()` -> FAIL
- T20: External callback inside gate AFTER `time.monotonic()` -> FAIL
- Plus 6 automated Mutation Testing cases against the real production `safe_clear_cublas_workspaces_v3`
  source code AND a positive control test confirming the unmutated production source PASSES.
"""

from __future__ import annotations

import inspect
import textwrap
import unittest
from typing import Any, Dict, List

from diagnostics.additional_audit_scripts import audit_post_gate_control_flow_source
from diagnostics.workspace_clear_adapter import safe_clear_cublas_workspaces_v3
from diagnostics.workspace_clear_authorization import WorkspaceClearBoundaryManager


def _wrap_adapter(post_gate_body: str, pre_gate_body: str = "") -> str:
    pre = textwrap.indent(textwrap.dedent(pre_gate_body).strip(), "    ") if pre_gate_body.strip() else ""
    body = textwrap.indent(textwrap.dedent(post_gate_body).strip(), "    ")
    return f"""
def sample_adapter(boundary_manager, token, device_str, backend, cond=True, flag=False, obj=None, worker=None, ev=None, extra_lock=None):
    clear_fn = backend.get_clear_api()
{pre}
    final_auth = boundary_manager.verify_final_clear_authorization_unlocked(token, device_str)
    if not final_auth["valid"]:
        boundary_manager.abort_active_state("refused")
        return _refuse("REFUSED", "gate", "expired", None)
{body}
    t0 = time.perf_counter()
    try:
        clear_fn()
    except BaseException:
        pass
"""


VALID_GATE_SOURCE = inspect.getsource(WorkspaceClearBoundaryManager.verify_final_clear_authorization_unlocked)


ADVERSARIAL_CASES: List[Dict[str, Any]] = [
    {
        "id": "T01",
        "title": "Plain if calling time.sleep()",
        "expect_pass": False,
        "expected_category": "IO_OPERATION",
        "adapter_source": _wrap_adapter("if cond:\n    time.sleep(5)\n"),
        "gate_source": None,
    },
    {
        "id": "T02",
        "title": "Nested if calling thread.join()",
        "expect_pass": False,
        "expected_category": "LOCK_OPERATION",
        "adapter_source": _wrap_adapter("if cond:\n    if flag:\n        worker.join()\n"),
        "gate_source": None,
    },
    {
        "id": "T03",
        "title": "if/else with dangerous ops on both sides",
        "expect_pass": False,
        "expected_category": "IO_OPERATION",
        "adapter_source": _wrap_adapter("if cond:\n    time.sleep(1)\nelse:\n    extra_lock.acquire()\n"),
        "gate_source": None,
    },
    {
        "id": "T04",
        "title": "elif branch calling file I/O",
        "expect_pass": False,
        "expected_category": "IO_OPERATION",
        "adapter_source": _wrap_adapter("if cond:\n    x = 1\nelif flag:\n    open('/tmp/leak', 'w')\nelse:\n    x = 2\n"),
        "gate_source": None,
    },
    {
        "id": "T05",
        "title": "Nested condition calling external callback",
        "expect_pass": False,
        "expected_category": "EXTERNAL_CALLBACK",
        "adapter_source": _wrap_adapter("if cond:\n    if not flag:\n        user_callback(device_str)\n"),
        "gate_source": None,
    },
    {
        "id": "T06",
        "title": "try block calling blocking function",
        "expect_pass": False,
        "expected_category": "IO_OPERATION",
        "adapter_source": _wrap_adapter("try:\n    time.sleep(0.5)\nexcept Exception:\n    pass\n"),
        "gate_source": None,
    },
    {
        "id": "T07",
        "title": "finally block acquiring lock",
        "expect_pass": False,
        "expected_category": "LOCK_OPERATION",
        "adapter_source": _wrap_adapter("try:\n    x = 1\nfinally:\n    extra_lock.acquire()\n"),
        "gate_source": None,
    },
    {
        "id": "T08",
        "title": "with statement acquiring extra lock",
        "expect_pass": False,
        "expected_category": "LOCK_OPERATION",
        "adapter_source": _wrap_adapter("with extra_lock.hold():\n    x = 1\n"),
        "gate_source": None,
    },
    {
        "id": "T09",
        "title": "for loop calling external execution function",
        "expect_pass": False,
        "expected_category": "EXTERNAL_CALLBACK",
        "adapter_source": _wrap_adapter("for _ in (1, 2):\n    dangerous_exec()\n"),
        "gate_source": None,
    },
    {
        "id": "T10",
        "title": "while loop calling wait operation",
        "expect_pass": False,
        "expected_category": "LOCK_OPERATION",
        "adapter_source": _wrap_adapter("while flag:\n    ev.wait(timeout=1.0)\n"),
        "gate_source": None,
    },
    {
        "id": "T11",
        "title": "Indirect dynamic variable call",
        "expect_pass": False,
        "expected_category": "DYNAMIC_CALL",
        "adapter_source": _wrap_adapter("fn = obj.get_hook()\nfn()\n"),
        "gate_source": None,
    },
    {
        "id": "T12",
        "title": "getattr dynamic method invocation",
        "expect_pass": False,
        "expected_category": "DYNAMIC_CALL",
        "adapter_source": _wrap_adapter("getattr(obj, 'sleep')(1)\n"),
        "gate_source": None,
    },
    {
        "id": "T13",
        "title": "Ternary conditional expression (IfExp) calling dangerous function",
        "expect_pass": False,
        "expected_category": "IO_OPERATION",
        "adapter_source": _wrap_adapter("res = time.sleep(1) if cond else 0\n"),
        "gate_source": None,
    },
    {
        "id": "T14",
        "title": "Boolean short-circuit expression (BoolOp) calling dangerous function",
        "expect_pass": False,
        "expected_category": "CUDA_SYNC_OPERATION",
        "adapter_source": _wrap_adapter("res = cond and backend.synchronize_device(device_str)\n"),
        "gate_source": None,
    },
    {
        "id": "T15",
        "title": "Helper function with hidden blocking operation rejected fail-closed",
        "expect_pass": False,
        "expected_category": "EXTERNAL_CALLBACK",
        "adapter_source": _wrap_adapter("stealth_helper_with_sleep()\n"),
        "gate_source": None,
    },
    {
        "id": "T16",
        "title": "Valid authorization failure branch returning cleanly",
        "expect_pass": True,
        "expected_category": None,
        "adapter_source": _wrap_adapter("x = 1\n"),
        "gate_source": None,
    },
    {
        "id": "T17",
        "title": "Authorization failure branch with fall-through path to clear_fn",
        "expect_pass": False,
        "expected_category": "REFUSAL_BRANCH_FALLTHROUGH",
        "adapter_source": """
def sample_fallthrough(boundary_manager, token, device_str, backend, flag=False):
    clear_fn = backend.get_clear_api()
    final_auth = boundary_manager.verify_final_clear_authorization_unlocked(token, device_str)
    if not final_auth["valid"]:
        if flag:
            return _refuse("REFUSED", "gate", "expired", None)
    t0 = time.perf_counter()
    try:
        clear_fn()
    except BaseException:
        pass
""",
        "gate_source": None,
    },
    {
        "id": "T18",
        "title": "Clean success path with zero blocking ops invoking clear_fn immediately",
        "expect_pass": True,
        "expected_category": None,
        "adapter_source": inspect.getsource(safe_clear_cublas_workspaces_v3),
        "gate_source": VALID_GATE_SOURCE,
    },
    {
        "id": "T19",
        "title": "Lock acquisition inside gate AFTER final time.monotonic()",
        "expect_pass": False,
        "expected_category": "POST_TTL_GATE_VIOLATION",
        "adapter_source": inspect.getsource(safe_clear_cublas_workspaces_v3),
        "gate_source": VALID_GATE_SOURCE.replace(
            '        return {\n            "valid": True,',
            '        self.state_machine._lock.acquire()\n        return {\n            "valid": True,',
            1,
        ),
    },
    {
        "id": "T20",
        "title": "External callback inside gate AFTER final time.monotonic()",
        "expect_pass": False,
        "expected_category": "POST_TTL_GATE_VIOLATION",
        "adapter_source": inspect.getsource(safe_clear_cublas_workspaces_v3),
        "gate_source": VALID_GATE_SOURCE.replace(
            '        return {\n            "valid": True,',
            '        external_post_ttl_hook()\n        return {\n            "valid": True,',
            1,
        ),
    },
]


def run_adversarial_suite_report() -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    all_ok = True
    for case in ADVERSARIAL_CASES:
        res = audit_post_gate_control_flow_source(
            case["adapter_source"],
            gate_source=case["gate_source"],
        )
        actual_pass = bool(res["verified"])
        matched = actual_pass == case["expect_pass"]
        findings = list(res.get("post_gate_to_clear_fn_blocking_ops", [])) + list(
            res.get("post_ttl_gate_violations", [])
        )
        categories = [f["category"] for f in findings]
        if not case["expect_pass"] and case["expected_category"] is not None:
            matched = matched and (case["expected_category"] in categories)
        if not matched:
            all_ok = False
        rows.append(
            {
                "id": case["id"],
                "title": case["title"],
                "expect_pass": case["expect_pass"],
                "actual_pass": actual_pass,
                "expected_category": case["expected_category"],
                "detected_categories": categories,
                "findings_count": len(findings),
                "matched": matched,
            }
        )
    return {"total_cases": len(rows), "all_matched": all_ok, "cases": rows}


def run_mutation_suite_report() -> Dict[str, Any]:
    """Run Mutation Testing directly on the real production `safe_clear_cublas_workspaces_v3` source."""
    prod_src = inspect.getsource(safe_clear_cublas_workspaces_v3)
    anchor = "            t_clr0 = time.perf_counter()\n"
    assert anchor in prod_src, "Production anchor not found"

    baseline_res = audit_post_gate_control_flow_source(prod_src, gate_source=VALID_GATE_SOURCE)

    mutations = [
        ("M01_if_lock", "            if True:\n                boundary_manager._coord_lock.acquire()\n"),
        ("M02_nested_if_sleep", "            if device_str:\n                if token:\n                    time.sleep(0.1)\n"),
        ("M03_finally_callback", "            try:\n                _m = 1\n            finally:\n                external_audit_hook()\n"),
        ("M04_ternary_dynamic_call", "            _m = getattr(backend, 'synchronize_device')(device_str) if True else None\n"),
        ("M05_post_gate_cuda_sync", "            backend.synchronize_device(device_str)\n"),
        ("M06_boolop_io", "            _m = (device_str is not None) and open('/dev/null')\n"),
    ]

    rows: List[Dict[str, Any]] = []
    all_caught = bool(baseline_res["verified"])
    for mid, snippet in mutations:
        mutated = prod_src.replace(anchor, snippet + anchor, 1)
        res = audit_post_gate_control_flow_source(mutated, gate_source=VALID_GATE_SOURCE)
        caught = not bool(res["verified"]) and len(res["post_gate_to_clear_fn_blocking_ops"]) > 0
        if not caught:
            all_caught = False
        first_f = res["post_gate_to_clear_fn_blocking_ops"][0] if res["post_gate_to_clear_fn_blocking_ops"] else {}
        rows.append(
            {
                "mutation_id": mid,
                "mutated_pass": bool(res["verified"]),
                "caught": caught,
                "detected_ast_node": first_f.get("ast_node"),
                "detected_category": first_f.get("category"),
                "detected_call": first_f.get("call"),
                "reason": first_f.get("reason"),
            }
        )
    return {
        "baseline_legitimate_pass": bool(baseline_res["verified"]),
        "total_mutations": len(rows),
        "mutations_caught": sum(1 for r in rows if r["caught"]),
        "all_passed": all_caught,
        "mutations": rows,
    }


def _make_adversarial_test(case: Dict[str, Any]):
    def _test(self: unittest.TestCase) -> None:
        res = audit_post_gate_control_flow_source(
            case["adapter_source"],
            gate_source=case["gate_source"],
        )
        self.assertEqual(
            res["verified"],
            case["expect_pass"],
            f"{case['id']} ({case['title']}) expected verified={case['expect_pass']}, got {res}",
        )
        if not case["expect_pass"] and case["expected_category"] is not None:
            findings = list(res.get("post_gate_to_clear_fn_blocking_ops", [])) + list(
                res.get("post_ttl_gate_violations", [])
            )
            cats = [f["category"] for f in findings]
            self.assertIn(case["expected_category"], cats, f"{case['id']} categories={cats}")

    _test.__doc__ = f"{case['id']}: {case['title']}"
    return _test


class TestAstControlFlowSecurityR3111(unittest.TestCase):

    def test_t21_unsupported_async_and_yield_fail_closed(self) -> None:
        src = _wrap_adapter("yield 1\n")
        res = audit_post_gate_control_flow_source(src)
        self.assertFalse(res["verified"])
        cats = [f["category"] for f in res["post_gate_to_clear_fn_blocking_ops"]]
        self.assertIn("UNSUPPORTED_CONTROL_FLOW", cats)

    def test_t22_local_alias_to_sleep_caught(self) -> None:
        src = _wrap_adapter("snooze(1)\n", pre_gate_body="snooze = time.sleep\n")
        res = audit_post_gate_control_flow_source(src)
        self.assertFalse(res["verified"])
        cats = [f["category"] for f in res["post_gate_to_clear_fn_blocking_ops"]]
        self.assertIn("IO_OPERATION", cats)

    def test_t23_refusal_branch_hidden_sleep_caught(self) -> None:
        src = """
def sample_bad_refusal(boundary_manager, token, device_str, backend):
    clear_fn = backend.get_clear_api()
    final_auth = boundary_manager.verify_final_clear_authorization_unlocked(token, device_str)
    if not final_auth["valid"]:
        time.sleep(2)
        return _refuse("REFUSED", "gate", "expired", None)
    t0 = time.perf_counter()
    try:
        clear_fn()
    except BaseException:
        pass
"""
        res = audit_post_gate_control_flow_source(src)
        self.assertFalse(res["verified"])
        cats = [f["category"] for f in res["post_gate_to_clear_fn_blocking_ops"]]
        self.assertIn("REFUSAL_BRANCH_UNSAFE_OP", cats)

    def test_mutation_testing_against_real_production_adapter(self) -> None:
        report = run_mutation_suite_report()
        self.assertTrue(report["baseline_legitimate_pass"], "Legitimate production source MUST pass")
        self.assertEqual(report["mutations_caught"], report["total_mutations"])
        self.assertTrue(report["all_passed"])


for _c in ADVERSARIAL_CASES:
    setattr(TestAstControlFlowSecurityR3111, f"test_{_c['id'].lower()}", _make_adversarial_test(_c))


if __name__ == "__main__":
    unittest.main()
