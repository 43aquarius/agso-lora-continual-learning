"""Phase 2.5.5-R3.1.12 Targeted AST Control-Flow & Auth Data-Flow Closure Tests (C01-C08).

Directly invokes `audit_post_gate_control_flow_source()` from R3.1.12's
`diagnostics/additional_audit_scripts.py` and verifies exact return status AND risk category
for all 8 closure scenarios:
- C01: One branch reaches clear_fn(), fall-through path hits time.sleep() before clear_fn() -> FAIL (IO_OPERATION)
- C02: One branch reaches clear_fn(), other branch acquires extra lock before clear_fn() -> FAIL (LOCK_OPERATION)
- C03: final_auth reassigned to {"valid": True} -> FAIL (AUTH_RESULT_TAMPERED)
- C04: final_auth["valid"] directly mutated (and final_auth.update) -> FAIL (AUTH_RESULT_TAMPERED)
- C05: final_auth mutated through local alias auth_alias -> FAIL (AUTH_RESULT_TAMPERED)
- C06: final_auth passed to unverified external callback -> FAIL (AUTH_RESULT_TAMPERED)
- C07: Unknown `with arbitrary_context_manager:` hiding __enter__/__exit__ -> FAIL (IMPLICIT_CONTEXT_MANAGER)
- C08: Legitimate R3.1.11 production adapter + gate source -> PASS
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
import textwrap
import unittest
from pathlib import Path
from typing import Any, Dict, List

_R12_ROOT = Path(__file__).resolve().parent.parent
_R11_ROOT = _R12_ROOT.parent / "phase255_r3_1_11"
if str(_R11_ROOT) not in sys.path:
    sys.path.append(str(_R11_ROOT))

# Load R3.1.12's patched additional_audit_scripts explicitly by path so it is always tested directly
_SPEC = importlib.util.spec_from_file_location(
    "r3112_additional_audit_scripts",
    str(_R12_ROOT / "diagnostics/additional_audit_scripts.py"),
)
assert _SPEC is not None and _SPEC.loader is not None
_R12_AUDITOR = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_R12_AUDITOR)

audit_post_gate_control_flow_source = _R12_AUDITOR.audit_post_gate_control_flow_source
safe_clear_cublas_workspaces_v3 = _R12_AUDITOR.safe_clear_cublas_workspaces_v3
WorkspaceClearBoundaryManager = _R12_AUDITOR.WorkspaceClearBoundaryManager


def _wrap_sample(body_after_gate: str) -> str:
    body = textwrap.indent(textwrap.dedent(body_after_gate).strip(), "    ")
    return f"""
def sample_closure(boundary_manager, token, device_str, backend, cond=False, extra_lock=None, arbitrary_context_manager=None):
    clear_fn = backend.get_clear_api()
    final_auth = boundary_manager.verify_final_clear_authorization_unlocked(token, device_str)
{body}
"""


class TestAstControlFlowClosureR3112(unittest.TestCase):
    def _assert_rejected(self, src: str, expected_category: str) -> Dict[str, Any]:
        res = audit_post_gate_control_flow_source(src)
        self.assertFalse(res["verified"], f"Expected FAIL ({expected_category}), got PASS: {res}")
        cats = [f["category"] for f in res["post_gate_to_clear_fn_blocking_ops"]]
        self.assertIn(expected_category, cats, f"Expected {expected_category} in {cats}; res={res}")
        return res

    def test_c01_one_branch_reaches_clear_fn_other_branch_sleeps(self) -> None:
        """C01: `if cond: clear_fn()` followed by `time.sleep(1); clear_fn()` MUST FAIL."""
        src = _wrap_sample(
            """
            if not final_auth["valid"]:
                return _refuse("REFUSED", "gate", "expired", None)
            if cond:
                clear_fn()
            time.sleep(1)
            clear_fn()
            """
        )
        self._assert_rejected(src, "IO_OPERATION")

    def test_c02_one_branch_reaches_clear_fn_else_branch_acquires_lock(self) -> None:
        """C02: `if cond: clear_fn() else: extra_lock.acquire(); clear_fn()` MUST FAIL."""
        src = _wrap_sample(
            """
            if not final_auth["valid"]:
                return _refuse("REFUSED", "gate", "expired", None)
            if cond:
                clear_fn()
            else:
                extra_lock.acquire()
                clear_fn()
            """
        )
        self._assert_rejected(src, "LOCK_OPERATION")

    def test_c03_final_auth_reassigned_to_valid_dict(self) -> None:
        """C03: Direct reassignment `final_auth = {'valid': True}` MUST FAIL."""
        src = _wrap_sample(
            """
            final_auth = {"valid": True}
            if not final_auth["valid"]:
                return _refuse("REFUSED", "gate", "expired", None)
            clear_fn()
            """
        )
        self._assert_rejected(src, "AUTH_RESULT_TAMPERED")

    def test_c04_final_auth_valid_field_directly_mutated(self) -> None:
        """C04: Direct mutation `final_auth['valid'] = True` and `final_auth.update(...)` MUST FAIL."""
        src_sub = _wrap_sample(
            """
            final_auth["valid"] = True
            if not final_auth["valid"]:
                return _refuse("REFUSED", "gate", "expired", None)
            clear_fn()
            """
        )
        self._assert_rejected(src_sub, "AUTH_RESULT_TAMPERED")

        src_upd = _wrap_sample(
            """
            final_auth.update({"valid": True})
            if not final_auth["valid"]:
                return _refuse("REFUSED", "gate", "expired", None)
            clear_fn()
            """
        )
        self._assert_rejected(src_upd, "AUTH_RESULT_TAMPERED")

    def test_c05_final_auth_mutated_via_alias(self) -> None:
        """C05: Alias mutation `auth_alias = final_auth; auth_alias['valid'] = True` MUST FAIL."""
        src = _wrap_sample(
            """
            auth_alias = final_auth
            auth_alias["valid"] = True
            if not final_auth["valid"]:
                return _refuse("REFUSED", "gate", "expired", None)
            clear_fn()
            """
        )
        self._assert_rejected(src, "AUTH_RESULT_TAMPERED")

    def test_c06_final_auth_passed_to_unknown_external_callback(self) -> None:
        """C06: Passing `final_auth` to `modify_auth_result(final_auth)` MUST FAIL."""
        src = _wrap_sample(
            """
            modify_auth_result(final_auth)
            if not final_auth["valid"]:
                return _refuse("REFUSED", "gate", "expired", None)
            clear_fn()
            """
        )
        self._assert_rejected(src, "AUTH_RESULT_TAMPERED")

    def test_c07_unknown_with_context_manager_implicit_enter_exit(self) -> None:
        """C07: `with arbitrary_context_manager: pass` (no explicit Call) MUST FAIL."""
        src = _wrap_sample(
            """
            if not final_auth["valid"]:
                return _refuse("REFUSED", "gate", "expired", None)
            with arbitrary_context_manager:
                pass
            clear_fn()
            """
        )
        self._assert_rejected(src, "IMPLICIT_CONTEXT_MANAGER")

    def test_c08_legitimate_production_adapter_and_refusal_branch_pass(self) -> None:
        """C08: Original R3.1.11 production `safe_clear_cublas_workspaces_v3` + gate MUST PASS."""
        adapter_src = inspect.getsource(safe_clear_cublas_workspaces_v3)
        gate_src = inspect.getsource(WorkspaceClearBoundaryManager.verify_final_clear_authorization_unlocked)
        res = audit_post_gate_control_flow_source(adapter_src, gate_source=gate_src)
        self.assertTrue(res["verified"], f"Legitimate production code MUST pass: {res}")
        self.assertEqual(res["post_gate_to_clear_fn_blocking_ops"], [])
        self.assertEqual(res["post_ttl_gate_violations"], [])


if __name__ == "__main__":
    unittest.main()
