"""R3.1.7 AST Scanner Self-Test & Regression Suite (Task B3)."""

from __future__ import annotations

import os
import unittest

from diagnostics.production_test_interface_inventory import scan_directory, scan_source


class TestAstScannerRegression(unittest.TestCase):
    def test_01_catches_join_fn_override(self) -> None:
        code = "def join_worker(self, wid, join_fn_override=None):\n    if join_fn_override:\n        join_fn_override(wid)\n"
        res = scan_source(code, "sample_join.py")
        self.assertGreaterEqual(res["high_risk_count"], 1)
        self.assertTrue(any(f["param_name"] == "join_fn_override" for f in res["findings"]))

    def test_02_catches_pre_and_inside_critical_section_hooks(self) -> None:
        code = (
            "def safe_clear(pre_critical_section_hook=None, inside_critical_section_hook=None):\n"
            "    if pre_critical_section_hook: pre_critical_section_hook()\n"
            "    if inside_critical_section_hook: inside_critical_section_hook()\n"
        )
        res = scan_source(code, "sample_hooks.py")
        params = {f["param_name"] for f in res["findings"] if f["risk_level"] == "HIGH"}
        self.assertIn("pre_critical_section_hook", params)
        self.assertIn("inside_critical_section_hook", params)

    def test_03_catches_test_callback_and_bypass_and_unsafe_reset(self) -> None:
        code = (
            "def f1(test_callback=None): test_callback()\n"
            "def f2(bypass_admission_for_test=False): return bypass_admission_for_test\n"
            "def unsafe_reset_state(self): self._state = 'IDLE'\n"
        )
        res = scan_source(code, "sample_legacy.py")
        self.assertGreaterEqual(res["high_risk_count"], 3)
        self.assertEqual(res["direct_state_writes_count"], 1)

    def test_04_catches_kwargs_smuggling(self) -> None:
        code = "def clear_wrapper(token, **kwargs):\n    return kwargs.get('hook')()\n"
        res = scan_source(code, "sample_kwargs.py")
        self.assertTrue(any(f["matched_pattern"] == "structural:unconstrained_kwargs" for f in res["findings"]))

    def test_05_catches_alias_passed_external_callable(self) -> None:
        code = "def run_op(user_cb):\n    alias_fn = user_cb\n    alias_fn()\n"
        res = scan_source(code, "sample_alias.py")
        self.assertTrue(any(f["invokes_external_callable"] and f["param_name"] == "user_cb" for f in res["findings"]))

    def test_06_catches_wrapper_calling_hook_and_dynamic_setattr(self) -> None:
        code = "def wrapper(my_hook=None):\n    setattr(object(), 'x', 1)\n    if my_hook: my_hook()\n"
        res = scan_source(code, "sample_wrap.py")
        pats = {f["matched_pattern"] for f in res["findings"] if f["risk_level"] == "HIGH"}
        self.assertIn("param_name:hook_suffix", pats)
        self.assertIn("structural:dynamic_setattr", pats)

    def test_07_legitimate_business_callable_not_flagged_as_high(self) -> None:
        code = (
            "class ManagedWorkerRegistry:\n"
            "    def start_managed_worker(self, target):\n"
            "        return target()\n"
        )
        res = scan_source(code, "sample_legit.py")
        self.assertEqual(res["high_risk_count"], 0)
        self.assertEqual(res["allowlisted_count"], 1)

    def test_08_catches_all_four_r316_missed_hooks_in_r316_directory(self) -> None:
        r316_diag = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "phase255_r3_1_6", "diagnostics"))
        res = scan_directory(r316_diag)
        self.assertEqual(res["high_risk_count"], 4)
        hit_params = sorted(f["param_name"] for f in res["high_risk_findings"])
        self.assertEqual(
            hit_params,
            ["inside_critical_section_hook", "join_fn_override", "join_fn_override", "pre_critical_section_hook"],
        )

    def test_09_r317_production_directory_has_zero_high_and_zero_direct_writes(self) -> None:
        r317_diag = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "diagnostics"))
        res = scan_directory(r317_diag)
        self.assertEqual(res["high_risk_count"], 0)
        self.assertEqual(res["medium_risk_count"], 0)
        self.assertEqual(res["direct_state_writes_count"], 0)
