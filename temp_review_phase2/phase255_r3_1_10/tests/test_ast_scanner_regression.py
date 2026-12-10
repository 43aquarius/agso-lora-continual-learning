"""Phase 2.5.5-R3.1.8 AST Scanner & Production Test-Interface Regression Suite (Task D).

Verifies:
1. R3.1.6 known vulnerabilities (`bypass_admission_for_test`, `set_state_for_test`) are caught as HIGH.
2. R3.1.7 known vulnerabilities (`join_fn_override`, `pre_critical_section_hook`, `inside_critical_section_hook`) are caught as HIGH.
3. R3.1.8 clock/test-only patterns (`clock_override`, `time_provider_for_test`, `fake_clock`, `*_test_only`, `**kwargs`, dynamic `setattr`, alias callable forwarding) are caught.
4. Legitimate business callables in `AUDITED_ALLOWLIST` are NOT falsely flagged as HIGH or MEDIUM.
5. Full scan of `phase255_r3_1_8/diagnostics/` produces 0 HIGH, 0 MEDIUM, 0 direct state writes.
"""

from __future__ import annotations

import os
import unittest

from diagnostics.additional_audit_scripts import run_structural_audit
from diagnostics.production_test_interface_inventory import scan_directory, scan_source


class TestAstScannerRegressionR318(unittest.TestCase):
    def test_d01_catches_r316_bypass_and_state_set_hooks(self) -> None:
        sample = (
            "class Bad:\n"
            "    def mutate(self, x, bypass_admission_for_test=False):\n"
            "        pass\n"
            "    def set_state_for_test(self, s):\n"
            "        self._state = s\n"
        )
        res = scan_source(sample, filename="r316_sample.py")
        self.assertGreaterEqual(res["high_risk_count"], 2)
        self.assertGreaterEqual(res["direct_state_writes_count"], 1)

    def test_d02_catches_r317_override_and_cs_hooks(self) -> None:
        sample = (
            "def join_worker(self, wid, *, join_fn_override=None):\n"
            "    if join_fn_override: join_fn_override()\n"
            "def safe_clear(bm, tok, pre_critical_section_hook=None, inside_critical_section_hook=None):\n"
            "    if pre_critical_section_hook: pre_critical_section_hook()\n"
            "    if inside_critical_section_hook: inside_critical_section_hook()\n"
        )
        res = scan_source(sample, filename="r317_sample.py")
        self.assertGreaterEqual(res["high_risk_count"], 3)

    def test_d03_catches_r318_clock_override_and_time_provider_hooks(self) -> None:
        sample = (
            "def acquire_authorization(self, *, clock_override=None, time_provider_for_test=None, fake_clock=None):\n"
            "    return clock_override() if clock_override else time_provider_for_test()\n"
            "def helper_test_only(x):\n"
            "    return x\n"
        )
        res = scan_source(sample, filename="r318_clock_sample.py")
        self.assertGreaterEqual(res["high_risk_count"], 4)

    def test_d04_catches_unconstrained_kwargs_dynamic_setattr_and_alias_callable(self) -> None:
        sample = (
            "def sneaky_wrapper(self, cb_fn, **kwargs):\n"
            "    f = cb_fn\n"
            "    setattr(self, '_boundary_active', False)\n"
            "    return f()\n"
        )
        res = scan_source(sample, filename="sneaky_sample.py")
        patterns = {f["matched_pattern"] for f in res["findings"]}
        self.assertIn("structural:unconstrained_kwargs", patterns)
        self.assertIn("structural:dynamic_setattr", patterns)
        self.assertIn("structural:external_callable_invoked", patterns)

    def test_d05_legitimate_business_callable_not_flagged_high_or_medium(self) -> None:
        sample = (
            "class ManagedWorkerRegistry:\n"
            "    def start_managed_worker(self, target):\n"
            "        return target()\n"
        )
        res = scan_source(sample, filename="legit_sample.py")
        self.assertEqual(res["high_risk_count"], 0)
        self.assertEqual(res["medium_risk_count"], 0)
        self.assertEqual(res["allowlisted_count"], 1)

    def test_d06_live_r318_diagnostics_zero_high_medium_direct_writes(self) -> None:
        diag_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "diagnostics")
        res = scan_directory(diag_dir)
        self.assertEqual(res["high_risk_count"], 0, f"Unexpected HIGH findings: {res['high_risk_findings']}")
        self.assertEqual(res["medium_risk_count"], 0, f"Unexpected MEDIUM findings: {res['medium_risk_findings']}")
        self.assertEqual(res["direct_state_writes_count"], 0, f"Unexpected direct writes: {res['direct_state_writes']}")
        self.assertGreater(res["allowlisted_count"], 0)

    def test_d07_structural_audit_passes_on_r318(self) -> None:
        audit = run_structural_audit()
        self.assertTrue(audit["passed"], f"Structural audit failed: {audit}")
        self.assertTrue(audit["all_classes_sealed"])
        self.assertEqual(audit["signature_violations"], [])
        self.assertTrue(audit["atomic_capability_delegation_verified"])


if __name__ == "__main__":
    unittest.main()
