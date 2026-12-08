"""CPU simulation regression test for R3 happy-path behavior (Section 9)."""

import sys
import unittest
from pathlib import Path

R3_1_ROOT = Path(__file__).resolve().parents[1]
if str(R3_1_ROOT) not in sys.path:
    sys.path.insert(0, str(R3_1_ROOT))

from diagnostics.fault_injection_tests import make_env
from diagnostics.workspace_clear_adapter import (
    CLEANUP_DELTA_THRESHOLD_MIB,
    evaluate_original_8mib_acceptance,
    safe_clear_cublas_workspaces_v2,
)


class TestR3Regression(unittest.TestCase):
    def test_01_full_r3_happy_path_with_new_token_per_clear(self):
        wr, sr, tx, bm, h = make_env(initial_allocated=18743296, initial_reserved=44040192)
        be = h.build_backend()

        tok1, info1 = bm.acquire_authorization("cuda:0")
        self.assertTrue(info1["granted"])
        r1 = safe_clear_cublas_workspaces_v2(
            boundary_manager=bm, token=tok1, device_str="cuda:0", backend=be, run_empty_cache=True
        )
        self.assertTrue(r1["succeeded"])
        self.assertTrue(r1["real_workspace_released"])
        self.assertEqual(r1["workspace_clear_result"]["allocated_freed_by_workspace_clear_bytes"], 18743296)
        self.assertEqual(r1["empty_cache_result"]["reserved_freed_by_empty_cache_bytes"], 44040192)

        h.allocated = 27656192
        h.reserved = 46137344

        r_reuse = safe_clear_cublas_workspaces_v2(
            boundary_manager=bm, token=tok1, device_str="cuda:0", backend=be, run_empty_cache=True
        )
        self.assertFalse(r_reuse["executed"])
        self.assertEqual(r_reuse["reason"], "token_already_consumed")
        self.assertEqual(h.clear_api_call_count, 1)

        tok2, info2 = bm.acquire_authorization("cuda:0")
        self.assertTrue(info2["granted"])
        self.assertNotEqual(tok1.token_id, tok2.token_id)
        r2 = safe_clear_cublas_workspaces_v2(
            boundary_manager=bm, token=tok2, device_str="cuda:0", backend=be, run_empty_cache=True
        )
        self.assertTrue(r2["succeeded"])
        self.assertTrue(r2["real_workspace_released"])
        self.assertEqual(r2["workspace_clear_result"]["allocated_freed_by_workspace_clear_bytes"], 27656192)
        self.assertEqual(r2["empty_cache_result"]["stats_after_empty_cache"]["allocated_bytes"], 0)
        self.assertEqual(h.clear_api_call_count, 2)

        self.assertEqual(CLEANUP_DELTA_THRESHOLD_MIB, 8.0)
        p5 = evaluate_original_8mib_acceptance(
            r2["empty_cache_result"]["stats_after_empty_cache"]["allocated_bytes"], 0
        )
        self.assertTrue(p5["passed"])
        self.assertFalse(p5["threshold_modified"])


if __name__ == "__main__":
    unittest.main()
