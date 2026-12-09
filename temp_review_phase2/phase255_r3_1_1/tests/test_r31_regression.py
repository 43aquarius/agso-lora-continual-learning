"""Regression tests preserving R3.1 security semantics on R3.1.1 hardened implementation."""

from __future__ import annotations

import time
import unittest

from diagnostics.workspace_clear_adapter import (
    evaluate_original_8mib_acceptance,
    inspect_cublas_workspace_clear_capability,
    make_v3_env,
    safe_clear_cublas_workspaces_v3,
)
from tests._helpers import assert_all_locks_released


class TestR31Regression(unittest.TestCase):
    def test_graph_capture_fail_closed_current_stream(self) -> None:
        # 1. Current stream capturing -> refused, clear_calls == 0
        env = make_v3_env(unmanaged_external_streams_possible=False)
        env["harness"].graph_capture_probe = lambda: True
        tok, auth = env["boundary_manager"].acquire_authorization("cuda:0")
        self.assertTrue(auth["granted"])
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=env["boundary_manager"],
            token=tok,
            device_str="cuda:0",
            backend=env["harness"].build_backend(),
        )
        self.assertFalse(res["executed"])
        self.assertEqual(env["harness"].clear_api_call_count, 0)
        assert_all_locks_released(env["boundary_manager"])

        # 2. Current stream probe raises -> UNKNOWN -> refused, clear_calls == 0
        env2 = make_v3_env(unmanaged_external_streams_possible=False)
        env2["harness"].graph_capture_probe = lambda: (_ for _ in ()).throw(RuntimeError("probe_boom"))
        tok2, _ = env2["boundary_manager"].acquire_authorization("cuda:0")
        res2 = safe_clear_cublas_workspaces_v3(
            boundary_manager=env2["boundary_manager"],
            token=tok2,
            device_str="cuda:0",
            backend=env2["harness"].build_backend(),
        )
        self.assertFalse(res2["executed"])
        self.assertEqual(env2["harness"].clear_api_call_count, 0)
        assert_all_locks_released(env2["boundary_manager"])

        # 3. Current stream probe returns None -> UNKNOWN -> refused, clear_calls == 0
        env3 = make_v3_env(unmanaged_external_streams_possible=False)
        env3["harness"].graph_capture_probe = lambda: None
        tok3, _ = env3["boundary_manager"].acquire_authorization("cuda:0")
        res3 = safe_clear_cublas_workspaces_v3(
            boundary_manager=env3["boundary_manager"],
            token=tok3,
            device_str="cuda:0",
            backend=env3["harness"].build_backend(),
        )
        self.assertFalse(res3["executed"])
        self.assertEqual(env3["harness"].clear_api_call_count, 0)
        assert_all_locks_released(env3["boundary_manager"])

    def test_workspace_api_unavailable_refuses_cleanly(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        env["harness"].api_present = False
        backend = env["harness"].build_backend()
        cap = inspect_cublas_workspace_clear_capability(backend)
        self.assertFalse(cap["api_exists"])

        tok, _ = env["boundary_manager"].acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=env["boundary_manager"],
            token=tok,
            device_str="cuda:0",
            backend=backend,
        )
        self.assertFalse(res["executed"])
        self.assertEqual(env["harness"].clear_api_call_count, 0)
        assert_all_locks_released(env["boundary_manager"])

    def test_forged_and_expired_and_wrong_device_tokens_rejected(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        backend = env["backend"]

        # Forged token
        res_forged = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token={"forged": True},
            device_str="cuda:0",
            backend=backend,
        )
        self.assertFalse(res_forged["executed"])
        self.assertEqual(env["harness"].clear_api_call_count, 0)

        # Wrong device
        tok, _ = bm.acquire_authorization("cuda:0")
        res_dev = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:1",
            backend=backend,
        )
        self.assertFalse(res_dev["executed"])
        self.assertEqual(env["harness"].clear_api_call_count, 0)

        # Expired token
        tok2, _ = bm.acquire_authorization("cuda:0", ttl_seconds=0.01)
        time.sleep(0.03)
        res_exp = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok2,
            device_str="cuda:0",
            backend=backend,
        )
        self.assertFalse(res_exp["executed"])
        self.assertEqual(env["harness"].clear_api_call_count, 0)
        assert_all_locks_released(bm)

    def test_original_8mib_threshold_preserved_unchanged(self) -> None:
        # <= 8.0 MiB passes
        ok = evaluate_original_8mib_acceptance(
            final_allocated_bytes=16 * 1024 * 1024,
            cold_start_baseline_allocated_bytes=8 * 1024 * 1024,
        )
        self.assertEqual(ok["threshold_mib"], 8.0)
        self.assertTrue(ok["passed"])

        # > 8.0 MiB fails (threshold NOT relaxed)
        fail = evaluate_original_8mib_acceptance(
            final_allocated_bytes=17 * 1024 * 1024,
            cold_start_baseline_allocated_bytes=8 * 1024 * 1024,
        )
        self.assertEqual(fail["threshold_mib"], 8.0)
        self.assertFalse(fail["passed"])


if __name__ == "__main__":
    unittest.main()
