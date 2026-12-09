"""R3.1.7 WorkspaceClearAdapter Hook Removal & Callback Attack Tests (11 attack cases)."""

from __future__ import annotations

import inspect
import threading
import unittest

from diagnostics.workspace_clear_adapter import (
    make_v3_env,
    run_guarded_worker_and_clear_v3,
    safe_clear_cublas_workspaces_v3,
)
from tests._helpers import SynchronizedTestBackend, assert_full_clean_state


class TestAdapterHookRemoval(unittest.TestCase):
    def test_01_safe_clear_has_no_hook_or_override_or_kwargs_params(self) -> None:
        sig = inspect.signature(safe_clear_cublas_workspaces_v3)
        self.assertNotIn("pre_critical_section_hook", sig.parameters)
        self.assertNotIn("inside_critical_section_hook", sig.parameters)
        for pname, param in sig.parameters.items():
            self.assertNotIn("hook", pname)
            self.assertNotIn("override", pname)
            self.assertNotIn("bypass", pname)
            self.assertNotIn("test", pname)
            self.assertNotEqual(param.kind, inspect.Parameter.VAR_KEYWORD)

    def test_02_guarded_worker_clear_has_no_join_override_or_kwargs(self) -> None:
        sig = inspect.signature(run_guarded_worker_and_clear_v3)
        self.assertNotIn("join_fn_override", sig.parameters)
        for pname, param in sig.parameters.items():
            self.assertNotIn("hook", pname)
            self.assertNotIn("override", pname)
            self.assertNotIn("bypass", pname)
            self.assertNotEqual(param.kind, inspect.Parameter.VAR_KEYWORD)

    def test_03_passing_pre_critical_section_hook_raises_type_error(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok, _ = bm.acquire_authorization("cuda:0")
        with self.assertRaises(TypeError):
            safe_clear_cublas_workspaces_v3(
                boundary_manager=bm,
                token=tok,
                device_str="cuda:0",
                backend=env["backend"],
                pre_critical_section_hook=lambda: None,  # type: ignore[call-arg]
            )
        bm.revoke_active_boundary("cleanup")
        assert_full_clean_state(bm)

    def test_04_passing_inside_critical_section_hook_raises_type_error(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok, _ = bm.acquire_authorization("cuda:0")
        with self.assertRaises(TypeError):
            safe_clear_cublas_workspaces_v3(
                boundary_manager=bm,
                token=tok,
                device_str="cuda:0",
                backend=env["backend"],
                inside_critical_section_hook=lambda: None,  # type: ignore[call-arg]
            )
        bm.revoke_active_boundary("cleanup")
        assert_full_clean_state(bm)

    def test_05_passing_join_fn_override_to_guarded_clear_raises_type_error(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        with self.assertRaises(TypeError):
            run_guarded_worker_and_clear_v3(
                boundary_manager=bm,
                worker_target=lambda: None,
                backend=env["backend"],
                join_fn_override=lambda t, to: None,  # type: ignore[call-arg]
            )
        assert_full_clean_state(bm)

    def test_06_passing_unknown_alias_kwarg_raises_type_error(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok, _ = bm.acquire_authorization("cuda:0")
        for alias in ("callback", "debug_callback", "test_mode", "skip_gate", "on_enter"):
            with self.assertRaises(TypeError):
                safe_clear_cublas_workspaces_v3(
                    boundary_manager=bm,
                    token=tok,
                    device_str="cuda:0",
                    backend=env["backend"],
                    **{alias: lambda: None},  # type: ignore[arg-type]
                )
        bm.revoke_active_boundary("cleanup")
        assert_full_clean_state(bm)

    def test_07_legitimate_safe_clear_succeeds_without_any_hooks(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertTrue(res["succeeded"])
        self.assertEqual(env["harness"].clear_api_call_count, 1)
        assert_full_clean_state(bm)

    def test_08_legitimate_guarded_worker_and_clear_succeeds(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        res = run_guarded_worker_and_clear_v3(
            boundary_manager=bm,
            worker_target=lambda: None,
            join_timeout=2.0,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertTrue(res["clear_result"]["succeeded"])
        self.assertEqual(env["harness"].clear_api_call_count, 1)
        assert_full_clean_state(bm)

    def test_09_backend_sync_exception_fails_closed_without_calling_clear(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok, _ = bm.acquire_authorization("cuda:0")
        failing_backend = SynchronizedTestBackend(
            env["backend"],
            on_sync_raise=RuntimeError("injected_sync_failure"),
        )
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=failing_backend,  # type: ignore[arg-type]
        )
        self.assertFalse(res["succeeded"])
        self.assertEqual(env["harness"].clear_api_call_count, 0)
        assert_full_clean_state(bm)

    def test_10_backend_clear_exception_fails_closed_and_revokes_token(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        tok, _ = bm.acquire_authorization("cuda:0")
        failing_backend = SynchronizedTestBackend(
            env["backend"],
            on_clear_raise=RuntimeError("injected_clear_failure"),
        )
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=failing_backend,  # type: ignore[arg-type]
        )
        self.assertFalse(res["succeeded"])
        # Replay of failed token must be refused
        res2 = safe_clear_cublas_workspaces_v3(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertFalse(res2["succeeded"])
        assert_full_clean_state(bm)

    def test_11_non_production_boundary_manager_refused(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        res = safe_clear_cublas_workspaces_v3(
            boundary_manager=object(),  # type: ignore[arg-type]
            token=object(),
            device_str="cuda:0",
            backend=env["backend"],
        )
        self.assertFalse(res["succeeded"])
        self.assertEqual(res["status"], "REFUSED_INVALID_BOUNDARY_MANAGER")
