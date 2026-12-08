"""Unit tests for WorkspaceClearToken authorization, non-forgery, expiration, reuse, and device/epoch binding."""

import sys
import time
import unittest
from pathlib import Path

R3_1_ROOT = Path(__file__).resolve().parents[1]
if str(R3_1_ROOT) not in sys.path:
    sys.path.insert(0, str(R3_1_ROOT))

from diagnostics.fault_injection_tests import make_env
from diagnostics.workspace_clear_adapter import safe_clear_cublas_workspaces_v2
from diagnostics.workspace_clear_authorization import WorkspaceClearToken


class TestAuthorizationToken(unittest.TestCase):
    def test_01_no_token_or_boolean_true_rejected(self):
        wr, sr, tx, bm, h = make_env()
        for bad_tok in (None, True, False, "authorized", {"valid": True}):
            res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=bad_tok, device_str="cuda:0", backend=h.build_backend())
            self.assertFalse(res["executed"])
            self.assertEqual(res["status"], "REFUSED_UNAUTHORIZED")
            self.assertEqual(h.clear_api_call_count, 0)

    def test_02_forged_token_rejected(self):
        wr, sr, tx, bm, h = make_env()
        real_tok, _ = bm.acquire_authorization("cuda:0")
        forged = WorkspaceClearToken(
            token_id=real_tok.token_id,
            coordinator_id=bm.coordinator_id,
            device_str="cuda:0",
            epoch=real_tok.epoch,
            issued_at_monotonic=time.monotonic(),
            expires_at_monotonic=time.monotonic() + 10.0,
            _issuer_nonce="forged_nonce",
        )
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=forged, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["reason"], "forged_or_foreign_token")
        self.assertEqual(h.clear_api_call_count, 0)
        bm.revoke_active_boundary("cleanup")

    def test_03_expired_token_rejected(self):
        wr, sr, tx, bm, h = make_env()
        tok, _ = bm.acquire_authorization("cuda:0", ttl_seconds=0.02)
        time.sleep(0.05)
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertEqual(res["reason"], "token_expired")
        self.assertEqual(h.clear_api_call_count, 0)

    def test_04_consumed_token_cannot_be_reused(self):
        wr, sr, tx, bm, h = make_env()
        tok, _ = bm.acquire_authorization("cuda:0")
        r1 = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        r2 = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:0", backend=h.build_backend())
        self.assertTrue(r1["succeeded"])
        self.assertFalse(r2["executed"])
        self.assertEqual(r2["reason"], "token_already_consumed")
        self.assertEqual(h.clear_api_call_count, 1)

    def test_05_device_mismatch_rejected(self):
        wr, sr, tx, bm, h = make_env()
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(boundary_manager=bm, token=tok, device_str="cuda:1", backend=h.build_backend())
        self.assertFalse(res["executed"])
        self.assertIn("device_mismatch", res["reason"])
        self.assertEqual(h.clear_api_call_count, 0)

    def test_06_midflight_revocation_blocks_clear(self):
        wr, sr, tx, bm, h = make_env()
        tok, _ = bm.acquire_authorization("cuda:0")
        res = safe_clear_cublas_workspaces_v2(
            boundary_manager=bm,
            token=tok,
            device_str="cuda:0",
            backend=h.build_backend(),
            pre_clear_hook=lambda: bm.revoke_active_boundary("revoked_before_step8"),
        )
        self.assertFalse(res["executed"])
        self.assertEqual(res["status"], "REFUSED_BOUNDARY_INVALIDATED")
        self.assertEqual(h.clear_api_call_count, 0)


if __name__ == "__main__":
    unittest.main()
