"""R3.1.6 A8: Genuine InternalCleanupCapability allows authorized cleanup; forged/revoked/foreign refused."""

from __future__ import annotations

import unittest
from diagnostics.stream_registry import InternalCleanupCapability, StreamAdmissionError
from diagnostics.workspace_clear_adapter import make_v3_env


class TestStreamInternalCleanupCapability(unittest.TestCase):
    def test_a8_genuine_capability_succeeds_forged_and_revoked_rejected(self) -> None:
        env = make_v3_env(unmanaged_external_streams_possible=False)
        bm = env["boundary_manager"]
        sr = bm.stream_registry
        sr.register_stream("s_clean", object(), device_str="cuda:0")
        sr.register_stream("s_keep", object(), device_str="cuda:0")

        tok, _ = bm.acquire_authorization("cuda:0")
        cap = bm.issue_internal_cleanup_capability(tok)

        # Forged / boolean / wrong-nonce capabilities MUST fail
        forged = InternalCleanupCapability(
            token_id=tok.token_id,
            coordinator_id=bm.coordinator_id,
            epoch=tok.epoch,
            _issuer_nonce="forged_nonce",
        )
        with self.assertRaises(StreamAdmissionError):
            sr.unregister_stream_authorized("s_keep", cleanup_capability=forged)
        with self.assertRaises(StreamAdmissionError):
            sr.unregister_stream_authorized("s_keep", cleanup_capability=True)  # type: ignore[arg-type]

        # Genuine active capability succeeds
        sr.unregister_stream_authorized("s_clean", cleanup_capability=cap)
        self.assertNotIn("s_clean", sr._streams)
        self.assertIn("s_keep", sr._streams)

        # After boundary revocation, same capability is immediately invalid
        bm.revoke_active_boundary("finished")
        with self.assertRaises(StreamAdmissionError):
            sr.unregister_stream_authorized("s_keep", cleanup_capability=cap)
        self.assertIn("s_keep", sr._streams)
