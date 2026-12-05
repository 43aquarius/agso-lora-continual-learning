#!/usr/bin/env python3
"""
Phase 2.5.1-R2 — Suite 2: Pre-Write Isolated RNG Validation, Transactional Adapter+RNG
Commit/Rollback Atomicity, FATAL_CHECKPOINT_LOAD, and 4 Legacy Corruption Rejections.

Every payload-level negative test builds a VALID re-signed SHA-256 envelope so the
test proves rejection comes from RNG/schema validation — NOT the SHA-256 digest check!

Outputs: temp_review_phase2/phase251_r2/rng_atomicity_validation_r2.json
"""

import hashlib
import io
import json
import pickle
import random
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

R2_DIR = Path(__file__).resolve().parent.parent
if str(R2_DIR) not in sys.path:
    sys.path.insert(0, str(R2_DIR))

from cpu_prototype import (
    CHECKPOINT_SCHEMA_VERSION,
    SYNTHETIC_OFFLINE_REVISION,
    CheckpointCorruptionError,
    CheckpointRNGError,
    FactoredAnchor,
    FactoredAnchorBank,
    FatalCheckpointLoadError,
    SubspaceBank,
    build_tiny_qwen2_peft,
    load_task_checkpoint,
    save_task_checkpoint,
)
from cpu_prototype.model_adapter import TARGET_MODULES


def _adapter_digest(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for n, p in sorted(model.named_parameters()):
        if p.requires_grad and (".lora_A." in n or ".lora_B." in n):
            h.update(n.encode("utf-8"))
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _py_rng_digest(st: Any) -> str:
    return hashlib.sha256(pickle.dumps(st)).hexdigest()


def _torch_rng_digest(st: torch.Tensor) -> str:
    return hashlib.sha256(st.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _snap_adapters(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {
        n: p.detach().cpu().clone()
        for n, p in sorted(model.named_parameters())
        if p.requires_grad and (".lora_A." in n or ".lora_B." in n)
    }


def _adapters_equal(model: torch.nn.Module, ref: Dict[str, torch.Tensor]) -> bool:
    cur = _snap_adapters(model)
    return set(cur.keys()) == set(ref.keys()) and all(torch.equal(cur[k], ref[k]) for k in ref)


def _dummy_metrics() -> Dict[str, Any]:
    return {
        "zero_shot_acc": [4.8], "zero_shot_free": [4.8],
        "ho_init": 4.8, "ho_init_free": 4.8,
        "acc_matrix": [[4.7]], "free_matrix": [[4.7]],
        "task_losses": {"T0": [4.8, 4.7]}, "nan_detected": False,
    }


def _dummy_hp() -> Dict[str, Any]:
    return {
        "lr": 2e-4, "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
        "target_modules": list(TARGET_MODULES), "lambda_b": 0.05, "agso_tau": -0.15,
        "adamw_config": {"weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8},
        "m5_config": {"gamma": 1.5, "max_margin_shift_ratio": 0.05, "max_margin_iters": 8, "adamw_strategy": "S1_KEEP_ORIGINAL"},
    }


def _resign_payload(src: Path, dst: Path, mut_fn) -> str:
    env = torch.load(src, map_location="cpu", weights_only=False)
    pl = torch.load(io.BytesIO(env["payload_bytes"]), map_location="cpu", weights_only=False)
    mut_fn(pl)
    buf = io.BytesIO()
    torch.save(pl, buf)
    pb = buf.getvalue()
    sha = hashlib.sha256(pb).hexdigest()
    torch.save({
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "payload_sha256": sha,
        "payload_bytes": pb,
    }, dst)
    # Confirm envelope SHA is strictly valid!
    chk = torch.load(dst, map_location="cpu", weights_only=False)
    assert hashlib.sha256(chk["payload_bytes"]).hexdigest() == chk["payload_sha256"]
    return sha


def run_rng_atomicity_tests(out_dir: Path = R2_DIR) -> Dict[str, Any]:
    print("\n=== [R2 SUITE 2] Isolated Pre-Write RNG Validation & Transactional Atomicity ===")
    m_name = "synthetic/qwen2-28l-rng"
    m_rev = SYNTHETIC_OFFLINE_REVISION
    cases: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        ms, mids, _, _, _ = build_tiny_qwen2_peft(seed=25210, num_layers=28)
        ab = FactoredAnchorBank([m["id"] for m in mids], lora_r=16)
        # Add 1 real width-16 anchor on each mid module so C4 width>2r test can widen it
        for m in mids:
            B0 = m["B"].detach().cpu().double().numpy().copy()
            A0 = m["A"].detach().cpu().double().numpy().copy()
            ab.anchors[m["id"]].append(FactoredAnchor(B_tilde=B0, A_tilde=A0, orig_width=16, task_id="T0"))
        sb = SubspaceBank(energy_threshold=0.95, max_basis_dim=64)
        for n, p in ms.named_parameters():
            if "lora_A" in n and p.requires_grad:
                sb.update_from_lora_a(n, p)

        # Save baseline valid full_rng_saved checkpoint with distinct RNG seed 11111
        random.seed(11111)
        torch.manual_seed(11111)
        ckpt_full_saved_py = random.getstate()
        ckpt_full_saved_tc = torch.get_rng_state().clone()
        ckpt_full = td / "valid_full_rng.pt"
        save_task_checkpoint(
            ckpt_full, model=ms, anchor_bank=ab, subspace_bank=sb, metrics=_dummy_metrics(),
            run_id="rng_full", method="agso_b_reg_m5", seed=77, data_seed=88, completed_task_idx=0,
            model_name=m_name, model_revision=m_rev, hyperparams=_dummy_hp(), rng_mode="full_rng_saved",
        )
        # Save baseline valid deterministic_task_reseed checkpoint
        ckpt_det = td / "valid_det_reseed.pt"
        save_task_checkpoint(
            ckpt_det, model=ms, anchor_bank=ab, subspace_bank=sb, metrics=_dummy_metrics(),
            run_id="rng_det", method="agso_b_reg_m5", seed=77, data_seed=88, completed_task_idx=0,
            model_name=m_name, model_revision=m_rev, hyperparams=_dummy_hp(), rng_mode="deterministic_task_reseed",
        )
        saved_ad_digest = _adapter_digest(ms)

        def _prep_target_model_and_rng(tag_seed: int):
            mt, _, _, _, _ = build_tiny_qwen2_peft(seed=25210, num_layers=28)
            with torch.no_grad():
                for n, p in mt.named_parameters():
                    if p.requires_grad and (".lora_A." in n or ".lora_B." in n):
                        p.fill_(0.6180339)
            random.seed(tag_seed)
            torch.manual_seed(tag_seed)
            # Advance a couple draws so internal MT cursor differs cleanly from ckpt seed 11111
            _ = random.random()
            _ = torch.rand(3)
            return mt

        def _run_neg(cid: str, ckpt_path: Path, exp_exc, *, resigned_valid_sha: bool, **load_kw):
            mt = _prep_target_model_and_rng(50000 + len(cases))
            pre_ad = _snap_adapters(mt)
            pre_ad_sha = _adapter_digest(mt)
            pre_py = random.getstate()
            pre_py_sha = _py_rng_digest(pre_py)
            pre_tc = torch.get_rng_state().clone()
            pre_tc_sha = _torch_rng_digest(pre_tc)
            assert pre_ad_sha != saved_ad_digest
            assert pre_py_sha != _py_rng_digest(ckpt_full_saved_py)
            assert pre_tc_sha != _torch_rng_digest(ckpt_full_saved_tc)

            reported_success = False
            got_exc = "NONE"
            err_msg = ""
            try:
                _ = load_task_checkpoint(
                    ckpt_path, mt, expected_model_name=m_name, expected_model_revision=m_rev, **load_kw
                )
                reported_success = True
            except BaseException as exc:
                if not isinstance(exc, exp_exc):
                    raise AssertionError(f"{cid}: expected {exp_exc.__name__}, got {type(exc).__name__}: {exc}") from exc
                got_exc = type(exc).__name__
                err_msg = str(exc)

            post_ad_sha = _adapter_digest(mt)
            post_py = random.getstate()
            post_py_sha = _py_rng_digest(post_py)
            post_tc = torch.get_rng_state().clone()
            post_tc_sha = _torch_rng_digest(post_tc)

            ad_exact = _adapters_equal(mt, pre_ad) and (post_ad_sha == pre_ad_sha)
            py_exact = (post_py == pre_py) and (post_py_sha == pre_py_sha)
            tc_exact = bool(torch.equal(post_tc, pre_tc)) and (post_tc_sha == pre_tc_sha)
            fully_restored = bool(ad_exact and py_exact and tc_exact)
            assert (not reported_success) and fully_restored, (
                f"{cid} FAILED atomicity: success={reported_success}, ad={ad_exact}, py={py_exact}, tc={tc_exact}"
            )
            cases[cid] = {
                "resigned_valid_sha256_envelope": resigned_valid_sha,
                "expected_exception": exp_exc.__name__,
                "raised_exception": got_exc,
                "error_excerpt": err_msg[:180],
                "adapter_sha_before": pre_ad_sha[:16],
                "adapter_sha_after": post_ad_sha[:16],
                "adapter_bit_exact_restored": ad_exact,
                "python_rng_sha_before": pre_py_sha[:16],
                "python_rng_sha_after": post_py_sha[:16],
                "python_rng_bit_exact_restored": py_exact,
                "torch_cpu_rng_sha_before": pre_tc_sha[:16],
                "torch_cpu_rng_sha_after": post_tc_sha[:16],
                "torch_cpu_rng_bit_exact_restored": tc_exact,
                "fully_restored": fully_restored,
                "falsely_reported_success": reported_success,
                "pass": True,
            }
            print(f"  [{cid}] PASS ({got_exc}) | ad=OK py_rng=OK torch_rng=OK")

        # 1-8: Pre-write isolated RNG validation negative tests (ALL valid re-signed SHA-256!)
        rng_tamper_specs = [
            ("R2_NEG_01_invalid_rng_mode", ckpt_full, lambda pl: pl.update({"rng_mode": "invalid_mode"})),
            ("R2_NEG_02_full_rng_state_none", ckpt_full, lambda pl: pl.update({"rng_state": None})),
            ("R2_NEG_03_missing_python_random", ckpt_full, lambda pl: pl["rng_state"].pop("python_random")),
            ("R2_NEG_04_missing_torch_cpu", ckpt_full, lambda pl: pl["rng_state"].pop("torch_cpu")),
            ("R2_NEG_05a_invalid_py_rng_tuple_len", ckpt_full, lambda pl: pl["rng_state"].update({"python_random": (3, (1, 2))})),
            ("R2_NEG_05b_invalid_py_rng_bad_version", ckpt_full, lambda pl: pl["rng_state"].update({"python_random": (999, tuple([0] * 625), None)})),
            ("R2_NEG_05c_invalid_py_rng_bad_mt_cursor", ckpt_full, lambda pl: pl["rng_state"].update({"python_random": (3, tuple([1] * 624 + [99999]), None)})),
            ("R2_NEG_06a_torch_rng_wrong_dtype_int64", ckpt_full, lambda pl: pl["rng_state"].update({"torch_cpu": torch.zeros(5056, dtype=torch.int64)})),
            ("R2_NEG_06b_torch_rng_wrong_dtype_fp32", ckpt_full, lambda pl: pl["rng_state"].update({"torch_cpu": torch.zeros(5056, dtype=torch.float32)})),
            ("R2_NEG_07a_torch_rng_wrong_len_short", ckpt_full, lambda pl: pl["rng_state"].update({"torch_cpu": torch.zeros(128, dtype=torch.uint8)})),
            ("R2_NEG_07b_torch_rng_wrong_shape_2d", ckpt_full, lambda pl: pl["rng_state"].update({"torch_cpu": torch.zeros((1, 5056), dtype=torch.uint8)})),
            ("R2_NEG_08a_det_reseed_state_none", ckpt_det, lambda pl: pl.update({"rng_state": None})),
            ("R2_NEG_08b_det_reseed_missing_key", ckpt_det, lambda pl: pl["rng_state"].pop("reseed_policy")),
            ("R2_NEG_08c_det_reseed_claims_bit_exact_true", ckpt_det, lambda pl: pl["rng_state"].update({"bit_exact_stream_guaranteed": True})),
            ("R2_NEG_08d_det_reseed_seed_mismatch", ckpt_det, lambda pl: pl["rng_state"].update({"seed": 99999})),
        ]
        for cid, src_p, mfn in rng_tamper_specs:
            dst_p = td / f"{cid}.pt"
            _resign_payload(src_p, dst_p, mfn)
            _run_neg(cid, dst_p, CheckpointRNGError, resigned_valid_sha=True)

        # 9: Recoverable exception injected MID-WAY through adapter copy_ (after tensor idx 10 of 224 written!)
        _run_neg(
            "R2_NEG_09_mid_adapter_copy_exception",
            ckpt_full, RuntimeError, resigned_valid_sha=True,
            _inject_adapter_copy_fault=(10, RuntimeError("SIM_MID_ADAPTER_COPY_FAULT")),
        )

        # 10a/10b/10c: Exception injected DURING RNG write stage (after ALL 224 adapters copied!)
        _run_neg(
            "R2_NEG_10a_rng_apply_fault_after_python_setstate",
            ckpt_full, RuntimeError, resigned_valid_sha=True,
            _inject_rng_apply_fault=("after_py", RuntimeError("SIM_RNG_FAULT_AFTER_PY")),
        )
        _run_neg(
            "R2_NEG_10b_rng_apply_fault_after_torch_setstate",
            ckpt_full, RuntimeError, resigned_valid_sha=True,
            _inject_rng_apply_fault=("after_torch", RuntimeError("SIM_RNG_FAULT_AFTER_TORCH")),
        )
        _run_neg(
            "R2_NEG_10c_keyboard_interrupt_during_rng_apply",
            ckpt_full, KeyboardInterrupt, resigned_valid_sha=True,
            _inject_rng_apply_fault=("after_py", KeyboardInterrupt("SIM_SIGINT_RNG")),
        )

        # 11: Rollback ITSELF fails -> must raise FatalCheckpointLoadError (status='FATAL_CHECKPOINT_LOAD')!
        mt_fat = _prep_target_model_and_rng(66666)
        fat_exc = None
        try:
            load_task_checkpoint(
                ckpt_full, mt_fat, expected_model_name=m_name, expected_model_revision=m_rev,
                _inject_rng_apply_fault=("after_py", RuntimeError("TRIGGER_RB")),
                _inject_rollback_fault=OSError("SIM_DOUBLE_FAULT_RB"),
            )
        except FatalCheckpointLoadError as exc:
            fat_exc = exc
        assert fat_exc is not None and fat_exc.status == "FATAL_CHECKPOINT_LOAD"
        cases["R2_NEG_11_double_fault_raises_FATAL_CHECKPOINT_LOAD"] = {
            "expected_status": "FATAL_CHECKPOINT_LOAD",
            "actual_status": fat_exc.status,
            "raised_exception": type(fat_exc).__name__,
            "falsely_reported_success": False,
            "details": fat_exc.details,
            "pass": True,
        }
        print("  [R2_NEG_11_double_fault_raises_FATAL_CHECKPOINT_LOAD] PASS (status=FATAL_CHECKPOINT_LOAD)")

        # 12: Positive deterministic_task_reseed load (does NOT overwrite global RNG, explicitly False)
        mt_det = _prep_target_model_and_rng(77777)
        pre_py_d, pre_tc_d = random.getstate(), torch.get_rng_state().clone()
        r_det = load_task_checkpoint(ckpt_det, mt_det, expected_model_name=m_name, expected_model_revision=m_rev)
        assert r_det["load_status"] == "LOAD_COMMITTED"
        assert r_det["rng_mode"] == "deterministic_task_reseed"
        assert r_det["rng_restored_bit_exact"] is False
        assert _adapter_digest(mt_det) == saved_ad_digest
        assert random.getstate() == pre_py_d and bool(torch.equal(torch.get_rng_state(), pre_tc_d))
        cases["R2_POS_12_deterministic_task_reseed_valid"] = {
            "load_status": r_det["load_status"],
            "rng_restored_bit_exact": False,
            "adapters_loaded_bit_exact": True,
            "global_rng_untouched": True,
            "pass": True,
        }
        print("  [R2_POS_12_deterministic_task_reseed_valid] PASS (bit_exact=False, global RNG untouched)")

        # 13: Positive full_rng_saved load (restores both adapters & CPU RNG bit-exact!)
        mt_pos = _prep_target_model_and_rng(88888)
        r_pos = load_task_checkpoint(ckpt_full, mt_pos, expected_model_name=m_name, expected_model_revision=m_rev)
        assert r_pos["load_status"] == "LOAD_COMMITTED"
        assert r_pos["rng_restored_bit_exact"] is True
        assert _adapter_digest(mt_pos) == saved_ad_digest
        assert random.getstate() == ckpt_full_saved_py and bool(torch.equal(torch.get_rng_state(), ckpt_full_saved_tc))
        cases["R2_POS_13_full_rng_saved_valid"] = {
            "load_status": r_pos["load_status"],
            "rng_restored_bit_exact": True,
            "adapters_loaded_bit_exact": True,
            "python_rng_matches_saved": True,
            "torch_cpu_rng_matches_saved": True,
            "rng_scope_note": r_pos["rng_scope_note"],
            "pass": True,
        }
        print("  [R2_POS_13_full_rng_saved_valid] PASS (adapters + py/torch CPU RNG bit-exact)")

        # 14: Retain all 4 legacy corruption rejections (all asserting adapter + RNG untouched!)
        p_trunc = td / "c1_trunc.pt"
        raw_b = ckpt_full.read_bytes()
        p_trunc.write_bytes(raw_b[: len(raw_b) // 3])
        _run_neg("LEGACY_C1_truncated", p_trunc, CheckpointCorruptionError, resigned_valid_sha=False)

        p_sha = td / "c2_bad_sha.pt"
        env_s = torch.load(ckpt_full, map_location="cpu", weights_only=False)
        env_s["payload_sha256"] = "0" * 64
        torch.save(env_s, p_sha)
        _run_neg("LEGACY_C2_bad_sha256", p_sha, CheckpointCorruptionError, resigned_valid_sha=False)

        p_nosb = td / "c3_missing_subspace_bases.pt"
        _resign_payload(ckpt_full, p_nosb, lambda pl: pl["subspace_bank"].pop("bases"))
        _run_neg("LEGACY_C3_missing_subspace_bases", p_nosb, CheckpointCorruptionError, resigned_valid_sha=True)

        p_wide = td / "c4_invalid_anchor_width_gt_2r.pt"
        def _widen(pl):
            k0 = next(iter(pl["factored_anchor_bank"]["anchors"].keys()))
            a0 = pl["factored_anchor_bank"]["anchors"][k0][0]
            a0["B_tilde"] = np.concatenate([a0["B_tilde"]] * 3, axis=1)  # width 48 > 2r=32!
            a0["A_tilde"] = np.concatenate([a0["A_tilde"]] * 3, axis=0)
        _resign_payload(ckpt_full, p_wide, _widen)
        _run_neg("LEGACY_C4_invalid_anchor_width_gt_2r", p_wide, CheckpointCorruptionError, resigned_valid_sha=True)

    payload = {
        "pass": True,
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "total_cases": len(cases),
        "rng_scope_boundary": "CPU Python random + PyTorch CPU torch.Generator ONLY; CUDA RNG NOT covered.",
        "security_trust_boundary": "SHA-256 detects accidental corruption/truncation only; NOT a digital signature against malicious pickle.",
        "all_negative_cases_fully_restored": all(
            v.get("fully_restored", True) for k, v in cases.items()
            if k not in ("R2_NEG_11_double_fault_raises_FATAL_CHECKPOINT_LOAD", "R2_POS_12_deterministic_task_reseed_valid", "R2_POS_13_full_rng_saved_valid")
        ),
        "cases": cases,
    }
    (out_dir / "rng_atomicity_validation_r2.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"  PASS: {len(cases)}/{len(cases)} RNG atomicity, commit-rollback & corruption tests clean!")
    return {"pass": True, "total_cases": len(cases)}


if __name__ == "__main__":
    res = run_rng_atomicity_tests()
    assert res["pass"]
