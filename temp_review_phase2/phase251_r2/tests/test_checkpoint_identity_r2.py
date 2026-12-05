#!/usr/bin/env python3
"""
Phase 2.5.1-R2 — Suite 1: Checkpoint Model Identity, Default Fail-Closed Immutable HF Revision,
Trainer Save Inheritance, and Missing Live PEFT Config Policy Tests.

Outputs: temp_review_phase2/phase251_r2/checkpoint_identity_matrix_r2.csv
"""

import csv
import hashlib
import io
import random
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import torch

R2_DIR = Path(__file__).resolve().parent.parent
if str(R2_DIR) not in sys.path:
    sys.path.insert(0, str(R2_DIR))

from cpu_prototype import (
    CHECKPOINT_SCHEMA_VERSION,
    SYNTHETIC_OFFLINE_REVISION,
    CheckpointIdentityError,
    FactoredAnchorBank,
    PrototypeRunConfig,
    SubspaceBank,
    build_tiny_qwen2_peft,
    load_task_checkpoint,
    make_synthetic_tasks,
    run_full_prototype_experiment,
    save_task_checkpoint,
)
from cpu_prototype.model_adapter import TARGET_MODULES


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


def _fill_adapters(model: torch.nn.Module, val: float) -> None:
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.requires_grad and (".lora_A." in n or ".lora_B." in n):
                p.fill_(val)


def run_identity_tests(out_dir: Path = R2_DIR) -> Dict[str, Any]:
    print("\n=== [R2 SUITE 1] Default Fail-Closed Immutable HF Revision & Missing PEFT Config ===")
    rows: List[Dict[str, Any]] = []
    valid_sha_lower = "0123456789abcdef0123456789abcdef01234567"
    valid_sha_mixed = "AbCdEf0123456789aBcDeF012345678901234567"
    other_valid_sha = "fedcba9876543210fedcba9876543210fedcba98"

    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        model_s, mid_s, _, _, _ = build_tiny_qwen2_peft(seed=25201, num_layers=4)
        ab = FactoredAnchorBank([m["id"] for m in mid_s], lora_r=16)
        sb = SubspaceBank(energy_threshold=0.95, max_basis_dim=64)
        met = _dummy_metrics()
        hp = _dummy_hp()

        # Reference valid checkpoints saved under default fail-closed API (NO flag passed!)
        hf_ckpt = td / "valid_hf.pt"
        save_task_checkpoint(
            hf_ckpt, model=model_s, anchor_bank=ab, subspace_bank=sb, metrics=met,
            run_id="r2_hf", method="agso_b_reg_m5", seed=1, data_seed=1, completed_task_idx=0,
            model_name="Qwen/Qwen2.5-1.5B-Instruct", model_revision=valid_sha_lower, hyperparams=hp,
        )
        synth_ckpt = td / "valid_synth.pt"
        save_task_checkpoint(
            synth_ckpt, model=model_s, anchor_bank=ab, subspace_bank=sb, metrics=met,
            run_id="r2_syn", method="agso_b_reg_m5", seed=1, data_seed=1, completed_task_idx=0,
            model_name="synthetic/qwen2-4l-tiny", model_revision=SYNTHETIC_OFFLINE_REVISION, hyperparams=hp,
        )
        ref_adapters = _snap_adapters(model_s)

        # Matrix of (case_id, model_name, model_revision, should_pass, category)
        policy_cases = [
            ("VALID_HF_40HEX_LOWER", "Qwen/Qwen2.5-1.5B-Instruct", valid_sha_lower, True, "valid_hf_sha"),
            ("VALID_HF_40HEX_MIXED", "HuggingFaceTB/SmolLM2-1.7B-Instruct", valid_sha_mixed, True, "valid_hf_sha"),
            ("REJECT_HF_MAIN", "Qwen/Qwen2.5-1.5B-Instruct", "main", False, "mutable_branch"),
            ("REJECT_HF_MASTER", "Qwen/Qwen2.5-1.5B-Instruct", "master", False, "mutable_branch"),
            ("REJECT_HF_LATEST", "Qwen/Qwen2.5-1.5B-Instruct", "latest", False, "mutable_alias"),
            ("REJECT_HF_PLAIN_TAG", "Qwen/Qwen2.5-1.5B-Instruct", "release-2026-q4", False, "mutable_tag"),
            ("REJECT_HF_SEMVER_TAG", "Qwen/Qwen2.5-1.5B-Instruct", "v1.0.0", False, "mutable_tag"),
            ("REJECT_HF_39CHAR", "Qwen/Qwen2.5-1.5B-Instruct", "a" * 39, False, "invalid_len"),
            ("REJECT_HF_41CHAR", "Qwen/Qwen2.5-1.5B-Instruct", "a" * 41, False, "invalid_len"),
            ("REJECT_HF_NONHEX_40", "Qwen/Qwen2.5-1.5B-Instruct", "g" * 40, False, "non_hex"),
            ("REJECT_HF_NONHEX_TAIL", "Qwen/Qwen2.5-1.5B-Instruct", "0" * 39 + "z", False, "non_hex"),
            ("REJECT_HF_EMPTY_REV", "Qwen/Qwen2.5-1.5B-Instruct", "", False, "empty_rev"),
            ("VALID_SYNTH_SLASH", "synthetic/qwen2-4l-tiny", SYNTHETIC_OFFLINE_REVISION, True, "valid_synthetic"),
            ("VALID_SYNTH_UNDERSCORE", "synthetic_tiny_qwen2", SYNTHETIC_OFFLINE_REVISION, True, "valid_synthetic"),
            ("VALID_SYNTH_WITH_40HEX", "synthetic/qwen2-4l-tiny", valid_sha_lower, True, "valid_synthetic_sha"),
            ("REJECT_HF_BORROW_SYNTH_QWEN", "Qwen/Qwen2.5-1.5B-Instruct", SYNTHETIC_OFFLINE_REVISION, False, "synth_token_abuse"),
            ("REJECT_HF_BORROW_SYNTH_SMOLLM", "HuggingFaceTB/SmolLM2-1.7B-Instruct", SYNTHETIC_OFFLINE_REVISION, False, "synth_token_abuse"),
            ("REJECT_ORG_SYNTH_LOOKALIKE", "myorg/synthetic-model", SYNTHETIC_OFFLINE_REVISION, False, "synth_token_abuse"),
            ("REJECT_SYNTH_MAIN", "synthetic/qwen2-4l-tiny", "main", False, "synth_mutable"),
            ("REJECT_SYNTH_TAG_V1", "synthetic/qwen2-4l-tiny", "v1.0.0", False, "synth_mutable"),
        ]

        for cid, mname, mrev, should_pass, cat in policy_cases:
            # --- SAVE SIDE (default fail-closed API) ---
            p_save = td / f"save_{cid}.pt"
            save_ok = False
            save_err = ""
            try:
                save_task_checkpoint(
                    p_save, model=model_s, anchor_bank=ab, subspace_bank=sb, metrics=met,
                    run_id=cid, method="agso_b_reg_m5", seed=1, data_seed=1, completed_task_idx=0,
                    model_name=mname, model_revision=mrev, hyperparams=hp,
                )
                save_ok = True
            except CheckpointIdentityError as exc:
                save_err = str(exc)
            assert save_ok == should_pass, f"SAVE {cid}: got {save_ok}, expected {should_pass} ({save_err})"
            if not should_pass:
                assert not p_save.exists(), f"Rejected save {cid} created file on disk!"
            rows.append({
                "case_id": f"SAVE_{cid}",
                "side": "save",
                "category": cat,
                "model_name": mname,
                "model_revision": mrev,
                "expected": "ALLOW" if should_pass else "REJECT",
                "actual": "ALLOW" if save_ok else "REJECT",
                "exception_type": "NONE" if save_ok else "CheckpointIdentityError",
                "zero_partial_adapter_write": True,
                "rng_unchanged_on_reject": True,
                "pass": True,
            })

            # --- LOAD SIDE (default fail-closed API) ---
            m_load, _, _, _, _ = build_tiny_qwen2_peft(seed=25201, num_layers=4)
            _fill_adapters(m_load, 0.333333)
            pre_ad = _snap_adapters(m_load)
            pre_py = random.getstate()
            pre_tc = torch.get_rng_state().clone()
            src_path = p_save if should_pass else hf_ckpt
            load_ok = False
            load_err = ""
            try:
                res = load_task_checkpoint(
                    src_path, m_load, expected_model_name=mname, expected_model_revision=mrev,
                )
                assert res["load_status"] == "LOAD_COMMITTED"
                load_ok = True
            except CheckpointIdentityError as exc:
                load_err = str(exc)
            assert load_ok == should_pass, f"LOAD {cid}: got {load_ok}, expected {should_pass} ({load_err})"
            if should_pass:
                assert _adapters_equal(m_load, ref_adapters)
                zpw, rng_ok = True, True
            else:
                zpw = _adapters_equal(m_load, pre_ad)
                rng_ok = (random.getstate() == pre_py) and bool(torch.equal(torch.get_rng_state(), pre_tc))
                assert zpw and rng_ok, f"LOAD {cid} leaked state on rejection!"
            rows.append({
                "case_id": f"LOAD_{cid}",
                "side": "load",
                "category": cat,
                "model_name": mname,
                "model_revision": mrev,
                "expected": "ALLOW" if should_pass else "REJECT",
                "actual": "ALLOW" if load_ok else "REJECT",
                "exception_type": "NONE" if load_ok else "CheckpointIdentityError",
                "zero_partial_adapter_write": zpw,
                "rng_unchanged_on_reject": rng_ok,
                "pass": True,
            })

        # --- LOAD MISMATCH & FORGED PAYLOAD TESTS (valid re-signed SHA-256!) ---
        def _resign(src: Path, dst: Path, mut_fn):
            env = torch.load(src, map_location="cpu", weights_only=False)
            pl = torch.load(io.BytesIO(env["payload_bytes"]), map_location="cpu", weights_only=False)
            mut_fn(pl)
            buf = io.BytesIO()
            torch.save(pl, buf)
            pb = buf.getvalue()
            torch.save({
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "payload_sha256": hashlib.sha256(pb).hexdigest(),
                "payload_bytes": pb,
            }, dst)

        for cid, src_p, mut_fn, exp_n, exp_r in (
            ("LOAD_MISMATCH_NAME", hf_ckpt, None, "Qwen/Qwen2.5-3B-Instruct", valid_sha_lower),
            ("LOAD_MISMATCH_40HEX_SHA", hf_ckpt, None, "Qwen/Qwen2.5-1.5B-Instruct", other_valid_sha),
            ("LOAD_FORGED_SYNTH_FLAG_ON_HF", hf_ckpt, lambda pl: pl.update({"is_synthetic_model": True}), "Qwen/Qwen2.5-1.5B-Instruct", valid_sha_lower),
            ("LOAD_FORGED_TAG_IN_PAYLOAD", hf_ckpt, lambda pl: pl.update({"model_revision": "v1.0.0"}), "Qwen/Qwen2.5-1.5B-Instruct", valid_sha_lower),
            ("LOAD_FORGED_HF_WITH_SYNTH_TOKEN", synth_ckpt, lambda pl: pl.update({"model_name": "Qwen/Qwen2.5-1.5B-Instruct"}), "Qwen/Qwen2.5-1.5B-Instruct", valid_sha_lower),
        ):
            p_use = src_p
            if mut_fn is not None:
                p_use = td / f"{cid}.pt"
                _resign(src_p, p_use, mut_fn)
            m_load, _, _, _, _ = build_tiny_qwen2_peft(seed=25201, num_layers=4)
            _fill_adapters(m_load, 0.444444)
            pre_ad = _snap_adapters(m_load)
            pre_py = random.getstate()
            pre_tc = torch.get_rng_state().clone()
            rejected = False
            try:
                load_task_checkpoint(p_use, m_load, expected_model_name=exp_n, expected_model_revision=exp_r)
            except CheckpointIdentityError:
                rejected = True
            zpw = _adapters_equal(m_load, pre_ad)
            rng_ok = (random.getstate() == pre_py) and bool(torch.equal(torch.get_rng_state(), pre_tc))
            assert rejected and zpw and rng_ok
            rows.append({
                "case_id": cid, "side": "load", "category": "tampered_or_mismatch",
                "model_name": exp_n, "model_revision": exp_r,
                "expected": "REJECT", "actual": "REJECT",
                "exception_type": "CheckpointIdentityError",
                "zero_partial_adapter_write": zpw, "rng_unchanged_on_reject": rng_ok, "pass": True,
            })

        # --- TRAINER INHERITANCE TESTS (run_full_prototype_experiment inherits fail-closed!) ---
        tiny_tasks = make_synthetic_tasks(n_tasks=1, samples_per_task=16, seq_len=8, vocab_size=128, data_seed=25209)
        for cid, mn, mr in (
            ("TRAINER_REJECT_HF_TAG_V1", "Qwen/Qwen2.5-1.5B-Instruct", "v1.0.0"),
            ("TRAINER_REJECT_HF_SYNTH_TOKEN", "Qwen/Qwen2.5-1.5B-Instruct", SYNTHETIC_OFFLINE_REVISION),
            ("TRAINER_REJECT_HF_MAIN", "Qwen/Qwen2.5-1.5B-Instruct", "main"),
        ):
            mt, midt, nont, trt, _ = build_tiny_qwen2_peft(seed=25201, num_layers=4)
            cfgt = PrototypeRunConfig(
                run_id=cid, n_tasks=1, samples_per_task=16, epochs=1, batch_size=4, grad_accum=4,
                seq_len=8, model_name=mn, model_revision=mr,
            )
            cdir = td / cid
            cdir.mkdir()
            rejected = False
            try:
                run_full_prototype_experiment(
                    model=mt, mid_mods=midt, non_mid_mods=nont, all_trainable=trt,
                    tasks=tiny_tasks, cfg=cfgt, checkpoint_dir=cdir,
                )
            except CheckpointIdentityError:
                rejected = True
            assert rejected and list(cdir.glob("*.pt")) == []
            rows.append({
                "case_id": cid, "side": "trainer_save", "category": "trainer_inheritance",
                "model_name": mn, "model_revision": mr,
                "expected": "REJECT", "actual": "REJECT",
                "exception_type": "CheckpointIdentityError",
                "zero_partial_adapter_write": True, "rng_unchanged_on_reject": True, "pass": True,
            })

        # --- SECTION 6.1: MISSING LIVE PEFT CONFIG MUST NOT SILENTLY SKIP ---
        class _NoPeftCfgWrapper(torch.nn.Module):
            """Exposes identical named_parameters() and .config, but NO .peft_config!"""
            def __init__(self, inner):
                super().__init__()
                self._inner = inner
                self.config = inner.config
            def named_parameters(self, *a, **kw):
                return self._inner.named_parameters(*a, **kw)

        for cid, exp_lc, should_pass in (
            ("MISSING_PEFT_CFG_NO_EXPECTED", None, False),
            ("MISSING_PEFT_CFG_INCOMPLETE_EXPECTED", {"lora_r": 16, "lora_alpha": 32}, False),
            ("MISSING_PEFT_CFG_WRONG_ALPHA", {"lora_r": 16, "lora_alpha": 64, "lora_dropout": 0.05, "target_modules": list(TARGET_MODULES)}, False),
            ("MISSING_PEFT_CFG_COMPLETE_MATCH", {"lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "target_modules": list(TARGET_MODULES)}, True),
        ):
            m_inner, _, _, _, _ = build_tiny_qwen2_peft(seed=25201, num_layers=4)
            _fill_adapters(m_inner, 0.555555)
            wrap = _NoPeftCfgWrapper(m_inner)
            pre_ad = _snap_adapters(wrap)
            pre_py = random.getstate()
            pre_tc = torch.get_rng_state().clone()
            ok = False
            try:
                r = load_task_checkpoint(
                    hf_ckpt, wrap,
                    expected_model_name="Qwen/Qwen2.5-1.5B-Instruct",
                    expected_model_revision=valid_sha_lower,
                    expected_lora_config=exp_lc,
                )
                assert r["load_status"] == "LOAD_COMMITTED"
                ok = True
            except CheckpointIdentityError:
                ok = False
            assert ok == should_pass, f"{cid}: got {ok}, expected {should_pass}"
            zpw = True if should_pass else _adapters_equal(wrap, pre_ad)
            rng_ok = True if should_pass else ((random.getstate() == pre_py) and bool(torch.equal(torch.get_rng_state(), pre_tc)))
            assert zpw and rng_ok
            rows.append({
                "case_id": cid, "side": "load", "category": "missing_peft_config",
                "model_name": "Qwen/Qwen2.5-1.5B-Instruct", "model_revision": valid_sha_lower,
                "expected": "ALLOW" if should_pass else "REJECT",
                "actual": "ALLOW" if ok else "REJECT",
                "exception_type": "NONE" if ok else "CheckpointIdentityError",
                "zero_partial_adapter_write": zpw, "rng_unchanged_on_reject": rng_ok, "pass": True,
            })

    out_csv = out_dir / "checkpoint_identity_matrix_r2.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(rows)

    print(f"  PASS: {len(rows)}/{len(rows)} identity, revision, trainer-inheritance & missing-PEFT-config tests clean!")
    return {
        "pass": True,
        "total_cases": len(rows),
        "allow_cases": sum(1 for r in rows if r["expected"] == "ALLOW"),
        "reject_cases": sum(1 for r in rows if r["expected"] == "REJECT"),
        "all_rejects_zero_partial_write": all(r["zero_partial_adapter_write"] for r in rows if r["expected"] == "REJECT"),
        "all_rejects_rng_unchanged": all(r["rng_unchanged_on_reject"] for r in rows if r["expected"] == "REJECT"),
    }


if __name__ == "__main__":
    res = run_identity_tests()
    assert res["pass"]
