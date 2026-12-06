#!/usr/bin/env python3
"""
Phase 2.5.1-R2 — Suite 3: Complete Typed Canonical Model Config Integrity Tests.

Verifies live transformers Qwen2Config & LlamaConfig canonicalization:
  - Preserves ALL behavioral fields incl. `attention_dropout` and `layer_types`.
  - Excludes ONLY explicit non-behavioral runtime/env metadata (`transformers_version`,
    `_name_or_path`, `use_cache`, `return_dict`, `output_attentions`, `output_hidden_states`, etc.).
  - Preserves strict Python type distinctions (`bool != int != float`, NO `str()` flattening).
  - Rejects `attention_dropout`, `layer_types`, `rope_theta`, `num_key_value_heads`, and
    `hidden_act` mismatches BEFORE any adapter write, even when LoRA rank, module names,
    and ALL A/B parameter shapes are 100% IDENTICAL!

Outputs: temp_review_phase2/phase251_r2/model_config_integrity_r2.json
"""

import hashlib
import io
import json
import random
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

import torch
import transformers
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

R2_DIR = Path(__file__).resolve().parent.parent
if str(R2_DIR) not in sys.path:
    sys.path.insert(0, str(R2_DIR))

from cpu_prototype import (
    CHECKPOINT_SCHEMA_VERSION,
    NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS,
    SYNTHETIC_OFFLINE_REVISION,
    CheckpointIdentityError,
    FactoredAnchorBank,
    SubspaceBank,
    canonicalize_model_config,
    diff_canonical_configs,
    discover_and_validate_peft_lora_pairs,
    load_task_checkpoint,
    save_task_checkpoint,
    strict_typed_equal,
)
from cpu_prototype.model_adapter import TARGET_MODULES
from peft import LoraConfig, get_peft_model


def _wrap_qwen2(cfg: Qwen2Config, seed: int = 25220):
    torch.manual_seed(seed)
    base = Qwen2ForCausalLM(cfg).float()
    lc = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=list(TARGET_MODULES), bias="none", task_type="CAUSAL_LM",
    )
    m = get_peft_model(base, lc)
    for p in m.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    mid, non, rep = discover_and_validate_peft_lora_pairs(m, expected_rank=16)
    return m, mid, non, rep


def _wrap_llama(cfg: LlamaConfig, seed: int = 25221):
    torch.manual_seed(seed)
    base = LlamaForCausalLM(cfg).float()
    lc = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=list(TARGET_MODULES), bias="none", task_type="CAUSAL_LM",
    )
    m = get_peft_model(base, lc)
    for p in m.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    mid, non, rep = discover_and_validate_peft_lora_pairs(m, expected_rank=16)
    return m, mid, non, rep


def _lora_shapes(m: torch.nn.Module) -> Dict[str, tuple]:
    return {n: tuple(p.shape) for n, p in sorted(m.named_parameters()) if p.requires_grad}


def _snap_adapters(m: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in sorted(m.named_parameters()) if p.requires_grad}


def _adapters_equal(m: torch.nn.Module, ref: Dict[str, torch.Tensor]) -> bool:
    cur = _snap_adapters(m)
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


def run_config_integrity_tests(out_dir: Path = R2_DIR) -> Dict[str, Any]:
    print("\n=== [R2 SUITE 3] Canonical Model Config Integrity (attention_dropout, layer_types, etc.) ===")
    # 1. Verify strict type preservation (NO str() flattening!)
    assert strict_typed_equal(True, 1)[0] is False
    assert strict_typed_equal(False, 0)[0] is False
    assert strict_typed_equal(1, 1.0)[0] is False
    assert strict_typed_equal(0, 0.0)[0] is False
    assert strict_typed_equal(["a", "b"], ["b", "a"])[0] is False
    assert strict_typed_equal({"k": 1.0}, {"k": 1})[0] is False
    assert strict_typed_equal({"k": [1, True, 0.5, None]}, {"k": [1, True, 0.5, None]})[0] is True

    # Base Qwen2 config keeps sliding_window=16 so layer_types variant isolates layer_types ONLY!
    base_kw = dict(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=64, tie_word_embeddings=False,
        attention_dropout=0.0, sliding_window=16, use_sliding_window=False,
        layer_types=["full_attention", "full_attention", "full_attention", "full_attention"],
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
        hidden_act="silu",
    )
    base_cfg = Qwen2Config(**base_kw)
    canon_q = canonicalize_model_config(base_cfg.to_dict())
    assert "attention_dropout" in canon_q and "layer_types" in canon_q and "rope_parameters" in canon_q
    assert "transformers_version" not in canon_q and "_name_or_path" not in canon_q and "use_cache" not in canon_q

    cases: Dict[str, Any] = {}
    m_name = "synthetic/qwen2-4l-cfg"
    m_rev = SYNTHETIC_OFFLINE_REVISION

    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        mb, midb, _, _ = _wrap_qwen2(base_cfg, seed=25220)
        base_shapes = _lora_shapes(mb)
        base_adapters = _snap_adapters(mb)
        ckpt_base = td / "base_qwen2.pt"
        save_task_checkpoint(
            ckpt_base, model=mb,
            anchor_bank=FactoredAnchorBank([m["id"] for m in midb], lora_r=16),
            subspace_bank=SubspaceBank(), metrics=_dummy_metrics(),
            run_id="cfg_base", method="agso_b_reg_m5", seed=1, data_seed=1, completed_task_idx=0,
            model_name=m_name, model_revision=m_rev, hyperparams=_dummy_hp(),
        )

        # Positive 1: Exact matching config
        mp, _, _, _ = _wrap_qwen2(Qwen2Config(**base_kw), seed=25220)
        with torch.no_grad():
            for p in mp.parameters():
                if p.requires_grad:
                    p.fill_(0.222)
        rp = load_task_checkpoint(ckpt_base, mp, expected_model_name=m_name, expected_model_revision=m_rev)
        assert rp["load_status"] == "LOAD_COMMITTED" and _adapters_equal(mp, base_adapters)
        cases["POS_01_exact_match_qwen2"] = {"expected": "ALLOW", "actual": "ALLOW", "pass": True}
        print("  [POS_01_exact_match_qwen2] ALLOW -> PASS")

        # Positive 2: Same behavioral config, DIFFERENT non-behavioral runtime metadata
        meta_cfg = Qwen2Config(**base_kw, use_cache=False, output_attentions=True, output_hidden_states=True, return_dict=False)
        meta_cfg.transformers_version = "5.99.99-other"
        meta_cfg._name_or_path = "/some/different/local/cache/dir"
        mm, _, _, _ = _wrap_qwen2(meta_cfg, seed=25220)
        with torch.no_grad():
            for p in mm.parameters():
                if p.requires_grad:
                    p.fill_(0.222)
        rm = load_task_checkpoint(ckpt_base, mm, expected_model_name=m_name, expected_model_revision=m_rev)
        assert rm["load_status"] == "LOAD_COMMITTED" and _adapters_equal(mm, base_adapters)
        cases["POS_02_non_behavioral_metadata_ignored"] = {
            "expected": "ALLOW", "actual": "ALLOW",
            "varied_metadata": ["transformers_version", "_name_or_path", "use_cache", "output_attentions", "output_hidden_states", "return_dict"],
            "pass": True,
        }
        print("  [POS_02_non_behavioral_metadata_ignored] ALLOW -> PASS")

        # Negative 1-5: ALL FIVE required behavioral changes with 100% IDENTICAL LoRA shapes!
        variants = [
            ("NEG_01_attention_dropout", Qwen2Config(**{**base_kw, "attention_dropout": 0.1}), ["attention_dropout"]),
            ("NEG_02_layer_types", Qwen2Config(**{**base_kw, "layer_types": ["sliding_attention", "full_attention", "full_attention", "full_attention"]}), ["layer_types"]),
            ("NEG_03_rope_theta_in_rope_parameters", Qwen2Config(**{**base_kw, "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}}), ["rope_parameters"]),
            ("NEG_04_num_key_value_heads_same_vproj_shape", Qwen2Config(**{**base_kw, "num_attention_heads": 8, "num_key_value_heads": 4}), ["num_attention_heads", "num_key_value_heads"]),
            ("NEG_05_hidden_act", Qwen2Config(**{**base_kw, "hidden_act": "gelu"}), ["hidden_act"]),
        ]
        for cid, vcfg, exp_diff_keys in variants:
            mv, _, _, _ = _wrap_qwen2(vcfg, seed=25220)
            v_shapes = _lora_shapes(mv)
            assert v_shapes == base_shapes, f"{cid}: LoRA shapes differed!"
            diffs = diff_canonical_configs(canon_q, canonicalize_model_config(vcfg.to_dict()))
            assert set(diffs.keys()) == set(exp_diff_keys), f"{cid}: diff keys {list(diffs.keys())} != {exp_diff_keys}"
            with torch.no_grad():
                for p in mv.parameters():
                    if p.requires_grad:
                        p.fill_(0.888888)
            pre_ad = _snap_adapters(mv)
            pre_py, pre_tc = random.getstate(), torch.get_rng_state().clone()
            rejected = False
            err_msg = ""
            try:
                load_task_checkpoint(ckpt_base, mv, expected_model_name=m_name, expected_model_revision=m_rev)
            except CheckpointIdentityError as exc:
                rejected = True
                err_msg = str(exc)
            zpw = _adapters_equal(mv, pre_ad)
            rng_ok = (random.getstate() == pre_py) and bool(torch.equal(torch.get_rng_state(), pre_tc))
            assert rejected and zpw and rng_ok
            cases[cid] = {
                "expected": "REJECT(CheckpointIdentityError)",
                "actual": "REJECT(CheckpointIdentityError)",
                "lora_rank_names_shapes_identical": True,
                "diff_keys": sorted(diffs.keys()),
                "zero_partial_adapter_write": zpw,
                "rng_unchanged": rng_ok,
                "error_excerpt": err_msg[:180],
                "pass": True,
            }
            print(f"  [{cid}] REJECT (same LoRA shapes=True, diff={sorted(diffs.keys())}) | 0 partial write -> PASS")

        # Negative 6: Legacy top-level rope_theta difference (valid re-signed SHA-256!)
        p_rth = td / "legacy_rope_theta.pt"
        def _add_top_rope(pl):
            pl["model_config"]["rope_theta"] = 500000.0
            pl["canonical_model_config"] = canonicalize_model_config(pl["model_config"])
        _resign(ckpt_base, p_rth, _add_top_rope)
        mt, _, _, _ = _wrap_qwen2(base_cfg, seed=25220)
        with torch.no_grad():
            for p in mt.parameters():
                if p.requires_grad:
                    p.fill_(0.919191)
        pre_ad = _snap_adapters(mt)
        rej = False
        try:
            load_task_checkpoint(p_rth, mt, expected_model_name=m_name, expected_model_revision=m_rev)
        except CheckpointIdentityError:
            rej = True
        assert rej and _adapters_equal(mt, pre_ad)
        cases["NEG_06_top_level_rope_theta_mismatch"] = {
            "expected": "REJECT(CheckpointIdentityError)", "actual": "REJECT(CheckpointIdentityError)",
            "zero_partial_adapter_write": True, "pass": True,
        }
        print("  [NEG_06_top_level_rope_theta_mismatch] REJECT | 0 partial write -> PASS")

        # Negative 7 & 8: Strict Python type differences (int 0 vs float 0.0; int 0 vs bool False)
        for cid, key, bad_val in (
            ("NEG_07_type_int_vs_float_attention_dropout", "attention_dropout", 0),
            ("NEG_08_type_int_vs_bool_tie_word_embeddings", "tie_word_embeddings", 0),
        ):
            pt = td / f"{cid}.pt"
            def _mut_t(pl, k=key, bv=bad_val):
                pl["model_config"][k] = bv
                pl["canonical_model_config"] = canonicalize_model_config(pl["model_config"])
            _resign(ckpt_base, pt, _mut_t)
            mt, _, _, _ = _wrap_qwen2(base_cfg, seed=25220)
            with torch.no_grad():
                for p in mt.parameters():
                    if p.requires_grad:
                        p.fill_(0.929292)
            pre_ad = _snap_adapters(mt)
            rej = False
            try:
                load_task_checkpoint(pt, mt, expected_model_name=m_name, expected_model_revision=m_rev)
            except CheckpointIdentityError:
                rej = True
            assert rej and _adapters_equal(mt, pre_ad)
            cases[cid] = {
                "expected": "REJECT(CheckpointIdentityError)", "actual": "REJECT(CheckpointIdentityError)",
                "zero_partial_adapter_write": True, "pass": True,
            }
            print(f"  [{cid}] REJECT | 0 partial write -> PASS")

        # Llama positive & attention_dropout negative check
        l_kw = dict(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4,
            max_position_embeddings=64, tie_word_embeddings=False, attention_dropout=0.0,
        )
        l_cfg = LlamaConfig(**l_kw)
        canon_l = canonicalize_model_config(l_cfg.to_dict())
        ml, midl, _, _ = _wrap_llama(l_cfg, seed=25221)
        ckpt_l = td / "base_llama.pt"
        save_task_checkpoint(
            ckpt_l, model=ml,
            anchor_bank=FactoredAnchorBank([m["id"] for m in midl], lora_r=16),
            subspace_bank=SubspaceBank(), metrics=_dummy_metrics(),
            run_id="cfg_llama", method="agso_b_reg_m5", seed=1, data_seed=1, completed_task_idx=0,
            model_name="synthetic/llama-4l-cfg", model_revision=m_rev, hyperparams=_dummy_hp(),
        )
        ml_ok, _, _, _ = _wrap_llama(LlamaConfig(**l_kw), seed=25221)
        assert load_task_checkpoint(ckpt_l, ml_ok, expected_model_name="synthetic/llama-4l-cfg", expected_model_revision=m_rev)["load_status"] == "LOAD_COMMITTED"
        cases["POS_03_exact_match_llama"] = {"expected": "ALLOW", "actual": "ALLOW", "pass": True}

        ml_bad, _, _, _ = _wrap_llama(LlamaConfig(**{**l_kw, "attention_dropout": 0.2}), seed=25221)
        assert _lora_shapes(ml_bad) == _lora_shapes(ml)
        pre_l = _snap_adapters(ml_bad)
        rej_l = False
        try:
            load_task_checkpoint(ckpt_l, ml_bad, expected_model_name="synthetic/llama-4l-cfg", expected_model_revision=m_rev)
        except CheckpointIdentityError:
            rej_l = True
        assert rej_l and _adapters_equal(ml_bad, pre_l)
        cases["NEG_09_llama_attention_dropout"] = {
            "expected": "REJECT(CheckpointIdentityError)", "actual": "REJECT(CheckpointIdentityError)",
            "lora_rank_names_shapes_identical": True, "zero_partial_adapter_write": True, "pass": True,
        }
        print("  [POS_03 & NEG_09 Llama config checks] PASS")

    payload = {
        "pass": True,
        "transformers_version": transformers.__version__,
        "canonical_strategy": "full config.to_dict() minus explicit NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS with strict Python type equality",
        "excluded_non_behavioral_keys": sorted(NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS),
        "live_qwen2_canonical_keys": sorted(canon_q.keys()),
        "live_llama_canonical_keys": sorted(canon_l.keys()),
        "total_cases": len(cases),
        "strict_type_checks_passed": True,
        "cases": cases,
    }
    (out_dir / "model_config_integrity_r2.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"  PASS: {len(cases)}/{len(cases)} canonical model_config integrity tests clean!")
    return {"pass": True, "total_cases": len(cases)}


if __name__ == "__main__":
    res = run_config_integrity_tests()
    assert res["pass"]
