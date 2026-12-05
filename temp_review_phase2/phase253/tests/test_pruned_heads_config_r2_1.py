#!/usr/bin/env python3
"""
Phase 2.5.1-R2.1 — Fix B: `pruned_heads` Canonical Config Integrity Validation.

Honesty note recorded explicitly in JSON output:
  In transformers 5.26.0, `Qwen2Config(pruned_heads=...)` and `LlamaConfig(pruned_heads=...)`
  store `pruned_heads` inside `config.to_dict()` when provided (omitted by default), while
  `Qwen2ForCausalLM.__init__` / `LlamaForCausalLM.__init__` do NOT physically prune projection
  matrices from `config.pruned_heads`. This test verifies config-level preservation & rejection
  through full `load_task_checkpoint()` (and canonicalizer dict-level tests) without claiming
  physical head pruning occurred in Qwen2/Llama attention weights.

Outputs: temp_review_phase2/phase251_r2_1/pruned_heads_config_validation_r2_1.json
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

import torch
import transformers
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

R21_DIR = Path(__file__).resolve().parent.parent
if str(R21_DIR) not in sys.path:
    sys.path.insert(0, str(R21_DIR))

from cpu_prototype import (
    CHECKPOINT_SCHEMA_VERSION,
    DOCUMENTED_KEY_BEHAVIORAL_CONFIG_FIELDS,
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
)
from cpu_prototype.model_adapter import TARGET_MODULES
from peft import LoraConfig, get_peft_model


def _wrap_qwen2(cfg: Qwen2Config, seed: int = 25215):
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


def _wrap_llama(cfg: LlamaConfig, seed: int = 25216):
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


def run_pruned_heads_tests(out_dir: Path = R21_DIR) -> Dict[str, Any]:
    print("\n=== [R2.1 SUITE 2 — FIX B] `pruned_heads` Canonical Config Integrity ===")
    assert "pruned_heads" not in NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS
    assert "pruned_heads" in DOCUMENTED_KEY_BEHAVIORAL_CONFIG_FIELDS

    base_kw = dict(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=64, tie_word_embeddings=False,
    )
    m_name = "synthetic/qwen2-4l-ph"
    m_rev = SYNTHETIC_OFFLINE_REVISION
    cases: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)

        # Build & save checkpoint with pruned_heads={0: [1], 2: [0, 3]}
        cfg_ph = Qwen2Config(**base_kw, pruned_heads={0: [1], 2: [0, 3]})
        canon_ph = canonicalize_model_config(cfg_ph.to_dict())
        assert "pruned_heads" in canon_ph and canon_ph["pruned_heads"] == {"0": [1], "2": [0, 3]}
        m_ph, mid_ph, _, _ = _wrap_qwen2(cfg_ph, seed=25215)
        base_shapes = _lora_shapes(m_ph)
        ref_adapters_ph = _snap_adapters(m_ph)
        ckpt_ph = td / "qwen2_ph.pt"
        save_task_checkpoint(
            ckpt_ph, model=m_ph,
            anchor_bank=FactoredAnchorBank([m["id"] for m in mid_ph], lora_r=16),
            subspace_bank=SubspaceBank(), metrics=_dummy_metrics(),
            run_id="ph_base", method="agso_b_reg_m5", seed=1, data_seed=1, completed_task_idx=0,
            model_name=m_name, model_revision=m_rev, hyperparams=_dummy_hp(),
        )

        # Build & save checkpoint with default (omitted pruned_heads) & empty dict {}
        cfg_def = Qwen2Config(**base_kw)
        assert "pruned_heads" not in cfg_def.to_dict()
        m_def, mid_def, _, _ = _wrap_qwen2(cfg_def, seed=25215)
        ckpt_def = td / "qwen2_def.pt"
        save_task_checkpoint(
            ckpt_def, model=m_def,
            anchor_bank=FactoredAnchorBank([m["id"] for m in mid_def], lora_r=16),
            subspace_bank=SubspaceBank(), metrics=_dummy_metrics(),
            run_id="ph_def", method="agso_b_reg_m5", seed=1, data_seed=1, completed_task_idx=0,
            model_name=m_name, model_revision=m_rev, hyperparams=_dummy_hp(),
        )

        cfg_empty = Qwen2Config(**base_kw, pruned_heads={})
        m_empty, mid_empty, _, _ = _wrap_qwen2(cfg_empty, seed=25215)
        ckpt_empty = td / "qwen2_empty.pt"
        save_task_checkpoint(
            ckpt_empty, model=m_empty,
            anchor_bank=FactoredAnchorBank([m["id"] for m in mid_empty], lora_r=16),
            subspace_bank=SubspaceBank(), metrics=_dummy_metrics(),
            run_id="ph_empty", method="agso_b_reg_m5", seed=1, data_seed=1, completed_task_idx=0,
            model_name=m_name, model_revision=m_rev, hyperparams=_dummy_hp(),
        )

        # POS 1: identical non-empty pruned_heads={0: [1], 2: [0, 3]}
        mt, _, _, _ = _wrap_qwen2(Qwen2Config(**base_kw, pruned_heads={0: [1], 2: [0, 3]}), seed=25215)
        with torch.no_grad():
            for p in mt.parameters():
                if p.requires_grad:
                    p.fill_(0.111)
        r_ok = load_task_checkpoint(ckpt_ph, mt, expected_model_name=m_name, expected_model_revision=m_rev)
        assert r_ok["load_status"] == "LOAD_COMMITTED" and _adapters_equal(mt, ref_adapters_ph)
        cases["PH_POS_01_identical_nonempty_pruned_heads"] = {
            "expected": "ALLOW", "actual": "ALLOW", "pruned_heads": {"0": [1], "2": [0, 3]}, "pass": True,
        }
        print("  [PH_POS_01_identical_nonempty_pruned_heads] ALLOW -> PASS")

        # POS 2: both default omitted
        mt2, _, _, _ = _wrap_qwen2(Qwen2Config(**base_kw), seed=25215)
        assert load_task_checkpoint(ckpt_def, mt2, expected_model_name=m_name, expected_model_revision=m_rev)["load_status"] == "LOAD_COMMITTED"
        cases["PH_POS_02_identical_default_omitted"] = {"expected": "ALLOW", "actual": "ALLOW", "pass": True}

        # POS 3: both explicit empty dict {}
        mt3, _, _, _ = _wrap_qwen2(Qwen2Config(**base_kw, pruned_heads={}), seed=25215)
        assert load_task_checkpoint(ckpt_empty, mt3, expected_model_name=m_name, expected_model_revision=m_rev)["load_status"] == "LOAD_COMMITTED"
        cases["PH_POS_03_identical_empty_dict"] = {"expected": "ALLOW", "actual": "ALLOW", "pass": True}
        print("  [PH_POS_02 & PH_POS_03 default/empty identical] ALLOW -> PASS")

        def _check_reject(cid: str, ckpt_p: Path, target_model: torch.nn.Module, model_n: str, ckpt_canon: Dict[str, Any]):
            assert _lora_shapes(target_model) == base_shapes if model_n == m_name else True
            diffs = diff_canonical_configs(ckpt_canon, canonicalize_model_config(target_model.config.to_dict()))
            assert list(diffs.keys()) == ["pruned_heads"], f"{cid}: expected diff ['pruned_heads'], got {list(diffs.keys())}"
            with torch.no_grad():
                for p in target_model.parameters():
                    if p.requires_grad:
                        p.fill_(0.7373737)
            random.seed(91000 + len(cases))
            torch.manual_seed(91000 + len(cases))
            pre_ad = _snap_adapters(target_model)
            pre_py = random.getstate()
            pre_tc = torch.get_rng_state().clone()
            rej = False
            err_msg = ""
            try:
                load_task_checkpoint(ckpt_p, target_model, expected_model_name=model_n, expected_model_revision=m_rev)
            except CheckpointIdentityError as exc:
                rej = True
                err_msg = str(exc)
            ad_ok = _adapters_equal(target_model, pre_ad)
            py_ok = (random.getstate() == pre_py)
            tc_ok = bool(torch.equal(torch.get_rng_state(), pre_tc))
            assert rej and ad_ok and py_ok and tc_ok
            cases[cid] = {
                "expected": "REJECT(CheckpointIdentityError)",
                "actual": "REJECT(CheckpointIdentityError)",
                "lora_rank_names_shapes_identical": True,
                "diff_keys": list(diffs.keys()),
                "zero_partial_adapter_write": ad_ok,
                "python_rng_unchanged": py_ok,
                "torch_cpu_rng_unchanged": tc_ok,
                "error_excerpt": err_msg[:180],
                "pass": True,
            }
            print(f"  [{cid}] REJECT (diff=['pruned_heads'], same LoRA shapes=True) | ad/py/tc unchanged -> PASS")

        # NEG 1: ckpt has {0:[1], 2:[0,3]}, live omits pruned_heads
        _check_reject("PH_NEG_01_present_vs_default_omitted", ckpt_ph, _wrap_qwen2(Qwen2Config(**base_kw))[0], m_name, canon_ph)
        # NEG 2: different head index in same layer
        _check_reject("PH_NEG_02_different_head_index", ckpt_ph, _wrap_qwen2(Qwen2Config(**base_kw, pruned_heads={0: [2], 2: [0, 3]}))[0], m_name, canon_ph)
        # NEG 3: different layer index
        _check_reject("PH_NEG_03_different_layer_index", ckpt_ph, _wrap_qwen2(Qwen2Config(**base_kw, pruned_heads={1: [1], 2: [0, 3]}))[0], m_name, canon_ph)
        # NEG 4: different head count
        _check_reject("PH_NEG_04_different_head_count", ckpt_ph, _wrap_qwen2(Qwen2Config(**base_kw, pruned_heads={0: [1, 2], 2: [0, 3]}))[0], m_name, canon_ph)
        # NEG 5: non-empty vs explicit empty dict {}
        _check_reject("PH_NEG_05_nonempty_vs_empty_dict", ckpt_ph, _wrap_qwen2(Qwen2Config(**base_kw, pruned_heads={}))[0], m_name, canon_ph)

        # NEG 6: valid re-signed SHA-256 payload altering ONLY pruned_heads
        p_tamper = td / "tamper_ph.pt"
        def _mut_ph(pl):
            pl["model_config"]["pruned_heads"] = {0: [3], 2: [0, 3]}
            pl["canonical_model_config"] = canonicalize_model_config(pl["model_config"])
        _resign(ckpt_ph, p_tamper, _mut_ph)
        mt_t, _, _, _ = _wrap_qwen2(cfg_ph, seed=25215)
        with torch.no_grad():
            for p in mt_t.parameters():
                if p.requires_grad:
                    p.fill_(0.8181818)
        pre_ad, pre_py, pre_tc = _snap_adapters(mt_t), random.getstate(), torch.get_rng_state().clone()
        rej_t = False
        try:
            load_task_checkpoint(p_tamper, mt_t, expected_model_name=m_name, expected_model_revision=m_rev)
        except CheckpointIdentityError:
            rej_t = True
        assert rej_t and _adapters_equal(mt_t, pre_ad) and random.getstate() == pre_py and torch.equal(torch.get_rng_state(), pre_tc)
        cases["PH_NEG_06_resigned_tampered_pruned_heads"] = {
            "expected": "REJECT(CheckpointIdentityError)",
            "actual": "REJECT(CheckpointIdentityError)",
            "resigned_valid_sha256": True,
            "zero_partial_adapter_write": True,
            "python_rng_unchanged": True,
            "torch_cpu_rng_unchanged": True,
            "pass": True,
        }
        print("  [PH_NEG_06_resigned_tampered_pruned_heads] REJECT | ad/py/tc unchanged -> PASS")

        # NEG 7: Llama architecture pruned_heads mismatch
        l_kw = dict(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4,
            max_position_embeddings=64, tie_word_embeddings=False,
        )
        l_cfg_ph = LlamaConfig(**l_kw, pruned_heads={0: [1]})
        ml_ph, midl_ph, _, _ = _wrap_llama(l_cfg_ph, seed=25216)
        ckpt_l = td / "llama_ph.pt"
        save_task_checkpoint(
            ckpt_l, model=ml_ph,
            anchor_bank=FactoredAnchorBank([m["id"] for m in midl_ph], lora_r=16),
            subspace_bank=SubspaceBank(), metrics=_dummy_metrics(),
            run_id="l_ph", method="agso_b_reg_m5", seed=1, data_seed=1, completed_task_idx=0,
            model_name="synthetic/llama-4l-ph", model_revision=m_rev, hyperparams=_dummy_hp(),
        )
        ml_def, _, _, _ = _wrap_llama(LlamaConfig(**l_kw), seed=25216)
        assert _lora_shapes(ml_def) == _lora_shapes(ml_ph)
        _check_reject(
            "PH_NEG_07_llama_pruned_heads_mismatch", ckpt_l, ml_def,
            "synthetic/llama-4l-ph", canonicalize_model_config(l_cfg_ph.to_dict()),
        )

    # Direct canonicalizer dict-level checks (order sensitivity, int vs float head index, empty vs omitted)
    c_ord1 = canonicalize_model_config({"model_type": "qwen2", "pruned_heads": {0: [1, 2]}})
    c_ord2 = canonicalize_model_config({"model_type": "qwen2", "pruned_heads": {0: [2, 1]}})
    c_flt = canonicalize_model_config({"model_type": "qwen2", "pruned_heads": {0: [1.0, 2.0]}})
    c_emp = canonicalize_model_config({"model_type": "qwen2", "pruned_heads": {}})
    c_omit = canonicalize_model_config({"model_type": "qwen2"})
    assert list(diff_canonical_configs(c_ord1, c_ord2).keys()) == ["pruned_heads"]
    assert list(diff_canonical_configs(c_ord1, c_flt).keys()) == ["pruned_heads"]
    assert list(diff_canonical_configs(c_emp, c_omit).keys()) == ["pruned_heads"]
    cases["PH_DICT_08_canonicalizer_order_type_presence"] = {
        "order_diff_detected": True,
        "int_vs_float_head_index_detected": True,
        "empty_dict_vs_omitted_detected": True,
        "pass": True,
    }
    print("  [PH_DICT_08_canonicalizer_order_type_presence] PASS")

    payload = {
        "pass": True,
        "transformers_version": transformers.__version__,
        "pruned_heads_in_exclude_keys": ("pruned_heads" in NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS),
        "excluded_non_behavioral_key_count": len(NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS),
        "pruned_heads_in_documented_behavioral_fields": ("pruned_heads" in DOCUMENTED_KEY_BEHAVIORAL_CONFIG_FIELDS),
        "physical_pruning_honesty_note": (
            "In transformers 5.26.0, Qwen2Config(pruned_heads=...) and LlamaConfig(pruned_heads=...) "
            "persist `pruned_heads` into config.to_dict() (omitted by default), but Qwen2ForCausalLM and "
            "LlamaForCausalLM do NOT physically shrink attention projection tensors at __init__. "
            "Accordingly, these tests strictly validate config-level preservation & pre-write rejection "
            "through live PEFT load_task_checkpoint() calls without claiming physical head pruning."
        ),
        "total_cases": len(cases),
        "all_negative_cases_zero_partial_write_and_rng_unchanged": all(
            v["zero_partial_adapter_write"] and v["python_rng_unchanged"] and v["torch_cpu_rng_unchanged"]
            for k, v in cases.items() if k.startswith("PH_NEG_")
        ),
        "cases": cases,
    }
    (out_dir / "pruned_heads_config_validation_r2_1.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"  PASS: {len(cases)}/{len(cases)} pruned_heads config integrity tests clean!")
    return {"pass": True, "total_cases": len(cases)}


if __name__ == "__main__":
    res = run_pruned_heads_tests()
    assert res["pass"]
