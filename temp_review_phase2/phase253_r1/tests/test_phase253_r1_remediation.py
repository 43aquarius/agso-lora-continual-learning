#!/usr/bin/env python3
"""
Phase 2.5.3-R1 — Targeted Independent Review Remediation Test Suites (K, L, M).

STRICT HONESTY BOUNDARY:
  All tests run strictly on local CPU (ZERO GPU, ZERO CUDA kernel execution, ZERO real model weight downloads).
  - CPU FP16 tests verify tensor dtype / requires_grad / pairing invariants ONLY — NOT real CUDA forward execution.
  - FakeCudaAdapter & monkeypatch tests verify Python-level control flow, exception chaining, and API call counts ONLY
    — NOT real NVIDIA GPU driver behavior or real cuRAND hardware state.

Suites:
  - K: P0 Scheme A frozen FP16 base + trainable FP32 LoRA A/B enforcement (`prepare_model_for_scheme_a`, `validate_scheme_a_model`, `summarize_model_dtypes`, `run_single_task` gate)
  - L: P1 Checkpoint rollback immediate termination on sticky CUDA errors (`illegal memory access`, `device-side assert`, `unspecified launch failure`) vs ordinary rollback errors
  - M: P2 `eval_synthetic_nll` exception-safe `model.training` mode restoration across all exit & error paths
"""

import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Dict, List

import torch

R1_DIR = Path(__file__).resolve().parent.parent
if str(R1_DIR) not in sys.path:
    sys.path.insert(0, str(R1_DIR))

from cpu_prototype import (
    SYNTHETIC_OFFLINE_REVISION,
    FactoredAnchorBank,
    FatalCheckpointLoadError,
    M5TransactionalStepManager,
    PrototypeRunConfig,
    SchemeAPrecisionError,
    SubspaceBank,
    build_tiny_llama_peft,
    build_tiny_qwen2_peft,
    eval_synthetic_nll,
    load_task_checkpoint,
    make_synthetic_tasks,
    prepare_model_for_scheme_a,
    run_single_task,
    save_task_checkpoint,
    summarize_model_dtypes,
    validate_scheme_a_model,
)
from cpu_prototype.model_adapter import TARGET_MODULES
from tests.test_phase253_cuda_remediation import FakeCudaAdapter, _dummy_hp, _dummy_metrics


def _build_small_qwen(seed: int = 1001, num_layers: int = 4, enforce_fp16: bool = False):
    return build_tiny_qwen2_peft(
        seed=seed, num_layers=num_layers, hidden_size=32, intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=64, lora_r=4,
        enforce_scheme_a_fp16_base=enforce_fp16,
    )


def _build_small_llama(seed: int = 1002, num_layers: int = 4, enforce_fp16: bool = False):
    return build_tiny_llama_peft(
        seed=seed, num_layers=num_layers, hidden_size=32, intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=4, vocab_size=64, lora_r=4,
        enforce_scheme_a_fp16_base=enforce_fp16,
    )


# ==============================================================================
# SUITE K: P0 — Scheme A Frozen Base FP16 + Trainable LoRA FP32 Enforcement
# ==============================================================================
def run_suite_k_scheme_a_fp16_base() -> Dict[str, Any]:
    print("\n=== [P253-R1 SUITE K] P0 Scheme A Frozen Base FP16 Enforcement ===")
    cases: Dict[str, Any] = {}

    # K1: Convert original FP32 Qwen2 & Llama bases to FP16 while keeping LoRA A/B FP32
    for tag, builder in (("qwen2_4l", _build_small_qwen), ("llama_4l", _build_small_llama)):
        m, mid, non, tr, _ = builder(enforce_fp16=False)
        pre_sum = summarize_model_dtypes(m)
        assert set(pre_sum["base_dtypes"].keys()) == {"torch.float32"}
        assert pre_sum["base_excess_over_fp16_mib"] > 0.0
        orig_numel = pre_sum["total_numel"]
        orig_tensors = pre_sum["total_tensors"]

        m, post_sum = prepare_model_for_scheme_a(m, device="cpu", expected_rank=4)
        assert post_sum["valid"] is True
        assert post_sum["fp16_base_verified"] is True
        assert post_sum["lora_fp32_verified"] is True
        assert post_sum["fp16_budget_assumption_satisfied"] is True
        assert set(post_sum["base_dtypes"].keys()) == {"torch.float16"}
        assert set(post_sum["lora_dtypes"].keys()) == {"torch.float32"}
        assert post_sum["unexpected_trainable_non_lora"] == 0
        assert post_sum["total_numel"] == orig_numel and post_sum["total_tensors"] == orig_tensors
        assert post_sum["base_excess_over_fp16_mib"] == 0.0
        for name, p in m.named_parameters():
            if ".lora_A." in name or ".lora_B." in name:
                assert p.dtype == torch.float32 and p.requires_grad is True
            else:
                assert p.dtype == torch.float16 and p.requires_grad is False
        cases[f"K1_prepare_fp32_to_fp16_{tag}"] = {
            "base_tensors": post_sum["base_tensors"],
            "lora_tensors": post_sum["lora_tensors"],
            "base_mib": post_sum["base_mib"],
            "lora_mib": post_sum["lora_mib"],
            "evidence_scope": "CPU_DTYPE_INVARIANT_ONLY_NOT_CUDA_FORWARD",
            "pass": True,
        }

    # K2: Full-depth 28L Qwen2 & 24L Llama builders with enforce_scheme_a_fp16_base=True
    mq28, _, _, _, repq = build_tiny_qwen2_peft(seed=1010, num_layers=28, enforce_scheme_a_fp16_base=True)
    ml24, _, _, _, repl = build_tiny_llama_peft(seed=1011, num_layers=24, enforce_scheme_a_fp16_base=True)
    sq = validate_scheme_a_model(mq28, expected_device="cpu", expected_rank=16)
    sl = validate_scheme_a_model(ml24, expected_device="cpu", expected_rank=16)
    assert sq["lora_pairs"] == 112 and sq["fp16_base_verified"] is True
    assert sl["lora_pairs"] == 96 and sl["fp16_base_verified"] is True
    cases["K2_full_depth_28l_qwen_and_24l_llama_builder_flag"] = {
        "qwen_pairs": sq["lora_pairs"], "llama_pairs": sl["lora_pairs"], "pass": True,
    }

    # Helper for negative validator cases
    def _expect_reject(cid: str, mut_fn, *, expected_device="cpu", require_fp16_base=True, substr=""):
        m, _, _, _, _ = _build_small_qwen(enforce_fp16=True)
        mut_fn(m)
        caught = None
        try:
            validate_scheme_a_model(m, expected_device=expected_device, require_fp16_base=require_fp16_base, expected_rank=4)
        except SchemeAPrecisionError as exc:
            caught = exc
        assert caught is not None, f"{cid}: expected SchemeAPrecisionError!"
        if substr:
            assert substr in str(caught), f"{cid}: expected {substr!r} in {caught!r}"
        cases[cid] = {"error_excerpt": str(caught)[:140], "pass": True}

    def _first_base(m):
        for n, p in m.named_parameters():
            if ".lora_A." not in n and ".lora_B." not in n:
                return n, p
        raise AssertionError("No base param")

    def _first_lora(m):
        for n, p in m.named_parameters():
            if ".lora_A." in n:
                return n, p
        raise AssertionError("No lora_A param")

    # K3: Single base param reverted to FP32 -> reject
    _expect_reject("K3_reject_single_base_fp32", lambda m: setattr(_first_base(m)[1], "data", _first_base(m)[1].data.float()), substr="base_not_fp16")
    # K4a/b: Single base param set to BF16 or FP64 -> reject even with require_fp16_base=False!
    _expect_reject("K4a_reject_base_bf16", lambda m: setattr(_first_base(m)[1], "data", _first_base(m)[1].data.to(torch.bfloat16)), require_fp16_base=False, substr="forbidden_base_dtype")
    _expect_reject("K4b_reject_base_fp64", lambda m: setattr(_first_base(m)[1], "data", _first_base(m)[1].data.double()), require_fp16_base=False, substr="forbidden_base_dtype")
    # K5a: Single LoRA param cast to FP16 -> reject
    _expect_reject("K5a_reject_single_lora_fp16", lambda m: setattr(_first_lora(m)[1], "data", _first_lora(m)[1].data.half()), substr="lora_wrong_dtype")
    # K5b: Accidental whole-model .half() casts LoRA to FP16 -> reject!
    _expect_reject("K5b_reject_whole_model_half", lambda m: m.half(), substr="lora_wrong_dtype")
    # K6: Single base param accidentally unfrozen -> reject
    _expect_reject("K6_reject_unfrozen_base", lambda m: _first_base(m)[1].requires_grad_(True), substr="unfrozen_base")
    # K7: Single LoRA param accidentally frozen -> reject
    _expect_reject("K7_reject_frozen_lora", lambda m: _first_lora(m)[1].requires_grad_(False), substr="frozen_lora")

    # K8: Mixed devices (cpu vs meta), expected_device mismatch, and forbid require_fp16_base=False on CUDA (MOCK!)
    def _mix_dev(m):
        emb = m.base_model.model.model.embed_tokens
        emb.weight = torch.nn.Parameter(emb.weight.detach().to("meta"), requires_grad=False)
    _expect_reject("K8a_reject_mixed_devices_mock_meta", _mix_dev, substr="Mixed parameter devices")
    _expect_reject("K8b_reject_expected_device_mismatch_mock", lambda m: None, expected_device="cuda:0", substr="Model device mismatch")
    # Simulated CUDA parameter check: expected_device="cuda:0" with require_fp16_base=False on a fake object
    m_fp16, _, _, _, _ = _build_small_qwen(enforce_fp16=True)
    forbid_hit = False
    try:
        # Use meta/fake device object check via actual device mismatch? Test direct guard with monkeypatched device attr
        class _FakeCudaParam:
            dtype = torch.float32
            requires_grad = False
            device = torch.device("cuda:0")
            shape = (4, 4)
            ndim = 2
            def numel(self): return 16
            def element_size(self): return 4
        class _FakeCudaModel:
            def named_parameters(self):
                return [("base.weight", _FakeCudaParam())]
        validate_scheme_a_model(_FakeCudaModel(), expected_device="cuda:0", require_fp16_base=False)
    except SchemeAPrecisionError as exc:
        forbid_hit = "FORBIDDEN on CUDA" in str(exc)
    assert forbid_hit
    cases["K8c_forbid_skip_fp16_on_cuda_mock"] = {"evidence_scope": "MOCK_NOT_REAL_CUDA", "pass": True}

    # K9: Device migration to `meta` re-validated post-migration without altering dtypes
    m_meta, _, _, _, _ = _build_small_qwen(enforce_fp16=False)
    m_meta, s_meta = prepare_model_for_scheme_a(m_meta, device="meta", expected_rank=4)
    assert s_meta["device"] == "meta" and s_meta["fp16_base_verified"] is True and s_meta["lora_fp32_verified"] is True
    cases["K9_post_migration_revalidation_meta_mock"] = {"device": s_meta["device"], "evidence_scope": "META_DEVICE_NOT_REAL_CUDA", "pass": True}

    # K10: Pre-training validator inside run_single_task() rejects FP32 base when enforce_fp16_base=True!
    m_tr, mid_tr, non_tr, tr_tr, _ = _build_small_qwen(enforce_fp16=False)
    ab = FactoredAnchorBank([x["id"] for x in mid_tr], lora_r=4)
    sb = SubspaceBank()
    tx = M5TransactionalStepManager(use_m5=True)
    tasks = make_synthetic_tasks(n_tasks=1, samples_per_task=4, seq_len=8, vocab_size=64, data_seed=1012)
    cfg_strict = PrototypeRunConfig(epochs=1, batch_size=2, grad_accum=1, lora_r=4, samples_per_task=4, enforce_fp16_base=True)
    tr_rejected = False
    try:
        run_single_task(
            model=m_tr, mid_mods=mid_tr, non_mid_mods=non_tr, all_trainable=tr_tr,
            anchor_bank=ab, subspace_bank=sb, prev_b_snapshots={}, task=tasks[0],
            t_idx=0, cfg=cfg_strict, tx_mgr=tx,
        )
    except SchemeAPrecisionError:
        tr_rejected = True
    assert tr_rejected and ab.num_tasks_stored() == 0
    cases["K10_run_single_task_rejects_fp32_base_when_enforced"] = {"pass": True}

    # K11: Memory budget FP32-vs-FP16 excess formula check (base_numel * 2 bytes exact)
    mib = 1024.0 ** 2
    q_extra = (1_543_714_304 * 2) / mib
    s_extra = (1_711_376_384 * 2) / mib
    assert abs(q_extra - 2944.4014) < 1e-3 and abs(s_extra - 3264.1914) < 1e-3
    cases["K11_fp32_base_excess_mib_formula_check"] = {
        "qwen25_15b_extra_mib_if_fp32": round(q_extra, 4),
        "smollm2_17b_extra_mib_if_fp32": round(s_extra, 4),
        "pass": True,
    }

    # K12: Incomplete LoRA pair & zero-LoRA model rejected
    class _OrphanModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.float16), requires_grad=False)
            self.register_parameter("layers_0_q_proj", None)
        def named_parameters(self, prefix="", recurse=True, remove_duplicate=True):
            yield "model.layers.0.self_attn.q_proj.weight", self.w
            yield "model.layers.0.self_attn.q_proj.lora_A.default.weight", torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.float32), requires_grad=True)
    class _NoLoraModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.float16), requires_grad=False)
    for cid, mod, sub in (("K12a_reject_orphan_lora", _OrphanModel(), "incomplete_lora_pair"),
                          ("K12b_reject_zero_lora", _NoLoraModel(), "no_lora_parameters_found")):
        hit = False
        try:
            validate_scheme_a_model(mod, expected_device="cpu", expected_targets=None)
        except SchemeAPrecisionError as exc:
            hit = sub in str(exc)
        assert hit
        cases[cid] = {"pass": True}

    print(f"  PASS: {len(cases)}/{len(cases)} Suite K cases passed!")
    return {"pass": True, "total_cases": len(cases), "cases": cases}


# ==============================================================================
# SUITE L: P1 — Checkpoint Sticky-Rollback Immediate Termination
# ==============================================================================
def run_suite_l_checkpoint_sticky_rollback() -> Dict[str, Any]:
    print("\n=== [P253-R1 SUITE L] P1 Checkpoint Rollback Sticky CUDA Error Immediate Abort (Mock) ===")
    cases: Dict[str, Any] = {}

    sticky_specs = (
        ("illegal_mem_access", "CUDA error: an illegal memory access was encountered"),
        ("device_side_assert", "CUDA error: device-side assert triggered"),
        ("launch_failure", "cudaErrorLaunchFailure: unspecified launch failure"),
    )

    with tempfile.TemporaryDirectory() as tmpd:
        ckp = Path(tmpd) / "sticky_rb.pt"
        m_src, mid_src, _, _, _ = _build_small_qwen(seed=1101, num_layers=4)
        ab = FactoredAnchorBank([x["id"] for x in mid_src], lora_r=4)
        sb = SubspaceBank()
        fa_save = FakeCudaAdapter(num_devices=1, state_len=16)
        save_task_checkpoint(
            ckp, model=m_src, anchor_bank=ab, subspace_bank=sb, metrics=_dummy_metrics(),
            run_id="sticky_rb_test", method="agso_b_reg_m5", seed=1, data_seed=2, completed_task_idx=0,
            model_name="synthetic/qwen2-4l", model_revision=SYNTHETIC_OFFLINE_REVISION,
            hyperparams=_dummy_hp(), cuda_adapter=fa_save,
        )

        # L1-L3: Real Tensor.copy_ monkeypatch double-fault tests at rb_idx=0 AND rb_idx=3 for all 3 sticky errors!
        for err_tag, err_msg in sticky_specs:
            for fail_at_rb_idx in (0, 3):
                mt, _, _, _, _ = _build_small_qwen(seed=1101, num_layers=4)
                with torch.no_grad():
                    for n, p in mt.named_parameters():
                        if p.requires_grad:
                            p.fill_(0.314159)
                fa = FakeCudaAdapter(num_devices=1, state_len=16)
                commit_fault_idx = 5  # commit succeeds for 0..5, then raises ordinary RuntimeError!
                commit_err = RuntimeError(f"ORDINARY_COMMIT_FAIL_{err_tag}")
                sticky_err = RuntimeError(err_msg)

                target_param_ids = {
                    id(p) for n, p in mt.named_parameters()
                    if p.requires_grad and (".lora_A." in n or ".lora_B." in n)
                }
                assert len(target_param_ids) == 32  # 4 layers x 4 targets x 2 (A,B)

                state = {
                    "commit_copies": 0,
                    "rollback_copies": 0,
                    "sticky_fired": False,
                    "copies_after_sticky": 0,
                    "cpu_calls_after_sticky": 0,
                    "fa_calls_at_sticky": -1,
                }
                orig_copy = torch.Tensor.copy_
                orig_cpu = torch.Tensor.cpu

                def _spy_copy(self, src, *a, **kw):
                    if id(self) in target_param_ids:
                        if state["sticky_fired"]:
                            state["copies_after_sticky"] += 1
                        elif state["commit_copies"] <= commit_fault_idx:
                            state["commit_copies"] += 1
                        else:
                            cur_rb = state["rollback_copies"]
                            state["rollback_copies"] += 1
                            if cur_rb == fail_at_rb_idx:
                                state["sticky_fired"] = True
                                state["fa_calls_at_sticky"] = len(fa.calls)
                                raise sticky_err
                    return orig_copy(self, src, *a, **kw)

                def _spy_cpu(self, *a, **kw):
                    if state["sticky_fired"]:
                        state["cpu_calls_after_sticky"] += 1
                    return orig_cpu(self, *a, **kw)

                torch.Tensor.copy_ = _spy_copy
                torch.Tensor.cpu = _spy_cpu
                caught = None
                try:
                    load_task_checkpoint(
                        ckp, mt, expected_model_name="synthetic/qwen2-4l",
                        expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
                        cuda_adapter=fa,
                        _inject_adapter_copy_fault=(commit_fault_idx, commit_err),
                    )
                except FatalCheckpointLoadError as exc:
                    caught = exc
                finally:
                    torch.Tensor.copy_ = orig_copy
                    torch.Tensor.cpu = orig_cpu

                assert caught is not None and caught.status == "FATAL_CHECKPOINT_LOAD"
                assert state["sticky_fired"] is True
                assert state["rollback_copies"] == fail_at_rb_idx + 1, (
                    f"Expected rollback to stop at {fail_at_rb_idx + 1}, got {state['rollback_copies']}"
                )
                assert state["copies_after_sticky"] == 0, "Continued adapter copy_ after sticky error!"
                assert state["cpu_calls_after_sticky"] == 0, "Called .cpu() readback after sticky error!"
                assert len(fa.calls) == state["fa_calls_at_sticky"], (
                    f"Additional CUDA adapter calls after sticky error: {fa.calls[state['fa_calls_at_sticky']:]}"
                )
                assert "set_rng_state_all" not in fa.calls
                assert "empty_cache" not in fa.calls
                assert caught.details["cuda_context_poisoned"] is True
                assert caught.details["cuda_rollback_aborted_immediately"] is True
                assert caught.details["adapters_attempted_before_abort"] == fail_at_rb_idx + 1
                # Verify BOTH exceptions preserved in chain and details!
                assert caught.__cause__ is sticky_err
                assert caught.__cause__.__context__ is commit_err
                assert caught.original_commit_exception is commit_err
                assert caught.rollback_sticky_exception is sticky_err
                assert err_msg in caught.details["rollback_sticky_error"]
                assert f"ORDINARY_COMMIT_FAIL_{err_tag}" in caught.details["original_error"]

                cases[f"L_{err_tag}_at_rb_idx_{fail_at_rb_idx}"] = {
                    "adapters_attempted": state["rollback_copies"],
                    "total_adapters": len(target_param_ids),
                    "copies_after_sticky": 0,
                    "cpu_calls_after_sticky": 0,
                    "fa_calls_after_sticky": 0,
                    "evidence_scope": "MOCK_FAKE_CUDA_AND_MONKEYPATCH_ONLY",
                    "pass": True,
                }

        # L4: Built-in _inject_rollback_adapter_fault hook test
        mt4, _, _, _, _ = _build_small_qwen(seed=1101, num_layers=4)
        fa4 = FakeCudaAdapter(num_devices=1, state_len=16)
        c4 = None
        try:
            load_task_checkpoint(
                ckp, mt4, expected_model_name="synthetic/qwen2-4l",
                expected_model_revision=SYNTHETIC_OFFLINE_REVISION, cuda_adapter=fa4,
                _inject_adapter_copy_fault=(2, RuntimeError("COMMIT_BOOM")),
                _inject_rollback_adapter_fault=(1, RuntimeError("CUDA error: device-side assert triggered")),
            )
        except FatalCheckpointLoadError as exc:
            c4 = exc
        assert c4 is not None and c4.details["adapters_attempted_before_abort"] == 2
        assert "set_rng_state_all" not in fa4.calls
        cases["L4_hook_inject_rollback_adapter_sticky"] = {"attempted": 2, "pass": True}

        # L5: Sticky CUDA error during outer rollback fault & during CUDA RNG rollback
        mt5, _, _, _, _ = _build_small_qwen(seed=1101, num_layers=4)
        fa5 = FakeCudaAdapter(num_devices=1, state_len=16, fail_set_rng_exc=RuntimeError("CUDA error: an illegal memory access was encountered"))
        orig_cpu = torch.Tensor.cpu
        cpu_after = {"on": False, "n": 0}
        orig_set = fa5.set_rng_state_all
        def _wrap_set(states):
            cpu_after["on"] = True
            return orig_set(states)
        def _wrap_cpu(self, *a, **kw):
            if cpu_after["on"]:
                cpu_after["n"] += 1
            return orig_cpu(self, *a, **kw)
        fa5.set_rng_state_all = _wrap_set
        torch.Tensor.cpu = _wrap_cpu
        c5 = None
        try:
            load_task_checkpoint(
                ckp, mt5, expected_model_name="synthetic/qwen2-4l",
                expected_model_revision=SYNTHETIC_OFFLINE_REVISION, cuda_adapter=fa5,
                _inject_adapter_copy_fault=(1, RuntimeError("COMMIT_ORDINARY")),
            )
        except FatalCheckpointLoadError as exc:
            c5 = exc
        finally:
            torch.Tensor.cpu = orig_cpu
        assert c5 is not None and c5.details["stage"] == "cuda_rng_rollback" and cpu_after["n"] == 0
        # Ensure get_rng_state_all was NOT called after failing set_rng_state_all
        last_set_idx = len(fa5.calls) - 1 - fa5.calls[::-1].index("set_rng_state_all")
        assert fa5.calls[last_set_idx + 1 :] == []
        cases["L5_sticky_during_cuda_rng_rollback_stops_readback"] = {"pass": True}

        # L6: Ordinary (non-sticky) rollback OSError -> continues attempting remaining adapters, still raises FATAL_CHECKPOINT_LOAD!
        mt6, _, _, _, _ = _build_small_qwen(seed=1101, num_layers=4)
        fa6 = FakeCudaAdapter(num_devices=1, state_len=16)
        c6 = None
        try:
            load_task_checkpoint(
                ckp, mt6, expected_model_name="synthetic/qwen2-4l",
                expected_model_revision=SYNTHETIC_OFFLINE_REVISION, cuda_adapter=fa6,
                _inject_adapter_copy_fault=(2, RuntimeError("COMMIT_ORDINARY")),
                _inject_rollback_adapter_fault=(2, OSError("NON_STICKY_RB_ERR")),
            )
        except FatalCheckpointLoadError as exc:
            c6 = exc
        assert c6 is not None and c6.status == "FATAL_CHECKPOINT_LOAD"
        assert c6.details["cuda_context_poisoned"] is False
        assert len(c6.details["failed_adapters"]) == 1
        assert len(c6.details["rollback_errors"]) == 1
        assert "set_rng_state_all" in fa6.calls  # healthy context -> RNG rollback attempted!
        cases["L6_ordinary_rollback_error_best_effort_then_fatal"] = {
            "failed_adapters": c6.details["failed_adapters"], "pass": True,
        }

    print(f"  PASS: {len(cases)}/{len(cases)} Suite L cases passed!")
    return {"pass": True, "total_cases": len(cases), "cases": cases}


# ==============================================================================
# SUITE M: P2 — eval_synthetic_nll Exception-Safe Mode Restoration
# ==============================================================================
def run_suite_m_eval_mode_safety() -> Dict[str, Any]:
    print("\n=== [P253-R1 SUITE M] P2 eval_synthetic_nll Exception-Safe Mode Restoration ===")
    cases: Dict[str, Any] = {}

    valid_samples = [torch.randint(0, 64, (8,)) for _ in range(2)]
    all_masked = [{"input_ids": torch.tensor([1, 2, 3, 4]), "labels": torch.tensor([-100, -100, -100, -100])}]

    for init_train in (True, False):
        tag_m = "train" if init_train else "eval"

        # M1: Normal eval
        m, _, _, _, _ = _build_small_qwen(seed=1201, num_layers=2)
        m.train(init_train)
        v = eval_synthetic_nll(m, valid_samples)
        assert isinstance(v, float) and m.training is init_train
        cases[f"M1_normal_{tag_m}"] = {"pass": True}

        # M2: Batch preparation exceptions (empty list & unsupported element type)
        for bad_tag, bad_inp, exp_exc in (
            ("empty_batch", [], ValueError),
            ("bad_sample_type", [12345], TypeError),
        ):
            m.train(init_train)
            hit = False
            try:
                eval_synthetic_nll(m, bad_inp)
            except exp_exc:
                hit = True
            assert hit and m.training is init_train, f"{bad_tag}/{tag_m}: model.training={m.training} != {init_train}"
            cases[f"M2_{bad_tag}_{tag_m}"] = {"pass": True}

        # M3: All labels masked (-100)
        m.train(init_train)
        hit_mask = False
        try:
            eval_synthetic_nll(m, all_masked)
        except ValueError as exc:
            hit_mask = "ALL_LABELS_MASKED" in str(exc)
        assert hit_mask and m.training is init_train
        cases[f"M3_all_masked_{tag_m}"] = {"pass": True}

        # M4: Model forward exception
        class _BoomModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.zeros(2, 2))
            def forward(self, **kw):
                assert self.training is False  # was put into eval mode during forward!
                raise RuntimeError("FORWARD_BOOM")
        mb = _BoomModel()
        mb.train(init_train)
        hit_fwd = False
        try:
            eval_synthetic_nll(mb, valid_samples)
        except RuntimeError:
            hit_fwd = True
        assert hit_fwd and mb.training is init_train
        cases[f"M4_forward_exception_{tag_m}"] = {"pass": True}

        # M5: Non-finite loss (NaN & Inf)
        for nf_tag, nf_val in (("nan", float("nan")), ("inf", float("inf"))):
            class _NonFiniteModel(torch.nn.Module):
                def __init__(self, val):
                    super().__init__()
                    self.w = torch.nn.Parameter(torch.zeros(2, 2))
                    self._val = val
                def forward(self, **kw):
                    return types.SimpleNamespace(loss=torch.tensor(self._val, dtype=torch.float32))
            mnf = _NonFiniteModel(nf_val)
            mnf.train(init_train)
            hit_nf = False
            try:
                eval_synthetic_nll(mnf, valid_samples)
            except ValueError as exc:
                hit_nf = "Non-finite eval NLL" in str(exc)
            assert hit_nf and mnf.training is init_train
            cases[f"M5_nonfinite_{nf_tag}_{tag_m}"] = {"pass": True}

        # M6: Parameterless model (get_model_device fails BEFORE prepare_batch_inputs!)
        me = torch.nn.Module()
        me.train(init_train)
        hit_empty = False
        try:
            eval_synthetic_nll(me, valid_samples)
        except ValueError:
            hit_empty = True
        assert hit_empty and me.training is init_train
        cases[f"M6_empty_model_device_error_{tag_m}"] = {"pass": True}

    print(f"  PASS: {len(cases)}/{len(cases)} Suite M cases passed!")
    return {"pass": True, "total_cases": len(cases), "cases": cases}


if __name__ == "__main__":
    rk = run_suite_k_scheme_a_fp16_base()
    rl = run_suite_l_checkpoint_sticky_rollback()
    rm = run_suite_m_eval_mode_safety()
    assert rk["pass"] and rl["pass"] and rm["pass"]
    print(f"\nALL PHASE 2.5.3-R1 SUITES (K/L/M) PASSED ({rk['total_cases'] + rl['total_cases'] + rm['total_cases']} cases)!")
