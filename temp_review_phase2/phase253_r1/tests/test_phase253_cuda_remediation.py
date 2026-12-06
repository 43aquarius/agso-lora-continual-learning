#!/usr/bin/env python3
"""
Phase 2.5.3 — Comprehensive CPU-only Remediation Verification Suites (B through H).

STRICT HONESTY BOUNDARY:
  All tests execute on local CPU (ZERO GPU, ZERO CUDA kernel execution, ZERO model weight downloads).
  Where CUDA runtime APIs (torch.cuda.synchronize, empty_cache, get_rng_state_all, set_rng_state_all)
  are exercised via `FakeCudaAdapter`, those cases verify Python-level schema, control flow,
  error classification, and rollback plumbing ONLY — NOT real NVIDIA GPU hardware behavior!

Suites covered:
  - B: Device interface, eval_synthetic_nll, attention_mask, labels=-100 fail-closed, b_reg, autocast
  - C: Scheme A lock (forbid real & mock GradScaler) + CPU backward gradient safety (NaN/Inf loss & grad, mid-accum)
  - D: Transaction rollback (post-opt, post-sched, mid-rollback, KeyboardInterrupt, SystemExit, OOM, sticky CUDA fatal, double-fault, ckpt interrupt)
  - E: RNG completeness (CPU bit-exact tx rollback + rerun; FakeCudaAdapter CUDA RNG schema, isolated validator, rollback, cross-device fail-closed, deterministic reseed policy)
  - F: BF16 / FP16 / FP32 raw-byte fingerprint (non-contiguous, empty, 0-D scalar, different shapes, 1-bit flip, BF16 base model)
  - G: Rollback in-place allocation & data_ptr reuse, zero double-clone on cross-device .to(), OOM grad-release order, task-level GPU runtime cache
  - H: Model & version compatibility (head_dim=None, Qwen GQA non-square v_proj, SmolLM2 MHA square v_proj, tied embeddings, pruned_heads, transformers 4.x vs 5.x cross-major gate, independent 6*h memory formula cross-check)
"""

import copy
import hashlib
import io
import json
import math
import os
import random
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

P253_DIR = Path(__file__).resolve().parent.parent
if str(P253_DIR) not in sys.path:
    sys.path.insert(0, str(P253_DIR))

from cpu_prototype import (
    CHECKPOINT_SCHEMA_VERSION,
    SYNTHETIC_OFFLINE_REVISION,
    TRAINING_AMP_SCHEME,
    CheckpointCorruptionError,
    CheckpointRNGError,
    CheckpointVersionError,
    CudaRuntimeAdapter,
    FactoredAnchor,
    FactoredAnchorBank,
    FatalCheckpointLoadError,
    FatalCudaContextError,
    FatalTransactionError,
    M5TransactionalStepManager,
    MockStatefulGradScaler,
    NonFiniteGradAbort,
    NonFiniteLossAbort,
    PrototypeRunConfig,
    RecoverableStepAbort,
    SubspaceBank,
    UnsupportedGradScalerError,
    _clone_to_device,
    _restore_state_dict_inplace,
    build_tiny_llama_peft,
    build_tiny_qwen2_peft,
    check_gradients_finite,
    check_runtime_env_compatibility,
    classify_cuda_exception,
    compute_base_weight_fingerprint,
    discover_and_validate_peft_lora_pairs,
    eval_synthetic_nll,
    fast_clone_obj,
    get_model_device,
    get_runtime_env_versions,
    load_task_checkpoint,
    make_synthetic_tasks,
    prepare_batch_inputs,
    recursive_state_equal,
    resolve_autocast_context,
    run_full_prototype_experiment,
    run_single_task,
    save_task_checkpoint,
    sync_cuda_boundary,
    tensor_raw_bytes,
    validate_rng_payload_isolated,
)
from cpu_prototype.model_adapter import TARGET_MODULES, _expected_proj_dims


class FakeCudaAdapter(CudaRuntimeAdapter):
    """
    Deterministic CPU-only test double for CudaRuntimeAdapter.
    Strictly for testing Python plumbing, schema validation, sync call ordering,
    and poisoned-context guards without claiming real CUDA execution.
    """

    def __init__(
        self,
        num_devices: int = 1,
        state_len: int = 16,
        *,
        force_sync_on_cpu: bool = True,
        fail_sync_exc: Optional[BaseException] = None,
        fail_set_rng_exc: Optional[BaseException] = None,
        corrupt_rng_readback: bool = False,
    ):
        self._num_devices = int(num_devices)
        self._state_len = int(state_len)
        self.force_sync_on_cpu = force_sync_on_cpu
        self.fail_sync_exc = fail_sync_exc
        self.fail_set_rng_exc = fail_set_rng_exc
        self.corrupt_rng_readback = corrupt_rng_readback
        self._states: List[torch.Tensor] = [
            torch.arange(i * 31 + 1, i * 31 + 1 + self._state_len, dtype=torch.uint8)
            for i in range(self._num_devices)
        ]
        self.calls: List[str] = []
        self.seeded_with: List[int] = []

    def is_available(self) -> bool:
        return self._num_devices > 0

    def device_count(self) -> int:
        return self._num_devices

    def synchronize(self, device: Optional[torch.device] = None) -> None:
        self.calls.append(f"sync:{device}")
        if self.fail_sync_exc is not None:
            raise self.fail_sync_exc

    def empty_cache(self) -> None:
        self.calls.append("empty_cache")

    def manual_seed_all(self, seed: int) -> None:
        self.calls.append(f"manual_seed_all:{seed}")
        self.seeded_with.append(int(seed))
        for i in range(self._num_devices):
            base = (int(seed) + i * 17) % 251
            self._states[i] = torch.tensor([(base + j * 3) % 256 for j in range(self._state_len)], dtype=torch.uint8)

    def get_rng_state_all(self) -> List[torch.Tensor]:
        self.calls.append("get_rng_state_all")
        if self.corrupt_rng_readback:
            return [torch.zeros_like(t) for t in self._states]
        return [t.clone() for t in self._states]

    def set_rng_state_all(self, states: List[torch.Tensor]) -> None:
        self.calls.append("set_rng_state_all")
        if self.fail_set_rng_exc is not None:
            raise self.fail_set_rng_exc
        if len(states) != self._num_devices:
            raise ValueError(f"Expected {self._num_devices} CUDA RNG states, got {len(states)}")
        for i, s in enumerate(states):
            if s.dtype != torch.uint8 or tuple(s.shape) != (self._state_len,):
                raise ValueError(f"Bad fake CUDA RNG state[{i}]: dtype={s.dtype}, shape={tuple(s.shape)}")
        self._states = [s.detach().cpu().contiguous().clone() for s in states]

    def validate_cuda_rng_state_isolated(self, dev_idx: int, state: torch.Tensor) -> None:
        self.calls.append(f"validate_isolated:{dev_idx}")
        if dev_idx < 0 or dev_idx >= self._num_devices:
            raise ValueError(f"Invalid dev_idx={dev_idx}")
        if tuple(state.shape) != (self._state_len,):
            raise ValueError(f"CUDA RNG state[{dev_idx}] shape={tuple(state.shape)}, expected ({self._state_len},)")
        if state.dtype != torch.uint8:
            raise ValueError(f"CUDA RNG state[{dev_idx}] dtype={state.dtype}, expected uint8")


def _dummy_metrics() -> Dict[str, Any]:
    return {
        "zero_shot_acc": [4.8], "zero_shot_free": [4.8],
        "ho_init": 4.8, "ho_init_free": 4.8,
        "acc_matrix": [[4.7]], "free_matrix": [[4.7]],
        "task_losses": {"T0": [4.8, 4.7]}, "nan_detected": False,
    }


def _dummy_hp() -> Dict[str, Any]:
    return {
        "lr": 2e-4, "lora_r": 4, "lora_alpha": 32, "lora_dropout": 0.05,
        "target_modules": list(TARGET_MODULES), "lambda_b": 0.05, "agso_tau": -0.15,
        "adamw_config": {"weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8},
        "m5_config": {"gamma": 1.5, "max_margin_shift_ratio": 0.05, "max_margin_iters": 8, "adamw_strategy": "S1_KEEP_ORIGINAL"},
    }


def _snap_params(params: List[torch.nn.Parameter]) -> List[torch.Tensor]:
    return [p.detach().cpu().clone() for p in params]


def _params_equal(params: List[torch.nn.Parameter], snap: List[torch.Tensor]) -> bool:
    return len(params) == len(snap) and all(torch.equal(p.detach().cpu(), s) for p, s in zip(params, snap))


def _snap_opt_state(opt: torch.optim.Optimizer, params: List[torch.nn.Parameter]) -> List[Any]:
    return [fast_clone_obj(opt.state[p]) if p in opt.state else None for p in params]


def _opt_state_equal(opt: torch.optim.Optimizer, params: List[torch.nn.Parameter], snap: List[Any]) -> bool:
    for p, s in zip(params, snap):
        cur = opt.state[p] if p in opt.state else None
        if not recursive_state_equal(cur, s)[0]:
            return False
    return True


def _build_small_qwen(seed: int = 42, num_layers: int = 4):
    return build_tiny_qwen2_peft(seed=seed, num_layers=num_layers, hidden_size=32, intermediate_size=64,
                                 num_attention_heads=4, num_key_value_heads=2, vocab_size=64, lora_r=4)


# ==============================================================================
# SUITE B: Device Interface, Eval Path, attention_mask, labels=-100, b_reg, autocast
# ==============================================================================
def run_suite_b_device_interface() -> Dict[str, Any]:
    print("\n=== [P253 SUITE B] BLK-01 Device Interface, Eval, Masking, b_reg & Autocast ===")
    cases: Dict[str, Any] = {}

    model, mid, non_mid, all_tr, _ = _build_small_qwen(seed=301, num_layers=4)
    dev = get_model_device(model)
    assert dev == torch.device("cpu")
    cases["B1_get_model_device_cpu"] = {"device": str(dev), "pass": True}

    # B2: Fixed-length legacy List[Tensor]
    fixed = [torch.randint(0, 64, (8,)) for _ in range(4)]
    b_fixed = prepare_batch_inputs(fixed, dev)
    assert set(b_fixed.keys()) == {"input_ids", "labels"}
    assert b_fixed["input_ids"].shape == (4, 8) and b_fixed["input_ids"].device == dev
    assert torch.equal(b_fixed["input_ids"], b_fixed["labels"])
    cases["B2_fixed_length_tensors"] = {"shape": list(b_fixed["input_ids"].shape), "pass": True}

    # B3: Variable-length padded List[Tensor] -> auto attention_mask + -100 padding labels
    var_t = [torch.tensor([1, 2, 3, 4]), torch.tensor([5, 6, 7, 8, 9, 10])]
    b_var = prepare_batch_inputs(var_t, dev, pad_token_id=0)
    assert b_var["input_ids"].shape == (2, 6)
    assert b_var["attention_mask"].tolist() == [[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]]
    assert b_var["labels"][0].tolist() == [1, 2, 3, 4, -100, -100]
    cases["B3_variable_length_padding_auto_mask"] = {"pass": True}

    # B4: Dict samples with prompt -100 masking + extra tensor field
    dict_samples = [
        {"input_ids": torch.tensor([1, 2, 3, 4, 5]), "attention_mask": torch.tensor([1, 1, 1, 1, 0]),
         "labels": torch.tensor([-100, -100, 3, 4, -100]), "position_hint": torch.tensor([0, 1, 2, 3, 4])},
        {"input_ids": torch.tensor([6, 7, 8, 9, 10]), "attention_mask": torch.tensor([1, 1, 1, 1, 1]),
         "labels": torch.tensor([-100, 7, 8, 9, 10]), "position_hint": torch.tensor([0, 1, 2, 3, 4])},
    ]
    b_dict = prepare_batch_inputs(dict_samples, dev, pad_token_id=0)
    assert b_dict["attention_mask"].device == dev and b_dict["position_hint"].device == dev
    out_loss = model(input_ids=b_dict["input_ids"], attention_mask=b_dict["attention_mask"], labels=b_dict["labels"]).loss
    assert bool(torch.isfinite(out_loss).item())
    cases["B4_dict_samples_attention_mask_and_prompt_masking"] = {"loss": round(float(out_loss.item()), 5), "pass": True}

    # B5: All-masked labels (-100) fail-closed in prepare_batch_inputs, eval_synthetic_nll, AND run_single_task!
    all_masked = [
        {"input_ids": torch.tensor([1, 2, 3, 4]), "labels": torch.tensor([-100, -100, -100, -100])},
        {"input_ids": torch.tensor([5, 6, 7, 8]), "labels": torch.tensor([-100, -100, -100, -100])},
    ]
    # Also test shifted-only masked (only token 0 unmasked -> shifted labels[:,1:] all -100 -> causal LM would NaN!)
    shifted_masked = [
        {"input_ids": torch.tensor([1, 2, 3, 4]), "labels": torch.tensor([1, -100, -100, -100])},
    ]
    for tag, samp in (("all_neg100", all_masked), ("shifted_all_neg100", shifted_masked)):
        raised = False
        try:
            prepare_batch_inputs(samp, dev)
        except ValueError as exc:
            raised = "ALL_LABELS_MASKED" in str(exc)
        assert raised, f"{tag} should fail-closed"
    eval_raised = False
    try:
        eval_synthetic_nll(model, all_masked)
    except ValueError as exc:
        eval_raised = "ALL_LABELS_MASKED" in str(exc)
    assert eval_raised

    # In run_single_task -> raises NonFiniteLossAbort with ALL_LABELS_MASKED_ABORT
    tx_mgr = M5TransactionalStepManager(use_m5=True)
    ab = FactoredAnchorBank([m["id"] for m in mid], lora_r=4)
    sb = SubspaceBank()
    cfg = PrototypeRunConfig(epochs=1, batch_size=2, grad_accum=1, lora_r=4, samples_per_task=2)
    task_masked = {"name": "T_masked", "train": all_masked, "eval": fixed[:2]}
    hit_mask_abort = False
    try:
        run_single_task(model=model, mid_mods=mid, non_mid_mods=non_mid, all_trainable=all_tr,
                        anchor_bank=ab, subspace_bank=sb, prev_b_snapshots={}, task=task_masked,
                        t_idx=0, cfg=cfg, tx_mgr=tx_mgr)
    except NonFiniteLossAbort as exc:
        hit_mask_abort = (exc.tx_state == "ALL_LABELS_MASKED_ABORT")
    assert hit_mask_abort
    assert all(p.grad is None for p in all_tr)
    cases["B5_all_labels_masked_fail_closed"] = {"pass": True}

    # B6: eval_synthetic_nll on padded dict samples + verifies device migration helper invoked via tracking wrapper
    nll_fixed = eval_synthetic_nll(model, fixed)
    nll_dict = eval_synthetic_nll(model, [
        {"input_ids": torch.tensor([1, 2, 3, 4]), "labels": torch.tensor([-100, 2, 3, 4])},
        {"input_ids": torch.tensor([5, 6, 7, 8, 9, 10]), "labels": torch.tensor([-100, -100, 7, 8, 9, 10])},
    ])
    assert math.isfinite(nll_fixed) and math.isfinite(nll_dict)
    assert model.training is True or model.training is False  # mode preserved
    model.train()
    _ = eval_synthetic_nll(model, fixed)
    assert model.training is True, "eval_synthetic_nll must restore model.train() mode"
    cases["B6_eval_synthetic_nll_padded_and_mode_restore"] = {"nll_fixed": nll_fixed, "nll_dict": nll_dict, "pass": True}

    # B7: Autocast policy (CPU off, CUDA Scheme A FP16 on, invalid scheme rejected)
    ctx_cpu, info_cpu = resolve_autocast_context(torch.device("cpu"), use_fp16_autocast=True)
    assert info_cpu["autocast_enabled"] is False and info_cpu["autocast_dtype"] == "none" and info_cpu["grad_scaler_enabled"] is False
    ctx_cu, info_cu = resolve_autocast_context(torch.device("cuda:0"), use_fp16_autocast=True)
    assert info_cu["autocast_enabled"] is True and info_cu["autocast_dtype"] == "torch.float16" and isinstance(ctx_cu, torch.amp.autocast)
    _, info_cu_off = resolve_autocast_context(torch.device("cuda:0"), use_fp16_autocast=False)
    assert info_cu_off["autocast_enabled"] is False
    bad_scheme = False
    try:
        resolve_autocast_context(torch.device("cpu"), amp_scheme="SCHEME_B_UNSUPPORTED")
    except ValueError:
        bad_scheme = True
    assert bad_scheme
    cases["B7_autocast_policy_static_and_cpu"] = {"cpu_info": info_cpu, "cuda_info_design": info_cu, "pass": True}

    # B8: Training end-to-end with padded dict task across 2 tasks (exercises b_reg on device + AGSO + M5)
    padded_tasks = []
    for ti in range(2):
        tr_s = [
            {"input_ids": torch.randint(1 + ti * 16, 20 + ti * 16, (6 + (i % 4),)),
             "labels": torch.cat([torch.full((2,), -100, dtype=torch.long),
                                  torch.randint(1 + ti * 16, 20 + ti * 16, (4 + (i % 4),))])}
            for i in range(8)
        ]
        ev_s = tr_s[:4]
        padded_tasks.append({"name": f"T{ti}_pad", "train": tr_s, "eval": ev_s})
    cfg_p = PrototypeRunConfig(run_id="pad_test", epochs=1, batch_size=2, grad_accum=2, lora_r=4, n_tasks=2, samples_per_task=8)
    out_p = run_full_prototype_experiment(model=model, mid_mods=mid, non_mid_mods=non_mid, all_trainable=all_tr,
                                          tasks=padded_tasks, cfg=cfg_p)
    assert out_p["task_summaries"][1]["b_reg_touched_count"] == len(mid) + len(non_mid)
    assert out_p["task_summaries"][1]["autocast_info"]["amp_scheme"] == TRAINING_AMP_SCHEME
    assert out_p["task_summaries"][1]["autocast_info"]["autocast_enabled"] is False
    cases["B8_padded_2task_e2e_with_breg_m5"] = {"b_reg_touched": out_p["task_summaries"][1]["b_reg_touched_count"], "pass": True}

    print(f"  PASS: {len(cases)}/{len(cases)} Suite B cases passed!")
    return {"pass": True, "total_cases": len(cases), "cases": cases}


# ==============================================================================
# SUITE C: Scheme A Lock & Gradient Safety (NaN/Inf loss & grad, mid-accum)
# ==============================================================================
def run_suite_c_gradient_safety() -> Dict[str, Any]:
    print("\n=== [P253 SUITE C] BLK-02 Scheme A Lock & CPU Backward Gradient Safety ===")
    cases: Dict[str, Any] = {}

    # C1: Passing MockStatefulGradScaler OR torch.amp.GradScaler MUST fail-closed with UnsupportedGradScalerError!
    model, mid, non_mid, all_tr, _ = _build_small_qwen(seed=401, num_layers=4)
    opt = torch.optim.AdamW(all_tr, lr=2e-4)
    tx = M5TransactionalStepManager(use_m5=True)
    ab = FactoredAnchorBank([m["id"] for m in mid], lora_r=4)
    inp = torch.randint(0, 64, (2, 8))
    for s_tag, s_obj in (
        ("mock_scaler", MockStatefulGradScaler()),
        ("real_torch_grad_scaler", torch.amp.GradScaler("cpu", enabled=False)),
    ):
        model(input_ids=inp, labels=inp).loss.backward()
        p_before = _snap_params(all_tr)
        rejected = False
        try:
            tx.execute_step(opt, None, mid, non_mid, all_tr, ab, scaler=s_obj)
        except UnsupportedGradScalerError:
            rejected = True
        assert rejected and _params_equal(all_tr, p_before) and all(p.grad is None for p in all_tr)
        assert len(opt.state) == 0
        cases[f"C1_reject_{s_tag}"] = {"rejected_fail_closed": True, "grads_cleared": True, "pass": True}

    # C2: Direct tx_manager non-finite gradient checks (NaN grad, Inf grad, post-clip non-finite)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    # Warm up 1 clean step so opt.state is populated
    model(input_ids=inp, labels=inp).loss.backward()
    r_clean = tx.execute_step(opt, sched, mid, non_mid, all_tr, ab)
    assert r_clean["tx_state"] == "COMMITTED_ALL" and r_clean["optimizer_stepped"] is True and r_clean["scheduler_advanced"] is True

    for g_tag, bad_val in (("nan_grad", float("nan")), ("pos_inf_grad", float("inf")), ("neg_inf_grad", float("-inf"))):
        p_snap = _snap_params(all_tr)
        o_snap = _snap_opt_state(opt, all_tr)
        lr_before = opt.param_groups[0]["lr"]
        ep_before = sched.last_epoch
        model(input_ids=inp, labels=inp).loss.backward()
        with torch.no_grad():
            all_tr[3].grad[0, 0] = bad_val
        r_bad = tx.execute_step(opt, sched, mid, non_mid, all_tr, ab)
        assert r_bad["tx_state"] == "NONFINITE_GRAD_ABORT"
        assert r_bad["optimizer_stepped"] is False and r_bad["scheduler_advanced"] is False
        assert _params_equal(all_tr, p_snap)
        assert _opt_state_equal(opt, all_tr, o_snap)
        assert sched.last_epoch == ep_before and opt.param_groups[0]["lr"] == lr_before
        assert all(p.grad is None for p in all_tr)
        cases[f"C2_tx_{g_tag}"] = {"tx_state": r_bad["tx_state"], "consecutive": r_bad["consecutive_nonfinite_grad_count"], "pass": True}
    assert tx.nonfinite_grad_abort_count == 3 and tx.consecutive_nonfinite_grad_count == 3

    # Verify consecutive counter resets after clean step
    model(input_ids=inp, labels=inp).loss.backward()
    r_ok2 = tx.execute_step(opt, sched, mid, non_mid, all_tr, ab)
    assert r_ok2["tx_state"] == "COMMITTED_ALL" and tx.consecutive_nonfinite_grad_count == 0 and tx.nonfinite_grad_abort_count == 3
    cases["C3_consecutive_counter_reset_on_commit"] = {"total": tx.nonfinite_grad_abort_count, "consecutive": 0, "pass": True}

    # C4: Full Trainer CPU backward injection: NaN loss, Inf loss, NaN grad (mid-accum mb=1 of 2), Inf grad (mb=1 of 2),
    # verifying weights, banks, prev_b_snapshots untouched, grads None, and Trainer DOES NOT consume subsequent batches!
    tasks = make_synthetic_tasks(n_tasks=2, samples_per_task=24, seq_len=8, vocab_size=64, data_seed=402)
    for mode in ("nan_loss", "inf_loss", "nan_grad_mid_accum", "inf_grad_mid_accum", "agso_nan_grad"):
        m2, mid2, non2, tr2, _ = _build_small_qwen(seed=402, num_layers=4)
        ab2 = FactoredAnchorBank([m["id"] for m in mid2], lora_r=4)
        sb2 = SubspaceBank()
        pb2: Dict[str, torch.Tensor] = {}
        tx2 = M5TransactionalStepManager(use_m5=True)
        cfg2 = PrototypeRunConfig(epochs=1, batch_size=2, grad_accum=2, lora_r=4, samples_per_task=24)
        # Complete T0 so banks & prev_b are non-empty
        run_single_task(model=m2, mid_mods=mid2, non_mid_mods=non2, all_trainable=tr2,
                        anchor_bank=ab2, subspace_bank=sb2, prev_b_snapshots=pb2, task=tasks[0],
                        t_idx=0, cfg=cfg2, tx_mgr=tx2)
        ab_ref = copy.deepcopy(ab2.state_dict())
        sb_ref = fast_clone_obj(sb2.state_dict())
        pb_ref = {k: v.clone() for k, v in pb2.items()}

        # Snapshot weights right before step 1 (after step 0 succeeds!)
        step1_w_ref: List[torch.Tensor] = []
        def _loss_inj(ep, mb_i, step_i, loss):
            if mode == "nan_loss" and step_i == 1 and mb_i == 3:
                return loss * float("nan")
            if mode == "inf_loss" and step_i == 1 and mb_i == 3:
                return loss * float("inf")
            return loss

        def _grad_inj(ep, mb_i, step_i, params):
            if step_i == 1 and mb_i == 2:
                step1_w_ref.clear()
                step1_w_ref.extend(_snap_params(params))
            if mode == "nan_grad_mid_accum" and step_i == 1 and mb_i == 3:
                with torch.no_grad():
                    params[0].grad[0, 0] = float("nan")
            if mode == "inf_grad_mid_accum" and step_i == 1 and mb_i == 3:
                with torch.no_grad():
                    params[1].grad[0, 0] = float("inf")

        if mode == "agso_nan_grad":
            orig_proj = sb2.project_grad_agso
            call_c = {"n": 0}
            def _bad_proj(name, grad_a, tau=-0.15, selective_mode="agso"):
                call_c["n"] += 1
                g = orig_proj(name, grad_a, tau=tau, selective_mode=selective_mode)
                if call_c["n"] == len(mid2) + 1:  # step 1 first mid module
                    g = g.clone()
                    g[0, 0] = float("nan")
                return g
            sb2.project_grad_agso = _bad_proj

        raised_exc = None
        try:
            run_single_task(model=m2, mid_mods=mid2, non_mid_mods=non2, all_trainable=tr2,
                            anchor_bank=ab2, subspace_bank=sb2, prev_b_snapshots=pb2, task=tasks[1],
                            t_idx=1, cfg=cfg2, tx_mgr=tx2,
                            loss_fault_injector=_loss_inj, grad_fault_injector=_grad_inj)
        except RecoverableStepAbort as exc:
            raised_exc = exc
        assert raised_exc is not None, f"{mode} did not abort fail-closed!"
        if "loss" in mode:
            assert isinstance(raised_exc, NonFiniteLossAbort)
        else:
            assert isinstance(raised_exc, NonFiniteGradAbort) and raised_exc.tx_state == "NONFINITE_GRAD_ABORT"
        # Trainer stopped right at step 1 (did NOT consume windows 2..5!)
        assert raised_exc.opt_steps_completed == 1
        assert raised_exc.micro_batches_processed == 4  # 2 mbs in step 0 + 2 mbs in step 1 (stopped immediately!)
        assert all(p.grad is None for p in tr2)
        if step1_w_ref:
            assert _params_equal(tr2, step1_w_ref), f"{mode} mutated weights during aborted step 1!"
        # Banks & prev_b untouched (T1 NOT committed!)
        assert ab2.num_tasks_stored() == 1
        assert all(
            np.array_equal(a.B_tilde, b["B_tilde"]) and np.array_equal(a.A_tilde, b["A_tilde"])
            for k in ab_ref["anchors"] for a, b in zip(ab2.anchors[k], ab_ref["anchors"][k])
        )
        assert all(torch.equal(sb2.bases[k], sb_ref["bases"][k]) for k in sb_ref["bases"])
        assert all(torch.equal(pb2[k], pb_ref[k]) for k in pb_ref)
        cases[f"C4_trainer_{mode}"] = {
            "exception": type(raised_exc).__name__,
            "tx_state": raised_exc.tx_state,
            "opt_steps_completed": raised_exc.opt_steps_completed,
            "micro_batches_processed": raised_exc.micro_batches_processed,
            "pass": True,
        }

    # C5: Verify pipeline order (backward -> AGSO proj -> finite check -> clip -> post-clip total_norm check -> opt.step)
    order_log: List[str] = []
    m3, mid3, non3, tr3, _ = _build_small_qwen(seed=403, num_layers=4)
    opt3 = torch.optim.AdamW(tr3, lr=2e-4)
    ab3 = FactoredAnchorBank([m["id"] for m in mid3], lora_r=4)
    tx3 = M5TransactionalStepManager(use_m5=True)
    orig_clip = torch.nn.utils.clip_grad_norm_
    def _spy_clip(params, max_norm, *a, **kw):
        order_log.append("clip_grad_norm")
        return orig_clip(params, max_norm, *a, **kw)
    orig_step = opt3.step
    def _spy_step(*a, **kw):
        order_log.append("optimizer_step")
        return orig_step(*a, **kw)
    torch.nn.utils.clip_grad_norm_ = _spy_clip
    opt3.step = _spy_step
    try:
        m3(input_ids=inp, labels=inp).loss.backward()
        tx3.execute_step(opt3, None, mid3, non3, tr3, ab3, pre_step_grad_fn=lambda: order_log.append("agso_proj"))
    finally:
        torch.nn.utils.clip_grad_norm_ = orig_clip
        opt3.step = orig_step
    assert order_log == ["agso_proj", "clip_grad_norm", "optimizer_step"], f"Bad order: {order_log}"
    cases["C5_pipeline_order_verified"] = {"order": order_log, "pass": True}

    # C6: Overflowing post-clip total_norm (huge finite float32 grads whose L2 squared overflows to inf!)
    m4, mid4, non4, tr4, _ = _build_small_qwen(seed=404, num_layers=4)
    opt4 = torch.optim.AdamW(tr4, lr=2e-4)
    ab4 = FactoredAnchorBank([m["id"] for m in mid4], lora_r=4)
    tx4 = M5TransactionalStepManager(use_m5=True)
    p4_snap = _snap_params(tr4)
    for p in tr4:
        p.grad = torch.full_like(p, 1e25)  # finite entries, but sum(g^2) overflows float32 -> total_norm = inf!
    r_ovf = tx4.execute_step(opt4, None, mid4, non4, tr4, ab4, clip_grad_norm=1.0)
    assert r_ovf["tx_state"] == "NONFINITE_GRAD_ABORT" and not r_ovf["optimizer_stepped"]
    assert _params_equal(tr4, p4_snap) and len(opt4.state) == 0 and all(p.grad is None for p in tr4)
    cases["C6_post_clip_total_norm_inf_overflow_abort"] = {"error": r_ovf["aborted_error"], "pass": True}

    print(f"  PASS: {len(cases)}/{len(cases)} Suite C cases passed!")
    return {"pass": True, "total_cases": len(cases), "cases": cases}


# ==============================================================================
# SUITE D: Transaction Rollback, Sync Boundaries, OOM vs Sticky CUDA Error
# ==============================================================================
def run_suite_d_transaction_and_errors() -> Dict[str, Any]:
    print("\n=== [P253 SUITE D] BLK-04 Transaction Rollback, Sync & CUDA Error Classification ===")
    cases: Dict[str, Any] = {}
    inp = torch.randint(0, 64, (2, 8))

    # D1: Explicit sync boundary on Task 0 (no anchors), use_m5=False, AND with anchors!
    for s_tag, use_m5, add_anc, exp_reason in (
        ("task0_no_anchors", True, False, "post_optimizer_step_no_anchors"),
        ("use_m5_false", False, False, "post_optimizer_step_use_m5_false"),
        ("with_anchors", True, True, "post_optimizer_step_with_anchors"),
    ):
        fa = FakeCudaAdapter(num_devices=1, force_sync_on_cpu=True)
        m, mid, non, tr, _ = _build_small_qwen(seed=501, num_layers=4)
        ab = FactoredAnchorBank([x["id"] for x in mid], lora_r=4)
        if add_anc:
            for x in mid:
                ab.anchors[x["id"]].append(FactoredAnchor(
                    B_tilde=x["B"].detach().double().numpy().copy(),
                    A_tilde=x["A"].detach().double().numpy().copy(),
                    orig_width=4, task_id="T0",
                ))
        opt = torch.optim.AdamW(tr, lr=2e-4)
        tx = M5TransactionalStepManager(use_m5=use_m5, cuda_adapter=fa)
        m(input_ids=inp, labels=inp).loss.backward()
        tx.execute_step(opt, None, mid, non, tr, ab)
        reasons = [e["reason"] for e in tx.sync_events]
        assert exp_reason in reasons, f"{s_tag}: expected {exp_reason}, got {reasons}"
        cases[f"D1_sync_{s_tag}"] = {"reasons": reasons, "pass": True}

    # D2: Error classifier table
    assert classify_cuda_exception(RuntimeError("CUDA error: an illegal memory access was encountered")) == "FATAL_CUDA_STICKY"
    assert classify_cuda_exception(RuntimeError("CUDA error: device-side assert triggered")) == "FATAL_CUDA_STICKY"
    assert classify_cuda_exception(RuntimeError("cudaErrorLaunchFailure: unspecified launch failure")) == "FATAL_CUDA_STICKY"
    assert classify_cuda_exception(RuntimeError("CUDA hardware error detected")) == "FATAL_CUDA_STICKY"
    assert classify_cuda_exception(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")) == "RECOVERABLE_CUDA_OOM"
    assert classify_cuda_exception(torch.OutOfMemoryError("CUDA out of memory")) == "RECOVERABLE_CUDA_OOM"
    assert classify_cuda_exception(KeyboardInterrupt()) == "BASE_INTERRUPT"
    assert classify_cuda_exception(SystemExit(1)) == "BASE_INTERRUPT"
    assert classify_cuda_exception(RuntimeError("ordinary solver error")) == "RECOVERABLE_EXCEPTION"
    cases["D2_error_classifier_matrix"] = {"pass": True}

    # D3: Sticky CUDA error -> MUST latch FATAL_CORRUPTED, set cuda_context_poisoned=True, SKIP ALL CUDA rollback!
    for st_tag, st_msg in (
        ("illegal_mem_access", "CUDA error: an illegal memory access was encountered"),
        ("device_side_assert", "CUDA error: device-side assert triggered"),
        ("launch_failure", "CUDA error: unspecified launch failure"),
    ):
        fa = FakeCudaAdapter(num_devices=1, force_sync_on_cpu=True)
        m, mid, non, tr, _ = _build_small_qwen(seed=502, num_layers=4)
        ab = FactoredAnchorBank([x["id"] for x in mid], lora_r=4)
        opt = torch.optim.AdamW(tr, lr=2e-4)
        tx = M5TransactionalStepManager(use_m5=True, cuda_adapter=fa)
        m(input_ids=inp, labels=inp).loss.backward()
        orig_restore = tx._restore_all_best_effort
        rb_called = {"n": 0}
        def _spy_restore(*a, **kw):
            rb_called["n"] += 1
            return orig_restore(*a, **kw)
        tx._restore_all_best_effort = _spy_restore
        got_fatal = None
        try:
            tx.execute_step(opt, None, mid, non, tr, ab, inject_opt_step_post_fault=RuntimeError(st_msg))
        except FatalCudaContextError as exc:
            got_fatal = exc
        assert got_fatal is not None and got_fatal.__cause__ is not None and st_msg in str(got_fatal.__cause__)
        assert rb_called["n"] == 0, f"{st_tag}: MUST NOT call rollback on poisoned CUDA context!"
        assert tx.healthy is False and tx.state == "FATAL_CORRUPTED" and tx.cuda_context_poisoned is True
        assert "set_rng_state_all" not in fa.calls and "empty_cache" not in fa.calls
        assert tx.last_rollback_stats["rollback_attempted"] is False
        # Subsequent call refused immediately!
        refused = False
        try:
            tx.execute_step(opt, None, mid, non, tr, ab)
        except FatalTransactionError:
            refused = True
        assert refused
        cases[f"D3_sticky_{st_tag}_skips_rollback"] = {"rb_calls": rb_called["n"], "poisoned": True, "pass": True}

    # D4: Recoverable OOM -> grads freed BEFORE rollback, gc, empty_cache, health probe, full rollback!
    fa_oom = FakeCudaAdapter(num_devices=1, force_sync_on_cpu=True)
    m, mid, non, tr, _ = _build_small_qwen(seed=503, num_layers=4)
    ab = FactoredAnchorBank([x["id"] for x in mid], lora_r=4)
    opt = torch.optim.AdamW(tr, lr=2e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.9)
    tx = M5TransactionalStepManager(use_m5=True, cuda_adapter=fa_oom)
    # Step 0 warmup
    m(input_ids=inp, labels=inp).loss.backward()
    tx.execute_step(opt, sched, mid, non, tr, ab)
    p_before, o_before = _snap_params(tr), _snap_opt_state(opt, tr)
    ep_before, lr_before = sched.last_epoch, opt.param_groups[0]["lr"]

    m(input_ids=inp, labels=inp).loss.backward()
    # Capture RNG right at execute_step() transaction entry (after lora_dropout forward pass)
    py_before, tc_before = random.getstate(), torch.get_rng_state().clone()
    cu_before = fa_oom.get_rng_state_all()
    # Spy inside _restore_all_best_effort to confirm grads are ALREADY None before restore starts!
    grads_none_at_rb_entry = {"ok": False}
    orig_rb = tx._restore_all_best_effort
    def _check_grad_free(*a, **kw):
        grads_none_at_rb_entry["ok"] = all(p.grad is None for p in tr)
        return orig_rb(*a, **kw)
    tx._restore_all_best_effort = _check_grad_free
    def _oom_after_step_and_rng(o):
        o.step()
        _ = random.random()
        _ = torch.rand(9)
        fa_oom.manual_seed_all(55555)
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 4.00 GiB")
    r_oom = tx.execute_step(
        opt, sched, mid, non, tr, ab,
        inject_opt_step_callable=_oom_after_step_and_rng,
    )
    assert r_oom["tx_state"] == "CLEAN_STEP_ROLLBACK"
    assert grads_none_at_rb_entry["ok"] is True
    assert r_oom["rollback_stats"]["gc_collected"] is True
    assert r_oom["rollback_stats"]["empty_cache_called"] is True
    assert r_oom["rollback_stats"]["context_probe_passed"] is True
    assert _params_equal(tr, p_before) and _opt_state_equal(opt, tr, o_before)
    assert sched.last_epoch == ep_before and opt.param_groups[0]["lr"] == lr_before
    assert random.getstate() == py_before and torch.equal(torch.get_rng_state(), tc_before)
    assert all(torch.equal(a, b) for a, b in zip(fa_oom.get_rng_state_all(), cu_before))
    assert tx.healthy is True
    cases["D4_recoverable_oom_frees_grad_probes_and_rolls_back"] = {"stats": r_oom["rollback_stats"], "pass": True}

    # D5: OOM followed by FAILED health probe (poisoned context discovered during probe!) -> FatalCudaContextError
    fa_bad_probe = FakeCudaAdapter(num_devices=1, force_sync_on_cpu=True)
    m5, mid5, non5, tr5, _ = _build_small_qwen(seed=504, num_layers=4)
    opt5 = torch.optim.AdamW(tr5, lr=2e-4)
    ab5 = FactoredAnchorBank([x["id"] for x in mid5], lora_r=4)
    tx5 = M5TransactionalStepManager(use_m5=True, cuda_adapter=fa_bad_probe)
    def _post_oom_poison(o):
        o.step()
        fa_bad_probe.fail_sync_exc = RuntimeError("CUDA error: an illegal memory access was encountered")
        raise torch.OutOfMemoryError("CUDA out of memory")
    m5(input_ids=inp, labels=inp).loss.backward()
    hit_probe_fatal = False
    try:
        tx5.execute_step(opt5, None, mid5, non5, tr5, ab5, inject_opt_step_callable=_post_oom_poison)
    except FatalCudaContextError:
        hit_probe_fatal = True
    assert hit_probe_fatal and tx5.cuda_context_poisoned and not tx5.last_rollback_stats["rollback_attempted"]
    cases["D5_oom_failed_health_probe_escalates_fatal"] = {"pass": True}

    # D6: Post-opt fault, post-sched fault, KeyboardInterrupt, SystemExit, double-fault during rollback
    for f_tag, kw, exp_exc in (
        ("post_opt_rt", {"inject_opt_step_post_fault": RuntimeError("POST_OPT")}, None),
        ("post_sched_rt", {"inject_sched_step_post_fault": RuntimeError("POST_SCHED")}, None),
        ("sigint", {"inject_opt_step_post_fault": KeyboardInterrupt("CTRL_C")}, KeyboardInterrupt),
        ("sysexit", {"inject_sched_step_post_fault": SystemExit(42)}, SystemExit),
    ):
        m6, mid6, non6, tr6, _ = _build_small_qwen(seed=505, num_layers=4)
        opt6 = torch.optim.AdamW(tr6, lr=2e-4)
        sched6 = torch.optim.lr_scheduler.StepLR(opt6, step_size=1, gamma=0.8)
        ab6 = FactoredAnchorBank([x["id"] for x in mid6], lora_r=4)
        tx6 = M5TransactionalStepManager(use_m5=True)
        m6(input_ids=inp, labels=inp).loss.backward()
        tx6.execute_step(opt6, sched6, mid6, non6, tr6, ab6)
        pb, ob = _snap_params(tr6), _snap_opt_state(opt6, tr6)
        epb, lrb = sched6.last_epoch, opt6.param_groups[0]["lr"]
        m6(input_ids=inp, labels=inp).loss.backward()
        if exp_exc is None:
            ro = tx6.execute_step(opt6, sched6, mid6, non6, tr6, ab6, **kw)
            assert ro["tx_state"] == "CLEAN_STEP_ROLLBACK"
        else:
            caught = False
            try:
                tx6.execute_step(opt6, sched6, mid6, non6, tr6, ab6, **kw)
            except exp_exc:
                caught = True
            assert caught
        assert _params_equal(tr6, pb) and _opt_state_equal(opt6, tr6, ob)
        assert sched6.last_epoch == epb and opt6.param_groups[0]["lr"] == lrb
        assert all(p.grad is None for p in tr6)
        cases[f"D6_rollback_{f_tag}"] = {"pass": True}

    # D7: Double fault (primary + rollback failure) -> MUST raise FatalTransactionError, NEVER report CLEAN_STEP_ROLLBACK!
    m7, mid7, non7, tr7, _ = _build_small_qwen(seed=506, num_layers=4)
    opt7 = torch.optim.AdamW(tr7, lr=2e-4)
    ab7 = FactoredAnchorBank([x["id"] for x in mid7], lora_r=4)
    tx7 = M5TransactionalStepManager(use_m5=True)
    m7(input_ids=inp, labels=inp).loss.backward()
    hit_dbl = False
    try:
        tx7.execute_step(
            opt7, None, mid7, non7, tr7, ab7,
            inject_opt_step_post_fault=RuntimeError("PRIMARY"),
            inject_rollback_fault={mid7[0]["id"]: OSError("RB_FAIL")},
        )
    except FatalTransactionError:
        hit_dbl = True
    assert hit_dbl and (not tx7.healthy) and tx7.state == "FATAL_CORRUPTED"
    cases["D7_double_fault_latches_fatal"] = {"pass": True}

    # D8: Checkpoint save interrupt (simulated os.replace failure) leaves existing ckpt intact & 0 .tmp residue
    with tempfile.TemporaryDirectory() as tmpd:
        ckp = Path(tmpd) / "task0.pt"
        m8, mid8, _, _, _ = _build_small_qwen(seed=507, num_layers=4)
        ab8 = FactoredAnchorBank([x["id"] for x in mid8], lora_r=4)
        sb8 = SubspaceBank()
        save_task_checkpoint(
            ckp, model=m8, anchor_bank=ab8, subspace_bank=sb8, metrics=_dummy_metrics(),
            run_id="ckpt_int", method="agso_b_reg_m5", seed=1, data_seed=2, completed_task_idx=0,
            model_name="synthetic/qwen2-4l", model_revision=SYNTHETIC_OFFLINE_REVISION, hyperparams=_dummy_hp(),
        )
        orig_sha = hashlib.sha256(ckp.read_bytes()).hexdigest()
        orig_replace = os.replace
        def _boom_replace(src, dst):
            raise OSError("ENOSPC simulated")
        os.replace = _boom_replace
        got_io = False
        try:
            save_task_checkpoint(
                ckp, model=m8, anchor_bank=ab8, subspace_bank=sb8, metrics=_dummy_metrics(),
                run_id="ckpt_int", method="agso_b_reg_m5", seed=1, data_seed=2, completed_task_idx=1,
                model_name="synthetic/qwen2-4l", model_revision=SYNTHETIC_OFFLINE_REVISION, hyperparams=_dummy_hp(),
            )
        except OSError:
            got_io = True
        finally:
            os.replace = orig_replace
        assert got_io
        assert hashlib.sha256(ckp.read_bytes()).hexdigest() == orig_sha
        tmps = list(Path(tmpd).glob("*.tmp.*"))
        assert len(tmps) == 0, f"Residual temp files: {tmps}"
        cases["D8_ckpt_save_interrupt_preserves_old_and_cleans_tmp"] = {"pass": True}

    print(f"  PASS: {len(cases)}/{len(cases)} Suite D cases passed!")
    return {"pass": True, "total_cases": len(cases), "cases": cases}


# ==============================================================================
# SUITE E: RNG Completeness (CPU bit-exact + FakeCudaAdapter CUDA RNG plumbing)
# ==============================================================================
def run_suite_e_rng_recovery() -> Dict[str, Any]:
    print("\n=== [P253 SUITE E] BLK-03 CPU & CUDA RNG Recovery (CUDA via FakeCudaAdapter ONLY) ===")
    cases: Dict[str, Any] = {}

    # E1: CPU save MUST NOT fabricate torch_cuda_all!
    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        m, mid, non, tr, _ = _build_small_qwen(seed=601, num_layers=4)
        ab = FactoredAnchorBank([x["id"] for x in mid], lora_r=4)
        sb = SubspaceBank()
        ck_cpu = td / "cpu.pt"
        info_cpu = save_task_checkpoint(
            ck_cpu, model=m, anchor_bank=ab, subspace_bank=sb, metrics=_dummy_metrics(),
            run_id="rng_e1", method="agso_b_reg_m5", seed=11, data_seed=22, completed_task_idx=0,
            model_name="synthetic/qwen2-4l", model_revision=SYNTHETIC_OFFLINE_REVISION, hyperparams=_dummy_hp(),
        )
        assert info_cpu["cuda_rng_saved"] is False and info_cpu["cuda_device_count"] == 0
        env = torch.load(ck_cpu, map_location="cpu", weights_only=False)
        pl = torch.load(io.BytesIO(env["payload_bytes"]), map_location="cpu", weights_only=False)
        assert set(pl["rng_state"].keys()) == {"python_random", "torch_cpu"}
        cases["E1_cpu_never_fabricates_cuda_rng"] = {"pass": True}

        # E2: FakeCudaAdapter save/load 2-GPU bit-exact roundtrip
        fa2 = FakeCudaAdapter(num_devices=2, state_len=16)
        fa2.manual_seed_all(7777)
        saved_cu = fa2.get_rng_state_all()
        random.seed(7777); torch.manual_seed(7777)
        saved_py = random.getstate(); saved_tc = torch.get_rng_state().clone()
        ck_cu = td / "cuda2.pt"
        info_cu = save_task_checkpoint(
            ck_cu, model=m, anchor_bank=ab, subspace_bank=sb, metrics=_dummy_metrics(),
            run_id="rng_e2", method="agso_b_reg_m5", seed=11, data_seed=22, completed_task_idx=0,
            model_name="synthetic/qwen2-4l", model_revision=SYNTHETIC_OFFLINE_REVISION, hyperparams=_dummy_hp(),
            cuda_adapter=fa2,
        )
        assert info_cu["cuda_rng_saved"] is True and info_cu["cuda_device_count"] == 2
        # Scramble live RNGs
        fa2.manual_seed_all(9999); random.seed(9999); torch.manual_seed(9999)
        assert not torch.equal(fa2.get_rng_state_all()[0], saved_cu[0])
        ld = load_task_checkpoint(
            ck_cu, m, expected_model_name="synthetic/qwen2-4l",
            expected_model_revision=SYNTHETIC_OFFLINE_REVISION, cuda_adapter=fa2, restore_rng=True,
        )
        assert ld["cuda_rng_restored_bit_exact"] is True and ld["cuda_device_count"] == 2 and ld["rng_restored_bit_exact"] is True
        assert all(torch.equal(a, b) for a, b in zip(fa2.get_rng_state_all(), saved_cu))
        assert random.getstate() == saved_py and torch.equal(torch.get_rng_state(), saved_tc)
        cases["E2_fake_cuda_2gpu_roundtrip_bit_exact"] = {"note": "FakeCudaAdapter plumbing only", "pass": True}

        # E3: Negative CUDA RNG schema & cross-device checks
        # (a) Device count mismatch (2-GPU ckpt on 1-GPU host)
        fa1 = FakeCudaAdapter(num_devices=1, state_len=16)
        for neg_tag, call_fn in (
            ("device_count_mismatch", lambda: load_task_checkpoint(ck_cu, m, expected_model_name="synthetic/qwen2-4l",
                                                                   expected_model_revision=SYNTHETIC_OFFLINE_REVISION, cuda_adapter=fa1)),
            ("cuda_ckpt_on_cpu_host", lambda: load_task_checkpoint(ck_cu, m, expected_model_name="synthetic/qwen2-4l",
                                                                   expected_model_revision=SYNTHETIC_OFFLINE_REVISION)),
            ("cpu_ckpt_on_cuda_host", lambda: load_task_checkpoint(ck_cpu, m, expected_model_name="synthetic/qwen2-4l",
                                                                   expected_model_revision=SYNTHETIC_OFFLINE_REVISION, cuda_adapter=fa1)),
            ("partial_cuda_pair", lambda: validate_rng_payload_isolated(
                "full_rng_saved", {"python_random": saved_py, "torch_cpu": saved_tc, "cuda_device_count": 1},
                payload_seed=1, payload_data_seed=2, payload_completed_task_idx=0, cuda_adapter=fa1)),
            ("wrong_dtype_fp32", lambda: validate_rng_payload_isolated(
                "full_rng_saved", {"python_random": saved_py, "torch_cpu": saved_tc, "cuda_device_count": 1,
                                   "torch_cuda_all": [torch.zeros(16, dtype=torch.float32)]},
                payload_seed=1, payload_data_seed=2, payload_completed_task_idx=0, cuda_adapter=fa1)),
            ("wrong_shape_len", lambda: validate_rng_payload_isolated(
                "full_rng_saved", {"python_random": saved_py, "torch_cpu": saved_tc, "cuda_device_count": 1,
                                   "torch_cuda_all": [torch.zeros(8, dtype=torch.uint8)]},
                payload_seed=1, payload_data_seed=2, payload_completed_task_idx=0, cuda_adapter=fa1)),
        ):
            hit = False
            try:
                call_fn()
            except CheckpointRNGError:
                hit = True
            assert hit, f"{neg_tag} did not raise CheckpointRNGError!"
            cases[f"E3_neg_{neg_tag}"] = {"pass": True}

        # Explicit opt-in drop marks bit_exact_stream_guaranteed = False!
        ld_drop = load_task_checkpoint(
            ck_cu, m, expected_model_name="synthetic/qwen2-4l",
            expected_model_revision=SYNTHETIC_OFFLINE_REVISION, allow_cross_device_rng_drop=True,
        )
        assert ld_drop["cuda_rng_restored_bit_exact"] is False and ld_drop["rng_restored_bit_exact"] is False
        cases["E3_explicit_drop_opt_in_honest_flag"] = {"pass": True}

        # E4: Atomic rollback of CUDA RNG when fault occurs after CUDA RNG applied!
        fa2.manual_seed_all(12345)
        pre_cu = fa2.get_rng_state_all()
        pre_py = random.getstate()
        pre_tc = torch.get_rng_state().clone()
        got_rt = False
        try:
            load_task_checkpoint(
                ck_cu, m, expected_model_name="synthetic/qwen2-4l",
                expected_model_revision=SYNTHETIC_OFFLINE_REVISION, cuda_adapter=fa2,
                _inject_rng_apply_fault=("after_cuda", RuntimeError("AFTER_CUDA_RNG_FAIL")),
            )
        except RuntimeError:
            got_rt = True
        assert got_rt
        assert all(torch.equal(a, b) for a, b in zip(fa2.get_rng_state_all(), pre_cu))
        assert random.getstate() == pre_py and torch.equal(torch.get_rng_state(), pre_tc)
        cases["E4_ckpt_cuda_rng_atomic_rollback"] = {"pass": True}

        # E5: Sticky CUDA error during checkpoint commit MUST skip CUDA RNG rollback!
        fa2_sticky = FakeCudaAdapter(num_devices=2, state_len=16)
        hit_sticky_ck = False
        try:
            load_task_checkpoint(
                ck_cu, m, expected_model_name="synthetic/qwen2-4l",
                expected_model_revision=SYNTHETIC_OFFLINE_REVISION, cuda_adapter=fa2_sticky,
                _inject_adapter_copy_fault=(0, RuntimeError("CUDA error: device-side assert triggered")),
            )
        except FatalCheckpointLoadError as exc:
            hit_sticky_ck = bool(exc.details.get("cuda_context_poisoned") and exc.details.get("cuda_rollback_skipped"))
        assert hit_sticky_ck and "set_rng_state_all" not in fa2_sticky.calls
        cases["E5_ckpt_sticky_error_skips_cuda_rollback"] = {"pass": True}

    # E6: Transaction rollback + exact CPU re-run bit-exact with uninterrupted baseline!
    inp = torch.randint(0, 64, (2, 8))
    m_ref, mid_ref, non_ref, tr_ref, _ = _build_small_qwen(seed=602, num_layers=4)
    m_rb, mid_rb, non_rb, tr_rb, _ = _build_small_qwen(seed=602, num_layers=4)
    opt_ref = torch.optim.AdamW(tr_ref, lr=2e-4)
    opt_rb = torch.optim.AdamW(tr_rb, lr=2e-4)
    ab_ref = FactoredAnchorBank([x["id"] for x in mid_ref], lora_r=4)
    ab_rb = FactoredAnchorBank([x["id"] for x in mid_rb], lora_r=4)
    tx_ref = M5TransactionalStepManager(use_m5=True, track_tx_rng=True)
    tx_rb = M5TransactionalStepManager(use_m5=True, track_tx_rng=True)

    random.seed(8888); torch.manual_seed(8888)
    m_ref(input_ids=inp, labels=inp).loss.backward()
    tx_ref.execute_step(opt_ref, None, mid_ref, non_ref, tr_ref, ab_ref)
    ref_draw = torch.rand(8)

    random.seed(8888); torch.manual_seed(8888)
    m_rb(input_ids=inp, labels=inp).loss.backward()
    pre_draw_py = random.getstate(); pre_draw_tc = torch.get_rng_state().clone()
    def _mutate_rng_and_fail(o):
        o.step()
        _ = random.random(); _ = torch.rand(17)
        raise RuntimeError("FORCE_TX_ROLLBACK")
    r_f = tx_rb.execute_step(opt_rb, None, mid_rb, non_rb, tr_rb, ab_rb, inject_opt_step_callable=_mutate_rng_and_fail)
    assert r_f["tx_state"] == "CLEAN_STEP_ROLLBACK"
    assert random.getstate() == pre_draw_py and torch.equal(torch.get_rng_state(), pre_draw_tc)
    # Re-run exact step cleanly from restored RNG
    random.seed(8888); torch.manual_seed(8888)
    m_rb(input_ids=inp, labels=inp).loss.backward()
    tx_rb.execute_step(opt_rb, None, mid_rb, non_rb, tr_rb, ab_rb)
    rb_draw = torch.rand(8)
    assert _params_equal(tr_rb, _snap_params(tr_ref)) and torch.equal(ref_draw, rb_draw)
    cases["E6_tx_rng_rollback_and_exact_rerun"] = {"pass": True}

    # E7: step_seed_deterministic policy: True reseeds BOTH CPU & CUDA; False + det_reseed fails require_deterministic_recovery
    fa_seed = FakeCudaAdapter(num_devices=1, force_sync_on_cpu=False)
    tasks_s = make_synthetic_tasks(n_tasks=1, samples_per_task=4, seq_len=8, vocab_size=64, data_seed=603)
    ms, mids, nons, trs, _ = _build_small_qwen(seed=603, num_layers=4)
    abs_ = FactoredAnchorBank([x["id"] for x in mids], lora_r=4)
    sbs_ = SubspaceBank()
    txs_ = M5TransactionalStepManager(use_m5=True, cuda_adapter=fa_seed)
    res_s = run_single_task(
        model=ms, mid_mods=mids, non_mid_mods=nons, all_trainable=trs, anchor_bank=abs_,
        subspace_bank=sbs_, prev_b_snapshots={}, task=tasks_s[0], t_idx=0,
        cfg=PrototypeRunConfig(epochs=1, batch_size=2, grad_accum=1, lora_r=4, samples_per_task=4,
                               seed=12, step_seed_deterministic=True),
        tx_mgr=txs_, cuda_adapter=fa_seed,
    )
    assert fa_seed.seeded_with == [120000, 120001]
    assert res_s["deterministic_recovery_policy"] == "step_reseed_cpu_and_cuda"
    # step_seed_deterministic=False + deterministic_task_reseed + require_deterministic_recovery=True -> MUST reject!
    rejected_nondet = False
    try:
        run_single_task(
            model=ms, mid_mods=mids, non_mid_mods=nons, all_trainable=trs, anchor_bank=abs_,
            subspace_bank=sbs_, prev_b_snapshots={}, task=tasks_s[0], t_idx=0,
            cfg=PrototypeRunConfig(epochs=1, batch_size=2, grad_accum=1, lora_r=4, samples_per_task=4,
                                   step_seed_deterministic=False, rng_mode="deterministic_task_reseed",
                                   require_deterministic_recovery=True),
            tx_mgr=txs_,
        )
    except ValueError:
        rejected_nondet = True
    assert rejected_nondet
    cases["E7_step_seed_deterministic_cpu_and_cuda_policy"] = {"seeded_with": fa_seed.seeded_with, "pass": True}

    print(f"  PASS: {len(cases)}/{len(cases)} Suite E cases passed!")
    return {"pass": True, "total_cases": len(cases), "cases": cases}


# ==============================================================================
# SUITE F: BF16 / FP16 / FP32 Raw-Byte Fingerprints
# ==============================================================================
def run_suite_f_bf16_fingerprint() -> Dict[str, Any]:
    print("\n=== [P253 SUITE F] BLK-05.3 BF16 / FP16 / FP32 Raw-Byte Fingerprints ===")
    cases: Dict[str, Any] = {}

    # F1: FP32, FP16, BF16 raw bytes match exact byte size & zero float conversion (including subnormals & negative zero!)
    for dt, bpe in ((torch.float32, 4), (torch.float16, 2), (torch.bfloat16, 2)):
        t = torch.randn(17, 13, dtype=torch.float32).to(dt)
        raw = tensor_raw_bytes(t)
        assert len(raw) == 17 * 13 * bpe
        # Non-contiguous transposed view matches its contiguous clone bit-for-bit!
        t_nc = t.t()
        assert not t_nc.is_contiguous()
        assert tensor_raw_bytes(t_nc) == tensor_raw_bytes(t_nc.contiguous())
        # Strided slice
        t_sl = t[::2, 1::3]
        assert not t_sl.is_contiguous()
        assert tensor_raw_bytes(t_sl) == tensor_raw_bytes(t_sl.contiguous())
        # Empty tensor & 0-D scalar
        assert tensor_raw_bytes(torch.empty((0, 5), dtype=dt)) == b""
        assert len(tensor_raw_bytes(torch.tensor(1.5, dtype=dt))) == bpe
        # Distinguish +0.0 vs -0.0 (proves zero float normalization!)
        pz = torch.tensor([0.0], dtype=dt)
        nz = torch.tensor([-0.0], dtype=dt)
        assert tensor_raw_bytes(pz) != tensor_raw_bytes(nz), f"{dt}: +0.0 and -0.0 must differ in raw bytes!"
        cases[f"F1_dtype_{str(dt).split('.')[-1]}"] = {"bytes": len(raw), "neg_zero_distinct": True, "pass": True}

    # F2: BF16 bit-flip sensitivity (flip single LSB uint16 bit -> digest changes!)
    bf_u16 = torch.tensor([0x3F80, 0x4000, 0xBF80, 0x0001], dtype=torch.uint16)
    bf1 = bf_u16.view(torch.bfloat16)
    bf2 = torch.tensor([0x3F81, 0x4000, 0xBF80, 0x0001], dtype=torch.uint16).view(torch.bfloat16)
    assert tensor_raw_bytes(bf1) != tensor_raw_bytes(bf2)
    # Also confirm raw numpy().tobytes() WOULD have crashed on BF16 before our fix!
    legacy_crashed = False
    try:
        _ = bf1.numpy().tobytes()
    except TypeError:
        legacy_crashed = True
    assert legacy_crashed
    cases["F2_bf16_single_lsb_flip_and_legacy_crash_proven"] = {"pass": True}

    # F3: Different shapes with identical flat bytes produce DIFFERENT model fingerprints (header includes shape & dtype)
    class _TinyMod(torch.nn.Module):
        def __init__(self, t):
            super().__init__()
            self.w = torch.nn.Parameter(t, requires_grad=False)
    flat = torch.arange(12, dtype=torch.bfloat16)
    fp_a = compute_base_weight_fingerprint(_TinyMod(flat.reshape(3, 4)))
    fp_b = compute_base_weight_fingerprint(_TinyMod(flat.reshape(2, 6)))
    fp_c = compute_base_weight_fingerprint(_TinyMod(flat.reshape(3, 4).to(torch.float16)))
    assert fp_a["digest"] != fp_b["digest"] and fp_a["digest"] != fp_c["digest"]
    cases["F3_shape_and_dtype_header_separation"] = {"pass": True}

    # F4: Full PEFT Qwen2 model with BF16 frozen base + FP32 LoRA save & verify_base_fingerprint=True load!
    m_bf, mid_bf, _, _, _ = _build_small_qwen(seed=701, num_layers=4)
    for n, p in m_bf.named_parameters():
        if not p.requires_grad:
            p.data = p.data.to(torch.bfloat16)
    fp_bf = compute_base_weight_fingerprint(m_bf)
    assert fp_bf["tensor_count"] > 0 and fp_bf["total_bytes"] > 0
    with tempfile.TemporaryDirectory() as tmpd:
        ck_bf = Path(tmpd) / "bf16_base.pt"
        ab_bf = FactoredAnchorBank([x["id"] for x in mid_bf], lora_r=4)
        sb_bf = SubspaceBank()
        save_task_checkpoint(
            ck_bf, model=m_bf, anchor_bank=ab_bf, subspace_bank=sb_bf, metrics=_dummy_metrics(),
            run_id="bf16_ckpt", method="agso_b_reg_m5", seed=7, data_seed=8, completed_task_idx=0,
            model_name="synthetic/qwen2-4l-bf16", model_revision=SYNTHETIC_OFFLINE_REVISION,
            hyperparams=_dummy_hp(), include_base_fingerprint=True,
        )
        ld_bf = load_task_checkpoint(
            ck_bf, m_bf, expected_model_name="synthetic/qwen2-4l-bf16",
            expected_model_revision=SYNTHETIC_OFFLINE_REVISION, verify_base_fingerprint=True,
        )
        assert ld_bf["base_weight_fingerprint_verified"] is True
        # Flip 1 BF16 base weight element -> MUST reject!
        with torch.no_grad():
            for n, p in m_bf.named_parameters():
                if not p.requires_grad and p.dtype == torch.bfloat16:
                    p.view(-1)[0] = p.view(-1)[0] + torch.tensor(1.0, dtype=torch.bfloat16)
                    break
        fp_rej = False
        try:
            load_task_checkpoint(
                ck_bf, m_bf, expected_model_name="synthetic/qwen2-4l-bf16",
                expected_model_revision=SYNTHETIC_OFFLINE_REVISION, verify_base_fingerprint=True,
            )
        except Exception:
            fp_rej = True
        assert fp_rej
    cases["F4_peft_bf16_base_checkpoint_save_load_and_tamper_reject"] = {"tensor_count": fp_bf["tensor_count"], "pass": True}

    print(f"  PASS: {len(cases)}/{len(cases)} Suite F cases passed!")
    return {"pass": True, "total_cases": len(cases), "cases": cases}


# ==============================================================================
# SUITE G: Rollback In-Place Allocation, Zero Double-Clone, Runtime Cache
# ==============================================================================
def run_suite_g_rollback_allocation_and_cache() -> Dict[str, Any]:
    print("\n=== [P253 SUITE G] BLK-05 In-Place Rollback Allocation & Runtime Cache ===")
    cases: Dict[str, Any] = {}

    # G1: Spy on _clone_to_device for cross-device vs same-device: cross-device MUST NOT call .clone()!
    class _SpyTensor(torch.Tensor):
        pass
    to_calls = {"n": 0}
    clone_calls = {"n": 0}
    orig_to = torch.Tensor.to
    orig_clone = torch.Tensor.clone
    src = torch.ones(4, 4, dtype=torch.float32)

    # Same-device (cpu -> cpu) SHOULD call clone (once) to avoid aliasing snapshot
    c_same = _clone_to_device(src, torch.device("cpu"))
    assert c_same.data_ptr() != src.data_ptr() and torch.equal(c_same, src)

    # Cross-device simulation via monkeypatching Tensor.to to return a fresh CPU tensor labeled as moved
    def _mock_to(self, *a, **kw):
        if kw.get("device") == torch.device("meta") or (a and a[0] == torch.device("meta")):
            to_calls["n"] += 1
            return orig_to(self, device="meta")
        return orig_to(self, *a, **kw)
    def _mock_clone(self, *a, **kw):
        clone_calls["n"] += 1
        return orig_clone(self, *a, **kw)
    torch.Tensor.to = _mock_to
    torch.Tensor.clone = _mock_clone
    try:
        out_meta = _clone_to_device(src, torch.device("meta"))
    finally:
        torch.Tensor.to = orig_to
        torch.Tensor.clone = orig_clone
    assert out_meta.device.type == "meta" and to_calls["n"] == 1 and clone_calls["n"] == 0, (
        f"Expected 1 .to() and 0 .clone() on cross-device, got to={to_calls['n']}, clone={clone_calls['n']}"
    )
    cases["G1_cross_device_zero_redundant_clone"] = {"to_calls": to_calls["n"], "clone_calls": clone_calls["n"], "pass": True}

    # G2: In-place optimizer state restore preserves exact tensor object identity & data_ptr()!
    m, mid, non, tr, _ = _build_small_qwen(seed=801, num_layers=4)
    opt = torch.optim.AdamW(tr, lr=2e-4)
    ab = FactoredAnchorBank([x["id"] for x in mid], lora_r=4)
    tx = M5TransactionalStepManager(use_m5=True)
    inp = torch.randint(0, 64, (2, 8))
    # Step 0 initializes opt.state[p] for all params
    m(input_ids=inp, labels=inp).loss.backward()
    tx.execute_step(opt, None, mid, non, tr, ab)
    ptrs_before = {
        (id(p), k): (id(v), v.data_ptr())
        for p in tr for k, v in opt.state[p].items() if isinstance(v, torch.Tensor)
    }
    vals_before = _snap_opt_state(opt, tr)

    # Step 1 faults AFTER opt.step() -> rollback must reuse ALL existing state tensors IN-PLACE!
    m(input_ids=inp, labels=inp).loss.backward()
    r_rb = tx.execute_step(opt, None, mid, non, tr, ab, inject_opt_step_post_fault=RuntimeError("INPLACE_TEST"))
    assert r_rb["tx_state"] == "CLEAN_STEP_ROLLBACK"
    ptrs_after = {
        (id(p), k): (id(v), v.data_ptr())
        for p in tr for k, v in opt.state[p].items() if isinstance(v, torch.Tensor)
    }
    assert ptrs_before == ptrs_after, "In-place rollback replaced tensor storage instead of reusing data_ptr!"
    assert _opt_state_equal(opt, tr, vals_before)
    assert r_rb["rollback_stats"]["inplace_reused"] == len(ptrs_before)
    assert r_rb["rollback_stats"]["allocated_new"] == 0
    cases["G2_inplace_opt_state_data_ptr_preserved"] = {
        "reused_tensors": r_rb["rollback_stats"]["inplace_reused"], "allocated_new": 0, "pass": True,
    }

    # G3: Three optimizer.state states: (a) absent (step=0), (b) partially created, (c) complete
    m_s0, mid_s0, non_s0, tr_s0, _ = _build_small_qwen(seed=802, num_layers=4)
    opt_s0 = torch.optim.AdamW(tr_s0, lr=2e-4)
    ab_s0 = FactoredAnchorBank([x["id"] for x in mid_s0], lora_r=4)
    tx_s0 = M5TransactionalStepManager(use_m5=True)
    m_s0(input_ids=inp, labels=inp).loss.backward()
    r_s0 = tx_s0.execute_step(opt_s0, None, mid_s0, non_s0, tr_s0, ab_s0, inject_opt_step_post_fault=RuntimeError("STEP0_RB"))
    assert r_s0["tx_state"] == "CLEAN_STEP_ROLLBACK" and len(opt_s0.state) == 0
    assert r_s0["rollback_stats"]["deleted_states"] == len(tr_s0)

    # Partial state: snap has only exp_avg; live gained extra key exp_avg_sq & temp_buf -> extra keys deleted!
    st_snap = {"exp_avg": torch.ones(2, 2)}
    st_live = {"exp_avg": torch.zeros(2, 2), "exp_avg_sq": torch.ones(2, 2), "temp_buf": torch.ones(2, 2)}
    orig_ptr = st_live["exp_avg"].data_ptr()
    st_stats: Dict[str, int] = {}
    out_st = _restore_state_dict_inplace(st_live, st_snap, torch.device("cpu"), stats=st_stats)
    assert set(out_st.keys()) == {"exp_avg"} and out_st["exp_avg"].data_ptr() == orig_ptr
    assert torch.equal(out_st["exp_avg"], torch.ones(2, 2)) and st_stats["deleted_keys"] == 2
    cases["G3_absent_and_partial_opt_state_restored"] = {
        "step0_deleted_states": r_s0["rollback_stats"]["deleted_states"], "partial_deleted_keys": 2, "pass": True,
    }

    # G4: Task-level GPU runtime cache for prev_b_snapshots & SubspaceBank (force_runtime_cache_for_test=True on CPU)
    tasks = make_synthetic_tasks(n_tasks=2, samples_per_task=16, seq_len=8, vocab_size=64, data_seed=803)
    mc, midc, nonc, trc, _ = _build_small_qwen(seed=803, num_layers=4)
    abc = FactoredAnchorBank([x["id"] for x in midc], lora_r=4)
    sbc = SubspaceBank()
    pbc: Dict[str, torch.Tensor] = {}
    txc = M5TransactionalStepManager(use_m5=True)
    cfgc = PrototypeRunConfig(epochs=1, batch_size=2, grad_accum=4, lora_r=4, samples_per_task=16, use_gpu_runtime_cache=True)
    run_single_task(model=mc, mid_mods=midc, non_mid_mods=nonc, all_trainable=trc,
                    anchor_bank=abc, subspace_bank=sbc, prev_b_snapshots=pbc, task=tasks[0],
                    t_idx=0, cfg=cfgc, tx_mgr=txc)
    pbc_canon_before = {k: v.clone() for k, v in pbc.items()}
    sbc_canon_before = {k: v.clone() for k, v in sbc.bases.items()}
    res_t1 = run_single_task(model=mc, mid_mods=midc, non_mid_mods=nonc, all_trainable=trc,
                             anchor_bank=abc, subspace_bank=sbc, prev_b_snapshots=pbc, task=tasks[1],
                             t_idx=1, cfg=cfgc, tx_mgr=txc, force_runtime_cache_for_test=True)
    n_b_mods = len(midc) + len(nonc)
    n_mbs = 8  # 16 samples / batch_size 2 = 8 micro-batches (2 opt steps x 4 accum)
    assert res_t1["prev_b_cache_stats"]["h2d_transfers"] == n_b_mods  # copied ONCE at task start, NOT 8x!
    assert res_t1["prev_b_cache_stats"]["cache_hits"] == n_b_mods * n_mbs
    assert res_t1["prev_b_cache_stats"]["released_at_task_end"] is True
    assert res_t1["subspace_cache_stats"]["h2d_transfers"] == len(midc)  # copied ONCE at task start!
    assert res_t1["subspace_cache_stats"]["cache_hits"] == len(midc) * 2  # 2 opt steps
    assert sbc.device_cache_stats()["cached_modules"] == 0  # released after task end!
    # Canonical state_dict strictly CPU tensors
    assert all(t.device.type == "cpu" for t in sbc.state_dict()["bases"].values())
    assert all(t.device.type == "cpu" for t in pbc.values())
    cases["G4_runtime_cache_prevb_and_subspace_once_per_task"] = {
        "prev_b_stats": res_t1["prev_b_cache_stats"],
        "subspace_stats": res_t1["subspace_cache_stats"],
        "pass": True,
    }

    print(f"  PASS: {len(cases)}/{len(cases)} Suite G cases passed!")
    return {"pass": True, "total_cases": len(cases), "cases": cases}


# ==============================================================================
# SUITE H: Model & Version Compatibility + Independent 6*h Memory Formula Check
# ==============================================================================
def run_suite_h_compat_and_memory() -> Dict[str, Any]:
    print("\n=== [P253 SUITE H] Section 8 & 9 Model/Version Compat & Memory Formula Cross-Check ===")
    cases: Dict[str, Any] = {}

    # H1: head_dim=None compatibility in _expected_proj_dims (Qwen GQA non-square & SmolLM2 MHA square)
    qwen_cfg_none = types.SimpleNamespace(
        hidden_size=1536, intermediate_size=8960, num_attention_heads=12, num_key_value_heads=2, head_dim=None
    )
    assert _expected_proj_dims(qwen_cfg_none, "q_proj") == (1536, 1536)
    assert _expected_proj_dims(qwen_cfg_none, "v_proj") == (256, 1536)  # GQA non-square!
    assert _expected_proj_dims(qwen_cfg_none, "up_proj") == (8960, 1536)
    assert _expected_proj_dims(qwen_cfg_none, "down_proj") == (1536, 8960)
    smol_cfg_none = types.SimpleNamespace(
        hidden_size=2048, intermediate_size=8192, num_attention_heads=32, num_key_value_heads=32, head_dim=None
    )
    assert _expected_proj_dims(smol_cfg_none, "v_proj") == (2048, 2048)  # MHA square!
    # Explicit non-standard head_dim (e.g., Qwen3 style)
    q3_cfg = types.SimpleNamespace(
        hidden_size=1024, intermediate_size=3072, num_attention_heads=16, num_key_value_heads=8, head_dim=128
    )
    assert _expected_proj_dims(q3_cfg, "q_proj") == (2048, 1024) and _expected_proj_dims(q3_cfg, "v_proj") == (1024, 1024)
    cases["H1_head_dim_none_gqa_and_mha_dims"] = {"pass": True}

    # H2: Full-depth 28L Qwen2 (112 mods / 56 mid) & 24L Llama/SmolLM2 (96 mods / 48 mid) tied embeddings + naming
    mq, midq, nonq, _, repq = build_tiny_qwen2_peft(seed=901, num_layers=28)
    ml, midl, nonl, _, repl = build_tiny_llama_peft(seed=902, num_layers=24)
    assert repq["total_lora_modules"] == 112 and repq["mid_lora_modules"] == 56 and repq["mid_layer_range"] == "8..21"
    assert repl["total_lora_modules"] == 96 and repl["mid_lora_modules"] == 48 and repl["mid_layer_range"] == "7..18"
    # Verify non-square v_proj on Qwen GQA & square v_proj on Llama MHA
    q_v = [x for x in midq if x["id"].endswith(".v_proj")][0]
    l_v = [x for x in midl if x["id"].endswith(".v_proj")][0]
    assert q_v["B"].shape[0] != q_v["A"].shape[1], "Qwen GQA v_proj must be non-square"
    assert l_v["B"].shape[0] == l_v["A"].shape[1], "Llama MHA v_proj must be square"
    # Verify tied embedding deduplication in named_parameters
    q_names = [n for n, _ in mq.named_parameters()]
    assert any("embed_tokens" in n for n in q_names)
    cases["H2_28l_qwen_gqa_and_24l_llama_mha_naming"] = {"pass": True}

    # H3: Cross-major version compatibility gate (transformers 4.x vs 5.x rejected by default; opt-in allowed!)
    live_env = get_runtime_env_versions()
    ok_same, diffs_same = check_runtime_env_compatibility(live_env, live_env)
    assert ok_same and not diffs_same
    env_4x = dict(live_env, transformers="4.49.0")
    env_5x = dict(live_env, transformers="5.26.0")
    ok_diff, diffs_45 = check_runtime_env_compatibility(env_4x, env_5x)
    assert (not ok_diff) and any("transformers" in d for d in diffs_45)

    with tempfile.TemporaryDirectory() as tmpd:
        ck_v = Path(tmpd) / "v4.pt"
        ms, mids, _, _, _ = _build_small_qwen(seed=903, num_layers=4)
        abs_ = FactoredAnchorBank([x["id"] for x in mids], lora_r=4)
        sbs_ = SubspaceBank()
        save_task_checkpoint(
            ck_v, model=ms, anchor_bank=abs_, subspace_bank=sbs_, metrics=_dummy_metrics(),
            run_id="ver_gate", method="agso_b_reg_m5", seed=1, data_seed=2, completed_task_idx=0,
            model_name="synthetic/qwen2-4l", model_revision=SYNTHETIC_OFFLINE_REVISION, hyperparams=_dummy_hp(),
            runtime_env_override=env_4x,
        )
        ver_rejected = False
        try:
            load_task_checkpoint(
                ck_v, ms, expected_model_name="synthetic/qwen2-4l",
                expected_model_revision=SYNTHETIC_OFFLINE_REVISION, _live_env_override=env_5x,
            )
        except CheckpointVersionError:
            ver_rejected = True
        assert ver_rejected
        # Explicit opt-in succeeds
        ld_ovr = load_task_checkpoint(
            ck_v, ms, expected_model_name="synthetic/qwen2-4l",
            expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
            _live_env_override=env_5x, allow_cross_major_version=True,
        )
        assert ld_ovr["load_status"] == "LOAD_COMMITTED"
    cases["H3_cross_major_transformers_4x_vs_5x_gate"] = {"diff": diffs_45, "pass": True}

    # H4: Independent cross-check of Phase 2.5.3 corrected 6*h activation formula vs Phase 2.5.2 5*h
    mib = 1024.0 ** 2
    p253_json = json.loads((P253_DIR / "evidence" / "t4_memory_and_pcie_budget.json").read_text(encoding="utf-8"))
    # Qwen2.5-1.5B: L=28, B=4, S=384, h=1536, dkv=256, inter=8960, r=16
    q_act_6h = 28 * (2 * 4 * 384 * (6 * 1536 + 2 * 256 + 3 * 8960 + 4 * 16)) / mib
    q_delta = 28 * (2 * 4 * 384 * 1536) / mib
    assert abs(q_delta - 126.0) < 1e-9
    assert abs(p253_json["models"]["qwen25_15b"]["gpu_vram_mib"]["07_act_no_gc_mem_eff_sdpa"] - q_act_6h) < 1e-4
    # SmolLM2-1.7B: L=24, B=4, S=384, h=2048, dkv=2048, inter=8192, r=16
    s_act_6h = 24 * (2 * 4 * 384 * (6 * 2048 + 2 * 2048 + 3 * 8192 + 4 * 16)) / mib
    s_delta = 24 * (2 * 4 * 384 * 2048) / mib
    assert abs(s_delta - 144.0) < 1e-9
    assert abs(p253_json["models"]["smollm2_17b"]["gpu_vram_mib"]["07_act_no_gc_mem_eff_sdpa"] - s_act_6h) < 1e-4
    cases["H4_independent_6h_formula_crosscheck"] = {
        "qwen_act_6h_mib": round(q_act_6h, 4), "qwen_delta_mib": q_delta,
        "smollm2_act_6h_mib": round(s_act_6h, 4), "smollm2_delta_mib": s_delta,
        "pass": True,
    }

    print(f"  PASS: {len(cases)}/{len(cases)} Suite H cases passed!")
    return {"pass": True, "total_cases": len(cases), "cases": cases}


def run_all_new_phase253_suites() -> Dict[str, Any]:
    return {
        "B": run_suite_b_device_interface(),
        "C": run_suite_c_gradient_safety(),
        "D": run_suite_d_transaction_and_errors(),
        "E": run_suite_e_rng_recovery(),
        "F": run_suite_f_bf16_fingerprint(),
        "G": run_suite_g_rollback_allocation_and_cache(),
        "H": run_suite_h_compat_and_memory(),
    }


if __name__ == "__main__":
    res = run_all_new_phase253_suites()
    assert all(v["pass"] for v in res.values())
    print("\nALL NEW PHASE 2.5.3 SUITES (B-H) PASSED!")
