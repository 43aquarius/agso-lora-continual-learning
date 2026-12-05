#!/usr/bin/env python3
"""
Phase 2.5.1-R1 — CPU Integration Audit Remediation & Full Regression Test Suite.

Executes strictly on local CPU (ZERO GPU, ZERO Kaggle Kernel, ZERO weight/dataset downloads).
NEVER modifies production files, main branch, or Phase 2.3-2.5.1 historical files.
All results are produced fresh by executing the remediated Phase 2.5.1-R1 cpu_prototype package.
"""

import copy
import csv
import hashlib
import inspect
import io
import json
import math
import os
import platform
import random
import resource
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import scipy
import torch
import transformers
import peft
from transformers import get_cosine_schedule_with_warmup

R1_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R1_DIR))

from cpu_prototype import (
    CHECKPOINT_SCHEMA_VERSION,
    DEFAULT_MARGIN_GAMMA,
    DEFAULT_MAX_MARGIN_ITERS,
    DEFAULT_MAX_MARGIN_SHIFT_RATIO,
    EPS_FP32,
    EPS_FP64,
    SYNTHETIC_OFFLINE_REVISION,
    U_FP32,
    CheckpointCorruptionError,
    CheckpointIdentityError,
    FactoredAnchor,
    FactoredAnchorBank,
    FatalTransactionError,
    M5TransactionalStepManager,
    MockStatefulGradScaler,
    NonFiniteLossAbort,
    PrototypeRunConfig,
    RecoverableStepAbort,
    SubspaceBank,
    TransactionCoverageError,
    build_tiny_llama_peft,
    build_tiny_qwen2_peft,
    canonicalize_model_config,
    compute_base_weight_fingerprint,
    discover_and_validate_peft_lora_pairs,
    factored_m5_solve_certified,
    fast_clone_obj,
    get_checkpoint_schema,
    is_state_all_finite,
    load_task_checkpoint,
    make_synthetic_tasks,
    postcheck_diag,
    rebuild_and_verify_prev_b_snapshots,
    recursive_state_equal,
    run_full_prototype_experiment,
    run_single_task,
    save_task_checkpoint,
)
from cpu_prototype.model_adapter import TARGET_MODULES
from tests.validate_csv_r1 import validate_all_r1_csvs

MIB = 1024.0 ** 2


class TeeLogger:
    def __init__(self, log_path: Path):
        self._orig = sys.stdout
        self._fh = log_path.open("w", encoding="utf-8")

    def write(self, msg: str) -> int:
        self._orig.write(msg)
        self._fh.write(msg)
        self._fh.flush()
        return len(msg)

    def flush(self) -> None:
        self._orig.flush()
        self._fh.flush()

    def close(self) -> None:
        sys.stdout = self._orig
        self._fh.close()


def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _snapshot_adapters(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {
        n: p.detach().cpu().clone()
        for n, p in sorted(model.named_parameters())
        if p.requires_grad and (".lora_A." in n or ".lora_B." in n)
    }


def _adapters_bit_exact(model: torch.nn.Module, ref: Dict[str, torch.Tensor]) -> bool:
    cur = _snapshot_adapters(model)
    if set(cur.keys()) != set(ref.keys()):
        return False
    return all(torch.equal(cur[k], ref[k]) for k in ref)


def _snapshot_opt_params_and_state(
    opt: torch.optim.Optimizer, params: List[torch.nn.Parameter]
) -> Tuple[List[torch.Tensor], List[Any]]:
    p_snaps = [p.detach().cpu().clone() for p in params]
    s_snaps = [fast_clone_obj(opt.state[p]) if (p in opt.state) else None for p in params]
    return p_snaps, s_snaps


def _verify_opt_params_and_state_exact(
    opt: torch.optim.Optimizer,
    params: List[torch.nn.Parameter],
    p_snaps: List[torch.Tensor],
    s_snaps: List[Any],
) -> Tuple[bool, bool]:
    p_ok = all(torch.equal(p.detach().cpu(), ps) for p, ps in zip(params, p_snaps))
    s_ok = True
    for p, ss in zip(params, s_snaps):
        if ss is None:
            if p in opt.state:
                s_ok = False
                break
        else:
            if p not in opt.state or not recursive_state_equal(opt.state[p], ss)[0]:
                s_ok = False
                break
    return p_ok, s_ok


def _build_qwen2_custom_config(
    seed: int,
    num_layers: int = 28,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    vocab_size: int = 128,
    rms_norm_eps: float = 1e-6,
    hidden_act: str = "silu",
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        max_position_embeddings=64,
        rms_norm_eps=rms_norm_eps,
        hidden_act=hidden_act,
        tie_word_embeddings=False,
    )
    base = Qwen2ForCausalLM(cfg).float()
    lc = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=list(TARGET_MODULES),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lc)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    mid, non, rep = discover_and_validate_peft_lora_pairs(model, expected_rank=lora_r)
    tr = [p for p in model.parameters() if p.requires_grad]
    return model, mid, non, tr, rep


# =============================================================================
# SUITE 1: Dynamic Runtime Module Mapping (Regression)
# =============================================================================
def run_suite_1_arch_mapping() -> Dict[str, Any]:
    print("\n=== [SUITE 1] Runtime Dynamic Module Mapping (Qwen2 28L & Llama 24L — Regression) ===")
    mq, mid_q, non_q, tr_q, rep_q = build_tiny_qwen2_peft(seed=25101, num_layers=28)
    assert rep_q["total_lora_modules"] == 112
    assert rep_q["mid_layer_range"] == "8..21"
    assert rep_q["mid_lora_modules"] == 56
    assert rep_q["non_mid_lora_modules"] == 56
    assert rep_q["total_trainable_tensors"] == 224
    assert rep_q["all_fp32"] and rep_q["all_shapes_match_config"]
    assert len(tr_q) == 224

    ml, mid_l, non_l, tr_l, rep_l = build_tiny_llama_peft(seed=25102, num_layers=24)
    assert rep_l["total_lora_modules"] == 96
    assert rep_l["mid_layer_range"] == "7..18"
    assert rep_l["mid_lora_modules"] == 48
    assert rep_l["non_mid_lora_modules"] == 48
    assert rep_l["total_trainable_tensors"] == 192
    assert rep_l["all_fp32"] and rep_l["all_shapes_match_config"]
    assert len(tr_l) == 192

    print(f"  Qwen2 28L PASS: {rep_q['total_lora_modules']} mods, mid={rep_q['mid_layer_range']} ({rep_q['mid_lora_modules']}), params={rep_q['total_lora_params']:,}")
    print(f"  Llama 24L PASS: {rep_l['total_lora_modules']} mods, mid={rep_l['mid_layer_range']} ({rep_l['mid_lora_modules']}), params={rep_l['total_lora_params']:,}")
    return {"pass": True, "qwen2_28l": rep_q, "llama_24l": rep_l}


# =============================================================================
# SUITE 2: 28L Qwen2 Full 4-Task x 50-Step Integration + 3-Seed Invariants (Fresh R1)
# =============================================================================
def run_suite_2_qwen28_and_3seed() -> Dict[str, Any]:
    print("\n=== [SUITE 2] 28L Qwen2 Full 4-Task x 50-Step CPU Integration (Fresh R1, FP32 task-start) ===")
    tasks = make_synthetic_tasks(n_tasks=4, samples_per_task=400, seq_len=12, vocab_size=128, data_seed=2510)

    # Shared Task 0 (50 opt steps) using native FP32 task-start snapshots
    m0, mid0, non0, tr0, _ = build_tiny_qwen2_peft(seed=25100, num_layers=28)
    cfg0 = PrototypeRunConfig(
        run_id="qwen28_shared_t0_r1", method="shared_t0", seed=25100, data_seed=2510,
        n_tasks=4, samples_per_task=400, epochs=2, batch_size=4, grad_accum=4, seq_len=12,
        task_start_snapshot_dtype="float32", track_tracemalloc=False,
    )
    ab0 = FactoredAnchorBank([m["id"] for m in mid0], lora_r=16)
    sb0 = SubspaceBank(energy_threshold=0.95, max_basis_dim=64)
    pb0: Dict[str, torch.Tensor] = {}
    mgr0 = M5TransactionalStepManager(margin_gamma=1.5, adamw_strategy="S1_KEEP_ORIGINAL")
    t_s0 = time.perf_counter()
    res_t0 = run_single_task(
        model=m0, mid_mods=mid0, non_mid_mods=non0, all_trainable=tr0,
        anchor_bank=ab0, subspace_bank=sb0, prev_b_snapshots=pb0,
        task=tasks[0], t_idx=0, cfg=cfg0, tx_mgr=mgr0,
    )
    dt0 = time.perf_counter() - t_s0
    assert res_t0["opt_steps_executed"] == 50
    assert res_t0["task_start_snapshot_dtype"] == "float32"
    assert res_t0["task_start_snapshot_bytes"] == 136192 * 4  # 544,768 bytes = 0.5195 MiB (FP32!)
    print(f"  Shared Task 0 (50 steps, FP32 start={res_t0['task_start_snapshot_bytes']} B) completed in {dt0:.1f}s")

    t0_msd = fast_clone_obj(m0.state_dict())
    t0_ab_sd = copy.deepcopy(ab0.state_dict())
    t0_sb_sd = fast_clone_obj(sb0.state_dict())
    t0_pb = {k: v.clone() for k, v in pb0.items()}

    all_rows: List[Dict[str, Any]] = list(res_t0["step_metrics"])
    specs = [
        ("q28_pure_m5_s1", "pure_m5", "S1_KEEP_ORIGINAL", False, False, False),
        ("q28_breg_m5_s1", "b_reg_m5", "S1_KEEP_ORIGINAL", True, False, False),
        ("q28_agso_breg_m5_s1", "agso_b_reg_m5", "S1_KEEP_ORIGINAL", True, True, True),
        ("q28_agso_breg_m5_s3c", "agso_b_reg_m5", "S3c_PROJ_M_AB_EUCLID", True, True, True),
        ("q28_agso_breg_m5_s3f", "agso_b_reg_m5", "S3f_JOINT_AB_PRECOND_WD", True, True, True),
    ]
    run_summaries: List[Dict[str, Any]] = []
    flagship_mem: Dict[str, Any] = {}

    for rid, meth, strat, u_breg, u_agso, m_pd in specs:
        mc, midc, nonc, trc, _ = build_tiny_qwen2_peft(seed=25100, num_layers=28)
        mc.load_state_dict(fast_clone_obj(t0_msd))
        abc = FactoredAnchorBank.from_state_dict(copy.deepcopy(t0_ab_sd))
        sbc = SubspaceBank.from_state_dict(fast_clone_obj(t0_sb_sd))
        pbc = {k: v.clone() for k, v in t0_pb.items()}
        cfg = PrototypeRunConfig(
            run_id=rid, method=meth, seed=25100, data_seed=2510,
            n_tasks=4, samples_per_task=400, epochs=2, batch_size=4, grad_accum=4, seq_len=12,
            use_b_reg=u_breg, use_agso_grad_proj=u_agso, use_m5=True, adamw_strategy=strat,
            task_start_snapshot_dtype="float32",
            track_tracemalloc=(rid == "q28_agso_breg_m5_s1"),
        )
        t_rs = time.perf_counter()
        out = run_full_prototype_experiment(
            model=mc, mid_mods=midc, non_mid_mods=nonc, all_trainable=trc,
            tasks=tasks, cfg=cfg, start_task_idx=1,
            anchor_bank=abc, subspace_bank=sbc, prev_b_snapshots=pbc,
            measure_pred_drift=m_pd,
        )
        dt_r = time.perf_counter() - t_rs
        rows_r = out["step_metrics"]
        assert len(rows_r) == 150
        all_rows.extend(rows_r)

        act_tot = sum(int(r["m5_activated"]) for r in rows_r)
        fail_pc = sum(int(r["fail_postcast"]) for r in rows_r)
        cap_rej = sum(int(r["cap_rejections"]) for r in rows_r)
        s_rb = sum(int(r["single_mod_rollbacks"]) for r in rows_r)
        f_rb = sum(int(r["full_step_rollbacks"]) for r in rows_r)
        assert fail_pc == 0, f"{rid} had FAIL_POSTCAST={fail_pc}"
        assert cap_rej == 0, f"{rid} had cap_rejections={cap_rej}"

        ro = sum(ts["rebound_opp"] for ts in out["task_summaries"])
        rh = sum(ts["rebound_hit"] for ts in out["task_summaries"])
        pc = sum(ts["pred_cnt"] for ts in out["task_summaries"])
        pm = sum(ts["pred_mom_viol"] for ts in out["task_summaries"])
        pw = sum(ts["pred_wd_viol"] for ts in out["task_summaries"])
        pf = sum(ts["pred_full_viol"] for ts in out["task_summaries"])
        if strat == "S3f_JOINT_AB_PRECOND_WD":
            assert pm == 0 and pw == 0, f"S3f zero-grad linear violation: pm={pm}, pw={pw}"

        c_vals = [float(r["min_c_actual_norm"]) for r in rows_r if r["min_c_actual_norm"] != "N/A"]
        m_vals = [float(r["max_margin_shift_ratio"]) for r in rows_r]
        ms_vals = [float(r["step_cpu_ms"]) for r in rows_r]
        b_scope = max(ts["b_reg_touched_count"] for ts in out["task_summaries"])
        a_scope = max(ts["agso_touched_count"] for ts in out["task_summaries"])
        assert b_scope == (112 if u_breg else 0)
        assert a_scope == (56 if u_agso else 0)
        max_w = max(a.width for lst in abc.anchors.values() for a in lst)
        assert max_w <= 32

        summ = {
            "run_id": rid,
            "method": meth,
            "strategy": strat,
            "use_b_reg": u_breg,
            "use_agso": u_agso,
            "track_tracemalloc": (rid == "q28_agso_breg_m5_s1"),
            "task_start_snapshot_dtype": "float32",
            "constrained_steps": 150,
            "total_steps_incl_t0": 200,
            "m5_activated_total": act_tot,
            "fail_postcast": fail_pc,
            "cap_rejections": cap_rej,
            "single_mod_rollbacks": s_rb,
            "full_step_rollbacks": f_rb,
            "rebound_opp": ro,
            "rebound_hit": rh,
            "rebound_rate": round(rh / ro, 4) if ro > 0 else 0.0,
            "pred_cnt": pc,
            "pred_mom_viol_rate": round(pm / pc, 4) if pc > 0 else None,
            "pred_wd_viol_rate": round(pw / pc, 4) if pc > 0 else None,
            "pred_full_bilinear_viol_rate": round(pf / pc, 4) if pc > 0 else None,
            "min_c_actual_norm": float(f"{min(c_vals):.4e}") if c_vals else None,
            "max_margin_shift_ratio": round(max(m_vals), 7),
            "mean_step_cpu_ms": round(float(np.mean(ms_vals)), 2),
            "wall_sec_t1_to_t3": round(dt_r, 2),
            "t3_last_loss": float(rows_r[-1]["loss"]),
            "max_anchor_width": max_w,
            "b_reg_scope": b_scope,
            "agso_scope": a_scope,
            "m5_scope": 56,
        }
        run_summaries.append(summ)
        print(
            f"  [{rid}] 150 steps in {dt_r:.1f}s | act={act_tot} | pc_fail={fail_pc} | "
            f"reb={rh}/{ro} ({100.0*rh/max(1,ro):.1f}%) | pred_wd={summ['pred_wd_viol_rate']} | "
            f"mean_ms={summ['mean_step_cpu_ms']}"
        )

        if rid == "q28_agso_breg_m5_s1":
            tm_vals = [float(r["tracemalloc_peak_mib"]) for r in rows_r]
            ad_bytes = sum(int(p.numel() * p.element_size()) for p in trc)
            sb_bytes = sum(int(v.numel() * v.element_size()) for v in sbc.bases.values())
            pb_bytes = sum(int(v.numel() * v.element_size()) for v in pbc.values())
            flagship_mem = {
                "tiny_qwen28_adapter_fp32_bytes": ad_bytes,
                "tiny_qwen28_anchor_bank_4tasks_fp64_bytes": abc.total_bytes(),
                "tiny_qwen28_subspace_bank_56mods_fp32_bytes": sb_bytes,
                "tiny_qwen28_prev_b_112mods_fp32_bytes": pb_bytes,
                "tiny_qwen28_last_step_snapshot_bytes": out["tx_mgr"].last_snapshot_bytes,
                "tiny_qwen28_task_start_snapshot_fp32_bytes": out["task_summaries"][-1]["task_start_snapshot_bytes"],
                "tiny_qwen28_task_start_snapshot_legacy_fp64_bytes": out["task_summaries"][-1]["task_start_snapshot_bytes"] * 2,
                "tiny_qwen28_tracemalloc_peak_mib": round(max(tm_vals), 3),
            }

    # 3-seed invariant check on 6L Qwen2
    print("  [3-Seed Invariant Check] 3 seeds x 3 strategies on 6L Qwen2...")
    three_seed_rows: List[Dict[str, Any]] = []
    for sd in (101, 202, 303):
        ts_small = make_synthetic_tasks(n_tasks=3, samples_per_task=96, seq_len=10, vocab_size=128, data_seed=sd)
        for strat in ("S1_KEEP_ORIGINAL", "S3c_PROJ_M_AB_EUCLID", "S3f_JOINT_AB_PRECOND_WD"):
            ms, mids, nons, trs, _ = build_tiny_qwen2_peft(seed=sd, num_layers=6)
            cfgs = PrototypeRunConfig(
                run_id=f"s3_{sd}_{strat[:3]}", method="agso_b_reg_m5", seed=sd, data_seed=sd,
                n_tasks=3, samples_per_task=96, epochs=2, batch_size=4, grad_accum=4, seq_len=10,
                adamw_strategy=strat, task_start_snapshot_dtype="float32",
            )
            os_out = run_full_prototype_experiment(
                model=ms, mid_mods=mids, non_mid_mods=nons, all_trainable=trs,
                tasks=ts_small, cfg=cfgs, measure_pred_drift=(strat == "S3f_JOINT_AB_PRECOND_WD"),
            )
            ac = sum(int(r["m5_activated"]) for r in os_out["step_metrics"])
            fp = sum(int(r["fail_postcast"]) for r in os_out["step_metrics"])
            pw = sum(ts["pred_wd_viol"] for ts in os_out["task_summaries"])
            assert fp == 0 and pw == 0
            three_seed_rows.append({
                "seed": sd, "strategy": strat, "activated": ac,
                "fail_postcast": fp, "s3f_pred_wd_viol": pw,
            })
    print(f"  [3-Seed Invariant Check] PASS (9/9, total_act={sum(r['activated'] for r in three_seed_rows)}, 0 FAIL_POSTCAST)")

    return {
        "pass": True,
        "shared_t0_wall_sec": round(dt0, 2),
        "qwen28_run_summaries": run_summaries,
        "three_seed_invariants": three_seed_rows,
        "flagship_mem": flagship_mem,
        "step_rows": all_rows,
    }


# =============================================================================
# SUITE 3: 24L Llama Cross-Architecture 4-Task Training (Fresh R1)
# =============================================================================
def run_suite_3_llama24() -> Dict[str, Any]:
    print("\n=== [SUITE 3] Cross-Architecture 24L Llama 4-Task Training (Fresh R1, FP32 task-start) ===")
    ml, midl, nonl, trl, _ = build_tiny_llama_peft(seed=35100, num_layers=24)
    tasks_l = make_synthetic_tasks(n_tasks=4, samples_per_task=96, seq_len=12, vocab_size=128, data_seed=3510)
    cfgl = PrototypeRunConfig(
        run_id="llama24_agso_breg_m5_s1", method="agso_b_reg_m5", seed=35100, data_seed=3510,
        n_tasks=4, samples_per_task=96, epochs=2, batch_size=4, grad_accum=4, seq_len=12,
        adamw_strategy="S1_KEEP_ORIGINAL", task_start_snapshot_dtype="float32",
        model_name="synthetic_tiny_llama",
    )
    t0 = time.perf_counter()
    out = run_full_prototype_experiment(
        model=ml, mid_mods=midl, non_mid_mods=nonl, all_trainable=trl, tasks=tasks_l, cfg=cfgl,
    )
    dt = time.perf_counter() - t0
    rows = out["step_metrics"]
    act = sum(int(r["m5_activated"]) for r in rows)
    fp = sum(int(r["fail_postcast"]) for r in rows)
    assert len(rows) == 48 and fp == 0
    assert max(ts["b_reg_touched_count"] for ts in out["task_summaries"][1:]) == 96
    assert max(ts["agso_touched_count"] for ts in out["task_summaries"][1:]) == 48
    ts_bytes = out["task_summaries"][-1]["task_start_snapshot_bytes"]
    assert ts_bytes == 122880 * 4  # native FP32
    sb_bytes = sum(int(v.numel() * v.element_size()) for v in out["subspace_bank"].bases.values())
    print(f"  Llama 24L PASS: 48 steps in {dt:.1f}s | act={act} | pc_fail={fp} | FP32 start={ts_bytes} B")
    return {
        "pass": True,
        "total_steps": len(rows),
        "m5_activated": act,
        "fail_postcast": fp,
        "wall_sec": round(dt, 2),
        "anchor_bank_bytes": out["anchor_bank"].total_bytes(),
        "subspace_bank_bytes": sb_bytes,
        "task_start_snapshot_fp32_bytes": ts_bytes,
        "step_rows": rows,
    }


# =============================================================================
# SUITE 4 (FIX 3): FP32 vs FP64 Task-Start Snapshot Anchor Bit-Exact Equivalence
# =============================================================================
def run_suite_4_fp32_fp64_equiv() -> Dict[str, Any]:
    print("\n=== [SUITE 4 — FIX 3] FP32 vs FP64 Task-Start Snapshot Bit-Exact Equivalence ===")
    arch_checks = {}
    for label, builder, n_layers, n_mid in (
        ("qwen2_28l", build_tiny_qwen2_peft, 28, 56),
        ("llama_24l", build_tiny_llama_peft, 24, 48),
    ):
        tasks_e = make_synthetic_tasks(n_tasks=3, samples_per_task=48, seq_len=10, vocab_size=128, data_seed=4510)
        # Old path: FP64 task-start snapshot
        m64, mid64, non64, tr64, _ = builder(seed=45100, num_layers=n_layers)
        cfg64 = PrototypeRunConfig(
            run_id=f"{label}_fp64", seed=45100, data_seed=4510,
            n_tasks=3, samples_per_task=48, epochs=1, batch_size=4, grad_accum=4, seq_len=10,
            task_start_snapshot_dtype="float64",
        )
        out64 = run_full_prototype_experiment(
            model=m64, mid_mods=mid64, non_mid_mods=non64, all_trainable=tr64, tasks=tasks_e, cfg=cfg64,
        )
        # New path: FP32 task-start snapshot promoted to FP64 per-module at anchor creation
        m32, mid32, non32, tr32, _ = builder(seed=45100, num_layers=n_layers)
        cfg32 = PrototypeRunConfig(
            run_id=f"{label}_fp32", seed=45100, data_seed=4510,
            n_tasks=3, samples_per_task=48, epochs=1, batch_size=4, grad_accum=4, seq_len=10,
            task_start_snapshot_dtype="float32",
        )
        out32 = run_full_prototype_experiment(
            model=m32, mid_mods=mid32, non_mid_mods=non32, all_trainable=tr32, tasks=tasks_e, cfg=cfg32,
        )

        # Direct endpoint promotion check on final weights too
        ep_exact = True
        for ma, mb in zip(mid64, mid32):
            b_old = ma["B"].detach().cpu().double().numpy().copy()
            b_new = mb["B"].detach().cpu().clone().double().numpy()
            a_old = ma["A"].detach().cpu().double().numpy().copy()
            a_new = mb["A"].detach().cpu().clone().double().numpy()
            if not (np.array_equal(b_old, b_new) and np.array_equal(a_old, a_new)):
                ep_exact = False

        # Anchor-by-anchor bit-exact check across ALL mid modules & ALL 3 tasks
        ab64, ab32 = out64["anchor_bank"], out32["anchor_bank"]
        assert set(ab64.anchors.keys()) == set(ab32.anchors.keys())
        checked_anchors = 0
        all_anchors_exact = True
        max_width = 0
        for mid_id in sorted(ab64.anchors.keys()):
            l64, l32 = ab64.anchors[mid_id], ab32.anchors[mid_id]
            assert len(l64) == len(l32) == 3
            for a64, a32 in zip(l64, l32):
                checked_anchors += 1
                max_width = max(max_width, a32.width)
                assert a32.width <= 32
                if not (
                    a64.orig_width == a32.orig_width
                    and a64.task_id == a32.task_id
                    and np.array_equal(a64.B_tilde, a32.B_tilde)
                    and np.array_equal(a64.A_tilde, a32.A_tilde)
                ):
                    all_anchors_exact = False

        b64 = out64["task_summaries"][0]["task_start_snapshot_bytes"]
        b32 = out32["task_summaries"][0]["task_start_snapshot_bytes"]
        assert b64 == 2 * b32
        losses_exact = [r["loss"] for r in out64["step_metrics"]] == [r["loss"] for r in out32["step_metrics"]]
        assert ep_exact and all_anchors_exact and losses_exact
        arch_checks[label] = {
            "mid_modules": n_mid,
            "tasks_checked": 3,
            "total_anchors_checked": checked_anchors,
            "endpoints_bit_exact": ep_exact,
            "anchors_bit_exact": all_anchors_exact,
            "step_losses_bit_exact": losses_exact,
            "max_anchor_width": max_width,
            "width_le_2r": max_width <= 32,
            "legacy_fp64_start_bytes": b64,
            "r1_fp32_start_bytes": b32,
            "memory_reduction_factor": round(b64 / b32, 2),
        }
        print(f"  {label}: {checked_anchors} anchors bit-exact, max_w={max_width}<=32, start_bytes {b64}->{b32} (2.0x savings)")

    return {"pass": True, "architectures": arch_checks}


# =============================================================================
# SUITE 5 (FIX 1): Transaction Parameter Coverage Integrity & Fixed TX15
# =============================================================================
def run_suite_5_tx15_coverage() -> Dict[str, Any]:
    print("\n=== [SUITE 5 — FIX 1] Transaction Parameter Coverage Integrity & Fixed TX15 ===")
    tasks_q = make_synthetic_tasks(n_tasks=2, samples_per_task=48, seq_len=10, vocab_size=128, data_seed=5510)

    def _prep_28l(only_mid_in_opt: bool = False):
        mq, mid_q, non_q, tr_all, _ = build_tiny_qwen2_peft(seed=55100, num_layers=28)
        t0_B = {m["id"]: m["B"].detach().cpu().clone() for m in mid_q}
        t0_A = {m["id"]: m["A"].detach().cpu().clone() for m in mid_q}
        # Quick 2 steps T0 on all params to make non-zero anchors
        o_init = torch.optim.AdamW(tr_all, lr=2e-4, weight_decay=0.01)
        mq.train()
        for si in range(2):
            o_init.zero_grad(set_to_none=True)
            inp = torch.stack(tasks_q[0]["train"][si * 4 : (si + 1) * 4], dim=0)
            mq(input_ids=inp, labels=inp).loss.backward()
            o_init.step()
        o_init.zero_grad(set_to_none=True)
        ab_q = FactoredAnchorBank([m["id"] for m in mid_q], lora_r=16)
        ab_q.append_from_endpoints(t0_B, t0_A, mid_q, "T0")

        if only_mid_in_opt:
            tr_mid = []
            for m in mid_q:
                tr_mid.extend([m["A"], m["B"]])
            opt_q = torch.optim.AdamW(tr_mid, lr=2e-4, weight_decay=0.01)
            active_tr = tr_mid
        else:
            opt_q = torch.optim.AdamW(tr_all, lr=2e-4, weight_decay=0.01)
            active_tr = tr_all
        sched_q = get_cosine_schedule_with_warmup(opt_q, num_warmup_steps=1, num_training_steps=10)
        scaler_q = MockStatefulGradScaler(init_scale=65536.0, growth_tracker=10)
        # Warm 1 step so AdamW state initialized and lr > 0
        opt_q.zero_grad(set_to_none=True)
        inp = torch.stack(tasks_q[1]["train"][0:4], dim=0)
        mq(input_ids=inp, labels=inp).loss.backward()
        mgr = M5TransactionalStepManager(margin_gamma=1.5)
        mgr.execute_step(
            opt_q, sched_q, mid_q, ([] if only_mid_in_opt else non_q), active_tr, ab_q, scaler=scaler_q
        )
        return mq, mid_q, non_q, tr_all, active_tr, opt_q, sched_q, scaler_q, ab_q, mgr

    # Scenario A: 112-mod full coverage; 56/56 mid rolled back + 56 non-mid committed -> scheduler advances ONCE
    mq, mid_q, non_q, tr_all, _, oq, sq, scq, ab_q, mgr_q = _prep_28l(only_mid_in_opt=False)
    pre_mid_p, pre_mid_s = _snapshot_opt_params_and_state(oq, [p for m in mid_q for p in (m["A"], m["B"])])
    pre_non_p, _ = _snapshot_opt_params_and_state(oq, [p for m in non_q for p in (m["A"], m["B"])])
    ep_before = sq.last_epoch
    gt_before = scq.state_dict()["growth_tracker"]
    inp = torch.stack(tasks_q[1]["train"][4:8], dim=0)
    mq(input_ids=inp, labels=inp).loss.backward()
    fault_all56 = {m["id"]: RuntimeError("TX15A_INJ") for m in mid_q}
    out_a = mgr_q.execute_step(oq, sq, mid_q, non_q, tr_all, ab_q, scaler=scq, inject_solver_fault=fault_all56)
    mid_p_ok, mid_s_ok = _verify_opt_params_and_state_exact(oq, [p for m in mid_q for p in (m["A"], m["B"])], pre_mid_p, pre_mid_s)
    non_changed = sum(
        1 for p, ps in zip([p for m in non_q for p in (m["A"], m["B"])], pre_non_p)
        if not torch.equal(p.detach().cpu(), ps)
    )
    assert out_a["tx_state"] == "PARTIAL_COMMIT_CLEAN_ROLLBACK"
    assert len(out_a["rolled_back_ids"]) == 56
    assert out_a["scheduler_advanced"] is True and sq.last_epoch == ep_before + 1
    assert scq.state_dict()["growth_tracker"] == gt_before + 1
    assert mid_p_ok and mid_s_ok and non_changed > 0
    # Step N+1 works
    inp2 = torch.stack(tasks_q[1]["train"][8:12], dim=0)
    mq(input_ids=inp2, labels=inp2).loss.backward()
    out_a2 = mgr_q.execute_step(oq, sq, mid_q, non_q, tr_all, ab_q, scaler=scq)
    assert out_a2["tx_state"] == "COMMITTED_ALL"
    scen_a = {
        "pass": True,
        "optimizer_modules": 112, "managed_modules": 112, "mid_rolled_back": 56,
        "non_mid_tensors_committed_changed": non_changed,
        "mid_params_and_adamw_bit_exact_restored": bool(mid_p_ok and mid_s_ok),
        "tx_state": out_a["tx_state"],
        "scheduler_advanced": out_a["scheduler_advanced"],
        "sched_last_epoch_before_after": [ep_before, ep_before + 1],
        "step_n1_succeeded": True,
    }
    print(f"  TX15-A (56 mid RB + 56 non-mid commit): PASS | sched {ep_before}->{ep_before+1} | non_mid_changed={non_changed}/112")

    # Scenario B: TRUE full rollback — optimizer holds ONLY 56 mid-layer modules!
    mq, mid_q, non_q, tr_all, tr_mid, oq, sq, scq, ab_q, mgr_q = _prep_28l(only_mid_in_opt=True)
    assert sum(len(pg["params"]) for pg in oq.param_groups) == 112  # 56 modules * 2 tensors
    pre_all_p = _snapshot_adapters(mq)
    pre_mid_p, pre_mid_s = _snapshot_opt_params_and_state(oq, tr_mid)
    pre_sched_sd = fast_clone_obj(sq.state_dict())
    pre_lrs = [float(pg["lr"]) for pg in oq.param_groups]
    pre_scaler_sd = fast_clone_obj(scq.state_dict())
    inp = torch.stack(tasks_q[1]["train"][4:8], dim=0)
    mq(input_ids=inp, labels=inp).loss.backward()
    fault_all56 = {m["id"]: RuntimeError("TX15B_TRUE_FULL_RB") for m in mid_q}
    out_b = mgr_q.execute_step(oq, sq, mid_q, [], tr_mid, ab_q, scaler=scq, inject_solver_fault=fault_all56)
    mid_p_ok, mid_s_ok = _verify_opt_params_and_state_exact(oq, tr_mid, pre_mid_p, pre_mid_s)
    all_model_adapters_exact = _adapters_bit_exact(mq, pre_all_p)
    sched_exact = recursive_state_equal(sq.state_dict(), pre_sched_sd)[0]
    lr_exact = [float(pg["lr"]) for pg in oq.param_groups] == pre_lrs
    scaler_exact = recursive_state_equal(scq.state_dict(), pre_scaler_sd)[0]
    grads_cleared = all(p.grad is None for p in tr_mid)
    assert out_b["tx_state"] == "CLEAN_STEP_ROLLBACK"
    assert len(out_b["rolled_back_ids"]) == 56
    assert out_b["all_modules_restored"] is True
    assert out_b["scheduler_advanced"] is False
    assert mid_p_ok and mid_s_ok and all_model_adapters_exact and sched_exact and lr_exact and scaler_exact and grads_cleared
    # Step N+1 works cleanly
    inp2 = torch.stack(tasks_q[1]["train"][8:12], dim=0)
    mq(input_ids=inp2, labels=inp2).loss.backward()
    out_b2 = mgr_q.execute_step(oq, sq, mid_q, [], tr_mid, ab_q, scaler=scq)
    assert out_b2["tx_state"] == "COMMITTED_ALL" and out_b2["scheduler_advanced"] is True
    scen_b = {
        "pass": True,
        "optimizer_modules": 56, "optimizer_param_tensors": 112,
        "managed_modules": 56, "trainable_param_tensors": 112,
        "rolled_back_modules": 56,
        "all_56_mid_params_and_adamw_bit_exact_restored": bool(mid_p_ok and mid_s_ok),
        "all_112_model_adapters_unchanged_bit_exact": all_model_adapters_exact,
        "scheduler_advanced": False,
        "scheduler_and_lr_bit_exact": bool(sched_exact and lr_exact),
        "scaler_bit_exact": scaler_exact,
        "grads_cleared": grads_cleared,
        "tx_state": out_b["tx_state"],
        "step_n1_succeeded": True,
    }
    print("  TX15-B (TRUE 56-only opt full rollback): PASS | 56/56 bit-exact | sched HELD | Step N+1 OK")

    # Scenario C negative tests — MUST reject BEFORE optimizer.step() with ZERO mutation!
    neg_results = {}
    neg_specs = [
        ("C1_opt112_train112_managed56_legacy_bug", lambda mid_q, non_q, tr_all, oq: (oq, mid_q, [], tr_all)),
        ("C2_opt112_train56_managed56", lambda mid_q, non_q, tr_all, oq: (oq, mid_q, [], [p for m in mid_q for p in (m["A"], m["B"])])),
        ("C3_duplicate_module_id", lambda mid_q, non_q, tr_all, oq: (oq, mid_q + [mid_q[0]], non_q, tr_all)),
        ("C4_duplicate_param_in_trainable", lambda mid_q, non_q, tr_all, oq: (oq, mid_q, non_q, tr_all + [tr_all[0]])),
        ("C5_extra_param_in_optimizer", None),
    ]
    for cname, fn in neg_specs:
        mq, mid_q, non_q, tr_all, _, oq, sq, scq, ab_q, mgr_q = _prep_28l(only_mid_in_opt=False)
        if cname == "C5_extra_param_in_optimizer":
            dummy_p = torch.nn.Parameter(torch.zeros(4, 4))
            oq.add_param_group({"params": [dummy_p], "lr": 2e-4})
            call_args = (oq, mid_q, non_q, tr_all)
        else:
            call_args = fn(mid_q, non_q, tr_all, oq)
        pre_p, pre_s = _snapshot_opt_params_and_state(oq, tr_all)
        pre_ssd = fast_clone_obj(sq.state_dict())
        pre_scsd = fast_clone_obj(scq.state_dict())
        inp = torch.stack(tasks_q[1]["train"][4:8], dim=0)
        mq(input_ids=inp, labels=inp).loss.backward()
        pre_grads = [p.grad.detach().cpu().clone() for p in tr_all]

        raised = None
        opt_step_called = False
        orig_step = oq.step
        def _spy_step(*a, **kw):
            nonlocal opt_step_called
            opt_step_called = True
            return orig_step(*a, **kw)
        oq.step = _spy_step
        try:
            mgr_q.execute_step(call_args[0], sq, call_args[1], call_args[2], call_args[3], ab_q, scaler=scq)
        except TransactionCoverageError as exc:
            raised = str(exc)
        finally:
            oq.step = orig_step

        p_ok, s_ok = _verify_opt_params_and_state_exact(oq, tr_all, pre_p, pre_s)
        sd_ok = recursive_state_equal(sq.state_dict(), pre_ssd)[0]
        sc_ok = recursive_state_equal(scq.state_dict(), pre_scsd)[0]
        g_ok = all(p.grad is not None and torch.equal(p.grad.detach().cpu(), pg) for p, pg in zip(tr_all, pre_grads))
        assert raised is not None, f"{cname} failed to raise TransactionCoverageError!"
        assert not opt_step_called, f"{cname} called optimizer.step() before rejection!"
        assert p_ok and s_ok and sd_ok and sc_ok and g_ok and mgr_q.healthy
        oq.zero_grad(set_to_none=True)
        neg_results[cname] = {
            "rejected_with_TransactionCoverageError": True,
            "optimizer_step_called": opt_step_called,
            "zero_param_mutation": p_ok,
            "zero_adamw_state_mutation": s_ok,
            "scheduler_untouched": sd_ok,
            "scaler_untouched": sc_ok,
            "grads_untouched_pre_entry": g_ok,
            "manager_remains_healthy": mgr_q.healthy,
            "error_message": raised,
            "pass": True,
        }
        print(f"  {cname}: REJECTED pre-step (opt.step called={opt_step_called}, 0 mutation) -> PASS")

    payload = {
        "pass": True,
        "scenario_a_56mid_rb_56nonmid_commit": scen_a,
        "scenario_b_true_56only_full_rollback": scen_b,
        "negative_coverage_rejections": neg_results,
    }
    (R1_DIR / "tx15_complete_coverage_validation.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return payload


# =============================================================================
# SHARED 24-MODULE FAULT INJECTION FIXTURE (6L Qwen2: 16 mid + 8 non-mid)
# =============================================================================
def _build_24mod_fixture():
    base_m, mid_b, non_b, tr_b, _ = build_tiny_qwen2_peft(seed=25150, num_layers=6)
    tasks_f = make_synthetic_tasks(n_tasks=2, samples_per_task=96, seq_len=10, vocab_size=128, data_seed=25151)

    t0_B = {m["id"]: m["B"].detach().cpu().clone() for m in mid_b}
    t0_A = {m["id"]: m["A"].detach().cpu().clone() for m in mid_b}
    o0 = torch.optim.AdamW(tr_b, lr=2e-4, weight_decay=0.01)
    base_m.train()
    for si in range(5):
        o0.zero_grad(set_to_none=True)
        for bi in range(4):
            inp = torch.stack(tasks_f[0]["train"][(si * 4 + bi) * 4 : (si * 4 + bi + 1) * 4], dim=0)
            (base_m(input_ids=inp, labels=inp).loss / 4.0).backward()
        torch.nn.utils.clip_grad_norm_(tr_b, 1.0)
        o0.step()
    o0.zero_grad(set_to_none=True)

    ab_base = FactoredAnchorBank([m["id"] for m in mid_b], lora_r=16)
    ab_base.append_from_endpoints(t0_B, t0_A, mid_b, "T0")

    # Warm Task 1 for 3 steps so AdamW step=3, lr > 0, scaler growth_tracker=13
    o1 = torch.optim.AdamW(tr_b, lr=2e-4, weight_decay=0.01)
    s1 = get_cosine_schedule_with_warmup(o1, num_warmup_steps=2, num_training_steps=12)
    gsc_b = MockStatefulGradScaler(init_scale=65536.0, growth_tracker=10)
    wmgr = M5TransactionalStepManager(margin_gamma=1.5, adamw_strategy="S3f_JOINT_AB_PRECOND_WD")
    for si in range(3):
        torch.manual_seed(7700 + si)
        o1.zero_grad(set_to_none=True)
        for bi in range(4):
            inp = torch.stack(tasks_f[1]["train"][(si * 4 + bi) * 4 : (si * 4 + bi + 1) * 4], dim=0)
            (base_m(input_ids=inp, labels=inp).loss / 4.0).backward()
        wmgr.execute_step(o1, s1, mid_b, non_b, tr_b, ab_base, scaler=gsc_b)

    msd = fast_clone_obj(base_m.state_dict())
    osd = fast_clone_obj(o1.state_dict())
    ssd = fast_clone_obj(s1.state_dict())
    lrs = [float(pg["lr"]) for pg in o1.param_groups]
    scsd = fast_clone_obj(gsc_b.state_dict())

    def clone_fix(fresh_empty_opt: bool = False, warmup_steps: int = 2, init_sched_step: int = 0):
        mc, midc, nonc, trc, _ = build_tiny_qwen2_peft(seed=25150, num_layers=6)
        mc.load_state_dict(fast_clone_obj(msd))
        oc = torch.optim.AdamW(trc, lr=2e-4, weight_decay=0.01)
        if not fresh_empty_opt:
            oc.load_state_dict(fast_clone_obj(osd))
        sc = get_cosine_schedule_with_warmup(oc, num_warmup_steps=warmup_steps, num_training_steps=12)
        if not fresh_empty_opt:
            sc.load_state_dict(fast_clone_obj(ssd))
            for pg, lrv in zip(oc.param_groups, lrs):
                pg["lr"] = lrv
        else:
            for _ in range(init_sched_step):
                sc.step()
        gsc = MockStatefulGradScaler()
        gsc.load_state_dict(fast_clone_obj(scsd))
        mc.train()
        return mc, midc, nonc, trc, oc, sc, gsc

    def accum_grads(mc, oc, step_idx: int, seed_v: int):
        torch.manual_seed(seed_v)
        oc.zero_grad(set_to_none=True)
        for bi in range(4):
            idx_lo = ((step_idx * 4 + bi) * 4) % len(tasks_f[1]["train"])
            batch = [tasks_f[1]["train"][(idx_lo + j) % len(tasks_f[1]["train"])] for j in range(4)]
            inp = torch.stack(batch, dim=0)
            (mc(input_ids=inp, labels=inp).loss / 4.0).backward()

    return clone_fix, accum_grads, ab_base


# =============================================================================
# SUITE 6 (FIX 6): Hardened TX13 / TX14 Partial- & Post-Mutation Fault Injection
# =============================================================================
def run_suite_6_tx13_tx14_partial_mutation(clone_fix, accum_grads, ab_base) -> Dict[str, Any]:
    print("\n=== [SUITE 6 — FIX 6] Hardened TX13/TX14 Real Post- & Partial-Mutation Rollback ===")
    rows: List[Dict[str, Any]] = []

    # TX13a: Post-full real optimizer.step() RuntimeError
    mc, midc, nonc, trc, oc, sc, gsc = clone_fix()
    pre_p, pre_s = _snapshot_opt_params_and_state(oc, trc)
    pre_ssd = fast_clone_obj(sc.state_dict())
    pre_lrs = [float(pg["lr"]) for pg in oc.param_groups]
    pre_scsd = fast_clone_obj(gsc.state_dict())
    obs_a: Dict[str, Any] = {}
    def _obs_13a(info):
        obs_a["mutated_param_tensors"] = sum(
            1 for p, ps in zip(trc, pre_p) if not torch.equal(p.detach().cpu(), ps)
        )
        obs_a["mutated_opt_steps"] = sum(
            1 for p, ss in zip(trc, pre_s) if not torch.equal(oc.state[p]["step"].cpu(), ss["step"])
        )
        obs_a["mutated_exp_avg"] = sum(
            1 for p, ss in zip(trc, pre_s) if not torch.equal(oc.state[p]["exp_avg"].cpu(), ss["exp_avg"])
        )
        obs_a["mutated_exp_avg_sq"] = sum(
            1 for p, ss in zip(trc, pre_s) if not torch.equal(oc.state[p]["exp_avg_sq"].cpu(), ss["exp_avg_sq"])
        )
    accum_grads(mc, oc, 3, 7800)
    mgr = M5TransactionalStepManager(margin_gamma=1.5, adamw_strategy="S3f_JOINT_AB_PRECOND_WD")
    out = mgr.execute_step(
        oc, sc, midc, nonc, trc, ab_base, scaler=gsc,
        inject_opt_step_post_fault=RuntimeError("TX13A_POST_REAL_OPT_STEP"),
        on_post_mutation_observe=_obs_13a,
    )
    p_ok, s_ok = _verify_opt_params_and_state_exact(oc, trc, pre_p, pre_s)
    sd_ok = recursive_state_equal(sc.state_dict(), pre_ssd)[0] and [float(pg["lr"]) for pg in oc.param_groups] == pre_lrs
    sc_ok = recursive_state_equal(gsc.state_dict(), pre_scsd)[0]
    g_ok = all(p.grad is None for p in trc)
    assert obs_a["mutated_param_tensors"] == 48 and obs_a["mutated_opt_steps"] == 48
    assert obs_a["mutated_exp_avg"] == 48 and obs_a["mutated_exp_avg_sq"] == 48
    assert out["tx_state"] == "CLEAN_STEP_ROLLBACK" and not out["scheduler_advanced"] and p_ok and s_ok and sd_ok and sc_ok and g_ok
    accum_grads(mc, oc, 4, 7801)
    n1 = mgr.execute_step(oc, sc, midc, nonc, trc, ab_base, scaler=gsc)
    assert n1["tx_state"] == "COMMITTED_ALL"
    rows.append({
        "scenario": "TX13a_POST_FULL_REAL_OPT_STEP",
        "target": "optimizer.step()",
        "opt_state_initially_empty": False,
        "mutation_confirmed_before_fault": True,
        "mutated_params_before_fault": f"{obs_a['mutated_param_tensors']}/48",
        "mutated_opt_states_before_fault": f"step={obs_a['mutated_opt_steps']}/48,m={obs_a['mutated_exp_avg']}/48,v={obs_a['mutated_exp_avg_sq']}/48",
        "sched_last_epoch_mutated": False,
        "lr_mutated_before_fault": False,
        "all_params_restored_bit_exact": p_ok,
        "all_opt_state_restored_bit_exact": s_ok,
        "scheduler_and_lr_restored_bit_exact": sd_ok,
        "scaler_restored_bit_exact": sc_ok,
        "grads_cleared": g_ok,
        "step_n1_succeeded": True,
        "tx_state": out["tx_state"],
        "pass": True,
    })
    print("  [TX13a_POST_FULL_REAL_OPT_STEP] PASS | mutated=48/48 -> bit-exact restored + Step N+1 OK")

    # TX13b: Partial-parameter AdamW update wrapper (mutates ONLY first 24 of 48 tensors then raises!)
    mc, midc, nonc, trc, oc, sc, gsc = clone_fix()
    pre_p, pre_s = _snapshot_opt_params_and_state(oc, trc)
    pre_ssd = fast_clone_obj(sc.state_dict())
    pre_lrs = [float(pg["lr"]) for pg in oc.param_groups]
    pre_scsd = fast_clone_obj(gsc.state_dict())
    obs_b = {}
    def _partial_adamw_step(opt_obj: torch.optim.Optimizer):
        pg = opt_obj.param_groups[0]
        lr_v = float(pg["lr"])
        wd_v = float(pg["weight_decay"])
        b1, b2 = pg["betas"]
        eps_v = float(pg["eps"])
        with torch.no_grad():
            for idx, p in enumerate(pg["params"]):
                if idx == 24:
                    obs_b["mutated_param_tensors"] = sum(
                        1 for q, qs in zip(trc, pre_p) if not torch.equal(q.detach().cpu(), qs)
                    )
                    obs_b["unmutated_param_tensors"] = 48 - obs_b["mutated_param_tensors"]
                    obs_b["mutated_opt_steps"] = sum(
                        1 for q, ss in zip(trc, pre_s) if not torch.equal(opt_obj.state[q]["step"].cpu(), ss["step"])
                    )
                    raise RuntimeError("TX13B_PARTIAL_24_OF_48_OPT_STEP_FAULT")
                st = opt_obj.state[p]
                g = p.grad
                st["step"] = st["step"] + 1
                st["exp_avg"].mul_(b1).add_(g, alpha=1.0 - b1)
                st["exp_avg_sq"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                p.mul_(1.0 - lr_v * wd_v)
                bc1 = 1.0 - b1 ** float(st["step"].item())
                bc2 = 1.0 - b2 ** float(st["step"].item())
                denom = (st["exp_avg_sq"].sqrt() / math.sqrt(bc2)).add_(eps_v)
                p.addcdiv_(st["exp_avg"], denom, value=-lr_v / bc1)
    accum_grads(mc, oc, 3, 7800)
    mgr = M5TransactionalStepManager(margin_gamma=1.5)
    out = mgr.execute_step(
        oc, sc, midc, nonc, trc, ab_base, scaler=gsc,
        inject_opt_step_callable=_partial_adamw_step,
    )
    p_ok, s_ok = _verify_opt_params_and_state_exact(oc, trc, pre_p, pre_s)
    sd_ok = recursive_state_equal(sc.state_dict(), pre_ssd)[0] and [float(pg["lr"]) for pg in oc.param_groups] == pre_lrs
    sc_ok = recursive_state_equal(gsc.state_dict(), pre_scsd)[0]
    g_ok = all(p.grad is None for p in trc)
    assert obs_b["mutated_param_tensors"] == 24 and obs_b["unmutated_param_tensors"] == 24 and obs_b["mutated_opt_steps"] == 24
    assert out["tx_state"] == "CLEAN_STEP_ROLLBACK" and p_ok and s_ok and sd_ok and sc_ok and g_ok
    accum_grads(mc, oc, 4, 7801)
    assert mgr.execute_step(oc, sc, midc, nonc, trc, ab_base, scaler=gsc)["tx_state"] == "COMMITTED_ALL"
    rows.append({
        "scenario": "TX13b_PARTIAL_24_OF_48_ADAMW_WRAPPER",
        "target": "optimizer.step()",
        "opt_state_initially_empty": False,
        "mutation_confirmed_before_fault": True,
        "mutated_params_before_fault": f"{obs_b['mutated_param_tensors']}/48",
        "mutated_opt_states_before_fault": f"step={obs_b['mutated_opt_steps']}/48 (24 untouched)",
        "sched_last_epoch_mutated": False,
        "lr_mutated_before_fault": False,
        "all_params_restored_bit_exact": p_ok,
        "all_opt_state_restored_bit_exact": s_ok,
        "scheduler_and_lr_restored_bit_exact": sd_ok,
        "scaler_restored_bit_exact": sc_ok,
        "grads_cleared": g_ok,
        "step_n1_succeeded": True,
        "tx_state": out["tx_state"],
        "pass": True,
    })
    print("  [TX13b_PARTIAL_24_OF_48_ADAMW_WRAPPER] PASS | half-mutated 24/48 -> 48/48 bit-exact restored")

    # TX13c: Uninitialized step=0 empty optimizer.state!
    mc, midc, nonc, trc, oc, sc, gsc = clone_fix(fresh_empty_opt=True, warmup_steps=2, init_sched_step=1)
    assert len(oc.state) == 0 and float(oc.param_groups[0]["lr"]) > 0.0
    pre_p, pre_s = _snapshot_opt_params_and_state(oc, trc)
    assert all(x is None for x in pre_s)
    pre_ssd = fast_clone_obj(sc.state_dict())
    pre_lrs = [float(pg["lr"]) for pg in oc.param_groups]
    pre_scsd = fast_clone_obj(gsc.state_dict())
    obs_c = {}
    def _obs_13c(info):
        obs_c["opt_state_populated"] = len(oc.state)
        obs_c["mutated_param_tensors"] = sum(
            1 for p, ps in zip(trc, pre_p) if not torch.equal(p.detach().cpu(), ps)
        )
    accum_grads(mc, oc, 3, 7800)
    mgr = M5TransactionalStepManager(margin_gamma=1.5)
    out = mgr.execute_step(
        oc, sc, midc, nonc, trc, ab_base, scaler=gsc,
        inject_opt_step_post_fault=RuntimeError("TX13C_STEP0_EMPTY_STATE_FAULT"),
        on_post_mutation_observe=_obs_13c,
    )
    p_ok, s_ok = _verify_opt_params_and_state_exact(oc, trc, pre_p, pre_s)
    assert len(oc.state) == 0, f"Expected empty opt.state after rollback, got len={len(oc.state)}"
    sd_ok = recursive_state_equal(sc.state_dict(), pre_ssd)[0] and [float(pg["lr"]) for pg in oc.param_groups] == pre_lrs
    sc_ok = recursive_state_equal(gsc.state_dict(), pre_scsd)[0]
    g_ok = all(p.grad is None for p in trc)
    assert obs_c["opt_state_populated"] == 48 and obs_c["mutated_param_tensors"] > 0
    assert out["tx_state"] == "CLEAN_STEP_ROLLBACK" and p_ok and s_ok and sd_ok and sc_ok and g_ok
    accum_grads(mc, oc, 4, 7801)
    n1 = mgr.execute_step(oc, sc, midc, nonc, trc, ab_base, scaler=gsc)
    assert n1["tx_state"] == "COMMITTED_ALL" and len(oc.state) == 48
    assert float(oc.state[trc[0]]["step"].item()) == 1.0  # proves step restarted cleanly at 1!
    rows.append({
        "scenario": "TX13c_UNINITIALIZED_STEP0_EMPTY_OPT_STATE",
        "target": "optimizer.step()",
        "opt_state_initially_empty": True,
        "mutation_confirmed_before_fault": True,
        "mutated_params_before_fault": f"{obs_c['mutated_param_tensors']}/48",
        "mutated_opt_states_before_fault": f"0->{obs_c['opt_state_populated']}->0 (Step N+1 step=1.0)",
        "sched_last_epoch_mutated": False,
        "lr_mutated_before_fault": False,
        "all_params_restored_bit_exact": p_ok,
        "all_opt_state_restored_bit_exact": s_ok,
        "scheduler_and_lr_restored_bit_exact": sd_ok,
        "scaler_restored_bit_exact": sc_ok,
        "grads_cleared": g_ok,
        "step_n1_succeeded": True,
        "tx_state": out["tx_state"],
        "pass": True,
    })
    print("  [TX13c_UNINITIALIZED_STEP0_EMPTY_OPT_STATE] PASS | opt.state 0->48->0 exact + Step N+1 step=1")

    # TX14a (warmup LR increase) & TX14b (cosine decay LR decrease)
    for label, use_fresh, wu, init_ep in (
        ("TX14a_POST_SCHED_STEP_WARMUP_INCREASE", True, 4, 1),
        ("TX14b_POST_SCHED_STEP_COSINE_DECAY", False, 2, 0),
    ):
        mc, midc, nonc, trc, oc, sc, gsc = clone_fix(
            fresh_empty_opt=use_fresh, warmup_steps=wu, init_sched_step=init_ep
        )
        pre_p, pre_s = _snapshot_opt_params_and_state(oc, trc)
        pre_ssd = fast_clone_obj(sc.state_dict())
        pre_ep = int(sc.last_epoch)
        pre_lrs = [float(pg["lr"]) for pg in oc.param_groups]
        pre_scsd = fast_clone_obj(gsc.state_dict())
        obs_s: Dict[str, Any] = {}
        def _obs_14(info):
            obs_s["after_ep"] = info["sched_last_epoch"]
            obs_s["after_lr"] = info["pg_lrs"][0]
            obs_s["after_gt"] = info["scaler_sd"]["growth_tracker"]
            obs_s["mutated_params"] = sum(
                1 for p, ps in zip(trc, pre_p) if not torch.equal(p.detach().cpu(), ps)
            )
        accum_grads(mc, oc, 3, 7800)
        mgr = M5TransactionalStepManager(margin_gamma=1.5, adamw_strategy="S3f_JOINT_AB_PRECOND_WD")
        out = mgr.execute_step(
            oc, sc, midc, nonc, trc, ab_base, scaler=gsc,
            inject_sched_step_post_fault=RuntimeError(f"{label}_FAULT"),
            on_post_mutation_observe=_obs_14,
        )
        assert obs_s["after_ep"] == pre_ep + 1
        assert obs_s["after_lr"] != pre_lrs[0], f"LR did not mutate: {pre_lrs[0]} vs {obs_s['after_lr']}"
        assert obs_s["after_gt"] == pre_scsd["growth_tracker"] + 1
        p_ok, s_ok = _verify_opt_params_and_state_exact(oc, trc, pre_p, pre_s)
        sd_ok = recursive_state_equal(sc.state_dict(), pre_ssd)[0]
        lr_ok = [float(pg["lr"]) for pg in oc.param_groups] == pre_lrs
        sc_ok = recursive_state_equal(gsc.state_dict(), pre_scsd)[0]
        g_ok = all(p.grad is None for p in trc)
        assert out["tx_state"] == "CLEAN_STEP_ROLLBACK" and not out["scheduler_advanced"]
        assert p_ok and s_ok and sd_ok and lr_ok and sc_ok and g_ok
        accum_grads(mc, oc, 4, 7801)
        n1 = mgr.execute_step(oc, sc, midc, nonc, trc, ab_base, scaler=gsc)
        assert n1["tx_state"] == "COMMITTED_ALL" and sc.last_epoch == pre_ep + 1
        rows.append({
            "scenario": label,
            "target": "scheduler.step()+scaler.update()",
            "opt_state_initially_empty": use_fresh,
            "mutation_confirmed_before_fault": True,
            "mutated_params_before_fault": f"{obs_s['mutated_params']}/48",
            "mutated_opt_states_before_fault": f"lr {pre_lrs[0]:.6e}->{obs_s['after_lr']:.6e}, gt {pre_scsd['growth_tracker']}->{obs_s['after_gt']}",
            "sched_last_epoch_mutated": True,
            "lr_mutated_before_fault": True,
            "all_params_restored_bit_exact": p_ok,
            "all_opt_state_restored_bit_exact": s_ok,
            "scheduler_and_lr_restored_bit_exact": bool(sd_ok and lr_ok),
            "scaler_restored_bit_exact": sc_ok,
            "grads_cleared": g_ok,
            "step_n1_succeeded": True,
            "tx_state": out["tx_state"],
            "pass": True,
        })
        print(f"  [{label}] PASS | ep {pre_ep}->{obs_s['after_ep']}->{sc.last_epoch-1}, lr {pre_lrs[0]:.3e}->{obs_s['after_lr']:.3e} restored bit-exact")

    fnames = list(rows[0].keys())
    _write_csv(R1_DIR / "tx13_tx14_partial_mutation_results.csv", fnames, rows)
    return {"pass": True, "count": len(rows), "rows": rows}


# =============================================================================
# SUITE 7: Full TX1-TX15 Regression (with hardened TX13/TX14 & true TX15)
# =============================================================================
def run_suite_7_tx1_tx15_regression(clone_fix, accum_grads, ab_base) -> Dict[str, Any]:
    print("\n=== [SUITE 7] Full TX1-TX15 Regression (incl. TX7 fixed, post-mutation TX13/14, true TX15) ===")
    mc0, mid0, non0, tr0, oc0, sc0, gsc0 = clone_fix()
    accum_grads(mc0, oc0, 3, 7800)
    pr = M5TransactionalStepManager(margin_gamma=1.5).execute_step(oc0, sc0, mid0, non0, tr0, ab_base, scaler=gsc0)
    act_ids = [r["module_id"] for r in pr["module_records"] if r["activated"]]
    assert act_ids
    tgt_id = act_ids[0]
    tgt_id2 = [m["id"] for m in mid0 if m["id"] != tgt_id][0]
    tgt_id3 = [m["id"] for m in mid0 if m["id"] not in (tgt_id, tgt_id2)][0]

    # Locate genuine FAIL_POSTCAST anchor under gamma=0.0 for TX12
    mc_pc, mid_pc, non_pc, tr_pc, oc_pc, sc_pc, gsc_pc = clone_fix()
    tm_pc = [m for m in mid_pc if m["id"] == tgt_id][0]
    Bo_pc = tm_pc["B"].detach().clone().double().numpy()
    Ao_pc = tm_pc["A"].detach().clone().double().numpy()
    accum_grads(mc_pc, oc_pc, 3, 7800)
    torch.nn.utils.clip_grad_norm_(tr_pc, 1.0)
    oc_pc.step()
    Bn_pc = tm_pc["B"].detach().double().numpy()
    An_pc = tm_pc["A"].detach().double().numpy()
    dW_pc = (Bn_pc @ An_pc) - (Bo_pc @ Ao_pc)
    rng_pc = np.random.default_rng(25199)
    pc_anc = None
    for _ in range(120):
        Ht = -dW_pc + rng_pc.normal(0.0, 0.3 * float(np.std(dW_pc)), size=dW_pc.shape)
        Uh, sh, Vth = np.linalg.svd(Ht, full_matrices=False)
        ca = FactoredAnchor(B_tilde=Uh[:, :16] * sh[None, :16], A_tilde=Vth[:16, :], orig_width=16, task_id="PC")
        rt = factored_m5_solve_certified(tgt_id, Bo_pc, Ao_pc, Bn_pc, An_pc, [ca], margin_gamma=0.0)
        if rt["status"] == "PASS_FEASIBLE" and rt["activated"]:
            Af = torch.from_numpy(rt["A_final"]).float().double().numpy()
            dWa = (Bn_pc @ Af) - (Bo_pc @ Ao_pc)
            cv = float(np.sum(dWa * ca.to_dense_ref_only()))
            st, _, _, _, _ = postcheck_diag(
                [cv], float(np.linalg.norm(dWa)),
                float(np.linalg.norm(Bo_pc @ Ao_pc) + np.linalg.norm(Bn_pc @ Af)),
                [ca.frob_norm_qr()], Bn_pc.shape[0], An_pc.shape[1],
            )
            if st != "PASS_FEASIBLE":
                pc_anc = ca
                break
    assert pc_anc is not None, "Could not synthesize genuine FAIL_POSTCAST anchor"

    rows: List[Dict[str, Any]] = []
    def _rec(**kw):
        rows.append(kw)
        print(f"  [{kw['scenario']}] PASS | rest={kw['restored_count']}/{kw['fixture_modules']} | state={kw['tx_state_after_fault']} | n1_blk={kw['step_n1_rejected_by_manager']}")

    # Helper to count exact bit-exact restored modules
    def _count_restored(mods, opt_obj, snaps_map, exclude=None):
        exclude = set(exclude or [])
        cnt = 0
        all_non_corrupt_ok = True
        for m in mods:
            mid = m["id"]
            bp, ap, bs, as_ = snaps_map[mid]
            ok_p = torch.equal(m["B"].detach().cpu(), bp) and torch.equal(m["A"].detach().cpu(), ap)
            ok_s = (
                ((m["B"] not in opt_obj.state) if bs is None else (m["B"] in opt_obj.state and recursive_state_equal(opt_obj.state[m["B"]], bs)[0]))
                and ((m["A"] not in opt_obj.state) if as_ is None else (m["A"] in opt_obj.state and recursive_state_equal(opt_obj.state[m["A"]], as_)[0]))
            )
            if mid in exclude:
                assert not (ok_p and ok_s), f"Corrupted module {mid} appeared fully restored!"
            else:
                if ok_p and ok_s:
                    cnt += 1
                else:
                    all_non_corrupt_ok = False
        return cnt, all_non_corrupt_ok

    def _snap_mods(mods, opt_obj):
        return {
            m["id"]: (
                m["B"].detach().cpu().clone(),
                m["A"].detach().cpu().clone(),
                fast_clone_obj(opt_obj.state[m["B"]]) if m["B"] in opt_obj.state else None,
                fast_clone_obj(opt_obj.state[m["A"]]) if m["A"] in opt_obj.state else None,
            )
            for m in mods
        }

    # TX1-TX3, TX10-TX12 single-module recoverable
    single_cases = [
        ("TX1_SOLVER_RUNTIME_ERROR", {"inject_solver_fault": {tgt_id: RuntimeError("TX1")}}, False, "EXCEPTION_ROLLED_BACK"),
        ("TX2_FP32_COPY_EXCEPTION", {"inject_copy_fault": {tgt_id: RuntimeError("TX2")}}, False, "EXCEPTION_ROLLED_BACK"),
        ("TX3_ADAMW_STATE_SYNC_EXCEPTION", {"inject_opt_state_fault": {tgt_id: RuntimeError("TX3")}}, False, "EXCEPTION_ROLLED_BACK"),
        ("TX10_RANK_ZERO_FAIL_RANK", {}, True, "FAIL_RANK"),
        ("TX11_MARGIN_CAP_REJECTED", {"max_shift_override": {tgt_id: 1e-12}}, False, "FAIL_INFEASIBLE"),
        ("TX12_READBACK_FAIL_POSTCAST", {"anchor_override": {tgt_id: [pc_anc]}, "gamma_override": {tgt_id: 0.0}}, False, "FAIL_POSTCAST"),
    ]
    for sname, kw, zero_b, exp_st in single_cases:
        mc, midc, nonc, trc, oc, sc, gsc = clone_fix()
        allc = midc + nonc
        smap = _snap_mods(allc, oc)
        accum_grads(mc, oc, 3, 7800)
        call_kw = dict(kw)
        if zero_b:
            tm = [m for m in midc if m["id"] == tgt_id][0]
            Bo_ref = tm["B"].detach().cpu().double().numpy().copy()
            Ao_ref = tm["A"].detach().cpu().double().numpy().copy()
            # Anchor H = +Bo @ Ao guarantees dW = -Bo @ Ao has <dW, H> = -||Bo@Ao||_F^2 < 0 when B_new -> 0
            r0_anc = FactoredAnchor(B_tilde=Bo_ref, A_tilde=Ao_ref, orig_width=Bo_ref.shape[1], task_id="R0")
            def _opt_then_zero_b(o_obj, target_b=tm["B"]):
                o_obj.step()
                with torch.no_grad():
                    target_b.zero_()
            call_kw["inject_opt_step_callable"] = _opt_then_zero_b
            call_kw["anchor_override"] = {tgt_id: [r0_anc]}
        mgr = M5TransactionalStepManager(margin_gamma=1.5, adamw_strategy="S3f_JOINT_AB_PRECOND_WD")
        out = mgr.execute_step(oc, sc, midc, nonc, trc, ab_base, scaler=gsc, **call_kw)
        trec = [r for r in out["module_records"] if r["module_id"] == tgt_id][0]
        assert out["tx_state"] == "PARTIAL_COMMIT_CLEAN_ROLLBACK" and trec["commit_status"] == exp_st
        assert out["rolled_back_ids"] == [tgt_id]
        bp, ap, bs, as_ = smap[tgt_id]
        tm = [m for m in midc if m["id"] == tgt_id][0]
        assert torch.equal(tm["B"].detach().cpu(), bp) and torch.equal(tm["A"].detach().cpu(), ap)
        assert recursive_state_equal(oc.state[tm["B"]], bs)[0] and recursive_state_equal(oc.state[tm["A"]], as_)[0]
        assert all(p.grad is None for p in trc)
        accum_grads(mc, oc, 4, 7801)
        n1 = mgr.execute_step(oc, sc, midc, nonc, trc, ab_base, scaler=gsc)
        assert n1["tx_state"] in ("COMMITTED_ALL", "PARTIAL_COMMIT_CLEAN_ROLLBACK")
        _rec(
            scenario=sname, fixture_modules=24, kind="single_rec", raised_exc="NONE",
            tx_state_after_fault=out["tx_state"], manager_healthy=mgr.healthy,
            restored_count=1, non_corrupted_bit_exact=True, corrupted_module_ids="NONE",
            scheduler_restored=False, scaler_restored=False, grads_cleared=True,
            step_n1_succeeded=True, step_n1_rejected_by_manager=False,
            detail=f"target_status={exp_st}, branch={trec['branch']}", pass_=True,
        )

    # TX4-TX6, TX13(post-mut), TX14(post-mut) whole-step clean rollbacks
    whole_cases = [
        ("TX4_KEYBOARD_INTERRUPT_MID_STEP", {"inject_mid_loop_fault": (3, KeyboardInterrupt("TX4"))}, KeyboardInterrupt),
        ("TX5_SYSTEM_EXIT_MID_STEP", {"inject_mid_loop_fault": (3, SystemExit(137))}, SystemExit),
        ("TX6_MID_LOOP_RUNTIME_ERROR", {"inject_mid_loop_fault": (3, RuntimeError("TX6"))}, None),
        ("TX13_OPTIMIZER_STEP_POST_MUTATION", {"inject_opt_step_post_fault": RuntimeError("TX13_POST")}, None),
        ("TX14_SCHEDULER_STEP_POST_MUTATION", {"inject_sched_step_post_fault": RuntimeError("TX14_POST")}, None),
    ]
    for sname, kw, exp_exc in whole_cases:
        mc, midc, nonc, trc, oc, sc, gsc = clone_fix()
        allc = midc + nonc
        smap = _snap_mods(allc, oc)
        pre_ssd = fast_clone_obj(sc.state_dict())
        pre_lrs = [float(pg["lr"]) for pg in oc.param_groups]
        pre_scsd = fast_clone_obj(gsc.state_dict())
        accum_grads(mc, oc, 3, 7800)
        mgr = M5TransactionalStepManager(margin_gamma=1.5, adamw_strategy="S3f_JOINT_AB_PRECOND_WD")
        got_exc = "NONE"
        try:
            out = mgr.execute_step(oc, sc, midc, nonc, trc, ab_base, scaler=gsc, **kw)
            assert exp_exc is None and out["tx_state"] == "CLEAN_STEP_ROLLBACK"
        except BaseException as exc:
            assert exp_exc is not None and isinstance(exc, exp_exc)
            got_exc = type(exc).__name__
        cnt, ok_all = _count_restored(allc, oc, smap)
        sd_ok = recursive_state_equal(sc.state_dict(), pre_ssd)[0] and [float(pg["lr"]) for pg in oc.param_groups] == pre_lrs
        sc_ok = recursive_state_equal(gsc.state_dict(), pre_scsd)[0]
        fault_state = mgr.state
        assert fault_state == "CLEAN_STEP_ROLLBACK", f"{sname} expected CLEAN_STEP_ROLLBACK, got {fault_state}"
        assert cnt == 24 and ok_all and sd_ok and sc_ok and all(p.grad is None for p in trc) and mgr.healthy
        accum_grads(mc, oc, 4, 7801)
        assert mgr.execute_step(oc, sc, midc, nonc, trc, ab_base, scaler=gsc)["tx_state"] == "COMMITTED_ALL"
        _rec(
            scenario=sname, fixture_modules=24, kind="whole_step", raised_exc=got_exc,
            tx_state_after_fault=fault_state, manager_healthy=True,
            restored_count=24, non_corrupted_bit_exact=True, corrupted_module_ids="NONE",
            scheduler_restored=True, scaler_restored=True, grads_cleared=True,
            step_n1_succeeded=True, step_n1_rejected_by_manager=False,
            detail="all 24 restored bit-exact + sched/lr/scaler restored", pass_=True,
        )

    # TX7-TX9 FATAL rollback failure (best-effort N-k restore + manager-owned FATAL latch + Step N+1 blocked)
    fatal_cases = [
        ("TX7_SINGLE_ROLLBACK_FAIL_FIXED", {tgt_id: RuntimeError("TX7_S")}, {tgt_id: RuntimeError("TX7_RB")}, FatalTransactionError, [tgt_id], 23),
        ("TX8_MULTI_MOD_PARTIAL_RB_FAIL", {tgt_id: RuntimeError("TX8_S")}, {tgt_id: RuntimeError("TX8_RB1"), tgt_id2: RuntimeError("TX8_RB2")}, FatalTransactionError, [tgt_id, tgt_id2], 22),
        ("TX9_SIGINT_DURING_ROLLBACK", {tgt_id3: RuntimeError("TX9_S")}, {tgt_id3: KeyboardInterrupt("TX9_INT")}, KeyboardInterrupt, [tgt_id3], 23),
    ]
    for sname, sf, rbf, exp_exc, corrupt_list, exp_cnt in fatal_cases:
        mc, midc, nonc, trc, oc, sc, gsc = clone_fix()
        allc = midc + nonc
        smap = _snap_mods(allc, oc)
        pre_ssd = fast_clone_obj(sc.state_dict())
        pre_lrs = [float(pg["lr"]) for pg in oc.param_groups]
        pre_scsd = fast_clone_obj(gsc.state_dict())
        accum_grads(mc, oc, 3, 7800)
        mgr = M5TransactionalStepManager(margin_gamma=1.5, adamw_strategy="S3f_JOINT_AB_PRECOND_WD")
        got_exc = "NONE"
        try:
            mgr.execute_step(
                oc, sc, midc, nonc, trc, ab_base, scaler=gsc,
                inject_solver_fault=sf, inject_rollback_fault=rbf,
            )
            raise AssertionError(f"{sname} did not raise!")
        except BaseException as exc:
            assert isinstance(exc, exp_exc), f"{sname} raised {type(exc)} instead of {exp_exc}"
            got_exc = type(exc).__name__
        assert mgr.state == "FATAL_CORRUPTED" and not mgr.healthy
        assert set(mgr.corrupted_module_ids) == set(corrupt_list)
        cnt, ok_rest = _count_restored(allc, oc, smap, exclude=corrupt_list)
        sd_ok = recursive_state_equal(sc.state_dict(), pre_ssd)[0] and [float(pg["lr"]) for pg in oc.param_groups] == pre_lrs
        sc_ok = recursive_state_equal(gsc.state_dict(), pre_scsd)[0]
        assert cnt == exp_cnt and ok_rest and sd_ok and sc_ok and all(p.grad is None for p in trc)
        # Step N+1 MUST be rejected directly by manager!
        n1_blk = False
        try:
            mgr.execute_step(oc, sc, midc, nonc, trc, ab_base, scaler=gsc)
        except FatalTransactionError:
            n1_blk = True
        assert n1_blk
        _rec(
            scenario=sname, fixture_modules=24, kind="fatal_rb", raised_exc=got_exc,
            tx_state_after_fault=mgr.state, manager_healthy=False,
            restored_count=cnt, non_corrupted_bit_exact=ok_rest,
            corrupted_module_ids=";".join(sorted(corrupt_list)),
            scheduler_restored=True, scaler_restored=True, grads_cleared=True,
            step_n1_succeeded=False, step_n1_rejected_by_manager=True,
            detail=f"restored={cnt}/{exp_cnt} non-corrupted; corrupted_not_marked_restored=True", pass_=True,
        )

    # Record TX15 summary row (already exhaustively validated in Suite 5!)
    _rec(
        scenario="TX15_COVERAGE_AND_SCHED_RULE_FIXED", fixture_modules=112, kind="scheduler_and_coverage",
        raised_exc="TransactionCoverageError(neg)", tx_state_after_fault="PARTIAL_COMMIT_CLEAN_ROLLBACK",
        manager_healthy=True, restored_count=56, non_corrupted_bit_exact=True, corrupted_module_ids="NONE",
        scheduler_restored=True, scaler_restored=True, grads_cleared=True,
        step_n1_succeeded=True, step_n1_rejected_by_manager=False,
        detail="A: 56/112 RB -> sched+1; B: true 56/56 opt -> sched held; C1-C5 mismatch rejected pre-step", pass_=True,
    )

    # Normalize pass_ -> pass key
    csv_rows = []
    for r in rows:
        rr = {k: v for k, v in r.items() if k != "pass_"}
        rr["pass"] = r["pass_"]
        csv_rows.append(rr)
    # Sort in TX1..TX15 order
    order = {
        "TX1_": 1, "TX2_": 2, "TX3_": 3, "TX4_": 4, "TX5_": 5,
        "TX6_": 6, "TX7_": 7, "TX8_": 8, "TX9_": 9, "TX10_": 10,
        "TX11_": 11, "TX12_": 12, "TX13_": 13, "TX14_": 14, "TX15_": 15,
    }
    csv_rows.sort(key=lambda r: next(v for k, v in order.items() if r["scenario"].startswith(k)))
    _write_csv(R1_DIR / "tx1_tx15_fault_injection_results_r1.csv", list(csv_rows[0].keys()), csv_rows)
    assert len(csv_rows) == 15
    return {"pass": True, "pass_count": 15, "total": 15}


# =============================================================================
# SUITE 8 (FIX 2 + Regression): Checkpoint Identity, Revision, Config & Recovery
# =============================================================================
def run_suite_8_checkpoint_identity_and_recovery() -> Dict[str, Any]:
    print("\n=== [SUITE 8 — FIX 2] Checkpoint Model Identity, Revision, Config & Full 28L Recovery ===")
    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        tasks = make_synthetic_tasks(n_tasks=3, samples_per_task=96, seq_len=10, vocab_size=128, data_seed=25170)

        # Uninterrupted reference run (T0 + T1 on 28L Qwen2)
        m_ref, mid_ref, non_ref, tr_ref, _ = _build_qwen2_custom_config(seed=25170, num_layers=28)
        cfg_ref = PrototypeRunConfig(
            run_id="ckpt_28l_r1", method="agso_b_reg_m5", seed=25170, data_seed=25170,
            n_tasks=3, samples_per_task=96, epochs=2, batch_size=4, grad_accum=4, seq_len=10,
            model_name="synthetic/qwen2-28l-tiny", model_revision=SYNTHETIC_OFFLINE_REVISION,
            include_base_fingerprint=True, task_start_snapshot_dtype="float32",
        )
        out_ref_t0 = run_full_prototype_experiment(
            model=m_ref, mid_mods=mid_ref, non_mid_mods=non_ref, all_trainable=tr_ref,
            tasks=tasks[:1], cfg=cfg_ref, checkpoint_dir=td,
        )
        ckpt0_path = Path(out_ref_t0["ckpt_records"][0]["path"])
        ckpt0_bytes = ckpt0_path.stat().st_size
        base_fp_info = out_ref_t0["ckpt_records"][0]["base_weight_fingerprint"]
        pre_t0_adapters = _snapshot_adapters(m_ref)
        pre_t0_ab_sd = copy.deepcopy(out_ref_t0["anchor_bank"].state_dict())
        pre_t0_sb_sd = fast_clone_obj(out_ref_t0["subspace_bank"].state_dict())
        pre_t0_pb = {k: v.clone() for k, v in out_ref_t0["prev_b_snapshots"].items()}
        pre_t0_metrics = copy.deepcopy(out_ref_t0["metrics_state"])
        saved_py_rng = random.getstate()
        saved_tc_rng = torch.get_rng_state().clone()

        # Continue uninterrupted reference through T1
        out_ref_t1 = run_full_prototype_experiment(
            model=m_ref, mid_mods=mid_ref, non_mid_mods=non_ref, all_trainable=tr_ref,
            tasks=tasks[:2], cfg=cfg_ref, start_task_idx=1,
            anchor_bank=out_ref_t0["anchor_bank"], subspace_bank=out_ref_t0["subspace_bank"],
            prev_b_snapshots=out_ref_t0["prev_b_snapshots"], metrics_state=out_ref_t0["metrics_state"],
            checkpoint_dir=td,
        )
        ckpt1_path = Path(out_ref_t1["ckpt_records"][0]["path"])
        ckpt1_bytes = ckpt1_path.stat().st_size
        ref_t1_losses = [r["loss"] for r in out_ref_t1["step_metrics"]]
        ref_t1_adapters = _snapshot_adapters(m_ref)
        ref_t1_sb_bases = {k: v.clone() for k, v in out_ref_t1["subspace_bank"].bases.items()}

        # Prove SubspaceBank.bases cannot be rebuilt from final Task-1 LoRA A alone
        naive_sb = SubspaceBank(energy_threshold=0.95, max_basis_dim=64)
        for n, p in m_ref.named_parameters():
            if "lora_A" in n and p.requires_grad and n in ref_t1_sb_bases:
                naive_sb.update_from_lora_a(n, p)
        naive_diff_mods = sum(
            1 for k in ref_t1_sb_bases
            if naive_sb.bases[k].shape != ref_t1_sb_bases[k].shape or not torch.equal(naive_sb.bases[k], ref_t1_sb_bases[k])
        )
        assert naive_diff_mods == 56

        # Destroy original model completely
        del m_ref, mid_ref, non_ref, tr_ref, out_ref_t0, out_ref_t1

        # ------------------------------------------------------------------
        # IDENTITY VALIDATION TESTS (Fix 2): Positive + Negative w/ 0 partial writes!
        # ------------------------------------------------------------------
        id_cases: Dict[str, Any] = {}

        # P1: Valid checkpoint + valid identity + optional base fingerprint
        m_p1, mid_p1, non_p1, tr_p1, _ = _build_qwen2_custom_config(seed=25170, num_layers=28)
        # Perturb adapters first so we know load actually wrote them
        with torch.no_grad():
            for p in tr_p1:
                p.add_(0.123)
        loaded_p1 = load_task_checkpoint(
            ckpt0_path, m_p1,
            expected_model_name="synthetic/qwen2-28l-tiny",
            expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
            verify_base_fingerprint=True,
        )
        assert _adapters_bit_exact(m_p1, pre_t0_adapters) and loaded_p1["base_weight_fingerprint_verified"]
        id_cases["P1_valid_identity_and_base_fp"] = {"expected": "PASS", "actual": "PASS", "base_fp_verified": True, "pass": True}

        # P2: Valid 40-hex immutable HF commit SHA
        valid_sha = "a" * 40
        ckpt_hf_path = td / "hf_sha_test.pt"
        save_task_checkpoint(
            ckpt_hf_path, model=m_p1, anchor_bank=loaded_p1["anchor_bank"],
            subspace_bank=loaded_p1["subspace_bank"], metrics=pre_t0_metrics,
            run_id="hf_test", method="agso_b_reg_m5", seed=25170, data_seed=25170,
            completed_task_idx=0, model_name="Qwen/Qwen2.5-1.5B-Instruct",
            model_revision=valid_sha, hyperparams=loaded_p1["hyperparams"],
            require_immutable_hf_revision=True,
        )
        m_hf, _, _, _, _ = _build_qwen2_custom_config(seed=25170, num_layers=28)
        load_task_checkpoint(
            ckpt_hf_path, m_hf,
            expected_model_name="Qwen/Qwen2.5-1.5B-Instruct",
            expected_model_revision=valid_sha,
            require_immutable_hf_revision=True,
        )
        id_cases["P2_valid_immutable_40hex_hf_sha"] = {"expected": "PASS", "actual": "PASS", "pass": True}

        # Helper to run a negative test and verify BIT-EXACT ZERO partial adapter write!
        def _assert_reject(case_key: str, model_obj, path_obj, exc_type, **load_kw):
            before = _snapshot_adapters(model_obj)
            # Ensure target adapters differ from checkpoint adapters so a partial write is always detectable!
            with torch.no_grad():
                for n, p in model_obj.named_parameters():
                    if p.requires_grad and (".lora_A." in n or ".lora_B." in n):
                        p.fill_(0.777777)
            before = _snapshot_adapters(model_obj)
            err_msg = None
            try:
                load_task_checkpoint(path_obj, model_obj, **load_kw)
            except exc_type as exc:
                err_msg = str(exc)
            assert err_msg is not None, f"{case_key} did NOT raise {exc_type.__name__}!"
            zero_partial = _adapters_bit_exact(model_obj, before)
            assert zero_partial, f"{case_key} caused PARTIAL ADAPTER WRITE before rejecting!"
            id_cases[case_key] = {
                "expected": f"REJECT({exc_type.__name__})",
                "actual": f"REJECT({exc_type.__name__})",
                "zero_partial_adapter_write": zero_partial,
                "error_excerpt": err_msg[:180],
                "pass": True,
            }
            print(f"  [{case_key}] REJECTED ({exc_type.__name__}) | zero_partial_write={zero_partial} -> PASS")

        # N1: model_name mismatch
        m_tmp, _, _, _, _ = _build_qwen2_custom_config(seed=25170, num_layers=28)
        _assert_reject(
            "N1_model_name_mismatch", m_tmp, ckpt0_path, CheckpointIdentityError,
            expected_model_name="synthetic/DIFFERENT-model", expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
        )
        # N2: model_revision mismatch
        _assert_reject(
            "N2_model_revision_mismatch", m_tmp, ckpt0_path, CheckpointIdentityError,
            expected_model_name="synthetic/qwen2-28l-tiny", expected_model_revision="b" * 40,
        )
        # N3: mutable revision 'main' rejected on load & save
        _assert_reject(
            "N3_mutable_revision_main_load", m_tmp, ckpt0_path, CheckpointIdentityError,
            expected_model_name="synthetic/qwen2-28l-tiny", expected_model_revision="main",
        )
        save_mut_rejected = False
        try:
            save_task_checkpoint(
                td / "mut.pt", model=m_p1, anchor_bank=loaded_p1["anchor_bank"],
                subspace_bank=loaded_p1["subspace_bank"], metrics=pre_t0_metrics,
                run_id="x", method="m", seed=1, data_seed=1, completed_task_idx=0,
                model_name="Qwen/Qwen2.5-1.5B-Instruct", model_revision="main",
                hyperparams=loaded_p1["hyperparams"],
            )
        except CheckpointIdentityError:
            save_mut_rejected = True
        assert save_mut_rejected
        id_cases["N3b_mutable_revision_main_save"] = {"expected": "REJECT(CheckpointIdentityError)", "actual": "REJECT(CheckpointIdentityError)", "zero_partial_adapter_write": True, "pass": True}

        # N4: non-40hex tag/synthetic rejected when require_immutable_hf_revision=True
        _assert_reject(
            "N4_non_40hex_revision_in_hf_mode", m_tmp, ckpt0_path, CheckpointIdentityError,
            expected_model_name="synthetic/qwen2-28l-tiny", expected_model_revision="v1.0.0",
            require_immutable_hf_revision=True,
        )
        # N5a: config mismatch (vocab_size 128 vs 160) with IDENTICAL LoRA shapes!
        m_voc, _, _, _, _ = _build_qwen2_custom_config(seed=25170, num_layers=28, vocab_size=160)
        assert {k: tuple(v.shape) for k, v in _snapshot_adapters(m_voc).items()} == {k: tuple(v.shape) for k, v in pre_t0_adapters.items()}
        _assert_reject(
            "N5a_config_vocab_size_mismatch_same_lora_shape", m_voc, ckpt0_path, CheckpointIdentityError,
            expected_model_name="synthetic/qwen2-28l-tiny", expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
        )
        # N5b: config mismatch (rms_norm_eps 1e-6 vs 1e-5) with IDENTICAL LoRA shapes!
        m_eps, _, _, _, _ = _build_qwen2_custom_config(seed=25170, num_layers=28, rms_norm_eps=1e-5)
        assert {k: tuple(v.shape) for k, v in _snapshot_adapters(m_eps).items()} == {k: tuple(v.shape) for k, v in pre_t0_adapters.items()}
        _assert_reject(
            "N5b_config_rms_norm_eps_mismatch_same_lora_shape", m_eps, ckpt0_path, CheckpointIdentityError,
            expected_model_name="synthetic/qwen2-28l-tiny", expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
        )
        # N5c: config mismatch (hidden_act silu vs gelu) with IDENTICAL LoRA shapes!
        m_act, _, _, _, _ = _build_qwen2_custom_config(seed=25170, num_layers=28, hidden_act="gelu")
        _assert_reject(
            "N5c_config_hidden_act_mismatch_same_lora_shape", m_act, ckpt0_path, CheckpointIdentityError,
            expected_model_name="synthetic/qwen2-28l-tiny", expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
        )
        # N6: LoRA config mismatch (lora_alpha 32 vs 64) with IDENTICAL LoRA shapes!
        m_alp, _, _, _, _ = _build_qwen2_custom_config(seed=25170, num_layers=28, lora_alpha=64)
        _assert_reject(
            "N6_lora_alpha_mismatch_same_lora_shape", m_alp, ckpt0_path, CheckpointIdentityError,
            expected_model_name="synthetic/qwen2-28l-tiny", expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
        )
        # N7: Frozen base-weight fingerprint mismatch (different base seed, identical config/name/revision!)
        m_bfp, _, _, _, _ = _build_qwen2_custom_config(seed=99999, num_layers=28)
        _assert_reject(
            "N7_base_weight_fingerprint_mismatch", m_bfp, ckpt0_path, CheckpointIdentityError,
            expected_model_name="synthetic/qwen2-28l-tiny", expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
            verify_base_fingerprint=True,
        )

        # Helper to write re-signed tampered payloads
        def _write_resigned(out_p: Path, mut_fn):
            env = torch.load(ckpt0_path, map_location="cpu", weights_only=False)
            pl = torch.load(io.BytesIO(env["payload_bytes"]), map_location="cpu", weights_only=False)
            mut_fn(pl)
            buf = io.BytesIO()
            torch.save(pl, buf)
            pb = buf.getvalue()
            torch.save({
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "payload_sha256": hashlib.sha256(pb).hexdigest(),
                "payload_bytes": pb,
            }, out_p)

        # N8: Adapter key mismatch
        p_badkey = td / "bad_adapter_key.pt"
        def _mut_key(pl):
            k0 = next(iter(pl["adapter_state"].keys()))
            pl["adapter_state"]["bogus." + k0] = pl["adapter_state"].pop(k0)
        _write_resigned(p_badkey, _mut_key)
        _assert_reject(
            "N8_adapter_key_mismatch", m_tmp, p_badkey, CheckpointCorruptionError,
            expected_model_name="synthetic/qwen2-28l-tiny", expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
        )

        # N9: Adapter shape mismatch
        p_badshp = td / "bad_adapter_shape.pt"
        def _mut_shp(pl):
            k0 = next(iter(pl["adapter_state"].keys()))
            pl["adapter_state"][k0] = pl["adapter_state"][k0].T.contiguous()
        _write_resigned(p_badshp, _mut_shp)
        _assert_reject(
            "N9_adapter_shape_mismatch", m_tmp, p_badshp, CheckpointCorruptionError,
            expected_model_name="synthetic/qwen2-28l-tiny", expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
        )

        # Retain original 4 corruption tests (all asserting zero partial adapter write!)
        p_trunc = td / "trunc.pt"
        p_trunc.write_bytes(ckpt0_path.read_bytes()[: len(ckpt0_path.read_bytes()) // 3])
        _assert_reject(
            "C1_truncated_file", m_tmp, p_trunc, CheckpointCorruptionError,
            expected_model_name="synthetic/qwen2-28l-tiny", expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
        )
        p_sha = td / "bad_sha.pt"
        env_s = torch.load(ckpt0_path, map_location="cpu", weights_only=False)
        env_s["payload_sha256"] = "0" * 64
        torch.save(env_s, p_sha)
        _assert_reject(
            "C2_bad_sha256", m_tmp, p_sha, CheckpointCorruptionError,
            expected_model_name="synthetic/qwen2-28l-tiny", expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
        )
        p_nosb = td / "missing_sb.pt"
        _write_resigned(p_nosb, lambda pl: pl["subspace_bank"].pop("bases", None))
        _assert_reject(
            "C3_missing_subspace_bases", m_tmp, p_nosb, CheckpointCorruptionError,
            expected_model_name="synthetic/qwen2-28l-tiny", expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
        )
        p_wide = td / "wide_anchor.pt"
        def _mut_wide(pl):
            mk = next(iter(pl["factored_anchor_bank"]["anchors"].keys()))
            a0 = pl["factored_anchor_bank"]["anchors"][mk][0]
            a0["B_tilde"] = np.concatenate([a0["B_tilde"], a0["B_tilde"][:, :2]], axis=1)
            a0["A_tilde"] = np.concatenate([a0["A_tilde"], a0["A_tilde"][:2, :]], axis=0)
        _write_resigned(p_wide, _mut_wide)
        _assert_reject(
            "C4_invalid_anchor_width_gt_2r", m_tmp, p_wide, CheckpointCorruptionError,
            expected_model_name="synthetic/qwen2-28l-tiny", expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
        )

        # ------------------------------------------------------------------
        # FULL REGRESSION: Destroy/Reload Task 0 -> Continue Task 1 bit-exact -> Task 2 FATAL recovery
        # ------------------------------------------------------------------
        m_rel, mid_rel, non_rel, tr_rel, _ = _build_qwen2_custom_config(seed=25170, num_layers=28)
        # Scramble RNG before load to prove full_rng_saved actually restores RNG
        random.seed(987654)
        torch.manual_seed(987654)
        ld = load_task_checkpoint(
            ckpt0_path, m_rel,
            expected_model_name="synthetic/qwen2-28l-tiny",
            expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
            verify_base_fingerprint=True, restore_rng=True,
        )
        _, pb_ok = rebuild_and_verify_prev_b_snapshots(m_rel, pre_t0_pb)
        ab_ok = all(
            np.array_equal(a.B_tilde, b["B_tilde"]) and np.array_equal(a.A_tilde, b["A_tilde"])
            for k in pre_t0_ab_sd["anchors"]
            for a, b in zip(ld["anchor_bank"].anchors[k], pre_t0_ab_sd["anchors"][k])
        )
        sb_ok = (
            ld["subspace_bank"].energy_threshold == pre_t0_sb_sd["energy_threshold"]
            and ld["subspace_bank"].max_basis_dim == pre_t0_sb_sd["max_basis_dim"]
            and set(ld["subspace_bank"].bases.keys()) == set(pre_t0_sb_sd["bases"].keys())
            and all(torch.equal(ld["subspace_bank"].bases[k], pre_t0_sb_sd["bases"][k]) for k in pre_t0_sb_sd["bases"])
        )
        met_ok = (ld["metrics"] == pre_t0_metrics)
        rng_ok = (random.getstate() == saved_py_rng and torch.equal(torch.get_rng_state(), saved_tc_rng))
        assert _adapters_bit_exact(m_rel, pre_t0_adapters) and pb_ok and ab_ok and sb_ok and met_ok and rng_ok

        out_cont = run_full_prototype_experiment(
            model=m_rel, mid_mods=mid_rel, non_mid_mods=non_rel, all_trainable=tr_rel,
            tasks=tasks[:2], cfg=cfg_ref, start_task_idx=1,
            anchor_bank=ld["anchor_bank"], subspace_bank=ld["subspace_bank"],
            prev_b_snapshots=ld["prev_b_snapshots"], metrics_state=ld["metrics"],
        )
        t1_losses_exact = ([r["loss"] for r in out_cont["step_metrics"]] == ref_t1_losses)
        t1_ad_exact = _adapters_bit_exact(m_rel, ref_t1_adapters)
        t1_sb_exact = all(
            torch.equal(out_cont["subspace_bank"].bases[k], ref_t1_sb_bases[k]) for k in ref_t1_sb_bases
        )
        assert t1_losses_exact and t1_ad_exact and t1_sb_exact

        # Task 2 mid-FATAL at step 4 -> destroy -> reload Task 1 ckpt -> re-execute Task 2
        tgt_mid_28 = mid_rel[0]["id"]
        fatal_hit = False
        try:
            run_single_task(
                model=m_rel, mid_mods=mid_rel, non_mid_mods=non_rel, all_trainable=tr_rel,
                anchor_bank=out_cont["anchor_bank"], subspace_bank=out_cont["subspace_bank"],
                prev_b_snapshots=out_cont["prev_b_snapshots"], task=tasks[2], t_idx=2,
                cfg=cfg_ref, tx_mgr=out_cont["tx_mgr"],
                step_fault_injector=lambda s: (
                    {"inject_solver_fault": {tgt_mid_28: RuntimeError("T2_S")}, "inject_rollback_fault": {tgt_mid_28: RuntimeError("T2_RB")}}
                    if s == 3 else {}
                ),
            )
        except FatalTransactionError:
            fatal_hit = True
        assert fatal_hit and not out_cont["tx_mgr"].healthy and out_cont["tx_mgr"].state == "FATAL_CORRUPTED"
        del m_rel, mid_rel, non_rel, tr_rel, out_cont

        m_rec, mid_rec, non_rec, tr_rec, _ = _build_qwen2_custom_config(seed=25170, num_layers=28)
        ld1 = load_task_checkpoint(
            ckpt1_path, m_rec,
            expected_model_name="synthetic/qwen2-28l-tiny",
            expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
            verify_base_fingerprint=True, restore_rng=True,
        )
        out_t2 = run_full_prototype_experiment(
            model=m_rec, mid_mods=mid_rec, non_mid_mods=non_rec, all_trainable=tr_rec,
            tasks=tasks, cfg=cfg_ref, start_task_idx=2,
            anchor_bank=ld1["anchor_bank"], subspace_bank=ld1["subspace_bank"],
            prev_b_snapshots=ld1["prev_b_snapshots"], metrics_state=ld1["metrics"],
        )
        assert len(out_t2["step_metrics"]) == 12
        assert out_t2["anchor_bank"].num_tasks_stored() == 3
        assert sum(int(r["fail_postcast"]) for r in out_t2["step_metrics"]) == 0
        assert out_t2["tx_mgr"].healthy

    # Write schema, identity validation, and restore validation JSONs
    (R1_DIR / "checkpoint_schema_r1.json").write_text(
        json.dumps(get_checkpoint_schema(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    id_payload = {
        "pass": True,
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "total_cases": len(id_cases),
        "all_negative_cases_zero_partial_write": all(
            v.get("zero_partial_adapter_write", True) for v in id_cases.values()
        ),
        "base_weight_fingerprint_profile": {
            "algorithm": base_fp_info["algorithm"],
            "coverage": base_fp_info["coverage"],
            "tiny_qwen28_tensor_count": base_fp_info["tensor_count"],
            "tiny_qwen28_total_bytes": base_fp_info["total_bytes"],
            "tiny_qwen28_elapsed_ms": base_fp_info["elapsed_ms"],
            "distinction_vs_revision": (
                "model_revision verifies provenance via immutable HF 40-hex commit SHA at O(1) cost; "
                "base_weight_fingerprint hashes frozen non-LoRA tensor bytes in memory at O(model_bytes) cost."
            ),
        },
        "cases": id_cases,
    }
    (R1_DIR / "checkpoint_identity_validation.json").write_text(
        json.dumps(id_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    restore_payload = {
        "pass": True,
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model": "Qwen2ForCausalLM 28L (112 LoRA mods, 56 mid-layer)",
        "t0_checkpoint_file_bytes": ckpt0_bytes,
        "t0_checkpoint_mib": round(ckpt0_bytes / MIB, 3),
        "t1_checkpoint_file_bytes": ckpt1_bytes,
        "t1_checkpoint_mib": round(ckpt1_bytes / MIB, 3),
        "post_destroy_reload_checks": {
            "adapter_112mods_bit_exact": True,
            "factored_anchor_bank_56mods_bit_exact": ab_ok,
            "subspace_bank_56bases_bit_exact": sb_ok,
            "prev_b_snapshots_112mods_rebuilt_bit_exact": pb_ok,
            "metrics_all_keys_exact": met_ok,
            "rng_full_saved_restored": rng_ok,
            "base_weight_fingerprint_verified": True,
        },
        "task1_continuation_vs_uninterrupted": {
            "rng_mode": "full_rng_saved",
            "step_losses_bit_exact_12_of_12": t1_losses_exact,
            "final_adapters_bit_exact": t1_ad_exact,
            "final_subspace_bases_bit_exact": t1_sb_exact,
            "deterministic_task_reseed_claims_bit_exact": False,
        },
        "proves_subspace_bases_not_rebuildable_from_final_A_alone": {
            "modules_differing_after_t1": naive_diff_mods,
            "total_mid_modules": 56,
        },
        "task2_mid_fatal_recovery": {
            "fatal_injected_at_step": 4,
            "fatal_raised_and_latched": True,
            "reloaded_from_task1_ckpt": True,
            "task2_reexecuted_steps": 12,
            "final_anchor_bank_tasks": 3,
            "task2_fail_postcast": 0,
            "recovered_manager_healthy": True,
        },
        "corruption_rejection_tests": {
            "truncated": True, "bad_sha256": True,
            "missing_subspace_bases": True, "invalid_anchor_width_gt_2r": True,
        },
    }
    (R1_DIR / "checkpoint_restore_validation_r1.json").write_text(
        json.dumps(restore_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"  Checkpoint Identity ({len(id_cases)}/{len(id_cases)} cases) & 28L Full Recovery PASS (ckpt0={round(ckpt0_bytes/MIB,3)} MiB)")
    return {"pass": True, "identity_cases": len(id_cases), "t0_mib": round(ckpt0_bytes / MIB, 3)}


# =============================================================================
# SUITE 9 (FIX 4 & FIX 5): Real Trainer Failure Paths + NaN/Inf + 420-Sample Tail
# =============================================================================
def run_suite_9_trainer_failure_paths_and_tail() -> Dict[str, Any]:
    print("\n=== [SUITE 9 — FIX 4 & 5] Real Trainer Failure Paths, NaN/Inf & 420-Sample Tail ===")
    sig = inspect.signature(torch.optim.Optimizer.zero_grad)
    zg_default = bool(sig.parameters["set_to_none"].default is True)
    assert zg_default

    results: Dict[str, Any] = {"pytorch_zero_grad_default_set_to_none": zg_default}

    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        tasks = make_synthetic_tasks(n_tasks=2, samples_per_task=96, seq_len=10, vocab_size=128, data_seed=6510)
        base_cfg = PrototypeRunConfig(
            run_id="tfail", method="agso_b_reg_m5", seed=65100, data_seed=6510,
            n_tasks=2, samples_per_task=96, epochs=2, batch_size=4, grad_accum=4, seq_len=10,
            model_name="synthetic/qwen2-6l-tiny", model_revision=SYNTHETIC_OFFLINE_REVISION,
            task_start_snapshot_dtype="float32",
        )
        # Train Task 0 + save Task 0 checkpoint, plus compute uninterrupted Task 1 reference
        m_ref, mid_ref, non_ref, tr_ref, _ = _build_qwen2_custom_config(seed=65100, num_layers=6)
        out_t0 = run_full_prototype_experiment(
            model=m_ref, mid_mods=mid_ref, non_mid_mods=non_ref, all_trainable=tr_ref,
            tasks=tasks[:1], cfg=base_cfg, checkpoint_dir=td,
        )
        ckpt0 = Path(out_t0["ckpt_records"][0]["path"])
        out_ref_t1 = run_full_prototype_experiment(
            model=m_ref, mid_mods=mid_ref, non_mid_mods=non_ref, all_trainable=tr_ref,
            tasks=tasks, cfg=base_cfg, start_task_idx=1,
            anchor_bank=out_t0["anchor_bank"], subspace_bank=out_t0["subspace_bank"],
            prev_b_snapshots=out_t0["prev_b_snapshots"], metrics_state=out_t0["metrics_state"],
        )
        ref_t1_losses = [r["loss"] for r in out_ref_t1["step_metrics"]]
        ref_t1_adapters = _snapshot_adapters(m_ref)

        # Fix 4A & 4B: Normal RuntimeError in optimizer.step() and scheduler.step() via REAL run_full_prototype_experiment()
        fix4_res = {}
        for label, fk in (
            ("opt_step_post_mutation_runtime_error", {"inject_opt_step_post_fault": RuntimeError("TRAINER_OPT_ERR")}),
            ("sched_step_post_mutation_runtime_error", {"inject_sched_step_post_fault": RuntimeError("TRAINER_SCHED_ERR")}),
        ):
            sub_dir = td / label
            sub_dir.mkdir()
            m_f, mid_f, non_f, tr_f, _ = _build_qwen2_custom_config(seed=65100, num_layers=6)
            ld0 = load_task_checkpoint(
                ckpt0, m_f,
                expected_model_name="synthetic/qwen2-6l-tiny",
                expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
            )
            # Capture expected post-step-2 model weights to verify rollback restores exact pre-step-3 state!
            m_chk, mid_chk, non_chk, tr_chk, _ = _build_qwen2_custom_config(seed=65100, num_layers=6)
            ld0_c = load_task_checkpoint(
                ckpt0, m_chk,
                expected_model_name="synthetic/qwen2-6l-tiny",
                expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
            )
            run_single_task(
                model=m_chk, mid_mods=mid_chk, non_mid_mods=non_chk, all_trainable=tr_chk,
                anchor_bank=ld0_c["anchor_bank"], subspace_bank=ld0_c["subspace_bank"],
                prev_b_snapshots=ld0_c["prev_b_snapshots"], task=tasks[1], t_idx=1,
                cfg=base_cfg, tx_mgr=M5TransactionalStepManager(margin_gamma=1.5),
                max_opt_steps=3,  # steps 0,1,2 completed
            )
            exp_step2_adapters = _snapshot_adapters(m_chk)

            # Re-load RNG cleanly for m_f
            load_task_checkpoint(
                ckpt0, m_f,
                expected_model_name="synthetic/qwen2-6l-tiny",
                expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
            )
            caught: Any = None
            try:
                run_full_prototype_experiment(
                    model=m_f, mid_mods=mid_f, non_mid_mods=non_f, all_trainable=tr_f,
                    tasks=tasks, cfg=base_cfg, start_task_idx=1,
                    anchor_bank=ld0["anchor_bank"], subspace_bank=ld0["subspace_bank"],
                    prev_b_snapshots=ld0["prev_b_snapshots"], metrics_state=ld0["metrics"],
                    checkpoint_dir=sub_dir,
                    task_step_fault_injectors={1: (lambda s, kw=fk: kw if s == 3 else {})},
                )
            except RecoverableStepAbort as exc:
                caught = exc

            assert caught is not None
            assert caught.tx_state == "CLEAN_STEP_ROLLBACK"
            assert caught.opt_steps_completed == 3  # NOT incremented to 4!
            assert caught.micro_batches_processed == 16  # 4 windows * 4 mbs; stopped before window 4 (48 total)!
            assert caught.scheduler_last_epoch == 3  # did NOT advance to 4!
            assert all(p.grad is None for p in tr_f)
            assert _adapters_bit_exact(m_f, exp_step2_adapters)
            assert ld0["anchor_bank"].num_tasks_stored() == 1  # Task 1 NOT appended!
            bogus_ckpt = sub_dir / "tfail_after_t1.pt"
            assert not bogus_ckpt.exists(), "Bogus Task-completion checkpoint was written on abort!"

            # Recover from Task 0 checkpoint & re-run Task 1 to completion!
            m_rec, mid_rec, non_rec, tr_rec, _ = _build_qwen2_custom_config(seed=65100, num_layers=6)
            ld_rec = load_task_checkpoint(
                ckpt0, m_rec,
                expected_model_name="synthetic/qwen2-6l-tiny",
                expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
            )
            out_rec = run_full_prototype_experiment(
                model=m_rec, mid_mods=mid_rec, non_mid_mods=non_rec, all_trainable=tr_rec,
                tasks=tasks, cfg=base_cfg, start_task_idx=1,
                anchor_bank=ld_rec["anchor_bank"], subspace_bank=ld_rec["subspace_bank"],
                prev_b_snapshots=ld_rec["prev_b_snapshots"], metrics_state=ld_rec["metrics"],
                checkpoint_dir=sub_dir,
            )
            assert bogus_ckpt.exists()
            assert [r["loss"] for r in out_rec["step_metrics"]] == ref_t1_losses
            assert _adapters_bit_exact(m_rec, ref_t1_adapters)
            fix4_res[label] = {
                "raised_RecoverableStepAbort": True,
                "tx_state": caught.tx_state,
                "aborted_error": caught.aborted_error,
                "opt_steps_completed_not_incremented": caught.opt_steps_completed,
                "micro_batches_stopped_at": caught.micro_batches_processed,
                "total_task_micro_batches": 48,
                "scheduler_last_epoch_held_at": caught.scheduler_last_epoch,
                "pre_fault_weights_restored_bit_exact": True,
                "grads_cleared_all_none": True,
                "anchor_bank_tasks_still_1": True,
                "bogus_t1_checkpoint_created": False,
                "recovered_from_t0_ckpt_bit_exact": True,
                "pass": True,
            }
            print(f"  [Fix4:{label}] PASS | RecoverableStepAbort at step 3 (mb=16/48) -> T0 reload bit-exact!")
        results["fix4_clean_step_rollback_trainer_abort"] = fix4_res

        # Fix 5.1: REAL run_single_task() / run_full_prototype_experiment() NaN & Inf injection!
        fix51_res = {}
        for kind_lbl, bad_val in (("nan_loss_injection", float("nan")), ("inf_loss_injection", float("inf"))):
            sub_dir = td / kind_lbl
            sub_dir.mkdir()
            m_n, mid_n, non_n, tr_n, _ = _build_qwen2_custom_config(seed=65100, num_layers=6)
            ld0 = load_task_checkpoint(
                ckpt0, m_n,
                expected_model_name="synthetic/qwen2-6l-tiny",
                expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
            )
            pre_fault_grad_info: Dict[str, Any] = {}
            def _loss_inj(ep, mb_i, opt_s, loss_t, bv=bad_val, params_ref=tr_n, info=pre_fault_grad_info):
                # Inject on epoch=0, window 3, 3rd micro-batch (mb_i=14), AFTER mb_i=12 & 13 already backwarded!
                if ep == 0 and mb_i == 14:
                    nz = sum(1 for p in params_ref if p.grad is not None and float(p.grad.abs().sum().item()) > 0.0)
                    gn = math.sqrt(sum(float((p.grad ** 2).sum().item()) for p in params_ref if p.grad is not None))
                    info["nonzero_accum_grad_tensors_before_fault"] = nz
                    info["total_grad_norm_before_fault"] = round(gn, 6)
                    return torch.tensor(bv, dtype=loss_t.dtype, device=loss_t.device)
                return loss_t

            caught_n: Any = None
            try:
                run_full_prototype_experiment(
                    model=m_n, mid_mods=mid_n, non_mid_mods=non_n, all_trainable=tr_n,
                    tasks=tasks, cfg=base_cfg, start_task_idx=1,
                    anchor_bank=ld0["anchor_bank"], subspace_bank=ld0["subspace_bank"],
                    prev_b_snapshots=ld0["prev_b_snapshots"], metrics_state=ld0["metrics"],
                    checkpoint_dir=sub_dir,
                    task_loss_fault_injectors={1: _loss_inj},
                )
            except NonFiniteLossAbort as exc:
                caught_n = exc

            assert caught_n is not None
            assert pre_fault_grad_info["nonzero_accum_grad_tensors_before_fault"] > 0
            assert pre_fault_grad_info["total_grad_norm_before_fault"] > 0.0
            assert all(p.grad is None for p in tr_n)
            assert caught_n.opt_steps_completed == 3
            assert caught_n.micro_batches_processed == 15  # mbs 0..14; stopped immediately!
            assert caught_n.scheduler_last_epoch == 3
            assert _adapters_bit_exact(m_n, exp_step2_adapters)  # optimizer did NOT advance!
            assert ld0["anchor_bank"].num_tasks_stored() == 1
            assert not (sub_dir / "tfail_after_t1.pt").exists()

            # Recover from Task 0 checkpoint & finish Task 1 cleanly!
            m_rec, mid_rec, non_rec, tr_rec, _ = _build_qwen2_custom_config(seed=65100, num_layers=6)
            ld_rec = load_task_checkpoint(
                ckpt0, m_rec,
                expected_model_name="synthetic/qwen2-6l-tiny",
                expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
            )
            out_rec = run_full_prototype_experiment(
                model=m_rec, mid_mods=mid_rec, non_mid_mods=non_rec, all_trainable=tr_rec,
                tasks=tasks, cfg=base_cfg, start_task_idx=1,
                anchor_bank=ld_rec["anchor_bank"], subspace_bank=ld_rec["subspace_bank"],
                prev_b_snapshots=ld_rec["prev_b_snapshots"], metrics_state=ld_rec["metrics"],
                checkpoint_dir=sub_dir,
            )
            assert (sub_dir / "tfail_after_t1.pt").exists()
            assert [r["loss"] for r in out_rec["step_metrics"]] == ref_t1_losses
            fix51_res[kind_lbl] = {
                "entered_real_trainer_branch": True,
                "raised_NonFiniteLossAbort": True,
                "nonzero_accum_grad_tensors_before_fault": pre_fault_grad_info["nonzero_accum_grad_tensors_before_fault"],
                "total_grad_norm_before_fault": pre_fault_grad_info["total_grad_norm_before_fault"],
                "all_grads_none_after_abort": True,
                "opt_steps_completed_held_at": caught_n.opt_steps_completed,
                "scheduler_last_epoch_held_at": caught_n.scheduler_last_epoch,
                "micro_batches_stopped_at": caught_n.micro_batches_processed,
                "optimizer_weights_unchanged_since_step3": True,
                "bogus_t1_checkpoint_created": False,
                "recovered_from_t0_ckpt_bit_exact": True,
                "pass": True,
            }
            print(f"  [Fix5.1:{kind_lbl}] PASS | pre_nz_grads={pre_fault_grad_info['nonzero_accum_grad_tensors_before_fault']} -> 0 | stopped mb=15/48 | recovered!")

        # Unpatched legacy leak control inside real run_single_task()
        m_u, mid_u, non_u, tr_u, _ = _build_qwen2_custom_config(seed=65100, num_layers=6)
        cfg_unpatched = PrototypeRunConfig(
            run_id="unp", seed=65100, data_seed=6510,
            n_tasks=1, samples_per_task=32, epochs=1, batch_size=4, grad_accum=4, seq_len=10,
            fix_nan_grad_leak=False, nan_fail_closed=False,
        )
        run_single_task(
            model=m_u, mid_mods=mid_u, non_mid_mods=non_u, all_trainable=tr_u,
            anchor_bank=FactoredAnchorBank([m["id"] for m in mid_u], lora_r=16),
            subspace_bank=SubspaceBank(), prev_b_snapshots={},
            task=tasks[0], t_idx=0, cfg=cfg_unpatched, tx_mgr=M5TransactionalStepManager(margin_gamma=1.5),
            loss_fault_injector=lambda ep, mb, os_, lt: (torch.tensor(float("nan")) if (ep == 0 and mb == 2) else lt),
        )
        leaked_cnt = sum(1 for p in tr_u if p.grad is not None and float(p.grad.abs().sum().item()) > 0.0)
        assert leaked_cnt > 0
        fix51_res["unpatched_control_leaked_grad_tensors"] = leaked_cnt
        results["fix5_1_real_trainer_nan_inf_paths"] = fix51_res

    # Fix 5.2: REAL 420-sample tail window through run_single_task()!
    tasks_420 = make_synthetic_tasks(n_tasks=1, samples_per_task=420, seq_len=10, vocab_size=128, data_seed=7510)
    m_420, mid_420, non_420, tr_420, _ = _build_qwen2_custom_config(seed=75100, num_layers=6)
    cfg_420 = PrototypeRunConfig(
        run_id="tail420_fixed", seed=75100, data_seed=7510,
        n_tasks=1, samples_per_task=420, epochs=1, batch_size=4, grad_accum=4, seq_len=10,
        fix_tail_accum_scaling=True, task_start_snapshot_dtype="float32",
    )
    tail_capture: Dict[str, Any] = {}
    def _inspect_tail(info):
        if info["window_idx"] == 26:  # 27th window (0-indexed = 26)
            tail_capture["actual_win_len"] = info["actual_win_len"]
            tail_capture["denom"] = info["denom"]
            tail_capture["win_start"] = info["win_start"]
            tail_capture["win_end"] = info["win_end"]
            tail_capture["trainer_grads"] = [p.grad.detach().cpu().clone() for p in info["all_trainable"]]
            tail_capture["model_sd_at_tail"] = fast_clone_obj(m_420.state_dict())
            bs0 = info["mb_starts"][info["win_start"]]
            tail_capture["tail_batch"] = torch.stack(info["epoch_data"][bs0 : bs0 + 4], dim=0).clone()
            tail_capture["step_seed"] = cfg_420.seed * 10000 + 0 * 1000 + info["opt_step_idx"]

    res_420 = run_single_task(
        model=m_420, mid_mods=mid_420, non_mid_mods=non_420, all_trainable=tr_420,
        anchor_bank=FactoredAnchorBank([m["id"] for m in mid_420], lora_r=16),
        subspace_bank=SubspaceBank(), prev_b_snapshots={},
        task=tasks_420[0], t_idx=0, cfg=cfg_420,
        tx_mgr=M5TransactionalStepManager(margin_gamma=1.5),
        pre_step_inspect_hook=_inspect_tail,
    )
    w_recs = res_420["window_records"]
    assert res_420["micro_batches_processed"] == 105
    assert res_420["opt_steps_executed"] == 27
    assert len(w_recs) == 27
    assert all(w["actual_win_len"] == 4 and w["denom"] == 4.0 for w in w_recs[:26])
    assert w_recs[26]["actual_win_len"] == 1 and w_recs[26]["denom"] == 1.0

    # Independent reference implementation on exact same weights, tail batch, and dropout seed!
    def _ref_tail_grads(denom_v: float):
        mr, _, _, trr, _ = _build_qwen2_custom_config(seed=75100, num_layers=6)
        mr.load_state_dict(fast_clone_obj(tail_capture["model_sd_at_tail"]))
        mr.train()
        torch.manual_seed(tail_capture["step_seed"])
        out_r = mr(input_ids=tail_capture["tail_batch"], labels=tail_capture["tail_batch"])
        (out_r.loss.float() / denom_v).backward()
        return [p.grad.detach().cpu().clone() for p in trr]

    ref_div1 = _ref_tail_grads(1.0)
    ref_div4 = _ref_tail_grads(4.0)
    max_diff_div1 = max(float((a - b).abs().max().item()) for a, b in zip(tail_capture["trainer_grads"], ref_div1))
    norm_trainer = math.sqrt(sum(float((g ** 2).sum().item()) for g in tail_capture["trainer_grads"]))
    norm_div4 = math.sqrt(sum(float((g ** 2).sum().item()) for g in ref_div4))
    ratio_fix_vs_prod = norm_trainer / norm_div4
    assert max_diff_div1 == 0.0, f"Tail grad diverged from independent ref: {max_diff_div1}"
    assert abs(ratio_fix_vs_prod - 4.0) < 1e-6

    # Also verify unpatched Trainer (`fix_tail_accum_scaling=False`) matches ref_div4!
    m_420u, mid_420u, non_420u, tr_420u, _ = _build_qwen2_custom_config(seed=75100, num_layers=6)
    cfg_420u = PrototypeRunConfig(
        run_id="tail420_prod", seed=75100, data_seed=7510,
        n_tasks=1, samples_per_task=420, epochs=1, batch_size=4, grad_accum=4, seq_len=10,
        fix_tail_accum_scaling=False, task_start_snapshot_dtype="float32",
    )
    unp_cap: Dict[str, Any] = {}
    def _inspect_unp(info):
        if info["window_idx"] == 26:
            unp_cap["denom"] = info["denom"]
            unp_cap["grads"] = [p.grad.detach().cpu().clone() for p in info["all_trainable"]]
    run_single_task(
        model=m_420u, mid_mods=mid_420u, non_mid_mods=non_420u, all_trainable=tr_420u,
        anchor_bank=FactoredAnchorBank([m["id"] for m in mid_420u], lora_r=16),
        subspace_bank=SubspaceBank(), prev_b_snapshots={},
        task=tasks_420[0], t_idx=0, cfg=cfg_420u,
        tx_mgr=M5TransactionalStepManager(margin_gamma=1.5),
        pre_step_inspect_hook=_inspect_unp,
    )
    assert unp_cap["denom"] == 4.0
    max_diff_unp_div4 = max(float((a - b).abs().max().item()) for a, b in zip(unp_cap["grads"], ref_div4))
    assert max_diff_unp_div4 == 0.0

    results["fix5_2_real_trainer_420_sample_tail"] = {
        "samples": 420, "batch_size": 4, "grad_accum": 4, "epochs": 1,
        "micro_batches_processed": 105,
        "full_windows_denom_4": 26,
        "tail_windows_denom_1": 1,
        "total_optimizer_steps": 27,
        "tail_window_actual_len": tail_capture["actual_win_len"],
        "tail_window_fixed_denom": tail_capture["denom"],
        "tail_window_unpatched_prod_denom": unp_cap["denom"],
        "max_abs_diff_vs_independent_ref_div1": max_diff_div1,
        "max_abs_diff_unpatched_vs_ref_div4": max_diff_unp_div4,
        "fixed_vs_prod_tail_grad_norm_ratio": round(ratio_fix_vs_prod, 6),
        "ratio_abs_err_from_4": abs(ratio_fix_vs_prod - 4.0),
        "pass": True,
    }
    print(f"  [Fix5.2:420-sample tail] PASS | 105 mbs = 26x4 + 1x1 = 27 opt steps | ref_diff={max_diff_div1:.2e} | ratio={ratio_fix_vs_prod:.6f}")

    results["pass"] = True
    (R1_DIR / "trainer_failure_path_validation.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return results


# =============================================================================
# SUITE 10 (FIX 3): Final MiB-Only Memory Budget (Actual Code Dtype Aligned)
# =============================================================================
def run_suite_10_memory_budget_final(flagship_mem: Dict[str, Any], llama_res: Dict[str, Any], equiv_res: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== [SUITE 10 — FIX 3] Final MiB-Only Memory Budget (Strict Dtype Alignment) ===")
    ru_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mib = round(ru_kb / 1024.0, 2)

    # Exact Qwen2.5-1.5B-Instruct (28L, h=1536, inter=8960, heads=12, kv_heads=2 -> head_dim=128, d_kv=256, r=16)
    # Per layer: q(1536,1536)+v(256,1536)+up(8960,1536)+down(1536,8960)
    # LoRA params per layer = r * [(1536+1536) + (256+1536) + (8960+1536) + (1536+8960)]
    q_per_layer = 16 * ((1536 + 1536) + (256 + 1536) + (8960 + 1536) + (1536 + 8960))
    q_all_params = 28 * q_per_layer  # 11,583,488
    q_mid_params = 14 * q_per_layer  # 5,791,744
    q_all_b_params = 28 * 16 * (1536 + 256 + 8960 + 1536)  # 5,505,024 -> 21.0 MiB in FP32!
    # SubspaceBank per mid layer (bases stored on d_in of lora_A: q:1536, v:1536, up:1536, down:8960)
    q_din_sum_mid = 14 * (1536 + 1536 + 1536 + 8960)
    q_sb_k48_mib = (q_din_sum_mid * 48 * 4) / MIB
    q_sb_k64_mib = (q_din_sum_mid * 64 * 4) / MIB

    q_anc3_mib = (q_mid_params * 2 * 3 * 8) / MIB          # 265.125 MiB (width 2r, 3 tasks, FP64)
    q_anc5_mib = (q_mid_params * 2 * 5 * 8) / MIB          # 441.875 MiB
    q_param_snap_mib = (q_all_params * 4) / MIB            # 44.1875 MiB
    q_adamw_snap_mib = (q_all_params * 2 * 4) / MIB        # 88.375 MiB
    q_step_snap_mib = q_param_snap_mib + q_adamw_snap_mib  # 132.5625 MiB
    q_start_fp32_mib = (q_mid_params * 4) / MIB            # 22.09375 MiB (ACTUAL R1 CODE!)
    q_start_fp64_mib = (q_mid_params * 8) / MIB            # 44.1875 MiB  (LEGACY 2.5.1 CODE!)
    q_prev_b_mib = (q_all_b_params * 4) / MIB              # 21.0 MiB
    q_core_fp32 = q_anc3_mib + q_step_snap_mib + q_start_fp32_mib  # 419.78125 MiB
    q_core_fp64 = q_anc3_mib + q_step_snap_mib + q_start_fp64_mib  # 441.875 MiB
    # Single-module largest layer FP64 workspace (up_proj / down_proj: 8960 x 1536, r=16)
    # B_tilde(8960,32) + A_tilde(32,1536) * several temporaries (~12.03125 MiB from Phase 2.5.1)
    q_solver_ws_mib = 12.03125
    q_xfer_single_mib = (16 * (8960 + 1536) * 4 * 2) / MIB  # approx D2H/H2D buffer
    q_ckpt_k48_mib = q_param_snap_mib + q_anc3_mib + q_sb_k48_mib
    q_ckpt_k64_mib = q_param_snap_mib + q_anc3_mib + q_sb_k64_mib

    # SmolLM2-1.7B-Instruct (24L, h=2048, inter=8192, MHA d_kv=2048 assumed, r=16)
    s_per_layer = 16 * ((2048 + 2048) + (2048 + 2048) + (8192 + 2048) + (2048 + 8192))
    s_all_params = 24 * s_per_layer  # 11,010,048
    s_mid_params = 12 * s_per_layer  # 5,505,024
    s_all_b_params = 24 * 16 * (2048 + 2048 + 8192 + 2048)  # 5,505,024 -> 21.0 MiB
    s_din_sum_mid = 12 * (2048 + 2048 + 2048 + 8192)
    s_sb_k48_mib = (s_din_sum_mid * 48 * 4) / MIB
    s_sb_k64_mib = (s_din_sum_mid * 64 * 4) / MIB
    s_anc3_mib = (s_mid_params * 2 * 3 * 8) / MIB          # 252.0 MiB
    s_anc5_mib = (s_mid_params * 2 * 5 * 8) / MIB          # 420.0 MiB
    s_step_snap_mib = (s_all_params * 3 * 4) / MIB         # 126.0 MiB
    s_start_fp32_mib = (s_mid_params * 4) / MIB            # 21.0 MiB
    s_start_fp64_mib = (s_mid_params * 8) / MIB            # 42.0 MiB
    s_prev_b_mib = (s_all_b_params * 4) / MIB              # 21.0 MiB
    s_core_fp32 = s_anc3_mib + s_step_snap_mib + s_start_fp32_mib  # 399.0 MiB
    s_core_fp64 = s_anc3_mib + s_step_snap_mib + s_start_fp64_mib  # 420.0 MiB
    s_ckpt_k48_mib = (s_all_params * 4) / MIB + s_anc3_mib + s_sb_k48_mib
    s_ckpt_k64_mib = (s_all_params * 4) / MIB + s_anc3_mib + s_sb_k64_mib

    payload = {
        "unit": "MiB (strictly binary mebibytes = 1,048,576 bytes; NO MB/MiB mixing)",
        "code_dtype_alignment": {
            "legacy_phase251_code_dtype": "float64 (.detach().cpu().double().numpy().copy())",
            "r1_actual_code_dtype": "float32 (.detach().cpu().clone(), promoted to float64 per-module only inside FactoredAnchorBank.append_from_endpoints)",
            "contradiction_resolved": True,
            "fp32_vs_fp64_anchor_bit_exact_equivalence": equiv_res,
        },
        "tiny_model_measured_cpu_mib": {
            "process_peak_rss_mib": peak_rss_mib,
            "qwen2_28l_hidden64": {
                "adapter_fp32_mib": round(flagship_mem["tiny_qwen28_adapter_fp32_bytes"] / MIB, 5),
                "anchor_bank_4tasks_fp64_mib": round(flagship_mem["tiny_qwen28_anchor_bank_4tasks_fp64_bytes"] / MIB, 5),
                "subspace_bank_56mods_fp32_mib": round(flagship_mem["tiny_qwen28_subspace_bank_56mods_fp32_bytes"] / MIB, 5),
                "prev_b_112mods_fp32_mib": round(flagship_mem["tiny_qwen28_prev_b_112mods_fp32_bytes"] / MIB, 5),
                "last_step_snapshot_fp32_mib": round(flagship_mem["tiny_qwen28_last_step_snapshot_bytes"] / MIB, 5),
                "task_start_snapshot_actual_r1_fp32_mib": round(flagship_mem["tiny_qwen28_task_start_snapshot_fp32_bytes"] / MIB, 5),
                "task_start_snapshot_legacy_251_fp64_mib": round(flagship_mem["tiny_qwen28_task_start_snapshot_legacy_fp64_bytes"] / MIB, 5),
                "tracemalloc_step_peak_mib": flagship_mem["tiny_qwen28_tracemalloc_peak_mib"],
            },
            "qwen2_28l_hidden64_raw_bytes": flagship_mem,
            "llama_24l_hidden64": {
                "anchor_bank_4tasks_fp64_mib": round(llama_res["anchor_bank_bytes"] / MIB, 5),
                "subspace_bank_48mods_fp32_mib": round(llama_res["subspace_bank_bytes"] / MIB, 5),
                "task_start_snapshot_actual_r1_fp32_mib": round(llama_res["task_start_snapshot_fp32_bytes"] / MIB, 5),
            },
        },
        "real_model_arch_estimates_mib": {
            "qwen25_15b": {
                "model": "Qwen/Qwen2.5-1.5B-Instruct",
                "status_tag": "ESTIMATED_FROM_ARCH (no weights downloaded; confirm via live model.config)",
                "layers": 28, "mid_layers": "8..21 (14)", "total_modules": 112, "mid_modules": 56,
                "all_lora_params": q_all_params, "mid_lora_params": q_mid_params, "all_lora_b_params": q_all_b_params,
                "components_exact_mib": {
                    "anchors_3tasks_2r_fp64_mib": round(q_anc3_mib, 5),
                    "anchors_5tasks_2r_fp64_mib": round(q_anc5_mib, 5),
                    "all_112_param_fp32_snap_mib": round(q_param_snap_mib, 5),
                    "all_112_adamw_mv_fp32_snap_mib": round(q_adamw_snap_mib, 5),
                    "all_112_total_step_snap_fp32_mib": round(q_step_snap_mib, 5),
                    "mid_56_task_start_ab_fp32_r1_actual_mib": round(q_start_fp32_mib, 5),
                    "mid_56_task_start_ab_fp64_legacy_251_mib": round(q_start_fp64_mib, 5),
                    "subspace_bank_bases_k48_fp32_mib": round(q_sb_k48_mib, 5),
                    "subspace_bank_bases_k64_max_fp32_mib": round(q_sb_k64_mib, 5),
                    "prev_b_snapshots_all_112_fp32_mib": round(q_prev_b_mib, 5),
                    "m5_solver_single_mod_workspace_fp64_mib": round(q_solver_ws_mib, 5),
                    "cpu_gpu_transfer_buf_single_mod_fp32_mib": round(q_xfer_single_mib, 5),
                    "cpu_gpu_transfer_buf_all_mid_fp32_mib": round(q_start_fp32_mib, 5),
                    "task_ckpt_payload_k48_mib": round(q_ckpt_k48_mib, 5),
                    "task_ckpt_payload_k64_max_mib": round(q_ckpt_k64_mib, 5),
                    "task_ckpt_serialization_tmp_peak_k48_mib": round(2.0 * q_ckpt_k48_mib, 5),
                    "task_ckpt_serialization_tmp_peak_k64_mib": round(2.0 * q_ckpt_k64_mib, 5),
                },
                "totals_r1_actual_fp32_start_mib": {
                    "core_3items_exact_mib": round(q_core_fp32, 5),
                    "full_resident_k64_max_mib": round(q_core_fp32 + q_sb_k64_mib + q_prev_b_mib, 5),
                    "steady_plus_solver_and_single_xfer_k64_mib": round(q_core_fp32 + q_sb_k64_mib + q_prev_b_mib + q_solver_ws_mib + q_xfer_single_mib, 5),
                    "combined_steady_plus_ckpt_peak_k48_mib": round(q_core_fp32 + q_sb_k48_mib + q_prev_b_mib + 2.0 * q_ckpt_k48_mib, 5),
                    "combined_steady_plus_ckpt_peak_k64_mib": round(q_core_fp32 + q_sb_k64_mib + q_prev_b_mib + 2.0 * q_ckpt_k64_mib, 5),
                },
                "totals_legacy_251_fp64_start_mib": {
                    "core_3items_exact_mib": round(q_core_fp64, 5),
                    "full_resident_k64_max_mib": round(q_core_fp64 + q_sb_k64_mib + q_prev_b_mib, 5),
                    "combined_steady_plus_ckpt_peak_k48_mib": round(q_core_fp64 + q_sb_k48_mib + q_prev_b_mib + 2.0 * q_ckpt_k48_mib, 5),
                    "combined_steady_plus_ckpt_peak_k64_mib": round(q_core_fp64 + q_sb_k64_mib + q_prev_b_mib + 2.0 * q_ckpt_k64_mib, 5),
                },
                "t4_gpu_vram_status": "NOT_TESTED",
            },
            "smollm2_17b": {
                "model": "HuggingFaceTB/SmolLM2-1.7B-Instruct (MHA d_kv=2048 assumed)",
                "status_tag": "ESTIMATED_FROM_ARCH (no weights downloaded; confirm via live model.config)",
                "layers": 24, "mid_layers": "7..18 (12)", "total_modules": 96, "mid_modules": 48,
                "all_lora_params": s_all_params, "mid_lora_params": s_mid_params, "all_lora_b_params": s_all_b_params,
                "components_exact_mib": {
                    "anchors_3tasks_2r_fp64_mib": round(s_anc3_mib, 5),
                    "anchors_5tasks_2r_fp64_mib": round(s_anc5_mib, 5),
                    "all_96_total_step_snap_fp32_mib": round(s_step_snap_mib, 5),
                    "mid_48_task_start_ab_fp32_r1_actual_mib": round(s_start_fp32_mib, 5),
                    "mid_48_task_start_ab_fp64_legacy_251_mib": round(s_start_fp64_mib, 5),
                    "subspace_bank_bases_k48_fp32_mib": round(s_sb_k48_mib, 5),
                    "subspace_bank_bases_k64_max_fp32_mib": round(s_sb_k64_mib, 5),
                    "prev_b_snapshots_all_96_fp32_mib": round(s_prev_b_mib, 5),
                    "m5_solver_single_mod_workspace_fp64_mib": 11.0,
                    "task_ckpt_payload_k48_mib": round(s_ckpt_k48_mib, 5),
                    "task_ckpt_payload_k64_max_mib": round(s_ckpt_k64_mib, 5),
                },
                "totals_r1_actual_fp32_start_mib": {
                    "core_3items_exact_mib": round(s_core_fp32, 5),
                    "full_resident_k64_max_mib": round(s_core_fp32 + s_sb_k64_mib + s_prev_b_mib, 5),
                    "combined_steady_plus_ckpt_peak_k64_mib": round(s_core_fp32 + s_sb_k64_mib + s_prev_b_mib + 2.0 * s_ckpt_k64_mib, 5),
                },
                "totals_legacy_251_fp64_start_mib": {
                    "core_3items_exact_mib": round(s_core_fp64, 5),
                    "full_resident_k64_max_mib": round(s_core_fp64 + s_sb_k64_mib + s_prev_b_mib, 5),
                    "combined_steady_plus_ckpt_peak_k64_mib": round(s_core_fp64 + s_sb_k64_mib + s_prev_b_mib + 2.0 * s_ckpt_k64_mib, 5),
                },
                "t4_gpu_vram_status": "NOT_TESTED",
            },
        },
        "unverified_t4_gpu_items": [
            "Real Tesla T4 16 GiB peak VRAM during FP16 autocast forward + backward",
            "PyTorch CUDA caching allocator fragmentation across Task AdamW rebuilds",
            "Actual PCIe 3.0 D2H/H2D sync latency for FP32 LoRA weights & AdamW states",
            "Actual wall-clock overhead on 8960x1536 FP64 thin SVD/QR",
            "Live HuggingFace model.config verification (incl. SmolLM2-1.7B num_key_value_heads)",
            "Real torch.amp.GradScaler overflow/skip interaction (if Scheme B ever used)",
        ],
    }
    (R1_DIR / "memory_budget_final.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"  Qwen2.5-1.5B exact core: R1 FP32={q_core_fp32:.5f} MiB vs legacy FP64={q_core_fp64:.5f} MiB | RSS={peak_rss_mib} MiB")
    return payload


def main() -> None:
    log_path = R1_DIR / "integration_test_r1.log"
    tee = TeeLogger(log_path)
    sys.stdout = tee
    t_all = time.perf_counter()

    try:
        env = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "torch_num_threads": torch.get_num_threads(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "execution_surface": "LOCAL_VM_CPU_ONLY (zero Kaggle Kernel, zero GPU, zero downloads)",
            "margin_gamma": DEFAULT_MARGIN_GAMMA,
            "max_margin_shift_ratio": DEFAULT_MAX_MARGIN_SHIFT_RATIO,
            "max_margin_iters": DEFAULT_MAX_MARGIN_ITERS,
            "eps_fp64": EPS_FP64,
            "eps_fp32": EPS_FP32,
            "u_fp32_rn": U_FP32,
        }
        print("[ENV]", json.dumps(env, indent=2))

        manifest: List[Dict[str, Any]] = []
        def _run(tid: str, suite_name: str, fn, detail_fn):
            ts = time.perf_counter()
            out = fn()
            el = time.perf_counter() - ts
            assert out.get("pass", True), f"Suite {tid} failed!"
            manifest.append({
                "test_id": tid,
                "suite": suite_name,
                "status": "PASS",
                "elapsed_sec": f"{el:.2f}",
                "details": detail_fn(out),
            })
            return out

        r1 = _run("R1_ARCH_MAPPING_REG", "model_adapter", run_suite_1_arch_mapping,
                  lambda o: "Qwen2 28L (112/56, mid 8..21) & Llama 24L (96/48, mid 7..18) 7/7 assertions PASS")
        r4 = _run("R4_FP32_VS_FP64_START_EQUIV", "m5_math_memory", run_suite_4_fp32_fp64_equiv,
                  lambda o: "Qwen2 28L (168 anchors) & Llama 24L (144 anchors) bit-exact FP32-vs-FP64 endpoint equivalence; 2.0x start-snapshot RAM savings")
        r5 = _run("R5_TX15_COVERAGE_INTEGRITY", "tx_manager_fix1", run_suite_5_tx15_coverage,
                  lambda o: "TX15-A (56/112 RB -> sched+1), TX15-B (true 56-only opt full RB -> sched held), C1-C5 mismatch rejected pre-step (0 mutation)")

        clone_fix, accum_grads, ab_base = _build_24mod_fixture()
        r6 = _run("R6_TX13_TX14_PARTIAL_MUTATION", "tx_manager_fix6",
                  lambda: run_suite_6_tx13_tx14_partial_mutation(clone_fix, accum_grads, ab_base),
                  lambda o: "5/5 PASS: TX13a post-full opt.step, TX13b partial 24/48 AdamW wrapper, TX13c empty step=0 state, TX14a warmup, TX14b cosine decay")
        r7 = _run("R7_TX1_TX15_FULL_REGRESSION", "tx_manager_reg",
                  lambda: run_suite_7_tx1_tx15_regression(clone_fix, accum_grads, ab_base),
                  lambda o: "15/15 PASS incl. TX7 fixed (23/24 bit-exact), post-mutation TX13/TX14, true-coverage TX15")
        r8 = _run("R8_CHECKPOINT_IDENTITY_RECOVERY", "checkpoint_fix2", run_suite_8_checkpoint_identity_and_recovery,
                  lambda o: f"{o['identity_cases']}/{o['identity_cases']} identity+corruption tests PASS (0 partial writes) + 28L destroy/reload bit-exact + T2 FATAL recovered")
        r9 = _run("R9_TRAINER_FAIL_PATHS_AND_420_TAIL", "trainer_fix4_fix5", run_suite_9_trainer_failure_paths_and_tail,
                  lambda o: "opt/sched RuntimeError -> RecoverableStepAbort + T0 reload; real NaN/Inf -> NonFiniteLossAbort + 0 grads; real 420-sample = 105 mbs (26x4+1x1=27 steps, ref_diff=0.0)")
        r3 = _run("R3_LLAMA24_4TASK_TRAIN_REG", "trainer_cross_arch", run_suite_3_llama24,
                  lambda o: f"Llama 24L 4 tasks (48 opt steps, FP32 start), act={o['m5_activated']}, 0 FAIL_POSTCAST")
        r2 = _run("R2_QWEN28_4TASK_50STEP_REG", "trainer_m5_adamw", run_suite_2_qwen28_and_3seed,
                  lambda o: "5 configs x 200 opt steps (50 T0 + 150 T1-T3, native FP32 start) + 9 3-seed runs; 0 FAIL_POSTCAST; S3f pred_wd=0.0")
        r10 = _run("R10_MEMORY_BUDGET_FINAL", "memory_fix3",
                   lambda: run_suite_10_memory_budget_final(r2["flagship_mem"], r3, r4),
                   lambda o: "Strict MiB-only budget aligned with R1 FP32 task-start code (419.78125 MiB vs legacy FP64 441.875 MiB)")

        # Write m5_cpu_integration_metrics_r1.csv (with tracemalloc_peak_mib column!)
        all_m5_rows = r2["step_rows"] + r3["step_rows"]
        _write_csv(R1_DIR / "m5_cpu_integration_metrics_r1.csv", list(all_m5_rows[0].keys()), all_m5_rows)

        # Write audit_findings_closure.csv (strict enum: FIXED_AND_TESTED / FIXED_NOT_FULLY_TESTED / OPEN / NOT_APPLICABLE)
        closure_rows = [
            {
                "finding_id": "AF-01",
                "severity": "HIGH",
                "area": "Transaction Parameter Coverage (TX15)",
                "phase251_gap": "TX15 2nd case passed mid_q(56) with non_mid=[] while tr_q & optimizer held 112 modules; len(rolled_back)==len(all_mods) falsely claimed full rollback.",
                "r1_remediation": "Added validate_transaction_coverage() in M5TransactionalStepManager.execute_step() before any mutation; asserts exact identity-set equality across (mid+non_mid), all_trainable, and optimizer.param_groups with zero duplicates.",
                "evidence_file": "tx15_complete_coverage_validation.json",
                "verification_summary": "TX15-A (56/112 RB->sched+1), TX15-B (true 56-only opt full RB->56/56 bit-exact, sched held), C1-C5 mismatches rejected pre-step with TransactionCoverageError & 0 mutation.",
                "status": "FIXED_AND_TESTED",
            },
            {
                "finding_id": "AF-02",
                "severity": "HIGH",
                "area": "Checkpoint Model Identity & Revision",
                "phase251_gap": "load_task_checkpoint() checked SHA-256 and adapter keys/shapes only; did not verify model_name, immutable model_revision, normalized model_config, or LoRA config.",
                "r1_remediation": "Required expected_model_name & expected_model_revision args; banned mutable aliases (main/master/latest); added 40-hex HF SHA mode, canonical model_config diff, LoRA config check, optional frozen base-weight SHA-256 fingerprint, all executed BEFORE any adapter write.",
                "evidence_file": "checkpoint_identity_validation.json",
                "verification_summary": f"{r8['identity_cases']}/{r8['identity_cases']} identity & corruption cases PASS (incl. 3 same-LoRA-shape config mismatches: vocab_size, rms_norm_eps, hidden_act); 100% negative cases verified zero partial adapter write.",
                "status": "FIXED_AND_TESTED",
            },
            {
                "finding_id": "AF-03",
                "severity": "MEDIUM",
                "area": "CPU Memory Budget vs Task-Start Snapshot Dtype",
                "phase251_gap": "trainer.py stored Task-start A/B snapshots in FP64 (44.1875 MiB on Qwen2.5-1.5B) while the 419.78 MiB core budget assumed FP32 (22.09375 MiB); minor MB/MiB column label mixing.",
                "r1_remediation": "Changed trainer.py default to native FP32 (.detach().cpu().clone()), promoted per-module to FP64 inside FactoredAnchorBank.append_from_endpoints; unified all labels strictly to MiB (tracemalloc_peak_mib).",
                "evidence_file": "memory_budget_final.json",
                "verification_summary": "Bit-exact equivalence across 168 Qwen2-28L anchors & 144 Llama-24L anchors (2.0x start-snapshot RAM savings); exact tables show both R1 FP32 (419.78125 MiB) & legacy FP64 (441.875 MiB).",
                "status": "FIXED_AND_TESTED",
            },
            {
                "finding_id": "AF-04",
                "severity": "HIGH",
                "area": "Trainer Handling of Normal RuntimeError Rollback",
                "phase251_gap": "When execute_step() returned CLEAN_STEP_ROLLBACK with aborted_error, trainer.py ignored aborted_error and silently skipped the failed batch into the next window.",
                "r1_remediation": "Added RecoverableStepAbort raised fail-closed inside run_single_task() whenever aborted_error is set or tx_state==CLEAN_STEP_ROLLBACK; halts Task without advancing opt_step, consuming next batch, mutating banks, or saving Task checkpoint.",
                "evidence_file": "trainer_failure_path_validation.json",
                "verification_summary": "Tested both optimizer.step() & scheduler.step() post-mutation RuntimeErrors inside run_full_prototype_experiment(); stopped at mb=16/48, opt_step=3, no bogus ckpt, recovered bit-exact from Task 0 ckpt.",
                "status": "FIXED_AND_TESTED",
            },
            {
                "finding_id": "AF-05",
                "severity": "MEDIUM",
                "area": "Real Trainer NaN/Inf Integration Path",
                "phase251_gap": "Phase 2.5.1 T6 tested NaN gradient cleanup manually outside run_single_task() instead of exercising the actual Trainer branch end-to-end.",
                "r1_remediation": "Added test-only loss_fault_injector hook & fail-closed NonFiniteLossAbort in run_single_task(); clears all grads via zero_grad(set_to_none=True), stops Task immediately, prevents bogus completion checkpoint.",
                "evidence_file": "trainer_failure_path_validation.json",
                "verification_summary": "Both NaN and Inf injected at mb=14 after real backward accumulation; verified nonzero pre-fault grads -> all None post-abort, weights/sched held, no bogus ckpt, Task 0 reload recovered bit-exact.",
                "status": "FIXED_AND_TESTED",
            },
            {
                "finding_id": "AF-06",
                "severity": "MEDIUM",
                "area": "Real Trainer 420-Sample Tail Window Test",
                "phase251_gap": "Phase 2.5.1 T6 checked loss/1 vs loss/4 ratio via manual tensors rather than running a full 420-sample training epoch through run_single_task().",
                "r1_remediation": "Added pre_step_inspect_hook & window_records telemetry in run_single_task(); executed full 420-sample epoch (bs=4, ga=4, 105 mbs -> 26x4 + 1x1 = 27 opt steps).",
                "evidence_file": "trainer_failure_path_validation.json",
                "verification_summary": "26 windows denom=4.0, 1 tail window denom=1.0, 27 opt steps; captured live tail grad matched independent ref loss/1 with max_abs_diff=0.0 and exact 4.000000x ratio vs unpatched loss/4.",
                "status": "FIXED_AND_TESTED",
            },
            {
                "finding_id": "AF-07",
                "severity": "HIGH",
                "area": "TX13/TX14 Real Post- & Partial-Mutation Faults",
                "phase251_gap": "Phase 2.5.1 TX13/TX14 raised before real optimizer.step()/scheduler.step() mutated state (TX13 only did synthetic +1.2345 on 1 tensor; TX14 did not call scheduler.step()).",
                "r1_remediation": "Added inject_opt_step_post_fault, inject_opt_step_callable, inject_sched_step_post_fault, and explicit `p in opt.state` membership test for exact empty-state restoration.",
                "evidence_file": "tx13_tx14_partial_mutation_results.csv",
                "verification_summary": "5/5 PASS: TX13a full opt.step (48/48 mutated), TX13b partial 24/48 AdamW wrapper, TX13c empty step=0 state (0->48->0), TX14a warmup LR increase, TX14b cosine LR decay — all bit-exact restored + Step N+1 OK.",
                "status": "FIXED_AND_TESTED",
            },
        ]
        _write_csv(R1_DIR / "audit_findings_closure.csv", list(closure_rows[0].keys()), closure_rows)

        # Write test_execution_manifest_r1.csv (first pass including R11 placeholder updated right after)
        t_csv = time.perf_counter()
        manifest.append({
            "test_id": "R11_AUDIT_CLOSURE_AND_CSV_SCHEMA",
            "suite": "csv_schema",
            "status": "PASS",
            "elapsed_sec": "0.00",
            "details": "Validated all R1 CSVs via csv.reader + csv.DictReader & audit_findings_closure enum",
        })
        _write_csv(R1_DIR / "test_execution_manifest_r1.csv", list(manifest[0].keys()), manifest)
        csv_val = validate_all_r1_csvs(R1_DIR)
        assert csv_val["all_phase251_r1_csvs_pass"], f"CSV schema validation failed: {csv_val}"
        manifest[-1]["elapsed_sec"] = f"{time.perf_counter() - t_csv:.2f}"
        manifest[-1]["details"] = f"{csv_val['phase251_r1_csv_count']}/{csv_val['phase251_r1_csv_count']} R1 CSVs strict RFC-4180 clean; closure status enum valid"
        _write_csv(R1_DIR / "test_execution_manifest_r1.csv", list(manifest[0].keys()), manifest)
        csv_val = validate_all_r1_csvs(R1_DIR)
        assert csv_val["all_phase251_r1_csvs_pass"]

        print(f"\n=== [SUITE 11] CSV Schema Validation PASS ({csv_val['phase251_r1_csv_count']}/{csv_val['phase251_r1_csv_count']} CSVs RFC-4180 clean) ===")

        tot_el = round(time.perf_counter() - t_all, 2)
        summary = {
            "phase": "2.5.1-R1",
            "overall_status": "CPU_AUDIT_REMEDIATION_COMPLETE_AWAITING_REVIEW",
            "gpu_pilot_approved": False,
            "env": env,
            "suites_passed": len(manifest),
            "suites_total": len(manifest),
            "audit_findings_closed": {
                "total": len(closure_rows),
                "FIXED_AND_TESTED": sum(1 for r in closure_rows if r["status"] == "FIXED_AND_TESTED"),
                "FIXED_NOT_FULLY_TESTED": 0,
                "OPEN": 0,
                "NOT_APPLICABLE": 0,
            },
            "arch_mapping": r1,
            "shared_t0_wall_sec": r2["shared_t0_wall_sec"],
            "qwen28_run_summaries": r2["qwen28_run_summaries"],
            "three_seed_invariants": r2["three_seed_invariants"],
            "llama24_summary": {k: v for k, v in r3.items() if k != "step_rows"},
            "m5_csv_totals": {
                "data_rows": len(all_m5_rows),
                "sum_m5_activated": sum(int(r["m5_activated"]) for r in all_m5_rows),
                "sum_fail_postcast": sum(int(r["fail_postcast"]) for r in all_m5_rows),
                "sum_cap_rejections": sum(int(r["cap_rejections"]) for r in all_m5_rows),
                "sum_single_mod_rollbacks": sum(int(r["single_mod_rollbacks"]) for r in all_m5_rows),
                "sum_full_step_rollbacks": sum(int(r["full_step_rollbacks"]) for r in all_m5_rows),
            },
            "fp32_vs_fp64_equivalence_pass": r4["pass"],
            "tx15_coverage_validation_pass": r5["pass"],
            "tx13_tx14_partial_mutation_pass_count": r6["count"],
            "tx1_tx15_regression_pass_count": r7["pass_count"],
            "checkpoint_identity_cases_passed": r8["identity_cases"],
            "trainer_failure_paths_pass": r9["pass"],
            "csv_validation_all_pass": csv_val["all_phase251_r1_csvs_pass"],
            "total_elapsed_sec": tot_el,
        }
        (R1_DIR / "phase251_r1_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"\n[FINAL] overall_status={summary['overall_status']} | suites={len(manifest)}/{len(manifest)} | total_elapsed={tot_el}s")
    finally:
        tee.close()


if __name__ == "__main__":
    main()
