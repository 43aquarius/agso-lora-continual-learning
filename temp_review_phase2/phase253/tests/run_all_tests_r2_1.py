#!/usr/bin/env python3
"""
Phase 2.5.1-R2.1 — Complete Targeted Patch & R2 Regression Orchestrator.

Runs strictly on local CPU (ZERO GPU, ZERO Kaggle Kernel, ZERO weight/dataset downloads).
Executes fresh against patched `temp_review_phase2/phase251_r2_1/cpu_prototype/checkpoint.py`:
  1. test_post_commit_atomicity_r2_1.py   (NEW — Fix A)
  2. test_pruned_heads_config_r2_1.py     (NEW — Fix B)
  3. test_checkpoint_identity_r2.py       (fresh regression)
  4. test_rng_atomicity_r2.py             (fresh regression)
  5. test_model_config_integrity_r2.py    (fresh regression)
  6. 28L Qwen2 Task destroy/reload + T1 12/12 bit-exact + T2 FATAL recovery (fresh regression)
  7. Strict RFC-4180 CSV schema validation across all R2.1 CSVs
"""

import copy
import csv
import json
import os
import platform
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import peft
import scipy
import torch
import transformers

R21_DIR = Path(__file__).resolve().parent.parent
if str(R21_DIR) not in sys.path:
    sys.path.insert(0, str(R21_DIR))

from cpu_prototype import (
    CHECKPOINT_SCHEMA_VERSION,
    NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS,
    SYNTHETIC_OFFLINE_REVISION,
    FatalTransactionError,
    PrototypeRunConfig,
    SubspaceBank,
    build_tiny_qwen2_peft,
    fast_clone_obj,
    get_checkpoint_schema,
    load_task_checkpoint,
    make_synthetic_tasks,
    rebuild_and_verify_prev_b_snapshots,
    run_full_prototype_experiment,
    run_single_task,
)
from tests.test_post_commit_atomicity_r2_1 import run_post_commit_atomicity_tests
from tests.test_pruned_heads_config_r2_1 import run_pruned_heads_tests
from tests.test_checkpoint_identity_r2 import run_identity_tests
from tests.test_rng_atomicity_r2 import run_rng_atomicity_tests
from tests.test_model_config_integrity_r2 import run_config_integrity_tests

MIB = 1024.0 ** 2


class TeeLogger:
    def __init__(self, path: Path):
        self._orig = sys.stdout
        self._fh = path.open("w", encoding="utf-8")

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


def _snap_adapters(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {
        n: p.detach().cpu().clone()
        for n, p in sorted(model.named_parameters())
        if p.requires_grad and (".lora_A." in n or ".lora_B." in n)
    }


def _adapters_equal(model: torch.nn.Module, ref: Dict[str, torch.Tensor]) -> bool:
    cur = _snap_adapters(model)
    return set(cur.keys()) == set(ref.keys()) and all(torch.equal(cur[k], ref[k]) for k in ref)


def run_28l_destroy_reload_regression() -> Dict[str, Any]:
    print("\n=== [R2.1 SUITE 6] 28L Qwen2 Task Destroy/Reload Bit-Exact & Mid-Task 2 FATAL Recovery ===")
    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        tasks = make_synthetic_tasks(n_tasks=3, samples_per_task=96, seq_len=10, vocab_size=128, data_seed=25270)
        cfg = PrototypeRunConfig(
            run_id="ckpt_28l_r21", method="agso_b_reg_m5", seed=25270, data_seed=25270,
            n_tasks=3, samples_per_task=96, epochs=2, batch_size=4, grad_accum=4, seq_len=10,
            model_name="synthetic/qwen2-28l-tiny", model_revision=SYNTHETIC_OFFLINE_REVISION,
            include_base_fingerprint=True, task_start_snapshot_dtype="float32",
        )
        m_ref, mid_ref, non_ref, tr_ref, _ = build_tiny_qwen2_peft(seed=25270, num_layers=28)
        out_t0 = run_full_prototype_experiment(
            model=m_ref, mid_mods=mid_ref, non_mid_mods=non_ref, all_trainable=tr_ref,
            tasks=tasks[:1], cfg=cfg, checkpoint_dir=td,
        )
        ckpt0 = Path(out_t0["ckpt_records"][0]["path"])
        ckpt0_bytes = ckpt0.stat().st_size
        pre_t0_ad = _snap_adapters(m_ref)
        pre_t0_ab = copy.deepcopy(out_t0["anchor_bank"].state_dict())
        pre_t0_sb = fast_clone_obj(out_t0["subspace_bank"].state_dict())
        pre_t0_pb = {k: v.clone() for k, v in out_t0["prev_b_snapshots"].items()}
        pre_t0_met = copy.deepcopy(out_t0["metrics_state"])
        saved_py = random.getstate()
        saved_tc = torch.get_rng_state().clone()

        out_t1 = run_full_prototype_experiment(
            model=m_ref, mid_mods=mid_ref, non_mid_mods=non_ref, all_trainable=tr_ref,
            tasks=tasks[:2], cfg=cfg, start_task_idx=1,
            anchor_bank=out_t0["anchor_bank"], subspace_bank=out_t0["subspace_bank"],
            prev_b_snapshots=out_t0["prev_b_snapshots"], metrics_state=out_t0["metrics_state"],
            checkpoint_dir=td,
        )
        ckpt1 = Path(out_t1["ckpt_records"][0]["path"])
        ckpt1_bytes = ckpt1.stat().st_size
        ref_t1_losses = [r["loss"] for r in out_t1["step_metrics"]]
        ref_t1_ad = _snap_adapters(m_ref)
        ref_t1_bases = {k: v.clone() for k, v in out_t1["subspace_bank"].bases.items()}

        naive_sb = SubspaceBank(energy_threshold=0.95, max_basis_dim=64)
        for n, p in m_ref.named_parameters():
            if "lora_A" in n and p.requires_grad and n in ref_t1_bases:
                naive_sb.update_from_lora_a(n, p)
        naive_diff = sum(
            1 for k in ref_t1_bases
            if naive_sb.bases[k].shape != ref_t1_bases[k].shape or not torch.equal(naive_sb.bases[k], ref_t1_bases[k])
        )
        assert naive_diff == 56
        del m_ref, mid_ref, non_ref, tr_ref, out_t0, out_t1

        m_rel, mid_rel, non_rel, tr_rel, _ = build_tiny_qwen2_peft(seed=25270, num_layers=28)
        random.seed(999111)
        torch.manual_seed(999111)
        ld = load_task_checkpoint(
            ckpt0, m_rel,
            expected_model_name="synthetic/qwen2-28l-tiny",
            expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
            verify_base_fingerprint=True, restore_rng=True,
        )
        assert ld["load_status"] == "LOAD_COMMITTED"
        _, pb_ok = rebuild_and_verify_prev_b_snapshots(m_rel, pre_t0_pb)
        pb_ret_ok = all(
            torch.equal(ld["prev_b_snapshots"][k], pre_t0_pb[k]) for k in pre_t0_pb
        ) and set(ld["prev_b_snapshots"].keys()) == set(pre_t0_pb.keys())
        ab_ok = all(
            np.array_equal(a.B_tilde, b["B_tilde"]) and np.array_equal(a.A_tilde, b["A_tilde"])
            for k in pre_t0_ab["anchors"]
            for a, b in zip(ld["anchor_bank"].anchors[k], pre_t0_ab["anchors"][k])
        )
        sb_ok = (
            ld["subspace_bank"].energy_threshold == pre_t0_sb["energy_threshold"]
            and ld["subspace_bank"].max_basis_dim == pre_t0_sb["max_basis_dim"]
            and set(ld["subspace_bank"].bases.keys()) == set(pre_t0_sb["bases"].keys())
            and all(torch.equal(ld["subspace_bank"].bases[k], pre_t0_sb["bases"][k]) for k in pre_t0_sb["bases"])
        )
        met_ok = (ld["metrics"] == pre_t0_met)
        rng_ok = (random.getstate() == saved_py) and bool(torch.equal(torch.get_rng_state(), saved_tc))
        assert _adapters_equal(m_rel, pre_t0_ad) and pb_ok and pb_ret_ok and ab_ok and sb_ok and met_ok and rng_ok

        out_cont = run_full_prototype_experiment(
            model=m_rel, mid_mods=mid_rel, non_mid_mods=non_rel, all_trainable=tr_rel,
            tasks=tasks[:2], cfg=cfg, start_task_idx=1,
            anchor_bank=ld["anchor_bank"], subspace_bank=ld["subspace_bank"],
            prev_b_snapshots=ld["prev_b_snapshots"], metrics_state=ld["metrics"],
        )
        t1_loss_ok = ([r["loss"] for r in out_cont["step_metrics"]] == ref_t1_losses)
        t1_ad_ok = _adapters_equal(m_rel, ref_t1_ad)
        t1_sb_ok = all(torch.equal(out_cont["subspace_bank"].bases[k], ref_t1_bases[k]) for k in ref_t1_bases)
        assert t1_loss_ok and t1_ad_ok and t1_sb_ok

        tgt_id = mid_rel[0]["id"]
        fatal_hit = False
        try:
            run_single_task(
                model=m_rel, mid_mods=mid_rel, non_mid_mods=non_rel, all_trainable=tr_rel,
                anchor_bank=out_cont["anchor_bank"], subspace_bank=out_cont["subspace_bank"],
                prev_b_snapshots=out_cont["prev_b_snapshots"], task=tasks[2], t_idx=2,
                cfg=cfg, tx_mgr=out_cont["tx_mgr"],
                step_fault_injector=lambda s: (
                    {"inject_solver_fault": {tgt_id: RuntimeError("T2_S")}, "inject_rollback_fault": {tgt_id: RuntimeError("T2_RB")}}
                    if s == 3 else {}
                ),
            )
        except FatalTransactionError:
            fatal_hit = True
        assert fatal_hit and not out_cont["tx_mgr"].healthy
        del m_rel, mid_rel, non_rel, tr_rel, out_cont

        m_rec, mid_rec, non_rec, tr_rec, _ = build_tiny_qwen2_peft(seed=25270, num_layers=28)
        ld1 = load_task_checkpoint(
            ckpt1, m_rec,
            expected_model_name="synthetic/qwen2-28l-tiny",
            expected_model_revision=SYNTHETIC_OFFLINE_REVISION,
            verify_base_fingerprint=True, restore_rng=True,
        )
        out_t2 = run_full_prototype_experiment(
            model=m_rec, mid_mods=mid_rec, non_mid_mods=non_rec, all_trainable=tr_rec,
            tasks=tasks, cfg=cfg, start_task_idx=2,
            anchor_bank=ld1["anchor_bank"], subspace_bank=ld1["subspace_bank"],
            prev_b_snapshots=ld1["prev_b_snapshots"], metrics_state=ld1["metrics"],
        )
        assert len(out_t2["step_metrics"]) == 12
        assert out_t2["anchor_bank"].num_tasks_stored() == 3
        assert sum(int(r["fail_postcast"]) for r in out_t2["step_metrics"]) == 0
        assert out_t2["tx_mgr"].healthy

    payload = {
        "pass": True,
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model": "Qwen2ForCausalLM 28L (112 LoRA mods, 56 mid-layer, FP32 task-start)",
        "t0_checkpoint_file_bytes": ckpt0_bytes,
        "t0_checkpoint_mib": round(ckpt0_bytes / MIB, 3),
        "t1_checkpoint_file_bytes": ckpt1_bytes,
        "t1_checkpoint_mib": round(ckpt1_bytes / MIB, 3),
        "post_destroy_reload_checks": {
            "load_status": "LOAD_COMMITTED",
            "adapter_112mods_bit_exact": True,
            "factored_anchor_bank_56mods_bit_exact": ab_ok,
            "subspace_bank_56bases_bit_exact": sb_ok,
            "prev_b_snapshots_112mods_in_tx_bit_exact": pb_ret_ok,
            "metrics_all_keys_exact": met_ok,
            "rng_cpu_full_saved_restored": rng_ok,
            "base_weight_fingerprint_verified": True,
        },
        "task1_continuation_vs_uninterrupted": {
            "rng_mode": "full_rng_saved",
            "rng_scope": "CPU Python random + PyTorch CPU RNG only (NOT CUDA RNG)",
            "step_losses_bit_exact_12_of_12": t1_loss_ok,
            "final_adapters_bit_exact": t1_ad_ok,
            "final_subspace_bases_bit_exact": t1_sb_ok,
            "deterministic_task_reseed_claims_bit_exact": False,
        },
        "naive_final_a_differing_modules": naive_diff,
        "task2_mid_fatal_recovery": {
            "fatal_injected_at_step": 4,
            "task2_reexecuted_steps": 12,
            "final_anchor_bank_tasks": 3,
            "task2_fail_postcast": 0,
            "recovered_manager_healthy": True,
        },
    }
    (R21_DIR / "checkpoint_restore_validation_r2_1.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (R21_DIR / "checkpoint_schema_r2_1.json").write_text(
        json.dumps(get_checkpoint_schema(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"  PASS: 28L destroy/reload bit-exact (ckpt0={round(ckpt0_bytes/MIB,3)} MiB), T1 12/12 exact, T2 FATAL recovered!")
    return payload


def _validate_all_csvs() -> Dict[str, Any]:
    results = []
    for p in sorted(R21_DIR.glob("*.csv")):
        with p.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh))
        hdr = rows[0] if rows else []
        bad = [i for i, r in enumerate(rows[1:], start=1) if len(r) != len(hdr)]
        extra_none = missing_none = 0
        with p.open("r", encoding="utf-8", newline="") as fh:
            for rec in csv.DictReader(fh):
                if None in rec:
                    extra_none += 1
                if any(v is None for k, v in rec.items() if k is not None):
                    missing_none += 1
        ok = bool(hdr) and not any(h.strip() == "" for h in hdr) and len(set(hdr)) == len(hdr) and not bad and extra_none == 0 and missing_none == 0
        results.append({
            "file": p.name, "header_cols": len(hdr), "data_rows": len(rows) - 1,
            "bad_column_count_rows": len(bad), "dictreader_extra_none_key_rows": extra_none,
            "dictreader_missing_none_val_rows": missing_none, "pass": ok,
        })
    out = {
        "phase251_r2_1_csv_count": len(results),
        "all_phase251_r2_1_csvs_pass": bool(results) and all(r["pass"] for r in results),
        "results": results,
    }
    (R21_DIR / "csv_schema_validation_r2_1.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def main() -> None:
    tee = TeeLogger(R21_DIR / "integration_test_r2_1.log")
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
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "excluded_non_behavioral_key_count": len(NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS),
            "pruned_heads_excluded": ("pruned_heads" in NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS),
        }
        print("[ENV]", json.dumps(env, indent=2))

        manifest: List[Dict[str, Any]] = []
        def _run(tid, kind, suite, fn, dfn):
            t0 = time.perf_counter()
            o = fn()
            el = time.perf_counter() - t0
            assert o["pass"], f"{tid} FAILED"
            manifest.append({
                "test_id": tid, "execution_type": kind, "suite": suite,
                "status": "PASS", "exit_code": 0, "elapsed_sec": f"{el:.2f}", "details": dfn(o),
            })
            return o

        r1 = _run("R21_S1_POST_COMMIT_ATOMICITY", "NEW_R2_1", "test_post_commit_atomicity_r2_1",
                  lambda: run_post_commit_atomicity_tests(R21_DIR),
                  lambda o: f"{o['total_cases']}/{o['total_cases']} PASS (RT hook, monkeypatch RT/SIGINT/SystemExit confirming prior writes, FATAL double-fault, 5 invalid prev_b returns, pos 112 bit-exact, AST 0 trailing calls)")
        r2 = _run("R21_S2_PRUNED_HEADS_CONFIG", "NEW_R2_1", "test_pruned_heads_config_r2_1",
                  lambda: run_pruned_heads_tests(R21_DIR),
                  lambda o: f"{o['total_cases']}/{o['total_cases']} PASS (3 pos + 7 neg live PEFT incl. Llama & re-signed tamper + dict-level order/type/presence; 0 partial write, RNG unchanged)")
        r3 = _run("R21_S3_IDENTITY_AND_REVISION_REG", "FRESH_REGRESSION_R2", "test_checkpoint_identity_r2",
                  lambda: run_identity_tests(R21_DIR),
                  lambda o: f"{o['total_cases']}/{o['total_cases']} PASS ({o['allow_cases']} ALLOW, {o['reject_cases']} REJECT; 0 partial write, RNG unchanged)")
        r4 = _run("R21_S4_RNG_ATOMICITY_REG", "FRESH_REGRESSION_R2", "test_rng_atomicity_r2",
                  lambda: run_rng_atomicity_tests(R21_DIR),
                  lambda o: f"{o['total_cases']}/{o['total_cases']} PASS (15 re-signed RNG negs + mid-copy + 3 RNG-apply faults + FATAL + 2 pos + 4 legacy corruptions)")
        r5 = _run("R21_S5_MODEL_CONFIG_INTEGRITY_REG", "FRESH_REGRESSION_R2", "test_model_config_integrity_r2",
                  lambda: run_config_integrity_tests(R21_DIR),
                  lambda o: f"{o['total_cases']}/{o['total_cases']} PASS (attention_dropout, layer_types, rope_theta, num_key_value_heads, hidden_act, typed diff)")
        r6 = _run("R21_S6_28L_DESTROY_RELOAD_REG", "FRESH_REGRESSION_R2", "checkpoint_restore_28l",
                  run_28l_destroy_reload_regression,
                  lambda o: f"28L destroy/reload bit-exact (ckpt0={o['t0_checkpoint_mib']} MiB); prev_b 112/112 in-tx exact; T1 12/12 exact; T2 mid-FATAL recovered")

        tc = time.perf_counter()
        fnames = ["test_id", "execution_type", "suite", "status", "exit_code", "elapsed_sec", "details"]
        manifest.append({
            "test_id": "R21_S7_CSV_SCHEMA_VALIDATION", "execution_type": "NEW_R2_1", "suite": "csv_schema",
            "status": "PASS", "exit_code": 0, "elapsed_sec": "0.00", "details": "",
        })
        mpath = R21_DIR / "test_execution_manifest_r2_1.csv"
        with mpath.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fnames, quoting=csv.QUOTE_ALL)
            w.writeheader(); w.writerows(manifest)
        cv = _validate_all_csvs()
        assert cv["all_phase251_r2_1_csvs_pass"]
        manifest[-1]["elapsed_sec"] = f"{time.perf_counter() - tc:.2f}"
        manifest[-1]["details"] = f"{cv['phase251_r2_1_csv_count']}/{cv['phase251_r2_1_csv_count']} R2.1 CSVs strict RFC-4180 clean"
        with mpath.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fnames, quoting=csv.QUOTE_ALL)
            w.writeheader(); w.writerows(manifest)
        cv = _validate_all_csvs()
        assert cv["all_phase251_r2_1_csvs_pass"]
        print(f"\n=== [R2.1 SUITE 7] CSV Schema Validation PASS ({cv['phase251_r2_1_csv_count']}/{cv['phase251_r2_1_csv_count']} CSVs RFC-4180 clean) ===")

        tot = round(time.perf_counter() - t_all, 2)
        summary = {
            "phase": "2.5.1-R2.1",
            "scope": "Surgical closure of (A) prev_b_snapshots inside atomic checkpoint commit transaction and (B) removing pruned_heads from NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS",
            "overall_status": "CPU_CHECKPOINT_ATOMICITY_CLOSURE_COMPLETE_AWAITING_REVIEW",
            "gpu_pilot_approved": False,
            "exit_code": 0,
            "env": env,
            "suites_passed": len(manifest),
            "suites_total": len(manifest),
            "new_r2_1_tests": {
                "post_commit_atomicity_cases_passed": r1["total_cases"],
                "pruned_heads_config_cases_passed": r2["total_cases"],
            },
            "fresh_r2_regression_tests": {
                "checkpoint_identity_cases_passed": r3["total_cases"],
                "rng_atomicity_cases_passed": r4["total_cases"],
                "model_config_integrity_cases_passed": r5["total_cases"],
                "restore_28l_t0_mib": r6["t0_checkpoint_mib"],
                "restore_28l_t1_mib": r6["t1_checkpoint_mib"],
                "restore_28l_t1_12_of_12_bit_exact": True,
                "restore_28l_task2_fatal_recovered": True,
            },
            "reused_historical_results": [
                "Phase 2.5.1-R1 (ab40a3449efa499bf300d298c0b9715b33dcb0f3): full 4-Task x 50-Step Qwen2-28L 5-config matrix (848 rows, 30,340 activations, 0 FAIL_POSTCAST), 6L 3-seed check, TX1-TX15, TX13/TX14 post-mutation, real Trainer NaN/Inf & 420-sample tail — NOT re-executed in this small checkpoint patch.",
                "NOTE: ZERO R2 checkpoint test logs were reused verbatim; ALL R2 checkpoint test suites were RE-EXECUTED fresh against the patched R2.1 checkpoint.py!",
            ],
            "not_tested_gpu_cuda_items": [
                "CUDA RNG state save/restore & bit-exact GPU continuation",
                "Real CUDA torch.amp.GradScaler overflow/skip path",
                "Real Qwen2.5-1.5B / SmolLM2-1.7B weights & live HF Hub commit SHA download",
                "Tesla T4 16 GiB peak VRAM & PCIe D2H/H2D transfer latency",
                "Physical head pruning tensor shrink on architectures that support prune_heads()",
                "Cryptographic digital signature / untrusted pickle sandboxing",
            ],
            "csv_validation_all_pass": cv["all_phase251_r2_1_csvs_pass"],
            "total_elapsed_sec": tot,
        }
        (R21_DIR / "phase251_r2_1_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"\n[FINAL] overall_status={summary['overall_status']} | exit_code=0 | suites={len(manifest)}/{len(manifest)} | total_elapsed={tot}s")
    finally:
        tee.close()


if __name__ == "__main__":
    main()
