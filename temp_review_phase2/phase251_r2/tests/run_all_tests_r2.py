#!/usr/bin/env python3
"""
Phase 2.5.1-R2 — Focused Checkpoint Hardening & Regression Orchestrator.

Runs strictly on local CPU (ZERO GPU, ZERO Kaggle Kernel, ZERO weight/dataset downloads).
Executes:
  1. test_checkpoint_identity_r2.py   (default fail-closed HF revision, trainer inheritance, missing PEFT config)
  2. test_rng_atomicity_r2.py         (isolated pre-write RNG validation, mid-copy/RNG rollback, FATAL, 4 legacy corruptions)
  3. test_model_config_integrity_r2.py (attention_dropout, layer_types, rope_theta, num_key_value_heads, hidden_act, typed diff)
  4. Full 28L Qwen2 Task destroy/reload + Task 1 12/12 bit-exact continuation + Task 2 FATAL recovery regression
  5. Strict RFC-4180 CSV schema validation across all R2 CSVs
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

R2_DIR = Path(__file__).resolve().parent.parent
if str(R2_DIR) not in sys.path:
    sys.path.insert(0, str(R2_DIR))

from cpu_prototype import (
    CHECKPOINT_SCHEMA_VERSION,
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


def run_suite_4_28l_restore_regression() -> Dict[str, Any]:
    print("\n=== [R2 SUITE 4] 28L Qwen2 Task Destroy/Reload Bit-Exact & Mid-Task 2 FATAL Recovery ===")
    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        tasks = make_synthetic_tasks(n_tasks=3, samples_per_task=96, seq_len=10, vocab_size=128, data_seed=25270)
        cfg = PrototypeRunConfig(
            run_id="ckpt_28l_r2", method="agso_b_reg_m5", seed=25270, data_seed=25270,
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

        # Destroy original instance completely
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
        assert _adapters_equal(m_rel, pre_t0_ad) and pb_ok and ab_ok and sb_ok and met_ok and rng_ok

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

        # Mid-Task 2 FATAL -> destroy -> reload Task 1 ckpt -> re-execute Task 2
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
            "prev_b_snapshots_112mods_rebuilt_bit_exact": pb_ok,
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
        "proves_subspace_bases_not_rebuildable_from_final_A_alone": {
            "modules_differing_after_t1": naive_diff,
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
        "corruption_rejection_tests_ref": "rng_atomicity_validation_r2.json (LEGACY_C1..C4 all PASS)",
    }
    (R2_DIR / "checkpoint_restore_validation_r2.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (R2_DIR / "checkpoint_schema_r2.json").write_text(
        json.dumps(get_checkpoint_schema(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"  PASS: 28L destroy/reload bit-exact (ckpt0={round(ckpt0_bytes/MIB,3)} MiB), T1 12/12 exact, T2 FATAL recovered!")
    return payload


def _validate_all_r2_csvs() -> Dict[str, Any]:
    results = []
    for p in sorted(R2_DIR.glob("*.csv")):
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
        "phase251_r2_csv_count": len(results),
        "all_phase251_r2_csvs_pass": bool(results) and all(r["pass"] for r in results),
        "results": results,
    }
    (R2_DIR / "csv_schema_validation_r2.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def main() -> None:
    tee = TeeLogger(R2_DIR / "integration_test_r2.log")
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
        }
        print("[ENV]", json.dumps(env, indent=2))

        manifest: List[Dict[str, Any]] = []
        def _run(tid, suite, fn, dfn):
            t0 = time.perf_counter()
            o = fn()
            el = time.perf_counter() - t0
            assert o["pass"], f"{tid} FAILED"
            manifest.append({"test_id": tid, "suite": suite, "status": "PASS", "elapsed_sec": f"{el:.2f}", "details": dfn(o)})
            return o

        r1 = _run("R2_S1_IDENTITY_AND_REVISION", "test_checkpoint_identity_r2", lambda: run_identity_tests(R2_DIR),
                  lambda o: f"{o['total_cases']}/{o['total_cases']} PASS ({o['allow_cases']} ALLOW, {o['reject_cases']} REJECT; 0 partial write, RNG unchanged; incl. trainer inheritance & missing PEFT config)")
        r2 = _run("R2_S2_RNG_ATOMICITY_AND_CORRUPTIONS", "test_rng_atomicity_r2", lambda: run_rng_atomicity_tests(R2_DIR),
                  lambda o: f"{o['total_cases']}/{o['total_cases']} PASS (15 re-signed RNG negs + mid-copy + 3 RNG-apply faults + FATAL_CHECKPOINT_LOAD + 2 pos + 4 legacy corruptions)")
        r3 = _run("R2_S3_MODEL_CONFIG_INTEGRITY", "test_model_config_integrity_r2", lambda: run_config_integrity_tests(R2_DIR),
                  lambda o: f"{o['total_cases']}/{o['total_cases']} PASS (attention_dropout, layer_types, rope_theta, num_key_value_heads, hidden_act w/ identical LoRA shapes + strict type checks + metadata allowlist)")
        r4 = _run("R2_S4_28L_DESTROY_RELOAD_REG", "checkpoint_restore_28l", run_suite_4_28l_restore_regression,
                  lambda o: f"28L destroy/reload bit-exact (ckpt0={o['t0_checkpoint_mib']} MiB); T1 12/12 exact; naive-A differs 56/56; T2 mid-FATAL recovered")

        tc = time.perf_counter()
        manifest.append({"test_id": "R2_S5_CSV_SCHEMA_VALIDATION", "suite": "csv_schema", "status": "PASS", "elapsed_sec": "0.00", "details": ""})
        mpath = R2_DIR / "test_execution_manifest_r2.csv"
        with mpath.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["test_id", "suite", "status", "elapsed_sec", "details"], quoting=csv.QUOTE_ALL)
            w.writeheader(); w.writerows(manifest)
        cv = _validate_all_r2_csvs()
        assert cv["all_phase251_r2_csvs_pass"]
        manifest[-1]["elapsed_sec"] = f"{time.perf_counter() - tc:.2f}"
        manifest[-1]["details"] = f"{cv['phase251_r2_csv_count']}/{cv['phase251_r2_csv_count']} R2 CSVs strict RFC-4180 clean"
        with mpath.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["test_id", "suite", "status", "elapsed_sec", "details"], quoting=csv.QUOTE_ALL)
            w.writeheader(); w.writerows(manifest)
        cv = _validate_all_r2_csvs()
        assert cv["all_phase251_r2_csvs_pass"]
        print(f"\n=== [R2 SUITE 5] CSV Schema Validation PASS ({cv['phase251_r2_csv_count']}/{cv['phase251_r2_csv_count']} CSVs RFC-4180 clean) ===")

        tot = round(time.perf_counter() - t_all, 2)
        summary = {
            "phase": "2.5.1-R2",
            "scope": "Targeted checkpoint identity, default immutable HF revision, RNG atomicity & canonical config hardening (NOT a full retraining phase)",
            "overall_status": "CPU_CHECKPOINT_HARDENING_COMPLETE_AWAITING_REVIEW",
            "gpu_pilot_approved": False,
            "env": env,
            "suites_passed": len(manifest),
            "suites_total": len(manifest),
            "identity_and_revision_cases": r1,
            "rng_atomicity_and_corruption_cases": r2,
            "model_config_integrity_cases": r3,
            "restore_28l_regression": {
                "pass": True,
                "t0_checkpoint_mib": r4["t0_checkpoint_mib"],
                "t1_checkpoint_mib": r4["t1_checkpoint_mib"],
                "t1_losses_bit_exact_12_of_12": True,
                "naive_final_a_differing_modules": 56,
                "task2_fatal_recovered": True,
            },
            "csv_validation_all_pass": cv["all_phase251_r2_csvs_pass"],
            "not_tested_in_r2": [
                "CUDA RNG bit-exact state save/restore",
                "Real CUDA torch.amp.GradScaler overflow/skip path",
                "Real Qwen2.5-1.5B / SmolLM2-1.7B weights & live HF Hub commit SHA download",
                "Tesla T4 16 GiB peak VRAM & PCIe D2H/H2D transfer latency",
                "Cryptographic signature / untrusted pickle sandboxing (SHA-256 is accidental corruption check only)",
                "Full 4-task x 50-step retraining matrix (previously executed fresh in Phase 2.5.1-R1 ab40a34; out of scope for targeted R2)",
            ],
            "total_elapsed_sec": tot,
        }
        (R2_DIR / "phase251_r2_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"\n[FINAL] overall_status={summary['overall_status']} | suites={len(manifest)}/{len(manifest)} | total_elapsed={tot}s")
    finally:
        tee.close()


if __name__ == "__main__":
    main()
