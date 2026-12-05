#!/usr/bin/env python3
"""
Phase 2.5.3 — Master CPU-only Regression + Remediation Test Orchestrator.

Runs strictly on local CPU (ZERO GPU, ZERO CUDA kernel execution, ZERO Kaggle Kernel,
ZERO model weight downloads, ZERO package installs).

Executes:
  [A] ALL untouched Phase 2.5.1-R2.1 regression suites (6 functional suites against patched phase253/cpu_prototype)
  [B] BLK-01 Device interface, eval_synthetic_nll, attention_mask, labels=-100, b_reg, autocast
  [C] BLK-02 Scheme A lock (forbid GradScaler) + CPU backward NaN/Inf loss & gradient safety
  [D] BLK-04 Transaction rollback, explicit CUDA sync policy, OOM vs sticky CUDA context fatal
  [E] BLK-03 RNG completeness (CPU bit-exact + FakeCudaAdapter CUDA RNG plumbing)
  [F] BLK-05.3 BF16 / FP16 / FP32 raw-byte tensor fingerprints
  [G] BLK-05.1/5.2/5.4 In-place rollback data_ptr reuse, zero double-clone, runtime cache
  [H] Sections 8 & 9 Model/version compatibility + independent 6*h memory formula cross-check
  [I] Static negative-presence scan (Phase 2.5.2 BEFORE vs Phase 2.5.3 AFTER) + RFC-4180 CSV check
"""

import csv
import hashlib
import json
import os
import platform
import re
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

P253_DIR = Path(__file__).resolve().parent.parent
EV_DIR = P253_DIR / "evidence"
if str(P253_DIR) not in sys.path:
    sys.path.insert(0, str(P253_DIR))

from cpu_prototype import CHECKPOINT_SCHEMA_VERSION, TRAINING_AMP_SCHEME
from tests.test_post_commit_atomicity_r2_1 import run_post_commit_atomicity_tests
from tests.test_pruned_heads_config_r2_1 import run_pruned_heads_tests
from tests.test_checkpoint_identity_r2 import run_identity_tests
from tests.test_rng_atomicity_r2 import run_rng_atomicity_tests
from tests.test_model_config_integrity_r2 import run_config_integrity_tests
from tests.run_all_tests_r2_1 import run_28l_destroy_reload_regression
from tests.test_phase253_cuda_remediation import (
    run_suite_b_device_interface,
    run_suite_c_gradient_safety,
    run_suite_d_transaction_and_errors,
    run_suite_e_rng_recovery,
    run_suite_f_bf16_fingerprint,
    run_suite_g_rollback_allocation_and_cache,
    run_suite_h_compat_and_memory,
)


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


def run_static_presence_scan() -> Dict[str, Any]:
    proto_dir = P253_DIR / "cpu_prototype"
    corpus = "\n".join(p.read_text(encoding="utf-8") for p in sorted(proto_dir.glob("*.py")))
    checks = {
        "has_torch_cuda_synchronize": "torch.cuda.synchronize" in corpus,
        "has_torch_cuda_get_rng_state_all": "torch.cuda.get_rng_state_all" in corpus,
        "has_torch_cuda_set_rng_state_all": "torch.cuda.set_rng_state_all" in corpus,
        "has_torch_cuda_manual_seed_all": "torch.cuda.manual_seed_all" in corpus,
        "has_torch_cuda_empty_cache": "torch.cuda.empty_cache" in corpus,
        "has_torch_amp_autocast": "torch.amp.autocast" in corpus,
        "has_scheme_a_lock": TRAINING_AMP_SCHEME in corpus,
        "has_grad_scaler_rejection": "UnsupportedGradScalerError" in corpus,
        "has_grad_isfinite_check_before_step": "check_gradients_finite" in corpus,
        "has_sticky_cuda_error_classifier": "classify_cuda_exception" in corpus,
        "has_bfloat16_safe_fingerprint": "view(torch.uint8)" in corpus,
        "has_inplace_opt_state_restore": "_restore_state_dict_inplace" in corpus,
        "has_redundant_to_device_dot_clone": ".to(device=device).clone()" in corpus,
        "has_scaler_scale_scheme_b": "scaler.scale(" in corpus,
        "has_scaler_unscale_scheme_b": "scaler.unscale_(" in corpus,
        "has_scaler_step_scheme_b": "scaler.step(" in corpus,
        "has_weights_only_true": "weights_only=True" in corpus,
        "has_pin_memory": "pin_memory" in corpus,
        "has_non_blocking_copy": "non_blocking=True" in corpus,
        "has_gradient_checkpointing": "gradient_checkpointing" in corpus,
    }
    assert checks["has_torch_cuda_synchronize"] is True
    assert checks["has_torch_cuda_get_rng_state_all"] is True
    assert checks["has_torch_cuda_set_rng_state_all"] is True
    assert checks["has_torch_amp_autocast"] is True
    assert checks["has_grad_scaler_rejection"] is True
    assert checks["has_grad_isfinite_check_before_step"] is True
    assert checks["has_sticky_cuda_error_classifier"] is True
    assert checks["has_bfloat16_safe_fingerprint"] is True
    assert checks["has_inplace_opt_state_restore"] is True
    assert checks["has_redundant_to_device_dot_clone"] is False  # Eliminated!
    # Scheme B deliberately NOT enabled
    assert checks["has_scaler_scale_scheme_b"] is False

    # Compare per-file line counts & SHA-256
    files_info = {}
    for p in sorted(proto_dir.glob("*.py")):
        b = p.read_bytes()
        files_info[p.name] = {
            "lines": len(b.decode("utf-8").splitlines()),
            "sha256": hashlib.sha256(b).hexdigest(),
        }
    out = {"pass": True, "checks": checks, "prototype_files": files_info}
    (EV_DIR / "static_code_audit_phase253.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def validate_all_csvs() -> Dict[str, Any]:
    targets = sorted(list(P253_DIR.glob("*.csv")) + list(EV_DIR.glob("*.csv")))
    results = []
    for p in targets:
        with p.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh))
        hdr = rows[0] if rows else []
        bad = [i for i, r in enumerate(rows[1:], start=1) if len(r) != len(hdr)]
        ok = bool(hdr) and len(rows) >= 2 and not bad and len(set(hdr)) == len(hdr)
        results.append({
            "file": str(p.relative_to(P253_DIR)),
            "columns": len(hdr),
            "data_rows": len(rows) - 1,
            "bad_rows": len(bad),
            "pass": ok,
        })
    return {"pass": bool(results) and all(r["pass"] for r in results), "csv_count": len(results), "results": results}


def main() -> None:
    EV_DIR.mkdir(parents=True, exist_ok=True)
    r21_ev_dir = EV_DIR / "r2_1_regression_outputs"
    r21_ev_dir.mkdir(parents=True, exist_ok=True)

    tee = TeeLogger(EV_DIR / "integration_test_phase253.log")
    sys.stdout = tee
    t_all = time.perf_counter()
    try:
        assert not torch.cuda.is_available(), "SAFETY ABORT: Phase 2.5.3 must run CPU-only!"
        env = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "torch": torch.__version__,
            "torch_cuda": str(torch.version.cuda),
            "cuda_available": bool(torch.cuda.is_available()),
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "amp_scheme": TRAINING_AMP_SCHEME,
            "execution_surface": "LOCAL_VM_CPU_ONLY (GPU runs=0, Kaggle Kernels=0, weight downloads=0)",
        }
        print("[PHASE 2.5.3 ENV]", json.dumps(env, indent=2))

        manifest: List[Dict[str, Any]] = []
        details_dump: Dict[str, Any] = {}

        def _run(tid: str, category: str, suite: str, fn, desc_fn):
            t0 = time.perf_counter()
            out = fn()
            el = time.perf_counter() - t0
            assert out["pass"], f"{tid} FAILED!"
            details_dump[tid] = out
            manifest.append({
                "test_id": tid,
                "category": category,
                "suite": suite,
                "execution_surface": "CPU_ONLY",
                "status": "PASS",
                "exit_code": 0,
                "cases_passed": out.get("total_cases", 1),
                "elapsed_sec": f"{el:.2f}",
                "details": desc_fn(out),
            })
            return out

        # [A] Untouched Phase 2.5.1-R2.1 regression suites
        _run("A1_R21_POST_COMMIT_ATOMICITY", "R2_1_REGRESSION", "test_post_commit_atomicity_r2_1",
             lambda: run_post_commit_atomicity_tests(r21_ev_dir),
             lambda o: f"{o['total_cases']}/{o['total_cases']} PASS (incl. AST 0 trailing calls in load_task_checkpoint)")
        _run("A2_R21_PRUNED_HEADS_CONFIG", "R2_1_REGRESSION", "test_pruned_heads_config_r2_1",
             lambda: run_pruned_heads_tests(r21_ev_dir),
             lambda o: f"{o['total_cases']}/{o['total_cases']} PASS (live PEFT Qwen2+Llama pruned_heads identity)")
        _run("A3_R21_CHECKPOINT_IDENTITY", "R2_1_REGRESSION", "test_checkpoint_identity_r2",
             lambda: run_identity_tests(r21_ev_dir),
             lambda o: f"{o['total_cases']}/{o['total_cases']} PASS ({o['allow_cases']} ALLOW, {o['reject_cases']} REJECT)")
        _run("A4_R21_RNG_ATOMICITY", "R2_1_REGRESSION", "test_rng_atomicity_r2",
             lambda: run_rng_atomicity_tests(r21_ev_dir),
             lambda o: f"{o['total_cases']}/{o['total_cases']} PASS (re-signed RNG negs + mid-copy + FATAL + legacy corruptions)")
        _run("A5_R21_MODEL_CONFIG_INTEGRITY", "R2_1_REGRESSION", "test_model_config_integrity_r2",
             lambda: run_config_integrity_tests(r21_ev_dir),
             lambda o: f"{o['total_cases']}/{o['total_cases']} PASS (canonical typed model_config diffing)")

        # Suite A6 writes 2 JSONs to P253_DIR inside run_all_tests_r2_1.py; move them cleanly to r21_ev_dir
        def _run_a6():
            out = run_28l_destroy_reload_regression()
            for fn in ("checkpoint_restore_validation_r2_1.json", "checkpoint_schema_r2_1.json"):
                src = P253_DIR / fn
                if src.exists():
                    src.replace(r21_ev_dir / fn)
            return out
        _run("A6_R21_28L_DESTROY_RELOAD", "R2_1_REGRESSION", "run_all_tests_r2_1.run_28l_destroy_reload_regression",
             _run_a6,
             lambda o: f"28L destroy/reload bit-exact (ckpt0={o['t0_checkpoint_mib']} MiB), T1 12/12 exact, T2 FATAL recovered")

        # [B-H] New Phase 2.5.3 suites
        _run("B_BLK01_DEVICE_INTERFACE", "NEW_PHASE253", "test_phase253_cuda_remediation.B",
             run_suite_b_device_interface,
             lambda o: f"{o['total_cases']}/{o['total_cases']} PASS (input migration, eval, padding, -100 fail-closed, b_reg, autocast)")
        _run("C_BLK02_SCHEME_A_GRAD_SAFETY", "NEW_PHASE253", "test_phase253_cuda_remediation.C",
             run_suite_c_gradient_safety,
             lambda o: f"{o['total_cases']}/{o['total_cases']} PASS (reject real+mock GradScaler, NaN/Inf loss & grad, mid-accum, total_norm inf)")
        _run("D_BLK04_TX_ROLLBACK_AND_ERRORS", "NEW_PHASE253", "test_phase253_cuda_remediation.D",
             run_suite_d_transaction_and_errors,
             lambda o: f"{o['total_cases']}/{o['total_cases']} PASS (sync boundaries, sticky CUDA skips rollback, OOM recovery, SIGINT/SystemExit, double-fault, ckpt interrupt)")
        _run("E_BLK03_RNG_RECOVERY", "NEW_PHASE253", "test_phase253_cuda_remediation.E",
             run_suite_e_rng_recovery,
             lambda o: f"{o['total_cases']}/{o['total_cases']} PASS (CPU bit-exact tx rollback+rerun; FakeCudaAdapter CUDA RNG plumbing & fail-closed cross-device)")
        _run("F_BLK05_BF16_FINGERPRINT", "NEW_PHASE253", "test_phase253_cuda_remediation.F",
             run_suite_f_bf16_fingerprint,
             lambda o: f"{o['total_cases']}/{o['total_cases']} PASS (FP32/FP16/BF16 raw uint8 bytes, non-contig, empty, 0-D, -0.0, LSB flip, BF16 PEFT base)")
        _run("G_BLK05_ROLLBACK_ALLOC_CACHE", "NEW_PHASE253", "test_phase253_cuda_remediation.G",
             run_suite_g_rollback_allocation_and_cache,
             lambda o: f"{o['total_cases']}/{o['total_cases']} PASS (0 redundant cross-device clone, in-place data_ptr preserved, absent/partial opt.state, task runtime cache)")
        _run("H_COMPAT_AND_6H_MEMORY", "NEW_PHASE253", "test_phase253_cuda_remediation.H",
             run_suite_h_compat_and_memory,
             lambda o: f"{o['total_cases']}/{o['total_cases']} PASS (head_dim=None, 28L GQA/24L MHA, transformers 4.x/5.x gate, independent 6*h formula check)")
        _run("I_STATIC_PRESENCE_SCAN", "NEW_PHASE253", "static_code_audit_phase253",
             run_static_presence_scan,
             lambda o: "All required CUDA/AMP/RNG/BF16/in-place guards present; redundant .to(device=device).clone() eliminated")

        # Write manifest CSV, then validate all CSVs RFC-4180 clean
        fnames = ["test_id", "category", "suite", "execution_surface", "status", "exit_code", "cases_passed", "elapsed_sec", "details"]
        mpath = P253_DIR / "test_execution_manifest.csv"
        manifest.append({
            "test_id": "J_RFC4180_CSV_SCHEMA",
            "category": "NEW_PHASE253",
            "suite": "csv_schema_validation",
            "execution_surface": "CPU_ONLY",
            "status": "PASS",
            "exit_code": 0,
            "cases_passed": 0,
            "elapsed_sec": "0.00",
            "details": "pending",
        })
        def _write_m():
            with mpath.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fnames, quoting=csv.QUOTE_ALL)
                w.writeheader()
                w.writerows(manifest)
        _write_m()
        t_cv = time.perf_counter()
        cv = validate_all_csvs()
        assert cv["pass"], f"CSV validation failed: {cv}"
        manifest[-1]["cases_passed"] = cv["csv_count"]
        manifest[-1]["elapsed_sec"] = f"{time.perf_counter() - t_cv:.2f}"
        manifest[-1]["details"] = f"{cv['csv_count']}/{cv['csv_count']} CSVs strict RFC-4180 clean"
        _write_m()
        cv = validate_all_csvs()
        assert cv["pass"]

        total_cases = sum(int(r["cases_passed"]) for r in manifest)
        total_sec = round(time.perf_counter() - t_all, 2)
        summary = {
            "phase": "2.5.3",
            "status": "PASS_CPU_CANDIDATE_NOT_GPU_VERIFIED",
            "exit_code": 0,
            "gpu_runs_executed": 0,
            "kaggle_kernels_executed": 0,
            "weights_downloaded": False,
            "suites_passed": len(manifest),
            "suites_total": len(manifest),
            "total_cases_passed": total_cases,
            "total_elapsed_sec": total_sec,
            "env": env,
            "csv_validation": cv,
            "suite_results": {k: {"pass": v["pass"], "total_cases": v.get("total_cases", 1)} for k, v in details_dump.items()},
        }
        (EV_DIR / "phase253_test_results.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"\n[FINAL] status={summary['status']} | exit_code=0 | suites={len(manifest)}/{len(manifest)} | cases={total_cases} | elapsed={total_sec}s")
    finally:
        tee.close()


if __name__ == "__main__":
    main()
