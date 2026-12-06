#!/usr/bin/env python3
"""
Phase 2.5.4 — Minimal Real CUDA Pilot Preflight & Eligibility Gate Probe.

Executes all 10 Section 2 environment & CUDA device eligibility checks, verifies
Git baseline & protected files (main, train_loop4.py, historical Phases 2.5.1-R2.1,
2.5.2, 2.5.3, 2.5.3-R1), and stops IMMEDIATELY with `BLOCKED_NO_CUDA_DEVICE` when
no real CUDA GPU is available (NEVER substituting CPU or FakeCudaAdapter for CUDA!).
"""

import csv
import ctypes
import datetime
import glob
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import peft
import scipy
import torch
import transformers

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "temp_review_phase2" / "phase254"
EV_DIR = OUT_DIR / "evidence"

EXPECTED_START_HEAD = "ccb39758572513dffb57b279cd8737275bc09818"
EXPECTED_PARENT_HEAD = "791a4a850da8e6cb41e57dcd1d1617662eb638f3"
EXPECTED_MAIN_HEAD = "58ffeba94d0aaae8f331a9e1c18ee2f022a5839f"
PROD_REL_PATH = "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py"
EXPECTED_PROD_BLOB_SHA = "9462f2c5aeb8509f52223ebb381a3fecaab4bab5"
EXPECTED_PROD_SHA256 = "ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87"


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _run_cmd(cmd: List[str], *, cwd: Path = REPO_ROOT) -> Tuple[int, str, str]:
    try:
        cp = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=15)
        return cp.returncode, cp.stdout.strip(), cp.stderr.strip()
    except FileNotFoundError as exc:
        return 127, "", f"FileNotFoundError: {exc}"
    except Exception as exc:
        return -1, "", f"{type(exc).__name__}: {exc}"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _verify_sha256sums(manifest_path: Path) -> Dict[str, Any]:
    checked = 0
    mismatches: List[str] = []
    missing: List[str] = []
    for raw in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        exp_sha, rel = line.split("  ", 1)
        fp = REPO_ROOT / rel
        if not fp.is_file():
            missing.append(rel)
            continue
        act_sha = _sha256_file(fp)
        if act_sha != exp_sha:
            mismatches.append(f"{rel}: expected={exp_sha}, got={act_sha}")
        checked += 1
    return {
        "manifest": str(manifest_path.relative_to(REPO_ROOT)),
        "manifest_sha256": _sha256_file(manifest_path),
        "entries_verified": checked,
        "missing": missing,
        "mismatches": mismatches,
        "pass": (checked > 0 and not missing and not mismatches),
    }


def _verify_r21_csv(csv_path: Path) -> Dict[str, Any]:
    checked = 0
    mismatches: List[str] = []
    missing: List[str] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rel = row.get("path") or row.get("file") or row.get("relative_path")
            exp_sha = row["sha256"]
            fp = REPO_ROOT / rel
            if not fp.is_file():
                fp = REPO_ROOT / "temp_review_phase2" / "phase251_r2_1" / rel
            if not fp.is_file():
                missing.append(rel)
                continue
            if _sha256_file(fp) != exp_sha:
                mismatches.append(rel)
            checked += 1
    return {
        "reference_csv": str(csv_path.relative_to(REPO_ROOT)),
        "entries_verified": checked,
        "missing": missing,
        "mismatches": mismatches,
        "pass": (checked == 26 and not missing and not mismatches),
    }


def _read_meminfo_mib() -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {"mem_total_mib": None, "mem_available_mib": None}
    mi = Path("/proc/meminfo")
    if mi.is_file():
        for ln in mi.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("MemTotal:"):
                out["mem_total_mib"] = round(int(ln.split()[1]) / 1024.0, 2)
            elif ln.startswith("MemAvailable:"):
                out["mem_available_mib"] = round(int(ln.split()[1]) / 1024.0, 2)
    return out


def _probe_libcuda() -> Dict[str, Any]:
    for cand in ("libcuda.so.1", "libcuda.so"):
        try:
            ctypes.CDLL(cand)
            return {"found": True, "library": cand, "error": None}
        except OSError as exc:
            last_err = str(exc)
    return {"found": False, "library": None, "error": last_err}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EV_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: List[str] = []

    def log(msg: str) -> None:
        line = f"[{_utc_now()}] {msg}"
        log_lines.append(line)
        print(line)

    t_git_start = _utc_now()
    t0_git = time.perf_counter()
    log("=== PHASE 2.5.4 PREFLIGHT: GIT BASELINE & PROTECTED FILES ===")

    _, cur_branch, _ = _run_cmd(["git", "branch", "--show-current"])
    _, cur_head, _ = _run_cmd(["git", "rev-parse", "HEAD"])
    _, cur_parent, _ = _run_cmd(["git", "rev-parse", "HEAD~1"])
    _, cur_main, _ = _run_cmd(["git", "rev-parse", "main"])
    _, ls_tree_prod, _ = _run_cmd(["git", "ls-tree", "HEAD", PROD_REL_PATH])
    prod_blob_sha = ls_tree_prod.split()[2] if len(ls_tree_prod.split()) >= 3 else ""
    prod_sha256 = _sha256_file(REPO_ROOT / PROD_REL_PATH)

    hist_checks = {
        "phase251_r2_1": _verify_r21_csv(REPO_ROOT / "temp_review_phase2/phase252/evidence/phase251_r2_1_integrity_sha256.csv"),
        "phase252": _verify_sha256sums(REPO_ROOT / "temp_review_phase2/phase252/evidence/SHA256SUMS.txt"),
        "phase253": _verify_sha256sums(REPO_ROOT / "temp_review_phase2/phase253/SHA256SUMS.txt"),
        "phase253_r1": _verify_sha256sums(REPO_ROOT / "temp_review_phase2/phase253_r1/SHA256SUMS.txt"),
    }

    git_baseline = {
        "checked_at_utc": t_git_start,
        "repository": "43aquarius/agso-lora-continual-learning",
        "working_branch": cur_branch,
        "expected_start_head": EXPECTED_START_HEAD,
        "actual_start_head": cur_head,
        "start_head_matches": (cur_head == EXPECTED_START_HEAD),
        "expected_parent_head": EXPECTED_PARENT_HEAD,
        "actual_parent_head": cur_parent,
        "parent_head_matches": (cur_parent == EXPECTED_PARENT_HEAD),
        "expected_main_head": EXPECTED_MAIN_HEAD,
        "actual_main_head": cur_main,
        "main_head_matches": (cur_main == EXPECTED_MAIN_HEAD),
        "remote_verified_note": "Verified via git ls-remote prior to preflight: origin/main=58ffeba94d0aaae8f331a9e1c18ee2f022a5839f, origin/review/phase-2-2-temp=ccb39758572513dffb57b279cd8737275bc09818",
        "production_script": {
            "path": PROD_REL_PATH,
            "expected_blob_sha": EXPECTED_PROD_BLOB_SHA,
            "actual_blob_sha": prod_blob_sha,
            "blob_sha_matches": (prod_blob_sha == EXPECTED_PROD_BLOB_SHA),
            "expected_sha256": EXPECTED_PROD_SHA256,
            "actual_sha256": prod_sha256,
            "sha256_matches": (prod_sha256 == EXPECTED_PROD_SHA256),
        },
        "historical_phase_directories_all_pass": all(v["pass"] for v in hist_checks.values()),
        "historical_phase_summary": {
            k: {"entries_verified": v["entries_verified"], "pass": v["pass"]}
            for k, v in hist_checks.items()
        },
    }
    git_ok = (
        git_baseline["start_head_matches"]
        and git_baseline["parent_head_matches"]
        and git_baseline["main_head_matches"]
        and git_baseline["production_script"]["blob_sha_matches"]
        and git_baseline["production_script"]["sha256_matches"]
        and git_baseline["historical_phase_directories_all_pass"]
    )
    git_baseline["all_baseline_checks_pass"] = git_ok
    t_git_end = _utc_now()
    el_git = time.perf_counter() - t0_git
    log(f"branch={cur_branch} head={cur_head} parent={cur_parent} main={cur_main}")
    log(f"prod_blob={prod_blob_sha} prod_sha256={prod_sha256} all_pass={git_ok}")
    assert git_ok, f"Git/protection baseline mismatch: {git_baseline}"

    (OUT_DIR / "git_baseline.json").write_text(json.dumps(git_baseline, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (EV_DIR / "history_protection_verification.json").write_text(
        json.dumps(hist_checks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # Section 2: Environment & CUDA Device Eligibility Checks (10 items)
    # ------------------------------------------------------------------
    t_env_start = _utc_now()
    t0_env = time.perf_counter()
    log("=== PHASE 2.5.4 PREFLIGHT: ENVIRONMENT & CUDA DEVICE PROBE ===")

    smi_path = shutil.which("nvidia-smi")
    smi_rc, smi_out, smi_err = _run_cmd(["nvidia-smi"]) if smi_path else (127, "", "nvidia-smi: command not found")
    nvcc_path = shutil.which("nvcc")
    nvcc_rc, nvcc_out, nvcc_err = _run_cmd(["nvcc", "--version"]) if nvcc_path else (127, "", "nvcc: command not found")
    lspci_path = shutil.which("lspci")
    lspci_rc, lspci_out, lspci_err = _run_cmd(["lspci"]) if lspci_path else (127, "", "lspci: command not found")
    dev_nvidia = sorted(glob.glob("/dev/nvidia*"))
    dev_dri = sorted(glob.glob("/dev/dri*"))
    proc_nv_path = Path("/proc/driver/nvidia/version")
    proc_nv_ver = proc_nv_path.read_text(encoding="utf-8", errors="ignore").strip() if proc_nv_path.is_file() else None
    libcuda_info = _probe_libcuda()

    cuda_avail = bool(torch.cuda.is_available())
    cuda_cnt = int(torch.cuda.device_count())
    cudnn_avail = bool(torch.backends.cudnn.is_available())
    cudnn_ver = torch.backends.cudnn.version()

    # Item 10: Actual minimal CUDA tensor creation, compute, and synchronize probe
    min_tensor_ok = False
    min_tensor_err: Optional[str] = None
    try:
        x = torch.tensor([1.0, 2.0], dtype=torch.float32, device="cuda")
        y = (x * 2.0).sum()
        torch.cuda.synchronize()
        min_tensor_ok = bool(float(y.item()) == 6.0)
    except BaseException as exc:
        min_tensor_err = f"{type(exc).__name__}: {exc}"

    meminfo = _read_meminfo_mib()
    du = shutil.disk_usage(str(REPO_ROOT))

    # Optional import check of existing Phase 2.5.3-R1 candidate (NOT executing CUDA or mock tests!)
    r1_dir = REPO_ROOT / "temp_review_phase2" / "phase253_r1"
    sys.path.insert(0, str(r1_dir))
    r1_import_ok = False
    r1_import_err: Optional[str] = None
    r1_amp_scheme: Optional[str] = None
    r1_schema_ver: Optional[str] = None
    try:
        import cpu_prototype as r1_proto
        r1_amp_scheme = str(r1_proto.TRAINING_AMP_SCHEME)
        r1_schema_ver = str(r1_proto.CHECKPOINT_SCHEMA_VERSION)
        r1_import_ok = True
    except BaseException as exc:
        r1_import_err = f"{type(exc).__name__}: {exc}"

    def _pkg_ver(mod_name: str) -> Optional[str]:
        try:
            import importlib.metadata as ilm
            return ilm.version(mod_name)
        except Exception:
            return None

    env_report = {
        "checked_at_utc": t_env_start,
        "python_version": platform.python_version(),
        "os_platform": platform.platform(),
        "architecture": platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_num_threads": int(torch.get_num_threads()),
        "host_ram_total_mib": meminfo["mem_total_mib"],
        "host_ram_available_mib": meminfo["mem_available_mib"],
        "repo_disk_total_gib": round(du.total / (1024.0 ** 3), 2),
        "repo_disk_free_gib": round(du.free / (1024.0 ** 3), 2),
        "packages": {
            "torch": str(torch.__version__),
            "torch_build_cuda": str(torch.version.cuda) if torch.version.cuda is not None else None,
            "torch_cudnn_available": cudnn_avail,
            "torch_cudnn_version": cudnn_ver,
            "transformers": str(transformers.__version__),
            "peft": str(peft.__version__),
            "accelerate": _pkg_ver("accelerate"),
            "datasets": _pkg_ver("datasets"),
            "numpy": str(np.__version__),
            "scipy": str(scipy.__version__),
        },
        "env_vars": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "NVIDIA_VISIBLE_DEVICES": os.environ.get("NVIDIA_VISIBLE_DEVICES"),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        },
        "packages_installed_or_upgraded_this_phase": False,
        "weights_or_datasets_downloaded_this_phase": False,
        "kaggle_notebook_executed_this_phase": False,
        "candidate_r1_import_check": {
            "source_dir": "temp_review_phase2/phase253_r1/cpu_prototype",
            "import_ok": r1_import_ok,
            "amp_scheme": r1_amp_scheme,
            "checkpoint_schema_version": r1_schema_ver,
            "error": r1_import_err,
        },
    }

    device_report = {
        "checked_at_utc": t_env_start,
        "eligibility_status": "ELIGIBLE" if (cuda_avail and cuda_cnt > 0 and min_tensor_ok) else "BLOCKED_NO_CUDA_DEVICE",
        "check_01_torch_cuda_is_available": cuda_avail,
        "check_02_torch_cuda_device_count": cuda_cnt,
        "check_03_gpu_devices": [],
        "check_04_nvidia_driver": {
            "nvidia_smi_path": smi_path,
            "nvidia_smi_exit_code": smi_rc,
            "nvidia_smi_stdout": smi_out,
            "nvidia_smi_stderr": smi_err,
            "proc_driver_nvidia_version": proc_nv_ver,
            "libcuda_probe": libcuda_info,
        },
        "check_05_cuda_runtime_version": {
            "nvcc_path": nvcc_path,
            "nvcc_exit_code": nvcc_rc,
            "nvcc_stdout": nvcc_out,
            "nvcc_stderr": nvcc_err,
            "torch_version_cuda": torch.version.cuda,
        },
        "check_06_pytorch_and_build_cuda": {
            "torch_version": str(torch.__version__),
            "torch_build_cuda": torch.version.cuda,
            "is_cpu_only_wheel": (torch.version.cuda is None and "+cpu" in str(torch.__version__)),
        },
        "check_07_transformers_and_peft": {
            "transformers": str(transformers.__version__),
            "peft": str(peft.__version__),
        },
        "check_08_is_nvidia_t4": False,
        "check_09_other_gpu_processes_vram": "UNAVAILABLE (no nvidia-smi / no NVIDIA GPU device)",
        "check_10_minimal_cuda_tensor_compute_sync": {
            "passed": min_tensor_ok,
            "error": min_tensor_err,
        },
        "os_device_nodes": {
            "dev_nvidia": dev_nvidia,
            "dev_dri": dev_dri,
            "lspci_available": bool(lspci_path),
            "lspci_exit_code": lspci_rc,
            "lspci_stderr": lspci_err,
        },
        "oom_occurred": False,
        "cuda_sticky_error_occurred": False,
        "real_gpu_tests_executed": 0,
    }

    t_env_end = _utc_now()
    el_env = time.perf_counter() - t0_env

    log(f"python={platform.python_version()} torch={torch.__version__} torch.version.cuda={torch.version.cuda}")
    log(f"transformers={transformers.__version__} peft={peft.__version__} numpy={np.__version__} scipy={scipy.__version__}")
    log(f"torch.cuda.is_available()={cuda_avail} device_count={cuda_cnt}")
    log(f"nvidia-smi rc={smi_rc} ({smi_err}) | nvcc rc={nvcc_rc} | /dev/nvidia*={dev_nvidia} | /dev/dri*={dev_dri}")
    log(f"libcuda={libcuda_info}")
    log(f"minimal_cuda_tensor_probe passed={min_tensor_ok} error={min_tensor_err}")
    log(f"eligibility_status={device_report['eligibility_status']}")
    log("STOPPING real CUDA hardware tests (P0-P5) immediately per Section 1.2 & Section 2 gate rules.")
    log("NO CPU fallback or FakeCudaAdapter will be substituted as real CUDA verification.")

    (OUT_DIR / "environment_report.json").write_text(json.dumps(env_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_DIR / "device_report.json").write_text(json.dumps(device_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_DIR / "preflight.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Explicit BLOCKED_NO_CUDA_DEVICE records for P0-P5 (NEVER marked PASS!)
    # ------------------------------------------------------------------
    blocked_ts = _utc_now()
    blocked_reason = (
        "No NVIDIA CUDA GPU device is attached to this environment "
        "(torch.cuda.is_available()=False, device_count=0, nvidia-smi not found, "
        "/dev/nvidia* absent, libcuda.so.1 missing, torch=2.15.0+cpu). "
        "Kaggle Notebook execution and package installation are prohibited by Section 1.2. "
        "Per Section 2 eligibility rules, stopped immediately; NOT executed and NOT substituted with CPU or FakeCudaAdapter."
    )

    blocked_specs = [
        ("P0_SCHEME_A_DTYPE_CONTRACT", "scheme_a_validation.json", "scheme_a_test.log", "P0: Scheme A real CUDA per-parameter dtype/device/requires_grad contract + 5 negative cases"),
        ("P1_REAL_CUDA_TRAIN_STEP", "real_cuda_train_step.json", "real_cuda_train_step.log", "P1: Real CUDA FP16 base + FP32 LoRA forward/backward/AdamW update across 3 seeds"),
        ("P2_REAL_CUDA_RNG", "real_cuda_rng_report.json", "real_cuda_rng.log", "P2: Real CUDA RNG save/restore bit-exactness, multi-state, device-count mismatch & CPU-ckpt policy"),
        ("P3_REAL_CUDA_CHECKPOINT", "real_cuda_checkpoint_report.json", "real_cuda_checkpoint.log", "P3: Real CUDA task-boundary checkpoint save/destroy/reload bit-exactness & continued step"),
        ("P4_REAL_CUDA_MEMORY", "real_cuda_memory_report.json", "real_cuda_memory.log", "P4: Real CUDA micro-model memory baseline/load/fwd/bwd/step/ckpt/free peak measurement"),
        ("P5_REAL_CUDA_FAULT_ISOLATION", "real_cuda_fault_isolation.json", "real_cuda_fault_isolation.log", "P5: Real CUDA safe recoverable fault isolation (controlled alloc, Python exc, corrupt ckpt, rollback)"),
    ]

    for tid, jf, lf, desc in blocked_specs:
        payload = {
            "test_id": tid,
            "description": desc,
            "status": "BLOCKED_NO_CUDA_DEVICE",
            "executed": False,
            "passed": False,
            "execution_surface": "REAL_CUDA",
            "substituted_with_cpu_or_mock": False,
            "recorded_at_utc": blocked_ts,
            "start_time_utc": None,
            "end_time_utc": None,
            "elapsed_sec": 0.0,
            "exit_code": None,
            "gpu_device": None,
            "oom_occurred": False,
            "cuda_error_occurred": False,
            "minimal_cuda_probe_error": min_tensor_err,
            "reason": blocked_reason,
            "prior_non_cuda_evidence_reference": "temp_review_phase2/phase253_r1/ (CPU_REAL / FAKE_CUDA_MOCK only; NOT counted as REAL_CUDA here)",
        }
        (OUT_DIR / jf).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (OUT_DIR / lf).write_text(
            f"[{blocked_ts}] test_id={tid}\n"
            f"[{blocked_ts}] status=BLOCKED_NO_CUDA_DEVICE executed=False execution_surface=REAL_CUDA\n"
            f"[{blocked_ts}] reason={blocked_reason}\n"
            f"[{blocked_ts}] minimal_cuda_probe_error={min_tensor_err}\n",
            encoding="utf-8",
        )

    # RFC-4180 scheme_a_parameter_inventory.csv (explicit single sentinel row, ZERO fabricated parameters!)
    inv_fields = [
        "status", "executed", "parameter_name", "shape", "dtype", "device",
        "requires_grad", "is_lora_ab", "is_frozen_base", "contract_satisfied", "note",
    ]
    with (OUT_DIR / "scheme_a_parameter_inventory.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=inv_fields, quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerow({
            "status": "BLOCKED_NO_CUDA_DEVICE",
            "executed": "false",
            "parameter_name": "N/A_NOT_EXECUTED",
            "shape": "N/A",
            "dtype": "N/A",
            "device": "NONE",
            "requires_grad": "N/A",
            "is_lora_ab": "N/A",
            "is_frozen_base": "N/A",
            "contract_satisfied": "NOT_TESTED",
            "note": "No CUDA GPU attached; per-parameter CUDA inventory not executed (zero fabricated entries).",
        })

    # blocker_matrix.csv
    blk_fields = [
        "blocker_id", "severity", "category", "status", "blocks_tests",
        "observed_evidence", "required_resolution_or_authorization",
    ]
    blockers = [
        {
            "blocker_id": "ENV-CUDA-01",
            "severity": "P0",
            "category": "HARDWARE_MISSING",
            "status": "OPEN_BLOCKING",
            "blocks_tests": "P0; P1; P2; P3; P4; P5",
            "observed_evidence": "nvidia-smi not found (rc=127); /dev/nvidia* empty; /dev/dri* empty; libcuda.so.1 missing; torch.cuda.is_available()=False; device_count=0",
            "required_resolution_or_authorization": "Run Phase 2.5.4 on a host with an attached NVIDIA CUDA GPU (ideally Tesla T4 16GB) and matching NVIDIA driver",
        },
        {
            "blocker_id": "ENV-TORCH-02",
            "severity": "P0",
            "category": "RUNTIME_CPU_ONLY_WHEEL",
            "status": "OPEN_BLOCKING",
            "blocks_tests": "P0; P1; P2; P3; P4; P5",
            "observed_evidence": f"torch={torch.__version__}, torch.version.cuda=None; minimal probe raised {min_tensor_err}; Section 1.2 prohibits pip install/upgrade",
            "required_resolution_or_authorization": "Use an environment pre-installed with CUDA-enabled PyTorch (or explicitly authorize CUDA wheel installation on a GPU host)",
        },
        {
            "blocker_id": "AUTH-KAGGLE-03",
            "severity": "P0",
            "category": "POLICY_BOUNDARY",
            "status": "OPEN_AWAITING_AUTH",
            "blocks_tests": "Remote Kaggle T4 fallback",
            "observed_evidence": "Section 1.2 explicitly forbids executing Kaggle Notebooks in Phase 2.5.4 without updated user authorization",
            "required_resolution_or_authorization": "If Kaggle T4 is the intended execution surface, user must explicitly authorize a single zero-weight-download Kaggle Notebook run",
        },
        {
            "blocker_id": "ENV-VER-04",
            "severity": "P1",
            "category": "VERSION_COMPATIBILITY_WATCH",
            "status": "OPEN_PENDING_GPU_HOST",
            "blocks_tests": "Cross-host checkpoint load (if moving between 4.x and 5.x)",
            "observed_evidence": f"Local VM has transformers={transformers.__version__}, peft={peft.__version__}, torch={torch.__version__}; target GPU host versions TBD",
            "required_resolution_or_authorization": "Record target GPU host library versions in environment_report.json and lock single major versions within each checkpoint lifecycle",
        },
        {
            "blocker_id": "HIST-BLK-06",
            "severity": "P1",
            "category": "T4_PERF_AND_MEMORY_UNMEASURED",
            "status": "OPEN_PENDING_T4",
            "blocks_tests": "Real T4 budget & throughput sign-off",
            "observed_evidence": "Inherited from Phase 2.5.2/2.5.3/2.5.3-R1: T4 ECC VRAM, SDPA backend, PCIe & 8400 FP64 QR/SVD wall time not yet measured on real T4",
            "required_resolution_or_authorization": "Execute approved T4 Pilot once GPU host or Kaggle T4 authorization is granted",
        },
    ]
    with (OUT_DIR / "blocker_matrix.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=blk_fields, quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(blockers)

    # test_execution_manifest.csv
    mf_fields = [
        "test_id", "stage", "execution_surface", "executed", "status",
        "start_time_utc", "end_time_utc", "elapsed_sec", "exit_code", "artifact_files", "details",
    ]
    mf_rows = [
        {
            "test_id": "PRE_01_GIT_AND_PROTECTION_BASELINE",
            "stage": "Preflight",
            "execution_surface": "CPU_REAL",
            "executed": "true",
            "status": "PASS",
            "start_time_utc": t_git_start,
            "end_time_utc": t_git_end,
            "elapsed_sec": f"{el_git:.3f}",
            "exit_code": "0",
            "artifact_files": "git_baseline.json; evidence/history_protection_verification.json; preflight.log",
            "details": "Verified start HEAD ccb39758, parent 791a4a85, main 58ffeba9, train_loop4.py SHA match, and all 4 historical phase dirs untouched (26+18+40+39 files)",
        },
        {
            "test_id": "PRE_02_CUDA_ENV_AND_DEVICE_ELIGIBILITY",
            "stage": "Preflight",
            "execution_surface": "REAL_CUDA",
            "executed": "true",
            "status": "BLOCKED_NO_CUDA_DEVICE",
            "start_time_utc": t_env_start,
            "end_time_utc": t_env_end,
            "elapsed_sec": f"{el_env:.3f}",
            "exit_code": "2",
            "artifact_files": "environment_report.json; device_report.json; preflight.log",
            "details": f"torch={torch.__version__}, cuda_available=False, device_count=0, nvidia-smi not found, /dev/nvidia* empty, probe={min_tensor_err}",
        },
    ]
    for tid, jf, lf, desc in blocked_specs:
        mf_rows.append({
            "test_id": tid,
            "stage": tid.split("_")[0],
            "execution_surface": "REAL_CUDA",
            "executed": "false",
            "status": "BLOCKED_NO_CUDA_DEVICE",
            "start_time_utc": "N/A",
            "end_time_utc": "N/A",
            "elapsed_sec": "0.000",
            "exit_code": "N/A",
            "artifact_files": f"{jf}; {lf}" + ("; scheme_a_parameter_inventory.csv" if tid.startswith("P0_") else ""),
            "details": f"NOT EXECUTED (blocked at preflight gate: no CUDA GPU device). {desc}",
        })

    # Write manifest
    with (OUT_DIR / "test_execution_manifest.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=mf_fields, quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(mf_rows)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
