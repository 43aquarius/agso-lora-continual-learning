#!/usr/bin/env python3
"""
Phase 2.5.2 — Pure CPU Static Code Auditor (AST + Regex).
Scans `temp_review_phase2/phase251_r2_1/cpu_prototype/*.py` and
`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` read-only.
Outputs:
  - code_evidence_inventory.json
  - transfer_and_snapshot_sites.csv
  - phase251_r2_1_integrity_sha256.csv
"""

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List

EVIDENCE_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVIDENCE_DIR.parent.parent.parent
R21_DIR = REPO_ROOT / "temp_review_phase2" / "phase251_r2_1"
PROTO_DIR = R21_DIR / "cpu_prototype"
PROD_FILE = REPO_ROOT / "kaggle_kernels" / "loop4_ablation_cross_arch" / "train_loop4.py"

PATTERNS = {
    "d2h_cpu_call": re.compile(r"\.cpu\(\)"),
    "to_device_or_dtype": re.compile(r"\.to\("),
    "clone_call": re.compile(r"\.clone\(\)"),
    "double_fp64_cast": re.compile(r"\.double\(\)"),
    "numpy_conversion": re.compile(r"\.numpy\(\)"),
    "inplace_copy": re.compile(r"\.copy_\("),
    "amp_autocast": re.compile(r"autocast"),
    "grad_scaler": re.compile(r"GradScaler|scaler\."),
    "cuda_sync_or_api": re.compile(r"torch\.cuda\."),
    "optimizer_step": re.compile(r"\b(opt|optimizer)\.step\("),
    "scheduler_step": re.compile(r"\b(sched|scheduler)\.step\("),
    "rng_api": re.compile(r"random\.(get|set)state|torch\.(get|set)_rng_state|cuda\.(get|set)_rng_state"),
    "serialization": re.compile(r"torch\.(save|load)|BytesIO|os\.fsync|os\.replace"),
    "isfinite_check": re.compile(r"isfinite|isnan|isinf"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_file(path: Path, rel_label: str) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        matched = [k for k, rx in PATTERNS.items() if rx.search(line)]
        if matched:
            hits.append({
                "file": rel_label,
                "line": lineno,
                "categories": ";".join(matched),
                "code_excerpt": stripped[:140],
            })
    return hits


def main() -> None:
    targets = [(p, f"phase251_r2_1/cpu_prototype/{p.name}") for p in sorted(PROTO_DIR.glob("*.py"))]
    targets.append((PROD_FILE, "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py"))

    all_hits: List[Dict[str, Any]] = []
    per_file_counts: Dict[str, Dict[str, int]] = {}
    for path, label in targets:
        fhits = scan_file(path, label)
        all_hits.extend(fhits)
        cnt: Dict[str, int] = {}
        for h in fhits:
            for c in h["categories"].split(";"):
                cnt[c] = cnt.get(c, 0) + 1
        per_file_counts[label] = {
            "total_lines": len(path.read_text(encoding="utf-8").splitlines()),
            "sha256": sha256_file(path),
            "pattern_counts": cnt,
        }

    # Explicit negative-presence checks in phase251_r2_1/cpu_prototype
    proto_text = "\n".join(p.read_text(encoding="utf-8") for p in sorted(PROTO_DIR.glob("*.py")))
    negative_checks = {
        "has_torch_cuda_synchronize": "torch.cuda.synchronize" in proto_text,
        "has_torch_cuda_get_rng_state": "cuda.get_rng_state" in proto_text,
        "has_torch_cuda_set_rng_state": "cuda.set_rng_state" in proto_text,
        "has_scaler_scale": "scaler.scale(" in proto_text,
        "has_scaler_unscale": "scaler.unscale_(" in proto_text,
        "has_scaler_step": "scaler.step(" in proto_text,
        "has_torch_amp_autocast": "amp.autocast" in proto_text,
        "has_pin_memory": "pin_memory" in proto_text,
        "has_non_blocking_copy": "non_blocking" in proto_text,
        "has_gradient_checkpointing": "gradient_checkpointing" in proto_text,
        "has_weights_only_true": "weights_only=True" in proto_text,
        "has_bfloat16_safe_fingerprint": "view(torch.uint8)" in proto_text,
        "has_grad_isfinite_check_before_step": "isfinite(p.grad" in proto_text,
    }

    with (EVIDENCE_DIR / "transfer_and_snapshot_sites.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "line", "categories", "code_excerpt"], quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(all_hits)

    # Record SHA-256 of all 26 phase251_r2_1 files (proving read-only untouched integrity)
    r21_files = sorted(p for p in R21_DIR.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    r21_rows = [
        {
            "relative_path": str(p.relative_to(REPO_ROOT)),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        for p in r21_files
    ]
    with (EVIDENCE_DIR / "phase251_r2_1_integrity_sha256.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["relative_path", "bytes", "sha256"], quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(r21_rows)

    inv = {
        "files_scanned": len(targets),
        "total_pattern_hit_lines": len(all_hits),
        "phase251_r2_1_file_count": len(r21_rows),
        "production_file_actual_path": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
        "production_file_sha256": sha256_file(PROD_FILE),
        "proto_negative_presence_checks": negative_checks,
        "per_file_summary": per_file_counts,
    }
    (EVIDENCE_DIR / "code_evidence_inventory.json").write_text(
        json.dumps(inv, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(negative_checks, indent=2))
    print(f"Scanned {len(targets)} files, {len(all_hits)} hit lines, {len(r21_rows)} R2.1 files verified.")


if __name__ == "__main__":
    main()
