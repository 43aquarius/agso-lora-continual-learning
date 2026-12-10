"""Phase 2.3 Tier-2 CPU Pre-Freeze Orthogonality Tolerance Calibration & Known-Angle Sensitivity.

Covers:
  1. Orthogonality tolerance calibration grid:
       d_in in {64, 1536, 8960} x k_cols in {1, 4, 20, 64} x dtype in {FP64, FP32} (CPU)
     Reports ||X^T X - I||_F and max_abs(X^T X - I) against provisional tolerances (FP64 1e-11, FP32 1e-5).
  2. Known-angle rotation accuracy for theta in {90, 10, 1, 0.1, 0.01} degrees:
     Compares theoretical sin(theta), FP64 QR residual, and FP32 projected residual (50 reps at d_in=64, 1536).
  3. Repetition-level Bootstrap 95% CI (B=2000) summary saved to JSON.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "kaggle_kernels" / "phase23_confirmatory"))

import train_phase23 as p23


def bootstrap_ci_95(values: List[float], n_boot: int = 2000, seed: int = 2026) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(arr.mean()), "ci95_lo": float(lo), "ci95_hi": float(hi)}


@torch.no_grad()
def run_calibration() -> Dict[str, Any]:
    t0 = time.time()
    p23.set_seed_frozen(42)

    # 1. Orthogonality tolerance calibration grid (CPU)
    orth_grid: List[Dict[str, Any]] = []
    provisional_tol = {"float64": 1e-11, "float32": 1e-5}
    any_exceed = False

    for d_in in (64, 1536, 8960):
        for k_cols in (1, 4, 20, 64):
            z64 = torch.randn(d_in, k_cols, dtype=torch.float64)
            q64, _ = torch.linalg.qr(z64, mode="reduced")
            for dtype_name, mat in (("float64", q64), ("float32", q64.float())):
                eye_k = torch.eye(k_cols, dtype=mat.dtype)
                err_mat = mat.t() @ mat - eye_k
                frob = float(torch.linalg.norm(err_mat, ord="fro").item())
                max_abs = float(torch.max(torch.abs(err_mat)).item())
                tol = provisional_tol[dtype_name]
                exceeds = frob > tol
                if exceeds:
                    any_exceed = True
                orth_grid.append({
                    "d_in": d_in,
                    "k_cols": k_cols,
                    "dtype": dtype_name,
                    "device": "cpu",
                    "frob_err": frob,
                    "max_abs_err": max_abs,
                    "provisional_tol": tol,
                    "within_provisional_tol": not exceeds,
                })

    # 2. Known-angle rotation & FP32 projection residual check (50 reps, d_in=64 and 1536)
    k_old, m_true = 20, 4
    n_reps = 50
    angle_summary: List[Dict[str, Any]] = []

    for d_in in (64, 1536):
        for deg in (90.0, 10.0, 1.0, 0.1, 0.01):
            rad = math.radians(deg)
            cos_t, sin_t = math.cos(rad), math.sin(rad)
            fp64_sins: List[float] = []
            fp32_sins: List[float] = []
            for rep in range(n_reps):
                g = torch.Generator().manual_seed(10000 + d_in * 100 + rep)
                z = torch.randn(d_in, k_old + m_true, dtype=torch.float64, generator=g)
                q, _ = torch.linalg.qr(z, mode="reduced")
                q_old = q[:, :k_old]
                q_perp = q[:, k_old:]
                u_rot_raw = cos_t * q_old[:, :m_true] + sin_t * q_perp
                u_t, _ = torch.linalg.qr(u_rot_raw, mode="reduced")

                # FP64 residual after projecting out q_old
                res64 = u_t - q_old @ (q_old.t() @ u_t)
                s64 = torch.linalg.svdvals(res64)
                fp64_sins.append(float(s64.mean().item()))

                # FP32 residual after projecting out q_old
                q_old32 = q_old.float()
                u_t32 = u_t.float()
                res32 = u_t32 - q_old32 @ (q_old32.t() @ u_t32)
                s32 = torch.linalg.svdvals(res32)
                fp32_sins.append(float(s32.mean().item()))

            angle_summary.append({
                "d_in": d_in,
                "theta_deg": deg,
                "theoretical_sin": sin_t,
                "n_reps": n_reps,
                "fp64_sin_ci95": bootstrap_ci_95(fp64_sins),
                "fp32_sin_ci95": bootstrap_ci_95(fp32_sins),
                "fp32_abs_bias": abs(float(np.mean(fp32_sins)) - sin_t),
            })

    report = {
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "device": "cpu",
        "wall_sec": round(time.time() - t0, 2),
        "orthogonality_grid_all_within_provisional_tol": not any_exceed,
        "orthogonality_grid": orth_grid,
        "known_angle_summary": angle_summary,
    }
    return report


if __name__ == "__main__":
    rep = run_calibration()
    out_path = Path(__file__).resolve().parent / "prefreeze_cpu_calibration_report.json"
    out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Saved calibration report to {out_path.name} in {rep['wall_sec']}s")
    print("All orth grid within provisional tol:", rep["orthogonality_grid_all_within_provisional_tol"])
    worst_64 = max((r for r in rep["orthogonality_grid"] if r["dtype"] == "float64"), key=lambda x: x["frob_err"])
    worst_32 = max((r for r in rep["orthogonality_grid"] if r["dtype"] == "float32"), key=lambda x: x["frob_err"])
    print(f"Worst FP64 frob_err: {worst_64['frob_err']:.3e} (d_in={worst_64['d_in']}, k={worst_64['k_cols']}, tol={worst_64['provisional_tol']})")
    print(f"Worst FP32 frob_err: {worst_32['frob_err']:.3e} (d_in={worst_32['d_in']}, k={worst_32['k_cols']}, tol={worst_32['provisional_tol']})")
    for row in rep["known_angle_summary"]:
        if row["d_in"] == 1536:
            print(
                f"d_in=1536 theta={row['theta_deg']:>5} deg | theory={row['theoretical_sin']:.6e} | "
                f"fp32_mean={row['fp32_sin_ci95']['mean']:.6e} | abs_bias={row['fp32_abs_bias']:.3e}"
            )
