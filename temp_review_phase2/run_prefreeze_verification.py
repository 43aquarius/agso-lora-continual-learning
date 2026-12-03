"""Executable Phase 2.3 Pre-Freeze Verification & Orthogonality Calibration Suite.

Strictly read-only on main, train_loop4.py, paper, and historical data.
Outputs JSON log and calibration CSV under temp_review_phase2/.
"""
from __future__ import annotations

import ast
import csv
import json
import math
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from subspace_metrics_ref import (
    SubspaceMetricError,
    check_and_clip_energy,
    compute_subspace_metrics,
)

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parent
TRAIN_SCRIPT = REPO_ROOT / "kaggle_kernels" / "loop4_ablation_cross_arch" / "train_loop4.py"


def get_env_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": "NOT INSTALLED",
        "cuda": "NOT AVAILABLE (no GPU / torch not installed)",
        "cublas": "NOT AVAILABLE (CUDA not available)",
        "blas_lapack": (
            lambda cfg: {
                "blas": cfg.get("Build Dependencies", {}).get("blas", {}).get("name", "unknown")
                + " " + str(cfg.get("Build Dependencies", {}).get("blas", {}).get("version", "unknown")),
                "lapack": cfg.get("Build Dependencies", {}).get("lapack", {}).get("name", "unknown")
                + " " + str(cfg.get("Build Dependencies", {}).get("lapack", {}).get("version", "unknown")),
            }
        )(np.show_config(mode="dicts")),
        "seed_base": 20261202,
    }
    try:
        import torch  # type: ignore
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda if torch.cuda.is_available() else "torch installed, CUDA unavailable"
    except ImportError:
        pass
    return info


def basis_vec(d: int, idx: int, dtype: np.dtype) -> np.ndarray:
    v = np.zeros((d, 1), dtype=dtype)
    v[idx, 0] = 1.0
    return v


def run_test(results: List[Dict[str, Any]], test_id: str, category: str, fn: Callable[[], Dict[str, Any]]) -> None:
    t0 = time.perf_counter()
    try:
        details = fn()
        status = details.pop("_status", "PASS")
        results.append({
            "test_id": test_id,
            "category": category,
            "status": status,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "details": details,
        })
    except Exception as exc:
        results.append({
            "test_id": test_id,
            "category": category,
            "status": "FAIL",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        })


def stage2_subspace_metric_tests(results: List[Dict[str, Any]]) -> None:
    d = 16
    for dtype_name, dt in [("FP64", np.float64), ("FP32", np.float32)]:
        tol = 1e-12 if dt == np.float64 else 1e-6

        # #1: 1D detected covering 2D true
        def t1(dt=dt, tol=tol):
            Q = np.hstack([basis_vec(d, 0, dt), basis_vec(d, 1, dt)])
            U = (basis_vec(d, 0, dt) + basis_vec(d, 1, dt)) / dt(math.sqrt(2.0))
            res = compute_subspace_metrics(Q, U)
            assert res["svd_calls"] == 1
            assert res["m_cov"] + res["spurious_subspace_dim"] == res["k_det"]
            assert res["m_cov"] == 1
            assert abs(res["subspace_miss_fraction"] - 0.5) <= tol
            assert abs(res["uncovered_gt_energy"] - 0.5) <= tol
            assert res["spurious_subspace_dim"] == 0
            assert abs(res["spurious_subspace_energy"] - 0.0) <= tol
            assert abs(res["rank_deficit_fraction"] - 0.5) <= tol
            return res
        run_test(results, f"M1_1d_covers_2d_{dtype_name}", "subspace_metrics", t1)

        # #2: 1 true + 1 spurious
        def t2(dt=dt, tol=tol):
            Q = basis_vec(d, 0, dt)
            U = np.hstack([basis_vec(d, 0, dt), basis_vec(d, 4, dt)])
            res = compute_subspace_metrics(Q, U)
            assert res["svd_calls"] == 1
            assert res["m_cov"] + res["spurious_subspace_dim"] == res["k_det"]
            assert abs(res["subspace_miss_fraction"] - 0.0) <= tol
            assert abs(res["uncovered_gt_energy"] - 0.0) <= tol
            assert res["spurious_subspace_dim"] == 1
            assert abs(res["spurious_subspace_energy"] - 1.0) <= tol
            assert abs(res["rank_deficit_fraction"] - 0.0) <= tol
            return res
        run_test(results, f"M2_1true_1spurious_{dtype_name}", "subspace_metrics", t2)

        # #3: Arbitrary orthogonal rotation of U_det (45 deg)
        def t3(dt=dt, tol=tol):
            Q = basis_vec(d, 0, dt)
            U = np.hstack([basis_vec(d, 0, dt), basis_vec(d, 4, dt)])
            c = dt(1.0 / math.sqrt(2.0))
            R2 = np.array([[c, c], [c, -c]], dtype=dt)
            res0 = compute_subspace_metrics(Q, U)
            res1 = compute_subspace_metrics(Q, U @ R2)
            assert res1["svd_calls"] == 1
            assert res1["m_cov"] + res1["spurious_subspace_dim"] == res1["k_det"]
            assert res1["spurious_subspace_dim"] == res0["spurious_subspace_dim"] == 1
            assert abs(res1["subspace_miss_fraction"] - res0["subspace_miss_fraction"]) <= tol
            assert abs(res1["uncovered_gt_energy"] - res0["uncovered_gt_energy"]) <= tol
            assert abs(res1["spurious_subspace_energy"] - res0["spurious_subspace_energy"]) <= tol
            return {"orig": res0["spurious_subspace_dim"], "rot": res1["spurious_subspace_dim"], "sigmas_rot": res1["sigmas"]}
        run_test(results, f"M3_U_det_rotation_inv_{dtype_name}", "subspace_metrics", t3)

        # #4: Arbitrary orthogonal rotation of Q_perp
        def t4(dt=dt, tol=tol):
            Q = np.hstack([basis_vec(d, 0, dt), basis_vec(d, 1, dt)])
            U = (basis_vec(d, 0, dt) + basis_vec(d, 1, dt)) / dt(math.sqrt(2.0))
            rng = np.random.default_rng(42)
            R1, _ = np.linalg.qr(rng.standard_normal((2, 2)))
            R1 = R1.astype(dt)
            res0 = compute_subspace_metrics(Q, U)
            res1 = compute_subspace_metrics(Q @ R1, U)
            assert res1["m_cov"] + res1["spurious_subspace_dim"] == res1["k_det"]
            assert abs(res1["subspace_miss_fraction"] - res0["subspace_miss_fraction"]) <= tol
            assert abs(res1["uncovered_gt_energy"] - res0["uncovered_gt_energy"]) <= tol
            assert res1["spurious_subspace_dim"] == res0["spurious_subspace_dim"] == 0
            return {"orig_miss": res0["subspace_miss_fraction"], "rot_miss": res1["subspace_miss_fraction"]}
        run_test(results, f"M4_Q_perp_rotation_inv_{dtype_name}", "subspace_metrics", t4)

        # #5: Identical subspaces
        def t5(dt=dt, tol=tol):
            Q = np.eye(d, 4, dtype=dt)
            res = compute_subspace_metrics(Q, Q.copy())
            assert res["m_cov"] == 4 and res["spurious_subspace_dim"] == 0
            assert abs(res["subspace_miss_fraction"]) <= tol
            assert abs(res["uncovered_gt_energy"]) <= tol
            assert abs(res["spurious_subspace_energy"]) <= tol
            return res
        run_test(results, f"M5_identical_{dtype_name}", "subspace_metrics", t5)

        # #6: Completely orthogonal subspaces
        def t6(dt=dt, tol=tol):
            Q = np.hstack([basis_vec(d, 0, dt), basis_vec(d, 1, dt)])
            U = np.hstack([basis_vec(d, 2, dt), basis_vec(d, 3, dt)])
            res = compute_subspace_metrics(Q, U)
            assert res["m_cov"] == 0 and res["spurious_subspace_dim"] == 2
            assert abs(res["subspace_miss_fraction"] - 1.0) <= tol
            assert abs(res["uncovered_gt_energy"] - 1.0) <= tol
            assert abs(res["spurious_subspace_energy"] - 2.0) <= tol
            assert abs(res["rank_deficit_fraction"] - 0.0) <= tol
            return res
        run_test(results, f"M6_orthogonal_{dtype_name}", "subspace_metrics", t6)

        # #7: k_det > m_true
        def t7(dt=dt, tol=tol):
            Q = np.eye(d, 2, dtype=dt)
            U = np.eye(d, 4, dtype=dt)
            res = compute_subspace_metrics(Q, U)
            assert res["m_cov"] == 2 and res["spurious_subspace_dim"] == 2
            assert res["m_cov"] + res["spurious_subspace_dim"] == res["k_det"]
            assert abs(res["subspace_miss_fraction"]) <= tol
            assert abs(res["spurious_subspace_energy"] - 2.0) <= tol
            return res
        run_test(results, f"M7_kdet_gt_mtrue_{dtype_name}", "subspace_metrics", t7)

        # #8: Empty boundaries
        def t8(dt=dt):
            Q4 = np.eye(d, 4, dtype=dt)
            U0 = np.zeros((d, 0), dtype=dt)
            r1 = compute_subspace_metrics(Q4, U0)
            assert r1["svd_calls"] == 0 and r1["subspace_miss_fraction"] == 1.0 and r1["spurious_subspace_dim"] == 0 and r1["rank_deficit_fraction"] == 1.0

            Q0 = np.zeros((d, 0), dtype=dt)
            U2 = np.eye(d, 2, dtype=dt)
            r2 = compute_subspace_metrics(Q0, U2)
            assert r2["svd_calls"] == 0 and r2["subspace_miss_fraction"] is None and r2["spurious_subspace_dim"] == 2 and abs(r2["spurious_subspace_energy"] - 2.0) < 1e-6

            r3 = compute_subspace_metrics(Q0, U0)
            assert r3["svd_calls"] == 0 and r3["subspace_miss_fraction"] is None and r3["spurious_subspace_dim"] == 0
            return {"empty_U": r1["subspace_miss_fraction"], "empty_Q_spur": r2["spurious_subspace_dim"], "both_empty_spur": r3["spurious_subspace_dim"]}
        run_test(results, f"M8_empty_boundaries_{dtype_name}", "subspace_metrics", t8)

        # #8b: 60-degree 1D simultaneous non-zero example
        def t8b(dt=dt, tol=tol):
            Q = basis_vec(d, 0, dt)
            rad = math.radians(60.0)
            U = dt(math.cos(rad)) * basis_vec(d, 0, dt) + dt(math.sin(rad)) * basis_vec(d, 4, dt)
            res = compute_subspace_metrics(Q, U)
            assert res["subspace_miss_fraction"] == 1.0
            assert res["spurious_subspace_dim"] == 1
            assert res["rank_deficit_fraction"] == 0.0
            assert abs(res["uncovered_gt_energy"] - 0.75) <= tol
            assert abs(res["spurious_subspace_energy"] - 0.75) <= tol
            assert res["m_cov"] + res["spurious_subspace_dim"] == 1
            return res
        run_test(results, f"M8b_60deg_non_exclusive_{dtype_name}", "subspace_metrics", t8b)

        # #9A, #9B, #9C: 45 deg, 44.99 deg, 45.01 deg
        def t9(dt=dt, tol=tol):
            Q = basis_vec(d, 0, dt)
            def make_u(deg: float) -> np.ndarray:
                r = math.radians(deg)
                return dt(math.cos(r)) * basis_vec(d, 0, dt) + dt(math.sin(r)) * basis_vec(d, 4, dt)

            r45 = compute_subspace_metrics(Q, make_u(45.0))
            r4499 = compute_subspace_metrics(Q, make_u(44.99))
            r4501 = compute_subspace_metrics(Q, make_u(45.01))

            # 9B: complementary invariant MUST hold regardless of rounding
            assert r45["m_cov"] + r45["spurious_subspace_dim"] == 1
            assert abs(r45["raw_uncovered_gt_energy"] - 0.5) <= tol
            assert abs(r45["raw_spurious_subspace_energy"] - 0.5) <= tol
            # 9C: boundary_ambiguous & side separation
            assert r45["boundary_ambiguous"] is True
            assert r4499["m_cov"] == 1 and r4499["spurious_subspace_dim"] == 0 and r4499["boundary_ambiguous"] is False
            assert r4501["m_cov"] == 0 and r4501["spurious_subspace_dim"] == 1 and r4501["boundary_ambiguous"] is False
            return {
                "theoretical_45": {"sigma": 1.0 / math.sqrt(2.0), "m_cov": 1, "spurious_subspace_dim": 0},
                "actual_45": {"sigma": r45["sigmas"][0], "m_cov": r45["m_cov"], "spurious_subspace_dim": r45["spurious_subspace_dim"], "boundary_ambiguous": r45["boundary_ambiguous"]},
                "actual_44_99": {"sigma": r4499["sigmas"][0], "m_cov": r4499["m_cov"], "spurious_subspace_dim": r4499["spurious_subspace_dim"], "boundary_ambiguous": r4499["boundary_ambiguous"]},
                "actual_45_01": {"sigma": r4501["sigmas"][0], "m_cov": r4501["m_cov"], "spurious_subspace_dim": r4501["spurious_subspace_dim"], "boundary_ambiguous": r4501["boundary_ambiguous"]},
            }
        run_test(results, f"M9ABC_45deg_boundary_{dtype_name}", "subspace_metrics", t9)

        # #10a, #10b, #10c: Distinct error types
        def t10a(dt=dt):
            try:
                compute_subspace_metrics(np.eye(d, 2, dtype=dt), np.eye(d + 1, 2, dtype=dt))
            except SubspaceMetricError as e:
                assert e.code == "INVALID_SHAPE"
                return {"raised": e.code}
            raise AssertionError("Expected INVALID_SHAPE")
        run_test(results, f"M10a_invalid_shape_{dtype_name}", "subspace_metrics", t10a)

        def t10b(dt=dt):
            U = np.eye(d, 2, dtype=dt)
            U[0, 0] = np.nan
            try:
                compute_subspace_metrics(np.eye(d, 2, dtype=dt), U)
            except SubspaceMetricError as e:
                assert e.code == "NON_FINITE_INPUT"
                return {"raised": e.code}
            raise AssertionError("Expected NON_FINITE_INPUT")
        run_test(results, f"M10b_non_finite_{dtype_name}", "subspace_metrics", t10b)

        def t10c(dt=dt):
            U = 2.0 * basis_vec(d, 0, dt)
            try:
                compute_subspace_metrics(basis_vec(d, 0, dt), U)
            except SubspaceMetricError as e:
                assert e.code == "INVALID_NON_ORTHONORMAL_INPUT"
                return {"raised": e.code}
            raise AssertionError("Expected INVALID_NON_ORTHONORMAL_INPUT")
        run_test(results, f"M10c_non_orthonormal_{dtype_name}", "subspace_metrics", t10c)

        # #11a, #11b, #11c: Energy bounds
        def t11a(dt=dt, tol=tol):
            Q = np.hstack([basis_vec(d, 0, dt), basis_vec(d, 1, dt)])
            U = (basis_vec(d, 0, dt) + basis_vec(d, 1, dt)) / dt(math.sqrt(2.0))
            res = compute_subspace_metrics(Q, U)
            assert abs(res["raw_uncovered_gt_energy"] - 0.5) <= tol
            assert abs(res["raw_spurious_subspace_energy"] - 0.0) <= tol
            return {"raw_uncov": res["raw_uncovered_gt_energy"], "raw_spur": res["raw_spurious_subspace_energy"]}
        run_test(results, f"M11a_energy_valid_{dtype_name}", "subspace_metrics", t11a)

        def t11b(dt=dt):
            tau = 1e-12 if dt == np.float64 else 1e-5
            eps = 1e-13 if dt == np.float64 else 1e-7
            r_low, c_low = check_and_clip_energy(-eps, 0.0, 1.0, tau, "uncovered_gt_energy")
            r_hi, c_hi = check_and_clip_energy(1.0 + eps, 0.0, 1.0, tau, "uncovered_gt_energy")
            assert r_low == -eps and c_low == 0.0
            assert r_hi == 1.0 + eps and c_hi == 1.0
            return {"raw_low": r_low, "clipped_low": c_low, "raw_hi": r_hi, "clipped_hi": c_hi}
        run_test(results, f"M11b_energy_mild_clip_{dtype_name}", "subspace_metrics", t11b)

        def t11c(dt=dt):
            tau = 1e-12 if dt == np.float64 else 1e-5
            try:
                check_and_clip_energy(-0.05, 0.0, 1.0, tau, "uncovered_gt_energy")
            except SubspaceMetricError as e:
                assert e.code == "NUMERIC_BOUND_VIOLATION"
                return {"raised": e.code}
            raise AssertionError("Expected NUMERIC_BOUND_VIOLATION")
        run_test(results, f"M11c_energy_violation_{dtype_name}", "subspace_metrics", t11c)


def stage3_orthogonality_calibration(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    dims = [64, 1536, 8960]
    cols_list = [1, 4, 20, 64]
    dtypes = [("FP64", np.float64, 1e-11), ("FP32", np.float32, 1e-5)]
    n_seeds = 10
    cal_rows: List[Dict[str, Any]] = []

    for dt_name, dt, prov_tol in dtypes:
        for d_in in dims:
            for k_cols in cols_list:
                frob_errs = []
                max_errs = []
                for s_idx in range(n_seeds):
                    seed = 50000 + d_in * 10 + k_cols * 100 + s_idx
                    rng = np.random.default_rng(seed)
                    # Construct known orthonormal matrix in FP64 then cast to target dtype
                    Z = rng.standard_normal((d_in, k_cols)).astype(np.float64)
                    Q, _ = np.linalg.qr(Z, mode="reduced")
                    Q_t = Q.astype(dt)
                    diff = (Q_t.T @ Q_t) - np.eye(k_cols, dtype=dt)
                    frob_errs.append(float(np.linalg.norm(diff, ord="fro")))
                    max_errs.append(float(np.max(np.abs(diff))))
                frob_arr = np.array(frob_errs)
                max_arr = np.array(max_errs)
                passed = bool(np.all(frob_arr <= prov_tol))
                row = {
                    "device": "CPU",
                    "dtype": dt_name,
                    "d_in": d_in,
                    "k_cols": k_cols,
                    "n_seeds": n_seeds,
                    "provisional_tol_frob": prov_tol,
                    "frob_mean": float(frob_arr.mean()),
                    "frob_p95": float(np.percentile(frob_arr, 95)),
                    "frob_max": float(frob_arr.max()),
                    "max_abs_mean": float(max_arr.mean()),
                    "max_abs_max": float(max_arr.max()),
                    "passes_provisional_tol": passed,
                }
                cal_rows.append(row)
                results.append({
                    "test_id": f"CAL_CPU_{dt_name}_d{d_in}_k{k_cols}",
                    "category": "orthogonality_calibration",
                    "status": "PASS" if passed else "FAIL",
                    "details": row,
                })

    # Record each of the 24 CUDA calibration cells explicitly as an individual SKIP item
    for dt_name, _, prov_tol in dtypes:
        for d_in in dims:
            for k_cols in cols_list:
                results.append({
                    "test_id": f"CAL_CUDA_{dt_name}_d{d_in}_k{k_cols}",
                    "category": "orthogonality_calibration_cuda",
                    "status": "SKIP",
                    "details": {
                        "device": "CUDA",
                        "dtype": dt_name,
                        "d_in": d_in,
                        "k_cols": k_cols,
                        "provisional_tol_frob": prov_tol,
                        "reason": "CUDA / PyTorch not available in local CPU sandbox (run on Kaggle T4 separately).",
                    },
                })
    return cal_rows


def stage4_existing_source_gap_audit(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    src = TRAIN_SCRIPT.read_text(encoding="utf-8")

    # Faithful NumPy mirror of train_loop4.py L119-129 to verify exact failure modes read-only
    def mirror_current_update(u_hist: np.ndarray | None, lora_a: np.ndarray, thresh: float = 0.95, k_max: int = 64):
        new_vecs = lora_a.astype(np.float32).T
        combined = np.concatenate([u_hist, new_vecs], axis=1) if u_hist is not None else new_vecs
        u, s, _ = np.linalg.svd(combined, full_matrices=False)
        energy = np.cumsum(s ** 2) / (np.sum(s ** 2) + 1e-12)
        k = int(np.searchsorted(energy, thresh)) + 1
        k = min(k, k_max, u.shape[1])
        return u[:, :k], s, energy, k

    gaps: Dict[str, Any] = {}

    # 1. Empty + Exact Zero
    _, s1, e1, k1 = mirror_current_update(None, np.zeros((16, 64), dtype=np.float32))
    gaps["defect_1_empty_zero"] = {"observed_k": k1, "expected_k": 0, "reproduced": k1 == 16}

    # 2. Non-empty (k_old=24) + Exact Zero
    u_old24 = np.eye(64, 24, dtype=np.float32)
    _, s2, e2, k2 = mirror_current_update(u_old24, np.zeros((16, 64), dtype=np.float32))
    gaps["defect_2_nonempty_zero_shrink"] = {"k_old": 24, "observed_k": k2, "expected_k": 24, "reproduced": k2 < 24}

    # 3. Empty + Small Normal Signal (norm=1e-7, rank-1)
    v_small = np.zeros((16, 64), dtype=np.float32)
    v_small[0, 0] = 1e-7
    _, s3, e3, k3 = mirror_current_update(None, v_small)
    gaps["defect_3_small_normal_signal"] = {"observed_k": k3, "expected_k": 1, "reproduced": k3 == 16}

    # 4. Static feature gap checks on train_loop4.py
    gaps["static_checks"] = {
        "has_dead_code_L493_salience_topk": 'if method == "mid_agso_salience_topk":' in src,
        "strict_skips_conflict_ratios": 'if selective_mode == "strict":' in src,
        "has_a_proj_only": '"a_proj_only"' in src,
        "has_layer_params": "a_proj_layers" in src or "b_anchor_layers" in src,
        "has_b_norm_mode": "b_norm_mode" in src,
        "has_norm_svd": "norm_cols" in src or "svd_mode" in src,
        "has_r_removed": "R_removed" in src or "r_removed" in src,
        "has_peak_vram": "max_memory_allocated" in src,
        "has_numpy_seed": "np.random.seed" in src,
        "has_cudnn_deterministic": "cudnn.deterministic" in src,
        "has_nan_inf_guard_in_svd": "isfinite" in src,
    }

    # Record PyTorch/GPU-dependent pre-freeze tests explicitly as SKIP
    for tid, reason in [
        ("TORCH_DEFAULT_AGSO_REGRESSION", "PyTorch not installed in local CPU sandbox; requires PyTorch environment."),
        ("TORCH_SEED_CUDNN_TEST", "PyTorch/CUDA not installed in local CPU sandbox."),
        ("GPU_SMOKE_T4_T1_T2", "No Tesla T4 GPU available in local sandbox; formal GPU budget untouched (0 runs)."),
    ]:
        results.append({"test_id": tid, "category": "torch_or_gpu_dependent", "status": "SKIP", "details": {"reason": reason}})

    return gaps


def main() -> None:
    env = get_env_info()
    results: List[Dict[str, Any]] = []
    stage2_subspace_metric_tests(results)
    cal_rows = stage3_orthogonality_calibration(results)
    gaps = stage4_existing_source_gap_audit(results)

    summary = {
        "total": len(results),
        "PASS": sum(1 for r in results if r["status"] == "PASS"),
        "FAIL": sum(1 for r in results if r["status"] == "FAIL"),
        "SKIP": sum(1 for r in results if r["status"] == "SKIP"),
    }

    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "env": env,
        "summary": summary,
        "failed_tests": [r for r in results if r["status"] == "FAIL"],
        "skipped_tests": [r for r in results if r["status"] == "SKIP"],
        "existing_source_gaps": gaps,
        "results": results,
    }

    log_path = OUT_DIR / "prefreeze_verification_log.json"
    log_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = OUT_DIR / "orthogonality_calibration_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(cal_rows[0].keys()))
        writer.writeheader()
        writer.writerows(cal_rows)

    print("SUMMARY:", json.dumps(summary))
    print("FAILED:", [r["test_id"] for r in payload["failed_tests"]])
    print("SKIPPED:", [r["test_id"] for r in payload["skipped_tests"]])
    print("GAPS:", json.dumps(gaps, indent=2))


if __name__ == "__main__":
    main()
