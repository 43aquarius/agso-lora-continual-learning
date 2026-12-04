"""Phase 2.3.6: Minimal Falsifiable Correctness Suite (Task 6) & Fair Isolated GPU Benchmark (Task 8).

- Strictly read-only on main, train_loop4.py, paper, historical results, and Phase 2.3.1-2.3.5 files.
- 0 formal Phase 2.3 (36-run) GPU experiments executed.
- Implements:
  Part A (Task 6): 15-case falsifiable correctness suite across 8 candidate algorithms:
    D  (Original Signed AGSO)
    A  (Deterministic Sign Canonicalization + Signed AGSO)
    C1 (Hard-Threshold Geometric Subspace Energy Gating)
    C2 (Continuous Linear-Ramp Geometric Subspace Energy Gating)
    C3 (Bounded-Temperature Sigmoid Geometric Subspace Energy Gating)
    E  (Historical Task Gradient Directed Reference)
    F  (Historical Parameter Update Direction Reference)
    G  (Subspace Projection + Directed Anchor)
    Strictly tests TRUE U -> UQ basis rotation (NOT M -> MQ!), U -> -U, U -> UD, column permutation,
    repeated/near-degenerate singular values, ill-conditioned matrices, zero/tiny gradients,
    aligned/antiparallel/orthogonal directed gradients, and full-subspace / orth-complement / mixed gradients.
  Part B (Task 8): Fair isolated single-call GPU performance benchmark (separate from correctness tests):
    d in {1536, 4096, 8960}, k in {8, 16, 32, 64}, r in {8, 16}, FP32 and FP16-in/FP32-acc,
    with warmup, CUDA synchronize, 30 timed reps, median & P95 latency (ms), peak allocated & reserved VRAM.
"""
import csv
import gc
import json
import math
import platform
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch


def get_env_info() -> Dict[str, Any]:
    cfg = np.show_config(mode="dicts")
    blas = cfg.get("Build Dependencies", {}).get("blas", {})
    lapack = cfg.get("Build Dependencies", {}).get("lapack", {})
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE",
        "gpu_total_vram_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1) if torch.cuda.is_available() else 0.0,
        "blas": f"{blas.get('name', 'unknown')} {blas.get('version', 'unknown')}",
        "lapack": f"{lapack.get('name', 'unknown')} {lapack.get('version', 'unknown')}",
    }


# ============================================================
# Candidate Algorithm Implementations (Isolated Audit Implementations)
# ============================================================
def _canon_signs(U: torch.Tensor) -> torch.Tensor:
    idx = torch.argmax(torch.abs(U), dim=0)
    vals = U[idx, torch.arange(U.shape[1], device=U.device)]
    signs = torch.where(vals < 0, -1.0, 1.0).to(U.dtype)
    return U * signs.unsqueeze(0)


def run_candidate(
    name: str,
    G: torch.Tensor,
    U: torch.Tensor,
    R_grad_old: torch.Tensor,
    R_delta_old: torch.Tensor,
    tau: float = -0.15,
    tau_dir: float = -0.15,
) -> Dict[str, torch.Tensor]:
    """Unified single-call candidate projector.
    Inputs:
      G: (r, d) current task gradient (update direction is -G)
      U: (d, k) orthonormal basis of historical subspace
      R_grad_old: (r, d) historical task gradient (old descent direction was -R_grad_old)
      R_delta_old: (r, d) historical task net parameter update (old descent direction was +R_delta_old)
    """
    orig_dtype = G.dtype
    g = G.float()
    u = U.float()
    eps = 1e-8

    if name == "D_orig_agso":
        coeffs = g @ u
        rn = torch.norm(g, dim=1, keepdim=True).clamp(min=eps)
        ucos = -coeffs / rn
        mask = (ucos < tau).float()
        proj = (coeffs * mask) @ u.t()
        return {"g_out": (g - proj).to(orig_dtype), "mask": mask, "score": ucos}

    if name == "A_sign_canon":
        u_c = _canon_signs(u)
        coeffs = g @ u_c
        rn = torch.norm(g, dim=1, keepdim=True).clamp(min=eps)
        ucos = -coeffs / rn
        mask = (ucos < tau).float()
        proj = (coeffs * mask) @ u_c.t()
        return {"g_out": (g - proj).to(orig_dtype), "mask": mask, "score": ucos}

    if name == "C1_geom_hard":
        g_par = (g @ u) @ u.t()
        rn = torch.norm(g, dim=1, keepdim=True).clamp(min=eps)
        rho = torch.norm(g_par, dim=1, keepdim=True) / rn
        mask = (rho > abs(tau)).float()
        return {"g_out": (g - mask * g_par).to(orig_dtype), "mask": mask, "score": rho}

    if name == "C2_geom_soft":
        # Continuous parameter-free linear ramp alpha(rho) = rho in [0, 1]
        g_par = (g @ u) @ u.t()
        rn = torch.norm(g, dim=1, keepdim=True).clamp(min=eps)
        rho = (torch.norm(g_par, dim=1, keepdim=True) / rn).clamp(0.0, 1.0)
        return {"g_out": (g - rho * g_par).to(orig_dtype), "mask": rho, "score": rho}

    if name == "C3_geom_sigmoid":
        # Bounded temperature sigmoid: alpha(rho) = sigmoid((rho - |tau|) / T), T=0.05
        g_par = (g @ u) @ u.t()
        rn = torch.norm(g, dim=1, keepdim=True).clamp(min=eps)
        rho = torch.norm(g_par, dim=1, keepdim=True) / rn
        alpha = torch.sigmoid((rho - abs(tau)) / 0.05)
        return {"g_out": (g - alpha * g_par).to(orig_dtype), "mask": alpha, "score": rho}

    if name == "E_hist_grad_ref":
        # Old descent direction is -R_grad_old; current descent is -g.
        # Alignment cos(-g, -r_old) = <g, r_old> / (||g|| ||r_old||). Conflict when < tau_dir.
        r_old = R_grad_old.float()
        r_norm = torch.norm(r_old, dim=1, keepdim=True)
        valid = (r_norm > eps).float()
        r_hat = r_old / r_norm.clamp(min=eps)
        gn = torch.norm(g, dim=1, keepdim=True).clamp(min=eps)
        dot = torch.sum(g * r_hat, dim=1, keepdim=True)
        kappa = (dot / gn) * valid
        mask = ((kappa < tau_dir) & (valid > 0.5)).float()
        proj = (mask * dot) * r_hat
        return {"g_out": (g - proj).to(orig_dtype), "mask": mask, "score": kappa}

    if name == "F_hist_delta_ref":
        # Old net update direction is +R_delta_old; current descent is -g.
        # Alignment cos(-g, +r_delta) = -<g, r_delta> / (||g|| ||r_delta||). Conflict when < tau_dir.
        r_old = R_delta_old.float()
        r_norm = torch.norm(r_old, dim=1, keepdim=True)
        valid = (r_norm > eps).float()
        r_hat = r_old / r_norm.clamp(min=eps)
        gn = torch.norm(g, dim=1, keepdim=True).clamp(min=eps)
        dot = torch.sum(g * r_hat, dim=1, keepdim=True)
        kappa = (-dot / gn) * valid
        mask = ((kappa < tau_dir) & (valid > 0.5)).float()
        proj = (mask * dot) * r_hat
        return {"g_out": (g - proj).to(orig_dtype), "mask": mask, "score": kappa}

    if name == "G_subspace_anchor":
        # Project directed anchor R_delta_old into historical subspace P = U U^T: r_par = (r U) U^T.
        # Strictly invariant to U -> UD and U -> UQ because r_par depends only on P = U U^T.
        r_old = R_delta_old.float()
        r_par = (r_old @ u) @ u.t()
        rp_norm = torch.norm(r_par, dim=1, keepdim=True)
        valid = (rp_norm > eps).float()
        r_hat = r_par / rp_norm.clamp(min=eps)
        gn = torch.norm(g, dim=1, keepdim=True).clamp(min=eps)
        dot = torch.sum(g * r_hat, dim=1, keepdim=True)
        kappa = (-dot / gn) * valid
        mask = ((kappa < tau_dir) & (valid > 0.5)).float()
        proj = (mask * dot) * r_hat
        return {"g_out": (g - proj).to(orig_dtype), "mask": mask, "score": kappa}

    raise ValueError(f"Unknown candidate: {name}")


CANDIDATES = [
    "D_orig_agso",
    "A_sign_canon",
    "C1_geom_hard",
    "C2_geom_soft",
    "C3_geom_sigmoid",
    "E_hist_grad_ref",
    "F_hist_delta_ref",
    "G_subspace_anchor",
]


# ============================================================
# Part A (Task 6): 15-Case Falsifiable Correctness Suite
# ============================================================
def run_task6_falsifiable_suite(device: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    d, k, r = 128, 16, 16
    tol = 1e-5
    gen = torch.Generator(device=device).manual_seed(23601)

    # Base orthonormal basis U (128, 16) and orthogonal complement basis V (128, 16)
    Q_full, _ = torch.linalg.qr(torch.randn((d, 2 * k), generator=gen, device=device, dtype=torch.float64), mode="reduced")
    U_base = Q_full[:, :k].float()
    V_orth = Q_full[:, k : 2 * k].float()

    # Directed references aligned inside historical subspace (so E, F, G all have meaningful non-zero projections)
    R_delta = (torch.randn((r, k), generator=gen, device=device, dtype=torch.float32) @ U_base.t())
    R_grad = -R_delta.clone()  # consistent semantics: old descent = -R_grad = +R_delta

    # Mixed gradient (50% subspace, 50% orth complement) for invariance tests
    G_mix = (
        0.5 * (torch.randn((r, k), generator=gen, device=device, dtype=torch.float32) @ U_base.t())
        + 0.5 * (torch.randn((r, k), generator=gen, device=device, dtype=torch.float32) @ V_orth.t())
    )
    # Transform operators on U (TRUE basis transforms: -U, U D, U Q, U P_perm)
    signs = torch.where(torch.rand((k,), generator=gen, device=device) < 0.5, -1.0, 1.0)
    signs[0] = -1.0
    signs[1] = 1.0
    U_neg = -U_base
    U_rand_sign = U_base * signs.unsqueeze(0)
    Q_rot, _ = torch.linalg.qr(torch.randn((k, k), generator=gen, device=device, dtype=torch.float64), mode="reduced")
    U_rot = (U_base.double() @ Q_rot).float()
    perm = torch.randperm(k, generator=gen, device=device)
    U_perm = U_base[:, perm]

    # SVD-derived bases for repeated / near-degenerate / ill-conditioned matrices
    def _svd_basis(s_vals: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q2, _ = torch.linalg.qr(torch.randn((k, k), generator=gen, device=device, dtype=torch.float64), mode="reduced")
        M = (Q_full[:, :k] * s_vals.unsqueeze(0)) @ q2.t()
        u32, _, _ = torch.linalg.svd(M.float(), full_matrices=False)
        u64, _, _ = torch.linalg.svd(M.double(), full_matrices=False)
        return u32[:, :k], u64[:, :k].float()

    U_rep32, U_rep64 = _svd_basis(torch.tensor([1.0, 1.0, 0.8, 0.8] + [0.5] * (k - 4), device=device, dtype=torch.float64))
    U_ndeg32, U_ndeg64 = _svd_basis(torch.tensor([1.0 - (i // 2) * 0.05 - (i % 2) * 1e-6 for i in range(k)], device=device, dtype=torch.float64))
    U_ill32, U_ill64 = _svd_basis(torch.logspace(0.0, -5.0, k, device=device, dtype=torch.float64))

    # 15 explicit test cases matching Task 6 checklist 1..15
    invariance_cases = [
        ("01_global_sign_flip_negU", U_base, U_neg, G_mix, "invariance"),
        ("02_random_col_sign_UD", U_base, U_rand_sign, G_mix, "invariance"),
        ("03_true_orth_rotation_UQ", U_base, U_rot, G_mix, "invariance"),
        ("04_col_permutation_UP", U_base, U_perm, G_mix, "invariance"),
        ("05_repeated_sv_fp32_vs_fp64", U_rep32, U_rep64, G_mix, "sv_stability"),
        ("06_near_degen_sv_fp32_vs_fp64", U_ndeg32, U_ndeg64, G_mix, "sv_stability"),
        ("07_ill_cond_1e5_fp32_vs_fp64", U_ill32, U_ill64, G_mix, "sv_stability"),
    ]

    for cname in CANDIDATES:
        for case_name, U_a, U_b, G_in, ctype in invariance_cases:
            oa = run_candidate(cname, G_in, U_a, R_grad, R_delta)
            ob = run_candidate(cname, G_in, U_b, R_grad, R_delta)
            gn = float(torch.norm(G_in.float(), p="fro").item()) + 1e-12
            g_rel = float(torch.norm(oa["g_out"] - ob["g_out"], p="fro").item()) / gn
            mask_diff = float(torch.mean(torch.abs(oa["mask"] - ob["mask"])).item()) if oa["mask"].shape == ob["mask"].shape else -1.0
            norm_ratio = float(torch.norm(oa["g_out"], p="fro").item()) / gn
            rows.append({
                "candidate": cname,
                "case_id": case_name,
                "case_type": ctype,
                "rel_grad_diff": round(g_rel, 8),
                "mask_abs_diff": round(mask_diff, 6),
                "gate_rate": round(float(oa["mask"].mean().item()), 6),
                "g_out_norm_ratio": round(norm_ratio, 6),
                "finite": bool(torch.isfinite(oa["g_out"]).all().item() and torch.isfinite(ob["g_out"]).all().item()),
                "passed": bool(g_rel <= tol and torch.isfinite(oa["g_out"]).all().item()),
            })

        # Semantic & boundary cases 08..15
        # Remember: old descent direction is +R_delta = -R_grad; current descent is -G.
        # Case 10: current descent SAME as old descent -> -G = +R_delta -> G = -R_delta (constructive!)
        # Case 11: current descent OPPOSITE to old descent -> -G = -R_delta -> G = +R_delta (destructive conflict!)
        # Case 12: current descent ORTHOGONAL to old descent -> G in V_orth
        G_zero = torch.zeros((r, d), device=device, dtype=torch.float32)
        G_tiny = torch.full((r, d), 1e-12, device=device, dtype=torch.float32)
        G_same_dir = -R_delta.clone()
        G_opp_dir = R_delta.clone()
        G_orth_ref = (torch.randn((r, k), generator=gen, device=device, dtype=torch.float32) @ V_orth.t())
        G_in_sub = (torch.randn((r, k), generator=gen, device=device, dtype=torch.float32) @ U_base.t())
        G_in_comp = G_orth_ref.clone()

        semantic_cases = [
            ("08_zero_grad", G_zero),
            ("09_tiny_grad_1e12", G_tiny),
            ("10_grad_same_as_old_descent", G_same_dir),
            ("11_grad_opposite_to_old_descent", G_opp_dir),
            ("12_grad_orth_to_old_ref", G_orth_ref),
            ("13_grad_fully_in_subspace", G_in_sub),
            ("14_grad_fully_in_orth_comp", G_in_comp),
            ("15_grad_mixed_subspace_and_comp", G_mix),
        ]

        for case_name, G_in in semantic_cases:
            o = run_candidate(cname, G_in, U_base, R_grad, R_delta)
            gn = float(torch.norm(G_in.float(), p="fro").item())
            out_n = float(torch.norm(o["g_out"].float(), p="fro").item())
            rel_change = float(torch.norm(o["g_out"] - G_in, p="fro").item()) / (gn + 1e-12)
            fin = bool(torch.isfinite(o["g_out"]).all().item())
            gate_r = float(o["mask"].mean().item())

            # Honest semantic expectation per case (strictly automatic)
            if case_name in ("08_zero_grad", "09_tiny_grad_1e12"):
                passed = bool(fin and out_n <= gn + 1e-10)
            elif case_name == "10_grad_same_as_old_descent":
                # Constructive direction should NOT be heavily projected if algorithm distinguishes direction
                passed = bool(fin and rel_change <= 1e-5)
            elif case_name == "11_grad_opposite_to_old_descent":
                # Destructive antiparallel conflict SHOULD be projected (rel_change > 0.5)
                passed = bool(fin and rel_change > 0.5)
            elif case_name in ("12_grad_orth_to_old_ref", "14_grad_fully_in_orth_comp"):
                # Orthogonal to historical subspace/ref -> should be untouched (rel_change <= 1e-5)
                passed = bool(fin and rel_change <= 1e-5)
            else:
                # Cases 13 & 15: report behavior without forcing arbitrary pass/fail; check finite & non-expanding norm
                passed = bool(fin and out_n <= gn + 1e-4)

            rows.append({
                "candidate": cname,
                "case_id": case_name,
                "case_type": "boundary_or_semantic",
                "rel_grad_diff": round(rel_change, 8),
                "mask_abs_diff": 0.0,
                "gate_rate": round(gate_r, 6),
                "g_out_norm_ratio": round(out_n / (gn + 1e-12) if gn > 0 else 0.0, 6),
                "finite": fin,
                "passed": passed,
            })
    return rows


# ============================================================
# Part B (Task 8): Fair Isolated Single-Call GPU Performance Benchmark
# ============================================================
def run_task8_gpu_benchmark(device: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not torch.cuda.is_available():
        return rows

    dims = [1536, 4096, 8960]
    ks = [8, 16, 32, 64]
    rs = [8, 16]
    dtypes = [("fp32", torch.float32), ("fp16_in_fp32_acc", torch.float16)]
    n_warmup = 5
    n_reps = 30

    for dt_label, dt in dtypes:
        for d in dims:
            for k in ks:
                for r in rs:
                    # Skip redundant (r=8, d=4096) only? No, 2*3*4*2 = 48 shapes x 8 candidates = 384 configs; super fast (~15s total!)
                    gen = torch.Generator(device=device).manual_seed(80000 + d + k * 10 + r)
                    U, _ = torch.linalg.qr(torch.randn((d, k), generator=gen, device=device, dtype=torch.float32), mode="reduced")
                    G = torch.randn((r, d), generator=gen, device=device, dtype=dt)
                    R_g = torch.randn((r, d), generator=gen, device=device, dtype=dt)
                    R_d = torch.randn((r, d), generator=gen, device=device, dtype=dt)

                    for cname in CANDIDATES:
                        for _ in range(n_warmup):
                            _ = run_candidate(cname, G, U, R_g, R_d)
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()

                        times_ms = []
                        for _ in range(n_reps):
                            torch.cuda.synchronize()
                            t0 = time.perf_counter()
                            _ = run_candidate(cname, G, U, R_g, R_d)
                            torch.cuda.synchronize()
                            times_ms.append((time.perf_counter() - t0) * 1000.0)

                        peak_alloc = round(torch.cuda.max_memory_allocated() / (1024**2), 3)
                        peak_res = round(torch.cuda.max_memory_reserved() / (1024**2), 3)
                        arr = np.array(times_ms)
                        rows.append({
                            "candidate": cname,
                            "dtype_mode": dt_label,
                            "d": d,
                            "k": k,
                            "r": r,
                            "n_reps": n_reps,
                            "median_ms": round(float(np.median(arr)), 4),
                            "p95_ms": round(float(np.percentile(arr, 95)), 4),
                            "mean_ms": round(float(np.mean(arr)), 4),
                            "peak_allocated_mb": peak_alloc,
                            "peak_reserved_mb": peak_res,
                        })
                    del U, G, R_g, R_d
    return rows


def main() -> None:
    t0 = time.perf_counter()
    env = get_env_info()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("[ENV]", json.dumps(env, indent=2))

    # Part A: Task 6 (15-case falsifiable correctness suite)
    t6_rows = run_task6_falsifiable_suite(device)
    with open("task6_falsifiable_correctness.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t6_rows[0].keys()))
        w.writeheader()
        w.writerows(t6_rows)

    print("[TASK6 SUMMARY]")
    for cname in CANDIDATES:
        sub = [r for r in t6_rows if r["candidate"] == cname]
        inv_sub = [r for r in sub if r["case_type"] == "invariance"]
        sv_sub = [r for r in sub if r["case_type"] == "sv_stability"]
        sem_sub = [r for r in sub if r["case_type"] == "boundary_or_semantic"]
        c10 = next(r for r in sub if r["case_id"] == "10_grad_same_as_old_descent")
        c11 = next(r for r in sub if r["case_id"] == "11_grad_opposite_to_old_descent")
        print(
            f"  {cname:18s}: total={sum(r['passed'] for r in sub):2d}/{len(sub)} | "
            f"inv(1-4)={sum(r['passed'] for r in inv_sub)}/4 | "
            f"sv(5-7)={sum(r['passed'] for r in sv_sub)}/3 | "
            f"sem(8-15)={sum(r['passed'] for r in sem_sub)}/8 | "
            f"same_dir_chg={c10['rel_grad_diff']:.3f} opp_dir_chg={c11['rel_grad_diff']:.3f}"
        )

    # Part B: Task 8 (Fair isolated single-call GPU benchmark)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    t8_rows = run_task8_gpu_benchmark(device)
    if t8_rows:
        with open("task8_isolated_gpu_benchmark.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(t8_rows[0].keys()))
            w.writeheader()
            w.writerows(t8_rows)
        print("[TASK8 BENCHMARK SUMMARY (d=8960, k=32, r=16, fp32)]")
        for cname in CANDIDATES:
            row = next(x for x in t8_rows if x["candidate"] == cname and x["d"] == 8960 and x["k"] == 32 and x["r"] == 16 and x["dtype_mode"] == "fp32")
            print(f"  {cname:18s}: median={row['median_ms']:.4f} ms | p95={row['p95_ms']:.4f} ms | peak_alloc={row['peak_allocated_mb']:.3f} MB | peak_res={row['peak_reserved_mb']:.3f} MB")

    print(f"[DONE] total_elapsed_sec={round(time.perf_counter() - t0, 2)}")


if __name__ == "__main__":
    main()
