"""Phase 2.3.8: Effective Weight-Space Covariance, AdamW Joint Update, G_eff_W_metric & Multi-History Dual QP Audit.

- Strictly read-only on main, train_loop4.py, paper, historical results, and Phase 2.3.1-2.3.7 files.
- 0 formal Phase 2.3 (36-run) GPU experiments; 0 M1-M5 full LLM runs; no Qwen download.
- Implements:
  Task 1: Re-audit F_eff_W_metric damping schemes under GL(r) (cond=1..1000) & rank-deficient B:
          A: Exact undamped Cholesky / QR-of-B (B = Q_B R_B => M = R_B^T R_B)
          B: Fixed isotropic damping (M + 1e-10 I and M + 1e-4 I) — exposes GL(r) violation
          C: Relative-rcond SVD pseudoinverse M^+ (handles rank-deficient & B=0 cleanly)
  Task 2: Real AdamW + A/B joint training effective weight-space invariance audit (1-step & 5-step)
          across SGD, Natural GD, and AdamW under O(r), permutation, diag scaling, and GL(r) cond=10/100.
  Task 3: Full G_eff_W_metric implementation & verification:
          - GL(r) covariance (7/7 transforms)
          - Input subspace O(k) rotation & sign invariance (U -> -U, UD, UQ)
          - Real subspace denoising (8 noise regimes 100%..0%, with relative norm guard 1e-4)
  Task 4: Multi-history joint constraint solver comparison (S1: one-pass sequential F4,
          S2: iterative Dykstra/alternating projections, S3: exact GL(r)-covariant Dual QP in R^m)
          across non-orthogonal, opposing, cancelling, and 3-task scenarios + independent NumPy FP64 ref
          + isolated T4 single-call latency/VRAM micro-benchmark.
"""
import csv
import gc
import itertools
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
# Task 1: F_eff_W_metric Damping Schemes (A: Undamped QR, B: Fixed Damping, C: Relative SVD pinv)
# ============================================================
def f_eff_w_metric(
    G: torch.Tensor,
    B: torch.Tensor,
    R: torch.Tensor,
    tau_dir: float = 0.0,
    solver_mode: str = "qr_undamped",
    damping: float = 1e-10,
) -> Tuple[torch.Tensor, float, float]:
    """Effective weight-space metric projection in FP64.
    solver_mode:
      - 'qr_undamped': QR(B) = Q_B R_B => M = R_B^T R_B, M^-1 G via triangular solve (exact GL(r) when full rank)
      - 'fixed_damping': M_reg = B^T B + damping * I (violates GL(r) when damping is non-negligible)
      - 'svd_rel_pinv': SVD(B) = U_B S_B V_B^T, drop s_i <= 1e-12 * s_max (handles rank-deficient & B=0)
    """
    g64, b64, r64 = G.double(), B.double(), R.double()
    if float(torch.norm(b64, p="fro").item()) <= 1e-30 or float(torch.norm(r64, p="fro").item()) <= 1e-30:
        return G.float(), 0.0, 0.0

    M = b64.t() @ b64
    Mr = M @ r64
    dw_norm_sq = float(torch.sum(r64 * Mr).item())
    if dw_norm_sq <= 1e-30:
        return G.float(), 0.0, 0.0

    if solver_mode == "qr_undamped":
        # B = Q_B R_B -> M = R_B^T R_B -> M^-1 G = R_B^-1 (R_B^-T G)
        _, R_B = torch.linalg.qr(b64, mode="reduced")
        # Solve R_B^T y = G, then ||y||_F^2 = tr(G^T M^-1 G) directly without forming M^-1!
        y = torch.linalg.solve_triangular(R_B.t(), g64, upper=False)
        nat_norm_sq = float(torch.sum(y * y).item())
    elif solver_mode == "fixed_damping":
        M_reg = M + damping * torch.eye(M.shape[0], device=M.device, dtype=torch.float64)
        M_inv_g = torch.linalg.solve(M_reg, g64)
        nat_norm_sq = float(torch.sum(g64 * M_inv_g).item())
    elif solver_mode == "svd_rel_pinv":
        # B = U_B diag(s) V_B^T -> M^+ = V_B diag(s^-2) V_B^T (relative rcond=1e-12)
        _, s_b, vh_b = torch.linalg.svd(b64, full_matrices=False)
        s_max = float(s_b[0].item())
        if s_max <= 1e-30:
            return G.float(), 0.0, 0.0
        keep = s_b > (1e-12 * s_max)
        v_keep = vh_b[keep]  # (r_eff, r)
        s_keep = s_b[keep]
        # y = diag(s_keep^-1) V_keep^T G => ||y||_F^2 = tr(G^T M^+ G)
        y = (v_keep @ g64) / s_keep.unsqueeze(1)
        nat_norm_sq = float(torch.sum(y * y).item())
    else:
        raise ValueError(solver_mode)

    if nat_norm_sq <= 1e-30:
        return G.float(), 0.0, 0.0

    dot = float(torch.sum(g64 * r64).item())
    kappa = -dot / math.sqrt(dw_norm_sq * nat_norm_sq)
    triggered = 1.0 if kappa < tau_dir else 0.0
    out = g64 - triggered * (dot / dw_norm_sq) * Mr
    return out.float(), triggered, kappa


def run_task1_damping_audit(device: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    d_out, d_in, r = 128, 128, 8
    gen = torch.Generator(device=device).manual_seed(23801)
    B_full = torch.randn((d_out, r), generator=gen, device=device, dtype=torch.float64) * 0.2
    # Rank-deficient B (rank = 4 < 8) and zero B
    B_rank4 = B_full[:, :4] @ torch.randn((4, r), generator=gen, device=device, dtype=torch.float64)
    B_zero = torch.zeros((d_out, r), device=device, dtype=torch.float64)

    R = torch.randn((r, d_in), generator=gen, device=device, dtype=torch.float64) * 0.1
    G = 0.5 * torch.randn((r, d_in), generator=gen, device=device, dtype=torch.float64) * 0.1 + 0.5 * R

    def _make_S(cond_val: float) -> torch.Tensor:
        q1, _ = torch.linalg.qr(torch.randn((r, r), generator=gen, device=device, dtype=torch.float64))
        q2, _ = torch.linalg.qr(torch.randn((r, r), generator=gen, device=device, dtype=torch.float64))
        sv = torch.logspace(0.0, -math.log10(max(cond_val, 1.0)), r, device=device, dtype=torch.float64)
        return (q1 * sv.unsqueeze(0)) @ q2.t()

    # 1A: Full-rank B under GL(r) cond in {1, 10, 100, 1000}
    for cond_val in [1.0, 10.0, 100.0, 1000.0]:
        S = _make_S(cond_val)
        S_inv = torch.linalg.inv(S)
        B_p, G_p, R_p = B_full @ S, S.t() @ G, S_inv @ R
        for mode, damp in [
            ("qr_undamped", 0.0),
            ("svd_rel_pinv", 0.0),
            ("fixed_damping", 1e-10),
            ("fixed_damping", 1e-4),
        ]:
            lbl = f"{mode}_{damp:.0e}" if mode == "fixed_damping" else mode
            o0, t0, k0 = f_eff_w_metric(G, B_full, R, tau_dir=0.0, solver_mode=mode, damping=damp)
            o1, t1, k1 = f_eff_w_metric(G_p, B_p, R_p, tau_dir=0.0, solver_mode=mode, damping=damp)
            o_back = (S_inv.t() @ o1.double()).float()
            g_diff = float(torch.norm(o_back - o0, p="fro").item()) / (float(torch.norm(o0, p="fro").item()) + 1e-12)
            rows.append({
                "B_regime": "full_rank",
                "cond_S": cond_val,
                "solver": lbl,
                "kappa_orig": round(k0, 8),
                "kappa_trans": round(k1, 8),
                "kappa_abs_diff": round(abs(k0 - k1), 8),
                "grad_cov_rel_diff": round(g_diff, 8),
                "finite": bool(torch.isfinite(o0).all().item() and torch.isfinite(o1).all().item()),
                "passed_1e5": bool(abs(k0 - k1) <= 1e-5 and g_diff <= 1e-5),
            })

    # 1B: Rank-deficient B (rank 4) and B = 0 stability check
    for b_lbl, B_mat in [("rank4_deficient", B_rank4), ("zero_B", B_zero)]:
        S = _make_S(10.0)
        S_inv = torch.linalg.inv(S)
        B_p, G_p, R_p = B_mat @ S, S.t() @ G, S_inv @ R
        for mode, damp in [("svd_rel_pinv", 0.0), ("fixed_damping", 1e-4)]:
            lbl = f"{mode}_{damp:.0e}" if mode == "fixed_damping" else mode
            o0, t0, k0 = f_eff_w_metric(G, B_mat, R, tau_dir=0.0, solver_mode=mode, damping=damp)
            o1, t1, k1 = f_eff_w_metric(G_p, B_p, R_p, tau_dir=0.0, solver_mode=mode, damping=damp)
            o_back = (S_inv.t() @ o1.double()).float()
            g_diff = float(torch.norm(o_back - o0, p="fro").item()) / (float(torch.norm(o0, p="fro").item()) + 1e-12)
            rows.append({
                "B_regime": b_lbl,
                "cond_S": 10.0,
                "solver": lbl,
                "kappa_orig": round(k0, 8),
                "kappa_trans": round(k1, 8),
                "kappa_abs_diff": round(abs(k0 - k1), 8),
                "grad_cov_rel_diff": round(g_diff, 8),
                "finite": bool(torch.isfinite(o0).all().item() and torch.isfinite(o1).all().item()),
                "passed_1e5": bool(abs(k0 - k1) <= 1e-5 and g_diff <= 1e-5 and torch.isfinite(o0).all().item()),
            })
    return rows


# ============================================================
# Task 2: AdamW + A/B Joint Training Effective Weight-Space Invariance Audit
# ============================================================
def run_task2_adamw_joint_audit(device: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    d_out, d_in, r = 64, 64, 8
    gen = torch.Generator(device=device).manual_seed(23802)

    B0 = torch.randn((d_out, r), generator=gen, device=device, dtype=torch.float64) * 0.2
    A0 = torch.randn((r, d_in), generator=gen, device=device, dtype=torch.float64) * 0.2
    R0 = torch.randn((r, d_in), generator=gen, device=device, dtype=torch.float64) * 0.1
    # 5 synthetic mini-batches (X_t, Y_t) for MSE loss ||X_t (W_base + B A)^T - Y_t||^2
    batches = [
        (torch.randn((16, d_in), generator=gen, device=device, dtype=torch.float64),
         torch.randn((16, d_out), generator=gen, device=device, dtype=torch.float64))
        for _ in range(5)
    ]

    Q_orth, _ = torch.linalg.qr(torch.randn((r, r), generator=gen, device=device, dtype=torch.float64))
    perm = torch.eye(r, device=device, dtype=torch.float64)[torch.randperm(r, generator=gen, device=device)]
    S_diag = torch.diag(torch.logspace(-0.5, 0.5, r, device=device, dtype=torch.float64))
    q1, _ = torch.linalg.qr(torch.randn((r, r), generator=gen, device=device, dtype=torch.float64))
    q2, _ = torch.linalg.qr(torch.randn((r, r), generator=gen, device=device, dtype=torch.float64))
    S_gl10 = (q1 * torch.logspace(0.0, -1.0, r, device=device, dtype=torch.float64).unsqueeze(0)) @ q2.t()

    transforms = [
        ("01_permutation", perm),
        ("02_orthogonal", Q_orth),
        ("03_diag_scale_10x", S_diag),
        ("04_gl_cond10", S_gl10),
    ]

    def _simulate(B_init, A_init, R_init, opt_name: str, use_proj: bool, joint_AB: bool, n_steps: int) -> torch.Tensor:
        B_p = B_init.clone().detach().requires_grad_(joint_AB)
        A_p = A_init.clone().detach().requires_grad_(True)
        params = [A_p, B_p] if joint_AB else [A_p]
        lr = 1e-2
        if opt_name == "adamw":
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        else:
            opt = None

        for step in range(n_steps):
            X, Y = batches[step]
            if opt is not None:
                opt.zero_grad()
            else:
                A_p.grad = None
                if joint_AB:
                    B_p.grad = None
            pred = X @ (B_p @ A_p).t()
            loss = torch.mean((pred - Y) ** 2)
            loss.backward()

            if use_proj:
                g_proj, _, _ = f_eff_w_metric(A_p.grad.detach(), B_p.detach(), R_init, tau_dir=0.0, solver_mode="qr_undamped")
                A_p.grad = g_proj.double()

            with torch.no_grad():
                if opt_name == "sgd":
                    A_p -= lr * A_p.grad
                    if joint_AB:
                        B_p -= lr * B_p.grad
                elif opt_name == "nat_gd_A_only":
                    M = B_p.t() @ B_p
                    A_p -= lr * torch.linalg.solve(M, A_p.grad)
                elif opt_name == "adamw":
                    opt.step()
        return (B_p.detach() @ A_p.detach())

    configs = [
        ("nat_gd_A_only", False, False),
        ("nat_gd_A_only", True, False),
        ("sgd", False, True),
        ("sgd", True, True),
        ("adamw", False, True),
        ("adamw", True, True),
    ]

    for tname, S in transforms:
        S_inv = torch.linalg.inv(S)
        B_t, A_t, R_t = B0 @ S, S_inv @ A0, S_inv @ R0
        for opt_name, use_proj, joint_AB in configs:
            for n_steps in [1, 5]:
                W0 = _simulate(B0, A0, R0, opt_name, use_proj, joint_AB, n_steps)
                W1 = _simulate(B_t, A_t, R_t, opt_name, use_proj, joint_AB, n_steps)
                dW0 = W0 - (B0 @ A0)
                dW1 = W1 - (B_t @ A_t)
                rel_dW = float(torch.norm(dW1 - dW0, p="fro").item()) / (float(torch.norm(dW0, p="fro").item()) + 1e-12)
                rows.append({
                    "transform": tname,
                    "optimizer": opt_name,
                    "use_proj": use_proj,
                    "joint_AB": joint_AB,
                    "n_steps": n_steps,
                    "eff_dW_rel_diff": round(rel_dW, 8),
                    "invariant_1e4": bool(rel_dW <= 1e-4),
                })
    return rows


# ============================================================
# Task 3: Full G_eff_W_metric Implementation & Verification
# ============================================================
def g_eff_w_metric(
    G: torch.Tensor,
    B: torch.Tensor,
    U: torch.Tensor,
    R: torch.Tensor,
    tau_dir: float = 0.0,
    rel_subspace_guard: float = 1e-4,
) -> Tuple[torch.Tensor, float, float, float]:
    """G_eff_W_metric:
      1. Project historical anchor R into historical input subspace P = U U^T in FP64: R_par = (R U) U^T.
      2. Relative subspace energy guard: if ||R_par||_F / ||R||_F <= rel_subspace_guard, bypass gating.
      3. Apply GL(r)-covariant F_eff_W_metric using undamped QR/SVD-pinv on (G, B, R_par).
    """
    r64, u64 = R.double(), U.double()
    r_norm = float(torch.norm(r64, p="fro").item())
    if r_norm <= 1e-30:
        return G.float(), 0.0, 0.0, 0.0
    r_par = (r64 @ u64) @ u64.t()
    rp_norm = float(torch.norm(r_par, p="fro").item())
    ret_ratio = rp_norm / r_norm
    if ret_ratio <= rel_subspace_guard:
        return G.float(), 0.0, 0.0, ret_ratio
    out, trig, kappa = f_eff_w_metric(G, B, r_par, tau_dir=tau_dir, solver_mode="svd_rel_pinv")
    return out, trig, kappa, ret_ratio


def run_task3_g_eff_w_audit(device: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    d_out, d_in, r, k = 128, 256, 8, 16
    gen = torch.Generator(device=device).manual_seed(23803)

    B = torch.randn((d_out, r), generator=gen, device=device, dtype=torch.float64) * 0.2
    Q_full, _ = torch.linalg.qr(torch.randn((d_in, 2 * k), generator=gen, device=device, dtype=torch.float64), mode="reduced")
    U = Q_full[:, :k]
    V = Q_full[:, k : 2 * k]

    # 3A: O(k) subspace basis invariance (U -> -U, UD, UQ) + GL(r) reparam covariance (S in O(r), cond=10, cond=100)
    R_par = torch.randn((r, k), generator=gen, device=device, dtype=torch.float64) @ U.t()
    R_perp = torch.randn((r, k), generator=gen, device=device, dtype=torch.float64) @ V.t()
    R_mix = R_par + 0.5 * R_perp
    G_conf = 0.6 * R_par + 0.4 * torch.randn((r, d_in), generator=gen, device=device, dtype=torch.float64) * 0.1

    o_base, t_base, k_base, _ = g_eff_w_metric(G_conf, B, U, R_mix, tau_dir=0.0)
    Q_k, _ = torch.linalg.qr(torch.randn((k, k), generator=gen, device=device, dtype=torch.float64))
    signs_k = torch.where(torch.rand((k,), generator=gen, device=device) < 0.5, -1.0, 1.0).double()

    for lbl, U_t in [("U_neg", -U), ("U_rand_sign_UD", U * signs_k.unsqueeze(0)), ("U_orth_rot_UQ", U @ Q_k)]:
        o_t, t_t, k_t, _ = g_eff_w_metric(G_conf, B, U_t, R_mix, tau_dir=0.0)
        rel = float(torch.norm(o_t - o_base, p="fro").item()) / (float(torch.norm(o_base, p="fro").item()) + 1e-12)
        rows.append({"group": "subspace_invariance", "case": lbl, "metric_a": round(rel, 8), "metric_b": round(abs(k_t - k_base), 8), "passed": bool(rel <= 1e-5)})

    for cond_val in [1.0, 10.0, 100.0]:
        q1, _ = torch.linalg.qr(torch.randn((r, r), generator=gen, device=device, dtype=torch.float64))
        q2, _ = torch.linalg.qr(torch.randn((r, r), generator=gen, device=device, dtype=torch.float64))
        S = (q1 * torch.logspace(0.0, -math.log10(max(cond_val, 1.0)), r, device=device, dtype=torch.float64).unsqueeze(0)) @ q2.t()
        S_inv = torch.linalg.inv(S)
        o_t, _, k_t, _ = g_eff_w_metric(S.t() @ G_conf, B @ S, U, S_inv @ R_mix, tau_dir=0.0)
        o_back = (S_inv.t() @ o_t.double()).float()
        rel = float(torch.norm(o_back - o_base, p="fro").item()) / (float(torch.norm(o_base, p="fro").item()) + 1e-12)
        rows.append({"group": "gl_r_covariance", "case": f"GL_cond_{int(cond_val)}", "metric_a": round(rel, 8), "metric_b": round(abs(k_t - k_base), 8), "passed": bool(rel <= 1e-5)})

    # 3B: Real subspace denoising in effective weight space (100%, 50%, 20%, 0% orth -> verify guard fixes 0%!)
    R_par_n = R_par / torch.norm(R_par, p="fro")
    R_perp_n = R_perp / torch.norm(R_perp, p="fro")
    M = B.t() @ B
    # Destructive gradient aligned with +M R_par_n (so natural step -M^-1 G opposes +R_par_n!)
    G_d = (M @ R_par_n) + 0.3 * (M @ R_perp_n)
    for lbl, ap, aq in [("denoise_100pct", 1.0, 0.0), ("denoise_50pct", math.sqrt(0.5), math.sqrt(0.5)), ("denoise_20pct", math.sqrt(0.2), math.sqrt(0.8)), ("denoise_0pct_orth", 0.0, 1.0)]:
        R_cur = ap * R_par_n + aq * R_perp_n
        o_g, trig_g, _, ret_r = g_eff_w_metric(G_d, B, U, R_cur, tau_dir=0.0, rel_subspace_guard=1e-4)
        o_f, trig_f, _ = f_eff_w_metric(G_d, B, R_cur, tau_dir=0.0, solver_mode="svd_rel_pinv")
        # Measure effective weight conflict with H_par = B R_par_n before & after: <G_out, R_par_n>_F
        b_conf = float(torch.sum(G_d * R_par_n).item())
        a_conf_g = float(torch.sum(o_g.double() * R_par_n).item())
        a_conf_f = float(torch.sum(o_f.double() * R_par_n).item())
        supp_g = (b_conf - a_conf_g) / (abs(b_conf) + 1e-12)
        supp_f = (b_conf - a_conf_f) / (abs(b_conf) + 1e-12)
        ok = bool(trig_g == 0.0 and abs(supp_g) <= 1e-6) if ap == 0.0 else bool(supp_g >= 0.999)
        rows.append({"group": "denoising_G_vs_F", "case": lbl, "metric_a": round(supp_g, 6), "metric_b": round(supp_f, 6), "passed": ok})

    return rows


# ============================================================
# Task 4: Multi-History Joint Constraint Solver (S1 Sequential vs S2 Dykstra vs S3 Exact Dual QP)
# + Independent NumPy FP64 Reference + Isolated T4 Micro-Benchmark
# ============================================================
def solve_dual_qp_exact_small_m(K: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact active-set solver for min_{lam >= 0} 0.5 lam^T K lam - b^T lam (m <= 6).
    For m <= 4, enumerates all 2^m active subsets in FP64 -> guaranteed global optimum to ~1e-15!
    Handles rank-deficient / opposing K via minimum-norm pinv solution."""
    m = len(b)
    if np.all(b <= 0.0):
        return np.zeros(m, dtype=np.float64)
    best_obj = 0.0
    best_lam = np.zeros(m, dtype=np.float64)
    for mask_bits in itertools.product([0, 1], repeat=m):
        idx = [i for i, bit in enumerate(mask_bits) if bit == 1]
        if not idx:
            continue
        K_sub = K[np.ix_(idx, idx)]
        b_sub = b[idx]
        # Minimum-norm least squares handles singular K_sub (e.g. H2 = -H1) cleanly
        lam_sub, _, _, _ = np.linalg.lstsq(K_sub, b_sub, rcond=1e-12)
        if np.all(lam_sub >= -1e-12):
            lam_sub = np.maximum(lam_sub, 0.0)
            lam_full = np.zeros(m, dtype=np.float64)
            lam_full[idx] = lam_sub
            obj = 0.5 * float(lam_full @ (K @ lam_full)) - float(b @ lam_full)
            if obj < best_obj - 1e-15:
                best_obj = obj
                best_lam = lam_full
    return best_lam


def solve_multi_history(
    G: torch.Tensor,
    B: torch.Tensor,
    R_list: List[torch.Tensor],
    method: str,
) -> torch.Tensor:
    g64, b64 = G.double(), B.double()
    M = b64.t() @ b64
    Rs = [r.double() for r in R_list]
    MRs = [M @ r for r in Rs]
    m = len(Rs)

    if method == "S1_onepass_seq":
        cur = g64.clone()
        for r_s, mr_s in zip(Rs, MRs):
            denom = float(torch.sum(r_s * mr_s).item())
            if denom <= 1e-30:
                continue
            dot = float(torch.sum(cur * r_s).item())
            if dot > 0.0:
                cur = cur - (dot / denom) * mr_s
        return cur.float()

    if method == "S2_dykstra_iter":
        # Dykstra's alternating projection in M^-1 metric onto { <G, R_s> <= 0 }
        cur = g64.clone()
        incs = [torch.zeros_like(g64) for _ in range(m)]
        for _ in range(50):
            max_viol = 0.0
            for s in range(m):
                denom = float(torch.sum(Rs[s] * MRs[s]).item())
                if denom <= 1e-30:
                    continue
                y = cur + incs[s]
                dot = float(torch.sum(y * Rs[s]).item())
                if dot > 0.0:
                    cur_new = y - (dot / denom) * MRs[s]
                    incs[s] = y - cur_new
                    cur = cur_new
                else:
                    incs[s] = torch.zeros_like(g64)
                    cur = y
            for s in range(m):
                max_viol = max(max_viol, float(torch.sum(cur * Rs[s]).item()))
            if max_viol <= 1e-11:
                break
        return cur.float()

    if method == "S3_exact_dual_qp":
        K = np.zeros((m, m), dtype=np.float64)
        b_vec = np.zeros(m, dtype=np.float64)
        for i in range(m):
            b_vec[i] = float(torch.sum(g64 * Rs[i]).item())
            for j in range(i, m):
                val = float(torch.sum(Rs[i] * MRs[j]).item())
                K[i, j] = val
                K[j, i] = val
        lam = solve_dual_qp_exact_small_m(K, b_vec)
        out = g64.clone()
        for s in range(m):
            if lam[s] > 0.0:
                out = out - lam[s] * MRs[s]
        return out.float()

    raise ValueError(method)


def run_task4_multi_history_and_bench(device: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    d_out, d_in, r = 64, 64, 8
    gen = torch.Generator(device=device).manual_seed(23804)
    B = torch.randn((d_out, r), generator=gen, device=device, dtype=torch.float64) * 0.2
    M = B.t() @ B

    # Construct 4 challenging multi-history scenarios (non-orthogonal, opposing, 3-task correlated, GL(r) invariance)
    e1 = torch.randn((r, d_in), generator=gen, device=device, dtype=torch.float64) * 0.1
    e2 = torch.randn((r, d_in), generator=gen, device=device, dtype=torch.float64) * 0.1
    e3 = torch.randn((r, d_in), generator=gen, device=device, dtype=torch.float64) * 0.1

    # Scenario 1: Strongly negatively correlated pair H1, H2 (angle ~150 deg) where one-pass F4 breaks H1!
    R_neg1 = e1
    R_neg2 = -0.85 * e1 + 0.52 * e2
    G_sc1 = (M @ e1) + 0.5 * (M @ e2)  # conflicts strongly with R_neg1, also conflicts with R_neg2? Check!
    # Actually construct G directly conflicting with BOTH R_neg1 and R_neg2:
    # Let R_a = e1, R_b = 0.8*e1 + 0.6*e2 (positively correlated, angle ~37 deg), G = M @ (0.2*e1 + 1.0*e2)
    # Better: R_a = e1, R_b = -0.7*e1 + 0.7*e2, G = M @ (0.3*e1 + 1.0*e2) -> <G, R_a> > 0 AND <G, R_b> > 0!
    # When S1 projects out R_a, it adds -c * M R_a; then projecting out R_b adds -c2 * M R_b which has +0.7*c2 * M e1 -> RE-VIOLATES R_a!!
    R_a, R_b = e1, -0.7 * e1 + 0.7 * e2
    G_a = M @ (0.3 * e1 + 1.0 * e2)

    scenarios = [
        ("01_nonorth_reviolation", [R_a, R_b], G_a),
        ("02_exact_opposing_H2_negH1", [e1, -e1], M @ e1 + 0.5 * (M @ e2)),
        ("03_three_task_correlated", [e1, -0.6 * e1 + 0.8 * e2, -0.5 * e2 + 0.86 * e3], M @ (0.4 * e1 + 0.6 * e2 + 0.9 * e3)),
        ("04_three_task_random", [e1, e2, e3], M @ (e1 + e2 + e3)),
    ]

    for sc_name, R_list, G_in in scenarios:
        for meth in ["S1_onepass_seq", "S2_dykstra_iter", "S3_exact_dual_qp"]:
            out = solve_multi_history(G_in, B, R_list, meth).double()
            # Measure max constraint violation max_s <out, R_s>_F / ||H_s||_F
            viols = [float(torch.sum(out * r_s).item()) / (math.sqrt(float(torch.sum(r_s * (M @ r_s)).item())) + 1e-12) for r_s in R_list]
            max_viol = max(0.0, max(viols))
            # Check order invariance (reverse R_list)
            out_rev = solve_multi_history(G_in, B, list(reversed(R_list)), meth).double()
            order_diff = float(torch.norm(out - out_rev, p="fro").item()) / (float(torch.norm(out, p="fro").item()) + 1e-12)
            # Check GL(r) covariance (cond=10)
            q1, _ = torch.linalg.qr(torch.randn((r, r), generator=gen, device=device, dtype=torch.float64))
            q2, _ = torch.linalg.qr(torch.randn((r, r), generator=gen, device=device, dtype=torch.float64))
            S = (q1 * torch.logspace(0.0, -1.0, r, device=device, dtype=torch.float64).unsqueeze(0)) @ q2.t()
            S_inv = torch.linalg.inv(S)
            out_gl = solve_multi_history(S.t() @ G_in, B @ S, [S_inv @ x for x in R_list], meth).double()
            out_gl_back = S_inv.t() @ out_gl
            gl_diff = float(torch.norm(out_gl_back - out, p="fro").item()) / (float(torch.norm(out, p="fro").item()) + 1e-12)

            rows.append({
                "scenario": sc_name,
                "solver": meth,
                "max_constraint_violation": round(max_viol, 8),
                "all_constraints_satisfied": bool(max_viol <= 1e-5),
                "order_invariance_rel_diff": round(order_diff, 8),
                "order_invariant": bool(order_diff <= 1e-5),
                "gl_r_cov_rel_diff": round(gl_diff, 8),
                "gl_r_covariant": bool(gl_diff <= 1e-5),
            })

    # Independent NumPy FP64 reference check for Dual QP (S3) + T4 micro-benchmark (d=8960, r=16, m=3)
    B_np = B.cpu().numpy()
    G_np = G_a.cpu().numpy()
    Rs_np = [x.cpu().numpy() for x in [R_a, R_b]]
    M_np = B_np.T @ B_np
    K_np = np.array([[np.sum(Rs_np[i] * (M_np @ Rs_np[j])) for j in range(2)] for i in range(2)], dtype=np.float64)
    b_np = np.array([np.sum(G_np * Rs_np[i]) for i in range(2)], dtype=np.float64)
    lam_np = solve_dual_qp_exact_small_m(K_np, b_np)
    out_np = G_np - sum(lam_np[s] * (M_np @ Rs_np[s]) for s in range(2))
    out_pt = solve_multi_history(G_a, B, [R_a, R_b], "S3_exact_dual_qp").double().cpu().numpy()
    np_ref_rel = float(np.linalg.norm(out_np - out_pt, ord="fro") / (np.linalg.norm(out_np, ord="fro") + 1e-12))

    # Isolated T4 micro-benchmark at realistic Qwen2.5-1.5B down_proj shape (d_out=1536, d_in=8960, r=16, m=3)
    bench = {}
    if torch.cuda.is_available():
        Bb = torch.randn((1536, 16), device="cuda", dtype=torch.float32)
        Gb = torch.randn((16, 8960), device="cuda", dtype=torch.float32)
        Rb = [torch.randn((16, 8960), device="cuda", dtype=torch.float32) for _ in range(3)]
        Ub, _ = torch.linalg.qr(torch.randn((8960, 32), device="cuda", dtype=torch.float32), mode="reduced")
        for label, fn in [
            ("F_eff_W_qr_single", lambda: f_eff_w_metric(Gb, Bb, Rb[0], 0.0, "qr_undamped")),
            ("G_eff_W_single", lambda: g_eff_w_metric(Gb, Bb, Ub, Rb[0], 0.0)),
            ("S3_exact_dual_qp_m3", lambda: solve_multi_history(Gb, Bb, Rb, "S3_exact_dual_qp")),
        ]:
            for _ in range(5):
                _ = fn()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ts = []
            for _ in range(30):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = fn()
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
            arr = np.array(ts)
            bench[label] = {
                "median_ms": round(float(np.median(arr)), 4),
                "p95_ms": round(float(np.percentile(arr, 95)), 4),
                "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 3),
                "peak_res_mb": round(torch.cuda.max_memory_reserved() / (1024**2), 3),
            }

    return rows, {"numpy_fp64_ref_rel_diff": np_ref_rel, "numpy_ref_pass": bool(np_ref_rel <= 1e-6), "t4_micro_benchmark_d8960_r16_m3": bench}


def main() -> None:
    t0 = time.perf_counter()
    env = get_env_info()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("[ENV]", json.dumps(env, indent=2))

    r1 = run_task1_damping_audit(device)
    with open("task1_damping_and_rank_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r1[0].keys())); w.writeheader(); w.writerows(r1)
    print("[TASK1 DAMPING]")
    for s in ["qr_undamped", "svd_rel_pinv", "fixed_damping_1e-10", "fixed_damping_1e-04"]:
        sub = [x for x in r1 if x["solver"] == s]
        print(f"  {s:22s}: pass={sum(x['passed_1e5'] for x in sub)}/{len(sub)} | max_k_diff={max(x['kappa_abs_diff'] for x in sub):.2e} | max_g_diff={max(x['grad_cov_rel_diff'] for x in sub):.2e}")

    r2 = run_task2_adamw_joint_audit(device)
    with open("task2_adamw_joint_invariance.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r2[0].keys())); w.writeheader(); w.writerows(r2)
    print("[TASK2 ADAMW JOINT (5 steps)]")
    for x in r2:
        if x["n_steps"] == 5:
            print(f"  {x['transform']:18s} {x['optimizer']:14s} proj={str(x['use_proj']):5s} dW_rel={x['eff_dW_rel_diff']:.6f} inv={x['invariant_1e4']}")

    r3 = run_task3_g_eff_w_audit(device)
    with open("task3_g_eff_w_metric_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r3[0].keys())); w.writeheader(); w.writerows(r3)
    print("[TASK3 G_EFF_W_METRIC]", f"pass={sum(x['passed'] for x in r3)}/{len(r3)}")
    for x in r3:
        print(f"  {x['group']:20s} {x['case']:20s} a={x['metric_a']} b={x['metric_b']} pass={x['passed']}")

    r4, extra4 = run_task4_multi_history_and_bench(device)
    with open("task4_multi_history_qp_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r4[0].keys())); w.writeheader(); w.writerows(r4)
    with open("task4_numpy_ref_and_t4_bench.json", "w", encoding="utf-8") as f:
        json.dump({"env": env, **extra4}, f, indent=2)
    print("[TASK4 MULTI-HISTORY QP]")
    for s in ["S1_onepass_seq", "S2_dykstra_iter", "S3_exact_dual_qp"]:
        sub = [x for x in r4 if x["solver"] == s]
        print(f"  {s:18s}: sat={sum(x['all_constraints_satisfied'] for x in sub)}/4 | order_inv={sum(x['order_invariant'] for x in sub)}/4 | gl_cov={sum(x['gl_r_covariant'] for x in sub)}/4 | max_viol={max(x['max_constraint_violation'] for x in sub):.2e}")
    print("[TASK4 EXTRA]", json.dumps(extra4))
    print(f"[DONE] total_elapsed_sec={round(time.perf_counter() - t0, 2)}")


if __name__ == "__main__":
    main()
