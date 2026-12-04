"""Phase 2.3.7: LoRA Reparameterization Invariance, G Denoising, Scale/Threshold & Multi-Task Audit.

- Strictly read-only on main, train_loop4.py, paper, historical results, and Phase 2.3.1-2.3.6 files.
- 0 formal Phase 2.3 (36-run) GPU experiments executed; 0 M1-M5 full LLM runs executed.
- Implements:
  Task 1: LoRA GL(r) reparameterization invariance audit (B'=BS, A'=S^-1 A, grad_A'=S^T grad_A,
          delta_A'=S^-1 delta_A) across 7 transform families (I, O(r), 90/180 rot, perm, diag scale,
          non-orth cond=10, cond=100) for D, F_row, G_row, plus invariant proposals F_matrix_fro
          and F_eff_W_metric.
  Task 2: Real subspace denoising audit (R_delta = R_par + R_perp, 8 regimes from 100% to 0% subspace,
          noisy, multi-task) comparing F vs G at explicit tau_dir=0.0, plus SVD precision comparison
          (FP32 SVD, FP64 SVD, FP32->FP64 SVD, FP32 SVD+QR).
  Task 3: Explicit threshold sensitivity (tau_dir in {-0.15, -0.05, 0.0, 0.05}), 90-degree boundary
          (< vs <=), reference scale (1e-12..1e3), and gradient scale (1e-12..1e3, FP32 & FP16),
          comparing raw eps=1e-8 clamp vs scale-safe normalization.
  Task 4: Multi-task anchor aggregation (F1..F5) across 7 required conflict/cancellation scenarios.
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
# Core Projectors (Explicit tau_dir, NO silent defaults)
# ============================================================
def proj_D_agso(G: torch.Tensor, U: torch.Tensor, tau: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g, u = G.float(), U.float()
    c = g @ u
    rn = torch.norm(g, dim=1, keepdim=True).clamp(min=1e-8)
    ucos = -c / rn
    mask = (ucos < tau).float()
    return g - (c * mask) @ u.t(), mask, ucos


def proj_F_row(G: torch.Tensor, R_delta: torch.Tensor, tau_dir: float, scale_safe: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g, r = G.float(), R_delta.float()
    if scale_safe:
        # Scale-invariant normalization in FP64 (zero-vector guarded only at exact 0 / subnormal 1e-30)
        g64, r64 = G.double(), R_delta.double()
        rn = torch.norm(r64, dim=1, keepdim=True)
        gn = torch.norm(g64, dim=1, keepdim=True)
        valid = ((rn > 1e-30) & (gn > 1e-30)).double()
        r_hat = torch.where(rn > 1e-30, r64 / rn.clamp(min=1e-30), torch.zeros_like(r64))
        g_hat = torch.where(gn > 1e-30, g64 / gn.clamp(min=1e-30), torch.zeros_like(g64))
        kappa = (-torch.sum(g_hat * r_hat, dim=1, keepdim=True)) * valid
        mask = ((kappa < tau_dir) & (valid > 0.5)).double()
        dot = torch.sum(g64 * r_hat, dim=1, keepdim=True)
        out = g64 - (mask * dot) * r_hat
        return out.float(), mask.float(), kappa.float()
    eps = 1e-8
    rn = torch.norm(r, dim=1, keepdim=True)
    valid = (rn > eps).float()
    r_hat = r / rn.clamp(min=eps)
    gn = torch.norm(g, dim=1, keepdim=True).clamp(min=eps)
    dot = torch.sum(g * r_hat, dim=1, keepdim=True)
    kappa = (-dot / gn) * valid
    mask = ((kappa < tau_dir) & (valid > 0.5)).float()
    return g - (mask * dot) * r_hat, mask, kappa


def proj_G_row(G: torch.Tensor, U: torch.Tensor, R_delta: torch.Tensor, tau_dir: float, scale_safe: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if scale_safe:
        r64, u64 = R_delta.double(), U.double()
        r_par = (r64 @ u64) @ u64.t()
        return proj_F_row(G, r_par, tau_dir=tau_dir, scale_safe=True)
    r_par = (R_delta.float() @ U.float()) @ U.float().t()
    return proj_F_row(G, r_par, tau_dir=tau_dir, scale_safe=False)


def proj_F_matrix_fro(G: torch.Tensor, R_delta: torch.Tensor, tau_dir: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Proposal B: Whole-matrix Frobenius inner product < -G, R_delta >_F.
    Note: Numerator < -G, R_delta >_F is EXACTLY GL(r)-invariant because
    tr(-(S^T G)^T (S^-1 R)) = tr(-G^T S S^-1 R) = tr(-G^T R)!
    Under O(r), both numerator & denominator (and projection) are EXACTLY O(r)-invariant!"""
    g64, r64 = G.double(), R_delta.double()
    gn = torch.norm(g64, p="fro")
    rn = torch.norm(r64, p="fro")
    if float(rn.item()) <= 1e-30 or float(gn.item()) <= 1e-30:
        z = torch.zeros((1, 1), device=G.device, dtype=torch.float32)
        return G.float(), z, z
    r_hat = r64 / rn
    dot = torch.sum(g64 * r_hat)
    kappa = -dot / gn
    mask = torch.tensor([[1.0 if float(kappa.item()) < tau_dir else 0.0]], device=G.device, dtype=torch.float32)
    out = g64 - (float(mask.item()) * dot) * r_hat
    return out.float(), mask, kappa.float().view(1, 1)


def proj_F_eff_W_metric(G: torch.Tensor, B: torch.Tensor, R_delta: torch.Tensor, tau_dir: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Proposal C/D: Effective Weight-Space Metric Projection (EXACTLY GL(r)-INVARIANT!).
    Effective weight space:
      Delta W_old = B R_delta
      Riemannian / natural-gradient effective update direction for A (fixing B):
        dW_nat = -B (B^T B + reg I)^-1 G_A   (invariant under B'=BS, G_A'=S^T G_A!)
    Inner product in effective weight space (computed in O(r^2 d) without materializing d_out x d_in):
      < dW_nat, Delta W_old >_F = tr( (-G_A^T (B^T B)^-1 B^T) (B R_delta) ) = -tr( G_A^T R_delta )!
      ||Delta W_old||_F^2 = tr( R_delta^T (B^T B) R_delta )  (GL(r)-invariant!)
      ||dW_nat||_F^2 = tr( G_A^T (B^T B)^-1 G_A )           (GL(r)-invariant!)
    When conflicting (kappa < tau_dir), remove the effective-weight conflict along B R_delta:
      G_A_out = G_A - ( <G_A, R_delta>_F / ||B R_delta||_F^2 ) * (B^T B) R_delta
    Check GL(r) equivariance:
      (B'^T B') R_delta' = (S^T B^T B S)(S^-1 R_delta) = S^T (B^T B R_delta) -> EXACTLY covariant with G_A' = S^T G_A!
    """
    g64, b64, r64 = G.double(), B.double(), R_delta.double()
    M = b64.t() @ b64  # (r, r) SPD metric
    M_reg = M + 1e-10 * torch.eye(M.shape[0], device=M.device, dtype=torch.float64)
    M_inv_g = torch.linalg.solve(M_reg, g64)  # (B^T B)^-1 G_A
    Mr = M @ r64  # (B^T B) R_delta

    dw_norm_sq = torch.sum(r64 * Mr)
    nat_norm_sq = torch.sum(g64 * M_inv_g)
    if float(dw_norm_sq.item()) <= 1e-30 or float(nat_norm_sq.item()) <= 1e-30:
        z = torch.zeros((1, 1), device=G.device, dtype=torch.float32)
        return G.float(), z, z
    dot = torch.sum(g64 * r64)  # = <B (B^T B)^-1 G_A, B R_delta>_F
    kappa = -dot / torch.sqrt(dw_norm_sq * nat_norm_sq)
    triggered = 1.0 if float(kappa.item()) < tau_dir else 0.0
    out = g64 - triggered * (dot / dw_norm_sq) * Mr
    return out.float(), torch.tensor([[triggered]], device=G.device), kappa.float().view(1, 1)


# ============================================================
# Task 1: LoRA GL(r) Reparameterization Invariance Audit
# ============================================================
def run_task1_lora_reparam(device: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    d_out, d_in, r, k = 128, 128, 8, 16
    lr = 1e-2
    tau_dir = 0.0
    tol = 1e-4

    gen = torch.Generator(device=device).manual_seed(23701)
    B = torch.randn((d_out, r), generator=gen, device=device, dtype=torch.float64) * 0.2
    A = torch.randn((r, d_in), generator=gen, device=device, dtype=torch.float64) * 0.2
    U, _ = torch.linalg.qr(torch.randn((d_in, k), generator=gen, device=device, dtype=torch.float64), mode="reduced")
    R_delta = torch.randn((r, d_in), generator=gen, device=device, dtype=torch.float64) * 0.1
    # Gradient with mild conflict component so gating is active
    G_A = 0.5 * torch.randn((r, d_in), generator=gen, device=device, dtype=torch.float64) * 0.1 + 0.5 * R_delta
    W_base = B @ A

    # Build 7 S in GL(r) transform families
    Q_orth, _ = torch.linalg.qr(torch.randn((r, r), generator=gen, device=device, dtype=torch.float64))
    # 90 / 180 block rotation
    S_rot90 = torch.zeros((r, r), device=device, dtype=torch.float64)
    for j in range(0, r, 2):
        ang = math.pi / 2 if (j // 2) % 2 == 0 else math.pi
        S_rot90[j, j] = math.cos(ang)
        S_rot90[j, j + 1] = -math.sin(ang)
        S_rot90[j + 1, j] = math.sin(ang)
        S_rot90[j + 1, j + 1] = math.cos(ang)
    perm_idx = torch.randperm(r, generator=gen, device=device)
    S_perm = torch.eye(r, device=device, dtype=torch.float64)[perm_idx]
    S_diag = torch.diag(torch.logspace(-1.0, 1.0, r, device=device, dtype=torch.float64))

    def _make_gl(cond_val: float) -> torch.Tensor:
        q1, _ = torch.linalg.qr(torch.randn((r, r), generator=gen, device=device, dtype=torch.float64))
        q2, _ = torch.linalg.qr(torch.randn((r, r), generator=gen, device=device, dtype=torch.float64))
        sv = torch.logspace(0.0, -math.log10(cond_val), r, device=device, dtype=torch.float64)
        return (q1 * sv.unsqueeze(0)) @ q2.t()

    transforms = [
        ("01_identity", torch.eye(r, device=device, dtype=torch.float64)),
        ("02_random_orthogonal", Q_orth),
        ("03_rot_90_180", S_rot90),
        ("04_permutation", S_perm),
        ("05_diag_scaling_100x", S_diag),
        ("06_nonorth_cond10", _make_gl(10.0)),
        ("07_nonorth_cond100", _make_gl(100.0)),
    ]

    methods = ["D_orig_agso", "F_rowwise", "G_rowwise", "F_matrix_fro", "F_eff_W_metric"]

    for tname, S in transforms:
        S_inv = torch.linalg.inv(S)
        B_p = B @ S
        A_p = S_inv @ A
        e_W = float(torch.norm(B_p @ A_p - W_base, p="fro").item()) / (float(torch.norm(W_base, p="fro").item()) + 1e-12)
        # Exact chain-rule transforms:
        # A = S A' => grad_{A'} L = S^T grad_A L; Delta A' = S^-1 Delta A
        G_p = S.t() @ G_A
        R_p = S_inv @ R_delta

        for mname in methods:
            def _call(g_in, b_in, r_in):
                if mname == "D_orig_agso":
                    return proj_D_agso(g_in, U, tau=-0.15)
                if mname == "F_rowwise":
                    return proj_F_row(g_in, r_in, tau_dir=tau_dir, scale_safe=True)
                if mname == "G_rowwise":
                    return proj_G_row(g_in, U, r_in, tau_dir=tau_dir, scale_safe=True)
                if mname == "F_matrix_fro":
                    return proj_F_matrix_fro(g_in, r_in, tau_dir=tau_dir)
                return proj_F_eff_W_metric(g_in, b_in, r_in, tau_dir=tau_dir)

            g_out_0, m0, sc0 = _call(G_A, B, R_delta)
            g_out_1, m1, sc1 = _call(G_p, B_p, R_p)

            # Map transformed gradient back to original covariant coordinates: G_back = S^{-T} G'_out
            g_back = (S_inv.t() @ g_out_1.double()).float()
            grad_rel_diff = float(torch.norm(g_back - g_out_0, p="fro").item()) / (float(torch.norm(g_out_0, p="fro").item()) + 1e-12)

            # Effective weight update under single GD step (SGD step: dW_0 = -lr B g_out_0; dW_1 = -lr B' g_out_1)
            # Also check Riemannian/natural step dW_nat = -lr B (B^T B)^-1 g_out
            dW_0_sgd = -lr * (B @ g_out_0.double())
            dW_1_sgd = -lr * (B_p @ g_out_1.double())
            eff_W_sgd_rel = float(torch.norm(dW_1_sgd - dW_0_sgd, p="fro").item()) / (float(torch.norm(dW_0_sgd, p="fro").item()) + 1e-12)

            M0 = B.t() @ B + 1e-10 * torch.eye(r, device=device, dtype=torch.float64)
            M1 = B_p.t() @ B_p + 1e-10 * torch.eye(r, device=device, dtype=torch.float64)
            dW_0_nat = -lr * (B @ torch.linalg.solve(M0, g_out_0.double()))
            dW_1_nat = -lr * (B_p @ torch.linalg.solve(M1, g_out_1.double()))
            eff_W_nat_rel = float(torch.norm(dW_1_nat - dW_0_nat, p="fro").item()) / (float(torch.norm(dW_0_nat, p="fro").item()) + 1e-12)

            score_max_diff = float(torch.max(torch.abs(sc0 - sc1)).item()) if sc0.shape == sc1.shape else -1.0
            mask_mean_diff = float(torch.mean(torch.abs(m0 - m1)).item()) if m0.shape == m1.shape else -1.0

            rows.append({
                "transform": tname,
                "cond_S": round(float(torch.linalg.cond(S).item()), 3),
                "e_W_reparam": e_W,
                "method": mname,
                "score_max_diff": round(score_max_diff, 6),
                "mask_mean_diff": round(mask_mean_diff, 6),
                "grad_back_rel_diff": round(grad_rel_diff, 8),
                "eff_W_sgd_rel_diff": round(eff_W_sgd_rel, 8),
                "eff_W_nat_rel_diff": round(eff_W_nat_rel, 8),
                "grad_covariant_pass": bool(grad_rel_diff <= tol),
                "eff_W_sgd_pass": bool(eff_W_sgd_rel <= tol),
                "eff_W_nat_pass": bool(eff_W_nat_rel <= tol),
            })
    return rows


# ============================================================
# Task 2: Real Subspace Denoising Audit (F vs G) + SVD Precision
# ============================================================
def run_task2_denoising_and_precision(device: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    denoise_rows: List[Dict[str, Any]] = []
    d, k, r = 1536, 16, 16
    gen = torch.Generator(device=device).manual_seed(23702)

    Q_full, _ = torch.linalg.qr(torch.randn((d, 2 * k), generator=gen, device=device, dtype=torch.float64), mode="reduced")
    U = Q_full[:, :k].float()
    V = Q_full[:, k : 2 * k].float()

    # True signal R_par strictly in U, orthogonal noise R_perp strictly in V (R_par R_perp^T == 0!)
    R_par_unit = torch.randn((r, k), generator=gen, device=device, dtype=torch.float32) @ U.t()
    R_par_unit = R_par_unit / torch.norm(R_par_unit, dim=1, keepdim=True)
    R_perp_unit = torch.randn((r, k), generator=gen, device=device, dtype=torch.float32) @ V.t()
    R_perp_unit = R_perp_unit / torch.norm(R_perp_unit, dim=1, keepdim=True)
    orth_check = float(torch.norm(R_par_unit @ R_perp_unit.t(), p="fro").item())

    # True task-conflict gradient (antiparallel to R_par_unit) and constructive gradient (aligned with R_par_unit)
    # Plus small orthogonal component
    G_destruct = R_par_unit + 0.3 * R_perp_unit  # -G opposes +R_par_unit
    G_construct = -R_par_unit + 0.3 * R_perp_unit  # -G aligns with +R_par_unit

    regimes = [
        ("01_subspace_100pct", 1.0, 0.0),
        ("02_subspace_95pct", math.sqrt(0.95), math.sqrt(0.05)),
        ("03_subspace_80pct", math.sqrt(0.80), math.sqrt(0.20)),
        ("04_subspace_50pct", math.sqrt(0.50), math.sqrt(0.50)),
        ("05_subspace_20pct", math.sqrt(0.20), math.sqrt(0.80)),
        ("06_subspace_0pct_orth", 0.0, 1.0),
        ("07_noisy_high_scale", 1.0, 3.0),
        ("08_multi_task_sum", 0.7, 0.7),
    ]

    for reg_name, a_par, a_perp in regimes:
        if reg_name == "08_multi_task_sum":
            # Two historical tasks: task1 in U, task2 partially in V
            R_delta = a_par * R_par_unit + a_perp * R_perp_unit
        else:
            R_delta = a_par * R_par_unit + a_perp * R_perp_unit

        R_proj = (R_delta @ U) @ U.t()
        rn_raw = torch.norm(R_delta, dim=1)
        rn_proj = torch.norm(R_proj, dim=1)
        retained_norm_ratio = float(torch.mean(rn_proj / rn_raw.clamp(min=1e-12)).item())
        cos_anchor = torch.sum(R_delta * R_proj, dim=1) / (rn_raw * rn_proj.clamp(min=1e-12)).clamp(min=1e-12)
        anchor_angle_deg = float(torch.mean(torch.acos(cos_anchor.clamp(-1.0, 1.0))).item() * 180.0 / math.pi) if retained_norm_ratio > 1e-6 else 90.0

        for mname, fn in [("F_raw_delta", lambda g: proj_F_row(g, R_delta, tau_dir=0.0, scale_safe=True)),
                          ("G_subspace_proj", lambda g: proj_G_row(g, U, R_delta, tau_dir=0.0, scale_safe=True))]:
            gd_out, md, _ = fn(G_destruct)
            gc_out, mc, _ = fn(G_construct)

            # Destructive suppression: how much of the conflicting +R_par component was removed?
            # Before: <G_destruct, R_par_unit> = 1.0 per row; After: <gd_out, R_par_unit>
            before_d = float(torch.mean(torch.sum(G_destruct * R_par_unit, dim=1)).item())
            after_d = float(torch.mean(torch.sum(gd_out * R_par_unit, dim=1)).item())
            destr_suppression = (before_d - after_d) / (abs(before_d) + 1e-12)

            # Constructive retention: how much of -R_par component in G_construct was preserved?
            before_c = float(torch.mean(torch.sum(G_construct * (-R_par_unit), dim=1)).item())
            after_c = float(torch.mean(torch.sum(gc_out * (-R_par_unit), dim=1)).item())
            constr_retention = after_c / (abs(before_c) + 1e-12)

            # Collateral damage on orthogonal component R_perp_unit during destructive projection!
            perp_before = float(torch.mean(torch.abs(torch.sum(G_destruct * R_perp_unit, dim=1))).item())
            perp_after = float(torch.mean(torch.abs(torch.sum(gd_out * R_perp_unit, dim=1))).item())
            perp_collateral_err = abs(perp_before - perp_after) / (perp_before + 1e-12)

            removed_e = float(torch.sum((G_destruct - gd_out) ** 2).item()) / (float(torch.sum(G_destruct ** 2).item()) + 1e-12)

            denoise_rows.append({
                "regime": reg_name,
                "orth_check_frob": round(orth_check, 8),
                "anchor_retained_norm_ratio": round(retained_norm_ratio, 6),
                "anchor_proj_angle_deg": round(anchor_angle_deg, 3),
                "method": mname,
                "destr_gate_rate": round(float(md.mean().item()), 6),
                "constr_gate_rate": round(float(mc.mean().item()), 6),
                "destr_signal_suppression": round(destr_suppression, 6),
                "constr_signal_retention": round(constr_retention, 6),
                "orth_perp_collateral_err": round(perp_collateral_err, 6),
                "removed_grad_energy_ratio": round(removed_e, 6),
            })

    # Part 2B: SVD Precision Comparison for G (FP32 SVD, FP64 SVD, FP32->FP64 SVD, FP32 SVD+QR)
    prec_rows: List[Dict[str, Any]] = []
    d_p, k_p = 1536, 32
    for cond_val in [1.0, 1e2, 1e4, 1e5]:
        q1, _ = torch.linalg.qr(torch.randn((d_p, k_p), generator=gen, device=device, dtype=torch.float64), mode="reduced")
        q2, _ = torch.linalg.qr(torch.randn((k_p, k_p), generator=gen, device=device, dtype=torch.float64), mode="reduced")
        sv = torch.logspace(0.0, -math.log10(max(cond_val, 1.0)), k_p, device=device, dtype=torch.float64)
        M64 = (q1 * sv.unsqueeze(0)) @ q2.t()
        M32 = M64.float()
        R_d = torch.randn((16, d_p), generator=gen, device=device, dtype=torch.float32)
        G_t = 0.5 * torch.randn((16, d_p), generator=gen, device=device, dtype=torch.float32) + 0.5 * R_d

        # Reference FP64 SVD
        u_ref, _, _ = torch.linalg.svd(M64, full_matrices=False)
        U_ref = u_ref[:, :16]
        P_ref_R = (R_d.double() @ U_ref) @ U_ref.t()
        g_ref, m_ref, _ = proj_G_row(G_t, U_ref.float(), R_d, tau_dir=0.0, scale_safe=True)

        def _eval_prec(label: str, fn):
            _ = fn()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            U_c = None
            for _ in range(5):
                U_c = fn()
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / 5.0
            pa = round(torch.cuda.max_memory_allocated() / (1024**2), 3)
            pr = round(torch.cuda.max_memory_reserved() / (1024**2), 3)

            # Subspace projection error ||U_c U_c^T - U_ref U_ref^T||_F
            A, B = U_c.double(), U_ref.double()
            g1, g2, c12 = A.t() @ A, B.t() @ B, A.t() @ B
            p_err = math.sqrt(max(0.0, float(torch.sum(g1*g1) + torch.sum(g2*g2) - 2*torch.sum(c12*c12))))
            R_c = (R_d.double() @ A) @ A.t()
            anc_err = float(torch.norm(R_c - P_ref_R, p="fro").item()) / (float(torch.norm(P_ref_R, p="fro").item()) + 1e-12)
            g_c, m_c, _ = proj_G_row(G_t, U_c.float(), R_d, tau_dir=0.0, scale_safe=True)
            g_err = float(torch.norm(g_c - g_ref, p="fro").item()) / (float(torch.norm(g_ref, p="fro").item()) + 1e-12)
            m_diff = float(torch.mean(torch.abs(m_c - m_ref)).item())
            prec_rows.append({
                "cond": cond_val, "scheme": label,
                "subspace_P_frob_err": round(p_err, 8),
                "anchor_proj_rel_err": round(anc_err, 8),
                "mask_mean_diff": round(m_diff, 6),
                "grad_rel_err": round(g_err, 8),
                "time_ms": round(ms, 4),
                "peak_alloc_mb": pa, "peak_res_mb": pr,
            })

        _eval_prec("FP32_SVD", lambda: torch.linalg.svd(M32, full_matrices=False)[0][:, :16])
        _eval_prec("FP64_SVD", lambda: torch.linalg.svd(M64, full_matrices=False)[0][:, :16].float())
        _eval_prec("FP32_in_FP64_SVD", lambda: torch.linalg.svd(M32.double(), full_matrices=False)[0][:, :16].float())
        _eval_prec("FP32_SVD_trunc_QR", lambda: torch.linalg.qr(torch.linalg.svd(M32, full_matrices=False)[0][:, :16], mode="reduced")[0])

    return denoise_rows, prec_rows


# ============================================================
# Task 3: Threshold Sensitivity, 90-deg Boundary & Scale Invariance
# ============================================================
def run_task3_scale_and_threshold(device: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    d = 128
    gen = torch.Generator(device=device).manual_seed(23703)
    e1 = torch.zeros((1, d), device=device, dtype=torch.float64); e1[0, 0] = 1.0
    e2 = torch.zeros((1, d), device=device, dtype=torch.float64); e2[0, 1] = 1.0
    U_id = torch.eye(d, 16, device=device, dtype=torch.float32)

    # 3A: 90-degree boundary & explicit tau_dir in {-0.15, -0.05, 0.0, 0.05}
    angles_deg = [89.0, 89.9, 90.0, 90.1, 91.0, 92.866, 98.627]  # 92.866 => cos=-0.05, 98.627 => cos=-0.15
    for ang in angles_deg:
        rad = math.radians(ang)
        # -G has angle `ang` with +R_delta => G = -(cos e1 + sin e2), R_delta = e1
        G_a = (-(math.cos(rad) * e1 + math.sin(rad) * e2)).float()
        R_a = e1.float()
        for tau_d in [-0.15, -0.05, 0.0, 0.05]:
            _, m_raw, sc_raw = proj_F_row(G_a, R_a, tau_dir=tau_d, scale_safe=False)
            _, m_safe, sc_safe = proj_F_row(G_a, R_a, tau_dir=tau_d, scale_safe=True)
            rows.append({
                "test_group": "angle_boundary",
                "param": f"ang={ang}deg_tau={tau_d}",
                "dtype": "fp32",
                "raw_score": round(float(sc_raw.item()), 8),
                "raw_mask": float(m_raw.item()),
                "safe_score": round(float(sc_safe.item()), 8),
                "safe_mask": float(m_safe.item()),
                "expected_lt": 1.0 if (math.cos(rad) < tau_d - 1e-9) else 0.0,
                "raw_matches_expected": bool(float(m_raw.item()) == (1.0 if math.cos(rad) < tau_d else 0.0)),
                "safe_matches_expected": bool(float(m_safe.item()) == (1.0 if math.cos(rad) < tau_d else 0.0)),
            })

    # 3B: Reference scale invariance (1e-12 to 1e3) with fixed conflicting G = +e1 (cos(-G, R) = -1.0 < 0.0)
    G_conf = e1.float()
    for r_scale in [1e-12, 1e-9, 1e-6, 1e-3, 1.0, 1e3]:
        R_sc = (r_scale * e1).float()
        _, m_raw, sc_raw = proj_F_row(G_conf, R_sc, tau_dir=0.0, scale_safe=False)
        _, m_safe, sc_safe = proj_F_row(G_conf, R_sc, tau_dir=0.0, scale_safe=True)
        rows.append({
            "test_group": "ref_scale_invariance",
            "param": f"r_scale={r_scale:.0e}",
            "dtype": "fp32",
            "raw_score": round(float(sc_raw.item()), 8),
            "raw_mask": float(m_raw.item()),
            "safe_score": round(float(sc_safe.item()), 8),
            "safe_mask": float(m_safe.item()),
            "expected_lt": 1.0,
            "raw_matches_expected": bool(float(m_raw.item()) == 1.0),
            "safe_matches_expected": bool(float(m_safe.item()) == 1.0),
        })

    # 3C: Gradient scale invariance (1e-12 to 1e3) in FP32 and FP16
    for dt_name, dt in [("fp32", torch.float32), ("fp16", torch.float16)]:
        for g_scale in [1e-12, 1e-9, 1e-6, 1e-3, 1.0, 1e3]:
            G_sc = (g_scale * e1).to(dt)
            R_sc = e1.to(dt)
            _, m_raw, sc_raw = proj_F_row(G_sc, R_sc, tau_dir=0.0, scale_safe=False)
            _, m_safe, sc_safe = proj_F_row(G_sc, R_sc, tau_dir=0.0, scale_safe=True)
            # Note: in FP16, 1e-12 and 1e-9 underflow to exact 0.0!
            g_underflowed = bool(float(torch.norm(G_sc.float()).item()) == 0.0)
            exp_val = 0.0 if g_underflowed else 1.0
            rows.append({
                "test_group": "grad_scale_invariance",
                "param": f"g_scale={g_scale:.0e}_uf={g_underflowed}",
                "dtype": dt_name,
                "raw_score": round(float(sc_raw.item()), 8),
                "raw_mask": float(m_raw.item()),
                "safe_score": round(float(sc_safe.item()), 8),
                "safe_mask": float(m_safe.item()),
                "expected_lt": exp_val,
                "raw_matches_expected": bool(float(m_raw.item()) == exp_val),
                "safe_matches_expected": bool(float(m_safe.item()) == exp_val),
            })

    return rows


# ============================================================
# Task 4: Multi-Task Historical Reference Aggregation (F1..F5)
# ============================================================
def run_task4_multitask_aggregation(device: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    d = 64
    e1 = torch.zeros((1, d), device=device, dtype=torch.float64); e1[0, 0] = 1.0
    e2 = torch.zeros((1, d), device=device, dtype=torch.float64); e2[0, 1] = 1.0
    e3 = torch.zeros((1, d), device=device, dtype=torch.float64); e3[0, 2] = 1.0

    # 7 required scenarios: (name, [hist_deltas in chronological order], current_G [descent=-G])
    # Recall: conflict with hist h_s means cos(-G, h_s) < 0 <=> <G, h_s> > 0.
    scenarios = [
        ("01_all_hist_aligned", [e1, e1, e1], e1),  # -G = -e1 opposes all
        ("02_two_hist_opposite", [e1, -e1], e1),  # cancellation! -G=-e1 opposes T1(+e1), aligns T2(-e1)
        ("03_two_hist_orthogonal", [e1, e2], e1 + e2),  # -G opposes both e1 and e2
        ("04_latest_vs_early_conflict", [e1, -0.8 * e1 + 0.6 * e2], e1),  # opposes T1(+e1), aligns T2
        ("05_compat_latest_conflict_early", [e1, e2], e1 - e2),  # -G=-e1+e2: compatible with latest(e2), conflicts early(e1)!
        ("06_severe_cancellation", [e1, -0.999 * e1], e1),  # severe cancellation
        ("07_extreme_norm_imbalance", [1000.0 * e1, 0.001 * e2], e2),  # T1 norm 1e6x larger, new conflicts T2
    ]

    def _norm(x: torch.Tensor) -> torch.Tensor:
        n = torch.norm(x, dim=1, keepdim=True)
        return x / n.clamp(min=1e-30) if float(n.item()) > 1e-30 else torch.zeros_like(x)

    def _agg_run(scheme: str, hists: List[torch.Tensor], G: torch.Tensor) -> torch.Tensor:
        if scheme == "F1_latest":
            g_out, _, _ = proj_F_row(G, hists[-1], tau_dir=0.0, scale_safe=True)
            return g_out.double()
        if scheme == "F2_equal_norm_avg":
            R = sum(_norm(h) for h in hists) / len(hists)
            g_out, _, _ = proj_F_row(G, R, tau_dir=0.0, scale_safe=True)
            return g_out.double()
        if scheme == "F3_window_M2_sep":
            cur = G.clone()
            for h in hists[-2:]:
                cur_f, _, _ = proj_F_row(cur, h, tau_dir=0.0, scale_safe=True)
                cur = cur_f.double()
            return cur
        if scheme == "F4_all_sep_pcgrad":
            cur = G.clone()
            for h in hists:
                cur_f, _, _ = proj_F_row(cur, h, tau_dir=0.0, scale_safe=True)
                cur = cur_f.double()
            return cur
        if scheme == "F5_ema_beta07":
            R = _norm(hists[0])
            for h in hists[1:]:
                R = 0.7 * R + 0.3 * _norm(h)
            g_out, _, _ = proj_F_row(G, R, tau_dir=0.0, scale_safe=True)
            return g_out.double()
        raise ValueError(scheme)

    for sc_name, hists, G in scenarios:
        for scheme in ["F1_latest", "F2_equal_norm_avg", "F3_window_M2_sep", "F4_all_sep_pcgrad", "F5_ema_beta07"]:
            g_out = _agg_run(scheme, hists, G)
            # Measure remaining conflict with EARLY task (hists[0]) and LATEST task (hists[-1])
            h_early = _norm(hists[0])
            h_latest = _norm(hists[-1])
            gn = float(torch.norm(g_out).item())
            cos_early = float((-torch.sum(g_out * h_early) / max(gn, 1e-30)).item()) if gn > 1e-12 else 0.0
            cos_latest = float((-torch.sum(g_out * h_latest) / max(gn, 1e-30)).item()) if gn > 1e-12 else 0.0
            rows.append({
                "scenario": sc_name,
                "scheme": scheme,
                "g_out_norm": round(gn, 6),
                "cos_with_early_after": round(cos_early, 6),
                "cos_with_latest_after": round(cos_latest, 6),
                "eliminated_early_conflict": bool(cos_early >= -1e-5),
                "eliminated_latest_conflict": bool(cos_latest >= -1e-5),
            })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    env = get_env_info()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("[ENV]", json.dumps(env, indent=2))

    # Task 1
    r1 = run_task1_lora_reparam(device)
    with open("task1_lora_reparameterization_invariance.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r1[0].keys())); w.writeheader(); w.writerows(r1)
    print("[TASK1 LORA REPARAM SUMMARY]")
    for m in ["D_orig_agso", "F_rowwise", "G_rowwise", "F_matrix_fro", "F_eff_W_metric"]:
        sub = [x for x in r1 if x["method"] == m]
        print(f"  {m:16s}: grad_cov={sum(x['grad_covariant_pass'] for x in sub)}/7 | effW_sgd={sum(x['eff_W_sgd_pass'] for x in sub)}/7 | effW_nat={sum(x['eff_W_nat_pass'] for x in sub)}/7")

    # Task 2
    r2_d, r2_p = run_task2_denoising_and_precision(device)
    with open("task2_g_denoising_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r2_d[0].keys())); w.writeheader(); w.writerows(r2_d)
    with open("task2_svd_precision_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r2_p[0].keys())); w.writeheader(); w.writerows(r2_p)
    print("[TASK2 DENOISING (50% & 20% subspace)]")
    for x in r2_d:
        if x["regime"] in ("04_subspace_50pct", "05_subspace_20pct", "07_noisy_high_scale"):
            print(f"  {x['regime']:20s} {x['method']:16s} destr_supp={x['destr_signal_suppression']:.3f} constr_ret={x['constr_signal_retention']:.3f} perp_collat={x['orth_perp_collateral_err']:.3f}")

    # Task 3
    r3 = run_task3_scale_and_threshold(device)
    with open("task3_scale_and_threshold_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r3[0].keys())); w.writeheader(); w.writerows(r3)
    for grp in ["angle_boundary", "ref_scale_invariance", "grad_scale_invariance"]:
        sub = [x for x in r3 if x["test_group"] == grp]
        print(f"[TASK3 {grp:22s}] raw={sum(x['raw_matches_expected'] for x in sub)}/{len(sub)} | safe={sum(x['safe_matches_expected'] for x in sub)}/{len(sub)}")

    # Task 4
    r4 = run_task4_multitask_aggregation(device)
    with open("task4_multitask_aggregation_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r4[0].keys())); w.writeheader(); w.writerows(r4)
    print("[TASK4 MULTITASK AGGREGATION]")
    for sc in ["F1_latest", "F2_equal_norm_avg", "F3_window_M2_sep", "F4_all_sep_pcgrad", "F5_ema_beta07"]:
        sub = [x for x in r4 if x["scheme"] == sc]
        print(f"  {sc:20s}: early_ok={sum(x['eliminated_early_conflict'] for x in sub)}/7 | latest_ok={sum(x['eliminated_latest_conflict'] for x in sub)}/7")

    print(f"[DONE] total_elapsed_sec={round(time.perf_counter() - t0, 2)}")


if __name__ == "__main__":
    main()
