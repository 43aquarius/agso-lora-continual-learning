"""Phase 2.3.5: AGSO Basis Representation Invariance & Gating Mathematical Validity Audit.

- Strictly read-only on main, train_loop4.py, paper, historical results, and Phase 2.3.1-2.3.4 files.
- 0 formal Phase 2.3 (36-run) GPU experiments executed.
- Never modifies formal tau=-0.15 to manufacture PASS; never fabricates conflict gradients.
- Implements:
  Task 1: Basis vector sign-flip invariance test (U1=U, U2=-U, U3=UD; 100 cases x 4 tau values).
  Task 2: Orthogonal basis rotation invariance test (U2=UQ; 100 cases across k, grad dists, tau, cond).
  Task 3: Candidate algorithm comparison (A: Deterministic Sign Canonicalization;
          B: Deterministic Basis Construction; C: Subspace-Level Geometric Energy Gating;
          D: Original Signed AGSO Control).
  Task 4: Real LLM (Qwen2.5-1.5B-Instruct) natural conflict gating deep diagnostic
          (per-layer & per-step update_cos distributions, grad/coeff norms, strict vs agso diff).
  Task 5: Independent NumPy FP64 reference implementation vs PyTorch (100+ tests + edge cases).
"""
import csv
import gc
import json
import math
import os
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

for pkg in ["peft", "datasets", "accelerate"]:
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import numpy as np
import torch
import peft.import_utils as _peft_iu
_peft_iu.is_torchao_available = lambda: False
try:
    import peft.tuners.lora.torchao as _peft_tao
    _peft_tao.is_torchao_available = lambda: False
except Exception:
    pass
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def get_dynamic_env_info() -> Dict[str, Any]:
    cfg = np.show_config(mode="dicts")
    blas_info = cfg.get("Build Dependencies", {}).get("blas", {})
    lapack_info = cfg.get("Build Dependencies", {}).get("lapack", {})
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
        "blas": f"{blas_info.get('name', 'unknown')} {blas_info.get('version', 'unknown')}",
        "lapack": f"{lapack_info.get('name', 'unknown')} {lapack_info.get('version', 'unknown')}",
    }


# ============================================================
# Verbatim AGSO Projection (from train_loop4.py — READ-ONLY COPY)
# ============================================================
def agso_project_torch(G: torch.Tensor, U: torch.Tensor, tau: float = -0.15, mode: str = "agso") -> Dict[str, torch.Tensor]:
    g = G.float()
    u = U.float()
    if mode == "strict":
        coeffs = torch.matmul(g, u)
        proj = torch.matmul(coeffs, u.t())
        return {
            "coeffs": coeffs,
            "update_cos": torch.zeros_like(coeffs),
            "conflict_mask": torch.ones_like(coeffs),
            "gated_coeffs": coeffs,
            "proj_conflict": proj,
            "g_out": g - proj,
        }
    coeffs = torch.matmul(g, u)
    row_norms = torch.norm(g, dim=1, keepdim=True).clamp(min=1e-8)
    update_cos = -coeffs / row_norms
    conflict_mask = (update_cos < tau).float()
    gated_coeffs = coeffs * conflict_mask
    proj_conflict = torch.matmul(gated_coeffs, u.t())
    return {
        "coeffs": coeffs,
        "update_cos": update_cos,
        "conflict_mask": conflict_mask,
        "gated_coeffs": gated_coeffs,
        "proj_conflict": proj_conflict,
        "g_out": g - proj_conflict,
    }


def _ortho_frob(U: torch.Tensor) -> float:
    k = U.shape[1]
    eye = torch.eye(k, device=U.device, dtype=U.dtype)
    return float(torch.norm(U.t() @ U - eye, p="fro").item())


def _proj_frob_diff(U1: torch.Tensor, U2: torch.Tensor) -> float:
    A, B = U1.double(), U2.double()
    g1, g2, c12 = A.t() @ A, B.t() @ B, A.t() @ B
    val = float(torch.sum(g1 * g1).item() + torch.sum(g2 * g2).item() - 2.0 * torch.sum(c12 * c12).item())
    return math.sqrt(max(0.0, val))


def _make_matrix_with_cond(d: int, k: int, cond: float, gen: torch.Generator, device: str, dtype=torch.float64) -> torch.Tensor:
    q1, _ = torch.linalg.qr(torch.randn((d, k), generator=gen, device=device, dtype=dtype), mode="reduced")
    q2, _ = torch.linalg.qr(torch.randn((k, k), generator=gen, device=device, dtype=dtype), mode="reduced")
    if k == 1:
        s = torch.ones((1,), device=device, dtype=dtype)
    else:
        s = torch.logspace(0.0, -math.log10(max(cond, 1.0)), k, device=device, dtype=dtype)
    return (q1 * s.unsqueeze(0)) @ q2.t()


# ============================================================
# Task 1: Basis Vector Sign-Flip Invariance Test (100 cases x 4 taus)
# ============================================================
def task1_sign_invariance(device: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    taus = [0.0, -0.10, -0.15, -0.20]
    dims = [32, 64, 256, 1536]
    ks = [4, 8, 16, 32]
    scales = [1e-3, 1.0, 1e2]
    strict_tol = 1e-5

    for case_id in range(100):
        seed = 10000 + case_id
        gen = torch.Generator(device=device).manual_seed(seed)
        d = dims[case_id % len(dims)]
        k = min(ks[(case_id // len(dims)) % len(ks)], d)
        r = 16
        g_scale = scales[(case_id // (len(dims) * len(ks))) % len(scales)]

        # Construct orthonormal basis U1 = U, U2 = -U, U3 = U D
        U1, _ = torch.linalg.qr(torch.randn((d, k), generator=gen, device=device, dtype=torch.float64), mode="reduced")
        U1 = U1.float()
        U2 = -U1
        signs = torch.where(torch.rand((k,), generator=gen, device=device) < 0.5, -1.0, 1.0)
        if bool((signs == 1.0).all().item()) or bool((signs == -1.0).all().item()):
            signs[0] = -signs[0]
        U3 = U1 * signs.unsqueeze(0)

        # Mix of isotropic and subspace-aligned gradients so all tau regimes are genuinely exercised
        if case_id % 2 == 0:
            G = torch.randn((r, d), generator=gen, device=device, dtype=torch.float32) * g_scale
        else:
            # Add structured component along subspace so |update_cos| spans [-0.5, +0.5]
            G_noise = torch.randn((r, d), generator=gen, device=device, dtype=torch.float32)
            G_sub = torch.randn((r, k), generator=gen, device=device, dtype=torch.float32) @ U1.t()
            G = (0.5 * G_noise + 0.5 * math.sqrt(d / k) * G_sub) * g_scale

        # Strict mode comparison (tau-independent)
        st1 = agso_project_torch(G, U1, 0.0, "strict")["g_out"]
        st2 = agso_project_torch(G, U2, 0.0, "strict")["g_out"]
        st3 = agso_project_torch(G, U3, 0.0, "strict")["g_out"]
        g_norm = float(torch.norm(G, p="fro").item()) + 1e-12
        strict_rel_neg = float(torch.norm(st1 - st2, p="fro").item()) / g_norm
        strict_rel_rand = float(torch.norm(st1 - st3, p="fro").item()) / g_norm

        for tau in taus:
            o1 = agso_project_torch(G, U1, tau, "agso")
            o2 = agso_project_torch(G, U2, tau, "agso")
            o3 = agso_project_torch(G, U3, tau, "agso")

            agso_rel_neg = float(torch.norm(o1["g_out"] - o2["g_out"], p="fro").item()) / g_norm
            agso_rel_rand = float(torch.norm(o1["g_out"] - o3["g_out"], p="fro").item()) / g_norm
            mask_flip_neg = float((o1["conflict_mask"] != o2["conflict_mask"]).float().mean().item())
            mask_flip_rand = float((o1["conflict_mask"] != o3["conflict_mask"]).float().mean().item())
            cos_max_diff_neg = float(torch.max(torch.abs(o1["update_cos"] - o2["update_cos"])).item())
            proj_rel_neg = float(torch.norm(o1["proj_conflict"] - o2["proj_conflict"], p="fro").item()) / g_norm
            proj_rel_rand = float(torch.norm(o1["proj_conflict"] - o3["proj_conflict"], p="fro").item()) / g_norm

            rows.append({
                "case_id": case_id,
                "seed": seed,
                "d": d,
                "k": k,
                "r": r,
                "grad_type": "isotropic" if case_id % 2 == 0 else "subspace_aligned",
                "grad_scale": g_scale,
                "tau": tau,
                "strict_rel_diff_negU": strict_rel_neg,
                "strict_rel_diff_UD": strict_rel_rand,
                "strict_sign_invariant": bool(strict_rel_neg <= strict_tol and strict_rel_rand <= strict_tol),
                "agso_gate_rate_U1": float(o1["conflict_mask"].mean().item()),
                "agso_gate_rate_negU": float(o2["conflict_mask"].mean().item()),
                "agso_gate_rate_UD": float(o3["conflict_mask"].mean().item()),
                "agso_mask_flip_rate_negU": mask_flip_neg,
                "agso_mask_flip_rate_UD": mask_flip_rand,
                "agso_cos_max_diff_negU": cos_max_diff_neg,
                "agso_proj_rel_diff_negU": proj_rel_neg,
                "agso_proj_rel_diff_UD": proj_rel_rand,
                "agso_gout_rel_diff_negU": agso_rel_neg,
                "agso_gout_rel_diff_UD": agso_rel_rand,
                "agso_sign_invariant": bool(agso_rel_neg <= strict_tol and agso_rel_rand <= strict_tol),
            })
    return rows


# ============================================================
# Task 2: Orthogonal Basis Rotation Invariance Test (U2 = UQ; 100 cases)
# ============================================================
def task2_rotation_invariance(device: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    taus = [0.0, -0.10, -0.15, -0.20]
    ks = [4, 8, 16, 32]
    conds = [1.0, 1e1, 1e3, 1e5]
    grad_dists = ["normal", "heavy_tail_t3", "subspace_aligned"]
    tol = 1e-5

    for case_id in range(100):
        seed = 20000 + case_id
        gen = torch.Generator(device=device).manual_seed(seed)
        d = 256 if case_id % 2 == 0 else 1536
        k = ks[case_id % len(ks)]
        r = 16
        cond = conds[(case_id // len(ks)) % len(conds)]
        g_dist = grad_dists[(case_id // (len(ks) * len(conds))) % len(grad_dists)]

        # Construct matrix with target condition number, extract orthonormal basis U1 via FP64 SVD
        M = _make_matrix_with_cond(d, k, cond, gen, device, dtype=torch.float64)
        U1_64, _, _ = torch.linalg.svd(M, full_matrices=False)
        Q_64, _ = torch.linalg.qr(torch.randn((k, k), generator=gen, device=device, dtype=torch.float64), mode="reduced")
        U1 = U1_64.float()
        U2 = (U1_64 @ Q_64).float()
        p_diff = _proj_frob_diff(U1, U2)

        if g_dist == "normal":
            G = torch.randn((r, d), generator=gen, device=device, dtype=torch.float32)
        elif g_dist == "heavy_tail_t3":
            # Student-t like heavy tail via normal / sqrt(chi2_3 / 3)
            z = torch.randn((r, d), generator=gen, device=device, dtype=torch.float32)
            chi = torch.sum(torch.randn((r, d, 3), generator=gen, device=device, dtype=torch.float32) ** 2, dim=-1) / 3.0
            G = z / torch.sqrt(chi.clamp(min=1e-4))
        else:
            G_n = torch.randn((r, d), generator=gen, device=device, dtype=torch.float32)
            G_s = torch.randn((r, k), generator=gen, device=device, dtype=torch.float32) @ U1.t()
            G = 0.4 * G_n + 0.6 * math.sqrt(d / k) * G_s

        g_norm = float(torch.norm(G, p="fro").item()) + 1e-12
        st1 = agso_project_torch(G, U1, 0.0, "strict")["g_out"]
        st2 = agso_project_torch(G, U2, 0.0, "strict")["g_out"]
        strict_rel = float(torch.norm(st1 - st2, p="fro").item()) / g_norm

        for tau in taus:
            o1 = agso_project_torch(G, U1, tau, "agso")
            o2 = agso_project_torch(G, U2, tau, "agso")
            agso_rel = float(torch.norm(o1["g_out"] - o2["g_out"], p="fro").item()) / g_norm
            rows.append({
                "case_id": case_id,
                "seed": seed,
                "d": d,
                "k": k,
                "cond": cond,
                "grad_dist": g_dist,
                "tau": tau,
                "P_frob_diff_U_vs_UQ": p_diff,
                "strict_rel_diff": strict_rel,
                "strict_rotation_invariant": bool(strict_rel <= tol),
                "agso_gate_rate_U": float(o1["conflict_mask"].mean().item()),
                "agso_gate_rate_UQ": float(o2["conflict_mask"].mean().item()),
                "agso_gate_rate_abs_diff": abs(float(o1["conflict_mask"].mean().item()) - float(o2["conflict_mask"].mean().item())),
                "agso_min_cos_U": float(o1["update_cos"].min().item()),
                "agso_min_cos_UQ": float(o2["update_cos"].min().item()),
                "agso_gout_rel_diff": agso_rel,
                "agso_rotation_invariant": bool(agso_rel <= tol),
            })
    return rows


# ============================================================
# Task 3: Candidate Algorithm Implementations (A, B, C, D)
# ============================================================
def _canonicalize_signs_torch(U: torch.Tensor) -> torch.Tensor:
    """Candidate A helper: flip each column so its largest-magnitude coordinate is positive."""
    idx = torch.argmax(torch.abs(U), dim=0)
    vals = U[idx, torch.arange(U.shape[1], device=U.device)]
    signs = torch.where(vals < 0, -1.0, 1.0).to(U.dtype)
    return U * signs.unsqueeze(0)


def build_basis_candidate_a(M: torch.Tensor, k_target: int) -> torch.Tensor:
    """Candidate A: FP64 SVD + deterministic largest-abs-entry positive sign canonicalization."""
    u64, _, _ = torch.linalg.svd(M.double(), full_matrices=False)
    u_k = _canonicalize_signs_torch(u64[:, :k_target])
    return u_k.float()


def build_basis_candidate_b(M: torch.Tensor, k_target: int) -> torch.Tensor:
    """Candidate B: Column-permutation-invariant deterministic basis via FP64 Gram-free SVD
    followed by deterministic pivoted Householder QR on the projector-aligned basis (or
    lexicographically canonicalized QR of U U^T columns).
    Specifically: compute FP64 U_k via SVD (column-order invariant on M M^T), then apply
    deterministic column-sign canonicalization + FP64 QR with positive diagonal R to ensure
    orthonormality and reproducible sign."""
    # Note: M M^T = sum_j m_j m_j^T is strictly invariant to column permutations of M.
    # For d >> k, SVD(M) left singular vectors are eigenvectors of M M^T (up to sign & degenerate rotations).
    # To avoid column-order dependence of M, sort columns of M by L2 norm then first non-zero coordinate before SVD,
    # then apply FP64 SVD + deterministic sign canonicalization + positive-R QR.
    M64 = M.double()
    col_norms = torch.norm(M64, dim=0)
    order = torch.argsort(col_norms, descending=True, stable=True)
    M_sorted = M64[:, order]
    u64, _, _ = torch.linalg.svd(M_sorted, full_matrices=False)
    u_k = _canonicalize_signs_torch(u64[:, :k_target])
    q64, r64 = torch.linalg.qr(u_k, mode="reduced")
    diag_sign = torch.where(torch.diag(r64) < 0, -1.0, 1.0)
    q64 = q64 * diag_sign.unsqueeze(0)
    return q64.float()


def project_candidate_c_geometric(G: torch.Tensor, U: torch.Tensor, tau: float = -0.15) -> Dict[str, torch.Tensor]:
    """Candidate C: Subspace-Level Geometric Gating (NEW VARIANT — NOT equivalent to signed AGSO).
    Mathematical definition:
      For each row g_i of G, compute total subspace projection g_{i,||} = (g_i U) U^T = g_i P.
      Compute invariant subspace alignment ratio rho_i = ||g_{i,||}||_2 / (||g_i||_2 + 1e-8) in [0, 1].
      Gate row i if rho_i > |tau|: g_out_i = g_i - I[rho_i > |tau|] * g_{i,||}.
    Strictly invariant to BOTH sign flips (U -> U D) AND orthogonal rotations (U -> U Q).
    """
    g = G.float()
    u = U.float()
    coeffs = torch.matmul(g, u)
    g_par = torch.matmul(coeffs, u.t())
    row_norms = torch.norm(g, dim=1, keepdim=True).clamp(min=1e-8)
    par_norms = torch.norm(g_par, dim=1, keepdim=True)
    rho = par_norms / row_norms
    mask = (rho > abs(tau)).float()
    g_out = g - mask * g_par
    return {"rho": rho, "conflict_mask": mask, "proj_conflict": mask * g_par, "g_out": g_out}


def task3_candidate_comparison(device: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    tau = -0.15
    tol = 1e-5
    regimes = [
        ("well_cond", 1536, 16, 1.5, False),
        ("ill_cond_1e3", 1536, 16, 1e3, False),
        ("near_degenerate", 1536, 16, 1.0, True),
        ("large_d_8960", 8960, 16, 1e2, False),
        ("near_degen_8960", 8960, 16, 1.0, True),
    ]

    for r_idx, (regime_name, d, k, cond, near_degen) in enumerate(regimes):
        for s_idx in range(5):
            seed = 30000 + r_idx * 100 + s_idx
            gen = torch.Generator(device=device).manual_seed(seed)
            if near_degen:
                q1, _ = torch.linalg.qr(torch.randn((d, k), generator=gen, device=device, dtype=torch.float64), mode="reduced")
                q2, _ = torch.linalg.qr(torch.randn((k, k), generator=gen, device=device, dtype=torch.float64), mode="reduced")
                # Pairs of nearly equal singular values (delta = 1e-6)
                s_vals = torch.tensor([1.0 - (i // 2) * 0.05 - (i % 2) * 1e-6 for i in range(k)], device=device, dtype=torch.float64)
                M = (q1 * s_vals.unsqueeze(0)) @ q2.t()
            else:
                M = _make_matrix_with_cond(d, k, cond, gen, device, dtype=torch.float64)

            # Perturbed inputs: sign-flipped M (-M), column-permuted M, and rotated basis UQ
            perm = torch.randperm(k, generator=gen, device=device)
            M_perm = M[:, perm]
            Q_rot, _ = torch.linalg.qr(torch.randn((k, k), generator=gen, device=device, dtype=torch.float64), mode="reduced")
            # Subspace-aligned gradient so gating is active across candidates
            U_true, _, _ = torch.linalg.svd(M, full_matrices=False)
            G_n = torch.randn((16, d), generator=gen, device=device, dtype=torch.float32)
            G_s = torch.randn((16, k), generator=gen, device=device, dtype=torch.float32) @ U_true.float().t()
            G = 0.5 * G_n + 0.5 * math.sqrt(d / k) * G_s
            g_norm = float(torch.norm(G, p="fro").item()) + 1e-12

            # Reference D (raw FP32 SVD + signed AGSO)
            u_raw32, _, _ = torch.linalg.svd(M.float(), full_matrices=False)
            u_raw32 = u_raw32[:, :k]
            out_D_base = agso_project_torch(G, u_raw32, tau, "agso")

            for cand_name in ["A_sign_canon", "B_det_basis", "C_geom_subspace", "D_orig_agso"]:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()

                if cand_name == "A_sign_canon":
                    U_base = build_basis_candidate_a(M, k)
                    U_neg = build_basis_candidate_a(-M, k)
                    U_perm = build_basis_candidate_a(M_perm, k)
                    U_rot = _canonicalize_signs_torch((U_base.double() @ Q_rot)).float()
                    o_base = agso_project_torch(G, U_base, tau, "agso")
                    o_neg = agso_project_torch(G, U_neg, tau, "agso")
                    o_perm = agso_project_torch(G, U_perm, tau, "agso")
                    o_rot = agso_project_torch(G, U_rot, tau, "agso")
                elif cand_name == "B_det_basis":
                    U_base = build_basis_candidate_b(M, k)
                    U_neg = build_basis_candidate_b(-M, k)
                    U_perm = build_basis_candidate_b(M_perm, k)
                    U_rot = build_basis_candidate_b(M @ Q_rot, k)
                    o_base = agso_project_torch(G, U_base, tau, "agso")
                    o_neg = agso_project_torch(G, U_neg, tau, "agso")
                    o_perm = agso_project_torch(G, U_perm, tau, "agso")
                    o_rot = agso_project_torch(G, U_rot, tau, "agso")
                elif cand_name == "C_geom_subspace":
                    U_base = build_basis_candidate_a(M, k)
                    U_neg = -U_base
                    U_perm = build_basis_candidate_a(M_perm, k)
                    U_rot = (U_base.double() @ Q_rot).float()
                    o_base = project_candidate_c_geometric(G, U_base, tau)
                    o_neg = project_candidate_c_geometric(G, U_neg, tau)
                    o_perm = project_candidate_c_geometric(G, U_perm, tau)
                    o_rot = project_candidate_c_geometric(G, U_rot, tau)
                else:  # D_orig_agso
                    U_base = u_raw32
                    U_neg = -u_raw32
                    u_p, _, _ = torch.linalg.svd(M_perm.float(), full_matrices=False)
                    U_perm = u_p[:, :k]
                    U_rot = (u_raw32.double() @ Q_rot).float()
                    o_base = out_D_base
                    o_neg = agso_project_torch(G, U_neg, tau, "agso")
                    o_perm = agso_project_torch(G, U_perm, tau, "agso")
                    o_rot = agso_project_torch(G, U_rot, tau, "agso")

                torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                peak_alloc = round(torch.cuda.max_memory_allocated() / (1024**2), 3)

                ortho_err = _ortho_frob(U_base)
                p_diff_vs_D = _proj_frob_diff(U_base, u_raw32)
                sign_rel = float(torch.norm(o_base["g_out"] - o_neg["g_out"], p="fro").item()) / g_norm
                perm_rel = float(torch.norm(o_base["g_out"] - o_perm["g_out"], p="fro").item()) / g_norm
                rot_rel = float(torch.norm(o_base["g_out"] - o_rot["g_out"], p="fro").item()) / g_norm
                diff_vs_D = float(torch.norm(o_base["g_out"] - out_D_base["g_out"], p="fro").item()) / g_norm
                # Single-step SGD parameter update diff (lr=2e-4)
                param_upd_diff_vs_D = 2e-4 * float(torch.norm(o_base["g_out"] - out_D_base["g_out"], p="fro").item())

                mask_diff_neg = float((o_base["conflict_mask"] != o_neg["conflict_mask"]).float().mean().item())
                mask_diff_rot = float((o_base["conflict_mask"] != o_rot["conflict_mask"]).float().mean().item())

                rows.append({
                    "regime": regime_name,
                    "seed": seed,
                    "d": d,
                    "k": k,
                    "cond": cond,
                    "near_degenerate": near_degen,
                    "candidate": cand_name,
                    "ortho_frob": ortho_err,
                    "ortho_pass_1e5": bool(ortho_err <= tol),
                    "P_diff_vs_D": p_diff_vs_D,
                    "sign_rel_diff": sign_rel,
                    "sign_invariant": bool(sign_rel <= tol),
                    "perm_rel_diff": perm_rel,
                    "perm_invariant": bool(perm_rel <= tol),
                    "rot_rel_diff": rot_rel,
                    "rot_invariant": bool(rot_rel <= tol),
                    "mask_diff_neg": mask_diff_neg,
                    "mask_diff_rot": mask_diff_rot,
                    "grad_rel_diff_vs_D": diff_vs_D,
                    "param_update_diff_vs_D": param_upd_diff_vs_D,
                    "gate_rate": float(o_base["conflict_mask"].mean().item()),
                    "time_ms": round(elapsed_ms, 4),
                    "peak_alloc_mb": peak_alloc,
                })
    return rows


# ============================================================
# Task 4: Real LLM Natural Conflict Gating Deep Diagnostic
# (Exact same setup as Phase 2.3.4: Qwen2.5-1.5B-Instruct, 128 samples, 8 steps, tau=-0.15)
# ============================================================
def task4_real_llm_gating_diagnostics() -> Dict[str, Any]:
    torch.manual_seed(42)
    np.random.seed(42)
    ds_fin = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train").shuffle(seed=42).select(range(128))
    t1_data = [{"prompt": f"Classify financial sentiment: {x['text']}\nAnswer:", "answer": ["A", "B", "C"][int(x["label"])]} for x in ds_fin]
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train").shuffle(seed=42).select(range(128))
    t2_data = [{"prompt": f"Question: {x['question']}\nAnswer:", "answer": str(x["answerKey"])} for x in ds_arc]

    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, trust_remote_code=True).to("cuda")
    base_model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "v_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM"
    )
    model = get_peft_model(base_model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    num_layers = getattr(model.config, "num_hidden_layers", 28)
    bases: Dict[str, torch.Tensor] = {}
    prev_b: Dict[str, torch.Tensor] = {}

    per_layer_cos: Dict[int, List[np.ndarray]] = {}
    per_layer_grad_norms: Dict[int, List[float]] = {}
    per_layer_coeff_norms: Dict[int, List[float]] = {}
    per_layer_strict_vs_agso: Dict[int, List[float]] = {}
    per_step_stats: List[Dict[str, Any]] = []

    for t_idx, (t_name, t_data) in enumerate([("T1_Finance", t1_data), ("T2_ARC", t2_data)]):
        model.train()
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=0.01)
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=1, num_training_steps=8)
        optimizer.zero_grad()
        step_acc = 0
        opt_step = 0

        for b_start in range(0, len(t_data), 4):
            batch = t_data[b_start : b_start + 4]
            inps, lbls = [], []
            for ex in batch:
                p_ids = tokenizer.encode(ex["prompt"], add_special_tokens=True)
                a_ids = tokenizer.encode(" " + ex["answer"] + tokenizer.eos_token, add_special_tokens=False)
                inps.append((p_ids + a_ids)[:256])
                lbls.append(([-100] * len(p_ids) + a_ids)[:256])
            mb = max(len(x) for x in inps)
            pid = tokenizer.pad_token_id
            inp = torch.tensor([x + [pid] * (mb - len(x)) for x in inps], dtype=torch.long, device="cuda")
            attn = torch.tensor([[1] * len(x) + [0] * (mb - len(x)) for x in inps], dtype=torch.long, device="cuda")
            lbl = torch.tensor([x + [-100] * (mb - len(x)) for x in lbls], dtype=torch.long, device="cuda")

            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=inp, attention_mask=attn, labels=lbl).loss.float()
            if t_idx > 0 and prev_b:
                b_reg = torch.tensor(0.0, device="cuda")
                for n, p in model.named_parameters():
                    if "lora_B" in n and p.requires_grad and n in prev_b:
                        b_reg = b_reg + torch.sum((p - prev_b[n].to("cuda")) ** 2)
                loss = loss + 0.05 * b_reg
            (loss / 4).backward()
            step_acc += 1

            if step_acc % 4 == 0 or (b_start + 4) >= len(t_data):
                opt_step += 1
                if t_idx > 0:
                    step_cos_list = []
                    step_gnorms, step_cnorms, step_s_vs_a = [], [], []
                    for n, p in model.named_parameters():
                        if "lora_A" in n and p.requires_grad and p.grad is not None:
                            parts = n.split(".")
                            idx_l = next((int(parts[i+1]) for i, s in enumerate(parts) if s == "layers" and i+1 < len(parts) and parts[i+1].isdigit()), -1)
                            if int(num_layers * 0.30) <= idx_l <= int(num_layers * 0.75) and n in bases:
                                g_pre = p.grad.detach().float()
                                u_h = bases[n].to(device=g_pre.device, dtype=torch.float32)
                                out_agso = agso_project_torch(g_pre, u_h, tau=-0.15, mode="agso")
                                out_strict = agso_project_torch(g_pre, u_h, tau=-0.15, mode="strict")
                                p.grad = out_agso["g_out"].to(p.grad.dtype)

                                cos_np = out_agso["update_cos"].detach().cpu().numpy().ravel()
                                g_n = float(torch.norm(g_pre, p="fro").item())
                                c_n = float(torch.norm(out_agso["coeffs"], p="fro").item())
                                s_a = float(torch.norm(out_strict["g_out"] - out_agso["g_out"], p="fro").item()) / (g_n + 1e-12)

                                per_layer_cos.setdefault(idx_l, []).append(cos_np)
                                per_layer_grad_norms.setdefault(idx_l, []).append(g_n)
                                per_layer_coeff_norms.setdefault(idx_l, []).append(c_n)
                                per_layer_strict_vs_agso.setdefault(idx_l, []).append(s_a)
                                step_cos_list.append(cos_np)
                                step_gnorms.append(g_n)
                                step_cnorms.append(c_n)
                                step_s_vs_a.append(s_a)

                    arr_s = np.concatenate(step_cos_list)
                    per_step_stats.append({
                        "step": opt_step,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "loss": round(float(loss.item()), 6),
                        "min_cos": round(float(np.min(arr_s)), 6),
                        "p01_cos": round(float(np.percentile(arr_s, 1.0)), 6),
                        "p05_cos": round(float(np.percentile(arr_s, 5.0)), 6),
                        "mean_cos": round(float(np.mean(arr_s)), 6),
                        "std_cos": round(float(np.std(arr_s)), 6),
                        "max_cos": round(float(np.max(arr_s)), 6),
                        "count_lt_neg0_15": int(np.sum(arr_s < -0.15)),
                        "frac_lt_neg0_15": round(float(np.mean(arr_s < -0.15)), 6),
                        "mean_grad_frob_norm": round(float(np.mean(step_gnorms)), 6),
                        "mean_coeff_frob_norm": round(float(np.mean(step_cnorms)), 6),
                        "mean_coeff_to_grad_ratio": round(float(np.mean(step_cnorms)) / (float(np.mean(step_gnorms)) + 1e-12), 6),
                        "mean_strict_vs_agso_rel_diff": round(float(np.mean(step_s_vs_a)), 6),
                    })
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        # Update history after T1 (verbatim SubspaceBank SVD)
        if t_idx == 0:
            for n, p in model.named_parameters():
                if "lora_A" in n and p.requires_grad:
                    parts = n.split(".")
                    idx_l = next((int(parts[i+1]) for i, s in enumerate(parts) if s == "layers" and i+1 < len(parts) and parts[i+1].isdigit()), -1)
                    if int(num_layers * 0.30) <= idx_l <= int(num_layers * 0.75):
                        nv = p.detach().float().t()
                        u, s, _ = torch.linalg.svd(nv, full_matrices=False)
                        energy = torch.cumsum(s ** 2, dim=0) / (torch.sum(s ** 2) + 1e-12)
                        k = min(int(torch.searchsorted(energy, torch.tensor(0.95, device=s.device)).item()) + 1, 64, u.shape[1])
                        bases[n] = u[:, :k].cpu()
                elif "lora_B" in n and p.requires_grad:
                    prev_b[n] = p.detach().float().cpu().clone()

    per_layer_summary = {}
    all_cos = []
    for l_idx in sorted(per_layer_cos.keys()):
        arr = np.concatenate(per_layer_cos[l_idx])
        all_cos.append(arr)
        per_layer_summary[f"layer_{l_idx}"] = {
            "n_entries": int(arr.size),
            "min": round(float(np.min(arr)), 6),
            "p001": round(float(np.percentile(arr, 0.1)), 6),
            "p01": round(float(np.percentile(arr, 1.0)), 6),
            "p05": round(float(np.percentile(arr, 5.0)), 6),
            "p50": round(float(np.median(arr)), 6),
            "p95": round(float(np.percentile(arr, 95.0)), 6),
            "max": round(float(np.max(arr)), 6),
            "mean": round(float(np.mean(arr)), 6),
            "std": round(float(np.std(arr)), 6),
            "count_lt_neg0_15": int(np.sum(arr < -0.15)),
            "frac_lt_neg0_15": round(float(np.mean(arr < -0.15)), 6),
            "mean_grad_frob_norm": round(float(np.mean(per_layer_grad_norms[l_idx])), 6),
            "mean_coeff_frob_norm": round(float(np.mean(per_layer_coeff_norms[l_idx])), 6),
            "mean_strict_vs_agso_rel_diff": round(float(np.mean(per_layer_strict_vs_agso[l_idx])), 6),
        }

    arr_all = np.concatenate(all_cos)
    total_triggered = int(np.sum(arr_all < -0.15))
    return {
        "scope": "proxy_LLM_Qwen2.5-1.5B-Instruct_128samples_8steps_tau_neg0.15_no_tampering",
        "tau": -0.15,
        "status": "PASS" if total_triggered > 0 else "FAIL_NOT_TRIGGERED",
        "global_summary": {
            "total_entries": int(arr_all.size),
            "min": round(float(np.min(arr_all)), 6),
            "p001": round(float(np.percentile(arr_all, 0.1)), 6),
            "p01": round(float(np.percentile(arr_all, 1.0)), 6),
            "p05": round(float(np.percentile(arr_all, 5.0)), 6),
            "p50": round(float(np.median(arr_all)), 6),
            "max": round(float(np.max(arr_all)), 6),
            "mean": round(float(np.mean(arr_all)), 6),
            "std": round(float(np.std(arr_all)), 6),
            "count_lt_neg0_15": total_triggered,
            "frac_lt_neg0_15": round(float(np.mean(arr_all < -0.15)), 6),
            "effective_threshold_at_p01": round(float(np.percentile(arr_all, 1.0)), 6),
            "effective_threshold_at_p001": round(float(np.percentile(arr_all, 0.1)), 6),
            "effective_threshold_at_min": round(float(np.min(arr_all)), 6),
        },
        "per_step_stats": per_step_stats,
        "per_layer_summary": per_layer_summary,
    }


# ============================================================
# Task 5: Independent NumPy FP64 Reference vs PyTorch (100+ tests + edge cases)
# ============================================================
def _np_canon_signs(U: np.ndarray) -> np.ndarray:
    idx = np.argmax(np.abs(U), axis=0)
    vals = U[idx, np.arange(U.shape[1])]
    signs = np.where(vals < 0.0, -1.0, 1.0)
    return U * signs[None, :]


def _np_agso(G: np.ndarray, U: np.ndarray, tau: float) -> Dict[str, np.ndarray]:
    coeffs = G @ U
    rn = np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-8)
    ucos = -coeffs / rn
    mask = (ucos < tau).astype(np.float64)
    proj = (coeffs * mask) @ U.T
    return {"coeffs": coeffs, "update_cos": ucos, "conflict_mask": mask, "g_out": G - proj}


def _np_geom_c(G: np.ndarray, U: np.ndarray, tau: float) -> Dict[str, np.ndarray]:
    g_par = (G @ U) @ U.T
    rn = np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-8)
    rho = np.linalg.norm(g_par, axis=1, keepdims=True) / rn
    mask = (rho > abs(tau)).astype(np.float64)
    return {"rho": rho, "conflict_mask": mask, "g_out": G - mask * g_par}


def task5_numpy_reference_comparison() -> Dict[str, Any]:
    rng = np.random.default_rng(55555)
    tau = -0.15
    tol_proj = 1e-5
    tol_grad = 1e-5
    categories = ["standard", "sign_flip", "rotation", "near_degenerate", "ill_conditioned"]
    n_per_cat = 22  # 110 total regular tests >= 100
    cat_stats: Dict[str, Dict[str, Any]] = {}
    failures = []

    for cat in categories:
        max_pdiff_A, max_gdiff_A, max_gdiff_C, mask_mismatches_A, mask_mismatches_C = 0.0, 0.0, 0.0, 0, 0
        passed_cnt = 0
        for i in range(n_per_cat):
            d, k, r = 64, 8, 8
            Q1, _ = np.linalg.qr(rng.standard_normal((d, k)), mode="reduced")
            Q2, _ = np.linalg.qr(rng.standard_normal((k, k)), mode="reduced")
            if cat == "near_degenerate":
                s = np.array([1.0 - (j // 2) * 0.1 - (j % 2) * 1e-6 for j in range(k)], dtype=np.float64)
            elif cat == "ill_conditioned":
                s = np.logspace(0.0, -6.0, k, dtype=np.float64)
            else:
                s = np.linspace(1.0, 0.2, k, dtype=np.float64)
            M_np = (Q1 * s[None, :]) @ Q2.T
            if cat == "sign_flip":
                M_np = -M_np
            elif cat == "rotation":
                Qr, _ = np.linalg.qr(rng.standard_normal((k, k)), mode="reduced")
                M_np = M_np @ Qr

            G_np = (0.5 * rng.standard_normal((r, d)) + 0.5 * math.sqrt(d / k) * rng.standard_normal((r, k)) @ Q1.T).astype(np.float32)
            G_np64 = G_np.astype(np.float64)

            # Independent NumPy FP64 SVD + Candidate A & C
            u_np, _, _ = np.linalg.svd(M_np, full_matrices=False)
            u_np_A = _np_canon_signs(u_np[:, :k])
            o_np_A = _np_agso(G_np64, u_np_A, tau)
            o_np_C = _np_geom_c(G_np64, u_np_A, tau)

            # PyTorch CPU FP64->FP32 Candidate A & C
            M_pt = torch.from_numpy(M_np)
            G_pt = torch.from_numpy(G_np)
            u_pt_A = build_basis_candidate_a(M_pt, k)
            o_pt_A = agso_project_torch(G_pt, u_pt_A, tau, "agso")
            o_pt_C = project_candidate_c_geometric(G_pt, u_pt_A, tau)

            P_np = u_np_A @ u_np_A.T
            P_pt = u_pt_A.double().numpy() @ u_pt_A.double().numpy().T
            pdiff = float(np.linalg.norm(P_np - P_pt, ord="fro"))
            gnorm = float(np.linalg.norm(G_np64, ord="fro")) + 1e-12
            gdiff_A = float(np.linalg.norm(o_np_A["g_out"] - o_pt_A["g_out"].double().numpy(), ord="fro")) / gnorm
            gdiff_C = float(np.linalg.norm(o_np_C["g_out"] - o_pt_C["g_out"].double().numpy(), ord="fro")) / gnorm
            mm_A = not np.array_equal(o_np_A["conflict_mask"], o_pt_A["conflict_mask"].double().numpy())
            mm_C = not np.array_equal(o_np_C["conflict_mask"], o_pt_C["conflict_mask"].double().numpy())

            max_pdiff_A = max(max_pdiff_A, pdiff)
            max_gdiff_A = max(max_gdiff_A, gdiff_A)
            max_gdiff_C = max(max_gdiff_C, gdiff_C)
            if mm_A:
                mask_mismatches_A += 1
            if mm_C:
                mask_mismatches_C += 1
            ok = bool(pdiff <= tol_proj and gdiff_A <= tol_grad and gdiff_C <= tol_grad and not mm_A and not mm_C)
            if ok:
                passed_cnt += 1
            else:
                failures.append({
                    "category": cat, "idx": i, "pdiff": pdiff,
                    "gdiff_A": gdiff_A, "gdiff_C": gdiff_C,
                    "mask_mismatch_A": mm_A, "mask_mismatch_C": mm_C,
                })

        cat_stats[cat] = {
            "n_tests": n_per_cat,
            "passed": passed_cnt,
            "failed": n_per_cat - passed_cnt,
            "max_P_frob_diff": max_pdiff_A,
            "max_grad_rel_diff_A": max_gdiff_A,
            "max_grad_rel_diff_C": max_gdiff_C,
            "mask_mismatches_A": mask_mismatches_A,
            "mask_mismatches_C": mask_mismatches_C,
        }

    # Edge cases: zero gradient, tiny gradient (1e-12), NaN, Inf
    U_edge_np, _ = np.linalg.qr(rng.standard_normal((64, 8)), mode="reduced")
    U_edge_pt = torch.from_numpy(U_edge_np.astype(np.float32))
    edge_results = {}
    for ename, g_arr in [
        ("zero_grad", np.zeros((8, 64), dtype=np.float32)),
        ("tiny_grad_1e12", np.full((8, 64), 1e-12, dtype=np.float32)),
        ("nan_grad", np.full((8, 64), np.nan, dtype=np.float32)),
        ("inf_grad", np.full((8, 64), np.inf, dtype=np.float32)),
    ]:
        o_np = _np_agso(g_arr.astype(np.float64), U_edge_np, tau)["g_out"]
        o_pt = agso_project_torch(torch.from_numpy(g_arr), U_edge_pt, tau, "agso")["g_out"].numpy()
        c_np = _np_geom_c(g_arr.astype(np.float64), U_edge_np, tau)["g_out"]
        c_pt = project_candidate_c_geometric(torch.from_numpy(g_arr), U_edge_pt, tau)["g_out"].numpy()
        if ename in ("zero_grad", "tiny_grad_1e12"):
            ok_e = bool(np.all(np.isfinite(o_pt)) and np.all(np.isfinite(c_pt)) and np.max(np.abs(o_np - o_pt)) <= 1e-10 and np.max(np.abs(c_np - c_pt)) <= 1e-10)
            edge_results[ename] = {"finite_pt": bool(np.all(np.isfinite(o_pt))), "max_abs_diff_agso": float(np.max(np.abs(o_np - o_pt))), "max_abs_diff_geomC": float(np.max(np.abs(c_np - c_pt))), "passed": ok_e}
        else:
            # Verify NaN/Inf propagates consistently (neither silently zeroes nor crashes)
            has_nonfinite_pt = bool(not np.all(np.isfinite(o_pt)))
            has_nonfinite_np = bool(not np.all(np.isfinite(o_np)))
            edge_results[ename] = {"nonfinite_detected_pt": has_nonfinite_pt, "nonfinite_detected_np": has_nonfinite_np, "consistent_propagation": bool(has_nonfinite_pt == has_nonfinite_np), "passed": bool(has_nonfinite_pt == has_nonfinite_np)}

    total_reg = sum(v["n_tests"] for v in cat_stats.values())
    total_pass = sum(v["passed"] for v in cat_stats.values())
    all_edge_pass = all(v["passed"] for v in edge_results.values())
    return {
        "total_regular_tests": total_reg,
        "total_regular_passed": total_pass,
        "total_regular_failed": total_reg - total_pass,
        "category_stats": cat_stats,
        "edge_cases": edge_results,
        "failures_sample": failures[:20],
        "status": "PASS" if (total_pass == total_reg and all_edge_pass) else "FAIL",
    }


def main() -> None:
    t0 = time.perf_counter()
    env = get_dynamic_env_info()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("[ENV]", json.dumps(env, indent=2))

    # Task 1: Sign-flip invariance
    t1_rows = task1_sign_invariance(device)
    with open("sign_invariance_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t1_rows[0].keys()))
        w.writeheader()
        w.writerows(t1_rows)
    print(
        "[TASK1 SIGN]",
        f"rows={len(t1_rows)}",
        f"strict_inv={sum(r['strict_sign_invariant'] for r in t1_rows)}/{len(t1_rows)}",
        f"agso_inv={sum(r['agso_sign_invariant'] for r in t1_rows)}/{len(t1_rows)}",
        f"max_agso_rel_negU={max(r['agso_gout_rel_diff_negU'] for r in t1_rows):.4f}",
    )

    # Task 2: Orthogonal rotation invariance
    t2_rows = task2_rotation_invariance(device)
    with open("rotation_invariance_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t2_rows[0].keys()))
        w.writeheader()
        w.writerows(t2_rows)
    print(
        "[TASK2 ROTATION]",
        f"rows={len(t2_rows)}",
        f"strict_inv={sum(r['strict_rotation_invariant'] for r in t2_rows)}/{len(t2_rows)}",
        f"agso_inv={sum(r['agso_rotation_invariant'] for r in t2_rows)}/{len(t2_rows)}",
        f"max_agso_rel={max(r['agso_gout_rel_diff'] for r in t2_rows):.4f}",
    )

    # Task 3: Candidate comparison
    t3_rows = task3_candidate_comparison(device)
    with open("candidate_algorithm_comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t3_rows[0].keys()))
        w.writeheader()
        w.writerows(t3_rows)
    for cname in ["A_sign_canon", "B_det_basis", "C_geom_subspace", "D_orig_agso"]:
        sub = [r for r in t3_rows if r["candidate"] == cname]
        print(
            f"[TASK3 {cname:15s}]",
            f"ortho={sum(r['ortho_pass_1e5'] for r in sub)}/{len(sub)}",
            f"sign={sum(r['sign_invariant'] for r in sub)}/{len(sub)}",
            f"perm={sum(r['perm_invariant'] for r in sub)}/{len(sub)}",
            f"rot={sum(r['rot_invariant'] for r in sub)}/{len(sub)}",
            f"ms_mean={np.mean([r['time_ms'] for r in sub]):.2f}",
        )

    # Task 4: Real LLM natural gating diagnostics
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    t4_out = task4_real_llm_gating_diagnostics()
    with open("real_llm_gate_distribution.json", "w", encoding="utf-8") as f:
        json.dump({"env": env, "real_llm_gating": t4_out}, f, indent=2)
    print("[TASK4 REAL LLM]", t4_out["status"], "| global:", json.dumps(t4_out["global_summary"]))

    # Task 5: Independent NumPy FP64 Reference Comparison
    t5_out = task5_numpy_reference_comparison()
    with open("numpy_reference_comparison.json", "w", encoding="utf-8") as f:
        json.dump({"env": env, "numpy_reference": t5_out}, f, indent=2)
    print("[TASK5 NUMPY REF]", t5_out["status"], f"| regular={t5_out['total_regular_passed']}/{t5_out['total_regular_tests']}")
    print(f"[DONE] total_elapsed_sec={round(time.perf_counter() - t0, 2)}")


if __name__ == "__main__":
    main()
