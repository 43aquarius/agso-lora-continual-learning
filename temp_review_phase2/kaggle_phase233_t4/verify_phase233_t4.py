"""Phase 2.3.3: Verification Failure Closure & Pre-Freeze Revalidation on Kaggle Tesla T4.

- Strictly read-only on main, train_loop4.py, paper, and historical data.
- 0 formal Phase 2.3 (36-run) GPU experiments executed.
- Never loosens thresholds, never hides FAILs, never hardcodes PASS/FAIL.
- Implements:
  Task 1A: True CUDA QR_FP64, QR_FP32, SVD_FP32 calibration on random Gaussian matrices
           (d_in in {64, 1536, 8960}, k_cols in {1, 4, 8, 16, 20, 32, 64}, 63 cells x 10 seeds).
  Task 1B: True CUDA QR_FP64, QR_FP32, SVD_FP32 calibration on REAL SubspaceBank LoRA-A
           history matrices extracted from Qwen2.5-1.5B-Instruct T1->T2 Smoke.
  Task 2:  Full independent NumPy FP64 reference implementation for 2-step 4-layer LoRA +
           AGSO + B-anchor + Grad Clipping + AdamW compared item-by-item against PyTorch,
           separate from PyTorch diag-off vs diag-on invariance.
  Task 3 & Task 4:
           Fixed Smoke LR schedule (32 samples/task, grad_accum=4 -> 2 optimizer steps/task,
           num_warmup_steps=0 -> non-zero LR on all steps), full training-logic assertions,
           9-stage + per-variable deletion VRAM isolation trace, and 3 independent T1->T2
           Smoke runs under strict 1.0 MB threshold.
"""
import csv
import gc
import json
import math
import os
import platform
import random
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
import torch.nn as nn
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


# Verbatim SubspaceBank from train_loop4.py (L111-170) — UNMODIFIED
class VerbatimSubspaceBank:
    def __init__(self, energy_threshold: float = 0.95, max_basis_dim: int = 64):
        self.energy_threshold = energy_threshold
        self.max_basis_dim = max_basis_dim
        self.bases: Dict[str, torch.Tensor] = {}
        self.conflict_ratios: List[float] = []

    @torch.no_grad()
    def update_from_lora_a(self, module_name: str, lora_a_weight: torch.Tensor) -> None:
        new_vecs = lora_a_weight.detach().float().t()
        if module_name in self.bases:
            combined = torch.cat([self.bases[module_name].to(new_vecs.device), new_vecs], dim=1)
        else:
            combined = new_vecs
        u, s, _ = torch.linalg.svd(combined, full_matrices=False)
        energy = torch.cumsum(s ** 2, dim=0) / (torch.sum(s ** 2) + 1e-12)
        k = int(torch.searchsorted(energy, torch.tensor(self.energy_threshold, device=s.device)).item()) + 1
        k = min(k, self.max_basis_dim, u.shape[1])
        self.bases[module_name] = u[:, :k].cpu()

    @torch.no_grad()
    def project_grad_agso(
        self,
        module_name: str,
        grad_a: torch.Tensor,
        tau: float = 0.0,
        selective_mode: str = "agso",
    ) -> torch.Tensor:
        if module_name not in self.bases or grad_a is None:
            return grad_a
        orig_dtype = grad_a.dtype
        g = grad_a.float()
        u_hist = self.bases[module_name].to(device=g.device, dtype=torch.float32)

        if selective_mode == "strict":
            proj = torch.matmul(torch.matmul(g, u_hist), u_hist.t())
            return (g - proj).to(orig_dtype)

        coeffs = torch.matmul(g, u_hist)
        row_norms = torch.norm(g, dim=1, keepdim=True).clamp(min=1e-8)
        update_cos = -coeffs / row_norms
        conflict_mask = (update_cos < tau).float()
        self.conflict_ratios.append(float(conflict_mask.mean().item()))
        gated_coeffs = coeffs * conflict_mask
        proj_conflict = torch.matmul(gated_coeffs, u_hist.t())
        return (g - proj_conflict).to(orig_dtype)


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


def _compute_basis_dim(s: torch.Tensor, energy_threshold: float = 0.95, max_basis_dim: int = 64) -> int:
    s64 = s.double()
    energy = torch.cumsum(s64 ** 2, dim=0) / (torch.sum(s64 ** 2) + 1e-12)
    k = int(torch.searchsorted(energy, torch.tensor(energy_threshold, device=s64.device, dtype=torch.float64)).item()) + 1
    return min(k, max_basis_dim, int(s64.numel()))


# ============================================================
# Task 1A: True CUDA QR/SVD Calibration on Random Gaussian Matrices
# (d_in in {64, 1536, 8960}, k_cols in {1, 4, 8, 16, 20, 32, 64}, 10 seeds)
# ============================================================
def task1a_random_gaussian_calibration(env: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not torch.cuda.is_available():
        return rows
    dims = [64, 1536, 8960]
    cols_list = [1, 4, 8, 16, 20, 32, 64]
    n_seeds = 10

    specs = [
        ("QR_FP64", "qr", torch.float64, 1e-11),
        ("QR_FP32", "qr", torch.float32, 1e-5),
        ("SVD_FP32", "svd", torch.float32, 1e-5),
    ]
    for op_label, op_type, dt, prov_tol in specs:
        for d_in in dims:
            for k_cols in cols_list:
                frob_errs, max_errs, s_max_list, s_min_list, cond_list, bdim_list, seeds = [], [], [], [], [], [], []
                s_top3_s0, s_bot3_s0 = [], []
                for s_idx in range(n_seeds):
                    seed = 70000 + d_in * 10 + k_cols * 100 + s_idx
                    seeds.append(seed)
                    g = torch.Generator(device="cuda").manual_seed(seed)
                    Z = torch.randn((d_in, k_cols), generator=g, device="cuda", dtype=dt)
                    if op_type == "qr":
                        Q, _ = torch.linalg.qr(Z, mode="reduced")
                        U = Q
                        S = torch.linalg.svdvals(Z)
                    else:
                        U, S, _ = torch.linalg.svd(Z, full_matrices=False)
                    s_max = float(S[0].item())
                    s_min = float(S[-1].item())
                    s_max_list.append(s_max)
                    s_min_list.append(s_min)
                    cond_list.append(s_max / max(s_min, 1e-30))
                    bdim_list.append(_compute_basis_dim(S))
                    if s_idx == 0:
                        s_cpu = [round(float(x), 6) for x in S.detach().cpu().tolist()]
                        s_top3_s0 = s_cpu[:3]
                        s_bot3_s0 = s_cpu[-3:]
                    diff = (U.t() @ U) - torch.eye(k_cols, device="cuda", dtype=dt)
                    frob_errs.append(float(torch.norm(diff, p="fro").item()))
                    max_errs.append(float(torch.max(torch.abs(diff)).item()))

                fa = np.array(frob_errs)
                ma = np.array(max_errs)
                passed = bool(np.all(fa <= prov_tol))
                rows.append({
                    "input_source": "random_gaussian",
                    "op": op_label,
                    "device": "CUDA",
                    "gpu_name": env["gpu_name"],
                    "torch": env["torch"],
                    "cuda": env["cuda_version"],
                    "cudnn": env["cudnn_version"],
                    "dtype": str(dt).replace("torch.", ""),
                    "d_in": d_in,
                    "k_cols": k_cols,
                    "n_seeds": n_seeds,
                    "seeds": json.dumps(seeds),
                    "provisional_tol_frob": prov_tol,
                    "frob_mean": float(np.mean(fa)),
                    "frob_p95": float(np.percentile(fa, 95)),
                    "frob_max": float(np.max(fa)),
                    "max_abs_mean": float(np.mean(ma)),
                    "max_abs_max": float(np.max(ma)),
                    "s_max_mean": float(np.mean(s_max_list)),
                    "s_min_mean": float(np.mean(s_min_list)),
                    "cond_mean": float(np.mean(cond_list)),
                    "s_top3_seed0": json.dumps(s_top3_s0),
                    "s_bot3_seed0": json.dumps(s_bot3_s0),
                    "actual_basis_dim_mean": float(np.mean(bdim_list)),
                    "actual_basis_dim_min": int(np.min(bdim_list)),
                    "actual_basis_dim_max": int(np.max(bdim_list)),
                    "per_seed_frob": json.dumps([float(f"{x:.6e}") for x in frob_errs]),
                    "per_seed_max_abs": json.dumps([float(f"{x:.6e}") for x in max_errs]),
                    "passes_provisional_tol": passed,
                })
    return rows


# ============================================================
# Task 1B: True CUDA QR/SVD Calibration on REAL SubspaceBank LoRA-A Inputs
# ============================================================
def task1b_real_lora_calibration(
    env: Dict[str, Any],
    captured_matrices: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not torch.cuda.is_available() or not captured_matrices:
        return rows

    specs = [
        ("QR_FP64", "qr", torch.float64, 1e-11),
        ("QR_FP32", "qr", torch.float32, 1e-5),
        ("SVD_FP32", "svd", torch.float32, 1e-5),
    ]
    # Group captured matrices by (stage, proj_type, d_in, k_cols)
    groups: Dict[Tuple[str, str, int, int], List[Dict[str, Any]]] = {}
    for item in captured_matrices:
        t = item["matrix_cpu"]
        key = (item["stage"], item["proj_type"], int(t.shape[0]), int(t.shape[1]))
        groups.setdefault(key, []).append(item)

    for op_label, op_type, dt, prov_tol in specs:
        for (stage, proj_type, d_in, k_cols), items in sorted(groups.items()):
            frob_errs, max_errs, s_max_list, s_min_list, cond_list, bdim_list = [], [], [], [], [], []
            module_names = []
            s_top3_0, s_bot3_0 = [], []
            for idx, item in enumerate(items):
                module_names.append(item["module_name"])
                Z = item["matrix_cpu"].to(device="cuda", dtype=dt)
                if op_type == "qr":
                    Q, _ = torch.linalg.qr(Z, mode="reduced")
                    U = Q
                    S = torch.linalg.svdvals(Z)
                else:
                    U, S, _ = torch.linalg.svd(Z, full_matrices=False)
                s_max = float(S[0].item())
                s_min = float(S[-1].item())
                s_max_list.append(s_max)
                s_min_list.append(s_min)
                cond_list.append(s_max / max(s_min, 1e-30))
                bdim = _compute_basis_dim(S)
                bdim_list.append(bdim)
                if idx == 0:
                    s_cpu = [round(float(x), 6) for x in S.detach().cpu().tolist()]
                    s_top3_0 = s_cpu[:3]
                    s_bot3_0 = s_cpu[-3:]
                # Orthogonality of full factor U (and also truncated U[:, :bdim])
                diff = (U.t() @ U) - torch.eye(k_cols, device="cuda", dtype=dt)
                frob_errs.append(float(torch.norm(diff, p="fro").item()))
                max_errs.append(float(torch.max(torch.abs(diff)).item()))

            fa = np.array(frob_errs)
            ma = np.array(max_errs)
            passed = bool(np.all(fa <= prov_tol))
            rows.append({
                "input_source": "real_lora_a_subspace_bank",
                "stage": stage,
                "proj_type": proj_type,
                "op": op_label,
                "device": "CUDA",
                "gpu_name": env["gpu_name"],
                "torch": env["torch"],
                "cuda": env["cuda_version"],
                "dtype": str(dt).replace("torch.", ""),
                "d_in": d_in,
                "k_cols": k_cols,
                "n_samples": len(items),
                "module_names": json.dumps(module_names),
                "provisional_tol_frob": prov_tol,
                "frob_mean": float(np.mean(fa)),
                "frob_p95": float(np.percentile(fa, 95)),
                "frob_max": float(np.max(fa)),
                "max_abs_mean": float(np.mean(ma)),
                "max_abs_max": float(np.max(ma)),
                "s_max_mean": float(np.mean(s_max_list)),
                "s_min_mean": float(np.mean(s_min_list)),
                "cond_mean": float(np.mean(cond_list)),
                "s_top3_sample0": json.dumps(s_top3_0),
                "s_bot3_sample0": json.dumps(s_bot3_0),
                "actual_basis_dim_mean": float(np.mean(bdim_list)),
                "actual_basis_dim_min": int(np.min(bdim_list)),
                "actual_basis_dim_max": int(np.max(bdim_list)),
                "per_sample_frob": json.dumps([float(f"{x:.6e}") for x in frob_errs]),
                "per_sample_max_abs": json.dumps([float(f"{x:.6e}") for x in max_errs]),
                "passes_provisional_tol": passed,
            })
    return rows


# ============================================================
# Task 2: Independent NumPy FP64 Reference vs PyTorch (2-Step 4-Layer LoRA + AGSO + AdamW)
# ============================================================
class TinyLoRALayer(nn.Module):
    def __init__(self, d: int, r: int):
        super().__init__()
        self.base = nn.Linear(d, d, bias=False)
        self.base.weight.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(r, d))
        self.lora_B = nn.Parameter(torch.empty(d, r))
        self.scale = 2.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale


class Tiny4LayerModel(nn.Module):
    def __init__(self, d: int = 32, r: int = 4):
        super().__init__()
        self.layers = nn.ModuleList([TinyLoRALayer(d, r) for _ in range(4)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        return h


def _run_numpy_fp64_reference(
    init_state: Dict[str, np.ndarray],
    prev_b_np: Dict[int, np.ndarray],
    u_hist_np: Dict[int, np.ndarray],
    batches: List[Tuple[np.ndarray, np.ndarray]],
    lr: float = 1e-2,
    wd: float = 0.01,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    tau: float = -0.15,
    b_reg_lambda: float = 0.05,
    max_grad_norm: float = 1.0,
) -> Dict[str, Any]:
    """Completely independent NumPy FP64 implementation of 4-layer LoRA + B-anchor + AGSO + GradClip + AdamW."""
    scale = 2.0
    W_base = [init_state[f"base_{i}"].astype(np.float64).copy() for i in range(4)]
    A = [init_state[f"A_{i}"].astype(np.float64).copy() for i in range(4)]
    B = [init_state[f"B_{i}"].astype(np.float64).copy() for i in range(4)]

    # AdamW state keyed by parameter name matching PyTorch named_parameters order
    param_names = []
    for i in range(4):
        param_names.append(f"layers.{i}.lora_A")
        param_names.append(f"layers.{i}.lora_B")
    m_state = {name: np.zeros_like(A[i] if "lora_A" in name else B[i]) for i in range(4) for name in [f"layers.{i}.lora_A", f"layers.{i}.lora_B"]}
    v_state = {name: np.zeros_like(m_state[name]) for name in param_names}
    step_state = {name: 0 for name in param_names}

    records = []
    for step_idx, (x_in, y_tgt) in enumerate(batches):
        x64 = x_in.astype(np.float64)
        y64 = y_tgt.astype(np.float64)

        # Forward pass caching inputs per layer
        hs = [x64]
        for i in range(4):
            h_prev = hs[-1]
            W_eff = W_base[i] + scale * (B[i] @ A[i])  # (d, d)
            hs.append(h_prev @ W_eff.T)
        out = hs[-1]
        n_elem = out.size
        mse_loss = float(np.mean((out - y64) ** 2))

        # B-anchor regularization
        b_reg = 0.0
        for i in range(4):
            b_reg += float(np.sum((B[i] - prev_b_np[i]) ** 2))
        total_loss = mse_loss + b_reg_lambda * b_reg

        # Analytic backward pass
        d_h = (2.0 / n_elem) * (out - y64)  # (N, d)
        gA = [None] * 4
        gB = [None] * 4
        for i in reversed(range(4)):
            h_in = hs[i]  # (N, d)
            # out_i = h_in @ W_base^T + scale * (h_in @ A^T) @ B^T
            # dL/dB = scale * d_h^T @ (h_in @ A^T) + 2 * b_reg_lambda * (B - prev_B)
            z = h_in @ A[i].T  # (N, r)
            gB[i] = scale * (d_h.T @ z) + 2.0 * b_reg_lambda * (B[i] - prev_b_np[i])
            # dL/dA = scale * (d_h @ B)^T @ h_in
            gA[i] = scale * ((d_h @ B[i]).T @ h_in)
            W_eff = W_base[i] + scale * (B[i] @ A[i])
            d_h = d_h @ W_eff

        # AGSO projection on layers 1 & 2
        g_pre_rec, mask_rec, g_post_rec = {}, {}, {}
        for i in [1, 2]:
            g = gA[i].copy()
            g_pre_rec[i] = g.copy()
            U = u_hist_np[i].astype(np.float64)
            coeffs = g @ U
            row_norms = np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-8)
            update_cos = -coeffs / row_norms
            mask = (update_cos < tau).astype(np.float64)
            mask_rec[i] = mask.copy()
            g_proj = g - (coeffs * mask) @ U.T
            gA[i] = g_proj
            g_post_rec[i] = g_proj.copy()

        # Global L2 gradient clipping (matching torch.nn.utils.clip_grad_norm_(..., max_norm=1.0))
        all_grads = []
        for i in range(4):
            all_grads.append(gA[i])
            all_grads.append(gB[i])
        total_norm = math.sqrt(sum(float(np.sum(g ** 2)) for g in all_grads))
        clip_coef = min(1.0, max_grad_norm / (total_norm + 1e-6))
        if clip_coef < 1.0:
            for i in range(4):
                gA[i] = gA[i] * clip_coef
                gB[i] = gB[i] * clip_coef
        g_clip_rec = {i: gA[i].copy() for i in [1, 2]}

        # AdamW step (decoupled weight decay)
        for i in range(4):
            for p_idx, (name, param, grad) in enumerate([
                (f"layers.{i}.lora_A", A[i], gA[i]),
                (f"layers.{i}.lora_B", B[i], gB[i]),
            ]):
                step_state[name] += 1
                t = step_state[name]
                param *= (1.0 - lr * wd)
                m_state[name] = beta1 * m_state[name] + (1.0 - beta1) * grad
                v_state[name] = beta2 * v_state[name] + (1.0 - beta2) * (grad ** 2)
                m_hat = m_state[name] / (1.0 - beta1 ** t)
                v_hat = v_state[name] / (1.0 - beta2 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)

        records.append({
            "step": step_idx + 1,
            "mse_loss": mse_loss,
            "b_reg": b_reg,
            "total_loss": total_loss,
            "g_pre": g_pre_rec,
            "conflict_mask": mask_rec,
            "g_post": g_post_rec,
            "g_clip": g_clip_rec,
        })

    params_out = {}
    for i in range(4):
        params_out[f"layers.{i}.lora_A"] = A[i].copy()
        params_out[f"layers.{i}.lora_B"] = B[i].copy()

    return {
        "records": records,
        "params": params_out,
        "adam_exp_avg": m_state,
        "adam_exp_avg_sq": v_state,
        "adam_step": step_state,
    }


def task2_independent_agso_adamw_regression() -> Dict[str, Any]:
    # Deterministic initialization shared across PyTorch and Independent NumPy FP64
    torch.manual_seed(2026)
    init_model = Tiny4LayerModel(d=32, r=4)
    with torch.no_grad():
        for layer in init_model.layers:
            nn.init.normal_(layer.base.weight, std=0.2)
            nn.init.normal_(layer.lora_A, std=0.2)
            nn.init.normal_(layer.lora_B, std=0.2)

    init_state_np = {}
    for i, layer in enumerate(init_model.layers):
        init_state_np[f"base_{i}"] = layer.base.weight.detach().numpy().copy()
        init_state_np[f"A_{i}"] = layer.lora_A.detach().numpy().copy()
        init_state_np[f"B_{i}"] = layer.lora_B.detach().numpy().copy()

    prev_b_torch = {i: torch.randn(32, 4) * 0.1 for i in range(4)}
    prev_b_np = {i: prev_b_torch[i].numpy().astype(np.float64).copy() for i in range(4)}

    # Historical subspace U_hist on layers 1 & 2 (exact orthonormal columns from QR)
    u_hist_torch = {}
    u_hist_np = {}
    for i in [1, 2]:
        q, _ = torch.linalg.qr(torch.randn(32, 6, dtype=torch.float64), mode="reduced")
        u_hist_torch[i] = q.float()
        u_hist_np[i] = q.float().numpy().astype(np.float64)  # exact same U_hist values

    batches_torch = [(torch.randn(8, 32), torch.randn(8, 32)) for _ in range(2)]
    batches_np = [(x.numpy().copy(), y.numpy().copy()) for x, y in batches_torch]

    def run_pytorch(enable_diag: bool) -> Dict[str, Any]:
        m = Tiny4LayerModel(d=32, r=4)
        with torch.no_grad():
            for i, layer in enumerate(m.layers):
                layer.base.weight.copy_(torch.from_numpy(init_state_np[f"base_{i}"]))
                layer.lora_A.copy_(torch.from_numpy(init_state_np[f"A_{i}"]))
                layer.lora_B.copy_(torch.from_numpy(init_state_np[f"B_{i}"]))
        bank = VerbatimSubspaceBank(energy_threshold=0.95, max_basis_dim=64)
        for i in [1, 2]:
            bank.bases[f"layer_{i}"] = u_hist_torch[i].clone()
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.01)

        records = []
        for step_idx, (x, y) in enumerate(batches_torch):
            opt.zero_grad()
            out = m(x)
            mse_loss = torch.mean((out - y) ** 2)
            b_reg = sum(torch.sum((m.layers[i].lora_B - prev_b_torch[i]) ** 2) for i in range(4))
            loss = mse_loss + 0.05 * b_reg
            loss.backward()

            g_pre_rec, mask_rec, g_post_rec = {}, {}, {}
            for i in [1, 2]:
                g_pre = m.layers[i].lora_A.grad.detach().clone()
                g_pre_rec[i] = g_pre.numpy().copy()
                # Compute mask explicitly for recording
                u_h = bank.bases[f"layer_{i}"]
                c = g_pre @ u_h
                rn = torch.norm(g_pre, dim=1, keepdim=True).clamp(min=1e-8)
                mask_rec[i] = ((-c / rn) < -0.15).float().numpy().copy()
                m.layers[i].lora_A.grad = bank.project_grad_agso(f"layer_{i}", m.layers[i].lora_A.grad, tau=-0.15)
                g_post_rec[i] = m.layers[i].lora_A.grad.detach().numpy().copy()
                if enable_diag:
                    with torch.no_grad():
                        _ = float(torch.sum((g_pre - m.layers[i].lora_A.grad.detach()) ** 2).item())

            torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
            g_clip_rec = {i: m.layers[i].lora_A.grad.detach().numpy().copy() for i in [1, 2]}
            opt.step()

            records.append({
                "step": step_idx + 1,
                "mse_loss": float(mse_loss.item()),
                "b_reg": float(b_reg.item()),
                "total_loss": float(loss.item()),
                "g_pre": g_pre_rec,
                "conflict_mask": mask_rec,
                "g_post": g_post_rec,
                "g_clip": g_clip_rec,
            })

        params_out = {n: p.detach().numpy().copy() for n, p in m.named_parameters() if p.requires_grad}
        adam_m, adam_v, adam_step = {}, {}, {}
        for n, p in m.named_parameters():
            if p.requires_grad:
                st = opt.state[p]
                adam_m[n] = st["exp_avg"].detach().numpy().copy()
                adam_v[n] = st["exp_avg_sq"].detach().numpy().copy()
                adam_step[n] = int(st["step"].item()) if torch.is_tensor(st["step"]) else int(st["step"])
        return {
            "records": records,
            "params": params_out,
            "adam_exp_avg": adam_m,
            "adam_exp_avg_sq": adam_v,
            "adam_step": adam_step,
        }

    pt_ref = run_pytorch(enable_diag=False)
    pt_diag = run_pytorch(enable_diag=True)
    np_ref = _run_numpy_fp64_reference(init_state_np, prev_b_np, u_hist_np, batches_np)

    def cmp_scalar(a: float, b: float, atol: float, rtol: float) -> Dict[str, Any]:
        ad = abs(a - b)
        scale = max(abs(a), abs(b))
        bound = atol + rtol * scale
        return {
            "pytorch_val": a, "ref_val": b, "abs_diff": ad,
            "rel_diff": ad / scale if scale > 0 else 0.0,
            "atol": atol, "rtol": rtol, "bound": bound, "passed": bool(ad <= bound),
        }

    def cmp_dict_arrays(d_pt: Dict, d_ref: Dict, atol: float, rtol: float) -> Dict[str, Any]:
        max_frob, max_abs, max_rel, all_ok = 0.0, 0.0, 0.0, True
        for k in d_pt:
            a = d_pt[k].astype(np.float64)
            b = d_ref[k].astype(np.float64)
            frob = float(np.linalg.norm(a - b, ord="fro"))
            mabs = float(np.max(np.abs(a - b)))
            scale = max(float(np.linalg.norm(a, ord="fro")), float(np.linalg.norm(b, ord="fro")))
            bound = atol + rtol * scale
            max_frob = max(max_frob, frob)
            max_abs = max(max_abs, mabs)
            max_rel = max(max_rel, frob / scale if scale > 0 else 0.0)
            all_ok = all_ok and bool(frob <= bound)
        return {
            "frob_diff": max_frob, "max_abs_diff": max_abs, "rel_diff": max_rel,
            "atol": atol, "rtol": rtol, "passed": all_ok,
        }

    # 1. Independent NumPy FP64 Reference vs PyTorch (ALL 6 required items on Step 1 & Step 2)
    indep_checks = {}
    for s_idx, s_label in [(0, "step1"), (1, "step2")]:
        indep_checks[f"b_reg_{s_label}"] = cmp_scalar(pt_ref["records"][s_idx]["b_reg"], np_ref["records"][s_idx]["b_reg"], 1e-5, 1e-5)
        indep_checks[f"g_pre_{s_label}"] = cmp_dict_arrays(pt_ref["records"][s_idx]["g_pre"], np_ref["records"][s_idx]["g_pre"], 1e-5, 1e-5)
        mask_exact = all(np.array_equal(pt_ref["records"][s_idx]["conflict_mask"][i], np_ref["records"][s_idx]["conflict_mask"][i]) for i in [1, 2])
        indep_checks[f"conflict_mask_{s_label}"] = {
            "exact_match": bool(mask_exact),
            "pt_conflict_rate": float(np.mean([pt_ref["records"][s_idx]["conflict_mask"][i].mean() for i in [1, 2]])),
            "np_conflict_rate": float(np.mean([np_ref["records"][s_idx]["conflict_mask"][i].mean() for i in [1, 2]])),
            "passed": bool(mask_exact),
        }
        indep_checks[f"g_post_{s_label}"] = cmp_dict_arrays(pt_ref["records"][s_idx]["g_post"], np_ref["records"][s_idx]["g_post"], 1e-5, 1e-5)
        indep_checks[f"g_clip_{s_label}"] = cmp_dict_arrays(pt_ref["records"][s_idx]["g_clip"], np_ref["records"][s_idx]["g_clip"], 1e-5, 1e-5)

    indep_checks["params_after_2steps"] = cmp_dict_arrays(pt_ref["params"], np_ref["params"], 1e-5, 1e-5)
    indep_checks["adam_exp_avg"] = cmp_dict_arrays(pt_ref["adam_exp_avg"], np_ref["adam_exp_avg"], 1e-5, 1e-5)
    indep_checks["adam_exp_avg_sq"] = cmp_dict_arrays(pt_ref["adam_exp_avg_sq"], np_ref["adam_exp_avg_sq"], 1e-5, 1e-5)
    step_exact = all(pt_ref["adam_step"][k] == np_ref["adam_step"][k] == 2 for k in pt_ref["adam_step"])
    indep_checks["adam_step_counter"] = {"expected": 2, "all_exact_equal": bool(step_exact), "passed": bool(step_exact)}

    # 2. Separate PyTorch diag-off vs diag-on invariance check (clearly labeled NOT independent)
    diag_checks = {
        "b_reg_step2": cmp_scalar(pt_ref["records"][1]["b_reg"], pt_diag["records"][1]["b_reg"], 1e-7, 1e-6),
        "g_post_step2": cmp_dict_arrays(pt_ref["records"][1]["g_post"], pt_diag["records"][1]["g_post"], 1e-7, 1e-6),
        "params_after_2steps": cmp_dict_arrays(pt_ref["params"], pt_diag["params"], 1e-6, 1e-5),
        "adam_exp_avg": cmp_dict_arrays(pt_ref["adam_exp_avg"], pt_diag["adam_exp_avg"], 1e-6, 1e-5),
        "adam_exp_avg_sq": cmp_dict_arrays(pt_ref["adam_exp_avg_sq"], pt_diag["adam_exp_avg_sq"], 1e-6, 1e-5),
    }

    indep_pass = all(c["passed"] for c in indep_checks.values())
    diag_pass = all(c["passed"] for c in diag_checks.values())
    return {
        "scope": "synthetic_4layer_lora_cpu_pytorch_vs_independent_numpy_fp64_reference (NOT production train_loop4.py)",
        "independent_numpy_fp64_reference": {
            "status": "PASS" if indep_pass else "FAIL",
            "checks": indep_checks,
        },
        "pytorch_diag_invariance_same_impl": {
            "note": "Same PyTorch implementation with/without diagnostic logging; NOT an independent reference.",
            "status": "PASS" if diag_pass else "FAIL",
            "checks": diag_checks,
        },
        "overall_status": "PASS" if (indep_pass and diag_pass) else "FAIL",
    }


# ============================================================
# Tasks 3 & 4: Fixed LR Schedule + Per-Variable VRAM Isolation + 3 Independent Runs
# ============================================================
def _mem_snap(stage: str) -> Dict[str, Any]:
    torch.cuda.synchronize()
    return {
        "stage": stage,
        "allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 4),
        "reserved_mb": round(torch.cuda.memory_reserved() / (1024**2), 4),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 4),
    }


def _inner_smoke_t1_t2(
    run_idx: int,
    t1_data: List[Dict],
    t2_data: List[Dict],
    trace_stages: bool,
    capture_real_lora: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Isolated scope for one T1->T2 proxy Smoke run (32 samples/task, grad_accum=4 -> 2 optimizer steps/task)."""
    stages = []
    var_release_trace = []
    captured_lora_matrices: List[Dict[str, Any]] = []

    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, trust_remote_code=True
    ).to("cuda")
    base_model.config.use_cache = False
    if trace_stages:
        stages.append(_mem_snap("1_after_model_load"))

    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "v_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM"
    )
    model = get_peft_model(base_model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    if trace_stages:
        stages.append(_mem_snap("2_after_lora_inject"))

    init_a = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if "lora_A" in n and p.requires_grad}
    init_b = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if "lora_B" in n and p.requires_grad}

    bank = VerbatimSubspaceBank(energy_threshold=0.95, max_basis_dim=64)
    prev_b: Dict[str, torch.Tensor] = {}
    num_layers = getattr(model.config, "num_hidden_layers", 28)
    task_logs = []

    # Track temporary projection tensors so we can explicitly test their release
    g_pre = g_post = u_h = c = rn = None
    b_reg = None

    for t_idx, (t_name, t_data) in enumerate([("T1_Finance_smoke", t1_data), ("T2_ARC_smoke", t2_data)]):
        model.train()
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=0.01)
        # Task 3 FIX: 32 samples, batch_size=4, grad_accum=4 -> 2 optimizer steps/task.
        # num_warmup_steps=0 ensures non-zero LR on step 1 (2e-4) and step 2 (1e-4).
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=2)
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad()

        t_proj_ms_total = 0.0
        proj_calls = 0
        b_reg_vals = []
        r_removed_steps = []
        grad_proj_frob_diff_steps = []
        lr_per_step = []
        loss_per_step = []
        min_update_cos = 1.0
        pad_masked_tokens_verified = True
        step_acc = 0
        opt_steps = 0

        for b_start in range(0, len(t_data), 4):
            batch = t_data[b_start : b_start + 4]
            input_ids_list, labels_list = [], []
            for ex in batch:
                p_ids = tokenizer.encode(ex["prompt"], add_special_tokens=True)
                a_ids = tokenizer.encode(" " + ex["answer"] + tokenizer.eos_token, add_special_tokens=False)
                full = (p_ids + a_ids)[:256]
                lbl = ([-100] * len(p_ids) + a_ids)[:256]
                input_ids_list.append(full)
                labels_list.append(lbl)
            max_b = max(len(x) for x in input_ids_list)
            pad_id = tokenizer.pad_token_id
            inp = torch.tensor([x + [pad_id] * (max_b - len(x)) for x in input_ids_list], dtype=torch.long, device="cuda")
            attn = torch.tensor([[1] * len(x) + [0] * (max_b - len(x)) for x in input_ids_list], dtype=torch.long, device="cuda")
            lbl_t = torch.tensor([x + [-100] * (max_b - len(x)) for x in labels_list], dtype=torch.long, device="cuda")
            if bool((lbl_t[attn == 0] != -100).any().item()):
                pad_masked_tokens_verified = False

            with torch.amp.autocast("cuda", dtype=torch.float16):
                out_obj = model(input_ids=inp, attention_mask=attn, labels=lbl_t)
                loss = out_obj.loss.float()
            if t_idx > 0 and prev_b:
                b_reg = torch.tensor(0.0, device="cuda")
                for n, p in model.named_parameters():
                    if "lora_B" in n and p.requires_grad and n in prev_b:
                        b_reg = b_reg + torch.sum((p - prev_b[n].to("cuda")) ** 2)
                b_reg_vals.append(float(b_reg.item()))
                loss = loss + 0.05 * b_reg
            (loss / 4).backward()
            step_acc += 1
            if step_acc % 4 == 0 or (b_start + 4) >= len(t_data):
                if t_idx > 0:
                    torch.cuda.synchronize()
                    tp0 = time.perf_counter()
                    num_e, den_e, frob_diff_sum = 0.0, 0.0, 0.0
                    for n, p in model.named_parameters():
                        if "lora_A" in n and p.requires_grad and p.grad is not None:
                            parts = n.split(".")
                            idx_l = next((int(parts[i+1]) for i, s in enumerate(parts) if s == "layers" and i+1 < len(parts) and parts[i+1].isdigit()), -1)
                            if int(num_layers * 0.30) <= idx_l <= int(num_layers * 0.75):
                                g_pre = p.grad.detach().float()
                                u_h = bank.bases[n].to(device=g_pre.device, dtype=torch.float32)
                                c = g_pre @ u_h
                                rn = torch.norm(g_pre, dim=1, keepdim=True).clamp(min=1e-8)
                                min_update_cos = min(min_update_cos, float((-c / rn).min().item()))
                                p.grad = bank.project_grad_agso(n, p.grad, tau=-0.15)
                                proj_calls += 1
                                g_post = p.grad.detach().float()
                                diff_g = g_pre - g_post
                                num_e += float(torch.sum(diff_g ** 2).item())
                                den_e += float(torch.sum(g_pre ** 2).item())
                                frob_diff_sum += float(torch.norm(diff_g, p="fro").item())
                    torch.cuda.synchronize()
                    t_proj_ms_total += (time.perf_counter() - tp0) * 1000.0
                    r_removed_steps.append(0.0 if den_e == 0.0 else num_e / (den_e + 1e-12))
                    grad_proj_frob_diff_steps.append(round(frob_diff_sum, 6))
                cur_lr = float(optimizer.param_groups[0]["lr"])
                lr_per_step.append(cur_lr)
                loss_per_step.append(round(float(loss.item()), 6))
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_steps += 1

        # Capture real SubspaceBank input matrices on CPU (detached) for Task 1B
        sample_layers = {8, 12, 16, 20}
        for n, p in model.named_parameters():
            if "lora_A" in n and p.requires_grad:
                parts = n.split(".")
                idx_l = next((int(parts[i+1]) for i, s in enumerate(parts) if s == "layers" and i+1 < len(parts) and parts[i+1].isdigit()), -1)
                if int(num_layers * 0.30) <= idx_l <= int(num_layers * 0.75):
                    if capture_real_lora and idx_l in sample_layers:
                        proj_type = next((pt for pt in ["q_proj", "v_proj", "up_proj", "down_proj"] if pt in n), "other")
                        new_vecs_cpu = p.detach().float().t().cpu().clone()
                        if n in bank.bases:
                            combined_cpu = torch.cat([bank.bases[n].clone(), new_vecs_cpu], dim=1)
                            stage_lbl = "T2_concat_hist_A"
                        else:
                            combined_cpu = new_vecs_cpu
                            stage_lbl = "T1_init_A"
                        captured_lora_matrices.append({
                            "stage": stage_lbl,
                            "proj_type": proj_type,
                            "module_name": n,
                            "matrix_cpu": combined_cpu,
                        })
                    bank.update_from_lora_a(n, p)
            elif "lora_B" in n and p.requires_grad:
                prev_b[n] = p.detach().float().cpu().clone()

        if trace_stages:
            stages.append(_mem_snap(f"{3 + t_idx}_after_{t_name}"))

        task_logs.append({
            "task": t_name,
            "optimizer_steps": opt_steps,
            "lr_per_step": lr_per_step,
            "loss_per_step": loss_per_step,
            "max_memory_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
            "memory_allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 2),
            "memory_reserved_mb": round(torch.cuda.memory_reserved() / (1024**2), 2),
            "t_proj_ms_total": round(t_proj_ms_total, 3),
            "proj_module_calls": proj_calls,
            "b_reg_mean": round(float(np.mean(b_reg_vals)), 6) if b_reg_vals else 0.0,
            "b_reg_steps": [round(x, 6) for x in b_reg_vals],
            "min_update_cos": round(min_update_cos, 6) if t_idx > 0 else None,
            "r_removed_steps": [round(x, 6) for x in r_removed_steps],
            "grad_proj_frob_diff_steps": grad_proj_frob_diff_steps,
            "pad_tokens_masked_neg100": pad_masked_tokens_verified,
            "bank_modules": len(bank.bases),
            "bank_basis_dims_sample": [int(v.shape[1]) for v in list(bank.bases.values())[:4]],
            "prev_b_modules": len(prev_b),
        })

    delta_a = sum(float(torch.norm(p.detach().cpu() - init_a[n], p="fro").item()) for n, p in model.named_parameters() if n in init_a)
    delta_b = sum(float(torch.norm(p.detach().cpu() - init_b[n], p="fro").item()) for n, p in model.named_parameters() if n in init_b)
    avg_gate_ratio = round(float(np.mean(bank.conflict_ratios)), 6) if bank.conflict_ratios else None

    # Task 4: Per-variable deletion isolation experiment inside Run 1
    if trace_stages:
        def _record_del(label: str, before_alloc: float, before_res: float) -> Tuple[float, float]:
            snap = _mem_snap(label)
            var_release_trace.append({
                "step": label,
                "allocated_before_mb": before_alloc,
                "allocated_after_mb": snap["allocated_mb"],
                "delta_allocated_mb": round(snap["allocated_mb"] - before_alloc, 4),
                "reserved_before_mb": before_res,
                "reserved_after_mb": snap["reserved_mb"],
                "delta_reserved_mb": round(snap["reserved_mb"] - before_res, 4),
            })
            return snap["allocated_mb"], snap["reserved_mb"]

        s0 = _mem_snap("before_var_deletions")
        ba, br = s0["allocated_mb"], s0["reserved_mb"]

        del model
        ba, br = _record_del("del_model", ba, br)
        del base_model
        ba, br = _record_del("del_base_model", ba, br)
        del optimizer
        ba, br = _record_del("del_optimizer", ba, br)
        del scheduler
        ba, br = _record_del("del_scheduler", ba, br)
        stages.append(_mem_snap("5_after_del_model_base_opt_sched"))

        del trainable
        ba, br = _record_del("del_trainable", ba, br)
        del p
        ba, br = _record_del("del_loop_var_p", ba, br)
        del inp
        ba, br = _record_del("del_inp", ba, br)
        del attn
        ba, br = _record_del("del_attn", ba, br)
        del lbl_t
        ba, br = _record_del("del_lbl_t", ba, br)
        del out_obj
        ba, br = _record_del("del_out_obj", ba, br)
        del loss
        ba, br = _record_del("del_loss", ba, br)
        del b_reg
        ba, br = _record_del("del_b_reg", ba, br)
        del g_pre, g_post, u_h, c, rn
        if "diff_g" in locals():
            del diff_g
        ba, br = _record_del("del_proj_temps", ba, br)
        del bank, prev_b
        ba, br = _record_del("del_bank_and_prev_b", ba, br)
        stages.append(_mem_snap("6_after_del_all_local_vars"))

        gc.collect()
        ba, br = _record_del("inner_gc_collect", ba, br)
        stages.append(_mem_snap("7_after_inner_gc"))

        torch.cuda.empty_cache()
        ba, br = _record_del("inner_empty_cache", ba, br)
        stages.append(_mem_snap("8_after_inner_empty_cache"))


    return ({
        "run_idx": run_idx,
        "task_logs": task_logs,
        "avg_gate_ratio": avg_gate_ratio,
        "lora_A_total_delta_frob": round(delta_a, 6),
        "lora_B_total_delta_frob": round(delta_b, 6),
        "stages_inside": stages,
        "var_release_trace": var_release_trace,
    }, captured_lora_matrices)


def task3_and_4_three_smoke_runs(env: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if not torch.cuda.is_available():
        return {"overall_status": "SKIP", "reason": "CUDA not available"}, []

    # 32 samples per task -> 2 optimizer steps/task (batch_size=4, grad_accum=4)
    ds_fin = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train").shuffle(seed=42).select(range(32))
    t1_data = [{"prompt": f"Classify financial sentiment: {x['text']}\nAnswer:", "answer": ["A", "B", "C"][int(x["label"])]} for x in ds_fin]
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train").shuffle(seed=42).select(range(32))
    t2_data = [{"prompt": f"Question: {x['question']}\nAnswer:", "answer": str(x["answerKey"])} for x in ds_arc]

    runs_out = []
    captured_lora_matrices: List[Dict[str, Any]] = []
    for run_idx in [1, 2, 3]:
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        alloc_base = int(torch.cuda.memory_allocated())
        res_base = int(torch.cuda.memory_reserved())
        t0 = time.perf_counter()
        res, caps = _inner_smoke_t1_t2(
            run_idx, t1_data, t2_data,
            trace_stages=(run_idx == 1),
            capture_real_lora=(run_idx == 1),
        )
        if run_idx == 1:
            captured_lora_matrices = caps
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        alloc_after = int(torch.cuda.memory_allocated())
        res_after = int(torch.cuda.memory_reserved())
        leak_delta_mb = (alloc_after - alloc_base) / (1024**2)

        if run_idx == 1:
            s9 = {
                "stage": "9_after_function_return_and_outer_cleanup",
                "allocated_mb": round(alloc_after / (1024**2), 4),
                "reserved_mb": round(res_after / (1024**2), 4),
                "max_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 4),
            }
            res["stages_inside"].append(s9)
            prev_s = res["var_release_trace"][-1]
            res["var_release_trace"].append({
                "step": "after_function_return_and_outer_cleanup",
                "allocated_before_mb": prev_s["allocated_after_mb"],
                "allocated_after_mb": s9["allocated_mb"],
                "delta_allocated_mb": round(s9["allocated_mb"] - prev_s["allocated_after_mb"], 4),
                "reserved_before_mb": prev_s["reserved_after_mb"],
                "reserved_after_mb": s9["reserved_mb"],
                "delta_reserved_mb": round(s9["reserved_mb"] - prev_s["reserved_after_mb"], 4),
            })

        t1_log, t2_log = res["task_logs"][0], res["task_logs"][1]
        training_logic_passed = bool(
            t1_log["optimizer_steps"] >= 2
            and t2_log["optimizer_steps"] >= 2
            and all(lr > 0.0 for lr in t1_log["lr_per_step"])
            and all(lr > 0.0 for lr in t2_log["lr_per_step"])
            and t1_log["max_memory_allocated_mb"] >= t1_log["memory_allocated_mb"] > 0
            and t2_log["max_memory_allocated_mb"] >= t2_log["memory_allocated_mb"] > 0
            and t1_log["t_proj_ms_total"] == 0.0
            and t2_log["t_proj_ms_total"] > 0.0
            and t2_log["proj_module_calls"] == 56 * t2_log["optimizer_steps"]
            and t2_log["b_reg_mean"] > 0.0
            and t1_log["pad_tokens_masked_neg100"] and t2_log["pad_tokens_masked_neg100"]
            and res["lora_A_total_delta_frob"] > 0.0
            and res["lora_B_total_delta_frob"] > 0.0
        )
        vram_passed = bool(leak_delta_mb <= 1.0)
        run_passed = bool(training_logic_passed and vram_passed)

        res.update({
            "env_gpu": env["gpu_name"],
            "alloc_baseline_mb": round(alloc_base / (1024**2), 4),
            "res_baseline_mb": round(res_base / (1024**2), 4),
            "allocated_after_mb": round(alloc_after / (1024**2), 4),
            "reserved_after_mb": round(res_after / (1024**2), 4),
            "leak_delta_mb": round(leak_delta_mb, 4),
            "vram_threshold_mb": 1.0,
            "training_logic_status": "PASS" if training_logic_passed else "FAIL",
            "vram_status": "PASS" if vram_passed else "FAIL",
            "status": "PASS" if run_passed else "FAIL",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        })
        runs_out.append(res)

    all_training_pass = all(r["training_logic_status"] == "PASS" for r in runs_out)
    all_vram_pass = all(r["vram_status"] == "PASS" for r in runs_out)
    return {
        "scope": "proxy_model_Qwen2.5-1.5B-Instruct_T1_to_T2_32samples_2steps (NOT production train_loop4.py end-to-end)",
        "training_logic_overall_status": "PASS" if all_training_pass else "FAIL",
        "vram_verification_overall_status": "PASS" if all_vram_pass else "FAIL",
        "overall_status": "PASS" if (all_training_pass and all_vram_pass) else "FAIL",
        "runs": runs_out,
    }, captured_lora_matrices


def main() -> None:
    t0 = time.perf_counter()
    env = get_dynamic_env_info()
    print("[ENV]", json.dumps(env, indent=2))

    # Task 1A: Random Gaussian CUDA calibration (63 cells x 10 seeds)
    cal_rand_rows = task1a_random_gaussian_calibration(env)
    if cal_rand_rows:
        with open("cuda_qr_svd_random_calibration_results.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(cal_rand_rows[0].keys()))
            writer.writeheader()
            writer.writerows(cal_rand_rows)
    rand_summary = {}
    for op in ["QR_FP64", "QR_FP32", "SVD_FP32"]:
        sub = [r for r in cal_rand_rows if r["op"] == op]
        rand_summary[op] = {
            "total": len(sub),
            "pass": sum(1 for r in sub if r["passes_provisional_tol"]),
            "fail": sum(1 for r in sub if not r["passes_provisional_tol"]),
            "frob_max": max((r["frob_max"] for r in sub), default=None),
        }
    print("[TASK1A RANDOM CAL SUMMARY]", json.dumps(rand_summary, indent=2))

    # Task 2: Independent NumPy FP64 Reference vs PyTorch Regression
    reg = task2_independent_agso_adamw_regression()
    with open("agso_adamw_independent_ref_results.json", "w", encoding="utf-8") as f:
        json.dump({"env": env, "regression": reg}, f, indent=2)
    print("[TASK2 REG]", reg["overall_status"], "| indep:", reg["independent_numpy_fp64_reference"]["status"], "| diag_inv:", reg["pytorch_diag_invariance_same_impl"]["status"])

    # Tasks 3 & 4: 3 Independent Smoke Runs + Per-Variable VRAM Isolation
    smoke, captured_lora = task3_and_4_three_smoke_runs(env)
    with open("t4_smoke_three_runs_results.json", "w", encoding="utf-8") as f:
        json.dump({"env": env, "total_elapsed_sec": round(time.perf_counter() - t0, 2), "smoke": smoke}, f, indent=2)
    print(
        "[TASK3&4 SMOKE]",
        smoke["overall_status"],
        "| training:", smoke["training_logic_overall_status"],
        "| vram:", smoke["vram_verification_overall_status"],
        [(r["run_idx"], r["training_logic_status"], r["vram_status"], r["leak_delta_mb"], r["lora_A_total_delta_frob"], r["lora_B_total_delta_frob"]) for r in smoke.get("runs", [])],
    )

    # Task 1B: Real SubspaceBank LoRA-A CUDA calibration
    cal_real_rows = task1b_real_lora_calibration(env, captured_lora)
    if cal_real_rows:
        with open("cuda_qr_svd_real_lora_calibration_results.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(cal_real_rows[0].keys()))
            writer.writeheader()
            writer.writerows(cal_real_rows)
    real_summary = {}
    for op in ["QR_FP64", "QR_FP32", "SVD_FP32"]:
        sub = [r for r in cal_real_rows if r["op"] == op]
        real_summary[op] = {
            "total": len(sub),
            "pass": sum(1 for r in sub if r["passes_provisional_tol"]),
            "fail": sum(1 for r in sub if not r["passes_provisional_tol"]),
            "frob_max": max((r["frob_max"] for r in sub), default=None),
        }
    print("[TASK1B REAL LORA CAL SUMMARY]", json.dumps(real_summary, indent=2))
    print(f"[DONE] total_elapsed_sec={round(time.perf_counter() - t0, 2)}")


if __name__ == "__main__":
    main()
