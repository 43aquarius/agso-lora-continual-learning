"""Phase 2.3.4: Basis Numerical Validity & Memory Warm-up Audit on Kaggle Tesla T4.

- Strictly read-only on main, train_loop4.py, paper, historical data, and Phase 2.3.3 outputs.
- 0 formal Phase 2.3 (36-run) GPU experiments executed.
- Strict unchanged thresholds: 1e-5 orthogonality, 1.0 MB VRAM. Never hardcodes PASS/FAIL.
- Implements:
  Task 1: Re-audit Full U vs actual truncated U[:, :k] orthogonality on real LoRA-A matrices
          (T1_init_A k=16, T2_concat_hist_A k=32) and random Gaussian matrices (k=16, 32),
          comparing production FP32 energy k vs FP64 energy k.
  Task 2: Compare SVD stability schemes (A: FP64 SVD -> U[:, :k] -> FP32 vs
          B: FP32 SVD -> U[:, :k] -> FP32 QR) + Raw FP32 SVD baseline on orthogonality,
          basis_dim, projection matrix P=UU^T difference, gradient projection difference,
          GPU latency, and peak allocated/reserved VRAM.
  Task 3: Memory warm-up & independent subprocess audit under strict 1.0 MB threshold:
          3A: Single process warm-up + 3 consecutive T1->T2 Smoke runs.
          3B: 3 independent Python subprocesses, each warm-up + 1 T1->T2 Smoke run.
          Separately tracks cold-start init delta, post-warmup steady delta, and reserved vs allocated.
  Task 4: Real LLM (Qwen2.5-1.5B-Instruct) conflict gating verification with NO gradient tampering
          (128 samples/task, 8 optimizer steps/task on T1 Finance -> T2 ARC), recording full
          update_cos distribution, conflict_mask ratio, gate_ratio, R_removed, grad diff, delta_A/B.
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


def _energy_k_fp32(s: torch.Tensor, energy_threshold: float = 0.95, max_basis_dim: int = 64) -> int:
    s32 = s.float()
    energy = torch.cumsum(s32 ** 2, dim=0) / (torch.sum(s32 ** 2) + 1e-12)
    k = int(torch.searchsorted(energy, torch.tensor(energy_threshold, device=s32.device, dtype=torch.float32)).item()) + 1
    return min(k, max_basis_dim, int(s32.numel()))


def _energy_k_fp64(s: torch.Tensor, energy_threshold: float = 0.95, max_basis_dim: int = 64) -> int:
    s64 = s.double()
    energy = torch.cumsum(s64 ** 2, dim=0) / (torch.sum(s64 ** 2) + 1e-12)
    k = int(torch.searchsorted(energy, torch.tensor(energy_threshold, device=s64.device, dtype=torch.float64)).item()) + 1
    return min(k, max_basis_dim, int(s64.numel()))


def _ortho_err(U: torch.Tensor) -> Tuple[float, float]:
    k = U.shape[1]
    eye = torch.eye(k, device=U.device, dtype=U.dtype)
    diff = (U.t() @ U) - eye
    return float(torch.norm(diff, p="fro").item()), float(torch.max(torch.abs(diff)).item())


def _proj_frob_diff(U1: torch.Tensor, U2: torch.Tensor) -> float:
    """Exact ||U1 U1^T - U2 U2^T||_F computed in FP64 without materializing d_in x d_in."""
    A = U1.double()
    B = U2.double()
    g1 = A.t() @ A
    g2 = B.t() @ B
    c12 = A.t() @ B
    val = float(torch.sum(g1 * g1).item() + torch.sum(g2 * g2).item() - 2.0 * torch.sum(c12 * c12).item())
    return math.sqrt(max(0.0, val))


def _agso_project_tensor(G: torch.Tensor, U: torch.Tensor, tau: float, mode: str) -> torch.Tensor:
    g = G.float()
    u = U.float()
    if mode == "strict":
        return g - (g @ u) @ u.t()
    coeffs = g @ u
    rn = torch.norm(g, dim=1, keepdim=True).clamp(min=1e-8)
    mask = ((-coeffs / rn) < tau).float()
    return g - (coeffs * mask) @ u.t()


# ============================================================
# Helper: Single Scoped T1 -> T2 Proxy Smoke Run
# ============================================================
def _inner_smoke_t1_t2(
    t1_data: List[Dict],
    t2_data: List[Dict],
    num_warmup_steps: int = 0,
    capture_real_lora: bool = False,
    record_cos_dist: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    captured_lora: List[Dict[str, Any]] = []
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, trust_remote_code=True
    ).to("cuda")
    base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "v_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM"
    )
    model = get_peft_model(base_model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    init_a = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if "lora_A" in n and p.requires_grad}
    init_b = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if "lora_B" in n and p.requires_grad}

    bank = VerbatimSubspaceBank(energy_threshold=0.95, max_basis_dim=64)
    prev_b: Dict[str, torch.Tensor] = {}
    num_layers = getattr(model.config, "num_hidden_layers", 28)
    task_logs = []
    peak_alloc_all = 0.0
    peak_res_all = 0.0

    for t_idx, (t_name, t_data) in enumerate([("T1_Finance", t1_data), ("T2_ARC", t2_data)]):
        model.train()
        trainable = [p for p in model.parameters() if p.requires_grad]
        n_opt_steps_total = max(1, math.ceil(len(t_data) / 16))
        optimizer = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=0.01)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=n_opt_steps_total
        )
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad()

        t_proj_ms_total = 0.0
        proj_calls = 0
        b_reg_vals = []
        r_removed_steps = []
        grad_proj_frob_diff_steps = []
        gate_ratio_steps = []
        lr_per_step = []
        loss_per_step = []
        all_update_cos_samples: List[np.ndarray] = []
        min_update_cos = 1.0
        pad_masked_ok = True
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
                pad_masked_ok = False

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
                    step_conflict_ratios = []
                    for n, p in model.named_parameters():
                        if "lora_A" in n and p.requires_grad and p.grad is not None:
                            parts = n.split(".")
                            idx_l = next((int(parts[i+1]) for i, s in enumerate(parts) if s == "layers" and i+1 < len(parts) and parts[i+1].isdigit()), -1)
                            if int(num_layers * 0.30) <= idx_l <= int(num_layers * 0.75):
                                g_pre = p.grad.detach().float()
                                u_h = bank.bases[n].to(device=g_pre.device, dtype=torch.float32)
                                c = g_pre @ u_h
                                rn = torch.norm(g_pre, dim=1, keepdim=True).clamp(min=1e-8)
                                u_cos = -c / rn
                                min_update_cos = min(min_update_cos, float(u_cos.min().item()))
                                step_conflict_ratios.append(float((u_cos < -0.15).float().mean().item()))
                                if record_cos_dist:
                                    all_update_cos_samples.append(u_cos.detach().cpu().numpy().ravel())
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
                    gate_ratio_steps.append(round(float(np.mean(step_conflict_ratios)), 6) if step_conflict_ratios else 0.0)
                cur_lr = float(optimizer.param_groups[0]["lr"])
                lr_per_step.append(cur_lr)
                loss_per_step.append(round(float(loss.item()), 6))
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_steps += 1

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
                        captured_lora.append({
                            "stage": stage_lbl,
                            "proj_type": proj_type,
                            "module_name": n,
                            "matrix_cpu": combined_cpu,
                        })
                    bank.update_from_lora_a(n, p)
            elif "lora_B" in n and p.requires_grad:
                prev_b[n] = p.detach().float().cpu().clone()

        peak_a = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        peak_r = round(torch.cuda.max_memory_reserved() / (1024**2), 2)
        peak_alloc_all = max(peak_alloc_all, peak_a)
        peak_res_all = max(peak_res_all, peak_r)

        cos_dist = None
        if record_cos_dist and all_update_cos_samples:
            arr = np.concatenate(all_update_cos_samples)
            cos_dist = {
                "n_entries": int(arr.size),
                "min": round(float(np.min(arr)), 6),
                "p001": round(float(np.percentile(arr, 0.1)), 6),
                "p01": round(float(np.percentile(arr, 1.0)), 6),
                "p05": round(float(np.percentile(arr, 5.0)), 6),
                "p10": round(float(np.percentile(arr, 10.0)), 6),
                "median": round(float(np.median(arr)), 6),
                "mean": round(float(np.mean(arr)), 6),
                "max": round(float(np.max(arr)), 6),
                "frac_lt_0_00": round(float(np.mean(arr < 0.0)), 6),
                "frac_lt_neg0_05": round(float(np.mean(arr < -0.05)), 6),
                "frac_lt_neg0_10": round(float(np.mean(arr < -0.10)), 6),
                "frac_lt_neg0_15": round(float(np.mean(arr < -0.15)), 6),
                "count_lt_neg0_15": int(np.sum(arr < -0.15)),
            }

        task_logs.append({
            "task": t_name,
            "optimizer_steps": opt_steps,
            "lr_per_step": lr_per_step,
            "loss_per_step": loss_per_step,
            "max_memory_allocated_mb": peak_a,
            "max_memory_reserved_mb": peak_r,
            "t_proj_ms_total": round(t_proj_ms_total, 3),
            "proj_module_calls": proj_calls,
            "b_reg_mean": round(float(np.mean(b_reg_vals)), 6) if b_reg_vals else 0.0,
            "min_update_cos": round(min_update_cos, 6) if t_idx > 0 else None,
            "update_cos_dist": cos_dist,
            "gate_ratio_steps": gate_ratio_steps,
            "r_removed_steps": [round(x, 6) for x in r_removed_steps],
            "grad_proj_frob_diff_steps": grad_proj_frob_diff_steps,
            "pad_tokens_masked_neg100": pad_masked_ok,
        })

    delta_a = sum(float(torch.norm(p.detach().cpu() - init_a[n], p="fro").item()) for n, p in model.named_parameters() if n in init_a)
    delta_b = sum(float(torch.norm(p.detach().cpu() - init_b[n], p="fro").item()) for n, p in model.named_parameters() if n in init_b)
    avg_gate_ratio = round(float(np.mean(bank.conflict_ratios)), 6) if bank.conflict_ratios else 0.0

    return ({
        "task_logs": task_logs,
        "avg_gate_ratio": avg_gate_ratio,
        "lora_A_total_delta_frob": round(delta_a, 6),
        "lora_B_total_delta_frob": round(delta_b, 6),
        "peak_allocated_mb": peak_alloc_all,
        "peak_reserved_mb": peak_res_all,
    }, captured_lora)


# ============================================================
# Task 1: Re-audit Full U vs Truncated U[:, :k] Orthogonality
# ============================================================
def task1_truncated_basis_audit(
    env: Dict[str, Any],
    captured_lora: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    tol = 1e-5

    # 1A. Real LoRA-A matrices (T1_init_A k=16, T2_concat_hist_A k=32)
    for item in captured_lora:
        Z = item["matrix_cpu"].to(device="cuda", dtype=torch.float32)
        d_in, k_cols = int(Z.shape[0]), int(Z.shape[1])
        U, S, _ = torch.linalg.svd(Z, full_matrices=False)
        k_fp32 = _energy_k_fp32(S)
        k_fp64 = _energy_k_fp64(S)
        full_frob, full_max = _ortho_err(U)
        trunc_frob, trunc_max = _ortho_err(U[:, :k_fp32])
        s_cpu = [round(float(x), 6) for x in S.detach().cpu().tolist()]
        s_max, s_min = float(S[0].item()), float(S[-1].item())
        rows.append({
            "input_source": "real_lora_a_subspace_bank",
            "stage": item["stage"],
            "proj_type": item["proj_type"],
            "sample_id": item["module_name"],
            "d_in": d_in,
            "k_cols": k_cols,
            "k_fp32": k_fp32,
            "k_fp64": k_fp64,
            "k_match": bool(k_fp32 == k_fp64),
            "s_max": s_max,
            "s_min": s_min,
            "cond": s_max / max(s_min, 1e-30),
            "s_top3": json.dumps(s_cpu[:3]),
            "s_bot3": json.dumps(s_cpu[-3:]),
            "tol_frob": tol,
            "full_u_frob": full_frob,
            "full_u_max_abs": full_max,
            "full_u_pass": bool(full_frob <= tol),
            "trunc_u_frob": trunc_frob,
            "trunc_u_max_abs": trunc_max,
            "trunc_u_pass": bool(trunc_frob <= tol),
        })

    # 1B. Random Gaussian matrices (d_in in {64, 1536, 8960}, k_cols in {16, 32}, 10 seeds)
    for d_in in [64, 1536, 8960]:
        for k_cols in [16, 32]:
            for s_idx in range(10):
                seed = 80000 + d_in * 10 + k_cols * 100 + s_idx
                g = torch.Generator(device="cuda").manual_seed(seed)
                Z = torch.randn((d_in, k_cols), generator=g, device="cuda", dtype=torch.float32)
                U, S, _ = torch.linalg.svd(Z, full_matrices=False)
                k_fp32 = _energy_k_fp32(S)
                k_fp64 = _energy_k_fp64(S)
                full_frob, full_max = _ortho_err(U)
                trunc_frob, trunc_max = _ortho_err(U[:, :k_fp32])
                s_cpu = [round(float(x), 6) for x in S.detach().cpu().tolist()]
                s_max, s_min = float(S[0].item()), float(S[-1].item())
                rows.append({
                    "input_source": "random_gaussian",
                    "stage": f"rand_k{k_cols}",
                    "proj_type": "gaussian",
                    "sample_id": f"seed_{seed}",
                    "d_in": d_in,
                    "k_cols": k_cols,
                    "k_fp32": k_fp32,
                    "k_fp64": k_fp64,
                    "k_match": bool(k_fp32 == k_fp64),
                    "s_max": s_max,
                    "s_min": s_min,
                    "cond": s_max / max(s_min, 1e-30),
                    "s_top3": json.dumps(s_cpu[:3]),
                    "s_bot3": json.dumps(s_cpu[-3:]),
                    "tol_frob": tol,
                    "full_u_frob": full_frob,
                    "full_u_max_abs": full_max,
                    "full_u_pass": bool(full_frob <= tol),
                    "trunc_u_frob": trunc_frob,
                    "trunc_u_max_abs": trunc_max,
                    "trunc_u_pass": bool(trunc_frob <= tol),
                })
    return rows


# ============================================================
# Task 2: Compare Stability Schemes A (FP64 SVD -> FP32) vs B (FP32 SVD -> Trunc QR)
# ============================================================
def task2_svd_stability_comparison(
    env: Dict[str, Any],
    captured_lora: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    tol = 1e-5

    # Build test matrix pool: all 32 real LoRA-A + 20 random Gaussian (d_in in {1536, 8960}, k in {16, 32}, 5 seeds)
    pool: List[Dict[str, Any]] = []
    for item in captured_lora:
        pool.append({
            "input_source": "real_lora_a_subspace_bank",
            "stage": item["stage"],
            "proj_type": item["proj_type"],
            "sample_id": item["module_name"],
            "Z_cpu": item["matrix_cpu"],
        })
    for d_in in [1536, 8960]:
        for k_cols in [16, 32]:
            for s_idx in range(5):
                seed = 90000 + d_in * 10 + k_cols * 100 + s_idx
                g = torch.Generator().manual_seed(seed)
                pool.append({
                    "input_source": "random_gaussian",
                    "stage": f"rand_k{k_cols}",
                    "proj_type": "gaussian",
                    "sample_id": f"seed_{seed}",
                    "Z_cpu": torch.randn((d_in, k_cols), generator=g, dtype=torch.float32),
                })

    for idx, item in enumerate(pool):
        Z32 = item["Z_cpu"].to(device="cuda", dtype=torch.float32)
        d_in, k_cols = int(Z32.shape[0]), int(Z32.shape[1])

        # Deterministic test gradient G (16, d_in) with tau=0.0 (guarantees active conflict gating) & strict mode
        gg = torch.Generator(device="cuda").manual_seed(5000 + idx)
        G_test = torch.randn((16, d_in), generator=gg, device="cuda", dtype=torch.float32)

        def _time_and_mem(fn):
            # 1 warmup + 5 timed runs
            _ = fn()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            res = None
            for _ in range(5):
                res = fn()
            torch.cuda.synchronize()
            ms = ((time.perf_counter() - t0) * 1000.0) / 5.0
            peak_a = round(torch.cuda.max_memory_allocated() / (1024**2), 3)
            peak_r = round(torch.cuda.max_memory_reserved() / (1024**2), 3)
            return res, round(ms, 4), peak_a, peak_r

        # Baseline: Raw FP32 SVD truncated
        def _run_raw():
            u, s, _ = torch.linalg.svd(Z32, full_matrices=False)
            k = _energy_k_fp32(s)
            return u[:, :k], k

        # Scheme A: FP64 SVD -> energy k -> U[:, :k] -> cast FP32
        def _run_scheme_a():
            u64, s64, _ = torch.linalg.svd(Z32.double(), full_matrices=False)
            k = _energy_k_fp64(s64)
            return u64[:, :k].float(), u64[:, :k], k

        # Scheme B: FP32 SVD -> energy k -> U[:, :k] -> FP32 QR
        def _run_scheme_b():
            u32, s32, _ = torch.linalg.svd(Z32, full_matrices=False)
            k = _energy_k_fp32(s32)
            q, _ = torch.linalg.qr(u32[:, :k], mode="reduced")
            return q, k

        (U_raw, k_raw), ms_raw, pa_raw, pr_raw = _time_and_mem(_run_raw)
        (U_A, U_A64, k_A), ms_A, pa_A, pr_A = _time_and_mem(_run_scheme_a)
        (U_B, k_B), ms_B, pa_B, pr_B = _time_and_mem(_run_scheme_b)

        raw_frob, raw_max = _ortho_err(U_raw)
        A64_frob, _ = _ortho_err(U_A64)
        A_frob, A_max = _ortho_err(U_A)
        B_frob, B_max = _ortho_err(U_B)

        # Projection matrix P = U U^T differences
        pdiff_A_vs_raw = _proj_frob_diff(U_A, U_raw)
        pdiff_B_vs_raw = _proj_frob_diff(U_B, U_raw)
        pdiff_A_vs_B = _proj_frob_diff(U_A, U_B)

        # Gradient projection differences (strict and agso tau=0.0)
        g_raw_strict = _agso_project_tensor(G_test, U_raw, 0.0, "strict")
        g_A_strict = _agso_project_tensor(G_test, U_A, 0.0, "strict")
        g_B_strict = _agso_project_tensor(G_test, U_B, 0.0, "strict")
        gdiff_strict_A_raw = float(torch.norm(g_A_strict - g_raw_strict, p="fro").item())
        gdiff_strict_B_raw = float(torch.norm(g_B_strict - g_raw_strict, p="fro").item())
        gdiff_strict_A_B = float(torch.norm(g_A_strict - g_B_strict, p="fro").item())

        g_raw_agso = _agso_project_tensor(G_test, U_raw, 0.0, "agso")
        g_A_agso = _agso_project_tensor(G_test, U_A, 0.0, "agso")
        g_B_agso = _agso_project_tensor(G_test, U_B, 0.0, "agso")
        gdiff_agso_A_raw = float(torch.norm(g_A_agso - g_raw_agso, p="fro").item())
        gdiff_agso_B_raw = float(torch.norm(g_B_agso - g_raw_agso, p="fro").item())
        gdiff_agso_A_B = float(torch.norm(g_A_agso - g_B_agso, p="fro").item())

        rows.append({
            "input_source": item["input_source"],
            "stage": item["stage"],
            "proj_type": item["proj_type"],
            "sample_id": item["sample_id"],
            "d_in": d_in,
            "k_cols": k_cols,
            "k_raw": k_raw,
            "k_A_fp64_svd": k_A,
            "k_B_fp32_svd_qr": k_B,
            "k_all_equal": bool(k_raw == k_A == k_B),
            "raw_trunc_frob": raw_frob,
            "raw_trunc_pass": bool(raw_frob <= tol),
            "A_fp64_precast_frob": A64_frob,
            "A_fp32_frob": A_frob,
            "A_fp32_max_abs": A_max,
            "A_pass": bool(A_frob <= tol),
            "B_fp32_frob": B_frob,
            "B_fp32_max_abs": B_max,
            "B_pass": bool(B_frob <= tol),
            "P_diff_A_vs_raw": pdiff_A_vs_raw,
            "P_diff_B_vs_raw": pdiff_B_vs_raw,
            "P_diff_A_vs_B": pdiff_A_vs_B,
            "g_diff_strict_A_vs_raw": gdiff_strict_A_raw,
            "g_diff_strict_B_vs_raw": gdiff_strict_B_raw,
            "g_diff_strict_A_vs_B": gdiff_strict_A_B,
            "g_diff_agso_A_vs_raw": gdiff_agso_A_raw,
            "g_diff_agso_B_vs_raw": gdiff_agso_B_raw,
            "g_diff_agso_A_vs_B": gdiff_agso_A_B,
            "time_ms_raw": ms_raw,
            "time_ms_A": ms_A,
            "time_ms_B": ms_B,
            "peak_alloc_mb_raw": pa_raw,
            "peak_res_mb_raw": pr_raw,
            "peak_alloc_mb_A": pa_A,
            "peak_res_mb_A": pr_A,
            "peak_alloc_mb_B": pa_B,
            "peak_res_mb_B": pr_B,
        })
    return rows


# ============================================================
# Task 3: Warm-up + 3 Single-Process Runs + 3 Independent Subprocesses
# ============================================================
SUBPROCESS_WORKER_CODE = r'''
import gc, json, math, os, sys, time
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

def run_one_smoke(t1_data, t2_data):
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, trust_remote_code=True).to("cuda")
    base_model.config.use_cache = False
    lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                          target_modules=["q_proj", "v_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(base_model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    peak_a = 0.0
    peak_r = 0.0
    for t_idx, t_data in enumerate([t1_data, t2_data]):
        model.train()
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=0.01)
        sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=0, num_training_steps=2)
        torch.cuda.reset_peak_memory_stats()
        opt.zero_grad()
        step_acc = 0
        for b_start in range(0, len(t_data), 4):
            batch = t_data[b_start:b_start+4]
            inps, lbls = [], []
            for ex in batch:
                p_ids = tokenizer.encode(ex["prompt"], add_special_tokens=True)
                a_ids = tokenizer.encode(" " + ex["answer"] + tokenizer.eos_token, add_special_tokens=False)
                inps.append((p_ids + a_ids)[:256])
                lbls.append(([-100]*len(p_ids) + a_ids)[:256])
            mb = max(len(x) for x in inps)
            pid = tokenizer.pad_token_id
            inp = torch.tensor([x + [pid]*(mb-len(x)) for x in inps], dtype=torch.long, device="cuda")
            attn = torch.tensor([[1]*len(x) + [0]*(mb-len(x)) for x in inps], dtype=torch.long, device="cuda")
            lbl = torch.tensor([x + [-100]*(mb-len(x)) for x in lbls], dtype=torch.long, device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=inp, attention_mask=attn, labels=lbl).loss.float()
            (loss / 4).backward()
            step_acc += 1
            if step_acc % 4 == 0 or (b_start + 4) >= len(t_data):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
        peak_a = max(peak_a, round(torch.cuda.max_memory_allocated() / (1024**2), 2))
        peak_r = max(peak_r, round(torch.cuda.max_memory_reserved() / (1024**2), 2))
    return peak_a, peak_r

def snap():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return (
        round(torch.cuda.memory_allocated() / (1024**2), 4),
        round(torch.cuda.memory_reserved() / (1024**2), 4),
    )

def main():
    proc_idx = int(sys.argv[1])
    out_path = sys.argv[2]
    ds_fin = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train").shuffle(seed=42).select(range(32))
    t1 = [{"prompt": f"Classify financial sentiment: {x['text']}\nAnswer:", "answer": ["A","B","C"][int(x["label"])]} for x in ds_fin]
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train").shuffle(seed=42).select(range(32))
    t2 = [{"prompt": f"Question: {x['question']}\nAnswer:", "answer": str(x["answerKey"])} for x in ds_arc]

    start_a, start_r = snap()
    t0 = time.perf_counter()
    w_pa, w_pr = run_one_smoke(t1, t2)
    post_warm_a, post_warm_r = snap()
    cold_delta_a = round(post_warm_a - start_a, 4)

    r_pa, r_pr = run_one_smoke(t1, t2)
    post_run_a, post_run_r = snap()
    steady_delta_a = round(post_run_a - post_warm_a, 4)
    total_delta_a = round(post_run_a - start_a, 4)

    res = {
        "process_idx": proc_idx,
        "pid": os.getpid(),
        "process_start_alloc_mb": start_a,
        "process_start_res_mb": start_r,
        "post_warmup_alloc_mb": post_warm_a,
        "post_warmup_res_mb": post_warm_r,
        "warmup_peak_alloc_mb": w_pa,
        "warmup_peak_res_mb": w_pr,
        "cold_start_init_delta_alloc_mb": cold_delta_a,
        "cold_start_pass_1mb": bool(cold_delta_a <= 1.0),
        "post_run_alloc_mb": post_run_a,
        "post_run_res_mb": post_run_r,
        "run_peak_alloc_mb": r_pa,
        "run_peak_res_mb": r_pr,
        "steady_delta_alloc_mb": steady_delta_a,
        "steady_delta_res_mb": round(post_run_r - post_warm_r, 4),
        "steady_pass_1mb": bool(steady_delta_a <= 1.0),
        "total_from_start_delta_alloc_mb": total_delta_a,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

if __name__ == "__main__":
    main()
'''


def task3_vram_warmup_and_subprocess_audit(
    t1_32: List[Dict],
    t2_32: List[Dict],
) -> Dict[str, Any]:
    def _clean_snap() -> Tuple[float, float]:
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        return (
            round(torch.cuda.memory_allocated() / (1024**2), 4),
            round(torch.cuda.memory_reserved() / (1024**2), 4),
        )

    # 3A: Single process warm-up + 3 consecutive T1->T2 Smoke runs
    proc_start_a, proc_start_r = _clean_snap()
    t0 = time.perf_counter()
    warm_res, _ = _inner_smoke_t1_t2(t1_32, t2_32, num_warmup_steps=0, capture_real_lora=False, record_cos_dist=False)
    del warm_res
    post_warm_a, post_warm_r = _clean_snap()
    cold_init_delta_a = round(post_warm_a - proc_start_a, 4)

    steady_runs = []
    for r_idx in [1, 2, 3]:
        base_a, base_r = _clean_snap()
        tr0 = time.perf_counter()
        rr, _ = _inner_smoke_t1_t2(t1_32, t2_32, num_warmup_steps=0, capture_real_lora=False, record_cos_dist=False)
        pa, pr = rr["peak_allocated_mb"], rr["peak_reserved_mb"]
        del rr
        end_a, end_r = _clean_snap()
        d_alloc = round(end_a - base_a, 4)
        d_res = round(end_r - base_r, 4)
        steady_runs.append({
            "run_idx": r_idx,
            "alloc_baseline_mb": base_a,
            "res_baseline_mb": base_r,
            "peak_allocated_mb": pa,
            "peak_reserved_mb": pr,
            "allocated_after_mb": end_a,
            "reserved_after_mb": end_r,
            "delta_allocated_mb": d_alloc,
            "delta_reserved_mb": d_res,
            "threshold_mb": 1.0,
            "status": "PASS" if d_alloc <= 1.0 else "FAIL",
            "elapsed_sec": round(time.perf_counter() - tr0, 2),
        })

    # 3B: 3 independent Python subprocesses
    worker_script = "/tmp/phase234_vram_worker.py"
    with open(worker_script, "w", encoding="utf-8") as f:
        f.write(SUBPROCESS_WORKER_CODE)

    subproc_runs = []
    for p_idx in [1, 2, 3]:
        out_p = f"/tmp/phase234_subproc_{p_idx}.json"
        subprocess.run([sys.executable, worker_script, str(p_idx), out_p], check=True)
        with open(out_p, "r", encoding="utf-8") as f:
            subproc_runs.append(json.load(f))

    single_cold_pass = bool(cold_init_delta_a <= 1.0)
    single_steady_pass = all(r["status"] == "PASS" for r in steady_runs)
    subproc_cold_pass = all(r["cold_start_pass_1mb"] for r in subproc_runs)
    subproc_steady_pass = all(r["steady_pass_1mb"] for r in subproc_runs)

    return {
        "threshold_mb": 1.0,
        "single_process": {
            "process_start_alloc_mb": proc_start_a,
            "process_start_res_mb": proc_start_r,
            "post_warmup_alloc_mb": post_warm_a,
            "post_warmup_res_mb": post_warm_r,
            "cold_start_init_delta_alloc_mb": cold_init_delta_a,
            "cold_start_vram_status": "PASS" if single_cold_pass else "FAIL",
            "steady_runs": steady_runs,
            "steady_state_vram_status": "PASS" if single_steady_pass else "FAIL",
        },
        "independent_subprocesses": {
            "runs": subproc_runs,
            "subprocess_cold_start_status": "PASS" if subproc_cold_pass else "FAIL",
            "subprocess_steady_state_status": "PASS" if subproc_steady_pass else "FAIL",
        },
        "summary_verdicts": {
            "cold_start_single_process": "PASS" if single_cold_pass else "FAIL",
            "steady_state_single_process_3runs": "PASS" if single_steady_pass else "FAIL",
            "cold_start_3_independent_subprocesses": "PASS" if subproc_cold_pass else "FAIL",
            "steady_state_3_independent_subprocesses": "PASS" if subproc_steady_pass else "FAIL",
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    env = get_dynamic_env_info()
    print("[ENV]", json.dumps(env, indent=2))

    # Load datasets once (128 samples/task for Task 4; 32 samples/task slice for Task 3)
    ds_fin = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train").shuffle(seed=42).select(range(128))
    t1_128 = [{"prompt": f"Classify financial sentiment: {x['text']}\nAnswer:", "answer": ["A", "B", "C"][int(x["label"])]} for x in ds_fin]
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train").shuffle(seed=42).select(range(128))
    t2_128 = [{"prompt": f"Question: {x['question']}\nAnswer:", "answer": str(x["answerKey"])} for x in ds_arc]

    # Run Task 3 FIRST so single-process cold-start baseline is uncontaminated!
    vram_audit = task3_vram_warmup_and_subprocess_audit(t1_128[:32], t2_128[:32])
    with open("vram_warmup_and_subprocess_audit.json", "w", encoding="utf-8") as f:
        json.dump({"env": env, "vram_audit": vram_audit}, f, indent=2)
    print("[TASK3 VRAM]", json.dumps(vram_audit["summary_verdicts"]))

    # Task 4: Real LLM Conflict Gating Verification (128 samples/task, 8 optimizer steps/task, NO gradient tampering)
    # Also captures real trained LoRA-A matrices on CPU for Task 1 & Task 2!
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    t4_0 = time.perf_counter()
    gating_res, captured_lora = _inner_smoke_t1_t2(
        t1_128, t2_128, num_warmup_steps=1, capture_real_lora=True, record_cos_dist=True
    )
    t2_log = gating_res["task_logs"][1]
    c_dist = t2_log["update_cos_dist"] or {}
    triggered = bool(c_dist.get("count_lt_neg0_15", 0) > 0 and gating_res["avg_gate_ratio"] > 0.0)
    task4_out = {
        "env": env,
        "scope": "proxy_LLM_Qwen2.5-1.5B-Instruct_128samples_8steps_per_task_no_gradient_tampering (NOT production train_loop4.py)",
        "tau": -0.15,
        "conflict_gating_naturally_triggered": triggered,
        "status": "PASS" if triggered else "FAIL_NOT_TRIGGERED",
        "elapsed_sec": round(time.perf_counter() - t4_0, 2),
        "result": gating_res,
    }
    with open("real_llm_conflict_gating_audit.json", "w", encoding="utf-8") as f:
        json.dump(task4_out, f, indent=2)
    print(
        "[TASK4 GATING]", task4_out["status"],
        "| min_cos:", t2_log["min_update_cos"],
        "| avg_gate_ratio:", gating_res["avg_gate_ratio"],
        "| count<-0.15:", c_dist.get("count_lt_neg0_15", 0),
        "| delta_A:", gating_res["lora_A_total_delta_frob"],
        "| delta_B:", gating_res["lora_B_total_delta_frob"],
    )

    # Task 1: Re-audit Full U vs Truncated U[:, :k]
    t1_rows = task1_truncated_basis_audit(env, captured_lora)
    with open("svd_truncated_basis_audit.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(t1_rows[0].keys()))
        writer.writeheader()
        writer.writerows(t1_rows)
    for src in ["real_lora_a_subspace_bank", "random_gaussian"]:
        sub = [r for r in t1_rows if r["input_source"] == src]
        print(
            f"[TASK1 {src}] total={len(sub)}",
            f"full_u_pass={sum(r['full_u_pass'] for r in sub)}/{len(sub)}",
            f"trunc_u_pass={sum(r['trunc_u_pass'] for r in sub)}/{len(sub)}",
            f"k_match={sum(r['k_match'] for r in sub)}/{len(sub)}",
            f"max_full={max(r['full_u_frob'] for r in sub):.3e}",
            f"max_trunc={max(r['trunc_u_frob'] for r in sub):.3e}",
        )

    # Task 2: Compare Stability Schemes A vs B vs Raw FP32 SVD
    t2_rows = task2_svd_stability_comparison(env, captured_lora)
    with open("svd_stability_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(t2_rows[0].keys()))
        writer.writeheader()
        writer.writerows(t2_rows)
    for src in ["real_lora_a_subspace_bank", "random_gaussian"]:
        sub = [r for r in t2_rows if r["input_source"] == src]
        print(
            f"[TASK2 {src}] total={len(sub)}",
            f"raw_pass={sum(r['raw_trunc_pass'] for r in sub)}/{len(sub)}",
            f"A_pass={sum(r['A_pass'] for r in sub)}/{len(sub)}",
            f"B_pass={sum(r['B_pass'] for r in sub)}/{len(sub)}",
            f"k_all_eq={sum(r['k_all_equal'] for r in sub)}/{len(sub)}",
            f"max_A_frob={max(r['A_fp32_frob'] for r in sub):.3e}",
            f"max_B_frob={max(r['B_fp32_frob'] for r in sub):.3e}",
            f"max_Pdiff_AB={max(r['P_diff_A_vs_B'] for r in sub):.3e}",
        )

    print(f"[DONE] total_elapsed_sec={round(time.perf_counter() - t0, 2)}")


if __name__ == "__main__":
    main()
