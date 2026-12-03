"""Phase 2.3.2: Corrected Verification Suite on Kaggle Tesla T4.

- Strictly read-only on main, train_loop4.py, paper, and historical data.
- 0 formal Phase 2.3 (36-run) GPU experiments executed.
- Implements:
  1. True FP64 CUDA QR, true FP32 CUDA QR, and true FP32 CUDA SVD calibration (36 cells x 10 seeds).
  2. Real assertion-based AGSO/AdamW 2-step regression + independent NumPy reference check.
  3. Complete 6-item random seed test (Python, NumPy, Torch CPU, Torch CUDA, cuDNN det/bench).
  4. 9-stage VRAM diagnostic + 2 independent scoped T1->T2 smoke runs with strict 1.0 MB threshold
     and proper -100 label padding + full training logic verification.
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
import traceback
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


# ============================================================
# Task 1: True FP64 CUDA QR, True FP32 CUDA QR, True FP32 CUDA SVD
# ============================================================
def task1_cuda_qr_svd_calibration(env: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not torch.cuda.is_available():
        return rows
    dims = [64, 1536, 8960]
    cols_list = [1, 4, 20, 64]
    n_seeds = 10

    specs = [
        ("QR_FP64", "qr", torch.float64, 1e-11),
        ("QR_FP32", "qr", torch.float32, 1e-5),
        ("SVD_FP32", "svd", torch.float32, 1e-5),
    ]
    for op_label, op_type, dt, prov_tol in specs:
        for d_in in dims:
            for k_cols in cols_list:
                frob_errs, max_errs, s_max_list, s_min_list, seeds = [], [], [], [], []
                for s_idx in range(n_seeds):
                    seed = 60000 + d_in * 10 + k_cols * 100 + s_idx
                    seeds.append(seed)
                    g = torch.Generator(device="cuda").manual_seed(seed)
                    # Generate directly in target dtype (NO FP64->FP32 casting!)
                    Z = torch.randn((d_in, k_cols), generator=g, device="cuda", dtype=dt)
                    if op_type == "qr":
                        Q, _ = torch.linalg.qr(Z, mode="reduced")
                        U = Q
                    else:
                        U, S, _ = torch.linalg.svd(Z, full_matrices=False)
                        s_max_list.append(float(S[0].item()))
                        s_min_list.append(float(S[-1].item()))
                    diff = (U.t() @ U) - torch.eye(k_cols, device="cuda", dtype=dt)
                    frob_errs.append(float(torch.norm(diff, p="fro").item()))
                    max_errs.append(float(torch.max(torch.abs(diff)).item()))

                fa = np.array(frob_errs)
                ma = np.array(max_errs)
                passed = bool(np.all(fa <= prov_tol))
                rows.append({
                    "op": op_label,
                    "device": "CUDA",
                    "gpu_name": env["gpu_name"],
                    "torch": env["torch"],
                    "cuda": env["cuda_version"],
                    "cudnn": env["cudnn_version"],
                    "dtype": "FP64" if dt == torch.float64 else "FP32",
                    "d_in": d_in,
                    "k_cols": k_cols,
                    "n_seeds": n_seeds,
                    "seeds": f"{seeds[0]}..{seeds[-1]}",
                    "provisional_tol_frob": prov_tol,
                    "frob_mean": float(fa.mean()),
                    "frob_p95": float(np.percentile(fa, 95)),
                    "frob_max": float(fa.max()),
                    "max_abs_mean": float(ma.mean()),
                    "max_abs_max": float(ma.max()),
                    "svd_s_max_mean": float(np.mean(s_max_list)) if s_max_list else None,
                    "svd_s_min_mean": float(np.mean(s_min_list)) if s_min_list else None,
                    "per_seed_frob": json.dumps([round(x, 18) for x in frob_errs]),
                    "passes_provisional_tol": passed,
                })
    return rows


# ============================================================
# Task 2: Real Assertion-Based AGSO/AdamW Regression + Independent NumPy Ref
# ============================================================
def task2_agso_adamw_regression() -> Dict[str, Any]:
    def run_2step_cpu(enable_diag: bool) -> Dict[str, Any]:
        torch.manual_seed(42)
        d_in, d_out, r = 32, 32, 4
        lora_A = nn.ParameterList([nn.Parameter(torch.randn(r, d_in) * 0.1) for _ in range(4)])
        lora_B = nn.ParameterList([nn.Parameter(torch.randn(d_out, r) * 0.1) for _ in range(4)])
        prev_B = {i: lora_B[i].detach().clone() * 0.9 for i in range(4)}
        bank = VerbatimSubspaceBank()
        for i in [1, 2, 3]:
            q, _ = torch.linalg.qr(torch.randn(d_in, 4))
            bank.bases[f"layer_{i}"] = q.cpu()
        opt = torch.optim.AdamW(list(lora_A) + list(lora_B), lr=2e-4, weight_decay=0.01)
        x_batches = [torch.randn(4, d_in), torch.randn(4, d_in)]
        y_batches = [torch.randn(4, d_out), torch.randn(4, d_out)]

        step_records = []
        for s_idx in range(2):
            opt.zero_grad()
            h = x_batches[s_idx]
            for i in range(4):
                h = h + (h @ lora_A[i].t()) @ lora_B[i].t()
            ce = ((h - y_batches[s_idx]) ** 2).mean()
            b_reg = sum(torch.sum((lora_B[i] - prev_B[i]) ** 2) for i in range(4))
            loss = ce + 0.05 * b_reg
            loss.backward()
            g_pre = {i: lora_A[i].grad.detach().clone() for i in [1, 2, 3]}
            u_snap = {i: bank.bases[f"layer_{i}"].clone() for i in [1, 2, 3]}
            for i in [1, 2, 3]:
                lora_A[i].grad = bank.project_grad_agso(f"layer_{i}", lora_A[i].grad, tau=-0.15)
            g_post = {i: lora_A[i].grad.detach().clone() for i in [1, 2, 3]}
            if enable_diag:
                with torch.no_grad():
                    _ = sum(float(torch.sum((g_pre[i] - g_post[i]) ** 2)) for i in [1, 2, 3])
            torch.nn.utils.clip_grad_norm_(list(lora_A) + list(lora_B), 1.0)
            g_clip = {i: lora_A[i].grad.detach().clone() for i in [1, 2, 3]}
            opt.step()
            step_records.append({
                "b_reg": float(b_reg.item()),
                "lora_B_pre": {i: lora_B[i].detach().clone() for i in range(4)},
                "prev_B": prev_B,
                "u_snap": u_snap,
                "g_pre": g_pre, "g_post": g_post, "g_clip": g_clip,
            })

        for i in [1, 2, 3]:
            bank.update_from_lora_a(f"layer_{i}", lora_A[i])
        P = {i: bank.bases[f"layer_{i}"] @ bank.bases[f"layer_{i}"].t() for i in [1, 2, 3]}
        adam_state = {
            idx: {
                "step": int(opt.state[p]["step"].item()),
                "exp_avg": opt.state[p]["exp_avg"].detach().clone(),
                "exp_avg_sq": opt.state[p]["exp_avg_sq"].detach().clone(),
            }
            for idx, p in enumerate(list(lora_A) + list(lora_B))
        }
        return {
            "records": step_records,
            "params": [p.detach().clone() for p in list(lora_A) + list(lora_B)],
            "adam_state": adam_state,
            "P": P,
        }

    r_ref = run_2step_cpu(enable_diag=False)
    r_new = run_2step_cpu(enable_diag=True)

    def eval_scalar(a: float, b: float, atol: float, rtol: float) -> Dict[str, Any]:
        diff = abs(a - b)
        scale = max(abs(a), abs(b))
        bound = atol + rtol * scale
        rel = diff / scale if scale > 0 else 0.0
        return {
            "abs_diff": diff, "rel_diff": rel, "bitwise_equal": a == b,
            "atol": atol, "rtol": rtol, "bound": bound, "passed": bool(diff <= bound),
        }

    def eval_tensors(d1, d2, atol: float, rtol: float) -> Dict[str, Any]:
        keys = list(d1.keys()) if isinstance(d1, dict) else list(range(len(d1)))
        max_frob, max_abs, max_rel, all_bit, all_ok = 0.0, 0.0, 0.0, True, True
        for k in keys:
            a, b = d1[k], d2[k]
            frob = float(torch.norm(a - b, p="fro").item())
            mabs = float(torch.max(torch.abs(a - b)).item())
            scale = max(float(torch.norm(a, p="fro").item()), float(torch.norm(b, p="fro").item()))
            bound = atol + rtol * scale
            rel = frob / scale if scale > 0 else 0.0
            max_frob = max(max_frob, frob)
            max_abs = max(max_abs, mabs)
            max_rel = max(max_rel, rel)
            all_bit = all_bit and bool(torch.equal(a, b))
            all_ok = all_ok and bool(frob <= bound)
        return {
            "frob_diff": max_frob, "max_abs_diff": max_abs, "rel_diff": max_rel,
            "bitwise_equal": all_bit, "atol": atol, "rtol": rtol, "passed": all_ok,
        }

    checks = {
        "b_reg_step2": eval_scalar(r_ref["records"][1]["b_reg"], r_new["records"][1]["b_reg"], 1e-7, 1e-6),
        "g_pre_step2": eval_tensors(r_ref["records"][1]["g_pre"], r_new["records"][1]["g_pre"], 1e-7, 1e-6),
        "g_post_step2": eval_tensors(r_ref["records"][1]["g_post"], r_new["records"][1]["g_post"], 1e-7, 1e-6),
        "g_clip_step2": eval_tensors(r_ref["records"][1]["g_clip"], r_new["records"][1]["g_clip"], 1e-7, 1e-6),
        "params_after_2steps": eval_tensors(r_ref["params"], r_new["params"], 1e-6, 1e-5),
        "adam_exp_avg": eval_tensors(
            {k: v["exp_avg"] for k, v in r_ref["adam_state"].items()},
            {k: v["exp_avg"] for k, v in r_new["adam_state"].items()},
            1e-6, 1e-5,
        ),
        "adam_exp_avg_sq": eval_tensors(
            {k: v["exp_avg_sq"] for k, v in r_ref["adam_state"].items()},
            {k: v["exp_avg_sq"] for k, v in r_new["adam_state"].items()},
            1e-6, 1e-5,
        ),
        "adam_step_counter": {
            "expected": 2,
            "all_exact_equal": all(r_ref["adam_state"][k]["step"] == r_new["adam_state"][k]["step"] == 2 for k in r_ref["adam_state"]),
            "passed": all(r_ref["adam_state"][k]["step"] == r_new["adam_state"][k]["step"] == 2 for k in r_ref["adam_state"]),
        },
        "subspace_proj_P": eval_tensors(r_ref["P"], r_new["P"], 1e-6, 1e-6),
    }

    # Independent NumPy reference check for project_grad_agso (step 2, layer 1)
    g_np = r_ref["records"][1]["g_pre"][1].numpy().astype(np.float64)
    u_np = r_ref["records"][1]["u_snap"][1].numpy().astype(np.float64)
    coeffs_np = g_np @ u_np
    rn_np = np.maximum(np.linalg.norm(g_np, axis=1, keepdims=True), 1e-8)
    mask_np = ((-coeffs_np / rn_np) < -0.15).astype(np.float64)
    g_post_np = (g_np - (coeffs_np * mask_np) @ u_np.T).astype(np.float32)
    g_post_torch = r_ref["records"][1]["g_post"][1].numpy()
    indep_frob = float(np.linalg.norm(g_post_torch - g_post_np, ord="fro"))
    indep_scale = max(float(np.linalg.norm(g_post_torch, ord="fro")), float(np.linalg.norm(g_post_np, ord="fro")))
    checks["independent_numpy_ref_proj_step2_l1"] = {
        "frob_diff": indep_frob,
        "max_abs_diff": float(np.max(np.abs(g_post_torch - g_post_np))),
        "rel_diff": indep_frob / indep_scale if indep_scale > 0 else 0.0,
        "bitwise_equal": bool(np.array_equal(g_post_torch, g_post_np)),
        "atol": 1e-6, "rtol": 1e-5,
        "passed": bool(indep_frob <= 1e-6 + 1e-5 * indep_scale),
    }

    overall_pass = all(c["passed"] for c in checks.values())
    return {
        "scope": "synthetic_4layer_lora_cpu_same_process_plus_independent_numpy_ref (NOT production train_loop4.py full regression)",
        "checks": checks,
        "status": "PASS" if overall_pass else "FAIL",
    }


# ============================================================
# Task 3: Complete 6-Item Random Seed Test (incl. CUDA & cuDNN)
# ============================================================
def task3_seed_verification() -> Dict[str, Any]:
    cuda_ok = torch.cuda.is_available()

    def sample_once(seed: int) -> Dict[str, Any]:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if cuda_ok:
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        return {
            "python_random": [random.random() for _ in range(4)],
            "numpy_randn": np.random.randn(4).tolist(),
            "torch_cpu_randn": torch.randn(4).tolist(),
            "torch_cuda_randn": torch.randn(4, device="cuda").cpu().tolist() if cuda_ok else None,
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic) if cuda_ok else None,
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark) if cuda_ok else None,
        }

    run1 = sample_once(1024)
    run2 = sample_once(1024)

    items = {
        "python_random": {"passed": run1["python_random"] == run2["python_random"], "run1": run1["python_random"], "run2": run2["python_random"]},
        "numpy_randn": {"passed": run1["numpy_randn"] == run2["numpy_randn"], "run1": run1["numpy_randn"], "run2": run2["numpy_randn"]},
        "torch_cpu_randn": {"passed": run1["torch_cpu_randn"] == run2["torch_cpu_randn"], "run1": run1["torch_cpu_randn"], "run2": run2["torch_cpu_randn"]},
        "torch_cuda_randn": (
            {"status": "PASS" if run1["torch_cuda_randn"] == run2["torch_cuda_randn"] else "FAIL", "passed": run1["torch_cuda_randn"] == run2["torch_cuda_randn"], "run1": run1["torch_cuda_randn"], "run2": run2["torch_cuda_randn"]}
            if cuda_ok else {"status": "SKIP", "passed": None, "reason": "CUDA unavailable"}
        ),
        "cudnn_deterministic": (
            {"status": "PASS" if (run1["cudnn_deterministic"] is True and run2["cudnn_deterministic"] is True) else "FAIL", "passed": run1["cudnn_deterministic"] is True and run2["cudnn_deterministic"] is True, "value": run1["cudnn_deterministic"]}
            if cuda_ok else {"status": "SKIP", "passed": None, "reason": "CUDA unavailable"}
        ),
        "cudnn_benchmark": (
            {"status": "PASS" if (run1["cudnn_benchmark"] is False and run2["cudnn_benchmark"] is False) else "FAIL", "passed": run1["cudnn_benchmark"] is False and run2["cudnn_benchmark"] is False, "value": run1["cudnn_benchmark"]}
            if cuda_ok else {"status": "SKIP", "passed": None, "reason": "CUDA unavailable"}
        ),
    }

    # Overall FAIL if ANY non-SKIP item failed; SKIP if CUDA missing while CPU passed
    any_fail = any(v["passed"] is False for v in items.values())
    any_skip = any(v["passed"] is None for v in items.values())
    status = "FAIL" if any_fail else ("PARTIAL_SKIP" if any_skip else "PASS")
    return {
        "scope_note": "Verifies RNG sequence reproducibility and cuDNN flags ONLY; does NOT prove full CUDA operator or end-to-end training determinism.",
        "seed": 1024,
        "items": items,
        "status": status,
    }


# ============================================================
# Tasks 4 & 5: 9-Stage VRAM Diagnostic + 2 Independent Scoped Smoke Runs
# ============================================================
def _mem_snap(stage: str) -> Dict[str, Any]:
    torch.cuda.synchronize()
    return {
        "stage": stage,
        "allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 4),
        "reserved_mb": round(torch.cuda.memory_reserved() / (1024**2), 4),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 4),
    }


def _inner_smoke_t1_t2(run_idx: int, t1_data: List[Dict], t2_data: List[Dict], trace_stages: bool) -> Dict[str, Any]:
    """Isolated scope for a single T1->T2 smoke run; all model/optimizer/param refs die on return."""
    stages = []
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

    for t_idx, (t_name, t_data) in enumerate([("T1_Finance_smoke", t1_data), ("T2_ARC_smoke", t2_data)]):
        model.train()
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=0.01)
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=1, num_training_steps=2)
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad()

        t_proj_ms_total = 0.0
        proj_calls = 0
        b_reg_vals = []
        r_removed_steps = []
        min_update_cos = 1.0
        pad_masked_tokens_verified = True
        step_acc = 0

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
            # Verify pad tokens are masked with -100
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
                    num_e, den_e = 0.0, 0.0
                    for n, p in model.named_parameters():
                        if "lora_A" in n and p.requires_grad and p.grad is not None:
                            parts = n.split(".")
                            idx_l = next((int(parts[i+1]) for i, s in enumerate(parts) if s == "layers" and i+1 < len(parts) and parts[i+1].isdigit()), -1)
                            if int(num_layers * 0.30) <= idx_l <= int(num_layers * 0.75):
                                g_pre = p.grad.detach().float()
                                # Also measure min(update_cos) to explain gate_ratio=0
                                u_h = bank.bases[n].to(device=g_pre.device, dtype=torch.float32)
                                c = g_pre @ u_h
                                rn = torch.norm(g_pre, dim=1, keepdim=True).clamp(min=1e-8)
                                min_update_cos = min(min_update_cos, float((-c / rn).min().item()))
                                p.grad = bank.project_grad_agso(n, p.grad, tau=-0.15)
                                proj_calls += 1
                                g_post = p.grad.detach().float()
                                num_e += float(torch.sum((g_pre - g_post) ** 2).item())
                                den_e += float(torch.sum(g_pre ** 2).item())
                    torch.cuda.synchronize()
                    t_proj_ms_total += (time.perf_counter() - tp0) * 1000.0
                    r_removed_steps.append(0.0 if den_e == 0.0 else num_e / (den_e + 1e-12))
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        for n, p in model.named_parameters():
            if "lora_A" in n and p.requires_grad:
                parts = n.split(".")
                idx_l = next((int(parts[i+1]) for i, s in enumerate(parts) if s == "layers" and i+1 < len(parts) and parts[i+1].isdigit()), -1)
                if int(num_layers * 0.30) <= idx_l <= int(num_layers * 0.75):
                    bank.update_from_lora_a(n, p)
            elif "lora_B" in n and p.requires_grad:
                prev_b[n] = p.detach().float().cpu().clone()

        if trace_stages:
            stages.append(_mem_snap(f"{3 + t_idx}_after_{t_name}"))

        task_logs.append({
            "task": t_name,
            "max_memory_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
            "memory_allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 2),
            "memory_reserved_mb": round(torch.cuda.memory_reserved() / (1024**2), 2),
            "t_proj_ms_total": round(t_proj_ms_total, 3),
            "proj_module_calls": proj_calls,
            "b_reg_mean": round(float(np.mean(b_reg_vals)), 6) if b_reg_vals else 0.0,
            "min_update_cos": round(min_update_cos, 6) if t_idx > 0 else None,
            "r_removed_steps": r_removed_steps,
            "pad_tokens_masked_neg100": pad_masked_tokens_verified,
            "bank_modules": len(bank.bases),
            "bank_basis_dims_sample": [int(v.shape[1]) for v in list(bank.bases.values())[:4]],
            "prev_b_modules": len(prev_b),
        })

    delta_a = sum(float(torch.norm(p.detach().cpu() - init_a[n], p="fro").item()) for n, p in model.named_parameters() if n in init_a)
    delta_b = sum(float(torch.norm(p.detach().cpu() - init_b[n], p="fro").item()) for n, p in model.named_parameters() if n in init_b)

    # Diagnostic step-by-step deletion inside function to prove exact culprit of Phase 2.3.1's 54.41 MB
    if trace_stages:
        del model, base_model, optimizer, scheduler
        stages.append(_mem_snap("5_after_del_model_base_opt_sched"))
        del trainable, p, inp, attn, lbl_t, out_obj, loss
        if "b_reg" in locals():
            del b_reg
        stages.append(_mem_snap("6_after_del_trainable_and_loop_vars"))
        gc.collect()
        stages.append(_mem_snap("7_after_inner_gc"))
        torch.cuda.empty_cache()
        stages.append(_mem_snap("8_after_inner_empty_cache"))

    return {
        "run_idx": run_idx,
        "task_logs": task_logs,
        "avg_gate_ratio": round(float(np.mean(bank.conflict_ratios)), 6) if bank.conflict_ratios else None,
        "lora_A_total_delta_frob": round(delta_a, 6),
        "lora_B_total_delta_frob": round(delta_b, 6),
        "stages_inside": stages,
    }


def task4_and_5_two_smoke_runs(env: Dict[str, Any]) -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {"status": "SKIP", "reason": "CUDA not available"}

    ds_fin = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train").shuffle(seed=42).select(range(16))
    t1_data = [{"prompt": f"Classify financial sentiment: {x['text']}\nAnswer:", "answer": ["A", "B", "C"][int(x["label"])]} for x in ds_fin]
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train").shuffle(seed=42).select(range(16))
    t2_data = [{"prompt": f"Question: {x['question']}\nAnswer:", "answer": str(x["answerKey"])} for x in ds_arc]

    runs_out = []
    for run_idx in [1, 2]:
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        alloc_base = int(torch.cuda.memory_allocated())
        res_base = int(torch.cuda.memory_reserved())
        t0 = time.perf_counter()
        res = _inner_smoke_t1_t2(run_idx, t1_data, t2_data, trace_stages=(run_idx == 1))
        # Outer cleanup AFTER inner function returns
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        alloc_after = int(torch.cuda.memory_allocated())
        res_after = int(torch.cuda.memory_reserved())
        leak_delta_mb = (alloc_after - alloc_base) / (1024**2)

        if run_idx == 1:
            res["stages_inside"].append({
                "stage": "9_after_function_return_and_outer_cleanup",
                "allocated_mb": round(alloc_after / (1024**2), 4),
                "reserved_mb": round(res_after / (1024**2), 4),
                "max_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 4),
            })

        t1_log, t2_log = res["task_logs"][0], res["task_logs"][1]
        passed = bool(
            t1_log["max_memory_allocated_mb"] >= t1_log["memory_allocated_mb"] > 0
            and t2_log["max_memory_allocated_mb"] >= t2_log["memory_allocated_mb"] > 0
            and t1_log["t_proj_ms_total"] == 0.0
            and t2_log["t_proj_ms_total"] > 0.0
            and t2_log["proj_module_calls"] == 56
            and t2_log["b_reg_mean"] > 0.0
            and t1_log["pad_tokens_masked_neg100"] and t2_log["pad_tokens_masked_neg100"]
            and res["lora_A_total_delta_frob"] > 0.0
            and res["lora_B_total_delta_frob"] > 0.0
            and leak_delta_mb <= 1.0
        )
        res.update({
            "env_gpu": env["gpu_name"],
            "alloc_baseline_mb": round(alloc_base / (1024**2), 4),
            "res_baseline_mb": round(res_base / (1024**2), 4),
            "allocated_after_mb": round(alloc_after / (1024**2), 4),
            "reserved_after_mb": round(res_after / (1024**2), 4),
            "leak_delta_mb": round(leak_delta_mb, 4),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "status": "PASS" if passed else "FAIL",
        })
        runs_out.append(res)

    return {
        "overall_status": "PASS" if all(r["status"] == "PASS" for r in runs_out) else "FAIL",
        "runs": runs_out,
    }


def main() -> None:
    t0 = time.perf_counter()
    env = get_dynamic_env_info()
    print("[ENV]", json.dumps(env, indent=2))

    cal_rows = task1_cuda_qr_svd_calibration(env)
    with open("cuda_qr_svd_calibration_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(cal_rows[0].keys()))
        writer.writeheader()
        writer.writerows(cal_rows)
    cal_summary = {
        op: {
            "total": sum(1 for r in cal_rows if r["op"] == op),
            "pass": sum(1 for r in cal_rows if r["op"] == op and r["passes_provisional_tol"]),
            "fail": sum(1 for r in cal_rows if r["op"] == op and not r["passes_provisional_tol"]),
            "frob_max": max(r["frob_max"] for r in cal_rows if r["op"] == op),
        }
        for op in ["QR_FP64", "QR_FP32", "SVD_FP32"]
    }
    print("[TASK1 CAL SUMMARY]", json.dumps(cal_summary, indent=2))

    reg = task2_agso_adamw_regression()
    with open("agso_adamw_regression_results.json", "w", encoding="utf-8") as f:
        json.dump({"env": env, "regression": reg}, f, indent=2)
    print("[TASK2 REG]", reg["status"])

    seed_res = task3_seed_verification()
    with open("seed_verification_results.json", "w", encoding="utf-8") as f:
        json.dump({"env": env, "seed_verification": seed_res}, f, indent=2)
    print("[TASK3 SEED]", seed_res["status"])

    smoke_res = task4_and_5_two_smoke_runs(env)
    with open("t4_smoke_two_runs_results.json", "w", encoding="utf-8") as f:
        json.dump({"env": env, "total_elapsed_sec": round(time.perf_counter() - t0, 2), "smoke": smoke_res}, f, indent=2)
    print("[TASK4&5 SMOKE]", smoke_res["overall_status"], [(r["run_idx"], r["status"], r["leak_delta_mb"]) for r in smoke_res["runs"]])


if __name__ == "__main__":
    main()
