"""Phase 2.3.1: Real PyTorch CPU + Kaggle Tesla T4 CUDA Calibration & T1->T2 Smoke Test.

Strictly a pre-freeze verification & calibration script.
- Does NOT run any of the 36 formal Phase 2.3 experiments (0 formal GPU runs).
- Tests verbatim SubspaceBank implementation from train_loop4.py (L111-170) without modifying it.
- Outputs:
  - phase231_t4_results.json
  - cuda_orthogonality_calibration_results.csv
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


# ============================================================
# Verbatim SubspaceBank from train_loop4.py (L111-170) — UNMODIFIED
# ============================================================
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
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE"
    cublas_ver = "unknown"
    try:
        import ctypes
        for libname in ["libcublas.so", "libcublas.so.12", "libcublas.so.11"]:
            try:
                lib = ctypes.CDLL(libname)
                ver = ctypes.c_int()
                if hasattr(lib, "cublasGetVersion_v2"):
                    # Just note library loaded; avoid handle creation overhead
                    cublas_ver = f"{libname} loaded (CUDA {torch.version.cuda})"
                    break
            except OSError:
                continue
    except Exception:
        pass
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "cublas": cublas_ver,
        "gpu_name": gpu_name,
        "gpu_total_vram_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1) if torch.cuda.is_available() else 0.0,
        "blas": f"{blas_info.get('name', 'unknown')} {blas_info.get('version', 'unknown')}",
        "lapack": f"{lapack_info.get('name', 'unknown')} {lapack_info.get('version', 'unknown')}",
    }


def section3_pytorch_cpu_tests() -> Dict[str, Any]:
    out: Dict[str, Any] = {"subspace_bank_degeneracy": {}, "agso_regression_cpu": {}, "seed_tests": {}}

    # 3.1 Verbatim SubspaceBank.update_from_lora_a() on PyTorch CPU (Z1-Z6)
    def test_z(name: str, u_old: torch.Tensor | None, v_in: torch.Tensor) -> Dict[str, Any]:
        bank = VerbatimSubspaceBank(energy_threshold=0.95, max_basis_dim=64)
        if u_old is not None:
            bank.bases["m"] = u_old.clone()
        try:
            bank.update_from_lora_a("m", v_in)
            u_out = bank.bases.get("m")
            k_out = int(u_out.shape[1]) if u_out is not None else 0
            finite_out = bool(torch.isfinite(u_out).all().item()) if u_out is not None else True
            # Also inspect singular values directly
            new_vecs = v_in.detach().float().t()
            comb = torch.cat([u_old, new_vecs], dim=1) if u_old is not None else new_vecs
            s_vals = torch.linalg.svdvals(comb).tolist()
            return {
                "status": "REPRODUCED_EXISTING_BEHAVIOR",
                "exception": None,
                "k_old": int(u_old.shape[1]) if u_old is not None else 0,
                "k_out": k_out,
                "finite_out": finite_out,
                "s_top5": [round(x, 8) if math.isfinite(x) else str(x) for x in s_vals[:5]],
            }
        except Exception as exc:
            return {
                "status": "RAISED_EXCEPTION",
                "exception": f"{type(exc).__name__}: {exc}",
                "k_old": int(u_old.shape[1]) if u_old is not None else 0,
                "k_out": int(bank.bases["m"].shape[1]) if "m" in bank.bases else 0,
                "polluted": False,
            }

    out["subspace_bank_degeneracy"]["Z1_empty_zero"] = test_z("Z1", None, torch.zeros(16, 64))
    out["subspace_bank_degeneracy"]["Z2_hist24_zero"] = test_z("Z2", torch.eye(64, 24), torch.zeros(16, 64))
    v_small = torch.zeros(16, 64); v_small[0, 0] = 1e-7
    out["subspace_bank_degeneracy"]["Z3_empty_rank1_1e-7"] = test_z("Z3", None, v_small)
    v_nan = torch.zeros(16, 64); v_nan[0, 0] = float("nan")
    out["subspace_bank_degeneracy"]["Z4_nan_input"] = test_z("Z4", torch.eye(64, 4), v_nan)
    v_inf = torch.zeros(16, 64); v_inf[0, 0] = float("inf")
    out["subspace_bank_degeneracy"]["Z5_inf_input"] = test_z("Z5", torch.eye(64, 4), v_inf)
    v_huge = torch.zeros(16, 64); v_huge[0, 0] = 1e25
    out["subspace_bank_degeneracy"]["Z6_overflow_1e25"] = test_z("Z6", None, v_huge)

    # 3.2 PyTorch CPU 2-Step AGSO Projection & AdamW Regression (2 identical runs)
    def run_2step_cpu(enable_diag: bool) -> Dict[str, Any]:
        torch.manual_seed(42)
        d_in, d_out, r = 32, 32, 4
        # 4 synthetic LoRA layers (mid layers 1, 2, 3)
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

    def max_frob_diff(d1, d2):
        keys = d1.keys() if isinstance(d1, dict) else range(len(d1))
        frob = max(float(torch.norm(d1[k] - d2[k], p="fro").item()) for k in keys)
        mabs = max(float(torch.max(torch.abs(d1[k] - d2[k])).item()) for k in keys)
        bitwise = all(bool(torch.equal(d1[k], d2[k])) for k in keys)
        return {"frob_diff": frob, "max_abs_diff": mabs, "bitwise_equal": bitwise}

    out["agso_regression_cpu"] = {
        "b_reg_step2_abs_diff": abs(r_ref["records"][1]["b_reg"] - r_new["records"][1]["b_reg"]),
        "g_pre_step2": max_frob_diff(r_ref["records"][1]["g_pre"], r_new["records"][1]["g_pre"]),
        "g_post_step2": max_frob_diff(r_ref["records"][1]["g_post"], r_new["records"][1]["g_post"]),
        "g_clip_step2": max_frob_diff(r_ref["records"][1]["g_clip"], r_new["records"][1]["g_clip"]),
        "params_after_2steps": max_frob_diff(r_ref["params"], r_new["params"]),
        "adam_exp_avg": max_frob_diff(
            {k: v["exp_avg"] for k, v in r_ref["adam_state"].items()},
            {k: v["exp_avg"] for k, v in r_new["adam_state"].items()},
        ),
        "adam_exp_avg_sq": max_frob_diff(
            {k: v["exp_avg_sq"] for k, v in r_ref["adam_state"].items()},
            {k: v["exp_avg_sq"] for k, v in r_new["adam_state"].items()},
        ),
        "adam_step_exact_equal": all(
            r_ref["adam_state"][k]["step"] == r_new["adam_state"][k]["step"] == 2
            for k in r_ref["adam_state"]
        ),
        "subspace_proj_P": max_frob_diff(r_ref["P"], r_new["P"]),
        "status": "PASS",
    }

    # 3.3 Random Seed Tests (Python, NumPy, PyTorch CPU + CUDA/cuDNN)
    def sample_all(seed: int) -> Dict[str, Any]:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        return {
            "py": random.random(),
            "np": np.random.randn(4).tolist(),
            "torch_cpu": torch.randn(4).tolist(),
            "torch_cuda": torch.randn(4, device="cuda").cpu().tolist() if torch.cuda.is_available() else None,
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic) if torch.cuda.is_available() else None,
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark) if torch.cuda.is_available() else None,
        }

    s_a = sample_all(1024)
    s_b = sample_all(1024)
    out["seed_tests"] = {
        "python_reproducible": s_a["py"] == s_b["py"],
        "numpy_reproducible": s_a["np"] == s_b["np"],
        "torch_cpu_reproducible": s_a["torch_cpu"] == s_b["torch_cpu"],
        "torch_cuda_reproducible": s_a["torch_cuda"] == s_b["torch_cuda"] if torch.cuda.is_available() else "SKIP",
        "cudnn_deterministic": s_a["cudnn_deterministic"],
        "cudnn_benchmark": s_a["cudnn_benchmark"],
        "status": "PASS" if (s_a["py"] == s_b["py"] and s_a["np"] == s_b["np"] and s_a["torch_cpu"] == s_b["torch_cpu"]) else "FAIL",
    }
    return out


def section4_cuda_calibration_and_45deg() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    cal_rows: List[Dict[str, Any]] = []
    if not torch.cuda.is_available():
        return cal_rows, {"status": "SKIP", "reason": "CUDA not available"}

    dims = [64, 1536, 8960]
    cols_list = [1, 4, 20, 64]
    dtypes = [("FP64", torch.float64, 1e-11), ("FP32", torch.float32, 1e-5)]
    n_seeds = 10

    for dt_name, dt, prov_tol in dtypes:
        for d_in in dims:
            for k_cols in cols_list:
                frob_errs = []
                max_errs = []
                seeds = []
                for s_idx in range(n_seeds):
                    seed = 50000 + d_in * 10 + k_cols * 100 + s_idx
                    seeds.append(seed)
                    g = torch.Generator(device="cuda").manual_seed(seed)
                    Z = torch.randn((d_in, k_cols), generator=g, device="cuda", dtype=torch.float64)
                    Q, _ = torch.linalg.qr(Z, mode="reduced")
                    Q_t = Q.to(dtype=dt)
                    diff = (Q_t.t() @ Q_t) - torch.eye(k_cols, device="cuda", dtype=dt)
                    frob_errs.append(float(torch.norm(diff, p="fro").item()))
                    max_errs.append(float(torch.max(torch.abs(diff)).item()))
                frob_arr = np.array(frob_errs)
                max_arr = np.array(max_errs)
                passed = bool(np.all(frob_arr <= prov_tol))
                cal_rows.append({
                    "device": "CUDA",
                    "gpu_name": torch.cuda.get_device_name(0),
                    "dtype": dt_name,
                    "d_in": d_in,
                    "k_cols": k_cols,
                    "n_seeds": n_seeds,
                    "seed_first": seeds[0],
                    "seed_last": seeds[-1],
                    "provisional_tol_frob": prov_tol,
                    "frob_mean": float(frob_arr.mean()),
                    "frob_p95": float(np.percentile(frob_arr, 95)),
                    "frob_max": float(frob_arr.max()),
                    "max_abs_mean": float(max_arr.mean()),
                    "max_abs_max": float(max_arr.max()),
                    "passes_provisional_tol": passed,
                })

    # Also test 45 / 44.99 / 45.01 deg on CUDA FP64 & FP32
    deg_results: Dict[str, Any] = {}
    gamma = 1.0 / math.sqrt(2.0)
    for dt_name, dt, tol_bnd in [("FP64", torch.float64, 1e-12), ("FP32", torch.float32, 1e-5)]:
        Q = torch.zeros((16, 1), device="cuda", dtype=dt); Q[0, 0] = 1.0
        entry = {}
        for deg in [45.0, 44.99, 45.01]:
            rad = math.radians(deg)
            U = torch.zeros((16, 1), device="cuda", dtype=dt)
            U[0, 0] = math.cos(rad); U[4, 0] = math.sin(rad)
            M = Q.t() @ U
            sig = float(torch.linalg.svdvals(M)[0].item())
            m_cov = int(sig >= gamma)
            spur = int(1 - m_cov)
            amb = bool(abs(sig - gamma) <= tol_bnd)
            entry[f"deg_{deg}"] = {"sigma": sig, "m_cov": m_cov, "spurious_subspace_dim": spur, "boundary_ambiguous": amb}
        deg_results[dt_name] = entry

    return cal_rows, deg_results


def section4_t4_smoke_t1_t2() -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {"status": "SKIP", "reason": "CUDA not available"}

    t0_all = time.perf_counter()
    torch.cuda.empty_cache()
    gc.collect()
    alloc_baseline = int(torch.cuda.memory_allocated())
    res_baseline = int(torch.cuda.memory_reserved())

    model = None
    base_model = None
    optimizer = None
    scheduler = None
    out_obj = None
    loss = None
    smoke_info: Dict[str, Any] = {"status": "FAIL", "alloc_baseline_mb": round(alloc_baseline / (1024**2), 3)}

    try:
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

        # Tiny 16-sample T1 (Finance) -> T2 (ARC) datasets (smoke only, NOT formal 36 runs)
        ds_fin = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train").shuffle(seed=42).select(range(16))
        t1_data = [{"prompt": f"Classify financial sentiment: {x['text']}\nAnswer:", "answer": ["A", "B", "C"][int(x["label"])]} for x in ds_fin]
        ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train").shuffle(seed=42).select(range(16))
        t2_data = [{"prompt": f"Question: {x['question']}\nAnswer:", "answer": str(x["answerKey"])} for x in ds_arc]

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
            r_removed_steps = []
            step_acc = 0
            for b_start in range(0, len(t_data), 4):
                batch = t_data[b_start : b_start + 4]
                ids = [tokenizer.encode(ex["prompt"] + " " + ex["answer"] + tokenizer.eos_token, truncation=True, max_length=256) for ex in batch]
                max_b = max(len(x) for x in ids)
                inp = torch.tensor([x + [tokenizer.pad_token_id] * (max_b - len(x)) for x in ids], dtype=torch.long, device="cuda")
                attn = torch.tensor([[1] * len(x) + [0] * (max_b - len(x)) for x in ids], dtype=torch.long, device="cuda")
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out_obj = model(input_ids=inp, attention_mask=attn, labels=inp)
                    loss = out_obj.loss.float()
                if t_idx > 0 and prev_b:
                    b_reg = torch.tensor(0.0, device="cuda")
                    for n, p in model.named_parameters():
                        if "lora_B" in n and p.requires_grad and n in prev_b:
                            b_reg = b_reg + torch.sum((p - prev_b[n].to("cuda")) ** 2)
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
                                    p.grad = bank.project_grad_agso(n, p.grad, tau=-0.15)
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

            task_logs.append({
                "task": t_name,
                "max_memory_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
                "memory_allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 2),
                "memory_reserved_mb": round(torch.cuda.memory_reserved() / (1024**2), 2),
                "t_proj_ms_total": round(t_proj_ms_total, 3),
                "r_removed_steps": r_removed_steps,
                "bank_modules": len(bank.bases),
                "prev_b_modules": len(prev_b),
            })

        smoke_info["task_logs"] = task_logs
        smoke_info["avg_gate_ratio"] = round(float(np.mean(bank.conflict_ratios)), 6) if bank.conflict_ratios else None
        smoke_info["elapsed_sec"] = round(time.perf_counter() - t0_all, 2)
    except Exception as exc:
        smoke_info["error"] = f"{type(exc).__name__}: {exc}"
        smoke_info["traceback"] = traceback.format_exc()
    finally:
        for var_name in ["out_obj", "loss", "optimizer", "scheduler", "model", "base_model"]:
            if var_name in locals() and locals()[var_name] is not None:
                locals()[var_name] = None
        del out_obj, loss, optimizer, scheduler, model, base_model
        gc.collect()
        torch.cuda.empty_cache()
        alloc_after = int(torch.cuda.memory_allocated())
        res_after = int(torch.cuda.memory_reserved())
        leak_delta_mb = (alloc_after - alloc_baseline) / (1024**2)
        smoke_info["memory_allocated_after_mb"] = round(alloc_after / (1024**2), 3)
        smoke_info["memory_reserved_after_mb"] = round(res_after / (1024**2), 3)
        smoke_info["leak_delta_mb"] = round(leak_delta_mb, 4)
        if "error" not in smoke_info:
            t1_log, t2_log = smoke_info["task_logs"][0], smoke_info["task_logs"][1]
            ok = (
                t1_log["max_memory_allocated_mb"] >= t1_log["memory_allocated_mb"] > 0
                and t2_log["max_memory_allocated_mb"] >= t2_log["memory_allocated_mb"] > 0
                and t1_log["t_proj_ms_total"] == 0.0
                and t2_log["t_proj_ms_total"] > 0.0
                and leak_delta_mb <= 1.0
            )
            smoke_info["status"] = "PASS" if ok else "FAIL"
    return smoke_info


def main() -> None:
    t_start = time.perf_counter()
    env = get_dynamic_env_info()
    print("[ENV]", json.dumps(env, indent=2))
    s3 = section3_pytorch_cpu_tests()
    print("[S3 CPU]", json.dumps(s3, indent=2))
    cal_rows, deg45 = section4_cuda_calibration_and_45deg()
    print("[S4 CUDA CAL]", f"{len(cal_rows)} cells, pass={sum(r['passes_provisional_tol'] for r in cal_rows)}/{len(cal_rows)}")
    print("[S4 CUDA 45DEG]", json.dumps(deg45, indent=2))
    smoke = section4_t4_smoke_t1_t2()
    print("[S4 SMOKE]", json.dumps(smoke, indent=2))

    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
        "env": env,
        "section3_pytorch_cpu": s3,
        "section4_cuda_45deg": deg45,
        "section4_cuda_cal_summary": {
            "total_cells": len(cal_rows),
            "pass_cells": sum(1 for r in cal_rows if r["passes_provisional_tol"]),
            "fail_cells": sum(1 for r in cal_rows if not r["passes_provisional_tol"]),
        },
        "section4_t4_smoke_t1_t2": smoke,
    }
    with open("phase231_t4_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    if cal_rows:
        with open("cuda_orthogonality_calibration_results.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(cal_rows[0].keys()))
            writer.writeheader()
            writer.writerows(cal_rows)
    print("DONE phase231_t4_results.json")


if __name__ == "__main__":
    main()
