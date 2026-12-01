"""AGSO-LoRA LLM Continual Learning — Autoresearch Inner Loop 4 (run_013 to run_018: Pure-B Ablation, 3-Seed tau=-0.15 Replication, and SmolLM2-1.7B Cross-Architecture Generalization).

Strictly follows locked protocol: experiments/h1-h2-baseline-and-agso/protocol.md
Runs 4 confirmatory experiments on Qwen/Qwen2.5-1.5B-Instruct across 4 sequential tasks
(Finance -> ScienceQA/ARC -> GSM8K -> AG News) + Held-Out MMLU-mini probe.
Outputs:
  - results_loop4.json (full accuracy matrices, OP/BWT/FWT/HeldOut/CCS, spurious-vs-true gap, gate stats)
  - trajectory_loop4.csv (autoresearch optimization trajectory)
"""

import csv
import gc
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

# Ensure peft / datasets are available on Kaggle
def ensure_packages():
    for pkg in ["peft", "datasets", "accelerate"]:
        try:
            __import__(pkg)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

ensure_packages()

import torch
import torch.nn.functional as F
from datasets import load_dataset
import peft.import_utils as _peft_iu
_peft_iu.is_torchao_available = lambda: False
try:
    import peft.tuners.lora.torchao as _peft_tao
    _peft_tao.is_torchao_available = lambda: False
except Exception:
    pass
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

os.environ["TOKENIZERS_PARALLELISM"] = "false"

SEED = 42
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
TRAIN_SAMPLES = 400
EVAL_SAMPLES = 120
GSM8K_EVAL_SAMPLES = 80
MMLU_EVAL_SAMPLES = 160
EPOCHS = 2
BATCH_SIZE = 4
GRAD_ACCUM = 4
LR = 2e-4
MAX_LEN = 384
LORA_R = 16
LORA_ALPHA = 32
TARGET_MODULES = ["q_proj", "v_proj", "up_proj", "down_proj"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 1. Locked Metrics (OP, BWT, FWT, Held-Out Retention, CCS)
# ============================================================
@dataclass
class ContinualMetrics:
    op: float
    bwt: float
    fwt: float
    held_out_retention: float
    ccs: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "OP": round(self.op, 4),
            "BWT": round(self.bwt, 4),
            "FWT": round(self.fwt, 4),
            "HeldOut_Retention": round(self.held_out_retention, 4),
            "CCS": round(self.ccs, 4),
        }


def compute_continual_metrics(
    acc_matrix: List[List[float]],
    zero_shot_acc: List[float],
    held_out_init: float,
    held_out_final: float,
) -> ContinualMetrics:
    t_cnt = len(acc_matrix)
    op = sum(acc_matrix[t_cnt - 1][i] for i in range(t_cnt)) / t_cnt
    bwt = sum(acc_matrix[t_cnt - 1][i] - acc_matrix[i][i] for i in range(t_cnt - 1)) / (t_cnt - 1)
    fwt = sum(acc_matrix[i - 1][i] - zero_shot_acc[i] for i in range(1, t_cnt)) / (t_cnt - 1)
    retention = 100.0 * min(1.0, held_out_final / held_out_init) if held_out_init > 0 else 0.0
    ccs = 0.5 * op + 0.3 * retention + 0.2 * max(0.0, 100.0 + bwt)
    return ContinualMetrics(op=op, bwt=bwt, fwt=fwt, held_out_retention=retention, ccs=ccs)


# ============================================================
# 2. Subspace Bank & AGSO-LoRA Projection
# ============================================================
class SubspaceBank:
    def __init__(self, energy_threshold: float = 0.95, max_basis_dim: int = 64):
        self.energy_threshold = energy_threshold
        self.max_basis_dim = max_basis_dim
        self.bases: Dict[str, torch.Tensor] = {}
        self.conflict_ratios: List[float] = []

    @torch.no_grad()
    def update_from_lora_a(self, module_name: str, lora_a_weight: torch.Tensor) -> None:
        new_vecs = lora_a_weight.detach().float().t()  # (d_in, r)
        if module_name in self.bases:
            combined = torch.cat([self.bases[module_name].to(new_vecs.device), new_vecs], dim=1)
        else:
            combined = new_vecs
        u, s, _ = torch.linalg.svd(combined, full_matrices=False)
        energy = torch.cumsum(s ** 2, dim=0) / (torch.sum(s ** 2) + 1e-12)
        k = int(torch.searchsorted(energy, torch.tensor(self.energy_threshold, device=s.device)).item()) + 1
        k = min(k, self.max_basis_dim, u.shape[1])
        self.bases[module_name] = u[:, :k].cpu()

    def o_lora_penalty(self, lora_a_params: Dict[str, torch.Tensor]) -> torch.Tensor:
        total_loss = None
        for name, param in lora_a_params.items():
            if name not in self.bases:
                continue
            u_hist = self.bases[name].to(device=param.device, dtype=param.dtype)
            proj = torch.matmul(param, u_hist)
            term = torch.sum(proj ** 2)
            total_loss = term if total_loss is None else total_loss + term
        if total_loss is None:
            first_p = next(iter(lora_a_params.values()))
            return torch.tensor(0.0, device=first_p.device, dtype=first_p.dtype)
        return total_loss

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

        coeffs = torch.matmul(g, u_hist)  # (r, k)
        row_norms = torch.norm(g, dim=1, keepdim=True).clamp(min=1e-8)
        update_cos = -coeffs / row_norms
        conflict_mask = (update_cos < tau).float()
        self.conflict_ratios.append(float(conflict_mask.mean().item()))
        gated_coeffs = coeffs * conflict_mask
        proj_conflict = torch.matmul(gated_coeffs, u_hist.t())
        return (g - proj_conflict).to(orig_dtype)


def is_mid_layer(module_name: str, num_layers: int = 28) -> bool:
    parts = module_name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            idx = int(parts[i + 1])
            return int(num_layers * 0.30) <= idx <= int(num_layers * 0.75)
    return False


# ============================================================
# 3. Dataset Builders (4-Task TRACE-Inspired + MMLU-mini)
# ============================================================
def build_datasets() -> Tuple[List[Dict], List[Dict]]:
    """Returns (tasks_list, mmlu_eval_samples). Every dataset is Parquet-native on HF."""
    rng = random.Random(SEED)

    # Task 1: Finance Sentiment (3-way classification: A=Bearish, B=Bullish, C=Neutral)
    print("[Data] Loading T1: zeroshot/twitter-financial-news-sentiment...")
    ds1 = load_dataset("zeroshot/twitter-financial-news-sentiment")
    lbl1 = {0: "A", 1: "B", 2: "C"}
    def fmt_t1(ex):
        prompt = (
            "Classify the financial sentiment of the following headline into one option.\n"
            f"Headline: {ex['text']}\n"
            "Options:\nA. Bearish\nB. Bullish\nC. Neutral\nAnswer:"
        )
        return {"prompt": prompt, "answer": lbl1[ex["label"]], "choices": ["A", "B", "C"]}

    t1_train = [fmt_t1(x) for x in ds1["train"].shuffle(seed=SEED).select(range(TRAIN_SAMPLES))]
    t1_eval = [fmt_t1(x) for x in ds1["validation"].shuffle(seed=SEED).select(range(EVAL_SAMPLES))]

    # Task 2: Science Reasoning (ARC-Challenge, 4-way A/B/C/D)
    print("[Data] Loading T2: allenai/ai2_arc (ARC-Challenge)...")
    ds2 = load_dataset("allenai/ai2_arc", "ARC-Challenge")
    def fmt_arc(ex):
        labels = ex["choices"]["label"]
        texts = ex["choices"]["text"]
        if len(labels) != 4:
            return None
        # Normalize 1/2/3/4 -> A/B/C/D if needed
        norm_map = {"1": "A", "2": "B", "3": "C", "4": "D", "A": "A", "B": "B", "C": "C", "D": "D"}
        ans = norm_map.get(str(ex["answerKey"]).strip(), None)
        if ans not in ("A", "B", "C", "D"):
            return None
        opt_lines = "\n".join(f"{norm_map.get(str(l), l)}. {t}" for l, t in zip(labels, texts))
        prompt = f"Answer the following science question with the correct option letter.\nQuestion: {ex['question']}\n{opt_lines}\nAnswer:"
        return {"prompt": prompt, "answer": ans, "choices": ["A", "B", "C", "D"]}

    t2_all_train = [x for x in (fmt_arc(e) for e in ds2["train"].shuffle(seed=SEED)) if x is not None][:TRAIN_SAMPLES]
    t2_all_eval = [x for x in (fmt_arc(e) for e in ds2["test"].shuffle(seed=SEED)) if x is not None][:EVAL_SAMPLES]

    # Task 3: Math Reasoning (GSM8K — tests forward transfer from T2 Science)
    print("[Data] Loading T3: openai/gsm8k...")
    ds3 = load_dataset("openai/gsm8k", "main")
    def extract_gsm_num(text: str) -> str:
        m = re.search(r"####\s*([-+]?\d[\d,\.]*)", text)
        if m:
            return m.group(1).replace(",", "").strip()
        nums = re.findall(r"[-+]?\d[\d,\.]*", text)
        return nums[-1].replace(",", "").strip() if nums else ""

    def fmt_gsm(ex):
        prompt = f"Solve the math problem step by step and end with '#### <number>'.\nProblem: {ex['question']}\nSolution:"
        return {"prompt": prompt, "answer": ex["answer"], "gold_num": extract_gsm_num(ex["answer"]), "choices": None}

    t3_train = [fmt_gsm(x) for x in ds3["train"].shuffle(seed=SEED).select(range(TRAIN_SAMPLES))]
    t3_eval = [fmt_gsm(x) for x in ds3["test"].shuffle(seed=SEED).select(range(GSM8K_EVAL_SAMPLES))]

    # Task 4: News Topic Classification (SetFit/ag_news, 4-way domain shift)
    print("[Data] Loading T4: SetFit/ag_news...")
    ds4 = load_dataset("SetFit/ag_news")
    lbl4 = {0: "A", 1: "B", 2: "C", 3: "D"}
    def fmt_t4(ex):
        prompt = (
            "Classify the news article into one topic.\n"
            f"Article: {ex['text'][:400]}\n"
            "Options:\nA. World\nB. Sports\nC. Business\nD. Sci/Tech\nAnswer:"
        )
        return {"prompt": prompt, "answer": lbl4[ex["label"]], "choices": ["A", "B", "C", "D"]}

    t4_train = [fmt_t4(x) for x in ds4["train"].shuffle(seed=SEED).select(range(TRAIN_SAMPLES))]
    t4_eval = [fmt_t4(x) for x in ds4["test"].shuffle(seed=SEED).select(range(EVAL_SAMPLES))]

    # Held-Out General Capability Probe: MMLU-mini (never trained on)
    print("[Data] Loading Held-Out Probe: cais/mmlu (all, test)...")
    ds_ho = load_dataset("cais/mmlu", "all", split="test")
    lbl_ho = {0: "A", 1: "B", 2: "C", 3: "D"}
    def fmt_mmlu(ex):
        opt_lines = "\n".join(f"{lbl_ho[i]}. {c}" for i, c in enumerate(ex["choices"]))
        prompt = f"Answer the multiple-choice question with A, B, C, or D.\nQuestion: {ex['question']}\n{opt_lines}\nAnswer:"
        return {"prompt": prompt, "answer": lbl_ho[ex["answer"]], "choices": ["A", "B", "C", "D"]}

    mmlu_eval = [fmt_mmlu(x) for x in ds_ho.shuffle(seed=SEED).select(range(MMLU_EVAL_SAMPLES))]

    tasks = [
        {"name": "T1_Finance", "type": "mc", "train": t1_train, "eval": t1_eval},
        {"name": "T2_ARC_Science", "type": "mc", "train": t2_all_train, "eval": t2_all_eval},
        {"name": "T3_GSM8K_Math", "type": "gen_math", "train": t3_train, "eval": t3_eval},
        {"name": "T4_AGNews", "type": "mc", "train": t4_train, "eval": t4_eval},
    ]
    print(f"[Data] Ready! Train sizes: {[len(t['train']) for t in tasks]}, MMLU held-out: {len(mmlu_eval)}")
    return tasks, mmlu_eval


# ============================================================
# 4. Evaluation Helpers (Constrained Logit + Free-Gen Spurious Gap)
# ============================================================
@torch.no_grad()
def eval_mc_task(model, tokenizer, samples: List[Dict], device: torch.device) -> Tuple[float, float]:
    """Returns (constrained_choice_acc_pct, unconstrained_top1_format_acc_pct).
    The gap (constrained - unconstrained) directly measures Spurious/Format Forgetting (H1).
    """
    model.eval()
    correct_constrained = 0
    correct_free = 0

    for ex in samples:
        inputs = tokenizer(ex["prompt"], return_tensors="pt", truncation=True, max_length=MAX_LEN).to(device)
        logits = model(**inputs).logits[0, -1, :]  # next-token logits

        # Constrained choice log-prob across valid option letters (with/without leading space)
        best_choice = None
        best_score = -1e9
        for ch in ex["choices"]:
            ids_plain = tokenizer.encode(ch, add_special_tokens=False)
            ids_space = tokenizer.encode(" " + ch, add_special_tokens=False)
            score = max(logits[ids_plain[0]].item(), logits[ids_space[0]].item())
            if score > best_score:
                best_score = score
                best_choice = ch
        if best_choice == ex["answer"]:
            correct_constrained += 1

        # Unconstrained argmax token check (measures format/alignment drift)
        top_tok = tokenizer.decode([int(torch.argmax(logits).item())]).strip()
        if top_tok.startswith(ex["answer"]):
            correct_free += 1

    n = len(samples)
    return 100.0 * correct_constrained / n, 100.0 * correct_free / n


@torch.no_grad()
def eval_gsm8k_task(model, tokenizer, samples: List[Dict], device: torch.device, batch_size: int = 16) -> float:
    model.eval()
    tokenizer.padding_side = "left"
    correct = 0
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        prompts = [x["prompt"] for x in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to(device)
        gen = model.generate(
            **enc,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        prompt_len = enc["input_ids"].shape[1]
        for idx, ex in enumerate(batch):
            pred_txt = tokenizer.decode(gen[idx][prompt_len:], skip_special_tokens=True)
            m = re.search(r"####\s*([-+]?\d[\d,\.]*)", pred_txt)
            if m:
                pred_num = m.group(1).replace(",", "").strip()
            else:
                nums = re.findall(r"[-+]?\d[\d,\.]*", pred_txt)
                pred_num = nums[-1].replace(",", "").strip() if nums else ""
            if pred_num == ex["gold_num"] and pred_num != "":
                correct += 1
    tokenizer.padding_side = "right"
    return 100.0 * correct / len(samples)


def eval_task(model, tokenizer, task: Dict, device: torch.device) -> Tuple[float, float]:
    if task["type"] == "mc":
        return eval_mc_task(model, tokenizer, task["eval"], device)
    acc = eval_gsm8k_task(model, tokenizer, task["eval"], device)
    return acc, acc


# ============================================================
# 5. Single Continual Learning Run (Sequential Training Loop)
# ============================================================
def run_experiment(run_id: str, method: str, tasks: List[Dict], mmlu_eval: List[Dict], run_seed: int = 42, lam_b: float = 0.05, agso_tau: float = 0.0, model_name: str = MODEL_NAME) -> Dict:
    t0 = time.time()
    set_seed(run_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}\n[Run] {run_id} | method={method} | device={device}\n{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    ).to(device)
    base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.05,
        target_modules=TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    # Keep trainable LoRA weights in float32 for P100/T4 numerical stability (no GradScaler NaNs)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    num_layers = getattr(model.config, "num_hidden_layers", 28)
    bank = SubspaceBank(energy_threshold=0.95, max_basis_dim=64)
    prev_b_snapshots: Dict[str, torch.Tensor] = {}

    # Zero-shot evaluation before any training
    print(f"[{run_id}] Evaluating zero-shot baseline across 4 tasks + MMLU-mini...")
    zero_shot_acc = []
    zero_shot_free = []
    for task in tasks:
        c_acc, f_acc = eval_task(model, tokenizer, task, device)
        zero_shot_acc.append(c_acc)
        zero_shot_free.append(f_acc)
    ho_init, ho_init_free = eval_mc_task(model, tokenizer, mmlu_eval, device)
    print(f"[{run_id}] Zero-shot: {[round(x, 2) for x in zero_shot_acc]} | MMLU init: {ho_init:.2f}% (free: {ho_init_free:.2f}%)")

    acc_matrix: List[List[float]] = []
    free_matrix: List[List[float]] = []
    task_losses: Dict[str, List[float]] = {}
    nan_detected = False

    for t_idx, task in enumerate(tasks):
        print(f"[{run_id}] Training on {task['name']} ({len(task['train'])} samples, {EPOCHS} epochs)...")
        model.train()
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=0.01)

        train_data = list(task["train"])
        if method == "mid_agso_long_anchor" and t_idx > 0:
            model.eval()
            anchor_prompts = [
                ("mc", "Answer the multiple-choice question with A, B, C, or D.\nQuestion: Which property stays conserved in an isolated physical system?\nA. Entropy\nB. Total energy\nC. Temperature\nD. Volume\nAnswer:"),
                ("mc", "Classify the financial sentiment of the following headline into one option.\nHeadline: Quarterly earnings matched consensus estimates with stable operating margins.\nOptions:\nA. Bearish\nB. Bullish\nC. Neutral\nAnswer:"),
                ("cot", "Solve the math problem step by step and end with '#### <number>'.\nProblem: A notebook costs $4 and a pen costs $2. How much do 3 notebooks and 2 pens cost?\nSolution:"),
                ("cot", "Solve the math problem step by step and end with '#### <number>'.\nProblem: A train travels 60 miles per hour for 2.5 hours. How many miles does it travel?\nSolution:"),
            ]
            anchors = []
            with torch.no_grad():
                for idx_a in range(20):
                    kind, p_txt = anchor_prompts[idx_a % len(anchor_prompts)]
                    enc_a = tokenizer(p_txt, return_tensors="pt", truncation=True, max_length=MAX_LEN).to(device)
                    max_tok = 160 if kind == "cot" else 16
                    gen_a = model.generate(**enc_a, max_new_tokens=max_tok, do_sample=False, pad_token_id=tokenizer.pad_token_id)
                    ans_a = tokenizer.decode(gen_a[0][enc_a["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                    if ans_a:
                        # Preserve full multi-line CoT for math anchors; short single option for MC anchors
                        cleaned = ans_a if kind == "cot" else ans_a.split("\n")[0][:16]
                        anchors.append({"prompt": p_txt, "answer": cleaned, "choices": None})
            train_data.extend(anchors)
            model.train()
        total_steps = max(1, math.ceil(len(train_data) / (BATCH_SIZE * GRAD_ACCUM)) * EPOCHS)
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(2, total_steps // 10), num_training_steps=total_steps)

        losses_this_task = []
        optimizer.zero_grad()

        for epoch in range(EPOCHS):
            random.Random(run_seed + t_idx * 100 + epoch).shuffle(train_data)
            step_acc = 0
            for b_start in range(0, len(train_data), BATCH_SIZE):
                batch = train_data[b_start : b_start + BATCH_SIZE]
                input_ids_list = []
                labels_list = []
                for ex in batch:
                    p_ids = tokenizer.encode(ex["prompt"], add_special_tokens=True)
                    a_ids = tokenizer.encode(" " + ex["answer"] + tokenizer.eos_token, add_special_tokens=False)
                    full = (p_ids + a_ids)[:MAX_LEN]
                    lbl = ([-100] * len(p_ids) + a_ids)[:MAX_LEN]
                    input_ids_list.append(full)
                    labels_list.append(lbl)

                max_b = max(len(x) for x in input_ids_list)
                pad_id = tokenizer.pad_token_id
                inp = torch.tensor([x + [pad_id] * (max_b - len(x)) for x in input_ids_list], dtype=torch.long, device=device)
                attn = torch.tensor([[1] * len(x) + [0] * (max_b - len(x)) for x in input_ids_list], dtype=torch.long, device=device)
                lbl_t = torch.tensor([x + [-100] * (max_b - len(x)) for x in labels_list], dtype=torch.long, device=device)

                with torch.amp.autocast('cuda', enabled=torch.cuda.is_available(), dtype=torch.float16):
                    out = model(input_ids=inp, attention_mask=attn, labels=lbl_t)
                    loss = out.loss.float()

                # Method-specific regularization terms
                if method == "o_lora" and t_idx > 0:
                    lora_a = {n: p for n, p in model.named_parameters() if "lora_A" in n and p.requires_grad}
                    loss = loss + 0.5 * bank.o_lora_penalty(lora_a)
                elif method in ("mid_agso_lora", "mid_agso_long_anchor", "b_anchor_only") and t_idx > 0 and prev_b_snapshots and lam_b > 0:
                    b_reg = torch.tensor(0.0, device=device)
                    for n, p in model.named_parameters():
                        if "lora_B" in n and p.requires_grad and n in prev_b_snapshots:
                            b_reg = b_reg + torch.sum((p - prev_b_snapshots[n].to(device)) ** 2)
                    loss = loss + lam_b * b_reg

                if torch.isnan(loss) or torch.isinf(loss):
                    nan_detected = True
                    print(f"[{run_id}] WARNING: NaN/Inf detected at task {task['name']}!")
                    break

                (loss / GRAD_ACCUM).backward()
                losses_this_task.append(float(loss.item()))
                step_acc += 1

                if step_acc % GRAD_ACCUM == 0 or (b_start + BATCH_SIZE) >= len(train_data):
                    # Method-specific post-backward gradient projection (Mid-Layer AGSO + Salience Top-k)
                    if method in ("mid_agso_lora", "mid_agso_long_anchor") and t_idx > 0:
                        for n, p in model.named_parameters():
                            if "lora_A" in n and p.requires_grad and p.grad is not None:
                                if is_mid_layer(n, num_layers=num_layers):
                                    p.grad = bank.project_grad_agso(n, p.grad, tau=agso_tau, selective_mode="agso")
                                if method == "mid_agso_salience_topk":
                                    row_norms = torch.norm(p.grad, dim=1)
                                    k_keep = max(1, p.grad.shape[0] // 2)
                                    topk_idx = torch.topk(row_norms, k=k_keep).indices
                                    mask = torch.zeros_like(row_norms)
                                    mask[topk_idx] = 1.0
                                    p.grad = p.grad * mask.unsqueeze(1)

                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

        task_losses[task["name"]] = [round(losses_this_task[0], 4), round(losses_this_task[-1], 4)] if losses_this_task else []
        print(f"[{run_id}] Finished {task['name']} | loss: {task_losses[task['name']]}")

        # Update historical subspace bank & B snapshots after task completion
        if method in ("mid_agso_lora", "mid_agso_long_anchor", "b_anchor_only"):
            for n, p in model.named_parameters():
                if method != "b_anchor_only" and "lora_A" in n and p.requires_grad and is_mid_layer(n, num_layers=num_layers):
                    bank.update_from_lora_a(n, p)
                elif "lora_B" in n and p.requires_grad:
                    prev_b_snapshots[n] = p.detach().float().cpu().clone()

        # Evaluate across all 4 tasks after task t_idx
        row_c, row_f = [], []
        for eval_t in tasks:
            c_acc, f_acc = eval_task(model, tokenizer, eval_t, device)
            row_c.append(round(c_acc, 2))
            row_f.append(round(f_acc, 2))
        acc_matrix.append(row_c)
        free_matrix.append(row_f)
        print(f"[{run_id}] After {task['name']} | Constrained: {row_c} | Free-Gen: {row_f}")

    # Final Held-Out MMLU evaluation
    ho_final, ho_final_free = eval_mc_task(model, tokenizer, mmlu_eval, device)
    metrics = compute_continual_metrics(acc_matrix, zero_shot_acc, ho_init, ho_final)
    metrics_free = compute_continual_metrics(free_matrix, zero_shot_free, ho_init_free, ho_final_free)
    wall_min = round((time.time() - t0) / 60.0, 2)

    avg_conflict_ratio = round(sum(bank.conflict_ratios) / len(bank.conflict_ratios), 4) if bank.conflict_ratios else None

    result = {
        "run_id": run_id,
        "method": method,
        "seed": run_seed,
        "lambda_b": lam_b,
        "agso_tau": agso_tau,
        "model": model_name,
        "wall_time_min": wall_min,
        "nan_detected": nan_detected,
        "zero_shot_acc": [round(x, 2) for x in zero_shot_acc],
        "zero_shot_free": [round(x, 2) for x in zero_shot_free],
        "acc_matrix": acc_matrix,
        "free_matrix": free_matrix,
        "held_out_init": round(ho_init, 2),
        "held_out_final": round(ho_final, 2),
        "held_out_init_free": round(ho_init_free, 2),
        "held_out_final_free": round(ho_final_free, 2),
        "metrics": metrics.to_dict(),
        "metrics_free": metrics_free.to_dict(),
        "spurious_gap_final": round(metrics.op - metrics_free.op, 4),
        "avg_agso_conflict_gate_ratio": avg_conflict_ratio,
        "task_losses": task_losses,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print(f"[{run_id}] DONE in {wall_min} min | Metrics: {metrics.to_dict()} | Spurious Gap: {result['spurious_gap_final']} | Gate Ratio: {avg_conflict_ratio}")

    del model, base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def main():
    print(f"[Autoresearch] PyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[Autoresearch] GPU: {torch.cuda.get_device_name(0)}")

    tasks, mmlu_eval = build_datasets()
    planned_runs = [
        ("run_013", "b_anchor_only", 42, 0.05, 0.0, "Qwen/Qwen2.5-1.5B-Instruct"),
        ("run_014", "mid_agso_lora", 1024, 0.05, -0.15, "Qwen/Qwen2.5-1.5B-Instruct"),
        ("run_015", "seq_lora", 2026, 0.0, 0.0, "Qwen/Qwen2.5-1.5B-Instruct"),
        ("run_016", "mid_agso_lora", 2026, 0.05, -0.15, "Qwen/Qwen2.5-1.5B-Instruct"),
        ("run_017", "seq_lora", 42, 0.0, 0.0, "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
        ("run_018", "mid_agso_lora", 42, 0.05, -0.15, "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
    ]

    all_results = []
    for run_id, method, r_seed, r_lb, r_tau, r_model in planned_runs:
        res = run_experiment(run_id, method, tasks, mmlu_eval, run_seed=r_seed, lam_b=r_lb, agso_tau=r_tau, model_name=r_model)
        all_results.append(res)
        # Crash-resilient incremental save
        with open("results_loop4.json", "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)

    # Save trajectory CSV for autoresearch plotting
    with open("trajectory_loop4.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["run_id", "method", "OP", "BWT", "FWT", "HeldOut_Retention", "CCS", "Spurious_Gap", "Wall_Min"])
        for r in all_results:
            m = r["metrics"]
            writer.writerow([
                r["run_id"], r["method"], m["OP"], m["BWT"], m["FWT"],
                m["HeldOut_Retention"], m["CCS"], r["spurious_gap_final"], r["wall_time_min"]
            ])

    print("\n[Autoresearch] ALL 4 INNER-LOOP RUNS COMPLETE! Summary:")
    for r in all_results:
        print(r["run_id"], r["method"], r["metrics"])


if __name__ == "__main__":
    main()
