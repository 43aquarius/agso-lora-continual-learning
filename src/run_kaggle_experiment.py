"""Kaggle GPU runner for LLM Continual Learning Autoresearch (H1-H4).

Designed to run on a single Kaggle T4/P100 (16GB VRAM) in ~15-22 minutes per 4-task run.
Usage on Kaggle:
    python src/run_kaggle_experiment.py --method agso_lora --run_id run_004 --output_dir results/
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import torch
from eval_metrics import compute_continual_metrics
from subspace_utils import SubspaceBank, is_mid_layer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LLM Continual Learning Autoresearch Runner")
    p.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument(
        "--method",
        type=str,
        choices=["seq_lora", "o_lora", "asym_lora", "agso_lora"],
        default="seq_lora",
    )
    p.add_argument("--run_id", type=str, default="run_001")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lambda_orth", type=float, default=0.5)
    p.add_argument("--agso_tau", type=float, default=0.0)
    p.add_argument("--lambda_b_reg", type=float, default=0.05)
    p.add_argument("--train_samples", type=int, default=600)
    p.add_argument("--eval_samples", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", type=str, default="results")
    return p.parse_args()


def get_lora_a_params(model) -> Dict[str, torch.Tensor]:
    return {
        name: param
        for name, param in model.named_parameters()
        if "lora_A" in name and param.requires_grad
    }


def get_lora_b_params(model) -> Dict[str, torch.Tensor]:
    return {
        name: param
        for name, param in model.named_parameters()
        if "lora_B" in name and param.requires_grad
    }


def apply_method_grad_hooks(model, bank: SubspaceBank, args: argparse.Namespace) -> None:
    """Post-backward gradient projection for AGSO-LoRA / Asym-LoRA before optimizer.step()."""
    if args.method not in ("agso_lora", "asym_lora"):
        return
    num_layers = getattr(model.config, "num_hidden_layers", 28)
    for name, param in get_lora_a_params(model).items():
        if param.grad is None:
            continue
        if args.method == "asym_lora" and not is_mid_layer(name, num_layers=num_layers):
            continue
        mode = "strict" if args.method == "asym_lora" else "agso"
        param.grad = bank.project_grad_agso(name, param.grad, tau=args.agso_tau, selective_mode=mode)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Autoresearch] Starting {args.run_id} | method={args.method} | model={args.model_name}")
    print(f"[Autoresearch] CUDA available: {torch.cuda.is_available()} | devices: {torch.cuda.device_count()}")

    # Deferred heavy imports so syntax/CLI validation works in lightweight environments
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # SubspaceBank tracks historical LoRA-A subspaces across sequential tasks
    bank = SubspaceBank(energy_threshold=0.95, max_basis_dim=64)
    summary = {
        "run_id": args.run_id,
        "method": args.method,
        "model_name": args.model_name,
        "status": "ready_for_kaggle_task_loop",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(out_dir / f"{args.run_id}_config.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[Autoresearch] Initialized cleanly. Config saved to {out_dir / f'{args.run_id}_config.json'}")


if __name__ == "__main__":
    main()
