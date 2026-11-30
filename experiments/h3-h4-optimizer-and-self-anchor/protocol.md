# Experiment Protocol: H3 & H4 — Optimizer Reset, Salience Rank Masking & Self-Anchoring

- **Status**: LOCKED (Pre-registered before Kaggle GPU execution; contingent on Outer Loop Cycle 1 review of `run_001`–`run_004`)
- **Date**: 2026-11-29
- **Hypotheses Tested**: `H3` (Optimizer Momentum Leakage & Salience Top-k Rank Masking), `H4` (AGSO-LoRA + 5% Zero-External-Data Self-Anchoring)
- **Compute Target**: Kaggle GPU (`T4` / `P100` 16GB)

## 1. Motivation & Mechanism

1. **H3 (Optimizer-Sparsity Interaction)**: [Lin et al. (FAIR at Meta, 2025)](https://arxiv.org/html/2510.15103v1) showed that AdamW's adaptive per-parameter momentum and weight decay interact negatively with sparse continual updates compared to SGD. In sequential LoRA, retaining stale momentum across task boundaries or updating low-salience ranks causes unnecessary drift. We test:
   - `run_005` (`agso_sgd_reset`): Resetting optimizer states at every task boundary + testing SGD-with-momentum vs AdamW on LoRA-A/B under AGSO projection.
   - `run_006` (`agso_salience_topk`): Updating only Top-50% gradient-salient LoRA rank rows per task under AGSO projection.
2. **H4 (Synergistic Self-Anchoring, Sa-sft Integration)**: [Talking to Yourself (arXiv:2602.20162, 2026)](https://arxiv.org/html/2602.20162v1) showed that mixing self-generated dialogues before fine-tuning counteracts style-induced parameter drift without external replay data.
   - `run_007` (`agso_self_anchor`): Before each task $t > 1$, generate 20 short self-authored instruction-response anchor samples (5% of the 400-sample task budget) directly from the current model checkpoint $\theta_{t-1}$ using fixed neutral prompts, and mix them into task $t$'s training stream alongside AGSO-LoRA.

## 2. Locked Confirmatory Predictions

- **H3**: `run_005` / `run_006` preserves new-task accuracy within $\pm 0.5\%$ of `run_004` while improving Held-Out MMLU-mini Retention by $\ge +1.5$ percentage points.
- **H4**: `run_007` (`agso_self_anchor`) reduces the Spurious Forgetting Gap (`Constrained_OP - FreeGen_OP`) by $\ge 30\%$ relative to `run_004` and achieves the highest overall `CCS`.
