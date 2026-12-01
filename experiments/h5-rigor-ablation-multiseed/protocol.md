# Experiment Protocol: Inner Loop 3 — ARA Level-2 Rigor Rebuttal (`run_008`–`run_012`)

- **Status**: LOCKED (Pre-registered in response to `ara/level2_report.json` before Kaggle GPU execution)
- **Date**: 2026-11-30
- **Purpose**: Close all 3 HIGH/MEDIUM severity findings from ARA Seal Level 2 Epistemic Review (`D6` multi-seed variance, `D1` $\lambda_B$-matched & $\tau$-sensitivity ablation, `D1` H4.1 causal proof of Length Truncation Collapse).
- **Compute Target**: Kaggle Tesla T4 GPU (~55 min total for 5 runs)

## Locked Confirmatory Matrix (`run_008`–`run_012`)

| Run ID | Method | Seed | $\lambda_B$ | $\tau$ | Rigor Gap Addressed | Confirmatory Prediction |
|---|---|---:|---:|---:|---|---|
| `run_008` | `mid_agso_lora_lb05` | 42 | 0.05 | 0.00 | D1: Eliminates $\lambda_B$ confound vs `asym_lora` (`run_003`) | Combines `mid_agso_lora`'s high OP ($\ge 73.5\%$) and low BWT ($\ge -1.0\%$) with `asym_lora`'s $\ge 98.5\%$ MMLU retention, breaking `CCS > 86.2` |
| `run_009` | `seq_lora_s1024` | 1024 | 0.00 | — | D6: Multi-seed baseline replication | Reproduces non-trivial forgetting (`BWT < -3%`) under independent task shuffling & LoRA init |
| `run_010` | `mid_agso_lora_s1024` | 1024 | 0.05 | 0.00 | D6: Multi-seed core method replication | Consistently beats paired `run_009` in OP, BWT, and CCS across seed 1024 |
| `run_011` | `mid_agso_tau_neg15` | 42 | 0.05 | -0.15 | D1: $\tau$-sensitivity ablation (permissive gate) | Slightly higher plasticity on T4 with slightly more forgetting than $\tau=0.0$, mapping the $\tau$ Pareto curve |
| `run_012` | `mid_agso_long_anchor` | 42 | 0.05 | 0.00 | D1: H4.1 causal test of Length Truncation Collapse (`max_new_tokens=160`, multi-line CoT preserved) | Restores GSM8K from `30.0%` (`run_007`) back to `>= 45.0%` while preserving `>= 98.5%` MMLU retention |
