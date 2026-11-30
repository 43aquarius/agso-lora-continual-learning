# Experiment Protocol: H2.1, H3 & H4 — Mid-Layer AGSO, Salience Rank Masking & Self-Anchoring

- **Status**: LOCKED (Pre-registered after Outer Loop Cycle 1 reflection, before Kaggle GPU execution of `run_005`–`run_007`)
- **Date**: 2026-11-30
- **Hypotheses Tested**:
  - `H2.1` (`run_005`: `mid_agso_lora`): Unifying H1 (mid-layer L8–21 localization + B L2 anchoring) with H2 (Alignment-Gated Selective Orthogonality, $\tau=0.0$).
  - `H3` (`run_006`: `mid_agso_salience_topk`): Adding Top-50% gradient-salient rank row masking to `mid_agso_lora` + task-boundary optimizer reset.
  - `H4` (`run_007`: `mid_agso_self_anchor`): Combining `mid_agso_lora` with 5% (20 samples/task) zero-external-data self-generated anchor dialogues ([Sa-sft, 2026](https://arxiv.org/html/2602.20162v1)).
- **Compute Target**: Kaggle Tesla T4 GPU (~35 min total for 3 runs)

## 1. Locked Confirmatory Predictions

| Run ID | Method | Mechanism Tested | Confirmatory Prediction |
|---|---|---|---|
| `run_005` | `mid_agso_lora` (H2.1) | AGSO ($\tau=0.0$) restricted to mid-layers (L8–21) $A$ + L2 anchor on $B$ ($\lambda_B=0.03$) | Surpasses both `run_004` (`agso_lora`, CCS=85.34) and `run_003` (`asym_lora`, CCS=86.03) by combining mid-layer plasticity with selective positive transfer |
| `run_006` | `mid_agso_salience_topk` (H3) | `mid_agso_lora` + Top-50% gradient-norm rank masking on LoRA-$A$ | Improves Held-Out MMLU Retention to $\ge 99.0\%$ while keeping OP within $\pm 0.5\%$ of `run_005` |
| `run_007` | `mid_agso_self_anchor` (H4) | `mid_agso_lora` + 5% (20 samples/task) model self-generated anchor dialogues | Achieves highest overall `OP` ($\ge 73.8\%$) and `CCS` ($\ge 86.4$) across all 7 runs |
