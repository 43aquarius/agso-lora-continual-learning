# Experiment Protocol: Inner Loop 4 — Pure-$B$ Ablation, 3-Seed $\tau=-0.15$ Replication & Cross-Architecture Generalization (`run_013`–`run_018`)

- **Status**: LOCKED (Pre-registered before Kaggle GPU Version 5 execution)
- **Date**: 2026-12-01
- **Compute Target**: Kaggle Tesla T4 GPU (~70 min total for 6 runs)

## Locked Confirmatory Matrix (`run_013`–`run_018`)

| Run ID | Backbone | Architecture | Method | Seed | $\lambda_B$ | $\tau$ | Confirmatory Objective |
|---|---|---|---|---:|---:|---:|---|
| `run_013` | `Qwen/Qwen2.5-1.5B-Instruct` | `Qwen2ForCausalLM` | `b_anchor_only` | 42 | 0.05 | — | Isolates pure $B$-matrix L2 anchoring (zero $A$ projection) vs `run_011` (`mid_agso_lora`, $\tau=-0.15$) |
| `run_014` | `Qwen/Qwen2.5-1.5B-Instruct` | `Qwen2ForCausalLM` | `mid_agso_lora` | 1024 | 0.05 | -0.15 | Seed-1024 replication of global SOTA ($\tau=-0.15$), paired with `run_009` (`seq_lora`, seed 1024) |
| `run_015` | `Qwen/Qwen2.5-1.5B-Instruct` | `Qwen2ForCausalLM` | `seq_lora` | 2026 | 0.00 | — | Seed-2026 baseline for full 3-seed (`42, 1024, 2026`) mean ± std comparison |
| `run_016` | `Qwen/Qwen2.5-1.5B-Instruct` | `Qwen2ForCausalLM` | `mid_agso_lora` | 2026 | 0.05 | -0.15 | Seed-2026 replication of global SOTA ($\tau=-0.15$), paired with `run_015` |
| `run_017` | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `LlamaForCausalLM` | `seq_lora` | 42 | 0.00 | — | Cross-architecture baseline on ungated Llama-family 1.7B backbone (24 layers) |
| `run_018` | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `LlamaForCausalLM` | `mid_agso_lora` | 42 | 0.05 | -0.15 | Cross-architecture generalization test (mid-layers 7–18, $\tau=-0.15, \lambda_B=0.05$) |

## Falsification Criteria
1. **Pure-$B$ Isolation**: Quantify $\Delta_{\text{gate}} = \text{CCS}(\text{run\_011}) - \text{CCS}(\text{run\_013})$ to honestly decompose gains into $B$-anchoring vs. outlier $A$-projection.
2. **3-Seed Statistical Consistency**: `mid_agso_lora` ($\tau=-0.15$) must outperform paired `seq_lora` in mean `OP`, mean `BWT`, and mean `CCS` across all 3 seeds (`42, 1024, 2026`).
3. **Cross-Architecture Transfer**: `run_018` must reduce forgetting (`BWT`) and improve `OP`/`CCS` over `run_017` on `LlamaForCausalLM` (`SmolLM2-1.7B-Instruct`).
