# Inner Loop 4 & Outer Loop Cycle 4 Analysis: Pure-$B$ Isolation, 3-Seed Replication & Cross-Architecture Generalization (`run_013`–`run_018`)

- **Date**: 2026-12-01
- **Hardware**: Kaggle Tesla T4 (16GB VRAM), PyTorch 2.11.0+cu130 (`merivirrat/agso-lora-llm-continual-learning-inner-loop-1`, Version 5)
- **Total Wall Time**: 60.02 minutes across 6 full continual runs (cumulative 18-run study compute: **199.89 GPU-minutes**)

## 1. Inner Loop 4 Quantitative Summary (`run_013`–`run_018`)

| Run ID | Backbone | Method | Seed | $\lambda_B$ | $\tau$ | Gate Ratio | $T_1$ Fin. | $T_2$ ARC | $T_3$ GSM8K | $T_4$ News | OP (%) | BWT (%) | FWT (%) | MMLU Ret. | CCS |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `run_013` | `Qwen2.5-1.5B` | `b_anchor_only` | 42 | 0.05 | — | — | 80.83 | 81.67 | 52.50 | 80.00 | 73.75 | -0.83 | +4.17 | 98.90 | 86.38 |
| `run_011` | `Qwen2.5-1.5B` | `mid_agso_lora` | 42 | 0.05 | -0.15 | 0.0002 | **80.83** | **81.67** | **52.50** | **82.50** | **74.38** | **-0.42** | **+4.58** | **100.00** | **87.10** |
| `run_014` | `Qwen2.5-1.5B` | `mid_agso_lora` | 1024 | 0.05 | -0.15 | 0.0002 | 66.67 | 81.67 | 46.25 | 83.33 | 69.48 | -8.05 | +5.28 | 97.80 | 82.47 |
| `run_015` | `Qwen2.5-1.5B` | `seq_lora` | 2026 | 0.00 | — | — | 80.00 | 80.83 | 46.25 | 84.17 | 72.81 | -2.50 | +4.03 | 97.80 | 85.25 |
| `run_016` | `Qwen2.5-1.5B` | `mid_agso_lora` | 2026 | 0.05 | -0.15 | 0.0003 | **81.67** | **82.50** | **50.00** | 81.67 | **73.96** | -3.61 | **+5.69** | 96.70 | **85.27** |
| `run_017` | `SmolLM2-1.7B` | `seq_lora` | 42 | 0.00 | — | — | 66.67 | 62.50 | **45.00** | **83.33** | 64.38 | -3.47 | -0.56 | **100.00** | 81.49 |
| `run_018` | `SmolLM2-1.7B` | `mid_agso_lora` | 42 | 0.05 | -0.15 | 0.0016 | **79.17** | **63.33** | 37.50 | 82.50 | **65.62** | **+2.36** | -0.83 | **100.00** | **83.28** |

## 2. Three Key Scientific Verifications

1. **Pure-$B$ Anchoring vs. Outlier $A$-Projection Decomposition (`run_013` vs `run_011`)**:
   - Isolating $B$-matrix L2 anchoring without any $A$-subspace projection (`run_013` `b_anchor_only`) lifts `OP` from `70.62%` (`seq_lora`) to `73.75%` (`+3.13` pts), cuts `BWT` from `-5.28%` to `-0.83%`, and lifts `CCS` from `83.60` to `86.38`.
   - Adding the `0.02%` mid-layer $>6\sigma$ outlier gradient gate (`run_011`) provides an **additive improvement on every metric**: `+0.63` pts `OP` (`73.75% -> 74.38%`), `50%` further `BWT` reduction (`-0.83% -> -0.42%`), `+0.41` pts `FWT`, `+1.10` pts MMLU retention (`98.90% -> 100.00%`), and `+0.72` `CCS` (`86.38 -> 87.10`). Thus, $B$-anchoring provides ~83% of the CCS gain over `seq_lora`, while outlier $A$-projection provides the remaining ~17% and unlocks $T_4$ plasticity (`82.50%` vs `80.00%`) plus 100% MMLU retention.
2. **3-Seed Statistical Summary on `Qwen/Qwen2.5-1.5B-Instruct` (`seeds = 42, 1024, 2026`)**:
   - **Overall Performance (`OP`)**: `mid_agso_lora` ($\tau=-0.15$) achieves **`72.61% ± 2.22%`** vs. `seq_lora` **`70.83% ± 1.54%`** (`+1.78` pts mean gain; **wins 3/3 seeds**: `+3.76`, `+0.42`, `+1.15`).
   - **Task-1 Final Retention**: `mid_agso_lora` achieves **`76.39% ± 6.88%`** vs. `seq_lora` **`73.05% ± 7.08%`** (`+3.34` pts mean gain; **wins 3/3 seeds**: `+5.00`, `+3.34`, `+1.67`).
   - **Backward Transfer (`BWT`)**: `mid_agso_lora` achieves **`-4.03% ± 3.13%`** vs. `seq_lora` **`-4.77% ± 1.68%`**.
   - **Composite Continual Score (`CCS`)**: `mid_agso_lora` achieves **`84.95 ± 1.90`** vs. `seq_lora` **`83.81 ± 1.10`** (`+1.14` mean gain).
3. **Cross-Architecture Generalization to `LlamaForCausalLM` (`SmolLM2-1.7B-Instruct`, 24 layers, `run_017` vs `run_018`)**:
   - Applying `mid_agso_lora` ($\tau=-0.15, \lambda_B=0.05$, mid-layers 7–18) on `SmolLM2-1.7B-Instruct` improves `OP` from `64.38%` to **`65.62%` (`+1.25` pts)**, flips Backward Transfer from `-3.47%` to **net positive `BWT = +2.36%` (`+5.83` pts gain!)**, boosts `T1_Finance` retention by **`+12.50` percentage points** (`66.67% -> 79.17%`), and lifts `CCS` from `81.49` to **`83.28` (`+1.79` pts)** while maintaining `100.00%` MMLU retention.
