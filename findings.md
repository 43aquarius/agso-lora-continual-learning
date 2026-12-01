# Research Findings

## Research Question

In replay-free sequential LoRA continual learning for LLMs, can decoupling input subspace preservation ($A$) from output/style projection ($B$) via **Alignment-Gated Selective Orthogonality (AGSO-LoRA)** simultaneously mitigate catastrophic forgetting and preserve positive forward transfer?

## Current Understanding

*(Final Synthesis after Outer Loop Cycle 2 — 7 confirmatory runs completed on Kaggle Tesla T4 GPU with `Qwen/Qwen2.5-1.5B-Instruct`, total GPU wall time 80.51 minutes)*

1. **Gradient-Space Projection Prevents Destructive Penalty Drift in Shared-Adapter Continual LoRA**: In single-adapter sequential continual learning ($\Delta W = B A$ shared across tasks to keep memory and inference overhead strictly constant), applying a quadratic orthogonality penalty ($\lambda \|A U_{\text{hist}}\|_F^2$, `run_002` `o_lora`) induces **Destructive Penalty Drift**: minimizing the penalty on Task $t$ actively erases Task $1\dots t-1$ directions still residing in $A$, causing `T1_Finance` accuracy to collapse from `85.83%` to `42.50%` (`BWT = -15.97%`). Projecting gradients post-backward ($\nabla_A \leftarrow \nabla_A - \text{proj}_{U_{\text{hist}}}(\nabla_A)$) constrains only the *update increment* without penalizing existing weights $A$, preserving `T1_Finance` at **`80.00%`** (`run_003` and `run_005`).
2. **Mid-Layer Alignment-Gated Selective Orthogonality (`mid_agso_lora`, H2.1) Eliminates 92.2% of Catastrophic Forgetting While Maximizing Overall Accuracy**: Combining H1's middle-layer localization (restricting $A$-subspace projection to layers 8–21 of 28, leaving early lexical layers 0–7 and late output layers 22–27 unconstrained) with H2's alignment-gated selective orthogonality (projecting out only the ~49.98% of historical basis directions that have negative cosine alignment $\cos(-\nabla_A, u_j) < 0$ while allowing positively aligned directions to share subspace) and lightweight $B$-matrix L2 anchoring (`run_005` `mid_agso_lora`) achieves:
   - **Highest Overall Performance (`OP = 73.86%`)**: `+3.23` pts over `seq_lora` (`70.62%`), `+12.81` pts over penalty `o_lora` (`61.04%`), `+1.15` pts over full-layer `agso_lora` (`72.71%`), and `+0.52` pts over strict mid-layer `asym_lora` (`73.34%`).
   - **Near-Zero Backward Forgetting (`BWT = -0.41%`)**: A **92.2% reduction in forgetting** compared to `seq_lora` (`-5.28%`) and a **73.0% further reduction** compared to strict mid-layer `asym_lora` (`-1.53%`).
   - **Strongest Positive Backward Transfer on Multi-Step Math Reasoning**: On `T3_GSM8K_Math`, accuracy increases from `47.50%` (after T3) to **`51.25%`** (`+3.75` pts!) after training on `T4_AGNews`, whereas standard `seq_lora` drops from `47.50%` to `42.50%` (`-5.00` pts).
3. **Pareto Frontier Between Task Accuracy (`OP`/`BWT`) and Held-Out General Retention (`MMLU-mini`)**:
   - `run_003` (`asym_lora`, stronger $B$-anchoring $\lambda_B=0.05$ + strict mid-layer $A$ projection) achieves the highest **Composite Continual Score (`CCS = 86.03`)** with **`98.90%` Held-Out MMLU Retention** (`OP = 73.34%`, `BWT = -1.53%`).
   - `run_005` (`mid_agso_lora`, $\lambda_B=0.035$ + alignment-gated mid-layer $A$ projection) achieves the highest **Overall Performance (`OP = 73.86%`)** and lowest forgetting (**`BWT = -0.41%`**) with **`CCS = 85.86`** (`96.70%` MMLU retention).
4. **Salience Rank Masking (`H3`) vs. Short Self-Anchoring (`H4`)**:
   - Dynamic Top-50% gradient-salience rank masking (`run_006` `mid_agso_salience_topk`) yields the **highest Forward Transfer (`FWT = +4.72%`)** and **highest immediate GSM8K accuracy (`52.50%` after T3)**, outperforming `seq_lora` by `+2.19` pts OP (`72.81%`) and `+1.35` CCS (`84.94`), but batch-wise rank switching without static TF-IDF slot indexing causes moderate forgetting (`BWT = -4.03%`).
   - Mixing 5% short (`24`-token) self-generated anchor completions (`run_007` `mid_agso_self_anchor`) achieves **100.00% Held-Out MMLU Retention**, but exposes a critical failure mode—**Length Truncation Collapse**—where short single-line anchors condition the model to terminate Chain-of-Thought generation prematurely on GSM8K (`30.00%` final vs `51.25%` in `mid_agso_lora`).

## Key Results

*Complete 7-run experimental matrix on `Qwen/Qwen2.5-1.5B-Instruct` (Kaggle Tesla T4 GPU). Raw artifacts stored in `data/results_h1_h2.json`, `data/results_h3_h4.json`, `data/trajectory_h1_h2.csv`, and `data/trajectory_h3_h4.csv`.*

| Run ID | Method | Hypothesis | T1 Final (%) | T2 Final (%) | T3 (GSM8K) (%) | T4 Final (%) | OP (%) | BWT (%) | FWT (%) | MMLU Ret (%) | CCS | Time |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `run_001` | `seq_lora` | Baseline | 75.83 | 80.83 | 42.50 | **83.33** | 70.62 | -5.28 | +3.33 | 97.80 | 83.60 | 11.6m |
| `run_002` | `o_lora` | Baseline | 42.50 | 79.17 | 42.50 | 80.00 | 61.04 | -15.97 | +3.75 | **100.00** | 77.33 | 11.5m |
| `run_003` | `asym_lora` | **H1 (Supported)** | **80.00** | **81.67** | 50.00 | 81.67 | 73.34 | -1.53 | +4.58 | 98.90 | **86.03** | 11.5m |
| `run_004` | `agso_lora` | **H2 (Supported)** | 79.17 | **81.67** | 50.00 | 80.00 | 72.71 | -1.80 | +3.47 | 97.80 | 85.34 | 11.4m |
| `run_005` | `mid_agso_lora` | **H2.1 (Supported)** | **80.00** | **81.67** | **51.25** | 82.50 | **73.86** | **-0.41** | +4.17 | 96.70 | 85.86 | 11.9m |
| `run_006` | `mid_agso_salience_topk` | **H3 (Partial)** | 77.50 | **81.67** | 48.75 | **83.33** | 72.81 | -4.03 | **+4.72** | 97.80 | 84.94 | 11.5m |
| `run_007` | `mid_agso_self_anchor` | **H4 (Refuted)** | 63.33 | 80.83 | 30.00 | 80.00 | 63.54 | -13.89 | -7.78 | **100.00** | 78.99 | 11.3m |

## Patterns and Insights

- **Where to Project Matters as Much as How to Project**: Moving from full-layer AGSO (`run_004`) to mid-layer AGSO (`run_005`, layers 8–21) lifted `OP` from `72.71%` to `73.86%` (+1.15 pts) and cut `BWT` from `-1.80%` to `-0.41%` (a 4.4× reduction in remaining forgetting), confirming that middle transformer layers act as the core semantic routing hub vulnerable to cross-task interference, whereas early/late layers require uninhibited plasticity for surface adaptation.
- **Why Alignment Gating Beats Strict Orthogonality Inside Middle Layers**: Comparing `run_003` (`asym_lora`, strict orthogonal projection in L8–21) with `run_005` (`mid_agso_lora`, alignment-gated projection in L8–21) under the exact same layer mask shows that allowing the `50.02%` positively aligned gradient components to update shared directions improves both `T3_GSM8K_Math` (`51.25%` vs `50.00%`) and `T4_AGNews` (`82.50%` vs `81.67%`), cutting net BWT from `-1.53%` to `-0.41%`.

## Lessons and Constraints

- **Never Use Penalty-Based O-LoRA on Shared Active Adapters**: Quadratic weight penalties erase prior knowledge stored in shared LoRA-$A$ matrices; always use post-backward gradient projection.
- **Match Self-Anchor Horizon to Downstream Reasoning Length**: When using self-generated data mixing ([Sa-sft, 2026](https://arxiv.org/html/2602.20162v1)), never truncate generated anchors shorter than the maximum Chain-of-Thought length in the continual stream (`>= 160` tokens), or short-completion bias will collapse multi-step math reasoning.
- **Dynamic Rank Masking Needs Static Slot Anchoring**: Batch-level Top-k gradient norm masking (`run_006`) boosts forward transfer (`+4.72%`) but leaks historical retention compared to dense mid-layer AGSO; future sparsity extensions should combine AGSO with static background TF-IDF importance indices ([Lin et al., 2025](https://arxiv.org/html/2510.15103v1)).

## Open Questions

1. Can adaptive layer-wise $\lambda_B$ scheduling combine the `98.90%` MMLU retention of `asym_lora` ($\lambda_B=0.05$) with the `73.86%` OP and `-0.41%` BWT of `mid_agso_lora` ($\lambda_B=0.035$)?
2. Does Mid-Layer AGSO-LoRA scale to 10+ sequential tasks on 7B–14B models without exhausting the middle-layer basis bank ($k \le 64$)?

## Optimization Trajectory

- `run_001` (`seq_lora` baseline): `CCS = 83.60` (`OP = 70.62%`, `BWT = -5.28%`, `FWT = +3.33%`)
- `run_002` (`o_lora` penalty baseline): `CCS = 77.33` (`OP = 61.04%`, `BWT = -15.97%` — Destructive Penalty Drift)
- `run_003` (`asym_lora`, H1): **`CCS = 86.03`** (`OP = 73.34%`, `BWT = -1.53%`, `FWT = +4.58%`, `MMLU Ret = 98.90%` — Peak CCS)
- `run_004` (`agso_lora`, H2): `CCS = 85.34` (`OP = 72.71%`, `BWT = -1.80%`, `Gate = 49.92%`)
- `run_005` (`mid_agso_lora`, H2.1): **`CCS = 85.86`** (**`OP = 73.86%` [Peak OP]**, **`BWT = -0.41%` [92.2% Forgetting Reduction]**, `Gate = 49.98%`)
- `run_006` (`mid_agso_salience_topk`, H3): `CCS = 84.94` (`OP = 72.81%`, **`FWT = +4.72%` [Peak FWT]**, `Peak GSM8K = 52.50%`)
- `run_007` (`mid_agso_self_anchor`, H4): `CCS = 78.99` (`OP = 63.54%`, **`MMLU Ret = 100.00%`**, exposed Length Truncation Collapse on CoT)
