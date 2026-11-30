# Research Findings

## Research Question

In replay-free sequential LoRA continual learning for LLMs, can decoupling input subspace preservation ($A$) from output/style projection ($B$) via **Alignment-Gated Selective Orthogonality (AGSO-LoRA)** simultaneously mitigate catastrophic forgetting and preserve positive forward transfer?

## Current Understanding

*(Updated after Outer Loop Cycle 1 — 4 confirmatory runs completed on Kaggle Tesla T4 with `Qwen/Qwen2.5-1.5B-Instruct`)*

1. **Gradient-Space Projection Beats Penalty-Based Orthogonality in Shared-Adapter Continual LoRA**: A pivotal mechanistic finding from `run_002` (`o_lora`) is that applying a quadratic orthogonality loss ($\lambda \|A \cdot U_{\text{hist}}\|_F^2$) directly to a *single shared* LoRA-$A$ matrix induces **Destructive Penalty Drift**: because $A$ is shared rather than frozen per task, minimizing the penalty on Task $t$ actively erases Task $1\dots t-1$ directions still encoded in $A$ (causing `T1_Finance` accuracy to collapse from `85.83%` after T1 to `42.50%` after T4, `BWT = -15.97%`). In contrast, projecting gradients post-backward ($\nabla_A \leftarrow \nabla_A (I - U_{\text{hist}} U_{\text{hist}}^\top)$) prevents *changes* along historical directions without erasing existing components in $A$, keeping `T1_Finance` at `80.00%` (`asym_lora`) and `79.17%` (`agso_lora`).
2. **Factor & Layer Asymmetry (H1 Strongly Supported)**: Constraining only middle-layer (layers 8–21 of 28) LoRA-$A$ gradients orthogonally while applying lightweight L2 anchoring (`lambda_B = 0.05`) to LoRA-$B$ (`run_003`, `asym_lora`) cuts backward forgetting by **71.1%** relative to `seq_lora` (`BWT = -1.53%` vs `-5.28%`), lifts Overall Performance (OP) by **+2.71 points** (`73.34%` vs `70.62%`), boosts Forward Transfer (FWT) to **`+4.58%`** (vs `+3.33%`), and achieves **`CCS = 86.03`** (+2.44 over baseline).
3. **Alignment-Gated Selective Orthogonality (H2 Supported)**: Full-layer `agso_lora` (`run_004`, $\tau=0.0$) empirically gates **49.92%** of historical basis directions (those with negative cosine alignment) while letting the positively aligned 50.08% pass through. It achieves **`OP = 72.71%`** (+2.09 pts over `seq_lora`, +11.67 pts over `o_lora`), **`BWT = -1.80%`** (65.8% forgetting reduction), and **`CCS = 85.34`**.
4. **Why Mid-Layer Localization Outperformed Full-Layer AGSO**: Comparing `run_003` (`asym_lora`, `OP = 73.34%`) and `run_004` (`agso_lora`, `OP = 72.71%`) reveals that projecting gradients in early layers (0–7) and final layers (22–27) slightly restricts lexical/formatting adaptation on the final task (`T4_AGNews`: `81.67%` in `asym_lora` vs `80.00%` in `agso_lora`). Unifying **H1 + H2** into **Mid-Layer AGSO-LoRA (`H2.1`)** is therefore the immediate high-leverage synthesis for Inner Loop 2.

## Key Results

*Executed on Kaggle Tesla T4 GPU (`merivirrat/agso-lora-llm-continual-learning-inner-loop-1`, Version 2). Full raw data in `experiments/h1-h2-baseline-and-agso/results/results_h1_h2.json` and `data/trajectory_h1_h2.csv`.*

| Run ID | Method | Tag | T1 Final (%) | T2 Final (%) | T3 Final (%) | T4 Final (%) | OP (%) | BWT (%) | FWT (%) | Held-Out MMLU Ret (%) | CCS | Wall Time |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `run_001` | `seq_lora` | CONFIRMATORY | 75.83 | 80.83 | 42.50 | **83.33** | 70.62 | -5.28 | +3.33 | 97.80 (Free: 95.56) | 83.60 | 11.57 min |
| `run_002` | `o_lora` | CONFIRMATORY | 42.50 | 79.17 | 42.50 | 80.00 | 61.04 | -15.97 | +3.75 | **100.00** (Free: 96.67) | 77.33 | 11.46 min |
| `run_003` | `asym_lora` (H1) | CONFIRMATORY | **80.00** | **81.67** | **50.00** | 81.67 | **73.34** | **-1.53** | **+4.58** | 98.90 (Free: **98.89**) | **86.03** | 11.45 min |
| `run_004` | `agso_lora` (H2) | CONFIRMATORY | 79.17 | **81.67** | **50.00** | 80.00 | 72.71 | -1.80 | +3.47 | 97.80 (Free: 97.78) | 85.34 | 11.40 min |

*(Zero-shot pre-training accuracies: `T1_Finance = 45.00%`, `T2_ARC_Science = 74.17%`, `T3_GSM8K_Math = 25.00%`, `T4_AGNews = 85.00%`, `Held-Out MMLU-mini = 56.88%` constrained / `56.25%` free-gen).*

## Patterns and Insights

- **Positive Backward Transfer on Multi-Step Math Reasoning (`T3_GSM8K_Math`)**: Under standard `seq_lora`, learning `T4_AGNews` causes `T3_GSM8K_Math` accuracy to drop by `-5.00` percentage points (`47.50% -> 42.50%`). Under both `asym_lora` and `agso_lora`, `T3_GSM8K_Math` *increases* from `48.75%` to **`50.00%`** (`+1.25%` positive backward transfer) after `T4_AGNews`, demonstrating that subspace gradient projection + $B$-anchoring prevents classification fine-tuning from corrupting multi-step Chain-of-Thought generation.
- **Free-Generation Format Stability on Held-Out MMLU**: While constrained logit accuracy on MMLU-mini dropped slightly in `seq_lora` (`56.88% -> 55.62%`, retention `97.80%`), unconstrained top-1 token accuracy dropped twice as much (`56.25% -> 53.75%`, retention `95.56%`). `asym_lora` preserved **98.89%** free-generation MMLU retention (`56.25% -> 55.62%`), confirming H1's prediction that $B$-matrix L2 anchoring suppresses format/style drift.

## Lessons and Constraints

- **Never Use Penalty-Based O-LoRA on Shared Active Adapters**: In single-adapter continual learning (where $A$ is continuously updated rather than expanded per task), quadratic subspace penalty $\lambda \|A U_{\text{hist}}\|_F^2$ actively pushes existing weights out of the historical subspace. Always use **gradient-space projection** ($\nabla_A \leftarrow \nabla_A - \text{proj}_{U_{\text{hist}}}(\nabla_A)$) instead.
- **Kaggle `peft` vs `torchao` Gotcha**: Kaggle's current base image ships `torchao 0.10.0`, which causes `peft >= 0.15` to raise `ImportError: Found an incompatible version of torchao` during `get_peft_model()`. Monkey-patching `peft.import_utils.is_torchao_available = lambda: False` and `peft.tuners.lora.torchao.is_torchao_available = lambda: False` before importing `get_peft_model` resolves this with zero overhead.
- **Keep Trainable LoRA Parameters in `float32`**: Casting `requires_grad` LoRA weights to `float32` while keeping the frozen base model in `float16` under `torch.amp.autocast('cuda', dtype=torch.float16)` achieves **0 NaNs** across all 16 sequential task-runs on Tesla T4.

## Open Questions (Targeted in Inner Loop 2: `run_005`–`run_007`)

1. **H2.1 (`run_005`, `mid_agso_lora`)**: Does restricting AGSO-LoRA ($\tau=0.0$) to middle layers (layers 8–21) combine the higher `T4` plasticity and FWT of `asym_lora` with the selective positive transfer of `agso_lora` to exceed `CCS = 86.03`?
2. **H3 (`run_006`, `mid_agso_salience_topk`)**: Does updating only the Top-50% gradient-salient LoRA rank rows in `mid_agso_lora` further reduce interference and improve Held-Out MMLU retention?
3. **H4 (`run_007`, `mid_agso_self_anchor`)**: Does mixing 5% (20 samples/task) zero-external-data self-generated anchor dialogues with `mid_agso_lora` achieve Pareto dominance across OP, BWT, and Held-Out Retention?

## Optimization Trajectory

- `run_001` (`seq_lora` baseline): `CCS = 83.60` (`OP = 70.62%`, `BWT = -5.28%`, `FWT = +3.33%`)
- `run_002` (`o_lora` penalty baseline): `CCS = 77.33` (`OP = 61.04%`, `BWT = -15.97%` — exposed shared-adapter penalty drift)
- `run_003` (`asym_lora`, H1): **`CCS = 86.03`** (`OP = 73.34%`, `BWT = -1.53%`, `FWT = +4.58%` — new best, +2.44 CCS over baseline)
- `run_004` (`agso_lora`, H2): `CCS = 85.34` (`OP = 72.71%`, `BWT = -1.80%`, `FWT = +3.47%` — +1.74 CCS over baseline, gate ratio = 49.92%)
