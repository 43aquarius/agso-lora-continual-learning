# Outer Loop Cycle 1 Analysis: H1 & H2 Confirmatory Runs (`run_001`–`run_004`)

- **Date**: 2026-11-30
- **Hardware**: Kaggle Tesla T4 (16GB VRAM), PyTorch 2.11.0+cu130
- **Backbone**: `Qwen/Qwen2.5-1.5B-Instruct` (`r=16, alpha=32`, 4-task stream: `T1_Finance -> T2_ARC_Science -> T3_GSM8K_Math -> T4_AGNews`, Held-Out Probe: `MMLU-mini`)
- **Total Wall Time**: 45.88 minutes across 4 full continual runs (~11.47 min/run)

## 1. Confirmatory Quantitative Summary

| Run ID | Method | Tag | OP (%) | BWT (%) | FWT (%) | Held-Out MMLU Ret (%) | Free-Gen MMLU Ret (%) | CCS | Gate Ratio | Wall Time |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `run_001` | `seq_lora` | CONFIRMATORY (Baseline) | 70.62 | -5.28 | +3.33 | 97.80 | 95.56 | 83.60 | — | 11.57 min |
| `run_002` | `o_lora` | CONFIRMATORY (Baseline) | 61.04 | -15.97 | +3.75 | 100.00 | 96.67 | 77.33 | — | 11.46 min |
| `run_003` | `asym_lora` (H1) | CONFIRMATORY | **73.34** | **-1.53** | **+4.58** | **98.90** | **98.89** | **86.03** | — | 11.45 min |
| `run_004` | `agso_lora` (H2) | CONFIRMATORY | 72.71 | -1.80 | +3.47 | 97.80 | 97.78 | 85.34 | 0.4992 | 11.40 min |

## 2. Hypothesis Verdict & Mechanistic Findings

1. **H1 (`asym_lora`) — STRONGLY SUPPORTED**:
   - **Prediction**: Reducing BWT by $\ge 25\%$ vs `seq_lora` via mid-layer (layers 8–21) $A$-subspace orthogonal projection + $B$-matrix L2 norm anchoring.
   - **Observed**: BWT improved from `-5.28%` (`seq_lora`) to **`-1.53%`** (**71.1% reduction in forgetting**, nearly $3\times$ our 25% threshold). Simultaneously, OP increased by **+2.71 pts** (`70.62% -> 73.34%`), FWT improved by **+1.25 pts** (`+3.33% -> +4.58%`), and free-generation MMLU retention reached **98.89%** (vs. `95.56%` for `seq_lora`).
   - **Mechanism**: Leaving early (layers 0–7) and late (layers 22–27) $A$ matrices unconstrained preserves lexical/syntactic flexibility and output formatting plasticity, while strictly orthogonalizing mid-layer $A$ gradients prevents overwriting core semantic representations.
2. **H2 (`agso_lora`) — PARTIALLY SUPPORTED & REVEALS KEY MECHANISTIC INSIGHT**:
   - **Observed**: Full-layer AGSO-LoRA (`tau=0.0`) outperforms `seq_lora` by **+2.09 pts OP** (`72.71%` vs `70.62%`), cuts forgetting by **65.8%** (`BWT = -1.80%` vs `-5.28%`), and outperforms `o_lora` by **+11.67 pts OP** (`72.71%` vs `61.04%`).
   - **Why `asym_lora` slightly edged out full-layer `agso_lora` (`73.34%` vs `72.71%`)**: Inspecting the empirical gate ratio (`avg_agso_conflict_gate_ratio = 0.4992`), full-layer AGSO gated roughly 50% of gradient components across *all* 28 layers, including early/late layers where subspace sharing is harmless, while allowing positive-aligned movement in mid-layers without weighting by singular-value energy.
   - **Unexpected Discovery on `o_lora` (`run_002`)**: Standard penalty-based O-LoRA (`loss + 0.5 * ||A_curr @ U_hist||_F^2`) suffers severe **Destructive Penalty Drift** in single-shared-adapter sequential continual learning. Unlike multi-adapter O-LoRA where $A_{t-1}$ is frozen and a fresh $A_t$ is added per task, applying the quadratic orthogonality penalty to a *shared* active $A$ matrix forces the optimizer to actively erase task-1 directions from $A$ during task 2 (`T1` accuracy collapsed from `85.83% -> 65.0% -> 50.0% -> 42.5%`). In contrast, **post-backward gradient projection** (`asym_lora` and `agso_lora`) modifies $\nabla_A \mathcal{L}$ without penalizing the existing weights $A$, preserving `T1` at `80.0%` (`asym_lora`) and `79.17%` (`agso_lora`)!
3. **Positive Backward Transfer on GSM8K (`T3`)**:
   - Under both `asym_lora` and `agso_lora`, `T3_GSM8K_Math` accuracy *improved* from `48.75%` (after T3) to **`50.00%`** after training on `T4_AGNews` (compared to dropping from `47.50% -> 42.50%` in `seq_lora`), showing that protecting historical $A$ subspaces while regularizing $B$ stabilizes multi-step generation after subsequent classification fine-tuning.

## 3. Outer Loop Cycle 1 Decision: **DEEPEN + BROADEN**

- Synthesize **H1 + H2** into **`H2.1` (`mid_agso_lora`)**: Apply Alignment-Gated Selective Orthogonality *exclusively* to the middle transformer layers (layers 8–21) where semantic overwriting occurs, leaving early/late layers unconstrained.
- Test **`H3` (`mid_agso_salience_topk`)**: Add Top-50% rank salience masking to `mid_agso_lora` to test whether sparse rank updates further elevate Held-Out MMLU retention and OP.
- Test **`H4` (`mid_agso_self_anchor`)**: Stack 5% zero-external-data self-generated anchor dialogues onto `mid_agso_lora` to test for Pareto superiority.
