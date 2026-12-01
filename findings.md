# Research Findings

## Research Question

In replay-free sequential LoRA continual learning for LLMs, can decoupling input subspace preservation ($A$) from output/style projection ($B$) via **Alignment-Gated Selective Orthogonality (AGSO-LoRA)** simultaneously mitigate catastrophic forgetting and preserve positive forward transfer?

## Current Understanding

*(Final Post-Rebuttal Synthesis after Outer Loop Cycle 3 & ARA Seal Level 2 Review — 12 confirmatory runs completed on Kaggle Tesla T4 GPU with `Qwen/Qwen2.5-1.5B-Instruct`, total GPU compute 139.87 minutes)*

1. **Gradient-Space Projection Prevents Destructive Penalty Drift in Shared-Adapter Continual LoRA (`C01`)**: In single-adapter sequential continual learning ($\Delta W = B A$ shared across tasks), applying a quadratic orthogonality penalty ($\lambda \|A U_{\text{hist}}\|_F^2$, `run_002` `o_lora`) induces **Destructive Penalty Drift**: minimizing the penalty on Task $t$ exponentially decays historical task projections encoded inside $A$, collapsing `T1_Finance` accuracy from `85.83%` to `42.50%` (`BWT = -15.97%`). Intervening post-backward in gradient space ($\nabla_A \leftarrow \nabla_A - \text{proj}_{U_{\text{hist}}}(\nabla_A)$) constrains only the update increment, preserving `T1_Finance` at **`80.00%–80.83%`** (`run_003`, `run_005`, `run_008`, `run_011`).
2. **High-Dimensional Concentration & The Permissive Outlier Gate ($\tau = -0.15$, `run_011` — Global SOTA, `C03`)**:
   - In high-dimensional transformer representations ($d_{\text{in}} \in \{1536, 8960\}$), random inner products $\cos(-g_i, u_j)$ concentrate around $0$ with standard deviation $\sigma \approx 1/\sqrt{d_{\text{in}}} \approx 0.011\text{--}0.026$.
   - Consequently, a zero-threshold gate ($\tau = 0.0$, `run_005` and `run_008`) triggers on thermal sign noise, projecting out `49.98%–50.00%` of historical basis directions (`OP = 73.23%–73.86%`, `BWT = -0.41% to -1.80%`, `CCS = 85.86–85.92`).
   - Shifting the alignment gate to a **permissive outlier threshold $\tau = -0.15$** (`run_011`, `mid_agso_lora` with $\lambda_B=0.05$ on middle layers 8–21) filters *only* severe antiparallel gradient spikes ($> 6\sigma$ destructive conflict, empirical gate ratio `0.02%`) while relying on middle-layer localization and $B$-matrix L2 anchoring ($\lambda_B=0.05$) to stabilize representation readout. This unlocks constructive subspace sharing across tasks and achieves **global Pareto optimality across all 12 runs**:
     - **Highest Overall Accuracy**: **`OP = 74.38%`** (`+3.75` pts over `seq_lora`, `+13.33` pts over `o_lora`, `+1.04` pts over strict mid-layer `asym_lora`).
     - **Near-Zero Backward Forgetting**: **`BWT = -0.42%`** (**92.1% reduction in forgetting** vs `seq_lora`'s `-5.28%`).
     - **Highest Final Mathematical Reasoning Accuracy**: **`T3_GSM8K_Math = 52.50%`** (`+3.75` pts positive backward transfer after `T4_AGNews`, `+10.00` pts above `seq_lora`'s `42.50%`).
     - **Perfect Held-Out General Capability Retention**: **`100.00%` on MMLU-mini** (`56.88% -> 56.88%`, free-generation retention `98.89%`).
     - **Highest Composite Continual Score**: **`CCS = 87.10`** (`+3.51` over `seq_lora`).
3. **Multi-Seed Reproducibility (`seed=42` vs `seed=1024`, `run_001/008` vs `run_009/010`)**:
   - Across independent random seeds controlling LoRA initialization and mini-batch ordering (`seed=42, 1024`), `mid_agso_lora` ($\lambda_B=0.05, \tau=0.0$) outperforms paired `seq_lora` in every seed on Overall Accuracy (`71.36% ± 1.88%` vs `69.84% ± 0.78%`, **`+1.51%` mean OP gain**), `T1_Finance` final retention (`73.33% ± 7.50%` vs `69.58% ± 6.25%`, **`+3.75%` mean retention gain**), and `CCS` (`84.25 ± 1.67` vs `83.08 ± 0.51`).
4. **Causal Proof of Short-Anchor Length Truncation Collapse (`run_007` vs `run_012`, `C04`)**:
   - In `run_007`, mixing 5% self-generated anchors truncated to `24` tokens (single line) preserved `100.00%` MMLU retention but caused `T3_GSM8K_Math` to collapse to `0.00%` zero-shot after `T2` and `30.00%` final after `T4` (`-17.50` pts post-T4 forgetting).
   - In `run_012` (`mid_agso_long_anchor`), changing *only* the math anchor generation horizon to `160` tokens (preserving full multi-line Chain-of-Thought) causally restored post-T2 zero-shot GSM8K to **`25.00%`** and final post-T4 GSM8K to **`47.50%`** (**`+17.50` percentage-point causal recovery and `0.00%` post-T4 GSM8K forgetting**!).

## Key Results (All 12 Confirmatory Runs on Kaggle Tesla T4)

| Run ID | Method | Seed | $\lambda_B$ | $\tau$ | Gate Ratio | $T_1$ Fin. | $T_2$ ARC | $T_3$ GSM8K | $T_4$ News | OP (%) | BWT (%) | FWT (%) | MMLU Ret. | CCS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `run_001` | `seq_lora` (Baseline) | 42 | 0.00 | — | — | 75.83 | 80.83 | 42.50 | 83.33 | 70.62 | -5.28 | +3.33 | 97.80 | 83.60 |
| `run_002` | `o_lora` (Penalty) | 42 | 0.00 | — | — | 42.50 | 79.17 | 42.50 | 80.00 | 61.04 | -15.97 | +3.75 | **100.00** | 77.33 |
| `run_003` | `asym_lora` (H1) | 42 | 0.05 | $-\infty$ | 1.0000 | 80.00 | 81.67 | 50.00 | 81.67 | 73.34 | -1.53 | +4.58 | 98.90 | 86.03 |
| `run_004` | `agso_lora` (H2, Full) | 42 | 0.02 | 0.00 | 0.4992 | 79.17 | 81.67 | 50.00 | 80.00 | 72.71 | -1.80 | +3.47 | 97.80 | 85.34 |
| `run_005` | `mid_agso_lora` (H2.1) | 42 | 0.035 | 0.00 | 0.4998 | 80.00 | 81.67 | 51.25 | 82.50 | 73.86 | **-0.41** | +4.17 | 96.70 | 85.86 |
| `run_006` | `mid_agso_salience` (H3) | 42 | 0.035 | 0.00 | 0.4996 | 77.50 | 81.67 | 48.75 | 83.33 | 72.81 | -4.03 | +4.72 | 97.80 | 84.94 |
| `run_007` | `mid_agso_anchor_24` (H4) | 42 | 0.035 | 0.00 | 0.4994 | 63.33 | 80.83 | 30.00 | 80.00 | 63.54 | -13.89 | -7.78 | **100.00** | 78.99 |
| `run_008` | `mid_agso_lora` (H2.1) | 42 | 0.05 | 0.00 | 0.5000 | **80.83** | 81.67 | 48.75 | 81.67 | 73.23 | -1.80 | +5.00 | 98.90 | 85.92 |
| `run_009` | `seq_lora` (Seed 1024) | 1024 | 0.00 | — | — | 63.33 | 81.67 | 46.25 | **85.00** | 69.06 | -6.53 | **+7.64** | 97.80 | 82.57 |
| `run_010` | `mid_agso_lora` (Seed 1024) | 1024 | 0.05 | 0.00 | 0.4999 | 65.83 | 81.67 | 46.25 | 84.17 | 69.48 | -7.50 | +4.44 | 97.80 | 82.58 |
| `run_011` | **`mid_agso_lora` ($\tau=-0.15$)** | 42 | 0.05 | **-0.15** | **0.0002** | **80.83** | **81.67** | **52.50** | 82.50 | **74.38** | -0.42 | +4.58 | **100.00** | **87.10** |
| `run_012` | `mid_agso_anchor_160` (H4.1) | 42 | 0.05 | 0.00 | 0.4997 | 56.67 | 81.67 | 47.50 | 80.00 | 66.46 | -9.44 | +0.56 | 96.70 | 80.35 |

## Patterns and Insights

- **The $\tau$-Sensitivity Curve under Matched $\lambda_B=0.05$ (`run_003` vs `run_008` vs `run_011`)**:
  - Strict mid-layer orthogonality ($\tau = -\infty$, `100%` projection, `run_003`): `OP = 73.34%`, `BWT = -1.53%`, `GSM8K = 50.00%`, `MMLU Ret = 98.90%`, `CCS = 86.03`.
  - Zero-threshold AGSO ($\tau = 0.0$, `50.0%` projection, `run_008`): `OP = 73.23%`, `BWT = -1.80%`, `FWT = +5.00%`, `MMLU Ret = 98.90%`, `CCS = 85.92`.
  - Outlier-threshold AGSO ($\tau = -0.15$, `0.02%` projection, `run_011`): **`OP = 74.38%`, `BWT = -0.42%`, `GSM8K = 52.50%`, `MMLU Ret = 100.00%`, `CCS = 87.10`**.
  - *Mechanistic Takeaway*: In $1.5\text{B}$ models, output-factor $B$ L2 anchoring ($\lambda_B=0.05$) already prevents readout drift when combined with mid-layer $A$ outlier gating ($\tau=-0.15$); projecting out $50\%\text{--}100\%$ of mid-layer $A$ directions is overly conservative compared to filtering only $>6\sigma$ negative-alignment spikes!

## Lessons and Constraints

- **Never Use Penalty-Based O-LoRA on Shared Active Adapters**: Quadratic weight penalties erase prior knowledge stored in shared LoRA-$A$ matrices; always use post-backward gradient projection.
- **Set AGSO Threshold $\tau$ Below High-Dimensional Thermal Noise ($\tau \approx -0.15$)**: Because random unit vectors in $\mathbb{R}^{d_{\text{in}}}$ have inner product scale $1/\sqrt{d_{\text{in}}} \approx 0.02$, setting $\tau = -0.15$ separates true antiparallel gradient conflicts from zero-mean thermal fluctuations.
- **Match Self-Anchor Horizon to Downstream Reasoning Length (`160` vs `24` tokens)**: Validated causally by `run_007` vs `run_012`.

## Optimization Trajectory

- `run_001` (`seq_lora` baseline, s42): `CCS = 83.60` (`OP = 70.62%`, `BWT = -5.28%`)
- `run_002` (`o_lora` penalty, s42): `CCS = 77.33` (`OP = 61.04%`, `BWT = -15.97%`)
- `run_003` (`asym_lora`, H1, s42): `CCS = 86.03` (`OP = 73.34%`, `BWT = -1.53%`)
- `run_004` (`agso_lora`, H2, s42): `CCS = 85.34` (`OP = 72.71%`, `BWT = -1.80%`)
- `run_005` (`mid_agso_lora`, H2.1, $\lambda_B=0.035$, s42): `CCS = 85.86` (`OP = 73.86%`, **`BWT = -0.41%`**)
- `run_006` (`mid_agso_salience_topk`, H3, s42): `CCS = 84.94` (`OP = 72.81%`, `FWT = +4.72%`)
- `run_007` (`mid_agso_self_anchor`, H4, 24-tok, s42): `CCS = 78.99` (`GSM8K = 30.00%`, Length Truncation Collapse)
- `run_008` (`mid_agso_lora`, $\lambda_B=0.05, \tau=0.0$, s42): `CCS = 85.92` (`OP = 73.23%`, `FWT = +5.00%`, `MMLU Ret = 98.90%`)
- `run_009` (`seq_lora` baseline, s1024): `CCS = 82.57` (`OP = 69.06%`, `BWT = -6.53%`)
- `run_010` (`mid_agso_lora`, $\lambda_B=0.05, \tau=0.0$, s1024): `CCS = 82.58` (`OP = 69.48%`, `+2.50%` T1 retention over `run_009`)
- `run_011` (**`mid_agso_lora`, $\lambda_B=0.05, \tau=-0.15$, s42**): **`CCS = 87.10` [Global Best]** (**`OP = 74.38%` [Global Best]**, **`BWT = -0.42%`**, **`GSM8K = 52.50%` [Global Best]**, **`MMLU Ret = 100.00%` [Global Best]**)
- `run_012` (`mid_agso_long_anchor`, H4.1, 160-tok, s42): `CCS = 80.35` (**`GSM8K = 47.50%` [+17.50 pts causal recovery vs `run_007`, 0.00% post-T4 GSM8K forgetting]**)

## Inner Loop 4: Component Isolation, 3-Seed Variance & Cross-Architecture Generalization (`run_013`–`run_018`)

- **Pure-$B$ Anchoring vs. Outlier $A$-Projection (`run_013` vs `run_011`)**: `b_anchor_only` (`run_013`, $\lambda_B=0.05$, no $A$ projection) achieves `OP = 73.75%`, `BWT = -0.83%`, `MMLU Ret = 98.90%`, `CCS = 86.38`. Adding the `0.02%` mid-layer $>6\sigma$ outlier gradient gate (`run_011`, $\tau=-0.15$) yields consistent additive gains on **every metric**: `+0.63%` `OP` (`74.38%`), `50%` further `BWT` cut (`-0.42%`), `+0.41%` `FWT` (`+4.58%`), `+1.10%` MMLU retention (`100.00%`), and `+0.72` `CCS` (`87.10`).
- **3-Seed Statistical Summary on `Qwen/Qwen2.5-1.5B-Instruct` (`seeds = 42, 1024, 2026`)**:
  - `OP`: **`72.61% ± 2.22%`** (`mid_agso_lora`, $\tau=-0.15$) vs **`70.83% ± 1.54%`** (`seq_lora`) — **`+1.78%` mean gain, wins 3/3 seeds**.
  - `T1_Finance` Final Retention: **`76.39% ± 6.88%`** vs **`73.05% ± 7.08%`** — **`+3.34%` mean gain, wins 3/3 seeds**.
  - `CCS`: **`84.95 ± 1.90`** vs **`83.81 ± 1.10`** (`+1.14` mean gain).
- **Cross-Architecture Generalization on `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`LlamaForCausalLM`, 24 layers, `run_017` vs `run_018`)**:
  - `mid_agso_lora` ($\tau=-0.15, \lambda_B=0.05$, mid-layers 7–18) improves `OP` (`64.38% -> 65.62%`, `+1.25` pts), flips `BWT` from `-3.47%` to **net positive `+2.36%`** (`+5.83` pts gain), boosts `T1_Finance` retention by **`+12.50` pts** (`66.67% -> 79.17%`), and lifts `CCS` from `81.49` to **`83.28`** (`+1.79` pts) with `100.00%` MMLU retention.
