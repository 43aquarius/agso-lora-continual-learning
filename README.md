# AGSO-LoRA: Resolving the Orthogonality Dilemma in Single-Adapter Continual Learning of LLMs

Open-source research repository and **Agent-Native Research Artifact (ARA Seal Level 2 — Strong Accept, 4.92 / 5.00)** built following [Orchestra-Research/AI-Research-SKILLs](https://github.com/orchestra-research/AI-research-SKILLs).

## Key Findings (18 Pre-Registered Kaggle Tesla T4 GPU Runs, 199.9 GPU-Minutes)

- **Global Pareto Optimality (`run_011`: `mid_agso_lora`, $\tau=-0.15, \lambda_B=0.05$)**: On `Qwen/Qwen2.5-1.5B-Instruct` across a 4-task continual sequence (`T1_Finance -> T2_ARC_Science -> T3_GSM8K_Math -> T4_AGNews`) + held-out `MMLU-mini`:
  - **Overall Performance (`OP`)**: **`74.38%`** (`+3.75` pts over `seq_lora`, `+13.33` pts over penalty `o_lora`).
  - **Near-Zero Forgetting (`BWT`)**: **`-0.42%`** (**92.1% forgetting reduction** vs `seq_lora`'s `-5.28%`).
  - **Positive Backward Transfer on GSM8K**: **`52.50%`** (`+3.75` pts gain after `T4_AGNews`).
  - **Held-Out General Capability Retention**: **`100.00%`** on `MMLU-mini` (`CCS = 87.10`).
- **Pure-$B$ Isolation (`run_013` vs `run_011`)**: Pure $B$-anchoring (`run_013`) reaches `CCS = 86.38` (`OP = 73.75%`, `BWT = -0.83%`); adding the `0.02%` mid-layer $>6\sigma$ outlier $A$-projection (`run_011`) adds `+0.63%` `OP`, halves `BWT` to `-0.42%`, and reaches `100.00%` MMLU retention (`CCS = 87.10`).
- **3-Seed Statistical Consistency (`seeds = 42, 1024, 2026`)**: `mid_agso_lora` ($\tau=-0.15$) outperforms paired `seq_lora` in **3/3 seeds** on `OP` (`72.61% ± 2.22%` vs `70.83% ± 1.54%`) and `T1` retention (`76.39% ± 6.88%` vs `73.05% ± 7.08%`).
- **Cross-Architecture Generalization (`HuggingFaceTB/SmolLM2-1.7B-Instruct`, `LlamaForCausalLM`, `run_017` vs `run_018`)**: Improves `OP` (`64.38% -> 65.62%`), flips `BWT` from `-3.47%` to net positive **`+2.36%`**, boosts `T1` retention by **`+12.50` pts** (`66.67% -> 79.17%`), and lifts `CCS` from `81.49` to **`83.28`**.
- **Causal Proof of Length Truncation Collapse (`run_007` vs `run_012`)**: Short 24-token self-generated anchors collapse `GSM8K` to `30.00%`; extending math anchors to 160-token full multi-line CoT causally recovers `GSM8K` to **`47.50%`** (`+17.50` pts recovery, `0.00%` post-T4 forgetting).

## Repository Structure

```text
agso-lora-continual-learning/
├── research-state.yaml       # Central state & complete 18-run trajectory
├── findings.md               # Paper-backbone narrative & mechanistic synthesis
├── research-log.md           # Append-only chronological decision log
├── ara/                      # Agent-Native Research Artifact (ARA Seal Level 2: 4.92/5.00)
│   ├── level2_report.json    # Epistemic rigor review scorecard
│   ├── logic/                # claims.md, problem.md, concepts.md, experiments.md, solution/
│   └── trace/                # exploration_tree.yaml
├── experiments/              # Pre-registered protocols (protocol.md), results & analyses
├── kaggle_kernels/           # Self-contained Kaggle GPU scripts (Inner Loops 1-4)
├── src/                      # Reusable metrics, AGSO subspace projection, and analysis tools
├── data/                     # Raw JSON/CSV trajectories for all 18 runs
├── to_human/                 # HTML progress reports & 12-slide Spotlight PPTX deck
└── paper/                    # Camera-ready LaTeX paper (agso_lora_paper.tex & .pdf)
```

## Quick Reproduction (Single 16GB GPU / Kaggle T4)

```bash
pip install -r requirements.txt
python kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py
```
