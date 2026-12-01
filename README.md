# AGSO-LoRA: Resolving the Orthogonality Dilemma in Single-Adapter Continual Learning of LLMs

Open-source research repository and Agent-Native Research Artifact (ARA) built following [Orchestra-Research/AI-Research-SKILLs](https://github.com/orchestra-research/AI-research-SKILLs).

## Key Results (`Qwen/Qwen2.5-1.5B-Instruct`, 4-Task Continual Stream + Held-Out MMLU-mini)

- **Global SOTA (`run_011`: `mid_agso_lora`, $\tau=-0.15, \lambda_B=0.05$)**: `OP = 74.38%` (`+3.75` pts over `seq_lora`, `+13.33` pts over penalty `o_lora`), `BWT = -0.42%` (**92.1% forgetting reduction**), `GSM8K = 52.50%` (`+3.75%` positive backward transfer), `Held-Out MMLU Retention = 100.00%`, `CCS = 87.10`.
- **Causal Discovery (`run_007` vs `run_012`)**: Short 24-token self-generated anchors induce *Length Truncation Collapse* on GSM8K (`30.00%`); matching the 160-token CoT horizon causally restores GSM8K to `47.50%` (`+17.50` pts recovery, `0.00%` post-T4 forgetting).

## Repository Structure

```text
llm-cl-autoresearch/
├── research-state.yaml       # Central state & complete run trajectory
├── findings.md               # Paper-backbone narrative & mechanistic synthesis
├── research-log.md           # Append-only chronological decision log
├── ara/                      # Agent-Native Research Artifact (ARA Seal Level 2)
│   ├── level2_report.json    # Epistemic rigor review scorecard
│   ├── logic/                # claims.md, problem.md, concepts.md, experiments.md, solution/
│   └── trace/                # exploration_tree.yaml
├── experiments/              # Pre-registered protocols (protocol.md), results & analyses
├── kaggle_kernels/           # Self-contained Kaggle GPU scripts (Inner Loops 1-4)
├── src/                      # Reusable metrics, AGSO subspace projection, and analysis tools
├── data/                     # Raw JSON/CSV trajectories for all runs
├── to_human/                 # HTML progress and final reports
└── paper/                    # Camera-ready LaTeX paper (agso_lora_paper.tex & .pdf)
```

## Quick Reproduction (Single 16GB GPU / Kaggle T4)

```bash
pip install -r requirements.txt
python kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py
```
