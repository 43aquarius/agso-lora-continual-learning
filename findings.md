# Research Findings

## Research Question

In replay-free sequential LoRA continual learning for LLMs, can decoupling input subspace preservation ($A$) from output/style projection ($B$) via **Alignment-Gated Selective Orthogonality (AGSO-LoRA)** simultaneously mitigate catastrophic forgetting and preserve positive forward transfer?

## Current Understanding

*(Bootstrap phase complete — pre-experimental synthesis grounded in 2023–2026 literature)*

1. **Forgetting in LLMs is Two-Layered**: Recent evidence separates **spurious forgetting** (alignment, formatting, and style drift that degrades evaluation scores without erasing underlying knowledge; [ICLR 2025](https://openreview.net/forum?id=ScI7IlKGdI), [Sa-sft 2026](https://arxiv.org/html/2602.20162v1)) from **true parametric forgetting** (overwriting mid-layer semantic representations).
2. **The Orthogonality Dilemma**: Strict orthogonal subspace methods such as [O-LoRA](https://arxiv.org/abs/2310.14152) and [InfLoRA](https://arxiv.org/abs/2404.00228) curb negative interference without replay, but indiscriminately block **positive forward transfer** between related tasks and exhaust low-rank subspace capacity as task count grows ([arXiv:2610.08312](https://arxiv.org/html/2610.08312v1)).
3. **LoRA Factor Asymmetry & Sparse Dynamics**: In $\Delta W = B A$, $A$ defines the input feature subspace while $B$ governs task-specific output adaptation ([arXiv:2610.16664](https://arxiv.org/html/2610.16664)). Meanwhile, [Sparse Memory Finetuning (FAIR, 2025)](https://arxiv.org/html/2510.15103v1) demonstrates that updating only input-specific parameters cuts forgetting dramatically (11% vs. 71% for LoRA on NaturalQuestions) and highlights that AdamW's persistent momentum/weight decay interacts negatively with sparse continual updates.
4. **Proposed Synthesis**: Rather than uniform strict orthogonality, projecting gradients orthogonally *only* against historical basis directions with **negative gradient alignment** (destructive conflict) while permitting updates along positively aligned directions (constructive transfer), paired with lightweight style anchoring, directly targets both forgetting modes within Kaggle-feasible LoRA budgets.

## Key Results

*Pending Kaggle GPU execution (awaiting Kaggle API key to run `run_001`–`run_004`).*

| Run ID | Method | OP (%) | BWT (%) | FWT (%) | Held-Out Retention (%) | CCS | Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|
| `run_001` | Sequential LoRA (Baseline) | TBD | TBD | TBD | TBD | TBD | ~15 min |
| `run_002` | O-LoRA (Strict Orthogonal Baseline) | TBD | TBD | TBD | TBD | TBD | ~18 min |
| `run_003` | H1: Asymmetric A/B Layer-Selective LoRA | TBD | TBD | TBD | TBD | TBD | ~18 min |
| `run_004` | H2: AGSO-LoRA (Alignment-Gated) | TBD | TBD | TBD | TBD | TBD | ~20 min |

## Patterns and Insights

*Will be populated after Outer Loop Cycle 1 (following initial 4–6 inner-loop runs).*

## Lessons and Constraints

- **Kaggle Hardware Envelope**: Target single P100 (16GB) or T4×2 (2×16GB VRAM) with 9–12h session limits and ~30h/week GPU quota. Use `Qwen/Qwen2.5-1.5B-Instruct` in `fp16`/`bf16` (or 4-bit QLoRA via `bitsandbytes`) with 4 sequential tasks (500–800 train / 200 eval samples each) so every inner-loop experiment completes in **15–25 minutes**, enabling 5–10 iterations per Kaggle session.
- **Pre-Registration Discipline**: All protocols in `experiments/{slug}/protocol.md` must be committed to git *before* launching Kaggle runs; confirmatory vs. exploratory findings must be explicitly tagged.
- **No Unverified Literature Claims**: Exclude unvetted preprints with suspicious model benchmarks; anchor all baselines and comparisons in peer-reviewed or clearly reproducible arXiv works.

## Open Questions

1. What alignment threshold $\tau \in [-0.3, 0.0]$ best separates destructive interference from constructive forward transfer in AGSO-LoRA?
2. Does applying AGSO selectively to middle-third transformer layers (e.g., layers 10–20 of Qwen2.5-1.5B) outperform full-depth projection?
3. How much of Sequential LoRA's measured drop on TRACE-style tasks is recoverable via 1-shot format/style calibration (spurious forgetting) vs. irreversible parametric drift?

## Optimization Trajectory

*Cycle 0 (Bootstrap): Baseline not yet executed.*
