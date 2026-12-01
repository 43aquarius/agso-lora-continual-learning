# Problem Definition & Epistemic Gap Analysis (`ara/logic/problem.md`)

## Empirical Observations (`O1`–`O3`)

- **O1 (Catastrophic Forgetting in Sequential LoRA)**: On a 4-task sequential instruction-tuning benchmark (`T1_Finance -> T2_ARC_Science -> T3_GSM8K_Math -> T4_AGNews`) with `Qwen/Qwen2.5-1.5B-Instruct` ($r=16, \alpha=32$), unconstrained sequential LoRA (`run_001`) suffers `-5.28%` average Backward Transfer (`BWT`), losing `-10.00` percentage points on `T1_Finance` (`85.83% -> 75.83%`) and `-5.00` percentage points on `T3_GSM8K_Math` (`47.50% -> 42.50%`).
- **O2 (Destructive Penalty Drift in Shared-Adapter O-LoRA)**: When all tasks share a single fixed-capacity LoRA adapter ($\Delta W = B A$) to avoid linear parameter growth, applying a quadratic orthogonality loss ($\lambda \|A U_{\text{hist}}\|_F^2$, `run_002`, [Wang et al., 2023](https://arxiv.org/abs/2310.14152)) causes `T1_Finance` accuracy to collapse from `85.83%` to `42.50%` (`BWT = -15.97%`, `OP = 61.04%`).
- **O3 (Spurious vs. Parametric Forgetting & Layer Asymmetry)**: Prior literature ([ICLR 2025](https://openreview.net/forum?id=ScI7IlKGdI), [Lin et al., 2025](https://arxiv.org/html/2510.15103v1), [Sa-sft 2026](https://arxiv.org/html/2602.20162v1), [arXiv:2610.16664](https://arxiv.org/html/2610.16664)) indicates that LoRA input matrix $A$ and output matrix $B$ play distinct functional roles, and middle transformer layers act as the semantic routing hub.

## Literature & Methodological Gaps (`G1`–`G3`)

- **G1 (Shared-Adapter Penalty vs. Gradient Projection Gap)**: Existing O-LoRA formulations assume task-specific frozen adapter branches; the failure mode of penalty orthogonality on a single continuously updated LoRA adapter is uncharacterized.
- **G2 (The Orthogonality Dilemma across Layers)**: Uniform strict orthogonality ([arXiv:2610.08312](https://arxiv.org/html/2610.08312v1)) blocks constructive forward/backward transfer and restricts early/late layer lexical plasticity.
- **G3 (Self-Anchoring Horizon Boundary in Mixed CoT Streams)**: Self-generated data mixing ([Sa-sft, 2026](https://arxiv.org/html/2602.20162v1)) has not been evaluated when short classification anchors are interleaved with multi-step Chain-of-Thought mathematical reasoning.

## Key Insight

By switching from weight-penalty orthogonality to **post-backward gradient-space projection**, localizing the projection to **middle semantic layers (layers 8–21 of 28)**, and gating the projection by **cosine alignment ($\cos(-\nabla_A, u_j) < \tau$)** alongside lightweight L2 anchoring on $B$, a single shared LoRA adapter can block destructive interference while preserving constructive cross-task transfer.
