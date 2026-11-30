# LLM Continual Learning Literature Survey (Bootstrap Reference Library)

Last Updated: 2026-11-29

## 1. Benchmarks & Problem Characterization

### TRACE: A Comprehensive Benchmark for Continual Learning in Large Language Models
- **Authors / Year**: Wang et al. (2023)
- **URL**: https://arxiv.org/abs/2310.06762
- **Key Findings**: Introduces 8 standardized continual learning datasets covering domain-specific tasks, multilingual understanding, code generation, and mathematical reasoning. Demonstrates severe degradation of general and reasoning capabilities after sequential fine-tuning (e.g., Llama2-chat 13B drops from 28.8% to 2% on GSM8K).
- **Relevance**: Serves as the blueprint for our Kaggle-feasible 4-task fast proxy sequence (domain classification + science QA + math reasoning + code/stance).

### Spurious Forgetting in Continual Learning of Language Models
- **Authors / Year**: ICLR 2025
- **URL**: https://openreview.net/forum?id=ScI7IlKGdI
- **Key Findings**: Distinguishes *spurious forgetting* (degradation caused by task-alignment, instruction-following, or output-format shift) from true parametric knowledge erasure. Shows a substantial share of apparent forgetting can be recovered with minimal alignment cues.
- **Relevance**: Directly motivates **H1** (separating $B$-driven output/style drift from $A$-driven representation drift) and **H4** (self-anchoring).

### Continual Learning of Large Language Models: Surveys (2024–2026)
- **URLs**: [CSUR 2025 / arXiv:2404.16789](https://arxiv.org/abs/2404.16789) · [An Evolving Framework (arXiv:2603.12658)](https://arxiv.org/html/2603.12658v1)
- **Key Findings**: Systematizes continual pre-training, continual instruction tuning, and continual alignment; categorizes mitigation into rehearsal/replay, regularization, architecture/PEFT expansion, and model merging.

## 2. Subspace & LoRA-Based Continual Learning

### O-LoRA: Orthogonal Subspace Learning for Language Model Continual Learning
- **Authors / Year**: Wang et al. (EMNLP Findings 2023)
- **URL**: https://arxiv.org/abs/2310.14152
- **Key Findings**: Constrains each new task's LoRA $A$ subspace to be orthogonal to past task subspaces ($A_t^\top A_{<t} \approx 0$), reducing interference without storing replay data.
- **Relevance**: Primary replay-free baseline (`run_002`). Limitation: strict orthogonality suppresses positive transfer between related tasks.

### InfLoRA: Interference-Free Low-Rank Adaptation for Continual Learning
- **Authors / Year**: Liang & Li (CVPR 2024)
- **URL**: https://arxiv.org/abs/2404.00228
- **Key Findings**: Designs low-rank adaptation subspaces orthogonal to historical task inputs and merges branches back into base weights ($W_t = W_{t-1} + A_t B_t$), maintaining constant parameter overhead across tasks.

### CLoRA: Controlled Low-Rank Adaptation with Subspace Regularization
- **Authors / Year**: Lu et al. (ACL 2025)
- **URL**: https://aclanthology.org/2025.acl-long.940/
- **Key Findings**: Regularizes LoRA subspace updates to bound output shift magnitude without replay.

### Mitigating the Orthogonality Dilemma (2026) & Making LoRA Identifiable (2026)
- **URLs**: [arXiv:2610.08312](https://arxiv.org/html/2610.08312v1) · [arXiv:2610.16664](https://arxiv.org/html/2610.16664)
- **Key Findings**: Highlights (1) the *Orthogonality Dilemma*—strict orthogonality blocks positive knowledge transfer and exhausts capacity over long task streams; and (2) functional asymmetry between LoRA's input factor $A$ (low-dimensional representation subspace) and output factor $B$ (task-specific adaptation).
- **Relevance**: Directly underpins our core **AGSO-LoRA** hypothesis (**H2**).

## 3. Sparsity, Optimizer Dynamics & Self-Replay

### Continual Learning via Sparse Memory Finetuning
- **Authors / Year**: Lin et al., FAIR at Meta & UC Berkeley (Oct 2025)
- **URL**: https://arxiv.org/html/2510.15103v1
- **Key Findings**: On a 1.3B base model learning 1K TriviaQA facts sequentially, NaturalQuestions F1 drops by **89%** (Full FT) and **71%** (LoRA), vs. only **11%** with TF-IDF-ranked sparse memory updates. Crucially discovers that AdamW's adaptive step sizes, momentum, and weight decay cause extra forgetting under sparse updates compared to SGD.
- **Relevance**: Motivates **H3** (task-boundary optimizer reset + salience-based Top-k rank updates).

### Talking to Yourself: Defying Forgetting in Large Language Models (Sa-sft)
- **Authors / Year**: arXiv:2602.20162 (Feb 2026)
- **URL**: https://arxiv.org/html/2602.20162v1
- **Key Findings**: Proposes mixing self-generated dialogues prior to fine-tuning without external replay data; achieves best results in 40/50 evaluation scenarios by counteracting style-induced parameter drift.
- **Relevance**: Motivates **H4** (5% zero-external-data self-anchoring stacked with AGSO-LoRA).

## 4. Synthesized Research Gaps
1. **Orthogonality vs. Positive Transfer**: Need directional, alignment-gated orthogonality rather than blind orthogonality.
2. **Factor & Layer Asymmetry**: Need controlled decoupling of $A$ (subspace) vs. $B$ (output/style) across transformer depths.
3. **Optimizer Leakage**: Need controlled ablation of AdamW state reset and sparse rank masking in sequential LoRA.
