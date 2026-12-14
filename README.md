# Output-Factor Anchoring (`B-anchor`) for Single-Adapter Continual Learning of LLMs

Research artifact and reproducibility archive for the manuscript:

> **Output-Factor Anchoring for Reducing Answer-Extraction Failure in Single-Adapter Continual Learning of Large Language Models**  
> Chang Tan (Dalian University of Technology)  
> Branch: `exp/phase-2-3-freeze` | Release Tag: `v1.0-kais-submission`

## Overview

Under a fixed single-adapter Low-Rank Adaptation ($\Delta W = BA$) budget without historical data replay, sequential fine-tuning of `Qwen/Qwen2.5-1.5B-Instruct` across a heterogeneous 6-task stress stream (`Finance -> ARC-Challenge -> GSM8K -> BoolQ -> CommonsenseQA -> AGNews`) and a held-out `MMLU-mini` probe exposes severe post-$T_3$ degradation on `GSM8K`, driven heavily by output-format and answer-extraction failure.

This branch archives the frozen 6-task three-seed replication study (9 matched runs across `seed in {42, 1024, 2026}`), single-seed (`s=42`) exploratory ablation screens (including negative $A$-projection ablations), mechanism diagnostics, and the compiled manuscript (`paper/agso_lora_paper.pdf`).

## Main Archived Results (Three Matched Execution Batches, $n=3$ Seeds)

| Method | OP (%) | BWT (%) | MMLU-mini Ret (%) | CCS | GSM8K Final (%) | Strict-Format Fail (%) | Total Extraction Fail (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `seq_lora` ($\lambda_B=0$) | `66.53 ± 1.57` | `-8.56 ± 2.69` | `87.23 ± 4.64` | `77.72 ± 2.68` | `17.50 ± 9.01` | `71.2` | `30.0 ± 27.5` |
| `B-anchor` ($\lambda_B=0.005$) | `68.56 ± 1.90` | `-6.36 ± 3.37` | `98.94 ± 1.84` | `82.69 ± 2.13` | `15.83 ± 6.29` | `27.1` | `14.6 ± 12.1` |
| `B-anchor` ($\lambda_B=0.05$) | **`72.48 ± 0.76`** | **`-2.11 ± 1.26`** | `98.23 ± 3.07` | **`85.28 ± 0.92`** | **`38.75 ± 4.51`** | **`22.9`** | **`0.0` (observed, 3/3 runs)** |

- **Negative $A$-Projection Ablations (`s=42`)**: Input-subspace gradient projection (`a_proj_only`) degraded performance relative to `B-anchor` alongside telemetry consistent with cumulative-$A_t$ subspace saturation.
- **Explicit Scope Boundaries**: All claims are bounded to one model (`Qwen/Qwen2.5-1.5B-Instruct`), one fixed 6-task order, $n=3$ seeds (with `seed=42` having participated in prior exploratory screening before retraining), unrun external baselines (EWC, L2-SP, O-LoRA are discussed conceptually only), and non-deterministic CUDA cross-batch variance (quantified in Section 6(c) of the paper).

## Repository Layout (Archived 6-Task Artifacts)

```text
.
├── paper/
│   ├── agso_lora_paper.tex              # Single-column KAIS manuscript source
│   ├── agso_lora_paper.pdf              # Compiled manuscript PDF
│   └── figures/                         # Programmatic matplotlib figures (PDF & PNG)
├── data/
│   ├── phase24_banchor_3seed_freeze/    # Frozen 3-seed protocol specification
│   ├── phase24_banchor_3seed_results/   # Raw per-seed JSON/CSV, paired diffs, gradient diagnostics
│   ├── phase24_ablation_screen/         # Single-seed (s=42) negative A-projection & pilot ablations
│   └── phase24_mechanism_validation/    # Anchor-strength & SVD-mode diagnostic logs
├── temp_review_phase27/
│   ├── SHA256SUMS.txt                   # Full integrity checksums for manuscript & audit files
│   └── final_submission_readiness.md    # Pre-submission verification record
└── kaggle_kernels/                      # Kaggle execution scripts
```

## Integrity Verification

Verify the manuscript, figures, and audit artifacts with:

```bash
cd temp_review_phase27 && sha256sum -c SHA256SUMS.txt
```

## License & Declarations

- **Funding**: No specific grant funding.
- **Competing Interests**: None declared.
- **AI Assistance Disclosure**: Generative AI tools were used for auxiliary research guidance, language polishing, and code suggestions; all experimental results, code, and manuscript text were verified by the author.
