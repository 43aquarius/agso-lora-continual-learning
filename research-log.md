# Research Log

Chronological record of research decisions and actions. Append-only.

| # | Date | Type | Summary |
|---|---|---|---|
| 1 | 2026-11-29 | bootstrap | Completed multi-source literature survey on LLM Continual Learning (TRACE, O-LoRA, InfLoRA, Spurious Forgetting ICLR 2025, FAIR Sparse Memory Finetuning 2025, CLoRA ACL 2025, Sa-sft 2026, Orthogonality Dilemma 2026, Identifiable LoRA 2026). Identified 3 core gaps (Orthogonality Dilemma, A/B & layer asymmetry, optimizer momentum leakage). Formed 4 falsifiable hypotheses (H1–H4), locked Kaggle-compatible proxy benchmark (Qwen2.5-1.5B-Instruct, 4-task TRACE-inspired sequence + MMLU-mini held-out, CCS metric), and scaffolded `src/` runner. Waiting for user Kaggle API key to execute `run_001` baseline. |
| 2 | 2026-11-29 | report | Generated Bootstrap progress report (to_human/bootstrap-report-001.html) covering 2023-2026 survey, H1-H4 hypotheses, and locked Kaggle T4x2/P100 protocol. |
