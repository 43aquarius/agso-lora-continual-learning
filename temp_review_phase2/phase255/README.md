# Phase 2.5.5 — Real-Model Compatibility & VRAM Pilot (Archival)

- **Overall Status**: `FAIL_REAL_MODEL_COMPATIBILITY`
- **`Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`)**: `FAIL_REAL_MODEL_COMPATIBILITY` (P0–P2 PASS; P3 FAIL `2/3` on `tot_act=0`; P4 `SKIPPED`; P5 FAIL `8/9` milestones & `+150.9248 MiB` cleanup delta)
- **`HuggingFaceTB/SmolLM2-1.7B-Instruct` (`31b70e2e869a7173562077fd711b654946d38674`)**: `FAIL_REAL_MODEL_COMPATIBILITY` (P0–P2 PASS; P3 FAIL `2/3` on `tot_act=0`; P4 `SKIPPED`; P5 FAIL `8/9` milestones & `+126.0977 MiB` cleanup delta)
- **Hardware**: Single `NVIDIA Tesla T4` (`CUDA_VISIBLE_DEVICES=0`), Driver `580.178.04`, CUDA `13.0`, PyTorch `2.11.0+cu130`

## Directory Contents

- `PHASE_2_5_5_FINAL_REPORT.md` — Complete archival report with exact P0–P5 results, P3 score/threshold root cause, P4 skip & P5 cleanup analysis, 7-category VRAM decomposition, and non-verified items.
- `SHA256SUMS.txt` — Complete SHA-256 manifest covering every file in `temp_review_phase2/phase255/`.
- `notebook/` — Original v2 `.ipynb` and `kernel-metadata.json`.
- `kaggle_outputs/` — Verbatim v2 Kaggle outputs (all **44/44** entries verified by `kaggle_outputs/kaggle_outputs_sha256.txt`) + Kaggle session log.
- `kaggle_pulled_notebook/` — v2 notebook and metadata pulled from Kaggle API.
- `kaggle_outputs_v1/` — Preserved v1 raw logs (`18.106s`, Cell 1 `FileNotFoundError`).
- `evidence/` & `git_baseline.json` — Protection boundary, historical SHA verification, quota/run audit, and strict schema/integrity check.
