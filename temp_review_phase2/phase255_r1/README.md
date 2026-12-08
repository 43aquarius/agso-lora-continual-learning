# Phase 2.5.5-R1 隔离证据目录说明

本目录（`temp_review_phase2/phase255_r1/`）保存 AGSO-LoRA 项目 **Phase 2.5.5-R1：真实大模型 M5 受控冲突激活、Checkpoint 与显存清理定向补测** 的全部原始证据与审计文件。

- **总体判定**：`PARTIAL_REAL_MODEL_REMEDIATION`
  - `Qwen/Qwen2.5-1.5B-Instruct`（`@ 989aa7980e4cf806f80c7fef2b1adb7bc71aa306`）：`FAIL_MEMORY_CLEANUP`（P0/P1/P3-B/P4 全通过，P5 `8/9` 通过、清理差值 `+17.8750 MiB > 8.0 MiB`）
  - `HuggingFaceTB/SmolLM2-1.7B-Instruct`（`@ 31b70e2e869a7173562077fd711b654946d38674`）：`PASS_PHASE_2_5_5_R1_TARGETED_REMEDIATION`（P0/P1/P3-B/P4/P5 `9/9` 全通过，清理差值 `0.0000 MiB`）
- **历史保护声明**：本目录为独立新增目录；`main`（`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`）、生产脚本 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`（Blob SHA `9462f2c5aeb8509f52223ebb381a3fecaab4bab5`）以及 `phase251_r2_1` 至 `phase255` 全部 7 个历史目录均 **0 修改**。
- **M1–M5 授权声明**：本阶段不构成对 M1–M5 正式实验的授权。

## 目录结构

- `PHASE_2_5_5_R1_FINAL_REPORT.md`：Phase 2.5.5-R1 最终审核报告（含 P0/P1/P3-A/P3-B/P4/P5 实测结果与无法独立核验项）。
- `PHASE_2_5_5_ERRATUM.md`：针对历史 `phase255/PHASE_2_5_5_FINAL_REPORT.md` 的独立勘误（纠正 `DEFAULT_MARGIN_GAMMA=1.5`、激活判据与 P5 计分逻辑，未修改原报告）。
- `git_baseline.json`：起始 Git 基线与受保护边界记录。
- `SHA256SUMS.txt`：本目录除自身外全部归档文件的 SHA-256 校验清单。
- `evidence/`：
  - `environment_report.json`、`device_report.json`：Kaggle 单卡 Tesla T4 实测环境与设备报告副本。
  - `source_integrity.json`：生产脚本、`phase253_r1/cpu_prototype/` 7 个原型文件与推送 Notebook 哈希记录。
  - `kaggle_quota_audit.json`：Kaggle 运行状态与 GPU 配额计费增量审计（本次 `311.321s`，累计 `705.738s / 21,600s`）。
  - `history_protection_verification.json`：受保护分支、生产脚本与 7 个历史目录未改动证明。
  - `schema_and_integrity_check.json`：严格 JSON、RFC-4180 CSV、`kaggle_outputs_sha256.txt`（`52/52 OK`）、权重文件禁令与敏感信息扫描结果。
- `notebook/`：推送至 Kaggle 的原始 `phase255_r1_targeted_remediation.ipynb` 与 `kernel-metadata.json`。
- `kaggle_pulled_notebook/`：从 Kaggle 拉回的已执行 Notebook 与元数据。
- `kaggle_outputs/`：Kaggle Version 1 全部原始输出（`52/52 OK`）与完整会话日志，含 `qwen25/` 与 `smollm2/` 分模型子目录。
