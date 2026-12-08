# Phase 2.5.5-R3：cuBLAS/cuBLASLt Workspace 主动释放、安全性与双模型显存清理复验

- **最终状态**：`PASS_PHASE_2_5_5_R3_MEMORY_CLEANUP`
- **验证内核**：`merivirrat/agso-lora-phase-2-5-5-r3-workspace-cleanup`（v1，单卡 Tesla T4，PyTorch `2.11.0+cu130`，CUDA `13.0`）
- **停止边界**：本目录仅包含 Phase 2.5.5-R3 实验性诊断代码、候选适配器、原始 Kaggle 输出与审核证据；未修改 `main`、`train_loop4.py`、历史目录或 `cpu_prototype/`，未启动 M1–M5 正式实验，等待独立审查。

## 目录结构

- `PHASE_2_5_5_R3_FINAL_REPORT.md`：完整双模型实测结果、微基准与 19 项必要条件验收报告
- `WORKSPACE_CLEAR_SAFETY_ANALYSIS.md`：PyTorch v2.11.0 源码机制、6 项安全问题、5 项前置门控与生产适用性分析
- `GIT_BASELINE.json` / `SOURCE_INTEGRITY.json` / `SHA256SUMS.txt`：基线、源码与全目录 SHA-256 校验清单
- `diagnostics/`：候选清理适配器（`workspace_clear_adapter.py`）、重建与线程测试（`workspace_recreation_tests.py`）、快照解析（`workspace_snapshot_audit.py`）及性能微基准（`workspace_performance_benchmark.py`）
- `tests/test_workspace_clear_cpu.py`：CPU 预检单测（9/9 通过）
- `notebook/`：Kaggle 验证 Notebook（`phase255_r3_workspace_cleanup_validation.ipynb`）与元数据（`kernel-metadata.json`）
- `kaggle_outputs/`：Kaggle 原始运行日志、汇总 JSON/CSV、`qwen25/` 与 `smollm2/` 全部原始证据（`kaggle_outputs_sha256.txt` 47/47 校验通过）
- `evidence/`：历史保护核验（`history_protection_verification.json`）、Kaggle GPU 配额审计（`kaggle_quota_audit.json`）与格式完整性扫描（`schema_and_integrity_check.json`）

## 核心结果速览

- `torch._C._cuda_clearCublasWorkspaces()` 在 Kaggle `PyTorch 2.11.0+cu130` 真实存在且可调用。
- **Qwen2.5-1.5B-Instruct**：阶段 A `17.875 MiB` -> 第一次清理 `0.000 MiB` -> C1–C4 重建至 `26.375 MiB`（5 块，含 cuBLASLt 与独立工作线程）-> 第二次清理 `0.000 MiB` -> 幂等清理 `0.000 MiB` -> 最终 P5 **PASS**（原 `8.0 MiB` 阈值）。
- **SmolLM2-1.7B-Instruct**：阶段 A `16.250 MiB`（预清理微基准后 `17.250 MiB`）-> 第一次清理 `0.000 MiB` -> C1–C4 重建至 `26.375 MiB`（5 块，含 cuBLASLt 与独立工作线程）-> 第二次清理 `0.000 MiB` -> 幂等清理 `0.000 MiB` -> 最终 P5 **PASS**（原 `8.0 MiB` 阈值）。
- 账号 `merivirrat` 本次实际计费 GPU 配额 `331.662s`（累计 `1,406.538s / 21,600s`）。
