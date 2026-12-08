# Phase 2.5.5-R2 隔离证据目录说明

本目录（`temp_review_phase2/phase255_r2/`）保存 AGSO-LoRA 项目 **Phase 2.5.5-R2：首次模型运行显存残留根因定位与双模型独立进程复验** 的全部诊断模块、Kaggle 原始法证输出、根因分析与完整性审计证据。

- **最终阶段判定**：`PASS_MEMORY_ROOT_CAUSE_IDENTIFIED`
- **核心结论**：在 3 个真正 OS 级隔离的全新进程（`warmup_control` PID `73`、`qwen25` PID `148`、`smollm2` PID `346`）中，经 PyTorch `torch.cuda.memory._snapshot()` C++ 调用栈、存活 GPU Tensor 清单（均为 `0`）与弱引用审计（两模型均 `17/17` 全部释放）100% 逐字节证实：Qwen2.5 残留的 `18,743,296 B`（`17.875 MiB`）与 SmolLM2 残留的 `17,039,360 B`（`16.250 MiB`）均为 **PyTorch C++ 内部通过 `CUDACachingAllocator` 持有的 per-thread cuBLAS / cuBLASLt Workspace**（`at::cuda::setWorkspaceForHandle`、`at::cuda::getCUDABlasLtWorkspace`，**情况 B**），无真实 Tensor 引用泄漏，且子进程退出后 `nvidia-smi` 立即归零至 `0.0 MiB`。
- **原始阈值诚实保留**：原始 `8.0 MiB` 冷基线阈值未被放宽，两模型独立进程在原始冷基线下仍如实记为 `FAIL_MEMORY_CLEANUP`；基线协议修订建议与原始结果严格分离，留待独立审核。
- **保护边界**：`main`（`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`）、生产脚本 `train_loop4.py`（Blob SHA `9462f2c5aeb8509f52223ebb381a3fecaab4bab5`）与 `phase251_r2_1` 至 `phase255_r1` 共 8 个历史目录均 **0 修改**；不构成 M1–M5 正式实验授权。

## 目录结构

- `PHASE_2_5_5_R2_FINAL_REPORT.md`：Phase 2.5.5-R2 最终报告。
- `ROOT_CAUSE_ANALYSIS.md`：逐字节与完整 C++ 调用栈根因分析及基线协议修订建议。
- `GIT_BASELINE.json` / `SOURCE_INTEGRITY.json` / `SHA256SUMS.txt`：基线、源码与全目录 SHA-256 校验清单。
- `diagnostics/`：4 个独立法证诊断模块（`cuda_memory_forensics.py`、`gpu_tensor_inventory.py`、`reference_lifetime_audit.py`、`memory_snapshot_parser.py`）与 `__init__.py`。
- `notebook/`：推送至 Kaggle 的 `phase255_r2_cuda_memory_forensics.ipynb` 与 `kernel-metadata.json`。
- `kaggle_pulled_notebook/`：从 Kaggle 拉回的已执行 Notebook 与元数据。
- `kaggle_outputs/`：Kaggle Version 1 全部原始输出（`46/46 OK`）与会话日志，含 `warmup_control/`、`qwen25/`、`smollm2/` 独立子目录。
- `evidence/`：`history_protection_verification.json`、`kaggle_quota_audit.json`、`schema_and_integrity_check.json`。
