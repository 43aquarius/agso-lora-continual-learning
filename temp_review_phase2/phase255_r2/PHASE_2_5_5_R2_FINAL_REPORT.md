# Phase 2.5.5-R2 最终报告：首次模型运行显存残留根因定位与双模型独立进程复验

**最终阶段判定：`PASS_MEMORY_ROOT_CAUSE_IDENTIFIED`**

> **判定边界与诚实披露**：
> 1. 本阶段在真正 OS 级隔离的 3 个全新 Python 进程（`warmup_control` PID `73`、`qwen25` PID `148`、`smollm2` PID `346`，父进程 PID `23` 从未导入 `torch`）中，**100% 逐字节查明了 Qwen2.5 `17.875 MiB`（`18,743,296 B`）与 SmolLM2 `16.250 MiB`（`17,039,360 B`）的真实来源**：全部来自 PyTorch 2.11+cu130 内部通过 `CUDACachingAllocator` 持久持有的 per-thread **cuBLAS / cuBLASLt Workspace**（`at::cuda::setWorkspaceForHandle` 与 `at::cuda::getCUDABlasLtWorkspace`，**情况 B**），**不存在任何真实 Python / GPU Tensor 引用泄漏**（两模型 `live_gpu_tensors_after = 0`，`17/17` 弱引用 100% 释放，进程退出后 `nvidia-smi` 归零至 `0.0 MiB`）。
> 2. 依第 5 节与第 9 节强制要求，本阶段**未修改原始 `8.0 MiB` 清理阈值、未将 `17.875 MiB` 计入预热基线以制造通过**；在原始冷启动/轻量探针基线下，两模型独立进程均**未通过**原始 `8.0 MiB` 阈值（`FAIL_MEMORY_CLEANUP`），因此**不宣称 `PASS_PHASE_2_5_5_R2_CLEANUP_VERIFIED`**，而按枚举如实判定为 **`PASS_MEMORY_ROOT_CAUSE_IDENTIFIED`**，并将原始标准结果与基线协议修订建议严格分离，等待独立审核。
> 3. **本阶段不是 M1–M5 正式实验，且不构成 M1–M5 正式实验授权**；所有历史阶段（`phase251_r2_1` 至 `phase255_r1`）均 100% 保持原样未修改。

## 1. 仓库基线、保护边界与执行环境

- **仓库与分支**：`43aquarius/agso-lora-continual-learning` | 工作分支 `review/phase-2-2-temp`（起始提交 `6839c6afd72f0f005398885dbf87d642ab0e56af`）
- **受保护 `main` HEAD**：`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`（未修改、未合并）
- **受保护生产脚本**：`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`（Blob SHA `9462f2c5aeb8509f52223ebb381a3fecaab4bab5`、SHA-256 `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87`，未修改）
- **受保护历史目录**：`phase251_r2_1`、`phase252`、`phase253`、`phase253_r1`、`phase254`、`phase254_r1`、`phase255`、`phase255_r1` 共 8 个目录 0 修改（`evidence/history_protection_verification.json`）；且复核了 R1 的 `SHA256SUMS.txt`（`68/68 OK`）与 `kaggle_outputs_sha256.txt`（`52/52 OK`）。
- **Kaggle 执行与配额审计（`evidence/kaggle_quota_audit.json`）**：
  - 账号与内核：`merivirrat` | `merivirrat/agso-lora-phase-2-5-5-r2-cuda-memory-forensics`（Version 1，终态 **`COMPLETE`**，`failureMessage: null`，`is_private=true`，单卡 `NvidiaTeslaT4`，`CUDA_VISIBLE_DEVICES=0`，零训练数据集、零 `pip` 变更）。
  - 执行时间：总挂钟 **`350.654s`**（`warmup_control 20.828s`、`qwen25 135.683s`、`smollm2 143.483s`，均远低于单模型 15 分钟 / 合计 30 分钟上限）。
  - GPU 计费：累计 `timeUsed` 由 `705.738s` 增至 **`1,074.876s`**，本次实际计费 **`369.138s`**（约 `6.15` 分钟）；`timeReserved = 0s`，剩余 **`20,525.124s / 21,600s`**（刷新时间 `2026-12-12T00:00:00.000Z`）。
- **源码完整性**：Phase 2.5.3-R1 `cpu_prototype/` 7 个 `.py` 文件与 R2 `diagnostics/` 5 个 `.py` 文件在子进程运行前均通过 SHA-256 **12/12 匹配**（`kaggle_outputs/cpu_prototype_sha256_verification.json`）。

## 2. 双模型独立进程与 Warmup-Only 对照核心结果

| 核验维度 | `warmup_control` (PID `73`) | `Qwen/Qwen2.5-1.5B-Instruct` (PID `148`) | `HuggingFaceTB/SmolLM2-1.7B-Instruct` (PID `346`) |
| :--- | :--- | :--- | :--- |
| **独立全新进程** | 是（父 PID `23` 未导 `torch`） | 是（零历史状态继承） | 是（零 Qwen 状态继承） |
| **P0 / P1 / P3-A / P3-B / P4** | N/A（仅 GEMM+SDPA+AdamW 预热） | **全 PASS**（P3-A 自然 `tot_act=0`；P3-B `CONTROLLED_ADVERSARIAL_TEST` 激活通过；P4 Checkpoint 通过） | **全 PASS**（P3-A 自然 `tot_act=0`；P3-B `CONTROLLED_ADVERSARIAL_TEST` 激活通过；P4 Checkpoint 通过） |
| **M5 默认参数核验** | `1.5 / 8 / 0.05` 一致 | `1.5 / 8 / 0.05` 一致 | `1.5 / 8 / 0.05` 一致 |
| **Base 权重全程 SHA-256** | N/A | **100% 不变**（`52e39304...`） | **100% 不变**（`1d765196...`） |
| **基线一（冷启动 `S0`）`allocated`** | `0 B` (`0.0 MiB`) | `0 B` (`0.0 MiB`) | `0 B` (`0.0 MiB`) |
| **基线二（探针预热 `S1`）`allocated`** | `0 B` (`0.0 MiB`) | `0 B` (`0.0 MiB`) | `0 B` (`0.0 MiB`) |
| **基线三（原 R1 M1）`allocated`** | N/A | `0 B` (`0.0 MiB`) | `0 B` (`0.0 MiB`) |
| **清理后 `S8` `allocated`** | **`8,519,680 B` (`8.125 MiB`)** | **`18,743,296 B` (`17.875 MiB`)** | **`17,039,360 B` (`16.250 MiB`)** |
| **清理后 `S8` `reserved` / `dev_used` / `pid_smi`** | `20.0` / `152.88` / `150.0 MiB` | `42.0` / `196.88` / `194.0 MiB` | `40.0` / `194.88` / `192.0 MiB` |
| **原始 8.0 MiB 阈值结果（`orig_delta`）** | N/A（`+8.125 MiB`） | **FAIL**（`+17.875 MiB > 8.0 MiB`） | **FAIL**（`+16.250 MiB > 8.0 MiB`） |
| **`cold_start` / `warmup` / `model_inc` / `probe` 差值** | `+8.125 / 0.0 / +8.125 / 0.0 MiB` | `+17.875 / 0.0 / +17.875 / 0.0 MiB` | `+16.250 / 0.0 / +16.250 / 0.0 MiB` |
| **清理后 8 秒时间线稳定性** | 5 秒恒定 `8,519,680 B` | 8 秒恒定 `18,743,296 B` | 8 秒恒定 `17,039,360 B` |
| **CUDA 健康探针（`S9`）** | **PASS** (`True`) | **PASS** (`True`) | **PASS** (`True`) |
| **存活 GPU Tensor 数（前 / 后）** | `0` / **`0`** | `0` / **`0`** | `0` / **`0`** |
| **弱引用生命周期审计（17 对象）** | N/A | **`17/17` 全部释放** (`alive=0`) | **`17/17` 全部释放** (`alive=0`) |
| **全局/模块 CUDA 持有者 & 异常栈** | `0` / `False` | `0` / `False` | `0` / `False` |
| **`S8` 活动块数与来源（Snapshot）** | `1` 块 (`8.125 MiB`) — `setWorkspaceForHandle` | `3` 块 (`8.75 + 8.125 + 1.0 MiB`) — `setWorkspaceForHandle` + `getCUDABlasLtWorkspace` | `2` 块 (`8.125 + 8.125 MiB`) — `setWorkspaceForHandle`（2 线程） |
| **子进程退出后 `nvidia-smi` 占用** | **`0.0 MiB`**（`apps=[]`） | **`0.0 MiB`**（`apps=[]`） | **`0.0 MiB`**（`apps=[]`） |

## 3. 代码修复判定

因法证证据明确证实为 **情况 B（PyTorch 内部 cuBLAS / cuBLASLt 持久工作区）** 且 **零真实 Python/GPU Tensor 引用泄漏**，依第 6 节“只有在实际找到代码缺陷后才能修复”的约束，本阶段**未改动任何模型清理逻辑、未改动任何 M5 算法或阈值**。详细逐字节调用栈与基线协议修订建议见同目录 `ROOT_CAUSE_ANALYSIS.md`。

## 4. 证据完整性与安全扫描结果

- `kaggle_outputs/kaggle_outputs_sha256.txt` 逐项校验 **`46/46 OK`**；
- 全目录 `SHA256SUMS.txt` 逐项校验全部通过（见 `evidence/schema_and_integrity_check.json`）；
- 全部 JSON 严格解析通过（无 `NaN`/`Infinity`），全部 CSV 格式合规；
- 禁止的权重文件（`*.safetensors`/`*.bin`/`*.pt`）、`__pycache__` 及密钥/Token/本地路径泄漏均为 **`0`**。

## 5. 停止声明

本阶段已完成根因定位、独立进程复验、证据归档与提交推送，立即停止，**不启动 M1–M5 正式实验**，等待 ChatGPT 独立审核。
