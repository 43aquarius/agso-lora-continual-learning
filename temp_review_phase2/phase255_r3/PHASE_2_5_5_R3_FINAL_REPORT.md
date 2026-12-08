# Phase 2.5.5-R3 最终验收报告：cuBLAS/cuBLASLt Workspace 主动释放、安全性及双模型显存清理复验

## 1. 最终状态判定

- **最终状态**：`PASS_PHASE_2_5_5_R3_MEMORY_CLEANUP`
- **双模型单进程状态**：
  - `Qwen/Qwen2.5-1.5B-Instruct`（revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`，PID `73`）：`PASS_PHASE_2_5_5_R3_MEMORY_CLEANUP`
  - `HuggingFaceTB/SmolLM2-1.7B-Instruct`（revision `31b70e2e869a7173562077fd711b654946d38674`，PID `281`）：`PASS_PHASE_2_5_5_R3_MEMORY_CLEANUP`
- **保护边界与停止声明**：本阶段未修改 `main`、未修改正式生产脚本 `train_loop4.py`、未修改任何历史目录或 `cpu_prototype/`、未修改 M5 数学参数与原始 `8.0 MiB` 验收阈值；未启动 M1–M5 正式实验，未将私有接口接入正式训练代码，R3 归档推送后立即停止等待独立审核。

## 2. 运行环境与进程隔离记录

- **Kaggle 内核**：`merivirrat/agso-lora-phase-2-5-5-r3-workspace-cleanup`（v1，Private，单卡 `Tesla T4`，`CUDA_VISIBLE_DEVICES=0`，最终状态 `COMPLETE`，`failureMessage=null`）
- **软件栈**：Python `3.13.16`，PyTorch `2.11.0+cu130`，CUDA `13.0`，Driver `580.178.04`，Transformers `5.20.2`，PEFT `0.21.2`，Accelerate `1.15.0`（未安装/升级任何包，未下载训练数据集）
- **环境变量完整记录（均未篡改）**：`CUDA_VISIBLE_DEVICES=0`，`CUBLAS_WORKSPACE_CONFIG=<UNSET>`，`CUBLASLT_WORKSPACE_SIZE=<UNSET>`，`TORCH_CUBLASLT_UNIFIED_WORKSPACE=<UNSET>`，`PYTORCH_CUDA_ALLOC_CONF=<UNSET>`，`PYTORCH_ALLOC_CONF=<UNSET>`
- **独立进程隔离**：父进程 PID `23` 全程未导入 `torch`（`parent_imported_torch=false`）；两子进程 PID 互不相同（`73` vs `281`），每个子进程启动前与退出后 `nvidia-smi` 显存占用均为 `0.0 MiB`（`active_compute_apps=[]`）。
- **总耗时与配额**：内核脚本总耗时 `316.495s`（Qwen2.5 `137.503s`，SmolLM2 `143.828s`，均远低于单模型 15 分钟与总计 30 分钟上限）；账号 `merivirrat` 本次实际计费 GPU 配额 `331.662s`（累计由 `1,074.876s` 升至 `1,406.538s`，剩余 `20,193.462s / 21,600s`）。

## 3. 双模型阶段 A / B / C / D 核心实测数据

| 阶段 / 指标 | Qwen2.5-1.5B-Instruct (PID 73) | SmolLM2-1.7B-Instruct (PID 281) |
| :--- | :--- | :--- |
| P0 / P1 / P3-A / P3-B / P4 | 全部 PASS（Base 权重全程 bit-exact） | 全部 PASS（Base 权重全程 bit-exact） |
| 阶段 A（原始不清理对照 P5-A）allocated | `18,743,296 B`（`17.875 MiB`） | `17,039,360 B`（`16.250 MiB`） |
| 第一次清理前 allocated / reserved | `18,743,296 B` / `44,040,192 B` | `18,087,936 B`（注 1）/ `44,040,192 B` |
| 阶段 B 第一次清理后（`empty_cache` 前）allocated / reserved | `0 B` / `44,040,192 B` | `0 B` / `44,040,192 B` |
| 阶段 B 第一次清理后（`empty_cache` 后）allocated / reserved | `0 B` / `0 B` | `0 B` / `0 B` |
| C1：cuBLAS GEMM（FP16 `torch.mm`）重建 | PASS（`8,519,680 B = 8.125 MiB`，1 块） | PASS（`8,519,680 B = 8.125 MiB`，1 块） |
| C2：cuBLASLt `addmm` 重建（snapshot 堆栈实证） | PASS（`+1,048,576 B = 1.000 MiB`，累计 `9.125 MiB`，2 块） | PASS（`+1,048,576 B = 1.000 MiB`，累计 `9.125 MiB`，2 块） |
| C3：Autograd 前向 + 反向传播 | PASS（累计 `18,087,936 B = 17.250 MiB`，3 块，梯度全有限） | PASS（累计 `18,087,936 B = 17.250 MiB`，3 块，梯度全有限） |
| C4：独立 Python 工作线程 GEMM + `addmm` | PASS（`join()` 正常，累计 `27,656,192 B = 26.375 MiB`，5 块） | PASS（`join()` 正常，累计 `27,656,192 B = 26.375 MiB`，5 块） |
| C5：第二次清理（释放全部 5 块） | PASS（`27,656,192 B -> 0 B`，`reserved -> 0 B`） | PASS（`27,656,192 B -> 0 B`，`reserved -> 0 B`） |
| C5：第三次幂等重复清理 | PASS（`0 B -> 0 B`，耗时 `0.0073 ms`） | PASS（`0 B -> 0 B`，耗时 `0.0068 ms`） |
| 阶段 D 最终 P5（原 8.0 MiB 阈值） | **PASS**（`0 B = 0.000 MiB <= 8.0 MiB`） | **PASS**（`0 B = 0.000 MiB <= 8.0 MiB`） |
| 活跃 GPU Tensor / 孤立 Storage / Weakref / 未解释分配 | `0` / `0` / `17/17 释放` / `0 B` | `0` / `0` / `17/17 释放` / `0 B` |
| CUDA 错误 / 健康探针 / 退出后 GPU 占用 | 零错误 / PASS / `0.0 MiB` | 零错误 / PASS / `0.0 MiB` |

> **注 1（SmolLM2 阶段 A 与第一次清理前差值说明）**：SmolLM2 在阶段 A 原始 P5-A 对照点精确复现 R2 数值 `17,039,360 B`（`16.250 MiB`，2 个 cuBLAS workspace 块）。随后在第一次清理前执行预清理暖机微基准（含 FP16 `addmm`），触发了 `1,048,576 B`（`1.000 MiB`）cuBLASLt workspace 分配，因此进入第一次清理时为 `18,087,936 B`（`17.250 MiB`，3 块），随后被 `torch._C._cuda_clearCublasWorkspaces()` 一次性全部释放至 `0 B`。

## 4. 性能微基准与开销评估（仅限单算子微基准，不外推长时训练吞吐）

| 性能指标（ms） | Qwen2.5-1.5B-Instruct | SmolLM2-1.7B-Instruct |
| :--- | :--- | :--- |
| 第一次 `_cuda_clearCublasWorkspaces()` 调用耗时 | `0.1162 ms` | `0.0965 ms` |
| 第一次清理后 `torch.cuda.empty_cache()` 耗时 | `189.2993 ms` | `192.5132 ms` |
| 第二次 `_cuda_clearCublasWorkspaces()` 调用耗时（5 块） | `0.0822 ms` | `0.0653 ms` |
| 第三次幂等重复清理耗时（0 块） | `0.0073 ms` | `0.0068 ms` |
| 清理前暖机 GEMM 中位数 | `0.2029 ms` | `0.1913 ms` |
| 清理后首次冷启动 GEMM 耗时 | `0.2832 ms` | `0.3455 ms` |
| 清理后稳态 GEMM 中位数 | `0.1300 ms` | `0.1953 ms` |
| **首次后续 GEMM 相比稳态 GEMM 额外耗时** | **`+0.1532 ms`** | **`+0.1502 ms`** |
| 清理前暖机 `addmm` 中位数 | `0.1882 ms` | `0.1841 ms` |
| 清理后首次冷启动 `addmm` 耗时 | `0.5487 ms` | `0.5354 ms` |
| 清理后稳态 `addmm` 中位数 | `0.1512 ms` | `0.1846 ms` |
| 首次后续 `addmm` 相比稳态 `addmm` 额外耗时 | `+0.3975 ms` | `+0.3508 ms` |
| 清理后 Autograd 前向 + 反向耗时 | `3.8488 ms` | `2.7519 ms` |

## 5. 第 12.1 节 19 项完整通过必要条件逐条核对

1. **Qwen 独立进程完成全部测试**：PASS（PID `73`，退出码 `0`）。
2. **SmolLM2 另一个独立进程完成全部测试**：PASS（PID `281`，退出码 `0`）。
3. **原始不清理对照数据完整保存**：PASS（`p5_original_before_workspace_clear.json` 双模型均完整保存）。
4. **两模型均正确调用 Workspace 清理接口**：PASS（5/5 安全门控全通过，`torch._C._cuda_clearCublasWorkspaces()` 执行成功）。
5. **第一次清理后显存活动块符合预期下降**：PASS（Qwen `18,743,296 B -> 0 B`；SmolLM2 `18,087,936 B -> 0 B`）。
6. **cuBLAS GEMM 重新创建 Workspace 成功**：PASS（双模型均经 `setWorkspaceForHandle` 重建 `8,519,680 B`）。
7. **cuBLASLt 路径被真实触发并重建 Workspace**：PASS（双模型均在 snapshot 堆栈中实证 `getCUDABlasLtWorkspace` 重建 `1,048,576 B`）。
8. **Autograd 反向传播通过**：PASS（双模型 loss 及权重/偏置/输入梯度全部有限）。
9. **独立工作线程路径通过**：PASS（双模型独立线程 `mm`+`addmm` 全部有限且 `join()` 干净退出）。
10. **第二次清理再次释放重建的 Workspace**：PASS（双模型 5 个活动块 `27,656,192 B` 全部释放至 `0 B`）。
11. **幂等性测试通过**：PASS（第三次清理 `0 B -> 0 B`，零异常）。
12. **两模型最终 P5 满足原始 8.0 MiB 标准**：PASS（双模型均为 `0.000 MiB <= 8.0 MiB`，`threshold_modified=false`）。
13. **两模型 Base 权重 SHA-256 全程不变**：PASS（`base_weight_bit_exact_all_stages=true`）。
14. **不存在真实 GPU Tensor 引用泄漏**：PASS（双模型 `live_gpu_tensor_count=0`，`orphan_cuda_storage_count=0`，`17/17` weakref 全释放）。
15. **CUDA 健康探针通过**：PASS（双模型 `health_probe_ok=true`）。
16. **所有线程结束、进程退出后 GPU 占用归零**：PASS（`post_exit_nvidia_smi.gpu_used_mib=0.0`，`active_compute_apps=[]`）。
17. **原始 M5 参数没有被修改**：PASS（`DEFAULT_MARGIN_GAMMA=1.5`，`DEFAULT_MAX_MARGIN_ITERS=8`，`DEFAULT_MAX_MARGIN_SHIFT_RATIO=0.05`）。
18. **历史目录、`main` 和生产脚本均没有修改**：PASS（详见 `evidence/history_protection_verification.json`）。
19. **所有证据和 SHA-256 核验通过**：PASS（`kaggle_outputs_sha256.txt` 47/47 通过，`SHA256SUMS.txt` 全量通过，JSON/CSV 零格式错误，零敏感信息泄漏）。
