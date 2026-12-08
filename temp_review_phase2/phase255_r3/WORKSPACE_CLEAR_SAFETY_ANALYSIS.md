# Phase 2.5.5-R3: `torch._C._cuda_clearCublasWorkspaces()` 安全性与工程适用性分析

## 1. 研究对象与接口定位

本分析聚焦 PyTorch 内部私有接口 `torch._C._cuda_clearCublasWorkspaces()`。需要明确：

- **非稳定公开 API**：该接口位于私有命名空间 `torch._C`，不属于 PyTorch 公开稳定 API 契约，未来小版本或大版本升级中可能改名、移除或改变语义。
- **PyTorch v2.11.0 源码参考**：
  - `aten/src/ATen/cuda/CublasHandlePool.cpp`（https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/cuda/CublasHandlePool.cpp）
  - `torch/csrc/cuda/Module.cpp`（https://github.com/pytorch/pytorch/blob/v2.11.0/torch/csrc/cuda/Module.cpp）
- **当前真实运行环境实测能力**：
  - 运行平台：Kaggle 单卡 `Tesla T4`（`CUDA_VISIBLE_DEVICES=0`，Driver `580.178.04`）
  - PyTorch / CUDA：`2.11.0+cu130` / `CUDA 13.0`
  - `hasattr(torch._C, "_cuda_clearCublasWorkspaces") == True`，`callable == True`

## 2. 源码层面机制与 6 项核心安全问题分析

在 PyTorch v2.11.0 中，`at::cuda::clearCublasWorkspaces()` 清空 `cublas_handle_stream_to_workspace()` 与 `cublaslt_handle_stream_to_workspace()` 两个内部 map，释放由 PyTorch `CUDACachingAllocator` 托管的 cuBLAS / cuBLASLt 工作区缓冲（返回至缓存池；后续显式调用 `torch.cuda.empty_cache()` 才向 CUDA driver 归还 segment）。

清空 map 后，已有 `cublasHandle_t` 内部仍可能保留旧 workspace 指针，因此逐条回答任务书第 3.2 节提出的 6 项核心安全问题：

1. **清理时是否已完成所有 CUDA 操作**：必须先在目标设备执行 `torch.cuda.synchronize(device)`，确保队列中不存在尚未完成的异步 GEMM/addmm kernel。否则释放的 workspace 缓冲可能被 allocator 复用并覆盖仍在读写的 kernel 暂存区，触发非法访存（illegal memory access）或静默数值损坏。
2. **清理过程中是否有其他线程仍在使用 handle**：PyTorch 的 cuBLAS handle 池与 workspace map 存在跨线程生命周期耦合。若后台 Python/C++ 工作线程仍在提交 CUDA 运算，主线程调用 `clearCublasWorkspaces()` 会造成竞态条件。因此在 R3 候选适配器中强制要求 `no_active_worker_threads` 门控通过（仅允许在确认所有相关工作线程已 `join()` 退出后调用）。
3. **清理后下一次 `getCurrentCUDABlasHandle()` 是否重新分配并设置 workspace**：**实测已证实**。在 C1（FP16 `torch.mm`）中，清理归零（`0 B`）后的首次 GEMM 经 `at::cuda::getCurrentCUDABlasHandle()` -> `at::cuda::setWorkspaceForHandle(cublasContext*, c10::cuda::CUDAStream)` 自动重新分配了 `8,519,680 B`（`8.125 MiB`）cuBLAS workspace，输出全部有限（`all_finite == True`），零 CUDA 错误。
4. **清理后下一次 `getCUDABlasLtWorkspace()` 是否重新获取或分配 workspace**：**实测已证实**。在 C2（FP16 `torch.addmm`）中，双模型均在 snapshot C++ 堆栈中直接观测到 `at::cuda::getCUDABlasLtWorkspace()` 分配了 `1,048,576 B`（`1.000 MiB`）cuBLASLt workspace，与 `8.125 MiB` cuBLAS workspace 合计 `9,568,256 B`（`9.125 MiB`），输出全部有限。
5. **是否存在重复释放、悬空指针、非法访存或 CUDA context 损坏风险**：
   - 在严格满足 5 项前置门控条件下，双模型分别完成：第一次清理 -> C1 GEMM -> C2 addmm -> C3 Autograd 反向传播 -> C4 独立工作线程 GEMM+addmm -> 第二次清理（一次性清空 5 个 workspace 块，共 `27,656,192 B = 26.375 MiB`）-> 第三次幂等重复清理（`0 B -> 0 B`）-> 最终 CUDA 健康探针。全程 `cuda_poisoned == False`，未发生重复释放、悬空指针或非法访存。
   - 但在违反前置条件（异步 kernel 未同步、活跃工作线程并发运行、CUDA Graph 捕获期间、或已存在 sticky CUDA error）时，上述风险真实存在，必须通过 fail-closed 拦截。
6. **清理后的首次计算与后续连续计算是否正常**：**实测全部正常**。双模型 C1/C2/C3/C4 全部通过，首次冷启动 GEMM 相比稳态中位数多耗时仅 `0.1532 ms`（Qwen2.5）与 `0.1502 ms`（SmolLM2）；首次冷启动 `addmm` 多耗时 `0.3975 ms`（Qwen2.5）与 `0.3508 ms`（SmolLM2）。

## 3. 候选适配器 5 项前置安全门控（Fail-Closed 设计）

`diagnostics/workspace_clear_adapter.py` 实现了独立实验性候选适配器 `safe_clear_cublas_workspaces()`，严格执行 5 项前置安全门控（任一不满足即拒绝调用并原样返回 fail-closed 状态，不修改 M5 算法逻辑）：

1. `authorized_boundary`：仅允许在显式授权的训练/评测/清理边界调用（默认关闭）。
2. `no_sticky_cuda_error`：若已标记或检测到 sticky CUDA error，严禁继续调用清理 API。
3. `no_active_transaction`：确认当前不存在进行中的 M5 事务（`M5TransactionalStepManager`）。
4. `no_active_worker_threads`：确认无活跃并发工作线程（所有工作线程已停止并 `join`）。
5. `not_in_cuda_graph_capture`：通过 `torch.cuda.is_current_stream_capturing()` 确认当前未处于 CUDA Graph 捕获阶段。

CPU 预检单测（`tests/test_workspace_clear_cpu.py`，9/9 通过）已覆盖上述全部门控拒绝分支、API 缺失回退分支与幂等分支；Kaggle T4 真实运行中，双模型在阶段 B 与阶段 C5 均录得 5/5 门控全部通过。

## 4. “R3 验证通过”与“正式生产集成获批”的严格区分

| 维度 | A. R3 验证通过（当前状态） | B. 正式生产集成获批（尚未达成） |
| :--- | :--- | :--- |
| 适用范围 | 仅限当前固定环境（Kaggle Tesla T4、PyTorch `2.11.0+cu130`、CUDA `13.0`、单卡无 CUDA Graph、Qwen2.5-1.5B 与 SmolLM2-1.7B 独立进程验证路径） | 需覆盖多 PyTorch/CUDA 版本矩阵、长时多任务持续学习训练与潜在升级场景 |
| API 稳定性 | 已实测可用并验证释放/重建/再释放/幂等 | `torch._C._cuda_clearCublasWorkspaces` 属内部私有接口，无跨版本 ABI/API 承诺 |
| 并发与多 Stream | 已验证单流同步与已 `join()` 工作线程后的跨线程 workspace 清理 | 需额外审查多 Stream、DDP/FSDP、DataLoader 异步预取与 CUDA Graph 交互 |
| 性能影响边界 | 微基准显示单次调用耗时 `< 0.12 ms`、`empty_cache()` 约 `189–193 ms`、冷启动重建 `< 0.40 ms` | 严禁仅凭微基准外推多小时正式训练吞吐；若引入，仅应置于任务/模型卸载边界而非每个 step |
| 生产代码状态 | 候选适配器仅存放于 `temp_review_phase2/phase255_r3/diagnostics/workspace_clear_adapter.py` | **未修改 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`，等待独立审查决策** |

## 5. 结论与审查建议

建议将本阶段实测证据与候选适配器 `diagnostics/workspace_clear_adapter.py` 一并提交**独立技术审查**，评估其作为正式训练中**仅限任务切换/模型卸载安全边界触发、默认关闭、显式开关控制且版本探测 fail-closed 的可选清理机制**；在独立审查正式批准前，不得修改正式训练脚本，也不得将该私有接口视为已通过生产认证的常规特性。
