# Phase 2.5.5-R2 根因分析：Qwen2.5 17.875 MiB 与 SmolLM2 16.25 MiB 显存残留的逐字节法证定位

**根因分类：情况 B — PyTorch 运行库内部持久分配（`CUDACachingAllocator` 托管的 per-thread cuBLAS / cuBLASLt Workspace）**

- **是否存在真实 Python / GPU Tensor 引用泄漏**：**否**（两模型独立进程清理后 `live_gpu_tensor_count = 0`、`orphan_cuda_storage_count = 0`、弱引用审计 **`17/17` 全部释放**、`caller_global_cuda_holders = []`、`module_global_cuda_holders = []`、`sys_exc_traceback_active = False`）。
- **是否修改原始 8.0 MiB 清理阈值**：**否**（原始冷基线验收标准下，两模型独立进程均如实记录为 **`FAIL_MEMORY_CLEANUP`**，本报告将“原始标准实测结果”与“基线协议修订建议”严格分离）。

## 1. 独立进程实测证据总览（4 个互异 Linux PID）

父 Notebook 进程（`PID 23`）**从未导入 `torch`、从未初始化 CUDA**，通过 `subprocess.run` 顺序启动 3 个完全独立的 Python OS 子进程（`CUDA_VISIBLE_DEVICES=0`，单卡 `Tesla T4`），子进程退出后父进程等待 3 秒并用 `nvidia-smi` 复核 GPU 显存归零：

| 独立进程 | PID | `S0` 冷启动 `allocated` | `S1` 轻量探针后 `allocated` | `S8` 清理后 `allocated` | `S8` 活动块数 | 存活 GPU Tensor 数 | 弱引用释放 | 进程退出后 `nvidia-smi` GPU 占用 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`warmup_control`**（无大模型） | `73` | `0 B` (`0.0 MiB`) | `0 B` (`0.0 MiB`) | **`8,519,680 B` (`8.125 MiB`)** | `1` | `0` | N/A | **`0.0 MiB`** (`[]`) |
| **`qwen25`**（独立进程） | `148` | `0 B` (`0.0 MiB`) | `0 B` (`0.0 MiB`) | **`18,743,296 B` (`17.875 MiB`)** | `3` | `0` | **`17/17` (`True`)** | **`0.0 MiB`** (`[]`) |
| **`smollm2`**（独立进程） | `346` | `0 B` (`0.0 MiB`) | `0 B` (`0.0 MiB`) | **`17,039,360 B` (`16.250 MiB`)** | `2` | `0` | **`17/17` (`True`)** | **`0.0 MiB`** (`[]`) |

## 2. PyTorch CUDA Allocator Snapshot 逐字节拆解与 C++ 调用栈证据

借助 `torch.cuda.memory._record_memory_history(enabled='all', context='all', stacks='all')` 与 `torch.cuda.memory._snapshot()`，三组进程在 `S8` 清理后保留的**每一个活动内存块**均精确还原至逐字节与完整 C++ 调用栈（原始证据见各目录 `active_allocation_summary.json` 与 `cuda_memory_snapshots.json`）：

### 2.1 `warmup_control`（PID `73`）— 仅执行一次 FP16 GEMM 即出现 `8.125 MiB`

- `S0`（冷启动）与 `S1`（`[1,2]*2` 轻量探针）后，`allocated = 0 B`。
- 执行一次独立作用域内的 `1536×1536` FP16 矩阵乘法并 `del` + `gc.collect()` + `torch.cuda.empty_cache()` 后（`S1b_post_fp16_gemm`），`allocated` 立即变为 **`8,519,680 B`（`8.125 MiB`）**，且在 `S8` 与 `S9` 维持不变，存活 Python GPU Tensor 为 **`0`**。
- **唯一活动块（`8,519,680 B`）完整分配调用栈**：
  ```text
  c10::cuda::CUDACachingAllocator::Native::NativeCachingAllocator::allocate(unsigned long)
  <- at::cuda::setWorkspaceForHandle(cublasContext*, c10::cuda::CUDAStream)
  <- at::cuda::getCurrentCUDABlasHandle()
  <- void at::cuda::blas::gemm_internal_cublas_half_helper<c10::Half>(...)
  <- at::native::addmm_out_cuda_impl(...)
  <- at::native::structured_mm_out_cuda::impl(...)
  ```
- 这证明 PyTorch 2.11+cu130 在首次执行 cuBLAS FP16 GEMM 时，会通过 **`CUDACachingAllocator::allocate`** 为当前线程的 `cublasContext` 分配一块 `8,519,680 B`（`8.125 MiB`）的持久工作区；因为该块经过 `CUDACachingAllocator` 分配且由 PyTorch C++ `CUDAContext` 持久持有，所以它**计入 `torch.cuda.memory_allocated()`**，且**不会被 `del model`、`gc.collect()` 或 `torch.cuda.empty_cache()` 释放**，直到进程退出。

### 2.2 `Qwen/Qwen2.5-1.5B-Instruct`（PID `148`）— `18,743,296 B = 17.875 MiB` 精确拆解

`S8` 残留的 `18,743,296 B`（与 Phase 2.5.5-R1 精确一致到单字节）由 **3 个活动块** 组成，全部来自 PyTorch C++ cuBLAS / cuBLASLt 工作区：

1. **Block 1：`9,175,040 B`（`8.750 MiB`，请求 `8,519,680 B`，因分配器块切分对齐多出 `0.625 MiB`）**
   - 调用栈：`NativeCachingAllocator::allocate` ← `at::cuda::setWorkspaceForHandle(cublasContext*, CUDAStream)` ← `at::cuda::getCurrentCUDABlasHandle()` ← `gemm_internal_cublas_half_helper<c10::Half>`（cuBLAS 句柄工作区）。
2. **Block 2：`8,519,680 B`（`8.125 MiB`，请求 `8,519,680 B`）**
   - 调用栈：`NativeCachingAllocator::allocate` ← `at::cuda::setWorkspaceForHandle(cublasContext*, CUDAStream)` ← `at::cuda::getCurrentCUDABlasHandle()` ← `at::cuda::getCUDABlasLtWorkspace()` ← `at::cuda::blas::gemm_and_bias<c10::Half, c10::Half>`（PyTorch autograd 反向线程 / `addmm` 路径的 cuBLAS 句柄工作区）。
3. **Block 3：`1,048,576 B`（`1.000 MiB`，请求 `1,048,576 B`）**
   - 调用栈：`NativeCachingAllocator::allocate` ← `at::cuda::getCUDABlasLtWorkspace()` ← `at::cuda::blas::gemm_and_bias<c10::Half, c10::Half>` ← `at::native::structured_addmm_out_cuda::impl`（cuBLASLt 带偏置融合 GEMM 工作区）。

**逐字节核对**：`9,175,040 + 8,519,680 + 1,048,576 = 18,743,296 bytes = 17.875000 MiB`（`100.00%` 完整解释，剩余未解释字节数为 **`0 B`**）。

### 2.3 `HuggingFaceTB/SmolLM2-1.7B-Instruct`（PID `346`）— `17,039,360 B = 16.250 MiB` 精确拆解

`S8` 残留的 `17,039,360 B` 由 **2 个活动块** 组成：

1. **Block 1：`8,519,680 B`（`8.125 MiB`）** + **Block 2：`8,519,680 B`（`8.125 MiB`）**
   - 调用栈均为：`NativeCachingAllocator::allocate` ← `at::cuda::setWorkspaceForHandle(cublasContext*, CUDAStream)` ← `at::cuda::getCurrentCUDABlasHandle()` ← `gemm_internal_cublas_half_helper<c10::Half>`（主前向线程与 autograd 反向线程各 1 块）。
   - **架构差异解释**：`Qwen2.5-1.5B` 具有 `qkv_bias = true`，会调用 `addmm` → `gemm_and_bias` → 额外分配 `1.0 MiB` 的 `getCUDABlasLtWorkspace()`；而 `SmolLM2-1.7B`（`LlamaForCausalLM`）具有 `qkv_bias = false`，不触发 `gemm_and_bias`，因此不分配该 `1.0 MiB` 块（且两块均未产生 `0.625 MiB` 块对齐差，故总计 `16.250 MiB`）。

**逐字节核对**：`8,519,680 + 8,519,680 = 17,039,360 bytes = 16.250000 MiB`（`100.00%` 完整解释，剩余未解释字节数为 **`0 B`**）。

## 3. 为什么 R1 中 SmolLM2 显示 `0.0 MiB` 而 Qwen2.5 显示 `+17.875 MiB`？

- 在 R1 中，两模型在**同一 Python 进程**内顺序执行。Qwen2.5 先运行，首次触发了上述 3 块 PyTorch 内部 cuBLAS / cuBLASLt 持久工作区（共 `17.875 MiB`），导致 Qwen2.5 相对 `0.0 MiB` 冷基线增量为 `+17.875 MiB`（触发 `FAIL_MEMORY_CLEANUP`）。
- 随后 SmolLM2 在同一进程内接续运行，其 `baseline_alloc_mib` 继承了 `17.875 MiB`；因为 SmolLM2 所需的两个线程 cuBLAS 工作区已存在且不需新工作区，故清理后仍为 `17.875 MiB`（增量 `0.0 MiB`）。
- 在 R2 彻底消除进程状态共享后，**两个独立新进程呈现完全一致的行为**：用户侧所有模型/优化器/LoRA/快照对象 100% 归零释放，仅余 PyTorch C++ 内部 cuBLAS/cuBLASLt 持久工作区（Qwen2.5 `17.875 MiB`、SmolLM2 `16.250 MiB`），并在进程退出后立即归还操作系统/驱动（`nvidia-smi` GPU 占用 `0.0 MiB`）。

## 4. 原始标准结果与基线协议修订建议（严格分离）

1. **原始标准结果（未作任何放宽）**：在原 `CLEANUP_DELTA_THRESHOLD_MIB = 8.0 MiB` 及冷启动/轻量探针基线下，Qwen2.5（`+17.875 MiB`）与 SmolLM2（`+16.250 MiB`）在独立进程中均**未通过**原始冷基线 `8.0 MiB` 阈值，R2 如实保留 `original_8mib_threshold_passed = false`，未将任何 FAIL 改写为 PASS。
2. **建议提交独立审核的基线协议修订方案（不放宽 8.0 MiB 用户泄漏阈值）**：
   - **方案一（推荐）**：在记录清理前基线之前，对前向与反向线程执行一次极小规模的 FP16 `addmm` / `mm` 预热以完成 cuBLAS / cuBLASLt 句柄初始化，或
   - **方案二**：在 P5 清理校验中，将 `live_gpu_tensor_count == 0`、`weakref_all_released == True`、与 `CUDACachingAllocator` 扣除 `setWorkspaceForHandle` / `getCUDABlasLtWorkspace` 后的用户级活动块 `<= 8.0 MiB` 作为联合判据（或在清理时显式调用 `torch._C._cuda_clearCublasWorkspaces()` 后再测 `allocated <= 8.0 MiB`，需先经审核确认）。
   - 以上修订建议**仅作提案提交 ChatGPT 独立审核，本阶段未擅自启用**。
