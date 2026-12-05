# BLK-04 修复报告：CUDA 同步边界与不可恢复错误分类 (`BLK04_CUDA_ERROR_BOUNDARY_DESIGN.md`)

- **状态**：`CODE_REMEDIATED_CPU_TESTED`（**真实 CUDA 异步错误与子进程 `device-side assert` 隔离待 GPU Pilot C5/C9 实测**）
- **修改范围**：`temp_review_phase2/phase253/cpu_prototype/tx_manager.py`（`1,284` 行）、`checkpoint.py`（`1,422` 行）
- **对应 CPU 测试**：Suite `D_BLK04_TX_ROLLBACK_AND_ERRORS`（`15/15 PASS`）

## 1. 显式可测试 CUDA 同步策略 (`sync_cuda_boundary`, `tx_manager.py:175`)

彻底摒弃“依赖 M5 内部 `.cpu()` 偶然触发同步”的脆弱设计，将同步封装为统一可测试函数 `sync_cuda_boundary(device, reason=..., cuda_adapter=..., sync_log=...)`，在以下**全部 6 类路径**显式调用并记录审计事件 `self.sync_events`：

| 同步点 `reason` | 覆盖场景 | 代码位置 |
|---|---|---|
| `post_optimizer_step_no_anchors` | **Task 0** 与任意 `not ancs` 的空锚点路径 | `tx_manager.py` `OPTIMIZER_STEP` 后 |
| `post_optimizer_step_use_m5_false` | **`use_m5=False`** 消融/基线路径 | 同上 |
| `post_optimizer_step_with_anchors` | 有锚点的标准 M5 路径（在进入求解前确认 `opt.step()` 无异步 CUDA 错误） | 同上 |
| `oom_context_health_probe` | 捕获可恢复 CUDA OOM、释放梯度与 `empty_cache()` 后，**回滚前探活** | `tx_manager.py` `except BaseException` OOM 分支 |
| `pre_single_rollback_verify` | 单模块 `_restore_single` 回读校验前 | `tx_manager.py` `_restore_single` |
| `pre_full_rollback_verify` | 整步 `_restore_all_best_effort` 回读校验前（仅当 `not cuda_context_poisoned`） | `tx_manager.py` `_restore_all_best_effort` |

## 2. 异常分类器 (`classify_cuda_exception`, `tx_manager.py:149`)

| 分类枚举 | 识别规则 | 恢复策略 |
|---|---|---|
| **`FATAL_CUDA_STICKY`** | `FatalCudaContextError` 或异常文本命中 `FATAL_CUDA_STICKY_MARKERS`（`illegal memory access` / `cudaErrorIllegalAddress` / `device-side assert` / `cudaErrorAssert` / `unspecified launch failure` / `cudaErrorLaunchFailure` / `hardware stack error` / `hardware error` / `uncorrectable ecc` / `ecc error` / `misaligned address` / `illegal instruction` / `invalid device context` / `cuda context is poisoned`） | 1. 设置 `self.cuda_context_poisoned = True`；<br>2. 立即 `_latch_fatal()`（状态 `FATAL_CORRUPTED`，`healthy=False`）；<br>3. **严禁调用任何 CUDA 回滚、`empty_cache()`、`zero_grad` CUDA 工作或 `set_rng_state_all()`**；<br>4. 用 `raise FatalCudaContextError(...) from step_exc` 保留原始异常栈；<br>5. 拒绝后续一切 `execute_step` 调用，要求外部 runner 重启进程并从最近完整 checkpoint 恢复。 |
| **`RECOVERABLE_CUDA_OOM`** | `torch.OutOfMemoryError` / `torch.cuda.OutOfMemoryError` 或消息同时含 `out of memory` 与 `cuda/cudnn/cublas/gpu/allocator` | 见 §3 七步安全回滚序列。 |
| **`BASE_INTERRUPT`** | `KeyboardInterrupt` / `SystemExit` 等非 `Exception` `BaseException` | 先 `zero_grad(set_to_none=True)`，上下文健康时执行原地回滚 + RNG 恢复，**绝不吞掉**，原样 `raise`。 |
| **`RECOVERABLE_EXCEPTION`** | 普通 Python `Exception` | 先 `zero_grad(set_to_none=True)`，执行原地回滚 + RNG 恢复，返回 `CLEAN_STEP_ROLLBACK`（Trainer fail-closed 抛 `RecoverableStepAbort`）。 |

> **关键细节修复**：单模块 M5 循环内部 `except Exception as mod_exc:` 遇到 `FATAL_CUDA_STICKY` 或 `RECOVERABLE_CUDA_OOM` 时，**立即 `raise` 透传到外层总处理器**，绝不局部调用 `_restore_single`！同时 `checkpoint.py` Step 12 回滚也接入了 `classify_cuda_exception`。

## 3. 可恢复 OOM 七步安全回滚序列

1. 释放不再需要的全部梯度：`opt.zero_grad(set_to_none=True)`（在回滚**之前**立即腾出 `~44.19 MiB` 梯度显存）；
2. 验证 `all(p.grad is None for p in all_trainable)` 并记录 `grads_cleared_before_rollback=True`；
3. `gc.collect()` 清理临时张量循环引用；
4. `cuda_adapter.empty_cache()` 归还缓存块；
5. 调用 `sync_cuda_boundary(..., reason="oom_context_health_probe")` 验证 CUDA context 仍然健康（**若探活抛错，立即升级为 `FatalCudaContextError` 并跳过回滚！**）；
6. 原地 `copy_` 恢复全部参数与 `optimizer.state`（见 `BLK05_ROLLBACK_MEMORY_REMEDIATION.md`），不产生多余 GPU 双份副本；
7. 逐张量 + scheduler + RNG 比特级校验；任何校验失败或二次 OOM 立即 `_latch_fatal()` 抛 `FatalTransactionError`，**绝不**误报 `CLEAN_STEP_ROLLBACK`。

## 4. CPU 测试结果（Suite `D`：`15/15 PASS`）

- `D1_sync_*`（3/3）：`Task 0`、`use_m5=False`、有锚点三条路径均精确记录对应 `sync_events`。
- `D2_error_classifier_matrix`：全部 9 类异常文本/类型分类精确匹配。
- `D3_sticky_*_skips_rollback`（3/3）：`illegal memory access`、`device-side assert`、`unspecified launch failure` 均触发 `FatalCudaContextError`、保留 `__cause__`、`_restore_all_best_effort` 调用次数 **`0`**、`set_rng_state_all` 与 `empty_cache` 调用次数 **`0`**、后续调用被 `FatalTransactionError` 拦截。
- `D4_recoverable_oom_frees_grad_probes_and_rolls_back`：Spy 证实进入 `_restore_all_best_effort` 时梯度已全 `None`，完成 `gc`、`empty_cache`、健康探活、参数/AdamW/scheduler/CPU+CUDA RNG 完整回滚。
- `D5_oom_failed_health_probe_escalates_fatal`：OOM 后探活发现 `illegal memory access`，立即升级 `FatalCudaContextError` 且 `rollback_attempted=False`。
- `D6_rollback_*`（4/4）：`post_opt`、`post_sched`、`KeyboardInterrupt`、`SystemExit` 全部原子回滚并正确 re-raise。
- `D7_double_fault_latches_fatal`：主故障 + 回滚故障锁存 `FATAL_CORRUPTED`。
- `D8_ckpt_save_interrupt_preserves_old_and_cleans_tmp`：`os.replace` 模拟 `ENOSPC` 后旧 checkpoint SHA-256 完好且 `.tmp.*` 残留为 `0`。
