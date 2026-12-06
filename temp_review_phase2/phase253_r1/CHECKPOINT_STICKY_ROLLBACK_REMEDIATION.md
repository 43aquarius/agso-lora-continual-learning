# P1 修复报告：Checkpoint 回滚 Sticky CUDA Error 即时终止 (`CHECKPOINT_STICKY_ROLLBACK_REMEDIATION.md`)

- **状态**：`CODE_REMEDIATED_MOCK_TESTED`（**通过 `FakeCudaAdapter` 与 `torch.Tensor.copy_`/`cpu` monkeypatch 验证 Python 控制流；真实 CUDA 驱动行为待 GPU Pilot C9 子进程实测**）
- **修改文件**：`temp_review_phase2/phase253_r1/cpu_prototype/checkpoint.py`（`1,495` 行，`load_task_checkpoint` `L984`，`_raise_rollback_sticky` `L1340`）
- **测试证据**：Suite `L_R1_P1_CHECKPOINT_STICKY_ROLLBACK`（**`9/9 PASS`**）+ R2.1 Suite `A1_R21_POST_COMMIT_ATOMICITY`（**`12/12 PASS`**，含 `PC_08` AST 0 尾随调用检查）

## 1. 复审发现与根因

Phase 2.5.3 的 `load_task_checkpoint()` Step 12 仅在入口检查原始 `commit_exc` 是否为 sticky CUDA error。若提交阶段抛出的是**普通 `RuntimeError`**，进入回滚循环后某次 `p.copy_(backup_adapters[n])` 才首次触发 `illegal memory access` / `device-side assert` / `unspecified launch failure`，旧代码仅将该异常追加至 `rb_errors` 后继续迭代剩余 Adapter、继续调用 `adapter.set_rng_state_all()` / `get_rng_state_all()` 并执行 `p.detach().cpu()` 全量回读，违背了“CUDA context 毒化后禁止继续发起 CUDA 操作”的安全原则。

## 2. 修复实现（`checkpoint.py:1340`）

在 `load_task_checkpoint()` 的 `except BaseException as commit_exc:` 分支中：

1. **原始提交异常为 sticky CUDA error**：保持原有立即 fatal 逻辑（`cuda_context_poisoned=True`, `cuda_rollback_skipped=True`）。
2. **新增集中终止辅助函数 `_raise_rollback_sticky(sticky_exc, stage=..., adapter_name=..., attempted=...)`**：
   - 将 `sticky_exc.__context__` 关联至 `commit_exc`（若尚未设置）；
   - 构造 `FatalCheckpointLoadError(status="FATAL_CHECKPOINT_LOAD")`，在 `details` 中完整记录 `cuda_context_poisoned=True`、`cuda_rollback_aborted_immediately=True`、`stage`、`failed_at_adapter`、`adapters_attempted_before_abort`、`total_adapters`、`original_error`、`rollback_sticky_error`、`failed_adapters`、`rollback_errors`；
   - 同步挂载属性 `fat.original_commit_exception = commit_exc` 与 `fat.rollback_sticky_exception = sticky_exc`；
   - 执行 `raise fat from sticky_exc`，**完整保留原始 commit 异常与 rollback sticky 异常双因果链**。
3. **四处即时分类拦截点**（任一命中立即退出，**后续零 CUDA 调用**）：
   - `adapter_rollback_copy`：单 Adapter `p.copy_()` 或其紧随的 `.detach().cpu()` readback 抛错；
   - `adapter_rollback_outer`：外层回滚块（含 `_inject_rollback_fault`）抛错；
   - `cuda_rng_rollback`：`adapter.set_rng_state_all()` 或 `adapter.get_rng_state_all()` 抛错；
   - `adapter_rollback_readback`：末尾逐张量 `.detach().cpu()` 复验循环抛错。
4. **普通可恢复 rollback 异常**：继续对剩余 Adapter 与 RNG 做 best-effort 恢复，但**必定抛出 `FatalCheckpointLoadError`**（`cuda_context_poisoned=False`），列出全部 `failed_adapters` 与 `rollback_errors`，绝不返回 `LOAD_COMMITTED`。
5. **AST 不变量保持**：`load_task_checkpoint()` 最后一个 `try/except` 之后仍是唯一的纯 `return {...}` 语句（**`0` 个函数调用**，`PC_08` 通过）。

## 3. 双故障测试结果（Suite `L`：`9/9 PASS`，**MOCK**）

| 用例编号 | 注入位置与错误类型 | 关键验证断言 |
|---|---|---|
| `L_illegal_mem_access_at_rb_idx_0` / `_3` | 普通 commit 失败后，monkeypatch `Tensor.copy_` 在回滚第 `0` / `3` 个 adapter 抛出 `illegal memory access` | `rollback_copies` 精确停在 `1` / `4`（总 `32`）；`copies_after_sticky == 0`；`cpu_calls_after_sticky == 0`；`FakeCudaAdapter` 后续调用 `== 0`（无 `set_rng_state_all`/`get_rng_state_all`/`empty_cache`）；`FATAL_CHECKPOINT_LOAD`；双异常链完整 |
| `L_device_side_assert_at_rb_idx_0` / `_3` | 同上，注入 `device-side assert` | 同上全部通过 |
| `L_launch_failure_at_rb_idx_0` / `_3` | 同上，注入 `unspecified launch failure` | 同上全部通过 |
| `L4_hook_inject_rollback_adapter_sticky` | 内置 `_inject_rollback_adapter_fault=(1, device-side assert)` | `attempted == 2`，无 `set_rng_state_all` |
| `L5_sticky_during_cuda_rng_rollback_stops_readback` | `set_rng_state_all` 抛出 `illegal memory access` | `stage == "cuda_rng_rollback"`，之后 `0` 次 `get_rng_state_all`、`0` 次 `.cpu()` |
| `L6_ordinary_rollback_error_best_effort_then_fatal` | `rb_idx=2` 注入普通 `OSError` | 继续完成剩余恢复与 RNG 恢复，最终抛 `FatalCheckpointLoadError(cuda_context_poisoned=False)` 并列出 `failed_adapters` |

> **诚实声明**：Suite `L` 全部基于 `FakeCudaAdapter` 与 `torch.Tensor.copy_`/`cpu` monkeypatch 在 CPU 执行，仅证明 Python 层控制流与调用计数为零，**不代表真实 CUDA 驱动与硬件已验证**。
