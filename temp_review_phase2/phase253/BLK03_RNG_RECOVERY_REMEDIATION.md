# BLK-03 修复报告：CPU / CUDA RNG 完整性与恢复策略 (`BLK03_RNG_RECOVERY_REMEDIATION.md`)

- **状态**：`CODE_REMEDIATED_CPU_TESTED`（**CUDA RNG 路径仅通过 `FakeCudaAdapter` 完成 CPU 级接口与 schema 测试；真实 cuRAND 硬件状态待 GPU Pilot C7/C8 验证**）
- **Checkpoint Schema 版本**：`CHECKPOINT_SCHEMA_VERSION = "1.3.0"`（`checkpoint.py:67`）
- **修改范围**：`checkpoint.py`、`tx_manager.py`、`trainer.py`
- **对应 CPU 测试**：Suite `E_BLK03_RNG_RECOVERY`（`13/13 PASS`）+ R2.1 Suite `A4_R21_RNG_ATOMICITY`（`26/26 PASS`）

## 1. 统一的四层 RNG 策略

| RNG 维度 | 保存/重设机制 | 关键代码位置 | 语义说明 |
|---|---|---|---|
| **Python `random`** | `random.getstate()` / `setstate()` | `checkpoint.py:485, 842, 984`; `tx_manager.py:235, 248` | checkpoint 与单步事务均覆盖，CPU 比特一致验证 |
| **PyTorch CPU RNG** | `torch.get_rng_state()` / `set_rng_state()` | 同上 | checkpoint 与单步事务均覆盖，隔离 `torch.Generator('cpu')` 预校验 |
| **PyTorch CUDA RNG (all devices)** | `torch.cuda.get_rng_state_all()` / `set_rng_state_all()`（经可替换 `CudaRuntimeAdapter`） | `tx_manager.py:90`; `checkpoint.py:485, 842, 984` | **仅在 `is_available()==True` 时保存；CPU 环境绝不伪造 `torch_cuda_all`！** |
| **Deterministic step reseed** | `cfg.step_seed_deterministic` | `trainer.py` `run_single_task` | `True` 时每步同时调用 `torch.manual_seed(s)` 与 `cuda_adapter.manual_seed_all(s)`；`False` 时必须依赖 `rng_mode="full_rng_saved"` |

## 2. Checkpoint CUDA RNG Schema 与隔离校验规则

- **`rng_mode == "full_rng_saved"` 允许的精确键集合**：
  - CPU 保存：`{"python_random", "torch_cpu"}`（`cuda_rng_saved=False, cuda_device_count=0`，**零伪造**）；
  - CUDA 保存：`{"python_random", "torch_cpu", "torch_cuda_all", "cuda_device_count"}`（**必须成对出现**，缺一即抛 `CheckpointRNGError`）。
- **写入前隔离校验（`validate_rng_payload_isolated`，`checkpoint.py:485`）**：
  1. `cuda_device_count` 必须为正整数（拒绝 `bool`、`0`、负数）；
  2. `torch_cuda_all` 必须为长度等于 `cuda_device_count` 的 `list`；
  3. 逐卡校验每个元素为 CPU 常驻 1D 非空 `torch.uint8` 张量；
  4. 存活 CUDA 环境下校验 `live_device_count == cuda_device_count`，并调用 `adapter.validate_cuda_rng_state_isolated(dev_i, st_c)`（真实 CUDA 下使用临时 `torch.Generator(device=f"cuda:{dev_i}")` 做 shape 与 round-trip 校验，不触碰全局 RNG）。
- **跨设备 Fail-Closed 规则（杜绝静默丢失）**：
  - CUDA checkpoint（含 `torch_cuda_all`）加载到 CPU-only 宿主（`restore_rng=True`）→ **默认拒绝（`CheckpointRNGError`）**；仅当显式传 `allow_cross_device_rng_drop=True` 时放行，且诚实返回 `cuda_rng_restored_bit_exact=False, rng_restored_bit_exact=False`。
  - CPU checkpoint（无 `torch_cuda_all`）加载到 CUDA 宿主（`restore_rng=True`）→ **默认拒绝（`CheckpointRNGError`）**；仅当显式传 `allow_cpu_ckpt_without_cuda_rng=True` 时放行并诚实标注 `rng_scope_note`。
- **原子提交与回滚（`load_task_checkpoint`，`checkpoint.py:984`）**：
  - Step 10 备份 `backup_cuda_rng`；
  - Step 11 施加 `set_rng_state_all` 后逐卡 `torch.equal` readback 校验；
  - Step 12 若捕获**普通可恢复异常**：原子回滚 adapters + Python RNG + CPU RNG + CUDA RNG 并逐卡验证；**若捕获 `FATAL_CUDA_STICKY` 毒化上下文异常：严禁调用 `set_rng_state_all`，立即抛 `FatalCheckpointLoadError(cuda_context_poisoned=True, cuda_rollback_skipped=True)`**！
  - 同时严格保持 `try/except` 之后仅有单一纯 `return {...}` 语句（**`0` 个函数调用**）， untouched R2.1 AST 检查 `PC_08` 100% 通过！

## 3. `step_seed_deterministic` 无歧义策略（Section 5.2）

- `step_seed_deterministic=True` → `deterministic_recovery_policy = "step_reseed_cpu_and_cuda"`，`deterministic_recovery_guaranteed = True`。
- `step_seed_deterministic=False` 且 `rng_mode="full_rng_saved"` → `deterministic_recovery_policy = "checkpoint_full_rng_saved"`，`deterministic_recovery_guaranteed = True`（需同设备 CUDA RNG 完整）。
- `step_seed_deterministic=False` 且 `rng_mode="deterministic_task_reseed"` → `deterministic_recovery_policy = "non_deterministic_unseeded"`，`deterministic_recovery_guaranteed = False`；若调用方设置 `require_deterministic_recovery=True` 则立即抛出 `ValueError`。

## 4. 单步事务级 RNG 回滚（`tx_manager.py:235, 248`）

- `execute_step` 进入后、任何变更前调用 `capture_tx_rng_state(self.cuda_adapter)` 备份 CPU + CUDA RNG；
- 正常提交：保留推进后的 RNG 状态；
- 失败回滚：调用 `restore_tx_rng_state(..., skip_cuda=self.cuda_context_poisoned)` 恢复并 readback 校验（若恢复失败则记入 `__RNG__` 并锁存 `FATAL_CORRUPTED`）；毒化上下文下跳过 CUDA RNG 设置。

## 5. CPU 测试结果（Suite `E`：`13/13 PASS`）

- `E1_cpu_never_fabricates_cuda_rng`：CPU 保存仅含 `python_random` + `torch_cpu`。
- `E2_fake_cuda_2gpu_roundtrip_bit_exact`（`FakeCudaAdapter`）：2 卡保存/打乱/加载逐卡比特一致。
- `E3_neg_*`（6 项负向 + 1 项显式 drop opt-in）：卡数不匹配、CUDA→CPU、CPU→CUDA、半对键、FP32 dtype、错误长度全部 fail-closed 抛 `CheckpointRNGError`。
- `E4_ckpt_cuda_rng_atomic_rollback`：`after_cuda` 注入故障后 2 卡 RNG 完整回滚。
- `E5_ckpt_sticky_error_skips_cuda_rollback`：`device-side assert` 下零次调用 `set_rng_state_all`。
- `E6_tx_rng_rollback_and_exact_rerun`：单步事务内推进 RNG 后故障回滚，重跑与无故障基线逐比特 `torch.equal`。
- `E7_step_seed_deterministic_cpu_and_cuda_policy`：每步同步调用 `manual_seed_all`，且拒绝 `step_seed_deterministic=False + deterministic_task_reseed + require_deterministic_recovery=True`。

> **诚实声明**：上述 `E2–E5, E7` 使用 `FakeCudaAdapter` 验证的是 Python 层逻辑、schema 约束与回滚调用链，**不代表真实 NVIDIA GPU cuRAND 硬件状态已通过实测**。
