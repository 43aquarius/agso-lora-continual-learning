# BLK-05 修复报告：回滚峰值、BF16 指纹与运行时数据迁移 (`BLK05_ROLLBACK_MEMORY_REMEDIATION.md`)

- **状态**：`CODE_REMEDIATED_CPU_TESTED`（**真实 T4 GPU 显存峰值与 PCIe 加速比待 GPU Pilot Stage C5/D 实测**）
- **修改范围**：`tx_manager.py`、`checkpoint.py`、`trainer.py`、`m5_math.py`
- **对应 CPU 测试**：Suite `F_BLK05_BF16_FINGERPRINT`（`6/6 PASS`）+ Suite `G_BLK05_ROLLBACK_ALLOC_CACHE`（`4/4 PASS`）+ Suite `D4/D7`

## 1. 消除 `_clone_to_device` 跨设备双份 GPU 分配（`tx_manager.py:412`）

- **修复前**：`obj.detach().to(device=device).clone()` — 当源在 CPU、目标在 CUDA 时，`.to(device)` 已分配新 GPU 张量，紧接 `.clone()` 立即再分配第二份相同 GPU 张量（叠加旧 `opt.state` 共 3 份，Qwen 整步回滚额外峰值 **`+90.94 MiB`**）。
- **修复后**：
  - `_clone_to_device(obj, device)` 仅在 `t.device == target`（同设备防 aliasing）时调用 `.clone()`；跨设备仅调用一次 `t.to(device=target)`；
  - `fast_clone_obj` 与 `SNAPSHOT` 阶段同理：CUDA→CPU 时 `.cpu()` 已分配新 CPU 张量，不再追加多余 `.clone()`；
  - 静态扫描 `evidence/static_code_audit_phase253.json` 确认 `has_redundant_to_device_dot_clone = false`（0 处残留）。

## 2. 原地 `copy_` Optimizer State 恢复（`tx_manager.py:435` `_restore_state_dict_inplace`）

- 对已存在且 `shape == sv.shape and dtype == sv.dtype and device == target` 的目标张量，直接执行 **`ev.copy_(sv)`**（零新增 GPU 分配，对象身份 `id(v)` 与底层地址 `v.data_ptr()` 完全不变）；
- 对原本不存在的 `step=0` 状态：`opt.state.pop(param, None)` 并校验彻底删除（`deleted_states` 计数）；
- 对部分创建的 `opt.state[param]`（例如含多余临时键）：删除快照中不存在的多余键（`deleted_keys` 计数），缺失键经单次 `_clone_to_device` 补建；
- 参数本身恢复亦由 `m["B"].copy_(Bo_cpu.to(dev))` 改为直接 `m["B"].copy_(Bo_cpu)`（`checkpoint.py` 同步优化），消除单模块临时 GPU 副本；
- 任何恢复异常或 readback 不一致立即触发 `_latch_fatal()` 抛 `FatalTransactionError`，绝不误报 `CLEAN_STEP_ROLLBACK`。

## 3. OOM 梯度释放顺序重构（`tx_manager.py` `except BaseException`）

- **修复前**：`opt.zero_grad(set_to_none=True)` 仅在 `finally:` 中执行，**晚于**回滚，导致 OOM 回滚时仍占着 `44.19 MiB`（Qwen）/ `42.00 MiB`（SmolLM2）无用梯度。
- **修复后**：进入可恢复回滚前**立即**调用 `opt.zero_grad(set_to_none=True)` → 验证 `all(p.grad is None)` → `gc.collect()` → `cuda_adapter.empty_cache()` → `sync_cuda_boundary("oom_context_health_probe")` → 原地 `copy_` 回滚。Suite `D4` spy 实证进入 `_restore_all_best_effort` 时梯度已 100% 为 `None`。

## 4. BF16 安全原始字节指纹（`checkpoint.py:716` `tensor_raw_bytes`）

- **修复前**：`arr.numpy().tobytes()` 对 `torch.bfloat16` 直接抛出 `TypeError: Got unsupported ScalarType BFloat16`（Suite `F2` 已实证该旧路径崩溃）。
- **修复后**：
  ```python
  if t.numel() == 0:
      return b""
  arr = t.detach().cpu().contiguous()
  return arr.reshape(-1).view(torch.uint8).numpy().tobytes()
  ```
- **特性**：支持 `FP32`、`FP16`、`BF16`、整数、布尔；**零浮点数值转换**（`+0.0` 与 `-0.0` 字节严格区分，单 bit LSB 翻转必改哈希）；正确处理转置/切片等非 contiguous 视图、0-D 标量与空张量；`compute_base_weight_fingerprint`（`checkpoint.py:730`）在头部写入 `name|shape|dtype\n` 防止同字节不同 shape/dtype 碰撞。

## 5. `prev_b_snapshots` 与 `SubspaceBank` 任务级 GPU 运行时缓存

- **控制开关**：`PrototypeRunConfig.use_gpu_runtime_cache`（默认 `True`；在 `device.type == "cpu"` 时自动成为零拷贝 no-op，**完全不影响 CPU-only 测试**）。
- **`prev_b_snapshots` 缓存（`trainer.py` `run_single_task`）**：任务开始时（`t_idx > 0`）将 CPU canonical `prev_b_snapshots` 一次性复制到模型设备；micro-batch 内直接命中 `prev_b_runtime_cache`；任务结束或任意 abort（`ALL_LABELS_MASKED`、`NonFiniteGradAbort`、`RecoverableStepAbort`）时立即 `.clear()` 释放；CPU `prev_b_snapshots` 保持 canonical copy 供 checkpoint 与下一任务更新。
- **`SubspaceBank` 缓存（`m5_math.py:234-275`）**：新增 `prepare_device_cache()`、`release_device_cache()`、`device_cache_stats()`；`update_from_lora_a()` 自动失效旧缓存键；`state_dict()` 始终仅序列化 CPU canonical `self.bases`。
- **公式估算收益（`B=4, S=384, r=16, grad_accum=4, k=48`）**：
  - Qwen2.5-1.5B：仅增 **`+55.78 MiB`** VRAM（`21.00 + 34.78 MiB`，占 T4 `0.36%`），每步 PCIe S1 流量从 **`307.12 → 188.34 MiB/步`**（**−38.7%**，150 步省 **`17.40 GiB`**）；
  - SmolLM2-1.7B：仅增 **`+52.50 MiB`** VRAM（`21.00 + 31.50 MiB`，占 T4 `0.34%`），每步 PCIe S1 流量从 **`294.00 → 178.50 MiB/步`**（**−39.3%**，150 步省 **`16.92 GiB`**）。

## 6. CPU 验证摘要（Suite `F`: `6/6 PASS` + Suite `G`: `4/4 PASS`）

- `F1–F4`：FP32/FP16/BF16 原始字节长度、非连续视图、切片、空张量、0-D 标量、`+0.0/-0.0` 区分、BF16 单 LSB 翻转、shape/dtype 头部隔离、以及完整 PEFT BF16 冻结基座 checkpoint 保存/校验/篡改拒绝全部通过。
- `G1`：跨设备 `_clone_to_device(src, meta)` 实测 `to_calls=1, clone_calls=0`（0 次多余 `.clone()`）。
- `G2`：整步回滚后全部 `opt.state` 张量的 `(id(v), v.data_ptr())` **100% 保持不变**，`allocated_new=0`。
- `G3`：`step=0` 空状态全部删除（`deleted_states == len(all_trainable)`）；部分状态多余 2 键全部删除且保留键 `data_ptr()` 不变。
- `G4`：`prev_b_snapshots` 在 8 个 micro-batch 中仅传输 `1×`（命中 `8×`）且任务末尾释放；`SubspaceBank` 仅传输 `1×` 且 `state_dict()` 严格位于 CPU。
