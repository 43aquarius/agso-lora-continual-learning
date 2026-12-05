# BLK-01 修复报告：完整设备迁移与模型前向接口 (`BLK01_DEVICE_AND_TRAINER_REMEDIATION.md`)

- **状态**：`CODE_REMEDIATED_CPU_TESTED`（**真实 CUDA 硬件行为待 GPU Pilot 实测验证**）
- **修改范围**（严格隔离于 `temp_review_phase2/phase253/cpu_prototype/`）：
  - `model_adapter.py`（`330` 行）
  - `trainer.py`（`846` 行）
- **对应 CPU 测试**：Suite `B_BLK01_DEVICE_INTERFACE`（`8/8 PASS`）+ R2.1 28L 回归 Suite `A6`（`PASS`）

## 1. 修复前缺陷回顾（Phase 2.5.2）

1. 训练循环 `inp = torch.stack(...)` 停留在 CPU，模型位于 `cuda:0` 时首步即报 `Expected all tensors to be on the same device`。
2. 评估函数 `eval_synthetic_nll()` 同样仅调用 `torch.stack(eval_samples)`，未迁移至模型设备，会导致“训练通过但评估崩溃”。
3. `b_reg = torch.tensor(0.0, dtype=torch.float32)` 在 CPU 创建 0 维标量，隐式依赖与 CUDA 张量相加的广播兼容行为。
4. 前向仅调用 `model(input_ids=inp, labels=inp)`，不支持变长 padding、`attention_mask`、prompt `labels=-100` 屏蔽，且全 `-100` 批次会触发 `CrossEntropyLoss` `0/0 = NaN`。
5. 缺少 Scheme A 所需的 CUDA FP16 `autocast` 上下文及遥测记录。

## 2. 逐项代码修改证据

| 子项 | 新增/修改函数与位置 | 精确行为 |
|---|---|---|
| **3.1 统一设备获取** | `model_adapter.py:255` `get_model_device(model)` | 遍历 `model.parameters()`（回退 `model.buffers()`）返回规范 `torch.device`；空模型抛出 `ValueError`。 |
| **3.1 & 3.4 统一批处理与设备迁移** | `trainer.py:180` `prepare_batch_inputs(samples, device, pad_token_id=0, fail_on_all_masked=True)` | 同时兼容：(a) 原有定长 `List[torch.Tensor]`（**零改动默认合成任务行为**）；(b) 变长 `List[torch.Tensor]`（自动右侧 pad、生成 `attention_mask` 并将 pad 位置 `labels=-100`）；(c) `List[Dict[str, torch.Tensor]]`（支持 `input_ids`、`attention_mask`、`labels` 及任意附加张量键）。所有输出张量显式 `.to(device=dev)`。 |
| **3.4 全 `-100` 标签 fail-closed** | `trainer.py:180`（`prepare_batch_inputs`）& `run_single_task` | 同时校验 `labels != -100` 与因果 LM 移位 `labels[:, 1:] != -100`（防止仅 token 0 未屏蔽导致 `0/0 = NaN`）。训练循环捕获 `ALL_LABELS_MASKED` 后清空梯度、释放缓存并 fail-closed 抛出 `NonFiniteLossAbort(tx_state="ALL_LABELS_MASKED_ABORT")`。 |
| **3.2 Evaluation 路径迁移** | `trainer.py:272` `eval_synthetic_nll(model, eval_samples, ...)` | 调用 `get_model_device(model)`、`prepare_batch_inputs(..., fail_on_all_masked=True)` 与 `resolve_autocast_context(device)`；检测 `loss` 有限性；`try/finally` 保证恢复调用前 `model.training` 状态。 |
| **3.3 `b_reg` 显式设备标量** | `trainer.py` `run_single_task` 内部 | 改为 `b_reg = torch.zeros((), dtype=torch.float32, device=device)`，杜绝 CPU 0-D 标量隐式参与 CUDA 运算。 |
| **3.5 Scheme A Autocast** | `trainer.py:154` `resolve_autocast_context(device, use_fp16_autocast=True, amp_scheme=TRAINING_AMP_SCHEME)` | 仅当 `device.type == "cuda" and use_fp16_autocast` 时返回 `torch.amp.autocast("cuda", enabled=True, dtype=torch.float16)`；CPU 环境严格返回 `nullcontext()`。默认不引入 `GradScaler`（`grad_scaler_enabled=False`）。任务返回值 `autocast_info` 完整记录 `amp_scheme`、`device`、`autocast_enabled`、`autocast_dtype`、`grad_scaler_enabled`。 |

## 3. CPU 验证结果（Suite `B_BLK01_DEVICE_INTERFACE`：`8/8 PASS`）

- `B1_get_model_device_cpu`：正确返回 `cpu`。
- `B2_fixed_length_tensors`：定长张量返回 `input_ids` 与 `labels`（保持 R2.1 默认行为）。
- `B3_variable_length_padding_auto_mask`：变长样本自动填充 `attention_mask` 与 `-100`。
- `B4_dict_samples_attention_mask_and_prompt_masking`：字典样本带 prompt `-100` 与额外张量键前向成功且 loss 有限。
- `B5_all_labels_masked_fail_closed`：全 `-100` 与移位后全 `-100` 在 `prepare_batch_inputs`、`eval_synthetic_nll`、`run_single_task` 三处均 fail-closed 拦截且残留梯度为 `None`。
- `B6_eval_synthetic_nll_padded_and_mode_restore`：定长与带 pad 字典评估通过，并正确恢复 `model.train()`。
- `B7_autocast_policy_static_and_cpu`：CPU 返回 `nullcontext` (`autocast_enabled=False`)；`cuda:0` 返回 `torch.amp.autocast` (`float16`)；非法 `amp_scheme` 抛出 `ValueError`。
- `B8_padded_2task_e2e_with_breg_m5`：2 任务变长 pad 端到端训练跑通，`b_reg`、`AGSO` 与 `M5` 全部正常生效。

## 4. 证据边界与剩余 GPU Pilot 验证项

- **已由 CPU 测试证明**：`prepare_batch_inputs`、`eval_synthetic_nll`、`-100` fail-closed、`b_reg` 显式设备标量构造、`autocast` 开关分支与遥测字段。
- **尚未在真实 GPU 验证**：真实 `cuda:0` 上 `FP16` 基座 + `FP32` LoRA 混合精度 `autocast` 前向/反向数值行为与评估显存。
