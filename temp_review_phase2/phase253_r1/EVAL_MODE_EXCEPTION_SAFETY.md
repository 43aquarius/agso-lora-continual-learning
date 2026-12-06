# P2 修复报告：`eval_synthetic_nll` 异常模式恢复 (`EVAL_MODE_EXCEPTION_SAFETY.md`)

- **状态**：`CODE_REMEDIATED_CPU_TESTED`
- **修改文件**：`temp_review_phase2/phase253_r1/cpu_prototype/trainer.py:275`（`eval_synthetic_nll`）
- **测试证据**：Suite `M_R1_P2_EVAL_MODE_SAFETY`（**`16/16 PASS`**，真实 CPU 执行）

## 1. 复审发现与根因

Phase 2.5.3 的 `eval_synthetic_nll()` 在 `model.eval()` 之后、进入 `try/finally` **之前**调用了 `get_model_device(model)`、`prepare_batch_inputs(...)` 与 `resolve_autocast_context(...)`。一旦输入准备阶段抛出异常（如空 batch、非法样本类型或全 `-100` 标签屏蔽），函数直接提前退出，导致处于 `train()` 模式的模型被静默遗留在 `eval()` 模式（影响后续训练步的 `lora_dropout=0.05`）。

## 2. 修复实现（`trainer.py:275`）

```python
was_train = bool(model.training)
model.eval()
try:
    device = get_model_device(model)
    batch_kw = prepare_batch_inputs(eval_samples, device, pad_token_id=pad_token_id, fail_on_all_masked=True)
    ac_ctx, _ = resolve_autocast_context(device, use_fp16_autocast=use_fp16_autocast)
    with ac_ctx:
        loss_t = model(**batch_kw).loss.float()
    if not bool(torch.isfinite(loss_t).all().item()):
        raise ValueError(f"Non-finite eval NLL loss: {loss_t.item()!r}")
    loss = float(loss_t.item())
finally:
    model.train(was_train)
return round(loss, 5)
```

## 3. CPU 测试结果（Suite `M`：`16/16 PASS`）

以下 8 种路径分别在**初始 `model.training=True` 与 `model.training=False`** 两种模式下各测试一次（共 `16` 个用例），全部 100% 精确恢复调用前模式：

| 路径 | 初始 `train()` | 初始 `eval()` |
|---|---|---|
| `M1` 正常评估 | PASS（恢复 `True`） | PASS（保持 `False`） |
| `M2a` 空批次 `[]` (`ValueError`) | PASS（恢复 `True`） | PASS（保持 `False`） |
| `M2b` 非法样本类型 `[12345]` (`TypeError`) | PASS（恢复 `True`） | PASS（保持 `False`） |
| `M3` 全标签屏蔽 `-100` (`ValueError: ALL_LABELS_MASKED`) | PASS（恢复 `True`） | PASS（保持 `False`） |
| `M4` 模型 forward 抛 `RuntimeError`（且确认 forward 内 `self.training is False`） | PASS（恢复 `True`） | PASS（保持 `False`） |
| `M5a` forward 返回 `NaN` loss (`ValueError`) | PASS（恢复 `True`） | PASS（保持 `False`） |
| `M5b` forward 返回 `Inf` loss (`ValueError`) | PASS（恢复 `True`） | PASS（保持 `False`） |
| `M6` 无参数空模型 (`get_model_device` 抛 `ValueError`) | PASS（恢复 `True`） | PASS（保持 `False`） |
