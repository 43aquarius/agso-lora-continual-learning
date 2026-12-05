# BLK-02 修复报告：锁定 Scheme A 与梯度有限性安全门控 (`BLK02_SCHEME_A_GRADIENT_SAFETY.md`)

- **状态**：`CODE_REMEDIATED_CPU_TESTED`（**真实 T4 FP16 反向梯度分布待 GPU Pilot 实测验证**）
- **锁定策略常量**：`TRAINING_AMP_SCHEME = "SCHEME_A_FP16_BASE_FP32_LORA_NO_GRADSCALER"`（`tx_manager.py:51`）
- **修改范围**：`temp_review_phase2/phase253/cpu_prototype/tx_manager.py`、`trainer.py`
- **对应 CPU 测试**：Suite `C_BLK02_SCHEME_A_GRAD_SAFETY`（`13/13 PASS`）

## 1. 策略锁定决策：Scheme A（不实现未完成的 Scheme B）

延续生产基线 `train_loop4.py:366-384, 462`（历史 `run_013–run_018` 在 Kaggle T4 上 0 NaN）：冻结基座 `float16` + 可训练 LoRA A/B `float32` + CUDA `float16` `autocast` + **不使用 `GradScaler`**。

为彻底消除 Phase 2.5.2 指出的“接口看似接受 `scaler` 实则绕过 `scale/unscale_/step`”隐患：
- `M5TransactionalStepManager.__init__` 强制校验 `amp_scheme == TRAINING_AMP_SCHEME`，否则抛出 `ValueError`。
- `execute_step(..., scaler=...)` 入口处一旦检测到 **`scaler is not None`**（无论是真实 `torch.amp.GradScaler` 还是历史 `MockStatefulGradScaler`），立即执行 `opt.zero_grad(set_to_none=True)` 并 fail-closed 抛出 **`UnsupportedGradScalerError`**（`tx_manager.py:82`）。

## 2. 强制执行顺序（`tx_manager.py` `execute_step`）

1. **Backward 完成**（累积窗口内逐 micro-batch 执行 `loss` 有限性检查 + `(loss / denom).backward()`）。
2. **AGSO 梯度投影**（`pre_step_grad_fn()` 在 `lora_A.grad` 上执行）。
3. **裁剪前梯度有限性检查**（`check_gradients_finite(all_trainable)`，`tx_manager.py:199`）：逐参数扫描 `.grad`，统计 `nan_count`、`inf_count` 及违规参数列表。
4. **梯度裁剪**（`total_norm = torch.nn.utils.clip_grad_norm_(all_trainable, clip_grad_norm)`）。
5. **裁剪后二次校验**：同时校验 `math.isfinite(total_norm_val)` 与裁剪后 `check_gradients_finite(all_trainable)`（专门拦截“每个梯度元素有限但 L2 平方和上溢 FP32 为 `inf`”的极端情况）。
6. **`optimizer.step()`**（仅当 1–5 全部有限时才允许进入快照与更新）。

## 3. 非有限梯度 Fail-Closed 语义 (`NONFINITE_GRAD_ABORT`)

任一检查发现 `NaN` 或 `Inf` 时：
- **绝不**调用 `optimizer.step()`、`scheduler.step()` 或 `M5` 求解；
- 递增累计计数 `nonfinite_grad_abort_count` 与连续计数 `consecutive_nonfinite_grad_count`（正常提交时将连续计数归零）；
- `finally:` 清空全部 `.grad`（`set_to_none=True`）；
- `execute_step` 返回明确状态 `tx_state="NONFINITE_GRAD_ABORT"`、`optimizer_stepped=False`、`scheduler_advanced=False`、`grad_diag`；
- `trainer.py` `run_single_task` 收到 `NONFINITE_GRAD_ABORT` 后，清理运行时缓存并 **fail-closed 抛出 `NonFiniteGradAbort`**（`trainer.py:83`），**不**消费后续微批次/窗口，**不**更新 `AnchorBank`、`SubspaceBank` 或 `prev_b_snapshots`。

## 4. CPU 真实 Backward 故障注入结果（Suite `C`：`13/13 PASS`）

| 用例编号 | 注入场景 | 关键验证断言 | 结果 |
|---|---|---|---|
| `C1_reject_mock_scaler` | 传入 `MockStatefulGradScaler()` | 抛 `UnsupportedGradScalerError`，权重/opt.state 不变，grad=`None` | PASS |
| `C1_reject_real_torch_grad_scaler` | 传入 `torch.amp.GradScaler("cpu", enabled=False)` | 抛 `UnsupportedGradScalerError`，权重/opt.state 不变，grad=`None` | PASS |
| `C2_tx_nan_grad` / `pos_inf` / `neg_inf` | 真实 backward 后向 `all_tr[3].grad[0,0]` 注入 `NaN` / `+Inf` / `-Inf` | 返回 `NONFINITE_GRAD_ABORT`，权重/AdamW/scheduler 0 变化，grad=`None` | PASS (3/3) |
| `C3_consecutive_counter_reset_on_commit` | 3 次异常后执行 1 次正常步 | `total=3`, `consecutive=0` | PASS |
| `C4_trainer_nan_loss` / `inf_loss` | 累积窗口第 2 micro-batch 注入 `NaN`/`Inf` loss（前 1 micro-batch 已累积梯度） | 抛 `NonFiniteLossAbort`，`opt_steps_completed=1`, `micro_batches_processed=4`（立即停止不消费后续数据），三库不变，grad=`None` | PASS (2/2) |
| `C4_trainer_nan_grad_mid_accum` / `inf_grad_mid_accum` | loss 有限，第 2 micro-batch backward 后注入 `NaN`/`Inf` 梯度 | 抛 `NonFiniteGradAbort`，权重/三库不变，立即停止，grad=`None` | PASS (2/2) |
| `C4_trainer_agso_nan_grad` | AGSO 投影输出引入 `NaN` | 被裁剪前 `check_gradients_finite` 拦截，抛 `NonFiniteGradAbort` | PASS |
| `C5_pipeline_order_verified` | Spy 记录调用顺序 | 严格等于 `["agso_proj", "clip_grad_norm", "optimizer_step"]` | PASS |
| `C6_post_clip_total_norm_inf_overflow_abort` | 全部梯度为有限 `1e25`（L2 平方和上溢 `inf`） | 被裁剪后 `total_norm` 校验拦截，抛 `NONFINITE_GRAD_ABORT` | PASS |

## 5. 证据边界

- **已由 CPU 测试证明**：`GradScaler` 严格拒绝、真实 CPU backward 后全 6 类 loss/grad 异常拦截、顺序保证与 fail-closed 不变量。
- **仍待真实 GPU Pilot 验证**：T4 上 FP16 `autocast` 反向传播是否产生显著下溢或偶发 `Inf` 梯度（Pilot Stage C2）。
