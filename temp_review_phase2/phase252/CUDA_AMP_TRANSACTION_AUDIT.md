# 真实 CUDA AMP / GradScaler 事务风险审查 (`CUDA_AMP_TRANSACTION_AUDIT.md`)

> **核心警示**：Phase 2.5.1-R2.1 中通过的 `MockStatefulGradScaler` 测试（`tx_manager.py:248-268`）**仅在 CPU 上验证了 `state_dict` / `load_state_dict` / `update` 三个字典字段的保存与恢复，绝不等于真实 CUDA AMP / `torch.amp.GradScaler` 已验证。**

## 1. 先行区分两种 AMP 方案（Scheme A vs Scheme B）

| 维度 | Scheme A（当前生产 `train_loop4.py` 方案） | Scheme B（标准 FP16 `GradScaler` 方案） |
|---|---|---|
| 基座权重 dtype | `torch.float16`（冻结，`train_loop4.py:368`） | `torch.float16`（冻结） |
| LoRA A/B 权重 dtype | `torch.float32`（`train_loop4.py:382-384`） | `torch.float16` 或 `torch.float32` |
| Autocast 上下文 | `torch.amp.autocast('cuda', dtype=torch.float16)`（`L462`） | `torch.amp.autocast('cuda', dtype=torch.float16)` |
| Loss 计算 | `out.loss.float()`（`L464`） | `scaler.scale(loss / grad_accum).backward()` |
| `GradScaler` | **不使用**（注释见 `L381`：“no GradScaler NaNs”） | 必须全链路调用 `scale` / `unscale_` / `step` / `update` |
| **当前 `phase251_r2_1` 缺失** | **缺 `autocast`、缺 `.to(device)`、缺 `opt.step()` 前梯度 `isfinite` 检查** | **完全未实现 `scale`/`unscale_`/`step` 与 overflow 跳过检测** |
| 主要数值风险 | 反向传播中 `FP16` 激活/中间梯度仍可能下溢为 `0` 或上溢为 `Inf/NaN` 并污染 FP32 `p.grad` | 未检测跳过会导致 `scheduler` 误前进；`load_state_dict` 不清理 `_per_optimizer_states` 导致下一步崩溃 |

经 `evidence/static_code_audit.py` 对 `phase251_r2_1/cpu_prototype/` 全量扫描（`evidence/code_evidence_inventory.json`），以下 **6 项 AMP/梯度安全特征全部为 `false`（0 处出现）**：

- `has_torch_amp_autocast: false`
- `has_scaler_scale: false`
- `has_scaler_unscale: false`
- `has_scaler_step: false`
- `has_torch_cuda_synchronize: false`
- `has_grad_isfinite_check_before_step: false`

## 2. 六个必答问题直接结论（附代码调用链证据）

| # | 必答问题 | 直接答案 | 精确代码位置与调用链证据 | 证据等级 |
|---|---|---|---|---|
| 1 | 当前事务系统是否假设 `optimizer.step` 一定发生？ | **是。** 无条件调用 `opt.step()`，不检查 `scaler` 是否跳过。 | `trainer.py:336` → `tx_manager.py:522`（`opt.step()`）及 `L509`；无 `scaler.step(opt)`，无 step 计数器前后比对。 | 已由静态代码审查证明 |
| 2 | 若 `GradScaler` 因 overflow 跳过 `optimizer.step`，Trainer 是否仍会提交 AnchorBank / SubspaceBank 更新？ | **单步内不直接改 bank，但任务末尾会照常提交。** AnchorBank/SubspaceBank 在任务结束更新（`trainer.py:453-458`）；若 overflow 被静默跳过且未 abort，当前步仍计入 `COMMITTED_ALL`（`tx_manager.py:721`），任务结束时照常将受少步/异常调度影响的权重写入两库。 | `tx_manager.py:522 → 525-693 → 721` → `trainer.py:447` → 任务结束 `trainer.py:453`（`anchor_bank.append_from_endpoints`）、`L456`（`subspace_bank.update_from_lora_a`）。 | 已由静态代码审查证明 |
| 3 | `scheduler` 是否可能前进但 `optimizer` 实际没有更新？ | **是（必然发生于 Scheme B overflow 场景）。** 只要不是全部模块回滚，`tx_manager.py:697-703` 无条件执行 `scheduler.step()`。 | `tx_manager.py:696-705`：`if not all_modules_restored:` → `scheduler.step()`（`L702`）→ `scaler.update()`（`L705`）。 | 已由静态代码审查证明 |
| 4 | rollback 是否覆盖 `GradScaler` 内部状态？ | **仅覆盖公开 `state_dict()`，不覆盖 `_per_optimizer_states` 瞬态字典。** 对真实 `torch.amp.GradScaler`，若在 `unscale_()` 之后、事务失败回滚前仅调用 `scaler.load_state_dict(scaler_sd)`，内部 `_per_optimizer_states[id(opt)]["stage"]` 仍停留在 `UNSCALED`，下一步调用 `unscale_()` 将直接抛出 `RuntimeError: unscale_() has already been called on this optimizer since the last update().`！ | `tx_manager.py:501`（`scaler_sd = fast_clone_obj(scaler.state_dict())`）→ `tx_manager.py:382-386`（`scaler.load_state_dict(...)`）；`MockStatefulGradScaler`（`L248-268`）根本没有 `_per_optimizer_states`。 | 已由静态代码审查证明（真实 PyTorch API 行为须在 GPU Pilot 实测复核） |
| 5 | rollback 是否覆盖 CUDA RNG？ | **否。完全缺失。** 无论是单步事务 `tx_manager.py` 还是任务边界 `checkpoint.py`，均未调用 `torch.cuda.get_rng_state_all()` 或 `torch.cuda.set_rng_state_all()`。 | `checkpoint.py:776-780`（仅 `python_random` 与 `torch_cpu`）、`L1070-1071`、`L1154-1162`；`tx_manager.py` 甚至未保存 CPU RNG。 | 已由静态代码审查证明 |
| 6 | 是否需要同步 CUDA 才能确认错误发生在事务边界内？ | **是，尤其在非 M5 路径（`Task 0` 或 `use_m5=False`）。** 有锚点时 `tx_manager.py:564` 的 `.cpu()` 隐式触发当前 stream 同步，但 **Task 0（`not ancs`，`L538-547` 直接 `continue`）和 `use_m5=False`** 在 `opt.step()` 后无任何 `.cpu()` 或 `torch.cuda.synchronize()`，异步内核错误可能延迟到 `execute_step()` 返回之后才暴露，绕过 `try/except` 回滚块！ | `tx_manager.py:522`（`opt.step()`）→ `L538-547`（`if not ancs: continue`）→ `L702` → `L722 return`；全仓 `torch.cuda.synchronize` 命中数为 `0`。 | 已由静态代码审查证明 |

## 3. 十一项 AMP / GradScaler 逐项审查

| # | 审查项 | `phase251_r2_1` 当前状态 | `train_loop4.py` 当前状态 | 具体风险与缺陷 | 严重度 |
|---|---|---|---|---|---|
| 1 | `GradScaler.scale(loss).backward()` | 未实现；`trainer.py:250` 直接 `model(...)` 且无 `autocast`，`backward()` 无 scale | Scheme A：有 `autocast('cuda', dtype=float16)`（`L462`），无 `GradScaler` | 若切 Scheme B 需在 micro-batch 循环中传入 `scaler`；Scheme A 需补 `autocast` 且验证 FP16 梯度下溢率 | **P0** (`BLK-01`/`BLK-02`) |
| 2 | `GradScaler.unscale_(optimizer)` | **完全缺失**（0 处） | 无（Scheme A） | 若直接传真实 `GradScaler` 给 `execute_step`，`pre_step_grad_fn`（AGSO 投影 `trainer.py:330`）与 `clip_grad_norm_`（`tx_manager.py:482`）将在**未反缩放的放大梯度**上运行，直接破坏裁剪阈值与余弦门控数值稳定性 | **P0** (`BLK-02`) |
| 3 | 梯度裁剪 `clip_grad_norm_` | `tx_manager.py:482` 直接调用，**未检查返回值 `total_norm` 是否有限** | `train_loop4.py:501` 同上，未检查返回值 | 即使 `loss` 有限，FP16 backward 仍可能产生 `Inf/NaN` 梯度；`clip_grad_norm_` 遇到 `NaN` 会产生全 `NaN` 缩放因子并直接灌入 `opt.step()` | **P0** (`BLK-02`) |
| 4 | `GradScaler.step(optimizer)` | **完全缺失**；`tx_manager.py:509, 522` 直接 `opt.step()` | 无（Scheme A，`L502` 直接 `optimizer.step()`） | 无法拦截非有限梯度；Scheme B 下完全绕过 `GradScaler` 的 `found_inf` 跳过保护 | **P0** (`BLK-02`) |
| 5 | `GradScaler.update()` | 仅 `tx_manager.py:705` 调用 `scaler.update()` | 无 | 对真实 `GradScaler`，**未先调用 `scale/step` 直接 `update()`** 不会按实际 `found_inf` 调整 scale；且当 `update()` 在 `scheduler.step()` 后执行时，若 scale 降级无法反向撤回 `scheduler` | **P0** (`BLK-02`) |
| 6 | AMP overflow 时跳过 optimizer step | **未处理** | **未处理** | 必须通过比较 `opt` 内参数 `step` 张量或 `scaler.get_scale()` 变化判定是否发生 skip；skip 必须视为 `OVERFLOW_SKIPPED`（**不得**推进 `scheduler.step()`，**不得**执行 M5 求解或触发虚假 `CLEAN_STEP_ROLLBACK`） | **P0** (`BLK-02`) |
| 7 | `GradScaler` 内部状态变化 | `MockStatefulGradScaler` 仅含 `_scale`、` _growth_tracker` | 无 | 真实 `torch.amp.GradScaler` 含延迟初始化的 GPU 张量 `_scale`、`_growth_tracker`、以及进程内字典 `_per_optimizer_states`（记录 `stage` 与 `found_inf_per_device`） | **P0** (`BLK-02`) |
| 8 | Optimizer state 与 GradScaler state 一致性 | 仅在 Mock 级别通过 `recursive_state_equal` 验证 | 无 | 在真实 CUDA 上，若 `scaler.load_state_dict()` 传入 CPU 快照，需确认 PyTorch 是否把 `_scale` 保持在正确设备且重置 `_lazy_init_scale_growth_tracker` | **P1** (`BLK-02`) |
| 9 | 事务失败时 `GradScaler` 恢复 | `tx_manager.py:382-386` 仅调 `load_state_dict` | 无事务回滚 | 回滚真实 `GradScaler` 时必须显式清理或重建 `_per_optimizer_states`（或仅在 `update()` 后通过标准状态机复位），否则下一步报 `already called unscale_()` | **P0** (`BLK-02`) |
| 10 | Accumulation window 内 Inf/NaN 清理 | `trainer.py:268-274` 检测到 `loss` 非有限时在 `fix_nan_grad_leak=True` 下 `zero_grad(set_to_none=True)` | **缺陷**：`train_loop4.py:477-480` 仅 `break` **未清空已累积的梯度**！ | `trainer.py` 仅检查了 `loss`，未检查 `backward()` 后 `p.grad` 的 `isfinite`；若 micro-batch 2 产出 `Inf` 梯度但 `loss` 有限，会泄漏到 `execute_step` | **P0**（prototype）/ **P2**（`train_loop4.py` 现状记录） |
| 11 | CUDA 异步执行与错误延迟暴露 | 0 处 `torch.cuda.synchronize()` | 评估/计时外无事务边界同步 | 在 `Task 0` / `use_m5=False` 下 `opt.step()` 与 `backward()` 异步排队，错误可能逃逸出 `execute_step()` 的 `try/except` 边界；需在 `OPTIMIZER_STEP` 后与回滚校验前插入受控同步点 | **P1** (`BLK-04`) |

## 4. 前置整改建议（隔离设计，本阶段未修改代码）

1. **明确锁定 AMP 策略并在代码层强约束**：
   - **优先推荐沿用 Scheme A**（与已跑通 `run_013–run_018` 且 0 NaN 的 `train_loop4.py` 一致：`FP16` 冻结基座 + `FP32` LoRA + `autocast('cuda', dtype=float16)` + **不使用 `GradScaler`**），但**必须补充**：
     - `autocast('cuda', enabled=device.type=='cuda', dtype=torch.float16)`；
     - `clip_grad_norm_` 之后 / `opt.step()` 之前的全参数 `torch.isfinite(p.grad)` 门控（以及 `torch.isfinite(total_norm)` 检查），发现非有限梯度时 `zero_grad(set_to_none=True)` 并跳过 `opt.step()` / `scheduler.step()`，显式记录 `nonfinite_grad_skipped`（累计超阈值 fail-closed）；
     - 显式拒绝向 Scheme A 传入真实 `GradScaler`（fail-closed `NotImplementedError`），避免“看似支持实则绕过”。
   - **若项目决定启用 Scheme B（真实 `GradScaler`）**：必须完整实现 `scale → backward → unscale_ → AGSO proj → clip_grad_norm_ → scaler.step(opt) → overflow skip detection → conditional M5 + scheduler.step → scaler.update()`，且在回滚路径通过隔离的 `reset_per_optimizer_state` 处理 `_per_optimizer_states` 并在 GPU Pilot 阶段 B/C 真实触发 overflow 实测。
2. **明确分离证据口径**：在所有文档与测试报告中，`MockStatefulGradScaler` 必须继续标注 `CPU_MOCK_ONLY`，不得作为 CUDA AMP 验收证据。
