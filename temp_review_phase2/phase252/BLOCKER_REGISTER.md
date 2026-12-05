# 阻塞项登记表 (`BLOCKER_REGISTER.md`)

- **审查对象**：`temp_review_phase2/phase251_r2_1/cpu_prototype/`（`8ae7e646adfb2d0d37b4ae65aa08dd8bbdcf2e3b`）与参照基线 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`（只读）
- **严重度定义**：
  - **`P0`（硬阻塞 — 未修复绝对禁止运行 GPU）**：在 CUDA 上必然崩溃、破坏数值/事务语义或丢失确定性恢复能力。
  - **`P1`（前置高风险 — 建议/要求 Pilot 前修复或由 Pilot 门控关闭）**：在特定故障或真实尺寸下引发异步错误逃逸、二次 OOM、不可接受性能退化或跨版本失效。
  - **`P2`（加固/治理项 — 不阻塞最小 GPU Pilot，进入正式实验前处理）**：信任边界、内存尖峰优化或历史生产脚本已知技术债。
- **统计**：**P0 = 3 项** | **P1 = 3 项** | **P2 = 1 项**（合计 `7` 项；本阶段 strictly review-only，**0 项已修改**）。

## 1. 阻塞项总览表

| ID | 严重度 | 所属模块 | 精确代码位置 | 问题摘要 | 是否必须在 GPU Pilot 前改代码 |
|---|---|---|---|---|---|
| **`BLK-01`** | **P0** | Trainer / Device / AMP | `trainer.py:131, 249, 250, 255` | 输入未 `.to(device)`、`b_reg` 在 CPU 初始化、缺失 `torch.amp.autocast('cuda', dtype=torch.float16)` 及 `attention_mask` 透传 | **是（必须先改代码）** |
| **`BLK-02`** | **P0** | AMP / GradScaler / Tx | `tx_manager.py:248, 382-386, 482, 509, 522, 696-705`; `trainer.py:268` | 未调用 `scaler.scale/unscale_/step`；无 overflow 跳过检测（误推进 `scheduler`）；`load_state_dict` 未复位 `_per_optimizer_states`；Scheme A 缺 `p.grad` `isfinite` 门控 | **是（必须先改代码）** |
| **`BLK-03`** | **P0** | Checkpoint / RNG | `checkpoint.py:776-780, 1070-1089, 1154-1162`; `tx_manager.py`（全文件） | 完全缺失 CUDA RNG（`torch.cuda.get_rng_state_all()` / `set_rng_state_all()`）保存、校验、恢复与回滚 | **是（必须先改代码）** |
| **`BLK-04`** | **P1** | CUDA 同步 / 故障分类 | `tx_manager.py:522, 538-547, 735-758` | 0 处 `torch.cuda.synchronize()`（`Task 0` / `use_m5=False` 异步错误逃逸事务边界）；未区分可恢复 OOM 与不可恢复 sticky CUDA context 错误 | **是（强烈建议 Pilot 前改代码）** |
| **`BLK-05`** | **P1** | 回滚显存 / 传输 / BF16 | `checkpoint.py:641`; `tx_manager.py:181, 738, 771`; `trainer.py:258` | `arr.numpy().tobytes()` 遇 `bfloat16` 崩溃；`_clone_to_device` `.to(dev).clone()` 双份 GPU 分配且 `zero_grad` 晚于回滚；`prev_b_snapshots` 每 micro-batch 重复 H2D（`12.30 GiB/150步`） | **是（`checkpoint.py:641` 与 `tx_manager.py:181` 建议 Pilot 前修复）** |
| **`BLK-06`** | **P1** | 性能 / 版本兼容 | `tx_manager.py:487-614`; `m5_math.py:205, 213, 468`; `checkpoint.py:88-118` | 真实 T4 PCIe（`307–373 MiB/步` pageable）+ 600 次/步隐式同步 + `8,400` 次 CPU FP64 求解耗时无实测；`transformers 4.x` vs `5.x` canonical config 漂移 | **由 GPU Pilot 阶段 A/D 实测关闭（锁定版本）** |
| **`BLK-07`** | **P2** | 安全 / 生产脚本债 | `checkpoint.py:818-832, 891, 915`; `train_loop4.py:477-482` | `weights_only=False` pickle 信任边界与 `BytesIO` `2×–3×` CPU RAM 尖峰；只读生产脚本 `train_loop4.py` 仍存在 NaN `break` 梯度泄漏与尾窗 `/GRAD_ACCUM` 缩放债 | **否（Pilot 后 / 正式实验前处理）** |

---

## 2. 逐项详细登记

### `BLK-01` [P0] — Trainer 缺少设备迁移、AMP Autocast 与真实 Mask 接口
- **精确位置**：`temp_review_phase2/phase251_r2_1/cpu_prototype/trainer.py:131, 249, 250, 255`
- **根因**：原型编写面向 CPU-only 合成数据：`inp = torch.stack(...)` 停留在 CPU；`model(input_ids=inp, labels=inp)` 无 `autocast` 且无 `attention_mask`；`b_reg = torch.tensor(0.0, dtype=torch.float32)` 未指定 `device=p.device`。模型在 `cuda:0` 上时首次前向即报 `RuntimeError: Expected all tensors to be on the same device`。
- **隔离修复方案**（不修改历史 `phase251_r2_1/`，在后续 `phase253` 候选目录实施）：
  1. 显式推导 `device = next(model.parameters()).device`，将 `inp` / `attention_mask` / `labels` `.to(device)`；
  2. `b_reg = torch.zeros((), dtype=torch.float32, device=device)`；
  3. 用 `torch.amp.autocast("cuda", enabled=(device.type == "cuda" and cfg.use_fp16_autocast), dtype=torch.float16)` 包裹前向；
  4. 支持可选 `attention_mask` 与 `-100` label 掩码（且防护整批全 `-100` 导致的 `NaN` loss）。
- **准出验证门槛**：CPU 回归 + GPU Pilot B/D 全流程无 device mismatch，日志明确记录 autocast dtype 与生效状态。

### `BLK-02` [P0] — 事务管理器未真正适配 CUDA AMP / `GradScaler` 且缺失梯度有限性门控
- **精确位置**：`tx_manager.py:248-268, 382-386, 482, 509, 522, 696-705`；`trainer.py:268`
- **根因**：`MockStatefulGradScaler` 仅模拟字典读写；`execute_step` 无 `scale` / `unscale_` / `step`，无条件调用 `opt.step()` 与 `scheduler.step()`；Scheme B overflow 时误推进 `scheduler`，回滚不复位真实 `GradScaler._per_optimizer_states`；Scheme A 仅检查 `loss` 未检查 `p.grad` 有限性。
- **隔离修复方案**：
  1. 明确双模式开关 `amp_mode ∈ {"scheme_a_no_scaler", "scheme_b_grad_scaler"}`（默认与生产一致的 `scheme_a_no_scaler`，且在此模式下传入非 `None` 真实 `GradScaler` 时 fail-closed 报错）；
  2. **Scheme A**：`clip_grad_norm_` 返回值 `total_norm` 与全部 `p.grad` 执行 `torch.isfinite` 门控；非有限时 `zero_grad(set_to_none=True)`，返回 `NONFINITE_GRAD_SKIPPED`，**不调 `opt.step()` / `scheduler.step()` / M5**，连续超阈值抛 `NonFiniteGradAbort`；
  3. **Scheme B**：全链路 `scaler.scale(loss / denom).backward()` → `scaler.unscale_(opt)` → `pre_step_grad_fn()` → `clip_grad_norm_` → 记 `step` 计数前值 → `scaler.step(opt)` → 比较是否实际执行更新 → 跳过则返回 `OVERFLOW_SKIPPED`（仅调 `scaler.update()`，不推 `scheduler`、不跑 M5）；回滚时显式清理 `_per_optimizer_states` 后再 `load_state_dict`。
- **准出验证门槛**：GPU Pilot 故障注入 C1（overflow）、C2（NaN/Inf 梯度）、C4（`scheduler`/`scaler` 后失败 + 下一步继续 `unscale_()`）100% 通过。

### `BLK-03` [P0] — 缺失 CUDA RNG 状态保存、隔离校验、原子恢复与回滚
- **精确位置**：`checkpoint.py:776-780, 1070-1089, 1154-1162`；`tx_manager.py`（未保存任何 RNG）
- **根因**：R2/R2.1 的 `full_rng_saved` 仅覆盖 `python_random` 与 `torch_cpu`；CUDA 上 `lora_dropout=0.05` 与采样使用独立 cuRAND 状态。
- **隔离修复方案**：
  1. `checkpoint.py` 在 `torch.cuda.is_available()` 时保存 `"torch_cuda_all": [t.detach().cpu().clone() for t in torch.cuda.get_rng_state_all()]`，并记录 `cuda_device_count`（CPU 保存时显式写 `None`，跨 CPU↔GPU 恢复时明确告警或按策略 fail-closed）；
  2. 扩展 `validate_rng_payload_isolated` 预校验 `ByteTensor` 列表长度、设备数匹配与隔离 clone；
  3. 恢复 `try/except` 块内同时备份与原子回滚 `backup_cuda_rng_all`，并逐卡 `torch.equal` 后验校验；
  4. `tx_manager.py` 单步快照可选记录 CPU+CUDA RNG 以支持回滚后精确重跑。
- **准出验证门槛**：GPU Pilot C7（CUDA RNG 比特一致）与 C8（回滚后精确重跑）通过。

### `BLK-04` [P1] — 缺少事务边界 CUDA 同步与 Sticky CUDA Error 分类
- **精确位置**：`tx_manager.py:522, 538-547, 735-758`
- **根因**：`Task 0`（`not ancs`）与 `use_m5=False` 下 `opt.step()` 后无任何 `.cpu()` 或 `torch.cuda.synchronize()`，异步内核错误可逃逸出 `execute_step`；且 `except BaseException` 对 sticky CUDA context 错误仍尝试执行 GPU 回滚。
- **隔离修复方案**：
  1. 在 `opt.step()` 后（若本次未经过 M5 `.cpu()` 路径）及回滚校验前插入 `torch.cuda.synchronize(device)`；
  2. 新增 `_is_fatal_cuda_context_error(exc)` 分类器（识别 `illegal memory access`、`device-side assert`、`unspecified launch failure`、`hardware error`、`uncorrectable ECC`），命中时立即 `_latch_fatal()`、跳过全部 GPU 写操作并保留原始异常抛出 `FatalCudaContextError`。
- **准出验证门槛**：GPU Pilot C3、C5 与可选子进程 C9 通过。

### `BLK-05` [P1] — 回滚双份 GPU 分配、OOM 释放顺序错误、BF16 指纹崩溃与 `b_reg` 冗余拷贝
- **精确位置**：`checkpoint.py:641`；`tx_manager.py:181, 327, 333, 738, 771`；`trainer.py:258`
- **根因**：
  - `checkpoint.py:641`：`arr.numpy().tobytes()` 不支持 `torch.bfloat16`（NumPy 无原生 BF16 类型）；
  - `tx_manager.py:181`：`obj.detach().to(device=device).clone()` 跨设备产生双份 GPU 分配；且 `opt.zero_grad(set_to_none=True)` 在 `finally:`（回滚后）才执行；
  - `trainer.py:258`：`prev_b_snapshots[n].to(p.device)` 每 micro-batch 重复 H2D（`84 MiB/步` = `12.30 GiB/150步`）。
- **隔离修复方案**：
  1. `checkpoint.py:641` 改用 `arr.view(torch.uint8).numpy().tobytes()`（对所有 dtype 含 `bfloat16`/`float16`/`float8` 比特精确且零浮点转换）；
  2. `_restore_single` 优先对已存在且 shape/dtype/device 匹配的 `opt.state[p]` 执行原地 `dst.copy_(src)`；`_clone_to_device` 仅在 `obj.device == device` 时 `.clone()`；OOM 分支在回滚**前**先 `zero_grad(set_to_none=True)` + `torch.cuda.empty_cache()`；
  3. 仅在 `prev_b_snapshots` 提供 `gpu_resident=True` 选项（仅 `+21.00 MiB` VRAM，省 `12.30 GiB` H2D）；
  4. 顺手加固 `model_adapter.py:39`：`head_dim = getattr(cfg, "head_dim", None) or (h // n_heads)` 防止 `None` 触发 `TypeError`。
- **准出验证门槛**：CPU 单元测试验证 BF16 tensor 指纹 + `data_ptr` 原地回滚复用；GPU Pilot C5（OOM 回滚无二次 OOM）通过。

### `BLK-06` [P1] — 真实 T4 吞吐/PCIe/CPU FP64 耗时未实测 & `transformers` 跨版本 Config 漂移
- **精确位置**：`tx_manager.py:487-614`；`m5_math.py:205, 213, 468`；`checkpoint.py:88-118`
- **根因**：静态分析无法替代真实 Kaggle 2–4 vCPU + PCIe Gen3 pageable 带宽实测（`307–373 MiB/步` + 600 次/步同步 + `8,400` 次 FP64 QR/SVD）；且本地 `transformers 5.26.0` 与 Kaggle 4.x 的 `config.to_dict()` 字段结构（`rope_theta` vs `rope_parameters` / `layer_types`）可能触发 canonical config 不一致拒绝。
- **隔离修复方案**：在 GPU Pilot 阶段 A 锁定并记录 Kaggle 实际 `torch`/`transformers`/`peft` 版本（严禁跨主版本加载 checkpoint）；在阶段 D 实测全部耗时指标；若超 `WARNING` 阈值则将 `SubspaceBank` 移回 GPU、批量聚合 `conflict_ratios`（消除 56 次 `.item()`/步）并引入 pinned memory。
- **准出验证门槛**：GPU Pilot 阶段 A 与 D 全部通过阈值。

### `BLK-07` [P2] — Checkpoint 序列化 `weights_only=False` 与 CPU RAM 尖峰 + 历史生产脚本债务
- **精确位置**：`checkpoint.py:818-832, 891, 915`；`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py:477-482`（只读）
- **根因**：
  - `checkpoint.py` 使用 `torch.load(..., weights_only=False)`（须限定仅加载本项目自生成且 SHA-256 校验通过的受信任文件；且注意 SHA-256 校验 `L908` 位于外层 `torch.load` `L891` **之后**！外层信封本身仍是 pickle）；
  - `io.BytesIO()` + `buf.getvalue()` + `envelope` 造成 `2×–3×` CPU RAM 尖峰（`1.13–1.55 GiB`）；
  - 生产脚本 `train_loop4.py`（本阶段禁止修改）仍保留 `L477-480` NaN `break` 未 `zero_grad` 与 `L482` 尾窗固定 `/GRAD_ACCUM`。
- **隔离修复方案**：正式实验前将外层信封改为 JSON + 独立二进制文件（先验文件级 SHA-256 再反序列化，降低 pickle 攻击面与 `BytesIO` 峰值），并在未来单独审批的生产迁移阶段替换 `train_loop4.py` 缺陷。
- **准出验证门槛**：不阻塞最小合成 GPU Pilot；列为进入正式大规模实验前的 P2 加固项。
