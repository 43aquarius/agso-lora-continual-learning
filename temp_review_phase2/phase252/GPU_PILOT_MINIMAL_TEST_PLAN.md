# GPU Pilot 最小验证方案（设计文档 — 本阶段严禁执行）(`GPU_PILOT_MINIMAL_TEST_PLAN.md`)

> **状态声明**：`DESIGN_ONLY / NOT_EXECUTED`。本阶段（Phase 2.5.2）**未启动任何 GPU、未创建 Kaggle Notebook、未下载任何模型权重、未产生任何实验结果**。本方案只有在 `BLOCKER_REGISTER.md` 中全部 **P0 与前置 P1 整改项**于隔离原型分支完成修复并通过独立复审、且获得人工显式授权后，方可在单次 Kaggle 免费 T4 会话中执行。

## 0. 硬约束与预算边界

- **权重下载**：**0 字节**（阶段 A–D 全部使用随机初始化合成 Transformer，不下载 Qwen2.5-1.5B / SmolLM2-1.7B 权重，不下载正式数据集）。
- **正式实验与生产代码**：零修改（不触碰 `main`、`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`、实验注册表或论文）。
- **硬件与时长预算**：单卡 Kaggle 免费 NVIDIA T4（16GB，可用 `15,360 MiB`），**预计总 GPU 耗时 ≤ 8 分钟**（硬超时上限 `15 分钟`），远低于 Kaggle 每周 30 小时免费配额。
- **准入前置条件**：`BLK-01`、`BLK-02`、`BLK-03`（全部 P0）及 `BLK-04`、`BLK-05`（前置 P1）必须在隔离目录（如 `temp_review_phase2/phase253_gpu_pilot_candidate/`）完成修复并先通过 CPU 全量回归测试。

---

## A. CUDA 环境探测（预计耗时 `< 30 s`）

### A.1 探测项清单

| 编号 | 探测项 | 采集方法 | 输出字段 |
|---|---|---|---|
| A1 | GPU 型号与计算能力 | `torch.cuda.get_device_name(0)`, `get_device_capability(0)` | 预期 `Tesla T4`, `(7, 5)` |
| A2 | 物理/ECC 后可用显存 | `torch.cuda.mem_get_info(0)`, `get_device_properties(0).total_memory` | `free_mib`, `total_mib`（确认 ECC 扣减） |
| A3 | 软件栈精确版本 | `python`, `torch`, `torch.version.cuda`, `cudnn`, `transformers`, `peft`, `numpy`, `scipy` | 记录完整 lock JSON，核对 `transformers` 4.x vs 5.x |
| A4 | FP16 / BF16 硬件支持 | `torch.cuda.is_bf16_supported()` + 小张量 FP16/FP32/FP64 GEMM 吞吐探测 | 确认 T4 `bf16` 无原生 Tensor Core、FP64 ≈ `1/32` FP32 |
| A5 | AMP / `GradScaler` / SDPA 后端 | `torch.amp.autocast('cuda', dtype=torch.float16)` + `GradScaler('cuda')` 冒烟；探测 `sdpa_kernel`（`flash` / `mem_efficient` / `math`）对带 padding `attention_mask` 的实际调度结果 | **关键**：验证 T4 是否命 `mem_efficient` 还是回退 `math` SDPA |
| A6 | 显存分配与释放行为 | 分配 `4 GiB` → 记录 `allocated/reserved` → `del` + `empty_cache()` → 记录残余 `allocated/reserved` | 验证 `allocated` 归零、无驱动泄漏 |
| A7 | 主机 CPU 核数 / RAM / 磁盘 / PCIe 带宽 | `os.cpu_count()`, `/proc/meminfo`, `shutil.disk_usage`, `128 MiB` pageable vs pinned H2D/D2H 实测 | 填补 `BLK-06` 真实带宽空白 |

### A.2 通过阈值与失败处理

- **PASS 阈值**：`total_mib >= 14,500 MiB`、`free_mib >= 14,000 MiB`、FP16 autocast 正常、分配释放后 `allocated_delta <= 16 MiB`、主机可用 RAM `>= 12 GiB`、可用磁盘 `>= 5 GiB`。
- **FAIL 处理**：立即中止后续 B/C/D 阶段，保存 `env_probe.json`；若 SDPA 回退 `math` 且无 `mem_efficient`，记录警告并在阶段 D 检查保守上界显存。

---

## B. 小型合成模型事务测试（设计代码结构，**未执行**；预计耗时 `~2 min`）

使用与目标模型同家族、随机初始化（**零下载**）的两种合成配置：

| 合成配置 | 架构类 | `L` | `h` | `inter` | `nh / nkv` | `V` | `r` | `B / S` | 用途 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Synth-Qwen2-Tiny` | `Qwen2ForCausalLM` | `28` | `256` | `512` | `8 / 2`（GQA 4:1） | `2048` | `16` | `4 / 128` | 验证真实 28 层、112 LoRA 模块、56 中间层（`8..21`）、QKV bias、GQA 非方阵 `v_proj` |
| `Synth-Llama-Tiny` | `LlamaForCausalLM` | `24` | `256` | `512` | `8 / 8`（MHA 1:1） | `2048` | `16` | `4 / 128` | 验证真实 24 层、96 LoRA 模块、48 中间层（`7..18`）、无 bias、MHA 方阵 `v_proj` |
| `Synth-Qwen2-FullShape-1Step`（可选仅阶段 D） | `Qwen2ForCausalLM`（`config` 同 1.5B，随机初始化） | `28` | `1536` | `8960` | `12 / 2` | `151936` | `16` | `4 / 384` | **零下载**下精确测量 1.5B 全尺寸 T4 峰值显存、PCIe 与 56 模块 FP64 求解耗时 |
| `Synth-SmolLM2-FullShape-1Step`（可选仅阶段 D） | `LlamaForCausalLM`（`config` 同 1.7B，随机初始化） | `24` | `2048` | `8192` | `32 / 32` | `49152` | `16` | `4 / 384` | **零下载**下精确测量 1.7B 全尺寸 T4 峰值显存与 MHA 注意力矩阵后端 |

### B.1 伪代码 / 测试接口设计（仅设计草图，严禁本阶段执行）

```python
# DESIGN ONLY — DO NOT EXECUTE IN PHASE 2.5.2
def run_pilot_tx_suite(model_builder, amp_scheme: str, adamw_strategy: str):
    """
    amp_scheme in {"scheme_a_fp32_lora_no_scaler", "scheme_b_real_grad_scaler"}
    adamw_strategy in {"S1_KEEP_ORIGINAL", "S3c_PROJ_M_AB_EUCLID", "S3f_JOINT_AB_PRECOND_WD"}
    """
    device = torch.device("cuda:0")
    model = model_builder(dtype=torch.float16).to(device)  # base FP16, LoRA A/B FP32
    mid_mods, non_mid_mods, cov = discover_and_validate_peft_lora_pairs(model, expected_rank=16)
    anchor_bank = FactoredAnchorBank([m["id"] for m in mid_mods], lora_r=16)
    subspace_bank = SubspaceBank(energy_threshold=0.95, max_basis_dim=64)
    scaler = torch.amp.GradScaler("cuda") if amp_scheme == "scheme_b_real_grad_scaler" else None

    # 3 synthetic tasks x 2 epochs x 4 opt steps (grad_accum=4, with padding attention_mask & labels=-100)
    # 1) Assert every forward runs under torch.amp.autocast("cuda", dtype=torch.float16)
    # 2) Assert all_trainable remain torch.float32 on cuda:0
    # 3) Assert M5 postcheck FAIL_POSTCAST == 0, exp_avg_sq >= 0 & untouched data_ptr()
    # 4) Save task-boundary checkpoint after T0, T1, T2 (with CUDA RNG state_all!)
    # 5) Reload T1 checkpoint on fresh model instance, run T2 with identical inputs ->
    #    compare bit-exact (or documented deterministic tolerance with CUBLAS_WORKSPACE_CONFIG)
```

### B.2 通过阈值与失败处理

- **PASS 阈值**：
  - `Synth-Qwen2-Tiny`（112 模块 / 56 中间层）与 `Synth-Llama-Tiny`（96 模块 / 48 中间层）全部通过 `discover_and_validate_peft_lora_pairs` 断言；
  - `FAIL_POSTCAST == 0`、`exp_avg_sq >= 0`、`exp_avg_sq.data_ptr()` 在 S3c/S3f 后不变；
  - `p.grad is None` 100% 成立；
  - Scheme A 与 Scheme B（若启用）各跑通 3 任务无未捕获异常；
  - Checkpoint 保存/重载后，adapter 权重与 `prev_b_snapshots` 100% `torch.equal` 比特一致，且 `torch.cuda.get_rng_state_all()` 比特一致。
- **FAIL 处理**：记录 `tx_state`、失败 `module_id` 与完整 traceback，标记 `PILOT_B_FAIL`，**禁止**进入真实权重实验。

---

## C. 故障注入计划（预计耗时 `~2 min`）

| 编号 | 注入故障 | 触发方式 | 预期行为 & 严格通过阈值 | 失败处理 |
|---|---|---|---|---|
| **C1** | **AMP overflow**（Scheme B） | 将单 micro-batch loss 乘 `1e4` 或强制将 `init_scale=2**24` 令梯度上溢 | `scaler.step` 跳过更新；**`opt` 权重与 `opt.state` 0 字节变化**；**`scheduler.last_epoch` 不前进**；`scaler.get_scale()` 按 `backoff_factor` 下降；后续正常步可继续训练且**不报 `unscale_() already called`** | 阻断 Scheme B 准入 |
| **C2** | **NaN / Inf loss 与梯度**（Scheme A） | (a) loss 注入 `NaN`/`Inf`；(b) 有限 loss 后向 hook 对单个 `p.grad` 注入 `Inf` | (a) `zero_grad(set_to_none=True)` 且中断窗口无梯度泄漏；(b) `isfinite` 门控在 `opt.step()` 前拦截，`opt.state` / 权重 0 变化，`scheduler` 不前进 | 阻断 Scheme A 准入 |
| **C3** | **`optimizer.step()` 后失败** | `inject_opt_step_post_fault=RuntimeError("boom")`（真实 GPU `opt.step()` 后抛错） | `CLEAN_STEP_ROLLBACK`；全 112/96 模块 $A, B$ 与 `exp_avg`/`exp_avg_sq`/`step` 与快照 **100% `torch.equal`**；`scheduler` 与 `pg["lr"]` 未变；`RecoverableStepAbort` fail-closed 抛出 | 阻断 GPU 准入 |
| **C4** | **`scheduler.step()` / `scaler.update()` 后失败** | `inject_sched_step_post_fault=RuntimeError("boom")`（含 `unscale_()` 后、rollback 后紧接下一步测试） | 同 C3，且真实 `scaler.state_dict()` 恢复一致、`_per_optimizer_states` 干净复位、**紧接的下一正常步可正常 `unscale_()` + `step()`** | 阻断 GPU 准入 |
| **C5** | **真实 CUDA OOM 注入** | 在事务中申请超大张量 `torch.empty((8, 1024, 1024, 1024), device="cuda")` 触发 `torch.OutOfMemoryError` | 捕获 OOM → **先释放 `grad` 与 `empty_cache()`** → `torch.cuda.synchronize()` 探活成功 → 原地 `copy_` 完整回滚无二次 OOM → 权重/状态 100% 比特一致 → 下一步在正常显存下可运行（或安全 fail-closed 重载 checkpoint） | 若发生二次 OOM，优化原地回滚后重测 |
| **C6** | **Checkpoint 保存中断** | Hook `os.replace` 前抛 `OSError("ENOSPC")` / `KeyboardInterrupt` | 已存在的上一任务 checkpoint **SHA-256 完好不变**；`.tmp.<pid>` 临时文件被清理（0 残留） | 阻断 checkpoint 准入 |
| **C7** | **CPU + CUDA RNG 恢复** | 在 GPU 上启用 `lora_dropout=0.05` 保存 checkpoint，推进 GPU dropout/rand 若干次，再恢复 checkpoint | `random.getstate()`、`torch.get_rng_state()`、`torch.cuda.get_rng_state_all()` 全部 **100% 比特一致**；紧随其后的 `torch.rand(1024, device="cuda")` 输出 **100% `torch.equal`** | 阻断复现性准入 |
| **C8** | **事务回滚后精确重跑** | Step $k$ 注入故障回滚（含 RNG 恢复）后重跑 Step $k$ vs 无故障基线 Step $k$ | 设置 `torch.use_deterministic_algorithms(True, warn_only=True)` + `CUBLAS_WORKSPACE_CONFIG=:4096:8`；权重与 loss 误差 `max_abs_diff == 0.0`（若 cuBLAS 存在非确定性记录实测 `max_abs_diff` 并要求 `<= 1e-6`） | 记录非确定性算子清单 |
| **C9** | **子进程 Sticky CUDA Error 隔离测试（可选）** | 仅在**独立 `subprocess`** 中故意触发 `device-side assert`（绝不在主进程运行！） | 事务管理器识别 sticky error，**立即 `_latch_fatal()` 且跳过 CUDA 回滚**，保留原始根因异常，子进程非零退出码终止 | 完善关键词/异常类型识别表 |

---

## D. 全尺寸合成性能与显存测量计划（预计耗时 `~3 min`，零权重下载）

使用随机初始化的全尺寸 `Synth-Qwen2-FullShape-1Step`（`1.5437B`）与 `Synth-SmolLM2-FullShape-1Step`（`1.7114B`），在锁定超参 **`B=4, S=384, grad_accum=4, r=16`** 下各跑 **5 个优化步（`t_idx=1`，预填 3 组随机合法 FP64 锚点模拟最重第 4 任务负载）**，记录：

| 指标 | 采集方式 | PASS 阈值（硬红线） | WARNING 区间（需优化） | FAIL 处理 |
|---|---|---|---|---|
| `peak_allocated_vram_mib` | `torch.cuda.max_memory_allocated() / 2**20` | `<= 12,000 MiB` | `10,500–12,000 MiB` | 开启 `gradient_checkpointing` 重测 |
| `peak_reserved_vram_mib` | `torch.cuda.max_memory_reserved() / 2**20` | **`<= 13,500 MiB`**（相对可用 `15,000 MiB` 保底 `>= 1.5 GiB` 余量） | `12,000–13,500 MiB` | 开启 `gradient_checkpointing` 或降 `B=2, grad_accum=8` |
| 单步总耗时 `step_ms` | CUDA Event + `time.perf_counter()` | `<= 4,000 ms/步`（150 步训练 ≤ 10 min） | `2,500–4,000 ms/步` | 评估将 `prev_b_snapshots` / `SubspaceBank` 移回 GPU |
| M5 CPU 求解占比 | 56/48 模块 `solve_ms + chk_ms + st_ms` 累加 | **`<= 1,500 ms/步`**（150 步 ≤ 3.75 min） | `800–1,500 ms/步` | 优化 NumPy BLAS 线程数 / 仅在激活时做写回回读 |
| `snapshot_ms`（D2H） | `tx_manager.py:485-498` | `<= 250 ms/步` | `100–250 ms/步` | 启用 pinned memory staging buffer |
| `rollback_ms`（H2D + 校验） | 单步强制回滚计时 | `<= 500 ms/次` | `250–500 ms/次` | 改为原地 `copy_` + 合并校验 |
| `checkpoint_save_ms` / `load_ms` | 含 `os.fsync` 与 `base_fp` | `save <= 15 s`, `load <= 15 s` | `8–15 s` | 改为流式哈希（消除 `BytesIO` 3× 峰值） |
| `pcie_transfer_ms` & CPU RAM 峰值 | `/proc/self/status` `VmHWM` | `VmHWM <= 12 GiB` | `8–12 GiB` | 优化序列化与临时副本 |

## E. GPU Pilot 退出判据

- 仅当 **A（全 PASS）+ B（全 PASS）+ C1–C8（全 PASS）+ D（全部指标达到 PASS 阈值）** 时，才可签署 `GPU_PILOT_PASSED`，进而申请真实权重小规模试跑授权。
- 任一项触发 FAIL：停止推进，归档原始 JSON/CSV 日志至新评审目录，回退至隔离修复流程。
