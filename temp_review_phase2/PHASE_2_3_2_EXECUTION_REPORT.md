# Phase 2.3.2 执行报告：验证框架修复、真 CUDA QR/SVD 校准与 T4 显存泄漏根因核查

- **阶段**：Phase 2.3.2（Pre-Freeze Verification Framework Fixes & T4 VRAM Leak Root-Cause Verification）
- **目标分支**：`review/phase-2-2-temp`（基于父提交 `6949b77cab89013b393300bcf92250dd55686345`）
- **保护边界**：`main`（`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`）、`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`、`paper/agso_lora_paper.tex`、历史结果与正式实验登记表均**零修改**；正式 Phase 2.3 GPU 实验运行次数为 **0**（正式预算仍完整保留 `36 runs / 373.3 min`）。
- **Kaggle 验证内核**：[`merivirrat/agso-lora-phase232-prefreeze-verify`](https://www.kaggle.com/code/merivirrat/agso-lora-phase232-prefreeze-verify)（v1 实测完成于 `2026-12-03 07:54 UTC`，总脚本耗时 `37.18 s`）
- **实测运行环境**（由脚本动态采集，非硬编码）：
  - GPU：`Tesla T4`（`14911.7 MB`）
  - Python：`3.13.16` | Platform：`Linux-6.18.55+-x86_64-with-glibc2.39`
  - PyTorch：`2.11.0+cu130` | CUDA：`13.0` | cuDNN：`92700`
  - NumPy：`2.1.3` | BLAS/LAPACK：`scipy-openblas 0.3.27`

---

## 1. 总览与状态分类（严格区分 PASS / FAIL / SKIP / 覆盖边界）

> **声明**：本报告严格遵守零放宽阈值、零隐瞒失败原则。任何失败项均如实标为 `FAIL`，且不将合成模型或代理脚本验证等同于生产训练代码 `train_loop4.py` 的端到端验证。

| 任务 | 验证内容 | 实测结果 | 覆盖范围与边界分类 | 输出文件 |
|---|---|---|---|---|
| **Task 1** | 真 CUDA `QR_FP64` / 真 `QR_FP32` / 真 `SVD_FP32` 校准（36 组 × 10 seeds） | **部分 FAIL**：`QR_FP64` **12/12 PASS**；`QR_FP32` **12/12 PASS**；`SVD_FP32` **6/12 PASS, 6/12 FAIL** | 真 Tesla T4 CUDA 实测；严格执行暂定阈值（`FP64: 1e-11`, `FP32: 1e-5`），未放宽 | `temp_review_phase2/kaggle_phase232_t4/output/cuda_qr_svd_calibration_results.csv` |
| **Task 2** | 真实断言式 AGSO/AdamW 两步回归 + 独立 NumPy 参考实现 | **PASS**（10/10 断言通过） | **仅合成 4 层 LoRA CPU 模型 + 独立 NumPy 参考**；**未覆盖**生产 `train_loop4.py` | `temp_review_phase2/kaggle_phase232_t4/output/agso_adamw_regression_results.json` |
| **Task 3** | 完整 6 项随机种子与 cuDNN 标志验证 | **PASS**（6/6 通过） | 仅验证 RNG 序列复现与 cuDNN 标志；**不证明** CUDA 算子或端到端训练确定性 | `temp_review_phase2/kaggle_phase232_t4/output/seed_verification_results.json` |
| **Task 4** | 9 阶段显存泄漏根因诊断 + 两次独立作用域 `T1 -> T2` Smoke（阈值 `1.0 MB`） | **FAIL**（Run 1: `+9.125 MB > 1.0 MB` **FAIL**；Run 2 显存增量: **`0.0 MB <= 1.0 MB`**） | 真 Tesla T4 + `Qwen2.5-1.5B-Instruct` 代理 Smoke；**根因已查明**（见第 5 节） | `temp_review_phase2/kaggle_phase232_t4/output/t4_smoke_two_runs_results.json` |
| **Task 5** | T4 Smoke 训练逻辑核查（`-100` pad 掩码、投影耗时、`b_reg`、`delta_A/B`、`min_update_cos`） | **FAIL**（`-100` 掩码与 `56` 模块投影调用通过，但 `delta_A=0, delta_B=0, b_reg=0` 触发断言失败） | 暴露出验证脚本自身的 1-step warmup `lr=0` 缺陷（见第 6 节）；**生产代码未验证** | `temp_review_phase2/kaggle_phase232_t4/output/t4_smoke_two_runs_results.json` |
| **未执行项** | `F0`–`F6` 生产代码修改与回归、36 组正式 Phase 2.3 GPU 实验 | **未执行（按保护边界禁止）** | 生产 `train_loop4.py` 尚未进入实现与回归阶段 | — |

---

## 2. Task 1：真 CUDA QR / SVD 校准（36 组 × 10 seeds）

已彻底修复 Phase 2.3.1 中将 `FP64 QR` 强转 `FP32` 充当 `QR_FP32` 的脚本缺陷。本次在 Tesla T4 CUDA 上分别以真实输入精度直接运行：
1. `QR_FP64`：`torch.linalg.qr(M.to(float64))`（暂定阈值 `1e-11`）
2. `QR_FP32`：`torch.linalg.qr(M.to(float32))`（暂定阈值 `1e-5`）
3. `SVD_FP32`：`torch.linalg.svd(M.to(float32), full_matrices=False)`（暂定阈值 `1e-5`）

### 2.1 分方法汇总

| 方法 | 总组数 | PASS | FAIL | 最大 `frob_max`（`‖Q^T Q - I‖_F`） | 最大 `max_abs_max` | 暂定阈值 |
|---|---:|---:|---:|---:|---:|---:|
| `QR_FP64` | 12 | **12** | 0 | `8.491e-15` | `1.443e-15` | `1e-11` |
| `QR_FP32` | 12 | **12** | 0 | `4.367e-06` | `7.153e-07` | `1e-5` |
| `SVD_FP32` | 12 | 6 | **6** | `6.123e-05` | `2.390e-05` | `1e-5` |

### 2.2 `SVD_FP32` 全部 6 项 FAIL 明细（未放宽阈值）

| `op` | `d_in` | `k_cols` | `frob_mean` | `frob_p95` | `frob_max` | `max_abs_max` | 暂定阈值 | 判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `SVD_FP32` | 64 | 20 | `1.206e-05` | `1.508e-05` | `1.665e-05` | `8.464e-06` | `1e-5` | **FAIL** |
| `SVD_FP32` | 64 | 64 | `5.497e-05` | `6.091e-05` | `6.123e-05` | `1.711e-05` | `1e-5` | **FAIL** |
| `SVD_FP32` | 1536 | 20 | `1.171e-05` | `1.449e-05` | `1.487e-05` | `7.212e-06` | `1e-5` | **FAIL** |
| `SVD_FP32` | 1536 | 64 | `5.349e-05` | `5.621e-05` | `5.689e-05` | `1.645e-05` | `1e-5` | **FAIL** |
| `SVD_FP32` | 8960 | 20 | `1.135e-05` | `1.342e-05` | `1.373e-05` | `8.583e-06` | `1e-5` | **FAIL** |
| `SVD_FP32` | 8960 | 64 | `5.156e-05` | `5.782e-05` | `5.835e-05` | `2.390e-05` | `1e-5` | **FAIL** |

### 2.3 工程含义
- 在真实 Tesla T4 CUDA（PyTorch `2.11.0+cu130`）下，**`SVD_FP32` 在 `k >= 20` 时正交性误差稳定超过 `1e-5`（最高达 `6.123e-05`）**，约为同尺寸 `QR_FP32`（最高 `4.367e-06`）的 **14 倍**，而 `QR_FP64` 稳定在 `1e-15` 量级（最高 `8.491e-15`）。
- 这为后续 `F0` 子空间基正交化提供了直接实证依据：若要求正交性 `< 1e-5` 乃至更高精度，不能依赖 `FP32 SVD` 的直接输出，应采用 `FP64 QR`（或至少 `FP32 QR` 并在测试中区分 `QR_FP64`/`QR_FP32` 与 `SVD_FP32` 的真实硬件误差上界）。

---

## 3. Task 2：真实断言式 AGSO/AdamW 两步回归与独立 NumPy 参考

- **验证范围（明确限定）**：4 层合成 LoRA CPU 模型（同进程对照）+ 独立 NumPy FP64→FP32 投影参考实现；**不代表** `train_loop4.py` 生产代码的回归已通过。
- **总体状态**：**PASS**（10/10 断言全部通过）

| 断言项 | `frob_diff` / `abs_diff` | `max_abs_diff` | `rel_diff` | `bitwise_equal` | 容差 (`atol`, `rtol`) | 判定 |
|---|---:|---:|---:|---|---|---|
| `b_reg_step2` | `0.0` | — | `0.0` | `True` | `(1e-7, 1e-6)` | **PASS** |
| `g_pre_step2` | `0.0` | `0.0` | `0.0` | `True` | `(1e-7, 1e-6)` | **PASS** |
| `g_post_step2` | `0.0` | `0.0` | `0.0` | `True` | `(1e-7, 1e-6)` | **PASS** |
| `g_clip_step2` | `0.0` | `0.0` | `0.0` | `True` | `(1e-7, 1e-6)` | **PASS** |
| `params_after_2steps` | `0.0` | `0.0` | `0.0` | `True` | `(1e-6, 1e-5)` | **PASS** |
| `adam_exp_avg` | `0.0` | `0.0` | `0.0` | `True` | `(1e-6, 1e-5)` | **PASS** |
| `adam_exp_avg_sq` | `0.0` | `0.0` | `0.0` | `True` | `(1e-6, 1e-5)` | **PASS** |
| `adam_step_counter` | `expected=2`, `all_exact_equal=True` | — | — | `True` | exact | **PASS** |
| `subspace_proj_P` | `0.0` | `0.0` | `0.0` | `True` | `(1e-6, 1e-6)` | **PASS** |
| `independent_numpy_ref_proj_step2_l1` | `3.297e-09` | `1.863e-09` | `2.362e-08` | `False` | `(1e-6, 1e-5)` | **PASS** |

---

## 4. Task 3：完整 6 项随机种子与 cuDNN 标志验证

- **总体状态**：**PASS**（6/6 通过，seed=`1024`，Tesla T4 CUDA 实测）
- **验证范围声明**：仅验证 Python/NumPy/PyTorch CPU/PyTorch CUDA RNG 序列复现与 cuDNN 确定性标志，**不证明**全部 CUDA 算子或端到端训练确定性。

| 检查项 | 实测结果 | 详情 |
|---|---|---|
| `python_random` | **PASS** | 两次序列完全一致（首值 `0.7970515714521261`） |
| `numpy_randn` | **PASS** | 两次序列完全一致（首值 `2.1244486275782046`） |
| `torch_cpu_randn` | **PASS** | 两次序列完全一致（首值 `-1.4836688041687012`） |
| `torch_cuda_randn` | **PASS** | 两次 CUDA 序列完全一致（首值 `-0.4461258351802826`） |
| `cudnn_deterministic` | **PASS** | `True` |
| `cudnn_benchmark` | **PASS** | `False` |

---

## 5. Task 4：9 阶段显存泄漏根因诊断与两次独立作用域 Smoke

### 5.1 Run 1 的 9 阶段显存追踪（基线 `alloc_baseline = 8.125 MB`, `res_baseline = 20.0 MB`）

| 阶段 | `allocated_mb` | `reserved_mb` | `max_allocated_mb` | 阶段变化与诊断说明 |
|---|---:|---:|---:|---|
| `1_after_model_load` | `2953.4023` | `3154.0` | `2953.4023` | 加载 `Qwen2.5-1.5B-Instruct` FP16 基座 |
| `2_after_lora_inject` | `2997.5898` | `3194.0` | `2997.8164` | 注入 LoRA (`r=16`) 并转 FP32 |
| `3_after_T1_Finance_smoke` | `3166.9653` | `5318.0` | `4406.5591` | T1 训练峰值 `4406.56 MB` |
| `4_after_T2_ARC_smoke` | `3189.4751` | `5974.0` | `4830.3433` | T2 训练峰值 `4830.34 MB` |
| `5_after_del_model_base_opt_sched` | **`155.8257`** | `5974.0` | `4830.3433` | 仅删 `model/base_model/optimizer/scheduler` 后仍残留 `155.83 MB` |
| `6_after_del_trainable_and_loop_vars` | **`18.8921`** | `5974.0` | `4830.3433` | 删除 `trainable` 与循环变量 `p/inp/attn/lbl_t/out_obj/loss/b_reg` 后**立减 `136.93 MB`** |
| `7_after_inner_gc` | `18.8921` | `5974.0` | `4830.3433` | 函数内 `gc.collect()` |
| `8_after_inner_empty_cache` | `18.8921` | `52.0` | `4830.3433` | `reserved` 从 `5974.0 MB` 降至 `52.0 MB` |
| `9_after_function_return_and_outer_cleanup` | **`17.2500`** | `42.0` | `4830.3433` | 退出函数作用域并执行外层清理后再释 `1.6421 MB` |

### 5.2 两次独立作用域 `T1 -> T2` 对比（严格阈值 `<= 1.0 MB`）

| 指标 | Run 1 | Run 2 | 说明 |
|---|---:|---:|---|
| `alloc_baseline_mb` | `8.125` | `17.25` | Run 2 以 Run 1 清理后的 `17.25 MB` 为基线 |
| `allocated_after_mb` | `17.25` | `17.25` | 两次结束后均精确回到 `17.25 MB` |
| `reserved_after_mb` | `42.0` | `42.0` | 无持续增长 |
| **`leak_delta_mb`** | **`+9.125`**（**FAIL** `> 1.0`） | **`0.0000`**（显存项 **PASS** `<= 1.0`） | **无跨 run 累积泄漏** |
| T1 / T2 峰值显存 | `4406.56` / `4830.34 MB` | `4407.84` / `4830.34 MB` | 远低于 T4 `14911.7 MB` 上限 |
| `elapsed_sec` | `26.38 s` | `5.16 s` | Run 2 命中本地 HF 缓存 |

### 5.3 显存泄漏根因结论
1. **Phase 2.3.1 的 `54.41 MB` 残留来源已定位**：Stage 5 -> Stage 6 释放 `136.93 MB`，证明在函数作用域内残留 `trainable` 列表、循环变量 `p` 及 batch 张量引用是导致模型与优化器删除后显存未归零的主要原因。
2. **Run 1 的 `+9.125 MB` 为一次性冷启动增量，而非累积泄漏**：Run 1 结束后显存稳定在 `17.25 MB`；Run 2 完整执行 `T1 -> T2` 后精确回到 `17.25 MB`（`leak_delta_mb = 0.0000 MB`），说明 `+9.125 MB` 是首次加载并运行 `Qwen2.5-1.5B` 时的 CUDA 运行时/算子一次性常驻分配，后续多次运行不会累积增长。
3. **严格判定**：按预注册规则 `leak_delta <= 1.0 MB`，Run 1 记为 **FAIL**（`9.125 MB > 1.0 MB`），Run 2 显存项满足 `0.0 <= 1.0 MB`（但因 Task 5 断言失败，Run 2 整体仍记为 **FAIL**）。

---

## 6. Task 5：T4 Smoke 训练逻辑核查与暴露的新缺陷

### 6.1 Phase 2.3.1 缺陷修复确认
- **Padding `-100` 掩码修复**：Phase 2.3.1 中 `verify_phase231_t4.py` 存在 `labels=inp` 未对 prompt 与 pad token 置 `-100` 的缺陷；本次 `verify_phase232_t4.py` 已修复并逐 batch 断言 `(lbl_t[attn == 0] != -100).any() == False`，Run 1 与 Run 2 的 T1/T2 均通过（`pad_tokens_masked_neg100 = True`）。
- **AGSO 投影调用与耗时**：T1 `proj_module_calls = 0`（`0.0 ms`）；T2 `proj_module_calls = 56`（Run 1: `68.816 ms`，Run 2: `46.551 ms`），`bank_modules = 56`，`prev_b_modules = 112`，`bank_basis_dims_sample = [16, 16, 16, 16]`。

### 6.2 本次暴露的真实 FAIL：`lora_A/B` 零更新（1-step warmup `lr = 0.0`）
Run 1 与 Run 2 均触发以下严格断言失败：
- `lora_A_total_delta_frob = 0.0`（断言要求 `> 0.0`）
- `lora_B_total_delta_frob = 0.0`（断言要求 `> 0.0`）
- `b_reg_mean = 0.0`（断言要求 `> 0.0`）
- `min_update_cos = -0.0`、`r_removed_steps = [0.0]`、`avg_gate_ratio = 0.0`

**精确根因**：
- `verify_phase232_t4.py` 第 437 行在每个 task 上设置了 `get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=1, num_training_steps=2)`，而每个 task 仅采样 16 条样本（`batch_size=4, grad_accum=4`，共 **1 次** `optimizer.step()`）。
- 在 HuggingFace 的 `get_cosine_schedule_with_warmup` 中，当 `num_warmup_steps >= 1` 时，**第 0 步（首次 `scheduler.step()` 之前）学习率为 `0.0`**。因此每个 task 唯一的 `optimizer.step()` 都在 `lr = 0.0` 下执行，导致：
  1. `lora_B` 保持初始值 `0.0` 未发生任何更新（`delta_B = 0.0`）；
  2. 由于 LoRA 中 `grad(lora_A) ∝ lora_B^T`，T1 与 T2 期间 `lora_A` 梯度恒为 `0.0`（`delta_A = 0.0`）；
  3. T2 的 `b_reg = Σ ‖B - B_prev‖² = 0.0`，且 `g_pre = 0` 导致 `min_update_cos = -0.0` 与 `avg_gate_ratio = 0.0`。
- **结论**：Task 5 的真实梯度更新、非零 `b_reg` 及非零投影门控行为在本次 1-step Smoke 中**尚未得到有效验证**（若后续获准补跑，只需将 Smoke 设为 `num_warmup_steps=0` 或每 task 至少 `2` 个 optimizer step 即可验证真实非零更新；本阶段按要求如实记录 `FAIL` 并暂停等待独立评审）。

---

## 7. 交付物清单

1. `temp_review_phase2/PHASE_2_3_2_EXECUTION_REPORT.md`（本报告）
2. `temp_review_phase2/kaggle_phase232_t4/verify_phase232_t4.py`（Phase 2.3.2 修正后 T4 验证脚本）
3. `temp_review_phase2/kaggle_phase232_t4/kernel-metadata.json`（Kaggle 内核配置）
4. `temp_review_phase2/kaggle_phase232_t4/output/cuda_qr_svd_calibration_results.csv`（36 组 × 10 seeds 真 CUDA 校准数据）
5. `temp_review_phase2/kaggle_phase232_t4/output/agso_adamw_regression_results.json`（合成模型回归 + 独立 NumPy 参考结果）
6. `temp_review_phase2/kaggle_phase232_t4/output/seed_verification_results.json`（6 项随机种子与 cuDNN 标志验证结果）
7. `temp_review_phase2/kaggle_phase232_t4/output/t4_smoke_two_runs_results.json`（9 阶段显存诊断 + 两次独立 Smoke 结果）
8. `temp_review_phase2/kaggle_phase232_t4/output/agso-lora-phase232-prefreeze-verify.log`（完整 Kaggle 执行日志）
