# Phase 2.3.3 执行报告：验证失败项闭环与预冻结复验

- **阶段**：Phase 2.3.3（Verification Failure Closure & Pre-Freeze Revalidation）
- **目标分支**：`review/phase-2-2-temp`（基于父提交 `05104661b5c0fdab1688dcc997d01d669d14de6f`）
- **旧版备份**：已在 `temp_review_phase2/backup_phase232_before_233/` 完整备份 Phase 2.3.2 脚本、报告与全部输出；原 `temp_review_phase2/kaggle_phase232_t4/` 零覆盖。
- **保护边界**：`main`（`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`）、`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`、`paper/agso_lora_paper.tex`、历史实验结果与正式实验登记表均**零修改**；正式 Phase 2.3 GPU 实验运行次数为 **0**（正式预算仍保留 `36 runs / 373.3 min`）。
- **Kaggle 验证内核**：[`merivirrat/agso-lora-phase233-prefreeze-verify`](https://www.kaggle.com/code/merivirrat/agso-lora-phase233-prefreeze-verify)（v1 实测完成于 `2026-12-03 16:02 UTC`，脚本执行耗时 `66.81 s`）
- **实测运行环境**（由脚本动态采集）：
  - GPU：`Tesla T4`（`14911.7 MB`）
  - Python：`3.13.16` | Platform：`Linux-6.18.55+-x86_64-with-glibc2.39`
  - PyTorch：`2.11.0+cu130` | CUDA：`13.0` | cuDNN：`92700`
  - NumPy：`2.1.3` | BLAS/LAPACK：`scipy-openblas 0.3.27`

---

## 1. 验证覆盖边界总览（严格区分六类验证层级）

> **原则声明**：本报告所有 PASS/FAIL 均由验证脚本按原定阈值自动判定，零硬编码、零放宽阈值、零删除断言。严格区分以下六类覆盖边界，不将代理模型 Smoke 或合成 CPU 验证等同于生产训练端到端验证。

| 覆盖类别 | 对应任务 / 项目 | 自动判定状态 | 具体范围与局限说明 |
|---|---|---|---|
| **1. 真正的 CUDA 实测** | Task 1A（随机高斯 63 组 × 10 seeds） | **部分 FAIL**：`QR_FP64` 21/21 PASS；`QR_FP32` 21/21 PASS；`SVD_FP32` **9/21 PASS, 12/21 FAIL** | Tesla T4 真 CUDA 实测；严格执行 `FP64: 1e-11` / `FP32: 1e-5` 阈值 |
| **1. 真正的 CUDA 实测** | Task 1B（真实 `SubspaceBank` LoRA-A 历史矩阵，24 组 / 96 次评估） | **部分 FAIL**：`QR_FP64` 8/8 PASS；`QR_FP32` 8/8 PASS；`SVD_FP32` **0/8 PASS, 8/8 FAIL** | 输入取自真实 `Qwen2.5-1.5B-Instruct` `T1->T2` 权重与拼接历史基 |
| **2. 合成 CPU 模型验证** | Task 2（同实现 `diag_off` vs `diag_on` 不变性） | **PASS**（5/5） | 4 层合成 LoRA CPU 模型同代码对照，**不构成独立参考** |
| **3. 独立参考实现** | Task 2（PyTorch vs 独立 NumPy FP64 参考实现） | **PASS**（14/14） | 独立手写 NumPy FP64 前向/反向/B-anchor/AGSO/裁剪/AdamW，覆盖 Step 1 & Step 2 全部 6 类量 |
| **4. 代理模型 Smoke** | Task 3（修复 LR 调度后的 3 次独立 `T1->T2` 训练逻辑） | **PASS**（3/3 runs） | `Qwen2.5-1.5B-Instruct` 32 样本/2 步代理 Smoke；**非生产 `train_loop4.py` 端到端验证**；且 2 步下 `min_update_cos ∈ [-0.112, -0.094]` 未自然触发 `tau=-0.15` 门控 |
| **4. 代理模型 Smoke** | Task 4（逐变量显存释放隔离 + 3 次独立 Smoke，阈值 `1.0 MB`） | **FAIL**（Run 1: `+9.125 MB` **FAIL**；Run 2: `0.0 MB` PASS；Run 3: `0.0 MB` PASS） | 严格口径下因 Run 1 未满足 `<= 1.0 MB`，整体显存验证判为 **FAIL** |
| **5. 生产训练代码验证** | `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` 端到端回归与 Smoke | **未执行** | 受保护边界禁止，尚未修改或运行生产训练代码 |
| **6. 未执行项目** | `F0`–`F6` 生产代码实现、36 组正式 Phase 2.3 GPU 实验、论文与历史结果更新 | **未执行** | 严格保持 0 次正式 GPU 实验，等待独立审核 |

---

## 2. Task 1：真 CUDA QR / SVD 正交性校准（随机矩阵 vs 真实算法输入严格分离）

严格保持原暂定阈值（`QR_FP64: 1e-11`, `QR_FP32: 1e-5`, `SVD_FP32: 1e-5`），未做任何放宽。

### 2.1 Task 1A：随机高斯矩阵校准（`d_in ∈ {64, 1536, 8960}`, `k_cols ∈ {1, 4, 8, 16, 20, 32, 64}`, 63 组 × 10 seeds）

| 方法 | 总组数 | PASS | FAIL | 最大 `frob_max` | 最大 `max_abs_max` | 失败边界 |
|---|---:|---:|---:|---:|---:|---|
| `QR_FP64` | 21 | **21** | 0 | `8.227e-15` | `1.332e-15` | 无失败 |
| `QR_FP32` | 21 | **21** | 0 | `4.348e-06` | `5.960e-07` | 无失败 |
| `SVD_FP32` | 21 | 9 | **12** | `6.590e-05` | `2.754e-05` | `k ∈ {1, 4, 8}` 全 PASS；**`k >= 16` 全部 12 组 FAIL** |

**`SVD_FP32` 随机高斯 12 组 FAIL 明细**（完整 63 组含逐 seed 误差与奇异值谱见 `cuda_qr_svd_random_calibration_results.csv`）：

| `d_in` | `k_cols` | `actual_basis_dim_mean` | `cond_mean` | `frob_p95` | `frob_max` | `max_abs_max` | 判定 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 64 | 16 | 14.0 | `2.67e+00` | `1.035e-05` | `1.085e-05` | `6.557e-06` | **FAIL** |
| 64 | 20 | 17.0 | `3.16e+00` | `1.325e-05` | `1.447e-05` | `5.126e-06` | **FAIL** |
| 64 | 32 | 25.0 | `5.02e+00` | `2.646e-05` | `2.673e-05` | `1.657e-05` | **FAIL** |
| 64 | 64 | 39.3 | `1.99e+03` | `6.442e-05` | `6.590e-05` | `2.754e-05` | **FAIL** |
| 1536 | 16 | 16.0 | `1.20e+00` | `1.125e-05` | `1.162e-05` | `5.543e-06` | **FAIL** |
| 1536 | 20 | 19.0 | `1.23e+00` | `1.305e-05` | `1.319e-05` | `6.855e-06` | **FAIL** |
| 1536 | 32 | 30.0 | `1.30e+00` | `2.144e-05` | `2.152e-05` | `1.073e-05` | **FAIL** |
| 1536 | 64 | 60.0 | `1.49e+00` | `5.956e-05` | `6.139e-05` | `2.432e-05` | **FAIL** |
| 8960 | 16 | 16.0 | `1.08e+00` | `1.356e-05` | `1.552e-05` | `9.120e-06` | **FAIL** |
| 8960 | 20 | 19.0 | `1.09e+00` | `1.444e-05` | `1.568e-05` | `7.570e-06` | **FAIL** |
| 8960 | 32 | 31.0 | `1.12e+00` | `2.418e-05` | `2.558e-05` | `9.537e-06` | **FAIL** |
| 8960 | 64 | 61.0 | `1.17e+00` | `5.574e-05` | `5.593e-05` | `1.895e-05` | **FAIL** |

### 2.2 Task 1B：真实 `SubspaceBank` LoRA-A 输入校准（`Qwen2.5-1.5B-Instruct` 层 `{8, 12, 16, 20}` × `{q_proj, v_proj, up_proj, down_proj}`）

样本分为两阶段：`T1_init_A`（`k=16`，T1 训练后 LoRA-A 转置）与 `T2_concat_hist_A`（`k=32`，真实拼接 `[U_hist_T1, A_T2^T]`）。完整明细见 `cuda_qr_svd_real_lora_calibration_results.csv`。

| 方法 | 阶段 | 投影层 | `d_in` | `k_cols` | `actual_basis_dim` | `cond_mean` | `frob_p95` | `frob_max` | `max_abs_max` | 判定 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `QR_FP64` | `T1_init_A` | `q/v/up/down` (4组) | 1536 / 8960 | 16 | 16.0 | `1.07 ~ 1.20` | `<= 2.160e-15` | `2.208e-15` | `1.332e-15` | **4/4 PASS** |
| `QR_FP64` | `T2_concat_hist_A` | `q/v/up/down` (4组) | 1536 / 8960 | 32 | 16.0 | **`3.87e+2 ~ 1.66e+3`** | `<= 2.110e-15` | `2.123e-15` | `1.332e-15` | **4/4 PASS** |
| `QR_FP32` | `T1_init_A` | `q/v/up/down` (4组) | 1536 / 8960 | 16 | 16.0 | `1.07 ~ 1.20` | `<= 8.270e-07` | `8.370e-07` | `3.576e-07` | **4/4 PASS** |
| `QR_FP32` | `T2_concat_hist_A` | `q/v/up/down` (4组) | 1536 / 8960 | 32 | 16.0 | **`3.87e+2 ~ 1.66e+3`** | `<= 1.259e-06` | `1.311e-06` | `5.960e-07` | **4/4 PASS** |
| `SVD_FP32` | `T1_init_A` | `down_proj` | 8960 | 16 | 16.0 | `1.07e+00` | `1.022e-05` | `1.030e-05` | `4.947e-06` | **FAIL** |
| `SVD_FP32` | `T1_init_A` | `q_proj` | 1536 | 16 | 16.0 | `1.20e+00` | `1.094e-05` | `1.108e-05` | `5.841e-06` | **FAIL** |
| `SVD_FP32` | `T1_init_A` | `up_proj` | 1536 | 16 | 16.0 | `1.20e+00` | `1.005e-05` | `1.009e-05` | `6.497e-06` | **FAIL** |
| `SVD_FP32` | `T1_init_A` | `v_proj` | 1536 | 16 | 16.0 | `1.18e+00` | `1.119e-05` | `1.121e-05` | `5.841e-06` | **FAIL** |
| `SVD_FP32` | `T2_concat_hist_A` | `down_proj` | 8960 | 32 | 16.0 | `3.87e+02` | `3.188e-05` | `3.227e-05` | `1.478e-05` | **FAIL** |
| `SVD_FP32` | `T2_concat_hist_A` | `q_proj` | 1536 | 32 | 16.0 | `1.66e+03` | `3.342e-05` | `3.428e-05` | `1.609e-05` | **FAIL** |
| `SVD_FP32` | `T2_concat_hist_A` | `up_proj` | 1536 | 32 | 16.0 | `1.16e+03` | `3.487e-05` | `3.618e-05` | `1.806e-05` | **FAIL** |
| `SVD_FP32` | `T2_concat_hist_A` | `v_proj` | 1536 | 32 | 16.0 | `6.73e+02` | `3.485e-05` | `3.498e-05` | `1.782e-05` | **FAIL** |

**核心发现**：真实 `T2_concat_hist_A`（`k=32`）因 `A_T2` 与 `U_hist_T1` 高度相关，条件数高达 **`387 ~ 1660`**（远高于同尺寸随机高斯的 `1.12 ~ 1.30`），导致 `SVD_FP32` 正交误差进一步恶化至 `3.618e-05`（**8/8 全部 FAIL**，比随机高斯 `k=32` 高约 50%）；而 `QR_FP64`（`<= 2.21e-15`）与 `QR_FP32`（`<= 1.31e-06`）在高条件数真实输入上均 **8/8 PASS**。

---

## 3. Task 2：独立 NumPy FP64 参考实现 vs PyTorch 全流程回归

- **验证层级**：独立参考实现（合成 4 层 LoRA CPU 模型，`d=32, r=4`，2 步，完整独立手写前向、解析反向、B-anchor、AGSO 冲突掩码与投影、全局 L2 梯度裁剪、AdamW 解耦权重衰减与一二阶矩）；**明确与同实现 `diag_off/diag_on` 对照分离**，且不替代生产 `train_loop4.py` 回归。
- **总体判定**：**PASS**（独立参考实现 **14/14 PASS**；同实现诊断不变性 **5/5 PASS**）。

| 独立参考对照项（PyTorch FP32 vs NumPy FP64） | `abs_diff` / `frob_diff` | `max_abs_diff` | `rel_diff` | 判定 |
|---|---:|---:|---:|---|
| `b_reg_step1` (`24.797466` vs `24.797468`) | `1.410e-06` | — | `5.687e-08` | **PASS** |
| `g_pre_step1` | `8.121e-06` | `3.021e-06` | `2.209e-07` | **PASS** |
| `conflict_mask_step1` (`rate = 0.1667`) | `exact_match = True` | — | — | **PASS** |
| `g_post_step1` | `8.010e-06` | `3.177e-06` | `2.210e-07` | **PASS** |
| `g_clip_step1` | `9.197e-08` | `2.860e-08` | `2.068e-07` | **PASS** |
| `b_reg_step2` (`24.375250` vs `24.375250`) | `5.764e-07` | — | `2.365e-08` | **PASS** |
| `g_pre_step2` | `4.170e-06` | `1.054e-06` | `1.903e-07` | **PASS** |
| `conflict_mask_step2` (`rate = 0.3125`) | `exact_match = True` | — | — | **PASS** |
| `g_post_step2` | `4.134e-06` | `1.092e-06` | `2.078e-07` | **PASS** |
| `g_clip_step2` | `7.385e-08` | `2.128e-08` | `1.935e-07` | **PASS** |
| `params_after_2steps` | `1.611e-07` | `7.937e-08` | `7.190e-08` | **PASS** |
| `adam_exp_avg` | `1.214e-08` | `5.012e-09` | `2.286e-07` | **PASS** |
| `adam_exp_avg_sq` | `2.334e-11` | `9.671e-12` | `3.182e-07` | **PASS** |
| `adam_step_counter` (`expected = 2`) | `all_exact_equal = True` | — | — | **PASS** |

---

## 4. Task 3：修复 Smoke 学习率调度缺陷后的训练逻辑实测

- **修复内容**：每任务采样 32 条样本（`batch_size=4, grad_accum=4` -> **每任务 2 次有效 `optimizer.step()`**），`get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=2)`，使两步学习率分别为 `[0.0002, 0.0001]`（均严格 `> 0`）。
- **验证层级**：代理模型 Smoke（`Qwen2.5-1.5B-Instruct`，`T1 Finance -> T2 ARC`），**非生产 `train_loop4.py` 端到端验证**。
- **训练逻辑自动判定**：**3/3 runs 全部 PASS**。

| 指标 | Run 1 | Run 2 | Run 3 | 断言结果 |
|---|---:|---:|---:|---|
| T1 / T2 `optimizer_steps` | `2` / `2` | `2` / `2` | `2` / `2` | **PASS** (`>= 2`) |
| T1 / T2 `lr_per_step` | `[2e-4, 1e-4]` | `[2e-4, 1e-4]` | `[2e-4, 1e-4]` | **PASS** (全 `> 0`) |
| T1 Loss（Step 1 -> Step 2） | `13.917 -> 11.320` | `13.917 -> 11.330` | `13.917 -> 11.304` | 正常下降 |
| T2 Loss（Step 1 -> Step 2） | `14.137 -> 11.337` | `14.193 -> 11.886` | `14.172 -> 11.806` | 正常下降 |
| `lora_A_total_delta_frob` | **`7.033291`** | **`7.003783`** | **`7.040627`** | **PASS** (`> 0`) |
| `lora_B_total_delta_frob` | **`8.363753`** | **`8.337157`** | **`8.357189`** | **PASS** (`> 0`) |
| T2 `b_reg_mean`（后 4 micro-batch） | **`0.109904`** (`0.219807`) | **`0.109913`** (`0.219825`) | **`0.109908`** (`0.219816`) | **PASS** (`> 0`) |
| T2 `t_proj_ms_total`（112 次调用） | `129.346 ms` | `101.512 ms` | `98.367 ms` | **PASS** |
| `-100` pad 掩码校验 | `True` / `True` | `True` / `True` | `True` / `True` | **PASS** |
| T2 `min_update_cos` | `-0.102190` | `-0.112487` | `-0.093571` | 如实记录 |
| T2 `r_removed` / `grad_proj_frob_diff` / `avg_gate_ratio` | `[0.0, 0.0]` / `0.0` | `[0.0, 0.0]` / `0.0` | `[0.0, 0.0]` / `0.0` | 见下方说明 |

**如实说明**：在真实的非零梯度与非零权重更新下，T2 全部 56 个中层模块测得的最小更新余弦 `min_update_cos` 为 `-0.0936 ~ -0.1125`，均大于门控阈值 `tau = -0.15`，因此在这 2 步 `Finance -> ARC` 代理 Smoke 中没有样本行自然触发冲突截断（`avg_gate_ratio = 0.0`）。这证实了 `update_cos` 计算路径已真实工作，同时也如实表明：真实 LLM 上的非零冲突截断分支尚未在 2 步 Smoke 中自然触发（非零冲突截断数学正确性已在 Task 2 独立 NumPy 参考中以 `conflict_rate = 0.1667 / 0.3125` 验证）。

---

## 5. Task 4：逐变量显存释放隔离实验与 3 次独立 Smoke（严格 `1.0 MB` 阈值）

### 5.1 Run 1 逐变量删除显存对照表（从 T2 结束 `3134.3770 MB` / `reserved 6028.0 MB` 起）

| 删除步骤 | 释放前 `alloc (MB)` | 释放后 `alloc (MB)` | `Δalloc (MB)` | `reserved (MB)` | 定位结论 |
|---|---:|---:|---:|---:|---|
| `del_model` | `3134.3770` | `3134.3770` | `0.0000` | `6028.0` | 仍被 `base_model`/`out_obj` 持有 |
| **`del_base_model`** | `3134.3770` | `189.1025` | **`-2945.2745`** | `6028.0` | 释放基座模型主体 |
| `del_optimizer` | `189.1025` | `189.1025` | `0.0000` | `6028.0` | 仍被 `scheduler.optimizer` 持有 |
| **`del_scheduler`** | `189.1025` | `100.7275` | **`-88.3750`** | `6028.0` | 解除对 `optimizer` 的引用后释放优化器状态 |
| `del_trainable` | `100.7275` | `100.7275` | `0.0000` | `6028.0` | 仍被 `out_obj`/`loss`/`b_reg` 计算图持有 |
| `del_loop_var_p` | `100.7275` | `100.7246` | `-0.0029` | `6028.0` | 微量参数引用 |
| `del_inp` / `del_attn` / `del_lbl_t` | `100.7246` | `100.7217` | `-0.0029` | `6028.0` | batch 输入张量合计 `-0.0029 MB` |
| **`del_out_obj`** | `100.7217` | `63.6274` | **`-37.0943`** | `6028.0` | **核心残留源 #1**：前向输出/logits |
| **`del_loss`** | `63.6274` | `40.4395` | **`-23.1879`** | `6028.0` | **核心残留源 #2**：计算图与中间激活 |
| **`del_b_reg`** | `40.4395` | `19.4390` | **`-21.0005`** | `6028.0` | **核心残留源 #3**：`lora_B` 正则计算图 |
| **`del_proj_temps`** | `19.4390` | `17.2500` | **`-2.1890`** | `6028.0` | **残留源 #4**：`g_pre/g_post/u_h/c/rn/diff_g` |
| `del_bank_and_prev_b` | `17.2500` | `17.2500` | `0.0000` | `6028.0` | 均已驻留 CPU，无 CUDA 占用 |
| `inner_gc_collect` | `17.2500` | `17.2500` | `0.0000` | `6028.0` | 无环引用残留 |
| `inner_empty_cache` | `17.2500` | `17.2500` | `0.0000` | **`42.0`** (`-5986.0`) | 归还缓存池至 `42.0 MB` |
| `after_function_return_and_outer_cleanup` | `17.2500` | `17.2500` | `0.0000` | `42.0` | 退出作用域后无额外释放 |

### 5.2 三次独立 `T1 -> T2` Smoke 显存汇总（严格阈值 `<= 1.0 MB`）

| Run | `alloc_baseline_mb` | `allocated_after_mb` | `reserved_after_mb` | `leak_delta_mb` | 阈值 (`1.0 MB`) 判定 | 综合判定（训练+显存） |
|---:|---:|---:|---:|---:|---|---|
| **Run 1** | `8.1250` | `17.2500` | `42.0` | **`+9.1250`** | **FAIL** (`> 1.0`) | **FAIL** |
| **Run 2** | `17.2500` | `17.2500` | `42.0` | **`0.0000`** | **PASS** (`<= 1.0`) | **PASS** |
| **Run 3** | `17.2500` | `17.2500` | `42.0` | **`0.0000`** | **PASS** (`<= 1.0`) | **PASS** |
| **整体显存验证** | — | — | — | — | **FAIL**（未达到 3/3 全部满足） | **FAIL** |

**根因结论**：
- 所有用户态 CUDA 张量残留已被逐一查清并彻底释放（`out_obj: -37.09 MB`, `loss: -23.19 MB`, `b_reg: -21.00 MB`, `proj_temps: -2.19 MB`）。
- Run 2 与 Run 3 连续两次从 `17.25 MB -> 17.25 MB`（**`0.0000 MB` 精确零增量**），证实不存在跨 run 累积显存泄漏；Run 1 的 `+9.125 MB`（`8.125 MB -> 17.25 MB`）为进程首次运行 `Qwen2.5-1.5B` 时的 CUDA 运行时/算子一次性常驻分配。按“全部 3 次运行均须 `<= 1.0 MB`”的严格口径，本项仍如实记为 **FAIL**。

---

## 6. 未解决问题与是否具备进入生产代码修改阶段的条件

### 6.1 未解决问题清单
1. **`SVD_FP32` 正交误差持续 FAIL（严格 `1e-5` 口径）**：随机高斯 `k >= 16`（12/21 FAIL，最高 `6.590e-05`）与真实 `SubspaceBank` LoRA-A（8/8 FAIL，最高 `3.618e-05`）均超过 `1e-5`。需在 `F0` 设计中明确采用 `FP64 QR`（已实测 8/8 PASS，`<= 2.21e-15`）或 `FP32 QR`（已实测 8/8 PASS，`<= 1.31e-06`），不得在 `F0` 中依赖 `SVD_FP32` 直接保证 `1e-5` 正交性。
2. **显存验证按严格口径仍为 FAIL**：Run 1 冷启动一次性增量 `+9.125 MB > 1.0 MB`（尽管 Run 2 与 Run 3 连续两次均为 `0.0000 MB`）。需独立审核裁决是否认可稳态零泄漏结论，或要求先用单次前向预热 CUDA 上下文后再测基线。
3. **真实 LLM 非零冲突门控分支未在 2 步 Smoke 中自然触发**：T2 `min_update_cos ∈ [-0.1125, -0.0936] > -0.15`，故 `avg_gate_ratio = 0.0`（冲突截断分支目前仅在合成模型 Task 2 中被触发验证）。
4. **生产代码 `train_loop4.py` 尚未验证**：受保护边界限制，尚未对生产代码执行任何修改或端到端回归。

### 6.2 是否具备进入生产代码修改阶段（`F0`–`F6`）的条件
- **结论：当前暂不自动进入 `F0`–`F6`，需等待独立审核裁决。**
- 尽管训练逻辑（Task 3）、独立 NumPy FP64 参考（Task 2）、逐变量显存定位与稳态零泄漏（Run 2/3 = `0.0000 MB`）以及 `QR_FP64` / `QR_FP32` 在真实 LoRA-A 上的高精度正交性均已取得完整实测证据，但由于仍有 **2 项硬性自动判定 FAIL**（`SVD_FP32` 与 Run 1 显存 `+9.125 MB`），严格遵循预冻结纪律，本阶段提交后立即暂停，等待独立审核决定：
  1. 是否批准在 `F0` 中锁定 `QR_FP64`（彻底规避 `SVD_FP32` 的 `3.6e-5` 漂移）；
  2. 是否认可 Run 2/3 连续 `0.0000 MB` 稳态零泄漏作为进入 `F0`–`F6` 的显存准入依据。

---

## 7. 交付文件清单

1. `temp_review_phase2/PHASE_2_3_3_EXECUTION_REPORT.md`（本报告）
2. `temp_review_phase2/backup_phase232_before_233/`（Phase 2.3.2 完整备份）
3. `temp_review_phase2/kaggle_phase233_t4/verify_phase233_t4.py`（Phase 2.3.3 T4 验证脚本）
4. `temp_review_phase2/kaggle_phase233_t4/kernel-metadata.json`（Kaggle 内核配置）
5. `temp_review_phase2/kaggle_phase233_t4/output/cuda_qr_svd_random_calibration_results.csv`（63 组 × 10 seeds 随机高斯校准）
6. `temp_review_phase2/kaggle_phase233_t4/output/cuda_qr_svd_real_lora_calibration_results.csv`（24 组真实 LoRA-A 历史矩阵校准）
7. `temp_review_phase2/kaggle_phase233_t4/output/agso_adamw_independent_ref_results.json`（独立 NumPy FP64 参考回归结果）
8. `temp_review_phase2/kaggle_phase233_t4/output/t4_smoke_three_runs_results.json`（3 次独立 Smoke + 逐变量显存隔离结果）
9. `temp_review_phase2/kaggle_phase233_t4/output/agso-lora-phase233-prefreeze-verify.log`（完整 Kaggle 执行日志）
