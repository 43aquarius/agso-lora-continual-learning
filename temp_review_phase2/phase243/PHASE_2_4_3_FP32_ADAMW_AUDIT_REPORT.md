# Phase 2.4.3 独立审计报告：FP32 实际提交约束验证与 AdamW 状态一致性研究

**阶段**：Phase 2.4.3（FP32 Commit-Side Constraint Verification & AdamW State Consistency Audit）  
**分支 / 父提交**：`review/phase-2-2-temp`（Parent SHA：`dd9b27b4f6ee051bb564eac7d8d3a44700297d6b`，基于 Phase 2.4.2）  
**Kaggle CPU 凭证**：[`merivirrat/agso-lora-phase243-fp32-adamw`](https://www.kaggle.com/code/merivirrat/agso-lora-phase243-fp32-adamw)（Version 3，`enable_gpu: false`，耗时 `120.19s`，`GPU runs = 0`，未下载任何外部模型权重）  
**运行时环境**：Python `3.13.18` / NumPy `2.1.3` / SciPy `1.16.3` / PyTorch `2.11.0+cpu` / Transformers `5.20.2` / PEFT `0.21.2`（`eps_fp64 = 2.2204e-16`，`eps_fp32 = 1.1921e-07`，IEEE-754 binary32 最近偶数舍入单位 `u_fp32 = 2^-24 = 5.9605e-08`）  
**最终验收结论**：**`HOLD`**（**门禁 A 未通过**——未修改的 Phase 2.4.2 原始 M5 求解器在严格不变的 `tol_rel` 下，FP64→FP32 转换后 `53.85%` 的激活样本发生 `FAIL_POSTCAST`；门禁 B–H 均独立通过；同时已验证无须放宽容差的内点安全裕度候选方案 `interior_margin2` 与联合动量投影 `S3c_PROJ_M_AB_EUCLID`，待独立审核裁定）

## 1. 核心发现摘要

1. **原始 Phase 2.4.2 M5 存在系统性 FP64→FP32 边界舍入违约（触发 `HOLD`）**：原始 M5 将有效权重变化精确投影至约束超平面边界 $\langle \Delta W_{\text{fp64}}, H_s \rangle \approx 0$（残差约 $10^{-20}$）。将 `A_final` 转换为 `float32` 写入 PEFT 参数并回读后，IEEE-754 binary32 舍入误差 $\delta A = \text{fp32}(A_{\text{final}}) - A_{\text{final}}$ 引入零均值扰动 $\langle B_{\text{new}} \delta A, H_s \rangle$，其归一化幅度为 $10^{-8} \sim 10^{-3}$，比严格未放宽的 FP64 容差 `tol_rel`（约 $4\times 10^{-12} \sim 10^{-9}$）高 **3～8 个数量级**。因此在 **Task A 全部 7 类场景中 `112/208`（`53.85%`）触发 `FAIL_POSTCAST`**，在 **Task C 连续多步训练中 `1,377/2,614`（`52.68%`）触发 `FAIL_POSTCAST`**。所有违约样本均被严格拦截并逐位回滚（0 条违约参数残留）。
2. **严格因子化内点安全裕度可在不放宽 `tol_rel` 下消除 `FAIL_POSTCAST`（对照诊断）**：利用确定性 IEEE-754 上界 $|\langle B_{\text{new}} \delta A, H_s \rangle| \le u_{32} \langle |A_{\text{final}}|, |G_s| \rangle$（其中 $G_s = (B_{\text{new}}^T \tilde{B}_s)\tilde{A}_s \in \mathbb{R}^{r \times d_{\text{in}}}$ 完全因子化、零稠密矩阵），将 FP64 对偶 QP 右端项收紧为 $\langle \Delta W_{\text{fp64}}, H_s \rangle \ge +\gamma \mu_s$（$\gamma = 2.0$），同时**保持提交侧 `tol_rel` 完全不变**。实测该上界从未被突破（最大比值 `0.07225 <= 1.0`），Task A **`215/215`（`100%`）** 与 Task C **`2,825/2,825`（`100%`）** 激活样本全部通过 `FP32_COMMIT_PASS`（`0` 次 `FAIL_POSTCAST`）。需诚实说明的代价：在极端大 $\|A\|/\|\Delta W\|$（如 `scaleA=1000x`）或极端病态 `cond(B)=1e7` 场景下，确定性 $\ell_1$ 上界偏保守，会导致过度向可行域内部推进（`c_actual_norm` 最高达 `0.235`）。
3. **下一步反弹（Rebound）的 98.9% 源自 `lora_B` 更新 `dB @ A`，而非 `lora_A` 动量**：对 `interior_margin2` 下 `S1_KEEP_ORIGINAL` 的 430 次 M5 激活后继步做精确五项一阶分解发现：`mean_c_total = -1.51e-6`，其中 `lora_A` 动量仅占 `-1.42e-8`（**`0.9%`**），`lora_A` 新梯度 `-2.16e-9`（**`0.1%`**），`lora_A` 权重衰减 `-2.45e-10`（**`0.02%`**），而 **`lora_B` 更新 `<dB @ A_prev, H_s>` 高达 `-1.49e-6`（`98.9%`）**。物理根因在于 LoRA 早期 $\|A\|_F \approx 2.3 \gg \|B\|_F \approx 0.015$（约 **150 倍**），AdamW 对 `A`、`B` 施加同量级步长 `~lr`，导致 $\|dB \cdot A\|_F \gg \|B \cdot dA\|_F$。
4. **仅处理 `lora_A` 优化器状态几乎不降低反弹率，联合因子化一阶动量投影 `S3c_PROJ_M_AB_EUCLID` 将反弹率减半且无步长尖峰**：仅重置或投影 `lora_A`（`S2a/S2b/S3a/S3b`）时，反弹率仍高达 `93.2%–93.7%`；粗暴全量重置 `A+B`（`S2c`）虽将反弹率降至 `78.5%`，但重置 `step=0` 引发 sign-SGD 偏置校正尖峰（`mean_dW` 暴涨 **`+77.5%`**）。而联合投影 `m_A` 与 `m_B`（`S3c`，`exp_avg_sq` 严格不改）将 **M5 激活次数从 `451` 降至 `231`（`-48.8%`）**，**反弹率从 `93.72%` 降至 `45.95%`**，下一步平均约束从 **`-8.95e-2` 翻正至 `+2.88e-3`**，无步长尖峰，且因大幅减少 M5 求解触发，**总 CPU 开销反而低于 `S1`（`57.44` vs `59.99 ms/step`）**。
5. **严禁对 `exp_avg_sq` 套用线性投影**：理论与实证共同证明线性投影会破坏二阶矩非负性并在 $\sqrt{v_t}$ 中产生 `NaN`（真实 PEFT 2 步 `exp_avg_sq` 产生 **`275/2048` 负元素与 `275` 个 `NaN`**，异质尺度合成张量产生 **`384/1024` 负元素与 `384` 个 `NaN`**）。

## 2. 任务 A：FP32 实际提交后的约束验证（7 类场景 × 2 种求解模式）

所有测试均使用真实 `Qwen2ForCausalLM` + `peft.get_peft_model`（`r=16, lora_alpha=32, lora_dropout=0.05, q/v/up/down_proj`，FP32 LoRA，`AdamW(weight_decay=0.01)`，`GRAD_ACCUM=4`，`clip_grad_norm=1.0`），并严格执行 9 步提交流程：保存 `A,B` 与 `AdamW` 快照 → FP64 M5 求解 → 转换 FP32 写入模型 → 从模型**实际回读** `A_actual, B_actual` → 转 FP64 重算 `DeltaW_actual = B_actual @ A_actual - B_old @ A_old`（并交叉验证稠密与因子化回读一致）→ 使用**与 Phase 2.4.2 完全一致、未放宽的 `_postcheck_diag`** 判定。完整 534 行明细见 `output/fp32_commit_verification.csv`。

### 2.1 分场景通过率与 `FAIL_POSTCAST` 对比

| 测试场景 | 样本总数 | 原始 M5 (`margin=0`) 激活 / 通过 / `FAIL_POSTCAST` / FP64失败 | 原始 M5 实际约束区间 `c_actual_norm` | 内点裕度 M5 (`margin=2`) 激活 / 通过 / `FAIL_POSTCAST` | 内点裕度 M5 实际约束区间 `c_actual_norm` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1_single_anchor_real_peft` | 96 | 59 / 28 / **31** / 0 | `[-7.099e-08, +1.831e-07]` | 67 / 67 / **0** | `[+2.544e-07, +9.266e-06]` |
| `2_dual_anchor_real_peft` | 96 | 83 / 39 / **44** / 0 | `[-1.160e-07, +3.023e-08]` | 81 / 81 / **0** | `[+2.220e-07, +1.269e-05]` |
| `3_near_tol_boundary` | 10 | 8 / 0 / **8** / 0 | `[-4.247e-10, -4.398e-12]` | 8 / 8 / **0** | `[+4.649e-08, +5.024e-08]` |
| `4_small_update_1e-6` | 16 | 13 / 7 / **6** / 0 | `[-1.083e-06, +8.333e-07]` | 13 / 13 / **0** | `[+3.826e-05, +4.891e-05]` |
| `5_large_update_1e-2` | 16 | 13 / 9 / **4** / 0 | `[-1.029e-09, +6.846e-10]` | 13 / 13 / **0** | `[+2.631e-08, +6.809e-08]` |
| `6_high_cond_B` (`1e2..1e7`) | 18 | 17 / 4 / **13** / 1* | `[-4.925e-03, +1.556e-04]` | 18 / 18 / **0** | `[+1.217e-05, +2.351e-01]` |
| `7_severe_fp32_rounding` (`10..1000x`) | 15 | 15 / 9 / **6** / 0 | `[-2.478e-04, +4.029e-04]` | 15 / 15 / **0** | `[+8.135e-04, +8.897e-02]` |
| **合计（全部 7 类场景）** | **267** | **208 / 96 / 112 (`53.85%`) / 1** | **通过率 `46.15%`** | **215 / 215 / 0 (`0.00%`)** | **通过率 `100.00%`** |

*\*唯一 FP64 阶段失败样本为 `6_high_cond_B` 的 `cond=1e+07_r1`（实际 `cond_B = 1.005e+07`），触发 `FAIL_POSTCHECK`（`FP64_POSTCHECK_CONSTRAINT_VIOLATED`）并被正确逐位回滚。全部 112 次 `FAIL_POSTCAST` + 1 次 FP64 失败的 `rollback_param_bit_exact` 与 `rollback_opt_bit_exact` 均为 `True`。*

### 2.2 FP64 求解与 FP32 实际提交的差异分布（激活样本）

| 分布指标 | `raw_m5` `c_norm_diff` ($n=208$) | `raw_m5` `c_actual_norm` ($n=208$) | `interior_margin_m5` `c_norm_diff` ($n=215$) | `interior_margin_m5` `c_actual_norm` ($n=215$) |
| :--- | :---: | :---: | :---: | :---: |
| `min` | `-4.925e-03` | `-4.925e-03` | `-9.953e-03` | **`+2.631e-08`** |
| `p05` | `-6.581e-06` | `-6.581e-06` | `-1.363e-05` | `+4.767e-08` |
| `p25` | `-6.454e-09` | `-5.331e-09` | `-6.729e-09` | `+3.512e-07` |
| `median` | `-9.579e-10` | `-1.024e-10` | `-3.572e-10` | `+8.509e-07` |
| `p75` | `+3.216e-09` | `+4.867e-09` | `+3.998e-09` | `+8.135e-06` |
| `p95` | `+2.033e-06` | `+2.033e-06` | `+7.412e-07` | `+2.507e-02` |
| `max` | `+4.029e-04` | `+4.029e-04` | `+6.899e-04` | `+2.351e-01` |
| 负值个数 (`< 0`) | 122 / 208 | 113 / 208（112 超出 `-tol_rel`） | 116 / 215 | **0 / 215** |
| 确定性上界最大比值 | `0.06970`（从未超 1.0） | — | `0.07225`（从未超 1.0） | — |

说明：在真实 PEFT 正常训练步（场景 1–2）中，`interior_margin_m5` 的 `c_actual_norm` 仅处于 `+2.22e-7 ~ +1.27e-5`（相对步长扰动不足 $10^{-5}$），而稠密与因子化回读误差 $\le 4.10 \times 10^{-14}$。

## 3. 任务 B：AdamW 状态与 M5 修正一致性数学分析

### 3.1 为什么不能对 `exp_avg_sq`（二阶矩）套用线性投影

AdamW 的二阶矩 $v_t = \beta_2 v_{t-1} + (1 - \beta_2)(g_t \odot g_t)$ 维护的是梯度**非负未中心化二阶矩矩阵的对角线** $\mathbb{E}[g_{ij}^2] \ge 0$。若对 $v_t$ 套用一阶动量的线性正交投影 $v_{\text{proj}} = v_t - \langle v_t, \hat{u} \rangle \hat{u}$：

1. **破坏正定/非负锥不变性**：解析 2D 反例 $v = [1, 0]^T, \hat{u} = [1/\sqrt{2}, 1/\sqrt{2}]^T \Rightarrow v_{\text{proj}} = [0.5, -0.5]^T$，直接产生负元素，导致 $\sqrt{v_t}$ 为 `NaN`。
2. **缺少未观测的交叉协方差**：投影梯度 $P g = (I - \hat{u}\hat{u}^T)g$ 的真实对角二阶矩为 $\text{diag}(P \Sigma P^T)_{ij} = \Sigma_{ij,ij} - 2 \hat{u}_{ij}(\Sigma \hat{u})_{ij} + \hat{u}_{ij}^2(\hat{u}^T \Sigma \hat{u})$，强依赖 AdamW 并未存储的 $O((r d_{\text{in}})^2)$ 非对角协方差 $\Sigma_{ij,kl}$。
3. **保留原始 `v_t` 的数学合理性**：在算子序下 $\text{Var}(Pg) \preceq \text{Var}(g)$，保持 `exp_avg_sq` 不变可严格保证：(a) $v_{ij} \ge 0$ 永不出现 `NaN`；(b) 分母保守偏大，绝不引入步长爆炸；(c) 零额外内存与计算。

实证反例结果（`per_module_diagnostics.json` → `exp_avg_sq_negative_proof`）：
- **真实 PEFT `Qwen2ForCausalLM` 第 2 步 `lora_A` 的 `exp_avg_sq`**（值域 `7.76e-21 ~ 1.02e-11`，注：第 1 步因 `lora_B` 零初始化 `grad(A)=0`）：线性投影产生 **`275 / 2048` 个负元素（最小值 `-4.674e-14`）与 `275` 个 `sqrt` `NaN`**。
- **异质尺度合成曲率（$10^{-12} \sim 10^{-2}$）**：产生 **`384 / 1024` 个负元素（最小值 `-1.990e-04`）与 `384` 个 `NaN`**。
- **相关梯度场景**：投影后真实二阶矩均值仅为原 `v_t` 的 `0.1163` 倍，印证保持 `v_t` 偏保守但安全。

### 3.2 对比的 7 种 AdamW 状态策略定义

- `S1_KEEP_ORIGINAL`：保持 Phase 2.4.2 现状，不修改任何 AdamW 状态。
- `S2a_RESET_A_FULL`：仅对激活且提交 M5 的模块清零 `lora_A` 的 `exp_avg`、`exp_avg_sq` 与 `step`；`lora_B` 不变。注：`scheduler.step()` 仍控制全局 LR，但 `state['step']=0` 会重置该参数的 AdamW 偏置校正 $(1-\beta_1^t), (1-\beta_2^t)$，使下一步退化为 sign-SGD。
- `S2b_RESET_A_MOM_ONLY`：仅清零 `lora_A` 的 `exp_avg`，保留 `exp_avg_sq` 与 `step`（避免 sign-SGD 尖峰，仅在下一步产生 1 步约 $(1-\beta_1)/(1-\beta_1^{t+1})$ 的动量衰减）。
- `S2c_RESET_AB_FULL`：同时清零 `lora_A` 与 `lora_B` 的 `exp_avg`、`exp_avg_sq` 与 `step`。
- `S3a_PROJ_M_EUCLID`：在欧氏度量下，用完全因子化对偶 QP 将 `lora_A` 的 `exp_avg` 投影至 $\{m : \langle m, G_s^A \rangle \le 0\}$（$G_s^A = (B^T \tilde{B}_s)\tilde{A}_s$）；`exp_avg_sq` 严格不改。
- `S3b_PROJ_M_PRECOND`：在 AdamW 预处理度量 $D = \text{diag}(1/(\sqrt{\hat{v}_A} + \varepsilon))$ 下，将 `lora_A` 的 `exp_avg` 投影至 $\{m : \langle D \odot m, G_s^A \rangle \le 0\}$；`exp_avg_sq` 严格不改。
- `S3c_PROJ_M_AB_EUCLID`（基于一阶反弹分解新增的联合策略）：同时将 `lora_A` 的 `exp_avg` 投影至 $\{m_A : \langle m_A, G_s^A \rangle \le 0\}$ 且将 `lora_B` 的 `exp_avg` 投影至 $\{m_B : \langle m_B, G_s^B \rangle \le 0\}$（$G_s^B = \tilde{B}_s(\tilde{A}_s A^T) \in \mathbb{R}^{d_{\text{out}} \times r}$，零稠密矩阵）；`A`、`B` 的 `exp_avg_sq` 均严格不改。

## 4. 任务 C：三任务连续多步反弹测试（每任务 20 个有效非零更新步）

所有 7 种策略 × 2 种求解模式（共 14 组运行）均从**逐位相同的 Task 1 结束状态**出发，使用**完全相同的随机种子、输入 batch、以及每步固定的 dropout RNG 种子**。Task 1/2/3 各执行 21 次 `opt.step()`（第 1 步 warmup `lr=0` + **20 个有效非零更新步**），每个新任务重建全新 `AdamW` 与余弦调度器。完整汇总见 `output/adamw_strategy_comparison.csv`，逐拍漂移见 `output/multistep_constraint_drift.csv`（588 行）。

### 4.1 策略公平对比表（主要结果：`interior_margin2` 与 `raw_margin0`）

| 模式 / 策略 | M5 激活 | FP32 提交通过 / `FAIL_POSTCAST` | 最长连触 / `≥5`步模块数 | 反弹命中/机会 | 反弹率 | 下一步平均约束 `mean_next_c` | 平均有效 `||dW||` | 最小累计漂移 `H1/H2` | T2 / T3 末步 Loss | 总开销 (`ms/step`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **raw / S1** | 407 | 187 / **220** | 5 / 3 | 168 / 179 | `93.85%` | `-9.27e-02` | `1.092e-03` | `+7.06e-10` | 5.5676 / 5.5694 | 56.05 |
| **raw / S2a** | 400 | 182 / **218** | 6 / 3 | 158 / 171 | `92.40%` | `-7.85e-02` | `1.073e-03` | `+5.99e-10` | 5.5675 / 5.5689 | 55.22 |
| **raw / S2b** | 407 | 187 / **220** | 9 / 4 | 167 / 176 | `94.89%` | `-8.69e-02` | `1.070e-03` | `+1.10e-09` | 5.5676 / 5.5690 | 56.55 |
| **raw / S2c** | 339 | 168 / **171** | 8 / 2 | 121 / 159 | `76.10%` | `-3.98e-02` | `1.473e-03` | `+9.05e-10` | 5.5678 / 5.5696 | 54.24 |
| **raw / S3a** | 404 | 202 / **202** | 8 / 5 | 176 / 190 | `92.63%` | `-8.06e-02` | `1.032e-03` | `+5.67e-10` | 5.5675 / 5.5697 | 58.16 |
| **raw / S3b** | 396 | 179 / **217** | 6 / 4 | 165 / 175 | `94.29%` | `-9.05e-02` | `1.099e-03` | `+1.26e-09` | 5.5671 / 5.5693 | 57.72 |
| **raw / S3c** | **261** | 132 / **129** | **4 / 0** | **60 / 126** | **`47.62%`** | **`+2.96e-03`** | `1.012e-03` | `+6.52e-10` | 5.5672 / 5.5689 | **53.68** |
| **m2 / S1** | 451 | 451 / **0** | 20 / 16 | 403 / 430 | `93.72%` | `-8.95e-02` | `1.038e-03` | `+5.56e-07` | 5.5662 / 5.5690 | 59.99 |
| **m2 / S2a** | 447 | 447 / **0** | 20 / 16 | 398 / 427 | `93.21%` | `-9.04e-02` | `1.040e-03` | `+5.45e-07` | 5.5661 / 5.5690 | 59.72 |
| **m2 / S2b** | 452 | 452 / **0** | 20 / 16 | 403 / 431 | `93.50%` | `-9.01e-02` | `1.037e-03` | `+5.46e-07` | 5.5662 / 5.5690 | 59.42 |
| **m2 / S2c** | 348 | 348 / **0** | 20 / 11 | 259 / 330 | `78.48%` | `-4.19e-02` | **`1.843e-03`** | `+5.70e-07` | 5.5668 / 5.5690 | 55.89 |
| **m2 / S3a** | 448 | 448 / **0** | 20 / 16 | 400 / 427 | `93.68%` | `-8.93e-02` | `1.038e-03` | `+5.32e-07` | 5.5662 / 5.5690 | 64.66 |
| **m2 / S3b** | 448 | 448 / **0** | 20 / 16 | 400 / 427 | `93.68%` | `-8.96e-02` | `1.038e-03` | `+5.51e-07` | 5.5662 / 5.5690 | 65.95 |
| **m2 / S3c** | **231** | **231 / 0** | **9 / 5** | **102 / 222** | **`45.95%`** | **`+2.88e-03`** | `9.857e-04` | `+5.72e-07` | 5.5662 / 5.5691 | **57.44** |

- **汇总回滚率**：`raw_margin0` 合计 `2,614` 次激活中 `1,237` 通过、**`1,377`（`52.68%`）`FAIL_POSTCAST` 回滚**；`interior_margin2` 合计 **`2,825 / 2,825`（`100.00%`）通过、`0` 回滚**。
- **有限性与非负性**：全部 14 组运行 `all_finite = True`，`min_exp_avg_sq_entry >= 0.0`（保留 `v_t` 的策略最小值为 `4.78e-24` 或 `7.21e-27`）。
- **长期累计历史漂移**：因每步实际提交均满足严格内积约束，且 Frobenius 内积具精确线性可加性，全部 14 组 × 16 模块 × 40 有效步的**真实最小**累计归一化内积 $\langle W_t - W_{\text{task\_start}}, H_s \rangle / (\|W_t - W_{\text{task\_start}}\|\|H_s\|)$ 均为**严格正值**（`raw_margin0` 最差 `+5.666e-10`，`interior_margin2` 最差 `+5.321e-07`），无长期漂移失控。
- **三任务锚点持久性**：Task 2 结束构建的精确宽 $2r$ 锚点 $H_2$ 最大宽度为 **`32`（$\le 2r$）**，与稠密参考最大相对误差 **`2.786e-16`**，在 Task 3 重建 `AdamW` 后完整保留。

### 4.2 下一步反弹精确五项分解（`interior_margin2`）

| 策略 | 样本数 $n$ | `mean_c_total` | `mean_c_A_mom`（负占比） | `mean_c_A_grad` | `mean_c_A_wd` | **`mean_c_B_update`（负占比）** | `mean_c_cross` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1_KEEP_ORIGINAL` | 430 | `-1.510e-06` | `-1.419e-08` (`66.5%`) | `-2.158e-09` | `-2.448e-10` | **`-1.494e-06` (`93.3%`)** | `+6.806e-10` |
| `S2b_RESET_A_MOM_ONLY` | 431 | `-1.501e-06` | `0.000e+00` (`0.0%`) | `-2.161e-09` | `-2.439e-10` | **`-1.499e-06` (`93.5%`)** | `+1.363e-10` |
| `S3a_PROJ_M_EUCLID` | 427 | `-1.498e-06` | `+1.159e-08` (`4.0%`) | `-2.167e-09` | `-2.461e-10` | **`-1.507e-06` (`93.7%`)** | `+1.131e-10` |
| `S3b_PROJ_M_PRECOND` | 427 | `-1.506e-06` | `+1.784e-09` (`29.5%`)* | `-2.168e-09` | `-2.460e-10` | **`-1.506e-06` (`93.7%`)** | `+3.640e-10` |
| `S2c_RESET_AB_FULL` | 330 | `-1.732e-06` | `0.000e+00` (`0.0%`) | `-1.454e-08` | `-2.708e-10` | `-1.718e-06` (`78.5%`) | `+1.245e-09` |
| **`S3c_PROJ_M_AB_EUCLID`** | **222** | **`+8.361e-08`** | **`+1.541e-08` (`5.0%`)** | `-4.256e-09` | `-2.752e-10` | **`+7.241e-08` (`47.7%`)** | `+3.221e-10` |

*\*注：`S3b` 在第 $t$ 步利用 $D_t$ 将 $\langle D_t \odot m_A, G_s^A \rangle$ 精确投影至 `0` 边界，第 $t+1$ 步 $v_{t+1}$ 微小更新与 FP32 舍入使约 `29.5%` 样本微幅过零（量级仅 $10^{-9}$，均值仍为正 `+1.78e-9`）。*

## 5. 任务 D：6 项故障注入与事务完整性审计

全部 6 项故障注入在真实 `Qwen2ForCausalLM` PEFT 模型 Task 2 Step 4（`lr = 7.775e-05 > 0`，已修复 PyTorch `LambdaLR.load_state_dict` 构造期将 `optimizer.lr` 覆写为 `0.0` 的测试夹具细节）上执行。完整 121 行逐模块清单见 `output/failure_injection_manifest.csv`。

| 场景编号 | 注入故障类型 | 目标模块 | 事务状态 | 回滚模块数 | 目标最终状态 | 24 模块逐位一致 | 梯度清理 | Step N+1 恢复 | 判定 |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `FI1` | FP64 求解失败（不可表征锚点） | `layers.2.mlp.up_proj` | `PARTIAL_COMMIT_CLEAN_ROLLBACK` | **1** | `FAIL_INFEASIBLE` | True | True | True | **PASS** |
| `FI2` | 真实 FP32 转换后检查失败 | `layers.2.mlp.up_proj` | `PARTIAL_COMMIT_CLEAN_ROLLBACK` | **1** | `FAIL_POSTCAST` | True | True | True | **PASS** |
| `FI3` | FP32 参数 `copy_` 写入后异常 | `layers.2.mlp.up_proj` | `PARTIAL_COMMIT_CLEAN_ROLLBACK` | **1** | `EXCEPTION_ROLLED_BACK` | True | True | True | **PASS** |
| `FI4` | AdamW 状态更新异常（含 `999.0` 毒化写入） | `layers.2.mlp.up_proj` | `PARTIAL_COMMIT_CLEAN_ROLLBACK` | **1** | `EXCEPTION_ROLLED_BACK` | True | True | True | **PASS** |
| `FI5` | 多模块循环中途异常（第 5 模块中止） | `layers.2.mlp.up_proj` | `CLEAN_STEP_ROLLBACK` | **16** | `STEP_ATOMIC_ROLLED_BACK` | True | True | True | **PASS** |
| `FI6` | 回滚期间发生 I/O 异常 | `layers.2.mlp.up_proj` | **`FATAL_CORRUPTED`** | — | **`FATAL_CORRUPTED`** | `healthy=False` | True | **锁定拒绝** | **PASS** |

- `FI1–FI4` 均严格满足 `len(rolled_back_ids) == 1`，故障模块 `A/B` 与 AdamW 状态（`step=3`）逐位回退（`FI4` 毒化值 `999.0` 完全清除），其余 15 个中间层与 8 个非中间层模块逐位正确提交（`step=4`）。
- `FI6` 明确锁存 `FATAL_CORRUPTED` 并记录 `corrupted_module_ids = ["base_model.model.model.layers.2.mlp.up_proj"]`，强制阻断后续 `begin_step()` 调用，绝不伪装成功。

## 6. 任务 E：计算成本与内存成本评估（实测 + Qwen2.5-1.5B 解析估算）

针对 `Qwen2.5-1.5B` 生产规模（28 层，`hidden=1536, intermediate=8960, kv_dim=256`，中间层 `layers.8..21` 共 **14 层 × 4 投影 = 56 个 LoRA 模块**，`r=16`，精确锚点宽度 `2r=32`，最坏 6-task 场景 **5 个历史锚点**）：

| 资源 / 计算项 | 因子化 M5 实算数值 | 对比说明 |
| :--- | :---: | :--- |
| 历史锚点内存（FP64，56 模块 × 5 锚点，宽 `2r=32`） | **`441.88 MB`** | 稠密 M5 需 **`16,170.00 MB`**（节省 **`36.6×`**，避免 T4 16GB OOM） |
| 单步全量事务快照内存（FP32，全 56 模块 `B,A,m,v`） | **`66.28 MB`** | 逐模块流式快照峰值仅 **`1.922 MB`** |
| FP32 提交侧因子化回读校验开销（全 56 模块 / 步） | **`4,448.06 MFLOPs`** | 小模型实测 `~18.5–20.2 ms/step`（CPU） |
| `S3a/S3b` 仅 `m_A` 因子化投影开销（全 56 模块 / 步） | **`1,853.36 MFLOPs`** | 小模型实测 `~5.3–6.3 ms/step`（CPU） |
| `S3c` 联合 `m_A + m_B` 因子化投影开销（全 56 模块 / 步） | **`3,706.72 MFLOPs`** | 小模型实测 `7.36 ms/step`，但因 M5 激活数减少 `48.8%`，总步耗时反降 **`2.55 ms/step`** |

## 7. 独立验收门禁逐项判定（A–H）

| 门禁 | 验收条件 | 独立判定 | 关键量化证据与说明 |
| :---: | :--- | :---: | :--- |
| **A** | FP64 与 FP32 实际提交约束一致性 | **FAIL** | **未修改的 Phase 2.4.2 原始 M5（`margin=0`）**在严格不变的 `tol_rel` 下，Task A **`112/208`（`53.85%`）**、Task C **`1,377/2,614`（`52.68%`）** 触发 `FAIL_POSTCAST`（最差 `-4.925e-03`）。*注：对照诊断 `interior_margin2`（不放宽 `tol_rel`）达到 `215/215` 与 `2,825/2,825` 全通过，但属候选设计变更，不得替代原始求解器判定。* |
| **B** | FP32 失败时完整回滚 | **PASS** | 全部 `112`（Task A）+ `1,377`（Task C）+ `FI2`（Task D）次 `FAIL_POSTCAST` 100% 逐位恢复 `A/B` 与 AdamW 状态，0 违约参数残留。 |
| **C** | AdamW 状态策略有明确数学依据 | **PASS** | 7 策略同种子/同数据/同 dropout 公平对比；因子化对偶 QP 一阶动量投影；解析+合成（`384/1024` 负）+真实 PEFT（`275/2048` 负）反证 `exp_avg_sq` 不可线性投影；精确五项反弹分解定位 `dB @ A` 占 `98.9%`。 |
| **D** | 连续训练中历史约束长期稳定 | **PASS** | 3 任务 × 20 有效步/任务；全部 14 组运行真实最小累计归一化漂移严格为正（`raw` `+5.666e-10`，`m2` `+5.321e-07`）；100% 有限且 `exp_avg_sq >= 0`。 |
| **E** | 多任务锚点持续有效 | **PASS** | 重建 `AdamW` 不丢失 `H1, H2`；最大宽度 `32 <= 2r`；与稠密参考最大误差 `2.786e-16 <= 1e-14`。 |
| **F** | 故障注入和事务完整性 | **PASS** | `FI1–FI6` 全部 **6/6 PASS**（单模块严格 `count=1`、全步原子回滚 `count=16`、毒化清除、Step N+1 恢复、`FI6` 显式 `FATAL_CORRUPTED` 锁存与后续阻断）。 |
| **G** | 计算成本与内存成本评估 | **PASS** | 完整 CPU `ms/step` 分项实测 + `Qwen2.5-1.5B` 56 模块内存/FLOPs 估算。 |
| **H** | 仓库保护边界合规 | **PASS** | `main` HEAD 保持 `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`；`train_loop4.py` Blob SHA `9462f2c5aeb8509f52223ebb381a3fecaab4bab5` / SHA-256 `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87` 未变；论文、注册表、Phase 2.3–2.4.2 均未改；仅新增 `temp_review_phase2/phase243/`；`GPU runs = 0`。 |

### 最终判定：**`HOLD`**

**未通过项**：仅 **门禁 A**（未修改 Phase 2.4.2 原始 FP64 M5 求解器直接转 FP32 提交时，在未放宽 `tol_rel` 下存在 `~53%` `FAIL_POSTCAST` 舍入违约）。

**提请独立审核裁定的候选规格修订（未擅自合入生产代码）**：
1. 是否批准在 FP64 M5 求解器中正式引入因子化确定性 IEEE-754 内点安全裕度 $\mu_s = \gamma \cdot u_{32} \langle |A|, |G_s| \rangle$（例如 $\gamma = 2.0$，并保持提交侧 `tol_rel` 严格不变），以及是否需对极端病态/大 $\|A\|/\|\Delta W\|$ 场景设定最大裕度上限以防过度推进；
2. 是否批准采用联合因子化一阶动量投影 `S3c_PROJ_M_AB_EUCLID`（同时投影 `exp_avg(A)` 与 `exp_avg(B)`，严格保持 `exp_avg_sq` 不变）作为 AdamW 状态一致性默认策略。

## 8. 交付物清单与强制暂停声明

全部新增文件仅位于 `temp_review_phase2/phase243/`：
- `verify_phase243.py`
- `kernel-metadata.json`
- `output/fp32_commit_verification.csv`
- `output/adamw_strategy_comparison.csv`
- `output/multistep_constraint_drift.csv`
- `output/per_module_diagnostics.json`
- `output/failure_injection_manifest.csv`
- `output/phase243_summary.json`
- `output/agso-lora-phase243-fp32-adamw.log`（完整 Kaggle CPU 执行日志）
- `PHASE_2_4_3_FP32_ADAMW_AUDIT_REPORT.md`

已按要求提交至 `review/phase-2-2-temp` 并切回干净的 `main` 分支，**立即停止**，不进入生产代码集成，不启动任何 GPU 或正式实验，等待独立审核。
