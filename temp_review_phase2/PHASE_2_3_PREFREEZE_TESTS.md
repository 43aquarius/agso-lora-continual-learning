# Phase 2.3 代码冻结前自动化测试与 GPU 冒烟测试规范 (`PHASE_2_3_PREFREEZE_TESTS.md`)

- **状态声明**：本文件为 **Phase 2.3 代码冻结前测试设计规范**。当前尚未修改训练脚本、尚未执行测试、尚未启动正式 GPU 实验。
- **预算隔离原则**：本文件中的所有 CPU 单元测试与 T4 GPU 冒烟测试**不属于正式研究实验**，独立核算测试预算，**绝不混入 Phase 2.3 正式 36 次运行（373.3 min）预算**。

---

## 一、必须通过的 5 类核心冻结前测试（含输入、操作、预期结果与失败条件）

### 测试 1：默认 AGSO 回归测试（`test_default_agso_regression`）
- **目的**：验证引入 `F0`–`F6` 扩展与诊断开关后，默认 `mid_agso_lora` 的训练数学与旧版 `train_loop4.py` 完全一致。
- **测试输入**：
  - 合成 4 层小型 Transformer/Linear+LoRA 模型（$L=4$，$d_{\text{model}}=32, d_{\text{ff}}=64, r=4$），`mid` 层为 `[1, 2, 3]`（$\lfloor 0.30 \cdot 4 \rfloor = 1 \le l \le \lfloor 0.75 \cdot 4 \rfloor = 3$）。
  - 固定相同参数初始化权重、相同 2 批合成输入 $(x, y)$、相同预置 `SubspaceBank` 历史基 $U_{\text{hist}}$ 与 `prev_b_snapshots`，固定 $\lambda_B=0.05, \tau=-0.15$。
  - 默认参数锁定：`a_proj_layers="mid"`、`b_anchor_layers="all"`、`svd_mode="raw"`、`b_norm_mode="raw_sum"`。
- **测试操作**：分别用“旧版 `train_loop4.py` 核心逻辑”与“新版冻结候选代码（默认配置，开启全部 F5 诊断）”各执行 2 步前向-反向-投影-裁剪-AdamW 更新及 1 次任务末 `SubspaceBank` 更新。
- **预期结果**：
  1. `b_reg` 损失值绝对误差 $< 10^{-7}$；
  2. 每个中层 `lora_A` 投影后梯度 $\tilde{G}$ 逐元素最大绝对误差 $< 10^{-7}$；
  3. 投影前后梯度范数 $\|G\|_F, \|\tilde{G}\|_F$ 误差 $< 10^{-7}$；
  4. 2 步后全部 `lora_A` / `lora_B` 参数最大绝对误差 $< 10^{-6}$；
  5. 更新后的 `SubspaceBank` 奇异值与基矩阵维度 $k$ 完全一致、子空间投影误差 $\|U_{\text{old}}U_{\text{old}}^\top - U_{\text{new}}U_{\text{new}}^\top\|_F < 10^{-6}$。
- **失败条件**：任一差值超出容忍度，或默认配置下自动启用了 `norm_cols` / `matched_sum` / 非中层 $A$ 投影。

### 测试 2：随机种子与确定性控制测试（`test_seed_reproducibility_and_isolation`）
- **测试输入**：`Train_Seed = 1024`，`Data_Split_Seed = 42`，合成数据集与小型 LoRA 模型。
- **测试操作**：
  1. 调用新版 `set_seed(1024)` 后，连续采样 Python `random.random()`、NumPy `np.random.randn(4)`、PyTorch CPU `torch.randn(4)`，并与重启同种子后的输出比对；
  2. 检查 `torch.backends.cudnn.deterministic == True` 且 `torch.backends.cudnn.benchmark == False`；
  3. 检查 `Random(1024 + 100*t + ep).shuffle(...)` 在相同 `(t, ep)` 下输出一致，不同 `(t, ep)` 下打乱顺序不同；
  4. 验证 `Train_Seed=1024` 与 `Train_Seed=2026` 下 `build_datasets()` 返回的数据划分与样本顺序完全相同（均锁定 `Data_Split_Seed=42`）。
- **预期结果**：Python/NumPy/PyTorch CPU 序列 100% 逐比特一致；cuDNN 标志符合预期；`Data_Split_Seed=42` 保持不变。
- **失败条件**：任一 RNG 序列不一致、cuDNN 标志未生效、或 `Train_Seed` 意外改变了 `build_datasets()` 数据切分。
- **不可保证项显式声明**：在 CUDA GPU 上执行实际 Transformer 训练时，即便通过本测试，**仍不保证跨硬件/跨驱动的逐比特确定性**（`atomicAdd`、cuBLAS 并发归约、SDPA/FlashAttention 反向内核仍可能引入微小浮点差异）。

### 测试 3：$R_{\text{removed}}$ 正确性测试（`test_r_removed_exactness`）
- **测试输入**（人工可解析计算）：设 $r=2, d_{\text{in}}=4$，单基向量 $u = [1, 0, 0, 0]^\top$，数值稳定项 $\varepsilon = 10^{-12}$：
  1. **Case A（未移除任何梯度）**：$G = [[0, 3, 0, 0], [0, 0, 4, 0]]$（与 $u$ 正交），$\tau = 0.0$；
  2. **Case B（完全移除梯度）**：$G = [[3, 0, 0, 0], [4, 0, 0, 0]]$，$\tau = +\infty$；
  3. **Case C（部分移除梯度）**：$G = [[3, 4, 0, 0], [-3, 4, 0, 0]]$，$\tau = 0.0$（第一行下降方向 $[-3, -4, 0, 0]$ 与 $u$ 余弦为 $-0.6 < 0$ 被投影掉 $3^2=9$；第二行余弦 $+0.6 > 0$ 保留）；总能量 $\|G\|_F^2 = 25 + 25 = 50$，移除能量 $= 9$；
  4. **Case D（零梯度）**：$G = \mathbf{0}_{2\times 4}$；
  5. **Case E（极小梯度）**：$G = [[10^{-10}, 0, 0, 0], [0, 0, 0, 0]]$，$\tau = +\infty$；
  6. **Case F（多层多模块聚合）**：模块 1 移除能量 $9 / 50$，模块 2 移除能量 $0 / 150$。
- **预期结果**：
  - Case A：$R_{\text{removed}} = 0.0$；Case B：$R_{\text{removed}} = 1.0$（误差 $< 10^{-7}$）；
  - Case C：$R_{\text{removed}} = 9 / 50 = 0.180000$（误差 $< 10^{-6}$）；
  - Case D：$R_{\text{removed}} = 0.0$（不出现 `NaN`/`Inf`）；
  - Case E：分母含 $\varepsilon = 10^{-12}$，结果有限且 $\in [0, 1]$；
  - Case F：按全局能量聚合 $R_{\text{removed}}^{\text{step}} = (9 + 0)/(50 + 150) = 0.045$（而非简单算术平均 $(0.18 + 0)/2 = 0.09$）。
- **失败条件**：出现 `NaN`/`Inf`、超出 $[0, 1]$、偏差 $> 10^{-6}$ 或多层聚合退化为未加权平均。

### 测试 4：诊断无干扰测试（`test_diagnostics_non_interference`）
- **测试输入**：同测试 1 合成模型与数据，固定 `Train_Seed=42`。
- **测试操作**：分别运行 `enable_diagnostics=False` 与 `enable_diagnostics=True`（开启 `R_removed`、计时、SVD 谱、新方向保留率、内存统计、日志写入），执行 1 个完整 2 任务微循环。
- **预期结果**：
  - 全部训练损失值误差 $< 10^{-7}$；最终权重差值 $\max |\theta_{\text{diag}} - \theta_{\text{nodag}}| < 10^{-6}$；`SubspaceBank` 维度与矩阵一致。
  - **显式标注**：`R_removed`、SVD 谱、计时与日志写入均包裹于 `@torch.no_grad()` 且不消耗 Python/PyTorch/CUDA 随机数，属于**纯诊断采集**；若后续实现中某项诊断（如 `torch.cuda.synchronize()` 仅在启用 CUDA 精确计时时调用）仅影响墙钟时间而不影响张量数值，需在日志中注明；一旦发现任何诊断消耗 RNG 或改变数值轨迹，必须立即剥离或禁止标为“纯诊断”。
- **失败条件**：开启诊断后权重、损失、梯度或 `SubspaceBank` 产生可观测偏移（$> 10^{-6}$），或诊断代码调用了全局 RNG。

### 测试 5：T4 GPU 冒烟测试（`test_gpu_smoke_t4` — 非正式研究实验）
- **测试输入**：在 Kaggle Tesla T4 上加载 `Qwen2.5-1.5B-Instruct`（LoRA $r=16$），仅取每任务 `16` 条样本、2 个任务（`T1 -> T2`）、`EPOCHS=1`。
- **测试操作**：以 `mid_agso_lora` + `enable_diagnostics=True` 运行完整训练+评估+任务末状态清理。
- **预期结果**：
  1. `torch.cuda.reset_peak_memory_stats()` 与 `torch.cuda.max_memory_allocated()` 返回合理正数（例如 `2,500–12,000 MB` 区间，无 0 或负值）；
  2. `torch.cuda.synchronize()` 与计时逻辑正常完成，输出非零投影耗时；
  3. JSON/日志完整落盘：`R_removed`、`gate_ratio`、`Peak_VRAM_MB`、`A_t` 范数与奇异值谱、新方向保留率、GSM8K 原始生成文本与双口径格式失败率；
  4. 任务循环结束后执行释放，残留显存相比初始基线增长 $< 100\text{ MB}$（无显存泄漏）。
- **失败条件**：OOM、诊断字段缺失/`NaN`、计时为 `0` 或显存持续线性泄漏。
- **独立测试预算**：CPU 单元测试约 `< 2 min`（零 GPU 费用）；GPU 冒烟测试 1 次约 `~2.5 min`（独立测试预算，**不计入正式 36 runs / 373.3 min**）。

---

## 二、WP1 / WP2 / WP3 / strict / B-matched 专项单元测试清单

| 测试名称 | 测试输入与操作 | 预期结果 | 失败条件 |
|---|---|---|---|
| `test_wp1_a_proj_only_isolation` | 运行 `a_proj_only` 2 任务合成训练 | `b_reg == 0`、`prev_b_snapshots == {}`、仅指定层更新 `SubspaceBank` 且 $t>0$ 投影 | 任何层产生 `b_reg` 或写入 `prev_b_snapshots` |
| `test_wp2_layer_partition_disjoint_complete` | 对 $L=28, 24$ 调用层划分函数 | `shallow ∪ mid ∪ deep == all`，两两交集为空 | 漏层、重层或默认 `mid` 与 `train_loop4.py` 不一致 |
| `test_wp2_b_matched_sum_math` | 合成 4 层模型，`Mid` 含 2 层（$\frac{L}{|S|}=2$）；对比 `All(λ=0.05)` 与 `Mid(matched, λ=0.05)` | 当各层 $\Delta B_l$ 相等时，`b_reg_matched == b_reg_all`（误差 $<10^{-6}$），单中层梯度为 `raw_sum` 的 2 倍 | 缩放因子错误或修改了 `raw_sum` 默认行为 |
| `test_wp3_strict_vs_agso_inf_equiv` | 同一合成梯度分别调用 `selective_mode="strict"` 与 `selective_mode="agso", tau=float("inf")` | 投影梯度最大绝对误差 $< 10^{-6}$；`agso(+inf)` 记录 `gate_ratio == 1.0`；如未改动 `strict` 则 `strict` 不写入 `conflict_ratios` | 数值偏差 $\ge 10^{-6}$ 或 `agso(+inf)` 的 `gate_ratio != 1.0` |
| `test_wp3_svd_raw_vs_norm_isolation` | 同一未归一化 `A_t` 分别调用 `svd_mode="raw"` 与 `"norm_cols"` | `"norm_cols"` 拼接前各新列范数均为 `1.0`；`"raw"` 输出与旧版逐比特一致 | `"norm_cols"` 静默影响了 `"raw"` 默认路径 |
| `test_new_direction_retention_oracle` | 人工构造 2D 正交基 $U_{\text{old}}=[e_1]$ 与新方向 $A_t^\top = [e_2]$ | `new_direction_retention_rate == 1.0`；若 $A_t^\top = [0.01 \cdot e_2]$ 在能量阈值下被截断丢弃，则保留率为 `0.0` | 保留率超出 $[0, 1]$ 或与解析解误差 $> 10^{-6}$ |
