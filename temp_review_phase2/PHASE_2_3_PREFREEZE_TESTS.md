# Phase 2.3 代码冻结前自动化测试与 GPU 冒烟测试规范（`PHASE_2_3_PREFREEZE_TESTS.md`）

- **状态声明**：本文件为 **Phase 2.3 代码冻结前测试设计规范**。当前尚未修改训练脚本、**尚未执行任何测试**、尚未启动正式 GPU 实验，不得将计划测试描述为已通过。
- **预算隔离原则**：本文件中的所有 CPU 单元测试与 T4 GPU 冒烟测试**不属于正式研究实验**，独立核算测试预算，**绝不混入 Phase 2.3 正式 36 次运行（373.3 min）预算**。

---

## 一、必须通过的 6 类核心冻结前测试（含输入、操作、预期结果与失败条件）

### 测试 1：默认 AGSO 回归测试（`test_default_agso_regression`）
- **目的**：验证引入 `F0`–`F6` 扩展与诊断开关后，默认 `mid_agso_lora` 完整计算路径的每一步数值与 AdamW 优化器状态均与旧版 `train_loop4.py` 一致。
- **受控前提（强制）**：旧版参考实现与新版冻结候选代码（默认配置：`a_proj_layers="mid"`, `b_anchor_layers="all"`, `svd_mode="raw"`, `b_norm_mode="raw_sum"` + 开启 `F5` 诊断）必须在**完全相同的硬件（同设备）、相同的计算精度（`float16` autocast 前向 / `float32` 可训练参数及投影计算）、相同的 4 层合成模型初始化、相同的 2 批合成输入（非全零正常能量输入）、相同的预置历史子空间 `U_hist` 与快照 `prev_b_snapshots`、以及相同的随机种子（含 `AdamW(lr=2e-4, wd=0.01)` 状态）**下运行 2 步更新。
- **标准组合误差判据（避免固定分母下限与绝对阈值组合在参考值近零时意外收紧至 `1e-14`）**：
  - **标量**：$|a - b| \le \text{atol} + \text{rtol} \cdot \max(|a|, |b|)$
  - **矩阵/张量**：$\|X - Y\|_F \le \text{atol} + \text{rtol} \cdot \max(\|X\|_F, \|Y\|_F)$（同时额外记录逐元素 `max_abs_diff` 供诊断审计）
- **容差表与依据（6 类比较对象）**：

| # | 比较对象 | `atol` | `rtol` | 采用该阈值的理由与 dtype 说明 |
|---|---|---|---|---|
| 1 | `B-anchor loss`（`b_reg` 标量, FP32） | `1e-7` | `1e-6` | 相同 FP32 逐元素差平方求和；`t=0` 时 `b_reg=0` 由 `atol=1e-7` 安全兜底，非零大尺度由 `rtol=1e-6` 按比例约束。 |
| 2 | **投影前梯度** `G_pre`（FP32 `.grad`） | `1e-7` | `1e-6` | 相同 `float16` autocast 前向与 FP32 梯度累积路径；同硬件同精度下仅存在极微小的归约舍入差。 |
| 3 | **投影后梯度** `G_post`（FP32 张量） | `1e-7` | `1e-6` | 仅包含两次 FP32 矩阵乘与减法，同设备同输入下算术路径完全一致。 |
| 4 | **梯度裁剪后梯度** `G_clip`（FP32 张量） | `1e-7` | `1e-6` | 全局范数标量缩放在 FP32 下误差保持在 $10^{-7}$–$10^{-6}$ 量级。 |
| 5 | **2 步 AdamW 更新后参数与状态**：`A_after, B_after`, `exp_avg`, `exp_avg_sq`；`step` counter | `1e-6`（`step` 精确相等） | `1e-5`（`step` 精确相等） | 两步连续更新串联一/二阶矩、`sqrt(v_hat)+1e-8` 除法与 `wd=0.01`，链式算术误差放大约一个数量级；`optimizer.state[p]["step"]` 要求 `step_old == step_new == 2`。 |
| 6 | **旧版 vs 新版 `SubspaceBank` 投影矩阵** $P_{\text{old}}$ vs $P_{\text{new}}$（FP32） | `1e-6` | `1e-6` | 比较 $UU^\top$（对奇异向量符号翻转与简并子空间旋转不变）与 `k_old == k_new`；小规模合成矩阵 FP32 Thin SVD 误差稳定在 $10^{-6}$ 内（明确比较旧版与新版输出）。 |

> **不同 dtype 说明**：本回归测试锁定与 `train_loop4.py` 一致的 `float16` autocast + `float32` 参数/投影精度；若未来扩展至纯 `float16` 或 `bfloat16` 梯度/投影路径，必须为其配置独立的低精度容差（如 `bfloat16` 对应 `atol=1e-3, rtol=1e-2`），不可直接套用上表 FP32 阈值。

- **失败条件与最小复现落盘**：任一对象违反组合判据或 `step` 不等即判定失败，并自动落盘 `repro_failure_default_agso.json`（含 `max_abs_diff`、Frobenius 差、组合阈值上界、步号与模块名）。

### 测试 2：`SubspaceBank` 零能量、下溢与小能量输入测试（`test_subspace_bank_zero_and_tiny_energy`）
针对现有源码缺陷及修订后 `F0` 三层数值保护策略的强制冻结前验证：
1. **Case Z1（空历史基 + 精确全零输入 $V_{\text{new}} = \mathbf{0}$）**：
   - *预期结果*：`module_name` 不加入 `bank.bases`（**不产生任何虚假基向量**）；后续梯度 `project_grad_agso(g)` 返回原梯度（`R_removed == 0.0`）。
2. **Case Z2（已有历史基 $U_{\text{old}}$, $k_{\text{old}} \ge 20$ + 精确全零输入 $V_{\text{new}} = \mathbf{0}$）**：
   - *预期结果*：**原样保留 $U_{\text{old}}$**（$k_t == k_{\text{old}}$ 且 $P_t == U_{\text{old}}U_{\text{old}}^\top$），不因重复 95% 截断丢失 5% 历史维度；`novel_a_subspace_coverage == 0.0`、$\Delta k_{\text{add}} == 0$、`hist_subspace_retention == 1.0`。
3. **Case Z3（空历史基 + 非零小能量有效输入，如 $V_{\text{new}}$ 秩-1 范数为 $10^{-7}$、$\sum s_i^2 = 10^{-14} \gg 10^{-38}$）**：
   - *预期结果*：**不因绝对幅度 `< 1e-6` 而错误丢弃**；在纯信号能量归一化 `cumsum(s**2) / sum(s**2)`（无 `+ 1e-12` 偏置）与相对机器精度噪声过滤下，精确保留该秩-1 有效方向（`k = 1`, `novel_a_subspace_coverage == 1.0`, $\Delta k_{\text{add}} == 1$），而非像旧源码那样把所有 `r` 个奇异向量全数存入。
4. **Case Z4（后续梯度投影安全验证）**：在 Case Z1 与 Z2 之后输入非零随机梯度 $G$，验证 Z1 下 `G_post == G`，Z2 下仅按原始 $U_{\text{old}}$ 投影。

### 测试 3：随机种子与确定性控制测试（`test_seed_reproducibility_and_isolation`）
验证新版 `set_seed(1024)` 后 Python / NumPy / PyTorch CPU 可复现性、`cudnn.deterministic == True`、`cudnn.benchmark == False`，以及 `Data_Split_Seed=42` 与 `Train_Seed` 隔离（显式声明 GPU 算子仍不保证完全确定性）。

### 测试 4：$R_{\text{removed}}$、`novel_a_subspace_coverage`、$\Delta k_{\text{add}}(\delta)$ 敏感性、`hist_subspace_retention` 及 GSM8K 独立解析单测
- **Part A — $R_{\text{removed}}$**：覆盖未移除（`0.0`）、完全移除（`1.0`）、部分移除（`0.18`）、零梯度（`0.0`）、极小梯度及多层全局聚合（`0.045`），误差 $< 10^{-6}$。
- **Part B — `novel_a_subspace_coverage`、$\Delta k_{\text{add}}(\delta)$ 敏感性与 `hist_subspace_retention`**：覆盖完全正交（`cov=1.0, Δk=1, hist=1.0`）、完全在历史内（`cov=0.0, Δk=0, hist=1.0`）、部分在历史内（`cov=1.0, Δk=1, hist=1.0`）、95% 截断丢失（`cov=0.0, Δk=0, hist=1.0`）、零矩阵（`cov=0.0, Δk=0, hist=1.0`）；并验证多尺度网格 $\delta \in \{10^{-7}, 10^{-6}, 10^{-5}, 10^{-4}, 10^{-3}\}$ 下，人工注入 $2\times 10^{-6}$ 浮点残差时在 $\delta=10^{-4}$ 处正确归零而真实方向（$\sigma=1.0$）保持不变。
- **Part C — 独立 GSM8K 格式解析单测（`test_gsm8k_format_parsing_and_raw_dump`）**：验证 `r"####\s*([-+]?\d[\d,\.]*)"`、数字回退 `re.findall`、空提取 `""`、双口径失败率与原始文本保存。

### 测试 5：诊断无干扰测试（`test_diagnostics_non_interference`）
对比 `enable_diagnostics=False` 与 `True`，要求损失误差 $\le 10^{-7} + 10^{-6}\max$、参数误差 $\le 10^{-6} + 10^{-5}\max$、全局 RNG 状态一致（CUDA 同步仅影响耗时而不改变数值）。

### 测试 6：T4 GPU 冒烟测试（`test_gpu_smoke_t4` — 范围 `T1 -> T2` 严格一致）
- **测试范围**：在 Kaggle T4 上加载 `Qwen2.5-1.5B-Instruct`，每任务 `16` 条样本，仅运行 **`T1 (Finance) -> T2 (ARC-Challenge)`**（`EPOCHS=1`），`mid_agso_lora` + `enable_diagnostics=True`（不包含 `T3` GSM8K）。
- **显存与基线定义**：`alloc_baseline` 在 CUDA 上下文就绪后、`run_smoke_experiment()` 前测量；作用域内 `try/finally` 条件释放存在对象后执行 `gc.collect(); torch.cuda.empty_cache()`；记录并报告 `alloc_baseline`、`peak_max_memory_allocated`、`memory_allocated_after`、`memory_reserved_after` 及 `leak_delta = memory_allocated_after - alloc_baseline`。
- **验收标准**：`max_memory_allocated() >= memory_allocated() > 0`；`t=0` 投影耗时 `0.0`，`t>0` 前后调用 `torch.cuda.synchronize()` 后 `t_proj_ms > 0`；`leak_delta <= 1 MB`（PyTorch 内部小缓冲区波动容差）；`memory_reserved()` 仅记录报告；`T1/T2` 诊断字段完整落盘且无 `NaN`/`Inf`。
- **独立测试预算**：CPU 单元测试 `< 2 min`；T4 GPU 冒烟测试 1 次 `~2.5 min`（不计入正式 36 runs / 373.3 min）。

---

## 二、WP1 / WP2 / WP3 / strict / B-matched 专项单元测试清单

- `test_wp1_a_proj_only_isolation`
- `test_wp2_layer_partition_disjoint_complete`
- `test_wp2_b_matched_sum_math`
- `test_wp3_strict_vs_agso_inf_equiv`
- `test_wp3_svd_raw_vs_norm_isolation`
