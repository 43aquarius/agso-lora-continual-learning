# Phase 2.3 代码冻结前自动化测试与 GPU 冒烟测试规范（`PHASE_2_3_PREFREEZE_TESTS.md`）

- **状态声明**：本文件为 **Phase 2.3 代码冻结前测试设计规范**。当前尚未修改训练脚本、**尚未执行任何测试**、尚未启动正式 GPU 实验，不得将计划测试描述为已通过。
- **预算隔离原则**：本文件中的所有 CPU 单元测试与 T4 GPU 冒烟测试**不属于正式研究实验**，独立核算测试预算，**绝不混入 Phase 2.3 正式 36 次运行（373.3 min）预算**。

---

## 一、必须通过的 6 类核心冻结前测试（含输入、操作、预期结果与失败条件）

### 测试 1：默认 AGSO 回归测试（`test_default_agso_regression`）
- **目的**：验证引入 `F0`–`F6` 扩展与诊断开关后，默认 `mid_agso_lora` 完整计算路径的每一步数值与 AdamW 优化器状态均与旧版 `train_loop4.py` 一致。
- **受控前提**：同硬件、同精度（`float16` autocast 前向 / `float32` 可训练参数与投影）、同 4 层合成模型初始化、同 2 批非零正常能量输入、同预置 `U_hist` 与 `prev_b_snapshots`、同随机种子及优化器状态。
- **理论一致性 vs 浮点归约误差来源**：
  - 在同硬件、同 dtype、同初始化与**完全相同算术执行顺序**下，全部 6 类对象**理论上应当精确一致**（CPU 单线程顺序下理想误差为 `0.0`）。
  - 潜在微小差异仅来自：GPU 并行归约（`torch.sum` / 矩阵乘 / `clip_grad_norm_` 的非结合律浮点舍入顺序，当张量连续性或内核调度微变时发生）以及 `SubspaceBank` Thin SVD 中奇异向量符号翻转或简并子空间正交旋转。
- **理论容差与暂定经验容差区分声明**：下列 `atol / rtol` 尚**无实际测试数据校准**，全部显式标记为 **`provisional`（暂定，待首轮实测校准）**，不得表述为已实证校准：

| # | 比较对象 | 度量方式（标量绝对值 / Frobenius / 逐元素最大） | 暂定 `atol` (`provisional`) | 暂定 `rtol` (`provisional`) | 依据与误差来源 |
|---|---|---|---|---|---|
| 1 | `B-anchor loss`（`b_reg` 标量） | **标量绝对差** `|a - b|` | `1e-7` *(provisional)* | `1e-6` *(provisional)* | FP32 差平方累加；同顺序理论一致，GPU 归约误差极小 |
| 2 | 投影前梯度 `G_pre` | **Frobenius 范数** `||X - Y||_F`（另记逐元素 `max_abs`） | `1e-7` *(provisional)* | `1e-6` *(provisional)* | `float16` autocast 前向 + FP32 反向累积；相同算术路径下差异极微 |
| 3 | 投影后梯度 `G_post` | **Frobenius 范数** `||X - Y||_F`（另记逐元素 `max_abs`） | `1e-7` *(provisional)* | `1e-6` *(provisional)* | 两次 FP32 矩阵乘与减法 |
| 4 | 梯度裁剪后梯度 `G_clip` | **Frobenius 范数** `||X - Y||_F`（另记逐元素 `max_abs`） | `1e-7` *(provisional)* | `1e-6` *(provisional)* | FP32 全局范数缩放 |
| 5 | 2 步 AdamW 参数、`exp_avg`、`exp_avg_sq`；`step` | **Frobenius 范数** `||X - Y||_F`（另记逐元素 `max_abs`）；`step` 整数精确相等 | `1e-6` *(provisional)* | `1e-5` *(provisional)* | 两步串联一/二阶矩、`sqrt(v_hat)+1e-8` 除法与 `wd=0.01` |
| 6 | `SubspaceBank` 投影矩阵 $P_{\text{old}}$ vs $P_{\text{new}}$ | **Frobenius 范数** `||P_old - P_new||_F` 且 `k_old == k_new` | `1e-6` *(provisional)* | `1e-6` *(provisional)* | $UU^\top$ 对符号/旋转不变；FP32 Thin SVD 舍入误差 |

- **跨环境重新校准要求**：未来若改变**计算精度**（如 `bfloat16` / 纯 `float16`）、**GPU 型号**（如 T4 Turing vs A100/H100 TensorCore 累加行为）或**底层算子实现**（如 FlashAttention / SDPA / cuBLAS 版本），**必须重新校准全部 `atol / rtol`**。
- **失败条件**：超出暂定组合判据或 `step` 不等时落盘 `repro_failure_default_agso.json`。

### 测试 2：`SubspaceBank` 零能量、下溢与强历史掩盖弱新信号测试（`test_subspace_bank_zero_and_weak_signal`）
1. **Case Z1（空历史 + 精确全零）**：`bases` 保持空，后续投影 `R_removed == 0.0`。
2. **Case Z2（非空历史 $k_{\text{old}} \ge 20$ + 精确全零）**：原样保留 $U_{\text{old}}$（$k_t == k_{\text{old}}$），不因重复 95% 截断丢失 5% 维度。
3. **Case Z3（空历史 + 非零小能量秩-1，范数 $10^{-7}$）**：纯信号归一化下精确保留 `k=1`、`novel_a_subspace_coverage == 1.0`。
4. **Case Z4（后续梯度投影安全验证）**：Z1 不误删梯度，Z2 仅沿 $U_{\text{old}}$ 投影。
5. **Case Z5（强历史基 + 弱正交新信号 — 新增！）**：
   - *输入*：$U_{\text{old}}$ 含 $k_{\text{old}} = 20$ 个正交方向（总能量 `20.0`），新任务 $V_{\text{new}}$ 含 1 个正交方向，幅度 $10^{-7}$（能量 $10^{-14}$）。
   - *当前实现（`raw` 统一 95% 截断）预期行为*：新方向被 95% 能量截断合法丢弃（`k_t <= 20`），`novel_a_subspace_coverage == 0.0`，`hist_subspace_retention >= 0.95`；**明确记录为设计取舍，而非程序报错**。未来若启用分组配额或 `norm_cols` 等独立变体，则须在独立测试中分别验证其对应行为。

### 测试 3：随机种子与确定性控制测试（`test_seed_reproducibility_and_isolation`）
验证新版 `set_seed(1024)` 后 Python / NumPy / PyTorch CPU 可复现性、`cudnn.deterministic == True`、`cudnn.benchmark == False`，以及 `Data_Split_Seed=42` 与 `Train_Seed` 隔离（显式声明 GPU 算子仍不保证完全确定性）。

### 测试 4：$R_{\text{removed}}$、$\Delta k_{\text{add}}(\delta)$ 合成敏感性测试与 GSM8K 独立解析单测
- **Part A — $R_{\text{removed}}$**：覆盖未移除（`0.0`）、完全移除（`1.0`）、部分移除（`0.18`）、零梯度（`0.0`）、极小梯度及多层全局聚合（`0.045`）。
- **Part B — $\Delta k_{\text{add}}(\delta)$ 合成敏感性测试（同时评估误报率与漏报率）**：
  在 $\delta \in \{10^{-7}, 10^{-6}\text{ (provisional)}, 10^{-5}, 10^{-4}, 10^{-3}\}$ 上测试以下 6 类合成矩阵：
  1. **不同矩阵维度**：$d_{\text{in}} \in \{64, 1536, 8960\}$；
  2. **完全相同历史子空间**（$U_t = U_{\text{old}}$，真实新增为 `0`，统计各 $\delta$ 下的**误报率**）；
  3. **已知夹角真实新方向**（$\theta \in \{90^\circ, 10^\circ, 1^\circ, 0.1^\circ, 0.01^\circ\}$，统计各 $\delta$ 下的**漏报率**）；
  4. **接近线性相关但 distinct 的新方向**（$\theta = 10^{-3}\text{ rad}$）；
  5. **人工注入浮点扰动**（$10^{-6}, 10^{-5}$）；
  6. **FP32 重复计算**（验证同一构造下多次 SVD/投影结果的数值残差分布与波动范围）。
- **Part C — 独立 GSM8K 格式解析单测**：验证 `r"####\s*([-+]?\d[\d,\.]*)"`、数字回退、空提取、双口径失败率与原始文本保存。

### 测试 5：诊断无干扰测试（`test_diagnostics_non_interference`）
对比 `enable_diagnostics=False` 与 `True`：
- **标量损失**：$|L_{\text{diag}} - L_{\text{nodiag}}| \le \text{atol}_{\text{loss}} + \text{rtol}_{\text{loss}} \cdot \max(|L_{\text{diag}}|, |L_{\text{nodiag}}|)$（暂定 `atol=1e-7, rtol=1e-6` *provisional*）；
- **参数张量**：$\|\theta_{\text{diag}} - \theta_{\text{nodiag}}\|_F \le \text{atol}_{\text{param}} + \text{rtol}_{\text{param}} \cdot \max(\|\theta_{\text{diag}}\|_F, \|\theta_{\text{nodiag}}\|_F)$（暂定 `atol=1e-6, rtol=1e-5` *provisional*）；
- **RNG 状态**：全局随机数生成器步进完全一致（CUDA 同步仅影响墙钟耗时而不改变数值）。

### 测试 6：T4 GPU 冒烟测试（`test_gpu_smoke_t4` — 范围 `T1 -> T2` 严格一致）
- **范围**：Kaggle T4、`Qwen2.5-1.5B-Instruct`、16 样本、`T1 -> T2`（`EPOCHS=1`），不含 `T3` GSM8K。
- **验收标准**：`alloc_baseline` 于调用前测量；`try/finally` 条件释放后执行 `gc.collect(); torch.cuda.empty_cache()`；记录并报告 `alloc_baseline`、`peak_max_memory_allocated`、`memory_allocated_after`、`memory_reserved_after` 及 `leak_delta = memory_allocated_after - alloc_baseline <= 1 MB`（PyTorch 内部小缓冲区波动容差）；`t>0` 投影前后调用 `torch.cuda.synchronize()` 后 `t_proj_ms > 0`；`T1/T2` 诊断字段完整落盘。
- **独立测试预算**：CPU 单元测试 `< 2 min`；T4 GPU 冒烟测试 1 次 `~2.5 min`（不计入正式 36 runs / 373.3 min）。

---

## 二、WP1 / WP2 / WP3 / strict / B-matched 专项单元测试清单

- `test_wp1_a_proj_only_isolation`
- `test_wp2_layer_partition_disjoint_complete`
- `test_wp2_b_matched_sum_math`
- `test_wp3_strict_vs_agso_inf_equiv`
- `test_wp3_svd_raw_vs_norm_isolation`
