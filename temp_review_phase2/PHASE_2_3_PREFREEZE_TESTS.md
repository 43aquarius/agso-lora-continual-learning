# Phase 2.3 代码冻结前自动化测试与 GPU 冒烟测试规范（`PHASE_2_3_PREFREEZE_TESTS.md`）

- **状态声明**：本文件为 **Phase 2.3 代码冻结前测试设计规范**。当前尚未修改训练脚本、**尚未执行任何测试**、尚未启动正式 GPU 实验，不得将计划测试描述为已通过。
- **预算隔离原则**：本文件中的所有 CPU 单元测试与 T4 GPU 冒烟测试**不属于正式研究实验**，独立核算测试预算，**绝不混入 Phase 2.3 正式 36 次运行（373.3 min）预算**。

---

## 一、必须通过的 6 类核心冻结前测试（含输入、操作、预期结果与失败条件）

### 测试 1：默认 AGSO 回归测试（`test_default_agso_regression`）
- **标准组合判据**：标量 $|a - b| \le \text{atol} + \text{rtol}\cdot\max(|a|, |b|)$；张量 $\|X - Y\|_F \le \text{atol} + \text{rtol}\cdot\max(\|X\|_F, \|Y\|_F)$（另记逐元素 `max_abs`）。
- **执行环境分层说明（数学等价 $\ne$ 所有 GPU 路径逐位一致）**：
  1. **CPU 单线程**：同顺序、同 dtype 下理论上应几乎逐位一致（差异仅来自局部算子舍入）；
  2. **GPU 同设备**：同模型/同输入下，并行归约（`torch.sum`、GEMM、`clip_grad_norm_`）的调度顺序仍可能导致微小非结合律浮点差异；
  3. **GPU 跨设备**：不同 SM 架构/TensorCore 累加行为与 cuBLAS 内核选择差异更大，**跨设备必须重新校准容差**。
- **6 类比较对象暂定容差表**（全部未经实测校准，继续标记 **`provisional`**，不得为通过测试而任意放宽）：
  1. `B-anchor loss`（标量绝对差）：`atol=1e-7, rtol=1e-6` *(provisional)*；
  2. 投影前梯度 `G_pre`（Frobenius + `max_abs`）：`atol=1e-7, rtol=1e-6` *(provisional)*；
  3. 投影后梯度 `G_post`（Frobenius + `max_abs`）：`atol=1e-7, rtol=1e-6` *(provisional)*；
  4. 梯度裁剪后梯度 `G_clip`（Frobenius + `max_abs`）：`atol=1e-7, rtol=1e-6` *(provisional)*；
  5. 2 步 AdamW 参数、`exp_avg`、`exp_avg_sq`（Frobenius + `max_abs`）：`atol=1e-6, rtol=1e-5` *(provisional)*；`optimizer.state[p]["step"]` 整数状态**必须精确相等**（`step_old == step_new == 2`）；
  6. `SubspaceBank` 投影矩阵 $P_{\text{old}} = U_{\text{old,out}}U_{\text{old,out}}^\top$ vs $P_{\text{new}}$（Frobenius）：`atol=1e-6, rtol=1e-6` *(provisional)* 且 `k_old == k_new`。**简并子空间说明**：比较投影矩阵可消除奇异向量符号翻转与内部正交旋转；若 95% 截断边界恰好落在近似简并奇异值处（$\sigma_k - \sigma_{k+1}$ 极小），需在诊断中额外记录奇异值间隙以区分简并边界敏感性与代码逻辑错误。
- **失败落盘**：超差或 `step` 不等时落盘 `repro_failure_default_agso.json`。

### 测试 2：`SubspaceBank` 五类浮点边界与强历史掩盖弱新信号测试（`test_subspace_bank_numerical_boundaries`）
1. **Case Z1（空历史 + 精确全零）**：`bases` 保持空，后续投影 `R_removed == 0.0`。
2. **Case Z2（非空历史 $k_{\text{old}} \ge 20$ + 精确全零）**：原样保留 $U_{\text{old}}$（$k_t == k_{\text{old}}$），不丢失既有历史维度。
3. **Case Z3（正规数范围内的小信号，如秩-1 范数 $10^{-7}$、能量 $10^{-14} \ge \text{tiny}$）**：空历史基下纯信号归一化精确保留 `k=1`、`novel_a_subspace_coverage == 1.0`。
4. **Case Z4（后续梯度投影安全验证）**：Z1 不误删梯度，Z2 仅沿 $U_{\text{old}}$ 投影。
5. **Case Z5（强历史基 $k_{\text{old}}=20$ + 弱正交新信号 $10^{-7}$）**：`raw` 统一 95% 截断下新方向被丢弃、`novel_a_subspace_coverage == 0.0`（设计取舍，非报错）。
6. **Case Z6（非正规数能量信号，如单元素 $10^{-20} \implies \text{new\_energy} = 10^{-40} \in (0, \text{tiny})$）**：按数值可靠性策略主动跳过更新（空历史不建基、有历史保留 $U_{\text{old}}$），不产生虚假方向。
7. **Case Z7（真正舍入为零的信号，如单元素 $10^{-25} \implies \text{new\_vecs}^2 == 0.0$）**：安全返回并记录 `true_underflow_warning=True`。
8. **Case Z8（`NaN` / `Inf` 及平方上溢如 $10^{25}$ 输入）**：拒绝更新、保留原 $U_{\text{old}}$、记录 `non_finite_subspace_input=True`（或严格测试模式下抛错），不触发 SVD 崩溃。
9. **Case Z9（CPU vs CUDA 行为对比，若环境含 CUDA）**：在 CPU 与 CUDA 上分别运行 Z3/Z6/Z7，核对并记录是否存在因 CUDA FTZ（Flush-to-Zero）导致的 subnormal 行为差异。

### 测试 3：随机种子与确定性控制测试（`test_seed_reproducibility_and_isolation`）
验证新版 `set_seed(1024)` 后 Python / NumPy / PyTorch CPU 可复现性、`cudnn.deterministic == True`、`cudnn.benchmark == False`，以及 `Data_Split_Seed=42` 与 `Train_Seed` 隔离（显式声明 GPU 算子仍不保证完全确定性）。

### 测试 4：$R_{\text{removed}}$、$\Delta k_{\text{add}}(\delta)$ 统计敏感性测试与 GSM8K 独立解析单测
- **Part A — $R_{\text{removed}}$**：覆盖未移除（`0.0`）、完全移除（`1.0`）、部分移除（`0.18`）、零梯度（`0.0`）、极小梯度及多层全局聚合（`0.045`）。
- **Part B — $\Delta k_{\text{add}}(\delta)$ 合成敏感性测试（统计设计与统一网格）**：
  - **统一测试网格（与 `PHASE_2_3_PREREGISTRATION.md` 完全一致）**：$\delta \in \{10^{-7}, 10^{-6}\text{ (provisional)}, 10^{-5}, 10^{-4}, 10^{-3}\}$。
  - **重复次数与确定性种子**：每个维度 $d_{\text{in}} \in \{64, 1536, 8960\}$、每种情景重复 **$N_{\text{rep}} = 50$ 次**；种子规则 `seed(dim_idx, scenario_idx, rep) = 100000 + dim_idx * 10000 + scenario_idx * 1000 + rep`（绝不依赖单次矩阵结果宣称可靠误报率）。
  - **高精度 Ground Truth 构造方法**：
    1. 在 **FP64 (`float64`)** 下对随机高斯矩阵做 Householder QR 分解，得严格正交基 $Q = [Q_{\text{old}}, Q_{\perp}]$（正交误差 $< 10^{-15}$），再转 FP32；
    2. **完全相同历史子空间情景**：设 $U_t = Q_{\text{old}}$，精确 `ground_truth_add = 0`；
    3. **已知夹角 $\theta \in \{0.01^\circ, 0.1^\circ, 1^\circ, 10^\circ, 90^\circ\}$ 情景**：在 FP64 下构造 $u_{\text{new}, i} = \cos(\theta) q_{\text{old}, i} + \sin(\theta) q_{\perp, i}$（$i=1,\dots,m_{\text{true}}$），与 $Q_{\text{old}}$ 拼接后做 QR 得 $U_t$ 再转 FP32，精确 `ground_truth_add = m_true`；
    4. **人工浮点扰动与残差来源分离**：分别测试**无扰动纯 FP32 重复计算**（量化确定性算法残差）与**在 `ground_truth_add = 0` 上注入 $\|E\|_2 \in \{10^{-6}, 10^{-5}\}$ 扰动**（保留 `ground_truth_add = 0`，量化随机扰动残差）。
  - **FPR / FNR 与置信区间定义**：
    - 试验级误报率 $\text{FPR}_{\text{trial}}(\delta) = \frac{1}{N_{\text{rep}}}\sum_{r=1}^{N_{\text{rep}}} \mathbb{I}[\Delta k_{\text{add}}^{(r)}(\delta) > 0]$（另报平均误报方向数）；
    - 漏报率 $\text{FNR}(\delta) = \frac{\sum_{r=1}^{N_{\text{rep}}} \max(0, m_{\text{true}} - \Delta k_{\text{add}}^{(r)}(\delta))}{N_{\text{rep}} \cdot m_{\text{true}}}$；
    - 两者均报告 **Wilson Score 95% 置信区间**（在接近 0 或 1 边界时优于正态近似）。严禁利用本测试结果事后调整正式实验数据。
- **Part C — 独立 GSM8K 格式解析单测**：验证 `r"####\s*([-+]?\d[\d,\.]*)"`、数字回退、空提取、双口径失败率与原始文本保存。

### 测试 5：诊断无干扰测试（`test_diagnostics_non_interference`）
对比 `enable_diagnostics=False` 与 `True`：标量损失 $|L_{\text{diag}} - L_{\text{nodiag}}| \le \text{atol}_{\text{loss}} + \text{rtol}_{\text{loss}}\cdot\max(|L_{\text{diag}}|, |L_{\text{nodiag}}|)$（`1e-7 / 1e-6` *provisional*）；参数张量 $\|\theta_{\text{diag}} - \theta_{\text{nodiag}}\|_F \le \text{atol}_{\text{param}} + \text{rtol}_{\text{param}}\cdot\max(\|\theta_{\text{diag}}\|_F, \|\theta_{\text{nodiag}}\|_F)$（`1e-6 / 1e-5` *provisional*）；全局 RNG 状态一致。

### 测试 6：T4 GPU 冒烟测试（`test_gpu_smoke_t4` — 范围 `T1 -> T2` 严格一致）
- **范围**：Kaggle T4、`Qwen2.5-1.5B-Instruct`、16 样本、`T1 -> T2`（`EPOCHS=1`），不含 `T3` GSM8K。
- **验收标准**：`alloc_baseline` 于调用前测量；`try/finally` 条件释放后执行 `gc.collect(); torch.cuda.empty_cache()`；记录 `alloc_baseline`、`peak_max_memory_allocated`、`memory_allocated_after`、`memory_reserved_after` 及 `leak_delta <= 1 MB`（PyTorch 内部小缓冲区波动容差）；`t>0` 投影前后调用 `torch.cuda.synchronize()` 后 `t_proj_ms > 0`；`T1/T2` 诊断字段完整落盘。
- **独立测试预算**：CPU 单元测试 `< 2 min`；T4 GPU 冒烟测试 1 次 `~2.5 min`（不计入正式 36 runs / 373.3 min）。

---

## 二、WP1 / WP2 / WP3 / strict / B-matched 专项单元测试清单

- `test_wp1_a_proj_only_isolation`
- `test_wp2_layer_partition_disjoint_complete`
- `test_wp2_b_matched_sum_math`
- `test_wp3_strict_vs_agso_inf_equiv`
- `test_wp3_svd_raw_vs_norm_isolation`
