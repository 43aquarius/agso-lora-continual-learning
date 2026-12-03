# Phase 2.3 代码冻结前自动化测试与独立统计敏感性测试规范（`PHASE_2_3_PREFREEZE_TESTS.md`）

- **状态声明**：本文件为 **Phase 2.3 测试设计规范**。当前尚未修改训练脚本、**尚未执行任何测试**、尚未启动正式 GPU 实验，不得将计划测试描述为已通过。
- **三层独立测试预算（均不计入正式 36 runs / 373.3 min 预算）**：
  1. **第一层：快速 CPU 单元测试**（测试 1、2、3、4A、4C、5 及第三节单测）：预计 **`< 2 min` CPU**；
  2. **第二层：独立统计敏感性测试套件**（测试 4B：3 维度 × 9 情景 × 50 重复 = **1,350 次重复**，2,250 次 FP64 QR，1,350 次 FP32 SVD，Bootstrap 2,000 次）：预计 **`~2.5–7 min` CPU**（或 `< 1 min` GPU），**绝不冒充普通快速单元测试**；
  3. **第三层：T4 GPU 冒烟测试**（测试 6，`T1 -> T2` 1 次）：预计 **`~2.5 min` T4 GPU**。

---

## 一、快速单元测试与 GPU 冒烟测试（测试 1–3, 4A, 4C, 5–6）

### 测试 1：默认 AGSO 回归测试（`test_default_agso_regression`）
- **标准组合判据**：标量 $|a - b| \le \text{atol} + \text{rtol}\cdot\max(|a|, |b|)$；张量 $\|X - Y\|_F \le \text{atol} + \text{rtol}\cdot\max(\|X\|_F, \|Y\|_F)$（另记逐元素 `max_abs`）。
- **执行环境分层**：CPU 单线程（近乎逐位一致）、GPU 同设备（存在并行归约非结合律微差）、GPU 跨设备（架构/TensorCore 差异更大，须重新校准）。
- **6 类比较对象暂定容差（全部标记 `provisional`，不得为通过而放宽）**：
  1–4. `b_reg` 标量、`G_pre`、`G_post`、`G_clip`：`atol=1e-7, rtol=1e-6` *(provisional)*；
  5. 2 步 AdamW 参数、`exp_avg`、`exp_avg_sq`：`atol=1e-6, rtol=1e-5` *(provisional)*；`step` 整数状态**必须精确相等**（`step_old == step_new == 2`）；
  6. `SubspaceBank` 投影矩阵 $P_{\text{old}}$ vs $P_{\text{new}}$：`atol=1e-6, rtol=1e-6` *(provisional)* 且 `k_old == k_new`（记录截断边界奇异值间隙 $\sigma_k - \sigma_{k+1}$ 以处理简并子空间）。
- **失败落盘**：`repro_failure_default_agso.json`。

### 测试 2：`SubspaceBank` 五类浮点边界与弱信号测试（`test_subspace_bank_numerical_boundaries`）
- **Z1（空历史 + 精确全零）**：`bases` 保持空，`R_removed == 0.0`。
- **Z2（非空历史 $k_{\text{old}} \ge 20$ + 精确全零）**：原样保留 $U_{\text{old}}$（$k_t == k_{\text{old}}$）。
- **Z3（正规数小信号，秩-1 范数 $10^{-7}$、能量 $10^{-14} \ge \text{tiny}$）**：纯信号归一化精确保留 `k=1`、`novel_a_subspace_coverage == 1.0`。
- **Z4（后续梯度投影安全）**：Z1 不误删梯度，Z2 仅沿 $U_{\text{old}}$ 投影。
- **Z5（强历史 $k_{\text{old}}=20$ + 弱正交新信号 $10^{-7}$）**：`raw` 95% 截断下合法丢弃、`novel_a_subspace_coverage == 0.0`（设计取舍）。
- **Z6（非正规数能量信号，如单非零元素 $10^{-20} \in (3.743\times 10^{-23}, 1.084\times 10^{-19}) \implies \text{new\_energy}=10^{-40} \in (0, \text{tiny})$）**：按数值可靠性策略主动跳过更新。
- **Z7（真正舍入为零的信号，如元素 $10^{-25} < \sqrt{2^{-150}} \implies \text{new\_vecs}^2 == 0.0$）**：安全返回并记录 `true_underflow_warning=True`。
- **Z8（`NaN` / `Inf` 及平方上溢如 $10^{25}$ 输入）**：拒绝更新、保留 $U_{\text{old}}$、记录 `non_finite_subspace_input=True`。
- **Z9（CPU vs CUDA 实测差异对比）**：在 CPU 与 CUDA 上分别运行 Z3/Z6/Z7，分开记录理论范围与设备实测范围。

### 测试 3：随机种子与确定性控制测试（`test_seed_reproducibility_and_isolation`）
验证 `set_seed(1024)` 的 Python / NumPy / PyTorch CPU 可复现性、`cudnn.deterministic == True`、`cudnn.benchmark == False` 及 `Data_Split_Seed=42` 隔离（明示 GPU 算子仍不保证完全确定性）。

### 测试 4A & 4C：$R_{\text{removed}}$ 与 GSM8K 独立解析单测
- **4A**：覆盖未移除（`0.0`）、完全移除（`1.0`）、部分移除（`0.18`）、零梯度（`0.0`）、极小梯度及多层全局聚合（`0.045`）。
- **4C**：独立验证 `r"####\s*([-+]?\d[\d,\.]*)"`、数字回退、空提取、双口径失败率与原始文本保存。

### 测试 5：诊断无干扰测试（`test_diagnostics_non_interference`）
对比 `enable_diagnostics=False` 与 `True`：损失 $|L_{\text{diag}} - L_{\text{nodiag}}| \le \text{atol}_{\text{loss}} + \text{rtol}_{\text{loss}}\cdot\max(|L_{\text{diag}}|, |L_{\text{nodiag}}|)$（`1e-7/1e-6` *provisional*）；参数 $\|\theta_{\text{diag}} - \theta_{\text{nodiag}}\|_F \le \text{atol}_{\text{param}} + \text{rtol}_{\text{param}}\cdot\max(\|\theta_{\text{diag}}\|_F, \|\theta_{\text{nodiag}}\|_F)$（`1e-6/1e-5` *provisional*）；全局 RNG 状态一致。

### 测试 6：T4 GPU 冒烟测试（`test_gpu_smoke_t4` — `T1 -> T2`）
Kaggle T4、`Qwen2.5-1.5B-Instruct`、16 样本、`T1 -> T2`（`EPOCHS=1`，不含 `T3` GSM8K）；`try/finally` 条件释放后测量 `leak_delta = memory_allocated_after - alloc_baseline <= 1 MB`（小缓冲区波动容差）；`t>0` 投影前后调用 `torch.cuda.synchronize()` 后 `t_proj_ms > 0`；`T1/T2` 诊断字段完整落盘。

---

## 二、独立统计敏感性测试套件（测试 4B — 独立于快速单测核算预算）

### 2.1 已知夹角 Ground Truth 精确构造方法与正交容差校准网格
1. 在 **FP64** 下采样随机高斯矩阵 $Z \in \mathbb{R}^{d_{\text{in}} \times (k_{\text{old}} + m_{\text{true}})}$（$k_{\text{old}} = 20, m_{\text{true}} = 4$），执行 Householder QR 得 $Q = [Q_{\text{old}}, Q_{\perp}]$。
2. **正交性容差校准验收原则（继续标记 `provisional`）**：
   - 暂定容差：FP64 `1e-11`、FP32 `1e-5`（**`provisional`，在实际校准数据产生前不得宣称已验证**）；
   - 因 Frobenius 正交误差受列数影响，校准网格必须覆盖：**`d_in ∈ {64, 1536, 8960}` × `k_cols ∈ {1, 4, 20, 64}` × `dtype ∈ {FP64, FP32}` × `CPU 与可用 CUDA 设备`**；
   - 完整记录 `||X.T @ X - I||_F`、`max_abs(X.T @ X - I)`、`dtype`、矩阵形状及 `PyTorch / CUDA / BLAS / LAPACK` 版本；若固定阈值表现不合理，先报告实测数据与原因，**绝不为了通过测试随意放宽容差**。
3. **已知夹角旋转构造**：仅对 $U_{\text{rot}} = \cos(\theta) Q_{\text{old}, 1:m} + \sin(\theta) Q_{\perp}$ 执行 QR 得 $U_t$（严禁拼入 $Q_{\text{old}}$），对 $\theta \in \{90^\circ, 10^\circ, 1^\circ, 0.1^\circ, 0.01^\circ\}$ 分别比对并记录理论值 $\sin(\theta)$、FP64 构造值与 FP32 投影实测值及误差。

### 2.2 重复次数、9 情景与独立预算核算
- **统一阈值网格（与 `PHASE_2_3_PREREGISTRATION.md` 一致）**：$\delta \in \{10^{-7}, 10^{-6}\text{ (provisional)}, 10^{-5}, 10^{-4}, 10^{-3}\}$。
- **维度与 9 情景**：3 维度 $d_{\text{in}} \in \{64, 1536, 8960\}$ × 9 情景 × 50 重复 = **1,350 次重复**（**2,250 次 FP64 QR**，**1,350 次 FP32 SVD**，Bootstrap **2,000 次**，独立预算 `~2.5–7 min` CPU / `< 1 min` GPU）。

### 2.3 共享奇异值实现约束、四类错误分类与解析/边界测试（#1–#11c）
1. **共享奇异值定义与三层分类区分**：
   - 仅对 $M = Q_{\perp}^\top U_{\text{det}}$ 做一次 SVD 得 $p = \min(m_{\text{true}}, k_{\text{det}})$ 个奇异值 $\{\sigma_i\}$：`m_cov = count(sigma_i >= 1/sqrt(2))`，`spurious_subspace_dim = (k_det - p) + count(sigma_i < 1/sqrt(2)) = k_det - m_cov`（准确含义：**45° 主夹角阈值下，检出子空间中被判定为污染的维度数量**，非真实噪声方向数或独立错误方向数）；
   - 严格区分 **`raw_classification`**（按实测 $\hat{\sigma}_i$ 分类）、**`boundary_ambiguous`**（$|\hat{\sigma}_i - 1/\sqrt{2}| \le \text{tol}_{\text{bnd}}$ 时提示敏感，绝不改变 `raw_classification`）与 **`theoretical_boundary_expectation`**（解析预期）；共享 SVD 解决双 SVD 不一致，但不保证浮点分类与精确边界必同；
   - 严禁构造 `torch.eye(d_in)`，复用 $M$ 以 `N = U_det - Q_perp @ M` 计算 `spurious_subspace_energy = ||N||_F^2`。
2. **四类明确错误类型**：`INVALID_SHAPE`、`NON_FINITE_INPUT`、`INVALID_NON_ORTHONORMAL_INPUT`、`NUMERIC_BOUND_VIOLATION`。
3. **解析与边界测试表（#1–#11c，含 60° 同时非零示例与拆分后的 #9A/#9B/#9C）**：

| # | 解析与边界测试场景 | 精确构造输入 | 预期解析值 / 预期行为 |
|---|---|---|---|
| 1 | **1 检出方向覆盖 2 真实方向反例** | $Q_{\perp}=[e_1, e_2], U_{\text{det}}=[(e_1+e_2)/\sqrt{2}]$ | `miss=0.5 / uncov_E=0.5 / spur_dim=0 / spur_E=0.0 / rank_def=0.5` |
| 2 | **1 真实 + 1 伪方向** | $Q_{\perp}=[e_1], U_{\text{det}}=[e_1, e_5]$ | `0.0 / 0.0 / 1 / 1.0 / 0.0` |
| 3 | **对 $U_{\text{det}}$ 任意正交旋转（含 45°）** | 场景 2 施加 $U_{\text{det}}' = U_{\text{det}} R_2$ | 与场景 2 一致：`0.0 / 0.0 / 1 / 1.0 / 0.0` |
| 4 | **对 $Q_{\perp}$ 任意正交旋转** | 场景 1 施加 $Q_{\perp}' = Q_{\perp} R_1$ | 与场景 1 一致：`0.5 / 0.5 / 0 / 0.0 / 0.5` |
| 5 | **检出与真实子空间完全相同** | $Q_{\perp}=U_{\text{det}}=[e_1,e_2,e_3,e_4]$ | `0.0 / 0.0 / 0 / 0.0 / 0.0` |
| 6 | **检出与真实子空间完全正交** | $Q_{\perp}=[e_1, e_2], U_{\text{det}}=[e_3, e_4]$ | `1.0 / 1.0 / 2 / 2.0 / 0.0` |
| 7 | **检出维度大于真实维度** | $Q_{\perp}=[e_1, e_2], U_{\text{det}}=[e_1,e_2,e_3,e_4]$ | `0.0 / 0.0 / 2 / 2.0 / 0.0` |
| 8 | **空检出与空真实边界** | ① `k_det=0, m_true=4`；② `m_true=0, k_det=2`；③ 均为空 | ① `1.0/1.0/0/0.0/1.0`；② `N/A/N/A/2/2.0/N/A`；③ `N/A/N/A/0/0.0/N/A` |
| 8b | **60° 一维同时非零解析示例** *(新增)* | $m_{\text{true}}=1, k_{\text{det}}=1$，两一维子空间夹角 $60^\circ$（$\cos 60^\circ=0.5$） | `miss=1.0 / uncov_E=0.75 / spur_dim=1 / spur_E=0.75 / rank_def=0.0`（证明两指标非互斥，不可相加为总错误率） |
| 9A | **45° 精确数学解析预期** | 恰好 $45^\circ$（$Q_{\perp}=[e_1], U_{\text{det}}=[(e_1+e_5)/\sqrt{2}]$） | `theoretical_boundary_expectation`：$\sigma=1/\sqrt{2}$，按 `>=` 判为 `m_cov=1, miss=0.0, spur_dim=0`，连续 `0.5/0.5` |
| 9B | **45° 实际浮点分类** | 同 9A 在 FP64/FP32、CPU/CUDA 上运行 | `raw_classification` 严格按实测 $\hat{\sigma}$ 分类，恒满足 `m_cov + spur_dim == 1`，**不强制要求所有设备/dtype 与 9A 一致** |
| 9C | **45° 边界诊断与两侧稳健性** | ① 恰好 $45^\circ$；② $44.99^\circ$；③ $45.01^\circ$ | ① 触发 `boundary_ambiguous=True`；② `miss=0.0, spur_dim=0, ambiguous=False`；③ `miss=1.0, spur_dim=1, ambiguous=False`（若某设备/dtype 无法可靠区分，记录实测值，绝不放宽阈值强行通过） |
| 10a | **非法形状拒绝测试** | 行数不等或 1D/3D 张量 | 必须抛出 **`INVALID_SHAPE`** |
| 10b | **非有限数拒绝测试** | 含 `NaN` 或 `Inf` 矩阵 | 必须抛出 **`NON_FINITE_INPUT`** |
| 10c | **非正交矩阵拒绝测试** | `[2 e_1]` 或 `[e_1, (e_1+e_2)/\sqrt{2}]` | 必须抛出 **`INVALID_NON_ORTHONORMAL_INPUT`** |
| 11a | **合法正交输入真实能量计算** | 场景 1/2 合法列正交输入 | `raw_uncovered_gt_energy` 与 `raw_spurious_subspace_energy` 与解析值误差 `<1e-12` (FP64) / `<1e-6` (FP32) |
| 11b | **边界处理函数轻微越界直测** | 直接输入 FP32 轻微越界 `raw = -1e-7 / 1.0+1e-7` | 保留 `raw_*`，展示值 `clipped_* = 0.0 / 1.0`，无异常 |
| 11c | **边界处理函数明显越界拦截** | 直接输入明显越界 `raw = -0.05` 或 `k_det + 0.05` | **必须抛出 `NUMERIC_BOUND_VIOLATION`**，严禁静默裁剪 |

4. **重复级统计推断**：每次重复 $r \in \{1,\dots,50\}$ 为唯一独立统计单位；5 项指标（`subspace_miss_fraction`、`uncovered_gt_energy`、`spurious_subspace_dim`、`spurious_subspace_energy`、`rank_deficit_fraction`）报告 50 次重复分布及**重复级 Bootstrap 95% CI（$B=2000$）**；**Wilson Score 95% CI** 仅用于 $N_{\text{rep}}=50$ 试次级二值独立事件（`0/50` 上界 `7.13%`）。

---

## 三、WP1 / WP2 / WP3 / strict / B-matched 专项单元测试清单

- `test_wp1_a_proj_only_isolation`、`test_wp2_layer_partition_disjoint_complete`、`test_wp2_b_matched_sum_math`、`test_wp3_strict_vs_agso_inf_equiv`、`test_wp3_svd_raw_vs_norm_isolation`。
