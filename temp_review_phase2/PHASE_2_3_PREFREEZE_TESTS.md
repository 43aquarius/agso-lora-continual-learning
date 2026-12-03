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

### 2.1 已知夹角 Ground Truth 精确构造方法与 FP64 QR 门禁
1. 在 **FP64** 下采样随机高斯矩阵 $Z \in \mathbb{R}^{d_{\text{in}} \times (k_{\text{old}} + m_{\text{true}})}$（$k_{\text{old}} = 20, m_{\text{true}} = 4$），执行 Householder QR 得 $Q = [Q_{\text{old}}, Q_{\perp}]$。
2. **FP64 QR 正交误差实测门禁**：记录 `||Q.T @ Q - I||_F`、`max_abs(Q.T @ Q - I)`、`(d_in, k_cols)`、`dtype`、`CPU/GPU` 与 PyTorch/BLAS 版本；暂定门禁 `max_abs <= 1e-12` 且 `||Q.T @ Q - I||_F <= 1e-11` *(provisional)*，超标即标 `CONSTRUCTION_FAILED` 并剔除。
3. **已知夹角旋转构造**：仅对旋转方向矩阵 $U_{\text{rot}} = \cos(\theta) Q_{\text{old}, 1:m} + \sin(\theta) Q_{\perp}$ 执行 QR 得 $U_t$（严禁把 $Q_{\text{old}}$ 拼入 QR），对 $\theta \in \{90^\circ, 10^\circ, 1^\circ, 0.1^\circ, 0.01^\circ\}$ 分别比对并记录理论值 $\sin(\theta)$、FP64 构造实测值与 FP32 投影实测值及误差。

### 2.2 重复次数、9 情景与独立预算核算
- **统一阈值网格（与 `PHASE_2_3_PREREGISTRATION.md` 一致）**：$\delta \in \{10^{-7}, 10^{-6}\text{ (provisional)}, 10^{-5}, 10^{-4}, 10^{-3}\}$。
- **维度与 9 情景**：3 维度 $d_{\text{in}} \in \{64, 1536, 8960\}$ × 9 情景 × 50 重复 = **1,350 次重复**（**2,250 次 FP64 QR**，**1,350 次 FP32 SVD**，Bootstrap **2,000 次**，独立预算 `~2.5–7 min` CPU / `< 1 min` GPU）。

### 2.3 基底无关子空间指标实现约束、11 项解析与边界测试及统计推断
1. **输入前置校验与低秩实现约束**：
   - `Q_perp`（`d_in × m_true`）与 `U_det`（`d_in × k_det`）行数必须一致且非空时满足列正交性 `||X.T @ X - I||_F <= tol_orth`（FP64 暂定 `1e-11`，FP32 暂定 `1e-5` *provisional*）；违规立即抛出 `ValueError`（`INVALID_NON_ORTHONORMAL_INPUT`），绝不静默接受或隐式 QR 正交化。
   - **禁止显式构造 `torch.eye(d_in)`**，必须按 `M = Q_perp.T @ U_det`、`N = U_det - Q_perp @ M`（`m_true=0` 时 `N = U_det`）计算。
   - **45° 互补边界**：`subspace_miss_fraction` 采用 $\sigma_i(M) \ge 1/\sqrt{2}$（$\phi_i \le 45^\circ$），`spurious_subspace_dim` 采用 $\sigma_i(N) > 1/\sqrt{2}$（$\phi_i > 45^\circ$），确保恰好 $45^\circ$ 在精确算术下互斥完备。
   - **连续能量边界规范**：强制保存原始未裁剪值 `raw_uncovered_gt_energy` 与 `raw_spurious_subspace_energy`；仅在越界幅度 $\le \tau_{\text{clip}}$（FP64 `1e-12` / FP32 `1e-5` *provisional*）时允许输出裁剪展示值，超容差立即报 `NUMERIC_BOUND_VIOLATION`。
2. **8 项核心解析测试 + 3 项新增边界与前置校验测试（全部必须断言精确解析值/异常）**：

| # | 解析与边界测试场景 | 精确构造输入 | 预期解析值（`miss` / `uncov_E` / `spur_dim` / `spur_E` / `rank_def`） |
|---|---|---|---|
| 1 | **1 检出方向覆盖 2 真实方向反例** | $Q_{\perp}=[e_1, e_2], U_{\text{det}}=[(e_1+e_2)/\sqrt{2}]$ | `0.5` / `0.5` / `0` / `0.0` / `0.5` |
| 2 | **1 真实 + 1 伪方向** | $Q_{\perp}=[e_1], U_{\text{det}}=[e_1, e_5]$ | `0.0` / `0.0` / `1` / `1.0` / `0.0` |
| 3 | **对 $U_{\text{det}}$ 任意正交旋转（含 45°）** | 场景 2 施加 $U_{\text{det}}' = U_{\text{det}} R_2$ | `0.0` / `0.0` / `1` / `1.0` / `0.0`（与场景 2 一致） |
| 4 | **对 $Q_{\perp}$ 任意正交旋转** | 场景 1 施加 $Q_{\perp}' = Q_{\perp} R_1$ | `0.5` / `0.5` / `0` / `0.0` / `0.5`（与场景 1 一致） |
| 5 | **检出与真实子空间完全相同** | $Q_{\perp}=U_{\text{det}}=[e_1,e_2,e_3,e_4]$ | `0.0` / `0.0` / `0` / `0.0` / `0.0` |
| 6 | **检出与真实子空间完全正交** | $Q_{\perp}=[e_1, e_2], U_{\text{det}}=[e_3, e_4]$ | `1.0` / `1.0` / `2` / `2.0` / `0.0` |
| 7 | **检出维度大于真实维度** | $Q_{\perp}=[e_1, e_2], U_{\text{det}}=[e_1,e_2,e_3,e_4]$ | `0.0` / `0.0` / `2` / `2.0` / `0.0` |
| 8 | **空检出与空真实边界** | ① `k_det=0, m_true=4`；② `m_true=0, k_det=2`；③ 均为空 | ① `1.0/1.0/0/0.0/1.0`；② `N/A/N/A/2/2.0/N/A`；③ `N/A/N/A/0/0.0/N/A` |
| 9 | **恰好 45° 边界及 $\pm 0.01^\circ$ 两侧测试** *(新增)* | $Q_{\perp}=[e_1]$；① $U_{\text{det}}=[(e_1+e_5)/\sqrt{2}]$（45°）；② $44.99^\circ$；③ $45.01^\circ$ | ① 连续 `0.5 / 0.5`，FP64 理论 `miss=0.0, spur_dim=0`（注明浮点边界翻转风险）；② `miss=0.0, spur_dim=0`；③ `miss=1.0, spur_dim=1` |
| 10 | **非正交非法输入拒绝测试** *(新增)* | 非单位/非正交列矩阵 $U_{\text{det}} = [2 e_1]$ 或 $[e_1, (e_1+e_2)/\sqrt{2}]$ | **必须抛出 `ValueError` (`INVALID_NON_ORTHONORMAL_INPUT`)**，禁止静默通过 |
| 11 | **连续能量越界检测与原始值保存测试** *(新增)* | ① 构造 $\le 10^{-6}$ FP32 轻微越界；② 人工注入超容差越界（如 `-0.05`） | ① 保留原始值且裁剪值落于 `[0, 1]`；② **必须触发 `NUMERIC_BOUND_VIOLATION`**，严禁静默裁剪 |

3. **重复级统计推断**：每次重复 $r \in \{1,\dots,50\}$ 为唯一独立统计单位；5 项指标（`subspace_miss_fraction`、`uncovered_gt_energy`、`spurious_subspace_dim`、`spurious_subspace_energy`、`rank_deficit_fraction`）报告 50 次重复分布及**重复级 Bootstrap 95% CI（$B=2000$）**；**Wilson Score 95% CI** 仅用于 $N_{\text{rep}}=50$ 试次级二值独立事件（`0/50` 上界 `7.13%`）。

---

## 三、WP1 / WP2 / WP3 / strict / B-matched 专项单元测试清单

- `test_wp1_a_proj_only_isolation`、`test_wp2_layer_partition_disjoint_complete`、`test_wp2_b_matched_sum_math`、`test_wp3_strict_vs_agso_inf_equiv`、`test_wp3_svd_raw_vs_norm_isolation`。
