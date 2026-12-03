# Phase 2.3 代码冻结前自动化测试与独立统计敏感性测试规范（`PHASE_2_3_PREFREEZE_TESTS.md`）

- **状态声明**：本文件为 **Phase 2.3 测试设计规范**。当前尚未修改训练脚本、**尚未执行任何测试**、尚未启动正式 GPU 实验，不得将计划测试描述为已通过。
- **三层独立测试预算（均不计入正式 36 runs / 373.3 min 预算）**：
  1. **第一层：快速 CPU 单元测试**（测试 1、2、3、4A、4C、5 及第三节单测）：预计 **`< 2 min` CPU**；
  2. **第二层：独立统计敏感性测试套件**（测试 4B：3 维度 × **9 情景** × 50 重复 = **1,350 次重复**，2,250 次 FP64 QR，1,350 次 FP32 SVD，保持完整 50 次重复不缩减）：预计 **`~2.5–7 min` CPU**（或 `< 1 min` GPU），**绝不冒充普通快速单元测试**；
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
- **Z7（真正舍入为零的信号，如元素 $10^{-25} < \sqrt{2^{-150}} \implies \text{new\_vecs}^2 == 0.0$）**：安全返回并记录 `true_underflow_warning=True`（同时测试多元素全为 $10^{-25}$ 的矩阵验证逐元素平方下溢）。
- **Z8（`NaN` / `Inf` 及平方上溢如 $10^{25}$ 输入）**：拒绝更新、保留 $U_{\text{old}}$、记录 `non_finite_subspace_input=True`。
- **Z9（CPU vs CUDA 实测差异对比）**：在 CPU 与 CUDA 上分别运行 Z3/Z6/Z7，分开记录理论范围与设备实测范围（捕捉潜在 CUDA FTZ 差异）。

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
1. 在 **FP64** 下采样随机高斯矩阵 $Z \in \mathbb{R}^{d_{\text{in}} \times (k_{\text{old}} + m_{\text{true}})}$（固定 $k_{\text{old}} = 20, m_{\text{true}} = 4$），执行一次 Householder QR 得 $Q = [Q_{\text{old}}, Q_{\perp}]$。
2. **FP64 QR 正交误差实测门禁**：每次构造实测记录 `||Q.T @ Q - I||_F`、`max_abs(Q.T @ Q - I)`、`(d_in, k_cols)`、`dtype`、`CPU/GPU` 与 PyTorch/BLAS 版本；暂定门禁 `max_abs <= 1e-12` 且 `||Q.T @ Q - I||_F <= 1e-11` *(provisional)*，超标即标 `CONSTRUCTION_FAILED` 并剔除统计。
3. **已知夹角旋转构造（严禁把 $Q_{\text{old}}$ 拼接进第二次 QR）**：
   - 构造 $u_{\text{new}, i} = \cos(\theta)\, q_{\text{old}, i} + \sin(\theta)\, q_{\perp, i}$（$i=1,\dots,m_{\text{true}}$）；因 $U_{\text{rot}}^\top U_{\text{rot}} = I_{m_{\text{true}}}$，**仅对 $U_{\text{rot}}$ 做 QR 得 $U_t \in \mathbb{R}^{d_{\text{in}} \times m_{\text{true}}}$**，满足 $(I - Q_{\text{old}}Q_{\text{old}}^\top)U_t = \sin(\theta) Q_{\perp} D$，其 $m_{\text{true}}$ 个奇异值精确等于 $\sin(\theta)$；
   - 对 $\theta \in \{90^\circ, 10^\circ, 1^\circ, 0.1^\circ, 0.01^\circ\}$ 分别比对并记录**理论值 $\sin(\theta)$**、**FP64 构造实测值**与**FP32 投影实测值**及误差。

### 2.2 重复次数、新增混合情景与独立预算核算
- **统一阈值网格（与 `PHASE_2_3_PREREGISTRATION.md` 一致）**：$\delta \in \{10^{-7}, 10^{-6}\text{ (provisional)}, 10^{-5}, 10^{-4}, 10^{-3}\}$。
- **维度与 9 情景矩阵**（新增情景 9 以检验漏检与伪方向同时存在时的方向匹配能力）：
  - 3 维度 $d_{\text{in}} \in \{64, 1536, 8960\}$ × **9 情景**（① 相同历史 `gt=0` 无扰动；②–⑥ 5 个已知夹角 `gt=4`；⑦–⑧ `gt=0` 加 $\|E\|_2 \in \{10^{-6}, 10^{-5}\}$ 扰动；**⑨ 混合情景：真实夹角 $\theta = 0.01^\circ$ `gt=4` + 人工扰动 $\|E\|_2 = 10^{-5}$**）× **$N_{\text{rep}} = 50$ 次重复** = **1,350 次总重复**（较 8 情景新增 `+150` 次重复）。
- **QR/SVD 次数与独立预算变化**：
  - 3 个无夹角情景（1 次 QR）+ 6 个含夹角情景（2 次 QR）$\implies 3 \times (3 \times 1 + 6 \times 2) \times 50 = \mathbf{2{,}250}$ **次 FP64 QR**（新增 `+300` 次）与 **1,350 次 FP32 SVD**（新增 `+150` 次）；
  - 独立统计敏感性测试预算更新为 **`~2.5–7 min` CPU（或 `< 1 min` GPU）**，不影响正式 36 runs / `373.3 min` 预算。

### 2.3 方向级 `direction_fnr` 与 `rank_deficit_fraction` 统计定义及反例解析测试
1. **严格区分方向级漏检与秩数量差（修复 `max(0, m_true - Δk_add)` 盲区）**：
   - 设超过阈值 $\delta$ 的检出左奇异向量为 $U_{\text{det}}^{(r)}(\delta) \in \mathbb{R}^{d_{\text{in}} \times \Delta k_{\text{add}}^{(r)}(\delta)}$。
   - **方向级漏检率 `direction_fnr`**（基于已知 $Q_{\perp}$ 的旋转不变子空间投影匹配，匹配阈值 $\gamma_{\text{match}} = 0.5$ *provisional*，对应夹角 $\le 45^\circ$）：
     $$\text{direction\_fnr}^{(r)}(\delta) = \frac{1}{m_{\text{true}}}\sum_{j=1}^{m_{\text{true}}} \mathbb{I}\!\left[ \| (U_{\text{det}}^{(r)}(\delta))^\top q_{\perp, j} \|_2^2 < 0.5 \right]$$
     *边界处理*：`Δk_add == 0` 时所有投影能量为 `0` $\implies$ `direction_fnr = 1.0`；`m_true == 0` 时 `direction_fnr = N/A`。同步记录连续指标 `uncovered_gt_energy = 1 - ||U_det^T Q_perp||_F^2 / m_true` 与伪检出方向数 `spurious_fp_count`（$\|Q_{\perp}^\top u_i\|_2^2 < 0.5$ 的列数）。
   - **秩缺失比例 `rank_deficit_fraction`**：
     $$\text{rank\_deficit\_fraction}^{(r)}(\delta) = \frac{\max(0, m_{\text{true}} - \Delta k_{\text{add}}^{(r)}(\delta))}{m_{\text{true}}}$$
     （明确仅表示秩数量缺失比例，绝不包装为方向级 FNR。）
   - **必过反例解析测试（`test_direction_fnr_vs_rank_deficit_oracle`）**：人工构造 $m_{\text{true}}=4$（$Q_{\perp} = [e_1, e_2, e_3, e_4]$），设检出矩阵 $U_{\text{det}} = [e_1, e_2, e_5, e_6]$（捕获 2 个真实方向、漏检 2 个、同时检出 2 个正交伪方向）→ 预期 **`rank_deficit_fraction == 0.0`**，但 **`direction_fnr == 0.5`**、`uncovered_gt_energy == 0.5`、`spurious_fp_count == 2`；另测退化旋转 $U_{\text{det}}' = U_{\text{det}} R$（任意 $4\times 4$ 正交矩阵 $R$）验证 `direction_fnr` 严格保持 `0.5`（旋转不变性）。
2. **重复级统计推断与有限样本边界**：
   - 以每次重复 $r \in \{1, \dots, 50\}$ 为独立统计单位，严禁假设同一矩阵内多个方向独立；
   - `direction_fnr`、`rank_deficit_fraction` 与平均伪方向数均报告 50 次重复分布（`mean, std, median, IQR, min, max`）及**重复级非参数 Bootstrap 95% CI**（$B=2000$）；
   - **Wilson Score 95% CI** 仅用于分母明确为 $N_{\text{rep}}=50$ 的试次级二值独立事件：`has_fp_r = I[Δk_add^(r)(δ) > 0]`（`gt=0` 情景）与 `has_fn_r = I[direction_fnr^(r)(δ) > 0]`（`gt=4` 情景）；
   - 明示 **`0/50` 误报的 95% Wilson 上界仍为 `7.13%`**，不能证明真实误报率极低。

---

## 三、WP1 / WP2 / WP3 / strict / B-matched 专项单元测试清单

- `test_wp1_a_proj_only_isolation`、`test_wp2_layer_partition_disjoint_complete`、`test_wp2_b_matched_sum_math`、`test_wp3_strict_vs_agso_inf_equiv`、`test_wp3_svd_raw_vs_norm_isolation`。
