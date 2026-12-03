# Phase 2.3 完整实验预注册方案（`PHASE_2_3_PREREGISTRATION.md`）

* **预注册状态**：**仅设计方案与验收规范，当前严禁修改训练源码、严禁启动正式 Kaggle GPU 实验**。
* **关联测试规范**：完整冻结前自动化测试、独立统计敏感性测试与 GPU 冒烟测试详规范见独立文档 `PHASE_2_3_PREFREEZE_TESTS.md`。

---

## 一、统一实验基座与随机种子冻结协议（计划在冻结脚本中实现）

> **实现状态声明**：当前仓库 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` **尚未实现**下述 NumPy 种子、cuDNN 确定性开关及新增诊断采集；本节新增控制项均属 **Phase 2.3 冻结前待开发计划**。

1. **单一冻结代码版本**：基于 `train_loop4.py` 清理死代码（L493–499）、修复 `SubspaceBank` 数值可靠性缺陷（见第 3.3 节）并实现第四节计划扩展，通过 `PHASE_2_3_PREFREEZE_TESTS.md` 全部测试后打 Git Tag（如 `v2.3-frozen`），所有正式实验共用同一冻结版本。
2. **统一数据与任务顺序**：`T1 (twitter-financial-news-sentiment, 400/120) -> T2 (ARC-Challenge, 400/120) -> T3 (GSM8K, 400/80) -> T4 (AGNews, 400/120)` 及 `HeldOut: MMLU (160)`；训练超参锁定 `r=16, alpha=32, dropout=0.05, lr=2e-4, wd=0.01, epochs=2, bs=4x4, max_len=384`，学习率调度器为 `get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(2, total_steps // 10), num_training_steps=total_steps)`。
3. **随机种子冻结协议（计划实现）**：
   * 固定 Python `random.seed(seed)`、NumPy `np.random.seed(seed)`、PyTorch CPU `torch.manual_seed(seed)`、PyTorch CUDA `torch.cuda.manual_seed_all(seed)`；每 epoch 使用隔离 RNG `Random(run_seed + t_idx * 100 + epoch).shuffle(train_data)`。
   * 设置 `torch.backends.cudnn.deterministic = True` 与 `torch.backends.cudnn.benchmark = False`。
   * 保留 `Data_Split_Seed=42` 与 `Train_Seed ∈ {42, 1024, 2026}` 分离：**所有训练种子共用 `Data_Split_Seed=42`，因此本轮实验主要评估训练随机性，不代表不同数据划分下的泛化能力**。
   * **GPU 非完全确定性声明**：上述设置**不能保证所有 GPU 算子完全确定性**（CUDA `atomicAdd`、cuBLAS 并发归约、SDPA/FlashAttention 反向内核仍可能引入微小非确定性）。
   * **`Seed_Implementation` 记录规范（Phase 2.3 新实验）**：`Data_Split_Seed=42; Train_Seed={seed}; seeded=[python,numpy,torch_cpu,torch_cuda]; epoch_shuffle=Random(seed+100*t+ep); cudnn_deterministic=True; cudnn_benchmark=False; full_gpu_determinism=NOT_GUARANTEED`。

---

## 二、解决 WP2 层范围与惩罚强度混杂的实验设计

### 2.1 真实源码核验与两个独立科学问题
经核查全部 4 个历史脚本（含 `train_loop4.py` L474），`b_reg` 的真实实现为**未归一化平方和**：
$$\mathcal{L}_{B,\text{raw\_sum}}(S) = \sum_{n \in S} \left\| B_n - B_{n,\text{prev}} \right\|_F^2$$
- **科学问题 A（实际策略效果对比）**：在保持未归一化原始求和 `raw_sum` 与 $\lambda_B=0.05$ 不变下，将 $B$-anchor 限制到中层会对实际性能产生何种影响？
- **科学问题 B（匹配总惩罚规模下的层位置效应）**：在尽可能控制参与惩罚的参数量/层数差异的条件下，$B$-anchor 的层位置本身是否影响结果？

### 2.2 独立归一化变体设计（保留原始默认定义不变）
新增**独立变体参数 `b_norm_mode ∈ {"raw_sum", "layer_matched_sum"}`**（默认严格锁定 `"raw_sum"`）：
$$\mathcal{L}_{B,\text{matched}}(S) = \frac{L}{|S|} \sum_{n \in S} \left\| B_n - B_{n,\text{prev}} \right\|_F^2$$
- **`G2-MidB-Raw`**：`b_norm_mode="raw_sum"`, $\lambda_B = 0.05$（单中层有效权重 $0.05$）→ 回答科学问题 A。
- **`G2-MidB-Matched`**：`b_norm_mode="layer_matched_sum"`, $\lambda_B = 0.05$（单中层有效权重 $\lambda_B^{\text{eff}} = \frac{28}{14} \times 0.05 = 0.10$）→ 回答科学问题 B。
- **诚实局限声明**：因各层梯度范数随深度天然不同，**不宣称不同层范围的实际运行时梯度强度完全匹配**。WP2 共 5 runs（`56.1 min`），正式总预算保持 **36 runs / `373.3 min (~6.22 h)`**。

---

## 三、`strict` 模式与诊断指标的正式数学与统计定义

### 3.1 `strict` 模式接口抉择（核验 `train_loop4.py` L159–170）
`selective_mode="strict"` 提前返回并跳过 `conflict_ratios`（不会自动得到 `gate_ratio=1.0`）；WP3 统一采用 **`selective_mode="agso", tau=float("inf")`** 作为严格正交投影基线，既与 `"strict"` 数值等价又正常记录 `gate_ratio = 1.0` 与 $R_{\text{removed}}$。

### 3.2 $R_{\text{removed}}$ 计算与分层聚合规则
$$R_{\text{removed}}^{(s)} = \begin{cases} 0.0, & \text{if } \sum_{l \in S_A, m \in \mathcal{M}} \|G_{s,l,m}\|_F^2 = 0 \\ \dfrac{\sum_{l \in S_A} \sum_{m \in \mathcal{M}} \|G_{s,l,m} - \tilde{G}_{s,l,m}\|_F^2}{\sum_{l \in S_A} \sum_{m \in \mathcal{M}} \|G_{s,l,m}\|_F^2 + \varepsilon}, & \text{otherwise} \end{cases}, \quad \varepsilon = 10^{-12}$$
跨步骤按有效优化步序列 $\mathcal{S}_t$ 报告 `mean`、`P50`、`P90`、`P99` 与 `max`。

### 3.3 `SubspaceBank` 浮点可靠性规范（`F0`）、弱新方向分析与共享奇异值子空间指标体系

#### A. FP32 `tiny` / `subnormal` / `underflow` 精确核算与 `F0` 五类输入规范（本轮不修改源码）
- **精确 IEEE 754 理论标尺（仅适用于单元素平方，严禁推广为所有矩阵范数的普遍区间）**：
  - 最小正正规数 `tiny` $= 2^{-126} \approx 1.1755 \times 10^{-38}$，平方根参考尺度 $\sqrt{2^{-126}} = 2^{-63} \approx \mathbf{1.0842 \times 10^{-19}}$；
  - 最小正非正规数 $2^{-149} \approx 1.4013 \times 10^{-45}$，平方根参考尺度 $\sqrt{2^{-149}} = 2^{-74.5} \approx \mathbf{3.7434 \times 10^{-23}}$；
  - 多元素逐元素平方舍入为零阈值 $|v_j| < \sqrt{2^{-150}} \approx 2.6470\times 10^{-23}$；理论范围与 CUDA FTZ 设备实测范围分开表述。
- **五类输入处理规范（基于 `new_energy = torch.sum(new_vecs ** 2)`）**：
  1. `NaN`/`Inf`（含平方和上溢）→ 拒绝更新、保留 $U_{\text{old}}$、记录 `non_finite_subspace_input=True`；
  2. 精确零（`all(new_vecs == 0)`）→ 直接返回（空历史不建基；非空历史保留 $U_{\text{old}}$）；
  3. 真正舍入为零下溢（`any(new_vecs != 0)` 但 `new_energy == 0.0`）→ 安全返回并记录 `true_underflow_warning=True`；
  4. 非正规数能量（`0 < new_energy < tiny`）→ 作为**数值可靠性策略**主动跳过；
  5. 正规非零能量（`new_energy >= tiny` 且有限）→ 正常执行 SVD 并采用**纯信号能量归一化** $\sum_{j=1}^k \sigma_j^2 / \sum_{j=1}^q \sigma_j^2$。

#### B. 历史基能量掩盖弱新方向问题（维持四类备选方案中性对比）
当 $U_{\text{old}}$ 含 20 个正交方向（能量 `20.0`）、新任务含 1 个正交方向幅度 $10^{-7}$（能量 $10^{-14}$）时，统一 95% 累积能量截断不会保留该弱方向（`novel_a_subspace_coverage = 0.0`），属策略设计取舍而非数值不稳定。四类备选方案维持中性对比，不擅自替换 `raw` 默认实现。

#### C. 共享奇异值子空间指标体系、错误分类与数值边界规范（与测试规范完全一致）
1. **三类概念严格区分**：LAPACK `xGESVD` 后向稳定性（参考尺度）$\ne$ PyTorch `matrix_rank` 启发式经验默认 tolerance（绝非 SVD 实际误差上界）$\ne$ 实际 FP32 投影残差。
2. **统一测试网格**：$\delta \in \{10^{-7}, 10^{-6}\text{ (provisional)}, 10^{-5}, 10^{-4}, 10^{-3}\}$；已知夹角 $\theta \in \{0.01^\circ, 0.1^\circ, 1^\circ, 10^\circ, 90^\circ\}$ 对应 $\sin(\theta) \in \{1.745\times 10^{-4}, 1.745\times 10^{-3}, 1.745\times 10^{-2}, 1.736\times 10^{-1}, 1.0\}$；主指标采用无阈值依赖的 `novel_a_subspace_coverage`（兼容别名 `retention_new`）与 `hist_subspace_retention`。
3. **四类错误类型与正交性容差校准原则（绝不静默接受或隐式正交化）**：
   - **`INVALID_SHAPE`**：非 2D、行数 $d_{\text{in}}$ 不一致或形状非法；
   - **`NON_FINITE_INPUT`**：输入含 `NaN` 或 `Inf`；
   - **`INVALID_NON_ORTHONORMAL_INPUT`**：非空矩阵列正交误差 `||X.T @ X - I||_F > tol_orth`。继续保留暂定容差 FP64 `1e-11` / FP32 `1e-5`（**`provisional`，在实际校准数据产生前绝不宣称已验证**）；校准网格覆盖 `d_in ∈ {64, 1536, 8960}` × `k_cols ∈ {1, 4, 20, 64}` × `dtype ∈ {FP64, FP32}` × `CPU 与可用 CUDA 设备`，完整记录 `||X.T@X-I||_F`、`max_abs(X.T@X-I)`、`dtype`、形状及 PyTorch/CUDA/BLAS/LAPACK 版本；若固定阈值表现不合理，先报告实测数据与原因，绝不随意放宽；
   - **`NUMERIC_BOUND_VIOLATION`**：连续能量指标越出理论范围且越界幅度超过 $\tau_{\text{clip}}$。
4. **45° 边界的共享奇异值定义与三层分类概念区分**：
   - 令 $p = \min(m_{\text{true}}, k_{\text{det}})$，仅对 $M = Q_{\perp}^\top U_{\text{det}} \in \mathbb{R}^{m_{\text{true}} \times k_{\text{det}}}$ 执行**一次共享 SVD** 得 $p$ 个奇异值 $\sigma_1 \ge \dots \ge \sigma_p \ge 0$（$p=0$ 时为空集），使用同一阈值 $\gamma = 1/\sqrt{2}$ *(provisional)* 定义 `subspace_miss_fraction` 与 `spurious_subspace_dim`：
     $$m_{\text{cov}} = \text{count}\!\left(\sigma_i \ge \frac{1}{\sqrt{2}}\right), \qquad \text{spurious\_subspace\_dim} = (k_{\text{det}} - p) + \text{count}\!\left(\sigma_i < \frac{1}{\sqrt{2}}\right) = k_{\text{det}} - m_{\text{cov}}$$
     $$\text{subspace\_miss\_fraction} = \begin{cases} \text{N/A}, & m_{\text{true}} = 0 \\ 1.0, & m_{\text{true}} > 0 \text{ 且 } k_{\text{det}} = 0 \\ 1 - m_{\text{cov}} / m_{\text{true}}, & \text{otherwise} \end{cases}$$
   - **三层概念严格区分**：
     1. **`raw_classification`**：严格依据实际浮点计算得到的 $\hat{\sigma}_i$ 与固定阈值 $1/\sqrt{2}$ 进行分类；
     2. **`boundary_ambiguous`**：当存在 $|\hat{\sigma}_i - 1/\sqrt{2}| \le \text{tol}_{\text{bnd}}$（FP64 `1e-12` / FP32 `1e-5` *provisional*）时置为 `True`，仅提示对浮点扰动敏感，**绝不隐式改变 `raw_classification`**；
     3. **`theoretical_boundary_expectation`**：解析构造下的精确数学预期。
     **核心说明**：共享 SVD 解决的是**两个独立 SVD 之间的浮点判定不一致**（恒满足 `m_cov + spurious_subspace_dim == k_det`），但**不保证浮点计算结果一定与精确数学边界相同**。
   - **`spurious_subspace_dim` 的准确语义边界（保持原字段名与公式不变）**：准确定义为 **“45° 主夹角阈值下，检出子空间中被判定为污染的维度数量”**。它**不是**实际噪声方向的真实数量、**不是**无条件成立的错误子空间维数、也**不是**算法产生的独立错误方向数量（论文展示层如需要可加注说明，日志字段名维持 `spurious_subspace_dim`）。
   - **不同指标同时非零的解析说明（60° 一维反例）**：设 $m_{\text{true}}=1, k_{\text{det}}=1$ 且两一维子空间夹角为 $60^\circ$（$\cos 60^\circ = 0.5 < 1/\sqrt{2}$），则理论结果为 `subspace_miss_fraction = 1.0`、`spurious_subspace_dim = 1`、`rank_deficit_fraction = 0.0`、`uncovered_gt_energy = 0.75`、`spurious_subspace_energy = 0.75`。这并不矛盾：`subspace_miss_fraction` 度量真实子空间未被充分覆盖的比例，`spurious_subspace_dim` 度量检出子空间中超过 45° 阈值的污染维度，后者不是前者的补集。**严禁将这几个指标简单相加作为总错误率，也不得宣称它们是互斥的错误事件**；恒等式 `m_cov + spurious_subspace_dim = k_det` 仅作用于检出子空间维度分类，不意味着 `subspace_miss_fraction` 与 `spurious_subspace_dim` 互斥。
   - **低秩投影与连续能量边界**：严禁构造 `torch.eye(d_in)`，复用 $M$ 以 **`N = U_det - Q_perp @ M`** 计算 `spurious_subspace_energy = ||N||_F^2`（不再二次 SVD）与 `uncovered_gt_energy = 1 - ||M||_F^2 / m_true` 及 `rank_deficit_fraction = max(0, m_true - k_det) / m_true`。强制保存原始未裁剪值 `raw_*`；仅越界 $\le \tau_{\text{clip}}$ 时输出裁剪展示值，超容差抛 `NUMERIC_BOUND_VIOLATION`。
5. **重复级统计推断**：每次重复 $r \in \{1,\dots,50\}$ 为唯一独立统计单位；连续与维度指标采用**重复级 Bootstrap 95% CI（$B=2000$）**；Wilson Score 95% CI 仅用于 $N_{\text{rep}}=50$ 试次级二值独立事件（`0/50` 上界 `7.13%`）。

### 3.4 GSM8K 格式解析失败率正式定义（对齐 `train_loop4.py` L333–342）
对齐主正则 `r"####\s*([-+]?\d[\d,\.]*)"` 与数字回退 `re.findall`，以 `N = len(samples) = 80` 为分母报告 `strict_hash_failure_rate` 与 `total_extraction_failure_rate`，并保存全部 80 条原始 `pred_txt`。

---

## 四、代码实现需求清单（`F0`–`F6` — 本轮不修改源码）

| 编号 | 计划功能 | 是否改变训练算法/结果 | 关键约束 |
|---|---|---|---|
| **F0** | 清理 L493–499 死代码 + 五类输入浮点可靠性规范 + 种子冻结协议 + 配置哈希 | **改变退化边界与可能轻微改变轨迹** | 精确区分零/下溢/非正规数/`NaN`/`Inf`，不引入新绝对幅度阈值 |
| **F1** | `a_proj_only` 独立变体 | **改变算法与结果** | 禁用 `b_reg` 与 `prev_b_snapshots`，保留中层 `lora_A` 更新与投影 |
| **F2** | `a_proj_layers` / `b_anchor_layers` 独立参数化 + `b_norm_mode` | **改变算法与结果**（非默认配置时） | 支持 `none/all/shallow/mid/deep` 与 `raw_sum/layer_matched_sum`；默认锁定 `mid / all / raw_sum` |
| **F3** | `norm_svd`（`svd_mode="norm_cols"`）独立变体 | **改变算法与结果**（仅 `"norm_cols"` 时） | 默认 `"raw"`，严禁静默替换 |
| **F4** | $\tau$ 扫描透传（`agso` + `+inf` 兼容） | **改变算法与结果** | 支持 `tau=float("inf")` 作为 strict 基线 |
| **F5** | 全套诊断采集（`R_removed`、显存、CUDA 同步投影耗时、$A_t$ 谱、`novel_a_subspace_coverage` / $\Delta k_{\text{add}}(\delta)$ / `hist_subspace_retention`、全量生成文本） | **纯诊断采集（不改变张量数值与 RNG）** | 均在 `@torch.no_grad()` 内完成 |
| **F6** | WP5 可选增强（`self_anchor` 样例采集 + 多分支 `O-LoRA`/`EWC`） | **改变算法与结果** | 仅 P2 可选组使用 |

---

## 五、预注册正式实验矩阵与三层独立测试预算（正式预算保持 36 runs / 373.3 min）

- **WP1（P0, 12 runs, `134.7m`）**：`G1-Seq` (3) + `G1-Bonly` (3) + `G1-Aonly` (3) + `G1-AGSO` (3)，Qwen2.5-1.5B, seeds `42,1024,2026`。
- **WP2（P0, 5 runs, `56.1m`）**：`G2-All` (1) + `G2-Shallow` (1) + `G2-Mid` (复用 `G1-AGSO s42`, 0) + `G2-Deep` (1) + `G2-MidB-Raw` (1, 问题 A) + `G2-MidB-Matched` (1, 问题 B)。
- **WP3（P1, 6 runs, `67.2m`）**：`G3-Tau-Scan` (4: `agso(+inf)`, `0.0`, `-0.05`, `-0.30`；`-0.15` 复用 `G1-AGSO s42`) + `G3-NormSVD` (2: `norm_cols` 配 `0.0, -0.15`)。
- **WP4（P1, 10 runs, `79.0m`）**：SmolLM2-1.7B `seq_lora` (3) + `b_anchor_only` (3) + `a_proj_only` (1, s42) + `mid_agso_lora` (3)。
- **WP5（P2, 3 runs, `36.3m`）**：`G5-SelfAnchor-Diag` (1) + `G5-Fair-OLoRA / EWC` (2)。
- **正式总预算**：**36 runs / `373.3 min (~6.22 h)`**（P0 `190.8m`、P1 `146.2m`、P2 `36.3m`）。
- **三层独立测试预算（非正式，均不计入 36 runs）**：
  1. **快速 CPU 单元测试**：`< 2 min` CPU；
  2. **独立统计敏感性测试套件**（3 维度 × 9 情景 × 50 重复 = **1,350 次重复**，2,250 次 FP64 QR，1,350 次 FP32 SVD，Bootstrap 2,000 次）：`~2.5–7 min` CPU（或 `< 1 min` GPU）；
  3. **T4 GPU 冒烟测试**（`T1->T2` 1 次）：`~2.5 min` T4 GPU。

> **执行闸门**：完成本轮文档修订与只读核验后立即停止，等待独立审核；不进入 `F0`–`F6` 代码实现或 GPU 实验阶段。