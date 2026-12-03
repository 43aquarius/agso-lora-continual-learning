# Phase 2.3 完整实验预注册方案（`PHASE_2_3_PREREGISTRATION.md`）

* **预注册状态**：**仅设计方案与验收规范，当前严禁修改训练源码、严禁启动正式 Kaggle GPU 实验**。
* **关联测试规范**：完整冻结前自动化测试与 GPU 冒烟测试详规范见独立文档 `PHASE_2_3_PREFREEZE_TESTS.md`。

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

### 3.3 `SubspaceBank` 浮点可靠性规范（`F0`）、弱新方向分析与 $\Delta k_{\text{add}}$ 统计设计

#### A. FP32 `tiny` / `subnormal` / `underflow` 概念纠正与 `F0` 五类输入处理规范（本轮不修改源码）
- **概念纠正**：`torch.finfo(torch.float32).tiny`（$\approx 1.1755 \times 10^{-38}$）是 **FP32 最小正正规数（smallest positive normal）**，并非最小可表示正数；FP32 在 $(0, \text{tiny})$ 之间还存在**非正规数（subnormal）**，最小正非正规数约为 $1.4013 \times 10^{-45}$。通过 `new_energy = torch.sum(new_vecs ** 2)` 计算平方和时，可能出现非正规数、真正舍入为零的下溢、上溢为 `Inf` 或 `NaN`，**不得将所有 `new_energy <= tiny` 的非零信号统称为已发生下溢**。
- **五类输入处理规范（不引入新的任意绝对幅度阈值）**：
  1. **`NaN` / `Inf` 异常输入（含平方和上溢为 `Inf`）**：执行 `not torch.isfinite(new_vecs).all() or not torch.isfinite(new_energy)` 检查；触发时**拒绝更新 `SubspaceBank`**（原样保留 $U_{\text{old}}$），记录 `non_finite_subspace_input=True`（严格测试模式下抛出异常），防止 SVD 崩溃或污染历史基。
  2. **精确零输入（`torch.all(new_vecs == 0)` $\implies$ `new_energy == 0.0`）**：直接返回（空历史基时不创建任何基向量；非空历史基时原样保留 $U_{\text{old}}$，不重做 95% 截断）。
  3. **真正舍入为零的下溢能量（`torch.any(new_vecs != 0)` 但 `new_energy == 0.0`，例如元素 $\sim 10^{-25} \implies (10^{-25})^2 \to 0.0$）**：同精确零安全返回，不创建虚假基，同时记录 `true_underflow_warning=True`。
  4. **非正规数能量（`0.0 < new_energy < finfo(float32).tiny`）**：**主动丢弃并安全返回**。明确声明：此举是**数值可靠性策略**（避免 FP32 subnormal 精度退化及部分 CUDA FTZ 模式下 CPU/GPU 行为分歧），**而非数学上必然的下溢**；该策略可能丢失的信号范围为 $\|V_{\text{new}}\|_F \in (\sim 1.18\times 10^{-23}, \sim 1.08\times 10^{-19})$（注意此时 `new_vecs` 本身仍处于正规数范围）。
  5. **正规非零能量（`new_energy >= finfo(float32).tiny` 且有限）**：正常执行 SVD 并采用**纯信号能量归一化** $\sum_{j=1}^k \sigma_j^2 / \sum_{j=1}^q \sigma_j^2$（移除固定 `+ 1e-12` 偏置）；空历史基下可配合相对机器精度参考尺度 $\sqrt{\min(d_{\text{in}}, k+r)}\cdot \epsilon_{\text{fp32}}\cdot \sigma_1$ 过滤秩亏浮点尾差。

#### B. 历史基能量掩盖弱新方向问题（场景分析与四类方案中性对比）
当 $U_{\text{old}}$ 含 20 个正交方向（能量 `20.0`）、新任务含 1 个正交方向幅度 $10^{-7}$（能量 $10^{-14}$）时，统一 95% 累积能量截断不会保留该弱方向（`novel_a_subspace_coverage = 0.0`），这属于**统一 95% 能量截断策略本身的设计取舍**，而非数值不稳定。四类备选方案（① 维持 `raw` 统一截断；② 保护 $U_{\text{old}}$ 后单独评估 $V_{\perp}$；③ 历史与新方向分组配额；④ WP3 `G3-NormSVD` 列归一化）的开销与副作用对比维持不变，本轮不擅自替换 `raw` 默认实现，也不得将子空间覆盖率解释为模型知识保留率。

#### C. 严格区分 SVD 后向稳定性、数值秩判据与实际投影残差，及 $\Delta k_{\text{add}}$ 统计设计
1. **三类概念严格区分（不得将 `matrix_rank` 默认 tolerance 说成 SVD 实际误差上界）**：
   - **算法后向稳定性（LAPACK `xGESVD`）**：在无溢出/下溢的 IEEE 754 浮点条件下，数值 SVD 满足 $\hat{U}\hat{\Sigma}\hat{V}^\top = M + \Delta M$，其中 $\|\Delta M\|_2 \le p(m, n)\,\epsilon_{\text{mach}}\,\|M\|_2$（$p(m, n)$ 为依赖具体实现与维度的温和多项式因子），奇异值误差满足 $|\hat{\sigma}_i - \sigma_i| \le \|\Delta M\|_2$。该性质不给出常数系数为 1 的具体上界，仅作**参考尺度**。
   - **数值秩判据（如 PyTorch `matrix_rank` 默认 $\max(m, n)\cdot\epsilon_{\text{mach}}\cdot\sigma_1$）**：这是线性代数库用于区分零/非零奇异值的**启发式经验判据**，**绝非 SVD 算法的实际误差上界**。
   - **实际投影残差**：$U_{\text{add,raw}} = (I - U_{\text{old}}U_{\text{old}}^\top)U_t$ 在 FP32 长内积与基轻微非正交下产生的经验残差，须通过合成敏感性测试实测统计分布。
2. **真实新方向夹角 $\theta$ 与检测阈值网格的科学关系**：
   因 $\sigma_i(U_{\text{add,raw}}) = \sin(\theta_i)$，统一测试网格 $\delta \in \{10^{-7}, 10^{-6}\text{ (provisional)}, 10^{-5}, 10^{-4}, 10^{-3}\}$（与 `PHASE_2_3_PREFREEZE_TESTS.md` 完全一致）下各夹角的理想信号强度如下：
   - $\theta = 0.01^\circ \implies \sin(\theta) \approx \mathbf{1.745 \times 10^{-4}}$：在 $\delta \le 10^{-4}$ 可检出，但在 $\delta = 10^{-3}$ 下必然**漏报（False Negative）**；
   - $\theta = 0.1^\circ \implies \sin(\theta) \approx \mathbf{1.745 \times 10^{-3}}$：在全部 $\delta \le 10^{-3}$ 可检出；
   - $\theta = 1^\circ \implies \sin(\theta) \approx \mathbf{1.745 \times 10^{-2}}$、$\theta = 10^\circ \implies \mathbf{1.736 \times 10^{-1}}$、$\theta = 90^\circ \implies \mathbf{1.0}$：显著高于 FP32 残差量级。
3. **$\Delta k_{\text{add}}(10^{-6})$ 定位与多阈值报告规范**：
   - 保留 $\Delta k_{\text{add}}(10^{-6})$ 为 **`provisional`（暂定）**，不人为改用 `1e-4` 或 `1e-3`；
   - 主报告采用无阈值依赖的 `novel_a_subspace_coverage`（兼容别名 `retention_new`）与 `hist_subspace_retention`；同步报告统一网格 $\delta \in \{10^{-7}, 10^{-6}\text{ (provisional)}, 10^{-5}, 10^{-4}, 10^{-3}\}$ 下的 $\Delta k_{\text{add}}(\delta)$、奇异值谱与 `unstable_transition_band` 标记；严禁利用敏感性测试结果事后调整正式实验数据。

### 3.4 GSM8K 格式解析失败率正式定义（对齐 `train_loop4.py` L333–342）
对齐主正则 `r"####\s*([-+]?\d[\d,\.]*)"` 与数字回退 `re.findall`，以 `N = len(samples) = 80` 为分母报告 `strict_hash_failure_rate` 与 `total_extraction_failure_rate`，并保存全部 80 条原始 `pred_txt`（不单独据此推断格式坍塌）。

---

## 四、代码实现需求清单（`F0`–`F6` — 本轮不修改源码）

| 编号 | 计划功能 | 是否改变训练算法/结果 | 关键约束 |
|---|---|---|---|
| **F0** | 清理 L493–499 死代码 + 五类输入浮点可靠性规范 + 种子冻结协议 + 配置哈希 | **改变退化边界与可能轻微改变轨迹** | 精确区分零/下溢/非正规数/`NaN`/`Inf`，不引入新绝对幅度阈值 |
| **F1** | `a_proj_only` 独立变体 | **改变算法与结果** | 禁用 `b_reg` 与 `prev_b_snapshots`，保留中层 `lora_A` 更新与投影 |
| **F2** | `a_proj_layers` / `b_anchor_layers` 独立参数化 + `b_norm_mode` | **改变算法与结果**（非默认配置时） | 支持 `none/all/shallow/mid/deep` 与 `raw_sum/layer_matched_sum`；默认锁定 `mid / all / raw_sum` |
| **F3** | `norm_svd`（`svd_mode="norm_cols"`）独立变体 | **改变算法与结果**（仅 `"norm_cols"` 时） | 默认 `"raw"`，严禁静默替换 |
| **F4** | $\tau$ 扫描透传（`agso` + `+inf` 兼容） | **改变算法与结果** | 支持 `tau=float("inf")` 作为 strict 基线 |
| **F5** | 全套诊断采集（`R_removed`、显存、CUDA 同步投影耗时、$A_t$ 谱、`novel_a_subspace_coverage` / $\Delta k_{\text{add}}(\delta)$ / 奇异值谱 / 不稳定区间 / `hist_subspace_retention`、全量生成文本） | **纯诊断采集（不改变张量数值与 RNG）** | 均在 `@torch.no_grad()` 内完成 |
| **F6** | WP5 可选增强（`self_anchor` 样例采集 + 多分支 `O-LoRA`/`EWC`） | **改变算法与结果** | 仅 P2 可选组使用 |

---

## 五、预注册正式实验矩阵与预算（保持 36 runs / 373.3 min）

- **WP1（P0, 12 runs, `134.7m`）**：`G1-Seq` (3) + `G1-Bonly` (3) + `G1-Aonly` (3) + `G1-AGSO` (3)，Qwen2.5-1.5B, seeds `42,1024,2026`。
- **WP2（P0, 5 runs, `56.1m`）**：`G2-All` (1) + `G2-Shallow` (1) + `G2-Mid` (复用 `G1-AGSO s42`, 0) + `G2-Deep` (1) + `G2-MidB-Raw` (1, 问题 A) + `G2-MidB-Matched` (1, 问题 B)。
- **WP3（P1, 6 runs, `67.2m`）**：`G3-Tau-Scan` (4: `agso(+inf)`, `0.0`, `-0.05`, `-0.30`；`-0.15` 复用 `G1-AGSO s42`) + `G3-NormSVD` (2: `norm_cols` 配 `0.0, -0.15`)。
- **WP4（P1, 10 runs, `79.0m`）**：SmolLM2-1.7B `seq_lora` (3) + `b_anchor_only` (3) + `a_proj_only` (1, s42) + `mid_agso_lora` (3)。
- **WP5（P2, 3 runs, `36.3m`）**：`G5-SelfAnchor-Diag` (1) + `G5-Fair-OLoRA / EWC` (2)。
- **正式总预算**：**36 runs / `373.3 min (~6.22 h)`**（P0 `190.8m`、P1 `146.2m`、P2 `36.3m`）。
- **独立测试预算（非正式，不计入 36 runs）**：CPU 单元测试 `< 2 min` + T4 GPU 冒烟测试（`T1->T2`）1 次 `~2.5 min`。

> **执行闸门**：完成本轮文档修订与只读核验后立即停止，等待独立审核；不进入 `F0`–`F6` 代码实现或 GPU 实验阶段。