# Phase 2.3 完整实验预注册方案（`PHASE_2_3_PREREGISTRATION.md`）

* **预注册状态**：**仅设计方案与验收规范，当前严禁修改训练源码、严禁启动正式 Kaggle GPU 实验**。
* **关联测试规范**：完整冻结前自动化测试与 GPU 冒烟测试详规范见独立文档 `PHASE_2_3_PREFREEZE_TESTS.md`。

---

## 一、统一实验基座与随机种子冻结协议（计划在冻结脚本中实现）

> **实现状态声明**：当前仓库 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` **尚未实现**下述 NumPy 种子、cuDNN 确定性开关及新增诊断采集；本节新增控制项均属 **Phase 2.3 冻结前待开发计划**。

1. **单一冻结代码版本**：基于 `train_loop4.py` 清理死代码（L493–499）、修复 `SubspaceBank` 数值保护缺陷（见第 3.3 节）并实现第四节计划扩展，通过 `PHASE_2_3_PREFREEZE_TESTS.md` 全部测试后打 Git Tag（如 `v2.3-frozen`），所有正式实验共用同一冻结版本。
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

### 3.3 `SubspaceBank` 数值保护、弱新方向掩盖分析与 $\Delta k_{\text{add}}$ 阈值重审

#### A. `F0` 三层数值保护策略（本轮不修改源码）
1. **精确零能量保护**：`new_energy = torch.sum(new_vecs ** 2) == 0.0` 时直接返回（空历史不建基；非空历史原样保留 $U_{\text{old}}$，避免重复 95% 截断丢失 5% 既有历史方向）。
2. **数值下溢保护 + 纯信号能量归一化**：仅当 `new_energy <= finfo(float32).tiny`（$\approx 1.18\times 10^{-38}$）或 SVD 总能量为 `0.0` 时安全返回；对正常非零小能量信号，移除固定 `+ 1e-12` 偏置，直接按 $\sum_{j=1}^k \sigma_j^2 / \sum_{j=1}^q \sigma_j^2$ 归一化。
3. **相对机器精度噪声过滤（仅限空历史基下过滤秩亏浮点尾差）**：采用启发式相对阈值 $\sigma_i \le \sqrt{\min(d_{\text{in}}, k+r)} \cdot \epsilon_{\text{fp32}} \cdot \sigma_1$（说明：在非空历史基 $\sigma_1=1$ 场景下，任何相对 $\sigma_1$ 的截断都会将弱幅度新信号与舍入噪声同等截除）。

#### B. 历史基能量掩盖弱新方向问题（场景分析与四类方案比较 — 不擅自选择或实施）
考虑场景：$U_{\text{old}}$ 含 $k_{\text{old}} = 20$ 个正交方向（总能量 $20.0$），新任务产生 1 个正交新方向 $v_{\text{new}}$（幅度 $10^{-7}$，能量 $10^{-14}$），拼接后执行统一 95% 累积能量截断：
1. **当前算法会保留该方向吗？** **不会**。总能量为 $20 + 10^{-14}$，仅前 19–20 个历史方向已达 $\ge 95\%$ 能量，该弱正交新方向在 95% 截断中被直接丢弃。
2. **这是否意味着 `novel_a_subspace_coverage` 可能很低甚至为零？** **是**，尽管 $v_{\text{new}}$ 与 $U_{\text{old}}$ 100% 正交，在此场景下 `novel_a_subspace_coverage` 仍为 **`0.0`**。
3. **这是数值稳定性问题还是设计取舍？** **是统一 95% 累积能量截断策略本身的设计取舍**（而非浮点不稳定所致）：即便在无限精度实数运算下，$10^{-14}$ 能量在 $20.0$ 中也仅占 $5\times 10^{-16}$。
4. **四类备选处理方案中性对比（本轮不擅自选定或修改默认算法）**：

| 备选方案 | 算法变化 | 计算开销 | 潜在副作用 | 公平比较要求 |
|---|---|---|---|---|
| **方案 1：维持统一 95% 能量截断（当前 `raw`）** | 无变化 | 零额外开销 | 明确接受弱正交新方向可能被历史能量掩盖而丢失，`novel_a_subspace_coverage` 偏低或为 0 | 与历史 `run_001`–`run_018` 完全同口径，作为基准默认路径 |
| **方案 2：保护 $U_{\text{old}}$ 不动，单独对 $V_{\perp}$ 评估/截断** | 冻结 $U_{\text{old}}$ 后对 $V_{\perp}$ 单独做 SVD 并追加至 $U_t$ | 增加一次矩阵投影与 $d_{\text{in}} \times r$ SVD（$O(d_{\text{in}} k r + d_{\text{in}} r^2)$） | 可能把极微弱的随机/噪声方向同等保留并迅速填满 `k_max=64`（需额外淘汰策略） | 必须作为独立消融变体对比，不可静默替换 `raw` |
| **方案 3：历史与新方向分组/分层配额保留** | 为历史基与新方向分配固定配额（如 $k_{\text{hist}} + k_{\text{new}} \le k_{\max}$） | 与方案 2 相近 | 引入新超参（配额比例），可能挤压高能量历史方向或低估强冲突新任务 | 需固定配额规则并在同超参下与 `raw` 对照 |
| **方案 4：列归一化 SVD（`G3-NormSVD`）** | 对 $V_{\text{new}}$ 按列做 L2 归一化后再与 $U_{\text{old}}$ 拼接做 SVD | 仅增加 `r` 列向量归一化（可忽略） | 会将所有非零方向统一放大至单位能量 `1.0`，可能放大低信噪比更新 | WP3 已单列为 `G3-NormSVD` 独立对照 |

> **解释边界重申**：不得为了提高 `novel_a_subspace_coverage` 而事后修改实验结果，也不得将子空间覆盖率直接解释为模型知识保留率。

#### C. $\Delta k_{\text{add}}$ 数值阈值重审、四类残差来源与多阈值报告规范
1. **重新核查 `sqrt(min(d_in, k+r)) * eps_fp32 * sigma_1`**：
   - 该式**不是经过证明的严格误差上界**，仅是一种基于随机向量内积标准差的**启发式尺度估计**。
   - 对照标准数值线性代数判据：LAPACK `xGESVD` 确定性后向误差界与 PyTorch `torch.linalg.matrix_rank` 默认数值秩判据均为 $c \cdot \max(m, n) \cdot \epsilon_{\text{mach}} \cdot \sigma_1$（含 $\max(m, n)$ 而非 $\sqrt{\min}$）。在 $d_{\text{in}}=8960$ 时，$\max(d_{\text{in}}, k_t)\cdot\epsilon_{\text{fp32}}\cdot 1 \approx 1.07\times 10^{-3}$，而投影 $U_{\text{old}}(U_{\text{old}}^\top U_t)$ 的统计内积残差量级亦可达 $\sim 10^{-5}$。
2. **四类物理/数值来源严格区分**：
   - **SVD 后向误差**：$O(\max(d_{\text{in}}, k_t)\epsilon_{\text{fp32}}\sigma_1)$ 级等价矩阵扰动；
   - **正交投影数值残差**：$(I - U_{\text{old}}U_{\text{old}}^\top)U_t$ 在长内积 $d_{\text{in}}$ 与基轻微非正交下产生的 $10^{-7}$–$10^{-5}$ 残差；
   - **真实但夹角很小的新方向**：$\sin(\theta_i)$ 真实非零但微小（如 $\theta_i = 10^{-4}\text{ rad} \implies \sigma_i \approx 10^{-4}$）；
   - **浮点舍入伪方向**：当 $\text{span}(U_t) \subseteq \text{span}(U_{\text{old}})$ 时仅由上述前两项叠加产生的伪奇异值。
3. **对 $\delta = 10^{-6}$ 作为主报告阈值的最终判断**：
   - **判断结果：证据不足，明确标记为 `provisional`（暂定），不适合直接作为已验证的可靠主阈值**。在大维度矩阵（$d_{\text{in}}=8960$）上，`1e-6` 低于统计残差量级（$\sim 10^{-5}$），存在将旧方向数值漂移误判为新方向的高误报风险；最终阈值选择必须等待合成敏感性测试（同时评估误报率与漏报率）实测校准。
4. **多阈值报告规范**：
   - **主指标**：报告无阈值依赖的连续能量指标 **`novel_a_subspace_coverage`**（兼容别名 `retention_new`）与 **`hist_subspace_retention`**；
   - **敏感性指标**：并行报告网格 $\delta \in \{10^{-6}\text{ (provisional)}, 10^{-5}, 10^{-4}, 10^{-3}\}$ 下的 $\Delta k_{\text{add}}(\delta)$；
   - **奇异值谱**：记录 $\{\sigma_i(U_{\text{add,raw}})\}$ 的 `max / P50 / min` 及落入 $[10^{-7}, 10^{-3}]$ 的数量；
   - **不稳定区间标记**：若 $\Delta k_{\text{add}}(10^{-6}) \ne \Delta k_{\text{add}}(10^{-4})$，显式标记该模块处于**数值不稳定过渡区间（`unstable_transition_band=True`）**并报告差值。

### 3.4 GSM8K 格式解析失败率正式定义（对齐 `train_loop4.py` L333–342）
对齐主正则 `r"####\s*([-+]?\d[\d,\.]*)"` 与数字回退 `re.findall`，以 `N = len(samples) = 80` 为分母报告 `strict_hash_failure_rate` 与 `total_extraction_failure_rate`，并保存全部 80 条原始 `pred_txt`（不单独据此推断格式坍塌）。

---

## 四、代码实现需求清单（`F0`–`F6` — 本轮不修改源码）

| 编号 | 计划功能 | 是否改变训练算法/结果 | 关键约束 |
|---|---|---|---|
| **F0** | 清理 L493–499 死代码 + 三层数值保护（精确零/下溢早期返回 + 纯信号归一化 + 相对噪声过滤）+ 种子冻结协议 + 配置哈希 | **改变零/下溢边界与可能轻微改变轨迹** | 严禁以绝对 `1e-6` 阈值丢弃有效小幅度新方向 |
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

> **执行闸门**：完成本轮文档修订与只读核验后立即停止，等待独立审核；不进入代码实现或 GPU 实验阶段。