# Phase 2.3 完整实验预注册方案（终稿修订版 `PHASE_2_3_PREREGISTRATION.md`）

* **预注册状态**：**仅设计方案与验收规范，当前严禁修改训练源码、严禁启动正式 Kaggle GPU 实验**。
* **关联测试规范**：完整冻结前自动化测试与 GPU 冒烟测试详规范见独立文档 `PHASE_2_3_PREFREEZE_TESTS.md`。

---

## 一、统一实验基座与随机种子冻结协议（计划在冻结脚本中实现）

> **实现状态声明**：当前仓库 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` **尚未实现**下述 NumPy 种子、cuDNN 确定性开关及新增诊断采集；本节新增控制项均属 **Phase 2.3 冻结前待开发计划**。

1. **单一冻结代码版本**：基于 `train_loop4.py` 清理死代码（L493–499）并实现第四节计划扩展，通过 `PHASE_2_3_PREFREEZE_TESTS.md` 全部测试后打 Git Tag（如 `v2.3-frozen`），所有正式实验共用同一冻结版本。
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
当 `b_anchor_layers` 从 `all`（Qwen $L=28$, $112$ 个矩阵）缩小为 `mid`（$14$ 层, $56$ 个矩阵）时，参数量减半。若直接沿用相同 $\lambda_B=0.05$ 与 `raw_sum`，会同时改变“层位置”与“总惩罚规模”。因此必须严格拆分为两个独立科学问题：
- **科学问题 A（实际策略效果对比）**：在保持未归一化原始求和 `raw_sum` 与 $\lambda_B=0.05$ 不变下，将 $B$-anchor 限制到中层会对实际性能产生何种影响？（允许总惩罚规模随层数自然减半。）
- **科学问题 B（匹配总惩罚规模下的层位置效应）**：在尽可能控制参与惩罚的参数量/层数差异的条件下，$B$-anchor 的层位置本身是否影响结果？

### 2.2 独立归一化变体设计（保留原始默认定义不变）
为回答科学问题 B，新增**独立变体参数 `b_norm_mode ∈ {"raw_sum", "layer_matched_sum"}`**（默认严格锁定 `"raw_sum"`，绝不修改原始 AGSO 定义）：
$$\mathcal{L}_{B,\text{matched}}(S) = \frac{L}{|S|} \sum_{n \in S} \left\| B_n - B_{n,\text{prev}} \right\|_F^2$$
其中 $L$ 为模型总层数，$|S|$ 为选定层集合的层数（Qwen 上 `All`: $|S|=28 \implies \frac{L}{|S|}=1.0$；`Mid`: $|S|=14 \implies \frac{L}{|S|}=2.0$）。各对照组的 $\lambda_B$ 与等效每层权重明确设定如下：
- **默认 / 策略对照（`G2-MidB-Raw`）**：`b_norm_mode="raw_sum"`, $\lambda_B = 0.05$（单中层有效权重 $0.05$，总惩罚规模约全层的 $0.5\times$）→ **回答科学问题 A**。
- **惩罚规模匹配对照（`G2-MidB-Matched`）**：`b_norm_mode="layer_matched_sum"`, $\lambda_B = 0.05$（单中层有效权重 $\lambda_B^{\text{eff}} = \frac{28}{14} \times 0.05 = 0.10$，总惩罚规模与全层处于同一量级）→ **回答科学问题 B**。
- **全层基准（`G1-AGSO s42`）**：无论 `"raw_sum"` 还是 `"layer_matched_sum"`，因 $|S|=L$，数学上完全等价（无需额外重复运行）。

> **诚实局限声明**：`layer_matched_sum` 虽改变了优化行为（将单中层 $B$ 梯度正则强度放大至 $2\times$），且使总参数量标度匹配全层，但因各层梯度范数随深度天然不同，**我们不宣称不同层范围的实际运行时梯度强度已经完全匹配**，实际梯度与惩罚项数值将在日志中单独记录。

- **预算**：WP2 共 5 runs（`56.1 min`），正式总预算保持 **36 runs / `373.3 min (~6.22 h)`**。

---

## 三、`strict` 模式与诊断指标的正式数学与统计定义

### 3.1 `strict` 模式接口抉择（核验 `train_loop4.py` L159–170）
在真实源码 `project_grad_agso()` 中：
- `selective_mode="strict"`（L159–161）计算 $(G U_{\text{hist}}) U_{\text{hist}}^\top$ 并**提前返回**，**跳过 L167 的 `self.conflict_ratios.append(...)`**，因此若直接调用 `"strict"`，其 `gate_ratio` 为 `None`/`N/A`，**不会自动得到 `gate_ratio = 1.0`**。
- `selective_mode="agso", tau=float("inf")`（L163–170）计算 `update_cos = -coeffs / row_norms ∈ [-1, 1]`（因 `row_norms >= 1e-8` 恒有限），`conflict_mask = (update_cos < +inf)` 恒为全 `1.0`，**既进入 `conflict_ratios` 记录 `gate_ratio = 1.0`，又与 `"strict"` 在 FP32 数值上等价**。
- **WP3 正式决策**：WP3 统一采用 **`selective_mode="agso", tau=float("inf")`** 作为严格正交投影基线，并在冻结前测试 `test_wp3_strict_vs_agso_inf_equiv` 中验证其与 `"strict"` 的数值等价性。

### 3.2 $R_{\text{removed}}$ 计算与分层聚合规则
1. **单优化步跨层、跨模块全局能量聚合（严禁先算单模块比例再简单平均）**：
   $$R_{\text{removed}}^{(s)} = \begin{cases} 0.0, & \text{if } \sum_{l \in S_A, m \in \mathcal{M}} \|G_{s,l,m}\|_F^2 = 0 \\ \dfrac{\sum_{l \in S_A} \sum_{m \in \mathcal{M}} \|G_{s,l,m} - \tilde{G}_{s,l,m}\|_F^2}{\sum_{l \in S_A} \sum_{m \in \mathcal{M}} \|G_{s,l,m}\|_F^2 + \varepsilon}, & \text{otherwise} \end{cases}, \quad \varepsilon = 10^{-12}$$
2. **跨步骤统计量（按任务 $t > 0$ 的有效优化步集合 $\mathcal{S}_t$）**：记录步骤序列 $\{R_{\text{removed}}^{(s)}\}_{s \in \mathcal{S}_t}$ 的 `mean`、`P50`、`P90`、`P99` 与 `max`。

### 3.3 新方向保留率（`novel_a_subspace_coverage` / `Retention_new`）正式定义与边界
对照 `SubspaceBank.update_from_lora_a`（`train_loop4.py` L119–129）：设更新前历史正交基为 $U_{\text{old}} \in \mathbb{R}^{d_{\text{in}} \times k_{\text{old}}}$（$U_{\text{old}}^\top U_{\text{old}} = I_{k_{\text{old}}}$；首个任务时为空矩阵 $k_{\text{old}} = 0$），新任务权重矩阵为 $V_{\text{new}} = (A_t^{(l)})^\top \in \mathbb{R}^{d_{\text{in}} \times r}$。拼接矩阵 $M = [U_{\text{old}}, V_{\text{new}}]$ 经 Thin SVD 与 95% 能量截断（上限 $k_{\max}=64$）后输出新正交基 $U_t \in \mathbb{R}^{d_{\text{in}} \times k_t}$。

1. **提取独立新方向分量（正交于历史子空间）**：
   $$V_{\perp} = \left(I_{d_{\text{in}}} - U_{\text{old}} U_{\text{old}}^\top\right) V_{\text{new}} = V_{\text{new}} - U_{\text{old}} \left(U_{\text{old}}^\top V_{\text{new}}\right)$$
   （当 $k_{\text{old}} = 0$ 时，$V_{\perp} = V_{\text{new}}$。）
2. **严格区分“新增方向能量”与“有效新增维度 $\Delta k_{\text{add}}$”**：
   令 $U_{\text{add,raw}} = (I_{d_{\text{in}}} - U_{\text{old}} U_{\text{old}}^\top) U_t$：
   - **新增正交方向能量**（Frobenius 范数平方）：$E_{\text{add}} = \|U_{\text{add,raw}}\|_F^2 = \sum_i \sigma_i^2(U_{\text{add,raw}})$；
   - **有效新增维度（秩）**：通过对 $U_{\text{add,raw}}$ 做 SVD 并统计超过奇异值阈值的奇异值个数：
     $$\Delta k_{\text{add}} = \text{count}\!\left(\sigma_i(U_{\text{add,raw}}) > 10^{-6}\right) \in \mathbb{Z}_{\ge 0}$$
     （绝对不将 Frobenius 范数平方 $\|U_{\text{add,raw}}\|_F^2$ 称为维度或秩！）
   - 对超过阈值 $10^{-6}$ 的左奇异向量构成新增正交基 $U_{\text{add}} \in \mathbb{R}^{d_{\text{in}} \times \Delta k_{\text{add}}}$。
3. **新方向覆盖率 / 压缩保留率主公式**：
   因 $V_{\perp} \perp U_{\text{old}}$，$U_t$ 中落在 $\text{span}(U_{\text{old}})$ 内的分量与 $V_{\perp}$ 内积严格为零，故保留率为：
   $$\text{Retention}_{\text{new}}(U_{\text{old}}, V_{\text{new}}, U_t) = \begin{cases} 0.0 \quad (\text{并记 } \texttt{has\_novel}= \text{False}), & \text{if } \|V_{\perp}\|_F^2 \le \varepsilon_{\text{zero}} \\ \dfrac{\left\| U_t^\top V_{\perp} \right\|_F^2}{\left\| V_{\perp} \right\|_F^2 + \varepsilon}, & \text{otherwise} \end{cases}$$
   其中 $\varepsilon = 10^{-12}, \, \varepsilon_{\text{zero}} = 10^{-12}$，取值严格保证 $\in [0, 1]$。
4. **指标解释边界与日志字段规范**：
   - **真实含义**：该指标仅衡量 **新任务 LoRA-$A$ 矩阵中正交于历史子空间的部分，有多少能量被更新后的 `SubspaceBank` 最终保留**，即 **`SubspaceBank` 的新方向覆盖率 / 压缩保留率**。
   - **严禁混为一谈**：**它不直接等同于模型对新任务知识的长期记忆率或任务准确率保持率**，在论文与实验分析中严禁将两者混为一谈。
   - **日志字段命名与兼容性**：推荐主日志字段命名为 **`novel_a_subspace_coverage`**，同时保留兼容别名字段 **`retention_new`**（数值完全一致，文档与注册表中显式映射 `novel_a_subspace_coverage == retention_new`）。
5. **多层多模块聚合规则（能量加权全局聚合，禁止简单算术平均）**：
   $$\text{Retention}_{\text{new}}^{\text{global}} = \begin{cases} 0.0, & \text{if } \sum_{l \in S_A, m \in \mathcal{M}} \|V_{\perp}^{(l,m)}\|_F^2 \le \varepsilon_{\text{zero}} \\ \dfrac{\sum_{l \in S_A, m \in \mathcal{M}} \| (U_t^{(l,m)})^\top V_{\perp}^{(l,m)} \|_F^2}{\sum_{l \in S_A, m \in \mathcal{M}} \| V_{\perp}^{(l,m)} \|_F^2 + \varepsilon}, & \text{otherwise} \end{cases}$$
6. **5 项解析验证案例（均与 `SubspaceBank` 95% 能量截断一致）**：
   1. **完全正交**（$U_{\text{old}}=[e_1], V_{\text{new}}=[e_2]$）：$V_{\perp}=[e_2], k_t=2, U_t=[e_1,e_2] \implies \Delta k_{\text{add}}=1$, `novel_a_subspace_coverage = 1.0`；
   2. **完全位于历史子空间内**（$U_{\text{old}}=[e_1], V_{\text{new}}=[0.8 e_1]$）：$V_{\perp}=\mathbf{0} \implies \Delta k_{\text{add}}=0$, `novel_a_subspace_coverage = 0.0`（`has_novel=False`）；
   3. **部分位于历史子空间内**（$U_{\text{old}}=[e_1], V_{\text{new}}=[0.6 e_1 + 0.8 e_2]$）：$V_{\perp}=[0.8 e_2]$（能量 $0.64$），$k_t=2 \implies \Delta k_{\text{add}}=1$, `novel_a_subspace_coverage = 1.0`；
   4. **因 95% 能量截断而丢失**（$U_{\text{old}}=[e_1], V_{\text{new}}=[0.01 e_2]$）：$k_t=1, U_t=[e_1] \implies \Delta k_{\text{add}}=0$, `novel_a_subspace_coverage = 0.0`；
   5. **零矩阵**（$V_{\text{new}}=\mathbf{0}$）：$V_{\perp}=\mathbf{0} \implies \Delta k_{\text{add}}=0$, `novel_a_subspace_coverage = 0.0`（无 `NaN`/`Inf`）。

### 3.4 GSM8K 格式解析失败率正式定义（对齐 `train_loop4.py` L333–342）
1. 主规则 `re.search(r"####\s*([-+]?\d[\d,\.]*)", pred_txt)`：允许可选正负号、千位逗号（提取后 `.replace(",", "")`）、小数点，且允许答案后出现其他文本（无 `$` 锚定）；
2. 回退规则：若主规则不匹配，执行 `re.findall(r"[-+]?\d[\d,\.]*", pred_txt)` 取最后一个数字 `nums[-1]`；
3. 若回退亦为空，则 `pred_num = ""`，判定提取失败并计错；
4. **双口径失败率（分母均为生成样本总数 `N = len(samples) = 80`）**：`strict_hash_failure_rate` 与 `total_extraction_failure_rate`；同时完整保存全部 80 条原始生成文本 `pred_txt`，**不得仅凭格式失败率推断模型发生“格式坍塌”**。

---

## 四、代码实现需求清单（`F0`–`F6` — 本轮不修改源码）

| 编号 | 计划功能 | 是否改变训练算法/结果 | 关键约束 |
|---|---|---|---|
| **F0** | 清理 L493–499 死代码 + 种子冻结协议 + 配置哈希 | **可能轻微改变轨迹**（`cudnn.deterministic`） | 按第一节设置四源种子与 cuDNN 标志 |
| **F1** | `a_proj_only` 独立变体 | **改变算法与结果** | 禁用 `b_reg` 与 `prev_b_snapshots`，保留中层 `lora_A` 更新与投影 |
| **F2** | `a_proj_layers` / `b_anchor_layers` 独立参数化 + `b_norm_mode` | **改变算法与结果**（非默认配置时） | 支持 `none/all/shallow/mid/deep` 与 `raw_sum/layer_matched_sum`；默认锁定 `mid / all / raw_sum` |
| **F3** | `norm_svd`（`svd_mode="norm_cols"`）独立变体 | **改变算法与结果**（仅 `"norm_cols"` 时） | 默认 `"raw"`，严禁静默替换 |
| **F4** | $\tau$ 扫描透传（`agso` + `+inf` 兼容） | **改变算法与结果** | 支持 `tau=float("inf")` 作为 strict 基线 |
| **F5** | 全套诊断采集（`R_removed`、显存、CUDA 同步投影耗时、$A_t$ 谱、`novel_a_subspace_coverage` / $\Delta k_{\text{add}}$、全量生成文本） | **纯诊断采集（CUDA 同步仅影响耗时统计，不改变张量数值与 RNG）** | 均在 `@torch.no_grad()` 内完成且不消耗 RNG |
| **F6** | WP5 可选增强（`self_anchor` 样例采集 + 多分支 `O-LoRA`/`EWC`） | **改变算法与结果** | 仅 P2 可选组使用 |

---

## 五、预注册正式实验矩阵与预算（保持 36 runs / 373.3 min）

- **WP1（P0, 12 runs, `134.7m`）**：`G1-Seq` (3) + `G1-Bonly` (3) + `G1-Aonly` (3) + `G1-AGSO` (3)，Qwen2.5-1.5B, seeds `42,1024,2026`。
- **WP2（P0, 5 runs, `56.1m`）**：`G2-All` (1) + `G2-Shallow` (1) + `G2-Mid` (复用 `G1-AGSO s42`, 0) + `G2-Deep` (1) + `G2-MidB-Raw` (1, 问题 A) + `G2-MidB-Matched` (1, 问题 B)。
- **WP3（P1, 6 runs, `67.2m`）**：`G3-Tau-Scan` (4: `agso(+inf)`, `0.0`, `-0.05`, `-0.30`；`-0.15` 复用 `G1-AGSO s42`) + `G3-NormSVD` (2: `norm_cols` 配 `0.0, -0.15`)。
- **WP4（P1, 10 runs, `79.0m`）**：SmolLM2-1.7B `seq_lora` (3) + `b_anchor_only` (3) + `a_proj_only` (1, s42) + `mid_agso_lora` (3)。
- **WP5（P2, 3 runs, `36.3m`）**：`G5-SelfAnchor-Diag` (1) + `G5-Fair-OLoRA / EWC` (2)。
- **正式总预算**：**36 runs / `373.3 min (~6.22 h)`**（P0 `190.8m`、P1 `146.2m`、P2 `36.3m`）。
- **独立测试预算（非正式，不计入 36 runs）**：CPU 单元测试 `< 2 min` + T4 GPU 冒烟测试 1 次 `~2.5 min`。

> **执行闸门**：完成本轮终稿修订与只读核验后立即停止，等待独立审核；不修改 `main`、不启动训练代码开发或 GPU 实验。