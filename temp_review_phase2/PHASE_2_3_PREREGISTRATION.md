# Phase 2.3 完整实验预注册方案（`PHASE_2_3_PREREGISTRATION.md`）

* **预注册状态**：**仅设计方案与验收规范，当前严禁修改训练源码、严禁启动正式 Kaggle GPU 实验**。
* **关联测试规范**：完整冻结前自动化测试与 GPU 冒烟测试详规范见独立文档 `PHASE_2_3_PREFREEZE_TESTS.md`。

---

## 一、统一实验基座与随机种子冻结协议（计划在冻结脚本中实现）

> **实现状态声明**：当前仓库 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` **尚未实现**下述 NumPy 种子、cuDNN 确定性开关及新增诊断采集；本节新增控制项均属 **Phase 2.3 冻结前待开发计划**。

1. **单一冻结代码版本**：基于 `train_loop4.py` 清理死代码（L493–499）、修复 `SubspaceBank` 全零/极小能量退化缺陷（见第 3.3 节）并实现第四节计划扩展，通过 `PHASE_2_3_PREFREEZE_TESTS.md` 全部测试后打 Git Tag（如 `v2.3-frozen`），所有正式实验共用同一冻结版本。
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

### 3.3 `SubspaceBank` 全零/极小能量退化审计与新方向/历史方向指标体系

#### A. 现有源码 `SubspaceBank.update_from_lora_a()`（`train_loop4.py` L119–129）真实行为核验
现有代码为：
```python
energy = torch.cumsum(s ** 2, dim=0) / (torch.sum(s ** 2) + 1e-12)
k = int(torch.searchsorted(energy, torch.tensor(self.energy_threshold, device=s.device)).item()) + 1
k = min(k, self.max_basis_dim, u.shape[1])
self.bases[module_name] = u[:, :k].cpu()
```
经逐行核查，该实现存在以下**待修复源码缺陷（当前未修改源码）**：
1. **历史子空间为空 + $V_{\text{new}}$ 全零**：$s = \mathbf{0}$，$\text{energy} = \mathbf{0} / 10^{-12} = \mathbf{0}$；`searchsorted(0, 0.95)` 返回数组末端索引 `r`，经 `min(r+1, 64, r)` 得 `k = r`。SVD 对零矩阵返回任意标准正交左奇异向量 `u[:, :r]`，导致 **`SubspaceBank` 凭空存入 `r=16` 个虚假正交基向量**，并在后续任务中错误投影删除正常梯度。
2. **历史子空间非空（$k_{\text{old}} \ge 1$）+ $V_{\text{new}}$ 全零**：$s$ 前 $k_{\text{old}}$ 项为 $1$、后 $r$ 项为 $0$，不引入零奇异值方向；但当 $k_{\text{old}} \ge 20$ 时，$\lceil 0.95 \, k_{\text{old}} \rceil < k_{\text{old}}$，**即便新任务输入全零，重复 95% 截断也会丢失约 5% 既有历史维度**。
3. **极小能量输入**（如 $\|V_{\text{new}}\|_F = 10^{-7} \implies \sum s_i^2 = 10^{-14} \ll 10^{-12}$）且历史为空：固定分母 `+ 1e-12` 压低分子比值至 $\approx 0.01 < 0.95$，导致 `searchsorted` 再次返回末端 `r`，**95% 能量截断完全失效**并保留全部方向（含噪声/零奇异向量）。
4. **未来代码修复方案（列入 `F0`，本轮不修改）**：在 `update_from_lora_a` 中当 $\|V_{\text{new}}\|_F \le 10^{-6}$（或 $\sum s_i^2 \le 10^{-12}$ 且无历史基）时直接返回（无历史基时不创建条目；已有历史基时原样保留 $U_{\text{old}}$ 不重做 95% 截断）；仅在有效能量 $> 10^{-12}$ 时以纯信号总能量归一化（或按 $s_i > 10^{-6}$ 过滤后再截断）。

#### B. 新方向覆盖率、有效正交新增维度与历史保留指标（三者严格区分）
设更新前历史正交基 $U_{\text{old}} \in \mathbb{R}^{d_{\text{in}} \times k_{\text{old}}}$、新任务权重 $V_{\text{new}} = (A_t^{(l)})^\top$、更新后正交基 $U_t \in \mathbb{R}^{d_{\text{in}} \times k_t}$：
1. **提取独立新方向分量**：$V_{\perp} = (I_{d_{\text{in}}} - U_{\text{old}} U_{\text{old}}^\top) V_{\text{new}}$（$k_{\text{old}}=0$ 时 $V_{\perp} = V_{\text{new}}$）。
2. **严格区分能量、有效新增维度 $\Delta k_{\text{add}}$ 与净维度增长**：
   令 $U_{\text{add,raw}} = (I_{d_{\text{in}}} - U_{\text{old}} U_{\text{old}}^\top) U_t$：
   - **新增正交方向能量**：$E_{\text{add}} = \|U_{\text{add,raw}}\|_F^2 = \sum_i \sigma_i^2(U_{\text{add,raw}})$；
   - **更新后子空间中处于旧子空间正交补空间的有效方向数**：
     $$\Delta k_{\text{add}} = \text{rank}\!\left((I - U_{\text{old}}U_{\text{old}}^\top)U_t\right) = \text{count}\!\left(\sigma_i(U_{\text{add,raw}}) > 10^{-6}\right)$$
     **明确边界**：$\Delta k_{\text{add}}$ 衡量的是更新后 $U_t$ 在 $U_{\text{old}}^\perp$ 中的有效方向数，**不一定等于维度净增长量 $k_t - k_{\text{old}}$**（因截断或上限 $k_{\max}=64$ 可能同时丢弃部分旧方向），**不得将其描述为子空间维度的净增长量**。
3. **新方向覆盖率（主字段 `novel_a_subspace_coverage`，兼容别名 `retention_new`）**：
   $$\text{novel\_a\_subspace\_coverage} = \begin{cases} 0.0 \quad (\texttt{has\_novel}=\text{False}), & \text{if } \|V_{\perp}\|_F^2 \le 10^{-12} \\ \dfrac{\|U_t^\top V_{\perp}\|_F^2}{\|V_{\perp}\|_F^2 + 10^{-12}}, & \text{otherwise} \end{cases}$$
   多层多模块按新方向总能量加权聚合。**解释边界**：仅衡量 `SubspaceBank` 对正交新方向能量的压缩保留率，**不直接等同于模型对新任务知识的长期记忆率**。
4. **历史子空间保留指标（新增独立指标 `hist_subspace_retention`）**：
   为区分“旧方向保留”“新方向加入”与“历史方向丢失”，新增：
   $$\text{hist\_subspace\_retention}(U_{\text{old}}, U_t) = \begin{cases} 1.0, & \text{if } k_{\text{old}} = 0 \\ \dfrac{\|U_t^\top U_{\text{old}}\|_F^2}{k_{\text{old}}}, & \text{otherwise} \end{cases} \in [0, 1]$$
   `1.0 - hist_subspace_retention` 即度量更新过程中既有历史方向能量丢失的比例。

### 3.4 GSM8K 格式解析失败率正式定义（对齐 `train_loop4.py` L333–342）
对齐主正则 `r"####\s*([-+]?\d[\d,\.]*)"` 与数字回退 `re.findall`，以 `N = len(samples) = 80` 为分母报告 `strict_hash_failure_rate` 与 `total_extraction_failure_rate`，并保存全部 80 条原始 `pred_txt`（不单独据此推断格式坍塌）。

---

## 四、代码实现需求清单（`F0`–`F6` — 本轮不修改源码）

| 编号 | 计划功能 | 是否改变训练算法/结果 | 关键约束 |
|---|---|---|---|
| **F0** | 清理 L493–499 死代码 + 修复 `SubspaceBank` 全零/极小能量保护 + 种子冻结协议 + 配置哈希 | **改变退化边界与可能轻微改变轨迹** | 空/极小输入早期返回，按第一节设置四源种子与 cuDNN 标志 |
| **F1** | `a_proj_only` 独立变体 | **改变算法与结果** | 禁用 `b_reg` 与 `prev_b_snapshots`，保留中层 `lora_A` 更新与投影 |
| **F2** | `a_proj_layers` / `b_anchor_layers` 独立参数化 + `b_norm_mode` | **改变算法与结果**（非默认配置时） | 支持 `none/all/shallow/mid/deep` 与 `raw_sum/layer_matched_sum`；默认锁定 `mid / all / raw_sum` |
| **F3** | `norm_svd`（`svd_mode="norm_cols"`）独立变体 | **改变算法与结果**（仅 `"norm_cols"` 时） | 默认 `"raw"`，严禁静默替换 |
| **F4** | $\tau$ 扫描透传（`agso` + `+inf` 兼容） | **改变算法与结果** | 支持 `tau=float("inf")` 作为 strict 基线 |
| **F5** | 全套诊断采集（`R_removed`、显存、CUDA 同步投影耗时、$A_t$ 谱、`novel_a_subspace_coverage` / $\Delta k_{\text{add}}$ / `hist_subspace_retention`、全量生成文本） | **纯诊断采集（不改变张量数值与 RNG）** | 均在 `@torch.no_grad()` 内完成 |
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