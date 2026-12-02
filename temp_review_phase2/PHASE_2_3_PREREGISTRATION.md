# Phase 2.3 完整实验预注册方案（第四轮修订版 `PHASE_2_3_PREREGISTRATION.md`）

* **预注册状态**：**仅设计方案与验收规范，当前严禁修改训练脚本、严禁启动正式 Kaggle GPU 实验**。
* **关联测试规范**：完整冻结前自动化测试与 GPU 冒烟测试详规范见独立文档 `PHASE_2_3_PREFREEZE_TESTS.md`。

---

## 一、统一实验基座与随机种子冻结协议（计划在冻结脚本中实现）

> **实现状态声明**：当前仓库 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` **尚未实现**下述 NumPy 种子、cuDNN 确定性开关及新增诊断采集；本节新增控制项均属 **Phase 2.3 冻结前待开发计划**。

1. **单一冻结代码版本**：基于 `train_loop4.py` 清理死代码（L493–499）并实现第二节计划扩展，通过 `PHASE_2_3_PREFREEZE_TESTS.md` 全部测试后打 Git Tag（如 `v2.3-frozen`），所有正式实验共用同一冻结版本。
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

- **预算增量评估（推荐采纳）**：仅需新增 **1 次运行（`G2-MidB-Matched`, `+11.2 min`）** 即可把科学问题 A 与 B 彻底解耦，性价比极高。采纳后 WP2 由 4 runs 增至 **5 runs（`56.1 min`）**，总正式预算由 35 runs / `362.1 min` 调整为 **36 runs / `373.3 min (~6.22 h)`**。

---

## 三、`strict` 模式与诊断指标的正式数学与统计定义

### 3.1 `strict` 模式接口抉择（核验 `train_loop4.py` L159–170）
在真实源码 `project_grad_agso()` 中：
- `selective_mode="strict"`（L159–161）计算 $(G U_{\text{hist}}) U_{\text{hist}}^\top$ 并**提前返回**，**跳过 L167 的 `self.conflict_ratios.append(...)`**，因此若直接调用 `"strict"`，其 `gate_ratio` 为 `None`/`N/A`，**不会自动得到 `gate_ratio = 1.0`**！
- `selective_mode="agso", tau=float("inf")`（L163–170）计算 `update_cos = -coeffs / row_norms ∈ [-1, 1]`（因 `row_norms >= 1e-8` 恒有限），`conflict_mask = (update_cos < +inf)` 恒为全 `1.0`，**既进入 `conflict_ratios` 记录 `gate_ratio = 1.0`，又与 `"strict"` 在 FP32 数值上等价（差 $< 10^{-6}$）**。
- **WP3 正式决策**：WP3 统一采用 **`selective_mode="agso", tau=float("inf")`** 作为严格正交投影基线，从而与其余 $\tau$ 扫描点经过完全相同的 `gate_ratio` 与 $R_{\text{removed}}$ 统计路径；同时在冻结前单元测试 `test_wp3_strict_vs_agso_inf_equiv` 中验证其与 `"strict"` 的数值等价性。

### 3.2 $R_{\text{removed}}$ 计算与分层聚合规则
1. **单步、单模块 $(l, m)$**：记投影前梯度 $G_{s,l,m}$、投影后梯度 $\tilde{G}_{s,l,m}$，能量移除量 $\Delta E_{s,l,m} = \|G_{s,l,m} - \tilde{G}_{s,l,m}\|_F^2$，总梯度能量 $E_{s,l,m} = \|G_{s,l,m}\|_F^2$。若 $\sum_{l,m} E_{s,l,m} == 0$（全零梯度步），定义该步 $R_{\text{removed}}^{(s)} = 0.0$。
2. **单优化步跨层、跨模块全局能量聚合（严禁先算单模块比例再简单平均！）**：
   $$R_{\text{removed}}^{(s)} = \frac{\sum_{l \in S_A} \sum_{m \in \mathcal{M}} \|G_{s,l,m} - \tilde{G}_{s,l,m}\|_F^2}{\sum_{l \in S_A} \sum_{m \in \mathcal{M}} \|G_{s,l,m}\|_F^2 + \varepsilon}, \quad \varepsilon = 10^{-12}$$
3. **跨步骤统计量（按任务 $t > 0$ 的有效优化步集合 $\mathcal{S}_t$）**：
   - 均值：`mean_{s ∈ S_t} R_removed^(s)`；
   - 分位数：`P50`（中位数）、`P90`、`P99`、`max`（均基于有效步骤序列 $\{R_{\text{removed}}^{(s)}\}_{s \in \mathcal{S}_t}$ 计算）。

### 3.3 新方向保留率（New-Direction Retention Rate）正式定义
在任务 $t > 1$ 结束执行 `update_from_lora_a` 时：
- **原始新方向矩阵**：$V_{\text{new}} = (A_t^{(l)})^\top \in \mathbb{R}^{d_{\text{in}} \times r}$；
- **SVD 后 95% 能量截断保留基**：$U_t^{(l)} \in \mathbb{R}^{d_{\text{in}} \times k_t}$（满足 $(U_t^{(l)})^\top U_t^{(l)} = I_{k_t}$）；
- **定义**：新方向矩阵总能量被新保留正交基 $U_t^{(l)}$ 捕获的能量占比：
  $$\text{Retention}(V_{\text{new}}, U_t^{(l)}) = \frac{\left\| (U_t^{(l)})^\top V_{\text{new}} \right\|_F^2}{\left\| V_{\text{new}} \right\|_F^2 + \varepsilon}, \quad \varepsilon = 10^{-12} \in [0, 1]$$
- **人工正交矩阵验证**：设 $U_{\text{old}} = [e_1]$，$V_{\text{new}} = [e_2]$（与 $e_1$ 正交）。若 $e_2$ 被保留（$U_t = [e_1, e_2]$），分子 $\|U_t^\top e_2\|_F^2 = 1$、分母 $\approx 1$，保留率 $= 1.0$；若 $V_{\text{new}} = [0.01 e_2]$ 因能量过小在 95% 截断中被丢弃（$U_t = [e_1]$），分子 $\|e_1^\top (0.01 e_2)\|_F^2 = 0$，保留率 $= 0.0$。

### 3.4 GSM8K 格式解析失败率正式定义（对齐 `train_loop4.py` L333–342）
真实代码解析规则为：
1. 主规则 `re.search(r"####\s*([-+]?\d[\d,\.]*)", pred_txt)`：允许可选正负号、千位逗号（提取后 `.replace(",", "")`）、小数点，且允许答案后出现其他文本（无 `$` 锚定）；
2. 回退规则：若主规则不匹配，执行 `re.findall(r"[-+]?\d[\d,\.]*", pred_txt)` 取最后一个数字 `nums[-1]`；
3. 若回退亦为空，则 `pred_num = ""`，判定提取失败并计错；
4. **双口径失败率（分母均为生成样本总数 `N = len(samples) = 80`）**：
   - `strict_hash_failure_rate`：未匹配主规则 `#### number` 的样本占总样本 `N` 的比例；
   - `total_extraction_failure_rate`：连回退规则也无法提取任何数字（`pred_num == ""`）的样本占 `N` 的比例。
- **审计保留与归因边界**：必须完整保存全部 80 条 GSM8K 原始生成文本 `pred_txt`，且**不得仅凭格式失败率推断模型发生“格式坍塌”**，必须结合人工抽检生成样例确认。

---

## 四、代码实现需求清单（`F0`–`F6` — 本轮不修改源码）

| 编号 | 计划功能 | 是否改变训练算法/结果 | 关键约束 |
|---|---|---|---|
| **F0** | 清理 L493–499 死代码 + 种子冻结协议 + 配置哈希 | **可能轻微改变轨迹**（`cudnn.deterministic`） | 按第一节设置四源种子与 cuDNN 标志 |
| **F1** | `a_proj_only` 独立变体 | **改变算法与结果** | 禁用 `b_reg` 与 `prev_b_snapshots`，保留中层 `lora_A` 更新与投影 |
| **F2** | `a_proj_layers` / `b_anchor_layers` 独立参数化 + `b_norm_mode` | **改变算法与结果**（非默认配置时） | 支持 `none/all/shallow/mid/deep` 与 `raw_sum/layer_matched_sum`；默认锁定 `mid / all / raw_sum` |
| **F3** | `norm_svd`（`svd_mode="norm_cols"`）独立变体 | **改变算法与结果**（仅 `"norm_cols"` 时） | 默认 `"raw"`，严禁静默替换 |
| **F4** | $\tau$ 扫描透传（`agso` + `+inf` 兼容） | **改变算法与结果** | 支持 `tau=float("inf")` 作为 strict 基线 |
| **F5** | 全套诊断采集（`R_removed`、Peak VRAM、投影耗时、$A_t$ 谱、新方向保留率、全量生成文本） | **纯诊断采集（不改变训练数学与轨迹）** | 均在 `@torch.no_grad()` 内完成且不消耗 RNG |
| **F6** | WP5 可选增强（`self_anchor` 样例采集 + 多分支 `O-LoRA`/`EWC`） | **改变算法与结果** | 仅 P2 可选组使用 |

---

## 五、预注册正式实验矩阵与预算（共 36 runs / 373.3 min）

### WP1：配对消融下的组件效应与交互效应估计（Qwen2.5-1.5B 三种子，`P0`）
- **G1-Seq** (`seq_lora`, `none/none`, $\lambda_B=0$, seeds `42,1024,2026`, `F0,F5`): **3 runs / `33.3m`**
- **G1-Bonly** (`b_anchor_only`, `none/all`, $\lambda_B=0.05$, `raw_sum`, seeds `42,1024,2026`, `F0,F5`): **3 runs / `34.2m`**
- **G1-Aonly** (`a_proj_only`, `mid/none`, $\lambda_B=0$, $\tau=-0.15$, `raw`, seeds `42,1024,2026`, `F0,F1,F5`): **3 runs / `33.6m`**
- **G1-AGSO** (`mid_agso_lora`, `mid/all`, $\lambda_B=0.05$, `raw_sum`, $\tau=-0.15$, `raw`, seeds `42,1024,2026`, `F0,F5`): **3 runs / `33.6m`**
- **WP1 小计**：**12 runs / `134.7 min`**。

### WP2：层定位与 $B$-anchor 规模解耦受控消融（Qwen2.5-1.5B, `seed=42`, $\lambda_B=0.05, \tau=-0.15$, `P0`）
- **G2-All** (`all / all / raw_sum`, `F0,F2,F5`): **1 run / `11.3m`**
- **G2-Shallow** (`shallow / all / raw_sum`, `F0,F2,F5`): **1 run / `11.2m`**
- **G2-Mid** (`mid / all / raw_sum`, 复用 **G1-AGSO s42**): **0 runs / `0m`**
- **G2-Deep** (`deep / all / raw_sum`, `F0,F2,F5`): **1 run / `11.2m`**
- **G2-MidB-Raw** (`mid / mid / raw_sum`, $\lambda_B=0.05$, 回答**科学问题 A**，依赖 `F0,F2,F5`): **1 run / `11.2m`**
- **G2-MidB-Matched** (`mid / mid / layer_matched_sum`, $\lambda_B=0.05 \implies \lambda_B^{\text{eff}}=0.10$, 回答**科学问题 B**，依赖 `F0,F2,F5`): **1 run / `11.2m`** *(本轮新增)*
- **WP2 小计**：**5 runs / `56.1 min`**。

### WP3：$\tau$ 阈值与原始 vs. 归一化 SVD 变体对照（Qwen2.5-1.5B, `seed=42`, `mid/all`, $\lambda_B=0.05$, `P1`）
- **G3-Tau-Scan**：$\tau \in \{+\infty\text{ (agso,+inf)}, 0.0, -0.05, -0.30\}$（`-0.15` 复用 G1-AGSO s42；`F0,F4,F5`): **4 runs / `44.8m`**
- **G3-NormSVD**：`svd_mode="norm_cols"` 配 $\tau \in \{0.0, -0.15\}$（`F0,F3,F4,F5`): **2 runs / `22.4m`**
- **WP3 小计**：**6 runs / `67.2 min`**。

### WP4：SmolLM2-1.7B 跨模型必要对照（`P1`）
- `seq_lora` (3 runs, `23.7m`) + `b_anchor_only` (3 runs, `23.7m`) + `a_proj_only` (1 run s42, `7.9m`) + `mid_agso_lora` (3 runs, `23.7m`)，均依赖 `F0,F5`（`a_proj_only` 另依赖 `F1`）。
- **WP4 小计**：**10 runs / `79.0 min`**。

### WP5：可选增强对照（`P2`）
- `G5-SelfAnchor-Diag` (1 run, `11.3m`) + `G5-Fair-OLoRA / EWC` (2 runs, `25.0m`)，依赖 `F0,F5,F6`。
- **WP5 小计**：**3 runs / `36.3 min`**。

### 正式实验预算 vs. 独立测试预算汇总表

| 预算类别 | 包含内容 | 运行次数 | 预计时间 | 说明 |
|---|---|---|---|---|
| **正式 P0** | WP1 (12) + WP2 (5) | **17 runs** | **190.8 min (~3.18 h)** | 核心组件效应与层/规模解耦 |
| **正式 P1** | WP3 (6) + WP4 (10) | **16 runs** | **146.2 min (~2.44 h)** | $\tau$ 扫描、SVD 对比与跨模型稳健性 |
| **正式 P2** | WP5 (3) | **3 runs** | **36.3 min (~0.61 h)** | 负结果样例实证与公平基线 |
| **正式实验总计** | **WP1–WP5** | **36 runs** | **373.3 min (~6.22 h)** | 较 35 runs 新增 1 次 `G2-MidB-Matched` (`+11.2m`) |
| **冻结前测试（非正式）** | CPU 单元测试（11 项） + T4 GPU 冒烟测试（1 次） | **1 GPU smoke** | **CPU <2m / GPU ~2.5m** | 独立核算，不计入正式 36 runs 预算 |

> **执行闸门**：完成本轮文档修订与只读核验后立即停止，等待用户与外部独立审核；不修改 `main`、不启动代码开发或正式 GPU 实验。