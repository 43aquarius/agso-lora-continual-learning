# Phase 2.3 完整实验预注册方案（第三轮修订版 `PHASE_2_3_PREREGISTRATION.md`）

* **预注册状态**：**仅设计方案与代码实施计划，当前严禁修改训练脚本或启动任何 GPU 实验**（等待用户与外部独立审核批准后方可进入代码开发、单元测试与冻结执行阶段）。
* **核心设计原则**：解决 Phase 2.1/2.2 审计暴露的“跨版本对比、缺少同版本 $B$-only / $A$-only 消融、$\lambda_B$ 混杂、未测 $R_{\text{removed}}$ 与峰值 VRAM、未保存生成样例与 $A_t$ 奇异值谱”五大结构性缺口，并严格区分**现有代码已实现能力**与**Phase 2.3 冻结前计划开发功能**。

---

## 一、统一实验基座与随机种子冻结协议（计划在冻结脚本中实现）

> **实现状态声明**：当前仓库中的 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` **尚未实现**下述 NumPy 种子、cuDNN 确定性开关及新诊断采集；本节所有新增控制项均属于 **Phase 2.3 冻结前待实现计划**，不得误记为历史实验已完成项。

1. **单一冻结代码版本**：基于 `train_loop4.py` 完成第三节所述全部计划功能并清理不可达死代码（`mid_agso_salience_topk` L493–499），通过全部冻结前测试后打 Git Tag（如 `v2.3-frozen`），所有 Phase 2.3 实验共用同一冻结脚本与同一 `eval_task()` 评估逻辑。
2. **统一数据与任务顺序**：严格保持 `T1 (twitter-financial-news-sentiment, 400/120) -> T2 (ARC-Challenge, 400/120) -> T3 (GSM8K, 400/80) -> T4 (AGNews, 400/120)` 及 `HeldOut: MMLU (160)`；训练超参锁定 `r=16, alpha=32, dropout=0.05, lr=2e-4, wd=0.01, epochs=2, bs=4x4, max_len=384`，学习率调度保持 `get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(2, total_steps // 10), num_training_steps=total_steps)`。
3. **随机种子冻结协议（计划实现）**：
   * **四源种子显式固定**：计划在 `set_seed(seed)` 中同步设置 Python `random.seed(seed)`、NumPy `np.random.seed(seed)`、PyTorch CPU `torch.manual_seed(seed)` 与 PyTorch CUDA `torch.cuda.manual_seed_all(seed)`；每 epoch 数据打乱继续使用隔离 RNG `random.Random(run_seed + t_idx * 100 + epoch).shuffle(train_data)`。
   * **cuDNN 确定性配置（计划实现）**：显式设置 `torch.backends.cudnn.deterministic = True` 与 `torch.backends.cudnn.benchmark = False`。
   * **双层种子分离与泛化边界**：保留 `Data_Split_Seed=42` 与 `Train_Seed ∈ {42, 1024, 2026}` 分离（保持与历史 18 次实验的数据集可比性）。**所有训练种子共用 `Data_Split_Seed=42`，因此本轮实验主要评估训练随机性（LoRA 初始化、batch 采样顺序与底层算子微小波动），不代表不同数据划分下的泛化能力**。
   * **GPU 非完全确定性说明**：必须明确告知，即使设置上述四源种子与 `cudnn.deterministic=True / benchmark=False`，**仍不能保证所有 GPU 算子完全确定性**（例如 CUDA `atomicAdd`、cuBLAS 并发归约路径、PyTorch SDPA/FlashAttention 反向内核及跨驱动浮点舍入顺序均可能引入微小非确定性）。
   * **`Seed_Implementation` 字段记录规范（Phase 2.3 新实验）**：统一按结构化键值记录为：
     `Data_Split_Seed=42; Train_Seed={seed}; seeded=[python,numpy,torch_cpu,torch_cuda]; epoch_shuffle=Random(seed+100*t+ep); cudnn_deterministic=True; cudnn_benchmark=False; full_gpu_determinism=NOT_GUARANTEED`。
     （注：历史 18 条记录在 `experiment_registry_v2.csv` 中维持原样如实记载“NumPy 未设置、cuDNN 未设置”，绝不事后改写。）

---

## 二、代码实现与冻结前检查（计划功能清单 — 本轮不修改源码）

下表将 Phase 2.3 所需代码扩展编号为 `F0`–`F6`，明确其实现规格，并严格区分**纯诊断采集（不改变训练数学与更新轨迹）**与**改变训练算法或训练结果的变更**：

| 功能编号 | 计划功能模块 | 变更类别 | 详细实现要求与约束 |
|---|---|---|---|
| **F0** | 死代码清理 + 随机种子冻结协议 + 结构化配置哈希 | **可能轻微影响训练轨迹**（因 `cudnn.deterministic=True / benchmark=False` 可能改变底层内核） | 移除 `train_loop4.py` L493–499 不可达死代码；按第一节更新 `set_seed()` 并记录 `Seed_Implementation`；记录 `Config_Hash` 与 `Code_Commit_SHA`。 |
| **F1** | `a_proj_only` 实验变体 | **改变训练算法与结果** | ① **不施加 $B$-anchor**：强制跳过 `b_reg`（`lam_b=0.0` 或显式禁用），全程不读取、不写入 `prev_b_snapshots`；<br>② **保留 $A$ 子空间历史更新**：任务末对指定 `a_proj_layers` 的 `lora_A` 调用 `bank.update_from_lora_a(n, p)`；<br>③ **梯度投影**：任务 $t>0$ 梯度累积末端对指定 `a_proj_layers` 执行 `bank.project_grad_agso(...)`；<br>④ **任务边界状态更新**：仅更新 `SubspaceBank`，`prev_b_snapshots` 保持空字典，每任务照常重建 `AdamW` 与 `get_cosine_schedule_with_warmup`。 |
| **F2** | 层范围参数化（`a_proj_layers` / `b_anchor_layers` 独立配置） | **改变训练算法与结果**（仅在非默认配置下） | 新增 `a_proj_layers ∈ {none, all, shallow, mid, deep}` 与 `b_anchor_layers ∈ {none, all, shallow, mid, deep}`；层区间按模型总层数 $L$ 严格互斥切分：`shallow = [0, floor(0.30L)-1]`、`mid = [floor(0.30L), floor(0.75L)]`、`deep = [floor(0.75L)+1, L-1]`、`all = [0, L-1]`。**硬约束**：默认 `mid_agso_lora` 必须严格锁定 `a_proj_layers="mid", b_anchor_layers="all"`，不允许改变默认 AGSO 原有行为。 |
| **F3** | `norm_svd` 独立变体 | **改变训练算法与结果**（仅在 `svd_mode="norm_cols"` 时） | 在 `SubspaceBank` 新增显式参数 `svd_mode ∈ {"raw", "norm_cols"}`，**默认 `"raw"`**；仅当显式指定 `"norm_cols"` 时，对 `new_vecs = A_t.T` 按列做 L2 归一化后再与 `U_hist` 拼接做 SVD。**严禁静默替换原始 `"raw"` SVD**。 |
| **F4** | $\tau$ 扫描与 `strict` 投影接口透传 | **改变训练算法与结果**（按指定 $\tau$ 生效） | 透传 `selective_mode ∈ {"agso", "strict"}` 与浮点 `tau`，使 WP3 可在统一冻结脚本内执行 $\tau \in \{+\infty\text{ (strict)}, 0.0, -0.05, -0.15, -0.30\}$ 扫描。 |
| **F5** | 全套诊断采集（含生成样例） | **纯诊断采集（不改变训练数学与更新轨迹）** | ① **`R_removed`**：在 `@torch.no_grad()` 内基于投影前后梯度计算 $\|G - \tilde{G}\|_F^2 / (\|G\|_F^2 + 10^{-12})$，记录每任务均值与分位数；<br>② **峰值 GPU 显存**：每任务训练前 `torch.cuda.reset_peak_memory_stats()`，训练末记录 `torch.cuda.max_memory_allocated()`（MB）；<br>③ **投影耗时**：记录每任务 `project_grad_agso` 累计耗时与单步均耗时；<br>④ **$A_t$ 范数与奇异值谱**：任务末 `update_from_lora_a` 记录 $\|A_t\|_F$、行 L2 范数分布（min/median/mean/max/std）及 `[U_hist, A_t.T]` 奇异值谱；<br>⑤ **新方向保留率**：记录 95% 能量截断后新任务主方向在保留基 $U_t$ 上的投影能量保留率；<br>⑥ **生成样例与格式解析失败率**：评估阶段保存 GSM8K / 自由生成前 20 条原始输出并统计格式解析失败率。 |
| **F6** | 外部基线与自锚定复现开关（WP5 P2 可选） | **改变训练算法与结果**（仅 WP5） | 保留 `mid_agso_self_anchor` 复现分支并接入 F5 生成样例采集；补充真正的多分支 `O-LoRA` 与 `EWC` 对照实现。 |

---

## 三、预注册实验矩阵（共 5 个工作包，合计 35 次独立运行）

> **去重与计费核对原则**：复用其他工作包同配置运行（如 `G2-Mid` 与 `G3-Tau-Scan` 中的 $\tau=-0.15$ 均复用 `G1-AGSO (s42)`）严格计为 **`0 runs / 0m`**，不重复计入预算，也不漏计任何新增运行。

### WP1：配对消融下的组件效应与交互效应估计（Qwen2.5-1.5B 三种子，`P0` — 最高优先级）

| 组别 ID | 方法变体 | 层范围 (A / B) | $\lambda_B$ | $\tau$ | SVD 模式 | 种子 | 依赖的新代码功能（计划） | 运行次数 | 预计单次/总耗时 |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| **G1-Seq** | `seq_lora` | `none / none` | `0.0` | N/A | N/A | `42, 1024, 2026` | `F0, F5` | 3 | `11.1m / 33.3m` |
| **G1-Bonly** | `b_anchor_only` | `none / all` | `0.05` | N/A | N/A | `42, 1024, 2026` | `F0, F5` | 3 | `11.4m / 34.2m` |
| **G1-Aonly** | `a_proj_only` | `mid / none` | `0.0` | `-0.15` | `raw` | `42, 1024, 2026` | `F0, F1, F5` | 3 | `11.2m / 33.6m` |
| **G1-AGSO** | `mid_agso_lora` | `mid / all` | `0.05` | `-0.15` | `raw` | `42, 1024, 2026` | `F0, F5` | 3 | `11.2m / 33.6m` |

* **WP1 小计**：**12 runs，预计 `134.7 min`**。
* **回答的科学问题**：在同一冻结代码版本与 3 随机种子下，进行**配对消融下的组件效应与交互效应估计**（分别估计 `B-anchor` 独立效应、`A-projection` 独立效应及两者交互效应）；检验 `mid_agso_lora` 相对 `seq_lora` 及 `b_anchor_only` 的配对差值方向一致性与真实 $R_{\text{removed}}$ 支撑（注：3 个种子仅支持效应估计与趋势检验，不足以保证严格统计因果结论）。
* **主要评价指标**：`OP`、`BWT`、`Forgetting`、`CCS`、`MMLU Retention`、3-seed mean±std、配对差值、`R_removed`、`Peak_VRAM_MB`。

### WP2：同 $\lambda_B$ 下的层定位受控消融（`P0` — 解决 $\lambda_B$ 混杂）

在 Qwen2.5-1.5B、`seed=42`、统一固定 $\lambda_B = 0.05$、$\tau = -0.15$ 条件下运行：

| 组别 ID | 投影层范围 $A$（Qwen 28 层） | 锚定层范围 $B$ | $\lambda_B$ | $\tau$ | 种子 | 依赖的新代码功能（计划） | 运行次数 | 预计耗时 |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| **G2-All** | `all`（L0–27） | `all`（L0–27） | `0.05` | `-0.15` | `42` | `F0, F2, F5` | 1 | `11.3m` |
| **G2-Shallow** | `shallow`（L0–7） | `all`（L0–27） | `0.05` | `-0.15` | `42` | `F0, F2, F5` | 1 | `11.2m` |
| **G2-Mid** | `mid`（L8–21） | `all`（复用 **G1-AGSO s42**） | `0.05` | `-0.15` | `42` | 复用 G1-AGSO | (0) | `0m` |
| **G2-Deep** | `deep`（L22–27） | `all`（L0–27） | `0.05` | `-0.15` | `42` | `F0, F2, F5` | 1 | `11.2m` |
| **G2-MidB-MidA** | `mid`（L8–21） | `mid`（L8–21） | `0.05` | `-0.15` | `42` | `F0, F2, F5` | 1 | `11.2m` |

* **WP2 小计**：**4 runs，预计 `44.9 min`**。
* **回答的科学问题**：在完全剥离 $\lambda_B$ 混杂后，中层 $A$ 投影是否优于全层/浅层/深层？以及 $B$ 锚定“全层 vs 仅中层”对防遗忘与泛化的影响？
* **主要评价指标**：`OP`、`BWT`、`FWT`、`CCS`、`R_removed`。

### WP3：$\tau$ 阈值与原始 SVD vs. 归一化 SVD 变体对照（`P1` — 机制深度验证）

在 Qwen2.5-1.5B、`seed=42`、Mid (L8–21)、$\lambda_B=0.05$ 下：

| 组别 ID | 变量维度 | 具体配置 | 种子 | 依赖的新代码功能（计划） | 运行次数 | 预计耗时 |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| **G3-Tau-Scan** | 不同 $\tau$ 阈值对照 | $\tau \in \{+\infty\text{ (strict)}, \; 0.0, \; -0.05, \; -0.30\}$（`-0.15` 复用 G1-AGSO s42） | `42` | `F0, F4, F5` | 4 | `44.8m` |
| **G3-NormSVD** | 归一化 SVD 变体 | `svd_mode="norm_cols"` 分别配 $\tau=0.0$ 与 $\tau=-0.15$ | `42` | `F0, F3, F4, F5` | 2 | `22.4m` |

* **WP3 小计**：**6 runs，预计 `67.2 min`**。
* **回答的科学问题**：① 随 $\tau$ 从 $+\infty$ 降至 $-0.30$，`gate_ratio` 与 $R_{\text{removed}}$ 如何单调变化？② 原始 `raw` SVD 与列归一化 `norm_cols` SVD 在奇异值谱、新方向保留率与 `OP/BWT` 上是否存在实质差异？
* **主要评价指标**：`OP`、`BWT`、`CCS`、`gate_ratio`、`R_removed`、`A_t` 范数、奇异值谱与新方向保留率。

### WP4：SmolLM2-1.7B 跨模型必要对照（`P1` — 消除单种子与缺消融局限）

在 `HuggingFaceTB/SmolLM2-1.7B-Instruct`（24 层，Mid L7–18）上，固定 $\lambda_B=0.05, \tau=-0.15$：

| 组别 ID | 方法变体 | 种子 | 依赖的新代码功能（计划） | 运行次数 | 预计耗时 |
| ----- | ----- | ----- | ----- | ----- | ----- |
| **G4-Smol-Seq** | `seq_lora` | `42, 1024, 2026` | `F0, F5` | 3 | `23.7m` |
| **G4-Smol-Bonly** | `b_anchor_only` | `42, 1024, 2026` | `F0, F5` | 3 | `23.7m` |
| **G4-Smol-Aonly** | `a_proj_only` ($\lambda_B=0.0$) | `42` | `F0, F1, F5` | 1 | `7.9m` |
| **G4-Smol-AGSO** | `mid_agso_lora` | `42, 1024, 2026` | `F0, F5` | 3 | `23.7m` |

* **WP4 小计**：**10 runs，预计 `79.0 min`**。
* **回答的科学问题**：SmolLM2-1.7B 上单种子观察到的 `+5.83 pp BWT` 增益在多种子下是否稳定？该增益主要来自 $B$-anchor 还是包含显著的 $A$-proj 贡献？
* **主要评价指标**：`OP`、`BWT`、`CCS`、`MMLU Retention`、3-seed mean±std、`R_removed`、`Peak_VRAM_MB`。

### WP5：可选增强对照（`P2` — 视计算预算决定）

* **G5-SelfAnchor-Diag**（1 run, `~11.3m`，依赖 `F0, F5, F6`）：复现 `mid_agso_self_anchor`（`run_007` 配置）并保存生成样例与格式解析失败率，验证此前性能退化是否确由“格式坍塌”引起。
* **G5-Fair-OLoRA / EWC**（2 runs, `~25.0m`，依赖 `F0, F5, F6`）：在同数据集与同冻结框架下补充真正的多分支 `O-LoRA` 与 `EWC` 外部基线。
* **WP5 小计**：**3 runs，预计 `36.3 min`**。

---

## 四、WP1 / WP2 / WP3 代码冻结前必过测试清单（Pre-Freeze Verification Gate）

在批准代码开发并打 `v2.3-frozen` Tag 前，必须在本地 CPU / 小规模合成 LoRA 模型上通过以下自动化测试，任一项失败均禁止启动 Kaggle GPU：

1. **WP1 冻结前必过测试**：
   * `test_wp1_seq_lora_noop`：确认 `seq_lora` 下 `b_reg == 0`、`SubspaceBank` 全程为空、`prev_b_snapshots` 全程为空。
   * `test_wp1_b_anchor_only_isolation`：确认 `b_anchor_only` 下 `SubspaceBank` 全程为空、不触发 `project_grad_agso`，且全层 $4L$ 个 `lora_B` 参与未归一化 `torch.sum` 惩罚。
   * `test_wp1_a_proj_only_isolation`：确认 `a_proj_only` 下 `b_reg == 0`、`prev_b_snapshots` 全程为空，仅中层 `lora_A` 更新 `SubspaceBank` 并执行梯度投影。
   * `test_wp1_default_agso_regression`：确认默认 `mid_agso_lora` 严格保持 `a_proj_layers="mid", b_anchor_layers="all", svd_mode="raw"`，且 `R_removed ∈ [0, 1]`、所有诊断字段正常落盘。
2. **WP2 冻结前必过测试**：
   * `test_wp2_layer_partition_disjoint_complete`：对 $L=28$（Qwen）与 $L=24$（SmolLM2）分别断言 `shallow ∪ mid ∪ deep == all` 且两两交集为空。
   * `test_wp2_independent_a_b_scopes`：验证 `G2-MidB-MidA` 下仅中层 `lora_B` 产生 `b_reg`、浅层与深层 `lora_B` 不参与惩罚；验证 `G2-All/Shallow/Deep` 仅在对应层更新 `SubspaceBank` 并投影梯度。
3. **WP3 冻结前必过测试**：
   * `test_wp3_tau_monotonicity_and_bounds`：在同一批合成梯度上断言 `strict` 模式 `gate_ratio == 1.0`、$\tau = -2.0$ 时 `gate_ratio == 0.0` 且 `R_removed == 0.0`，且随 $\tau$ 递减 `gate_ratio` 与 `R_removed` 单调不增。
   * `test_wp3_svd_raw_vs_norm_isolation`：验证 `svd_mode="norm_cols"` 确实对 `new_vecs` 按列归一化（列范数为 1）且不会修改默认 `svd_mode="raw"` 的奇异值与基矩阵输出；断言 $A_t$ 范数分布、奇异值谱与新方向保留率正确输出。

---

## 五、总计算预算与执行顺序（已核对，无重复/漏计）

| 优先级 | 工作包 | 分项预算明细 | 运行次数 | 预计 GPU 时间（Tesla T4） | 预期产出 |
| ----- | ----- | ----- | ----- | ----- | ----- |
| **P0** | WP1 + WP2 | WP1 `134.7m` + WP2 `44.9m` | 12 + 4 = **16 runs** | **179.6 min (~2.99 h)** | 组件效应与交互效应估计、层定位受控证据 |
| **P1** | WP3 + WP4 | WP3 `67.2m` + WP4 `79.0m` | 6 + 10 = **16 runs** | **146.2 min (~2.44 h)** | 机制边界、SVD 诊断与跨模型稳健性 |
| **P2** | WP5 | `11.3m` + `25.0m` | **3 runs** | **36.3 min (~0.61 h)** | 负结果实证与公平基线 |
| **总计** | **WP1–WP5** | `179.6 + 146.2 + 36.3` | **35 runs** | **362.1 min (~6.04 h)** | 完整顶会级可复现实验体系 |

> **执行闸门**：本预注册方案在获得用户与外部独立审核明确批准前，**不修改训练脚本、不修改 `main`、不修改论文正文、不启动 Kaggle GPU**。