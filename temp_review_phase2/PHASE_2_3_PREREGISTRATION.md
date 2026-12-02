# Phase 2.3 完整实验预注册方案 (`PHASE_2_3_PREREGISTRATION.md`)

* **预注册状态**：**仅设计方案，当前严禁执行**（等待用户独立审核批准后方可进入代码冻结与执行阶段）。

* **核心设计原则**：解决 Phase 2.1/2.2 审计暴露的“跨版本对比、缺少同版本 $B$-only / $A$-only 消融、$\lambda_B$ 混杂、未测 $R_{\text{removed}}$ 与峰值 VRAM、未保存生成样例与 $A_t$ 奇异值谱”五大结构性缺口。

## 一、统一实验基座与冻结协议（Frozen Protocol）

所有 Phase 2.3 实验**必须**在完全相同的冻结基座上运行：

1. **单一冻结代码版本**：基于 `train_loop4.py` 清理死代码（移除不可达 `mid_agso_salience_topk` 分支）后打 Git Tag（如 `v2.3-frozen`），所有对比组共用同一脚本与同一份 `eval_task()` 评估逻辑。

2. **统一数据与任务顺序**：严格保持 `T1 (twitter-financial-news-sentiment, 400/120) -> T2 (ARC-Challenge, 400/120) -> T3 (GSM8K, 400/80) -> T4 (AGNews, 400/120)` 及 `HeldOut: MMLU (160)`；训练超参锁定 `r=16, alpha=32, dropout=0.05, lr=2e-4, wd=0.01, epochs=2, bs=4x4, max_len=384`。

3. **随机种子策略（双层透明）**：

   * Qwen 三种子配对实验固定使用 `seed ∈ {42, 1024, 2026}`；

   * 保持 `build_datasets()` 固定于 `SEED=42`（与历史 18 次实验保持数据集可比性，并在记录中显式标注 `Data_Split_Seed=42, Train_Seed=seed`，同时修复 `set_seed` 补充 `np.random.seed(seed)` 与 `cudnn.deterministic=True` 记录）。

4. **必须新增的轻量无侵入诊断采集（不改变训练数学过程）**：

   * **显存与耗时**：每个任务记录 `torch.cuda.max_memory_allocated()`（峰值 VRAM MB）与单步投影累计耗时；

   * **梯度投影真实干预度**：同时记录 `gate_ratio` 与能量移除率 $R_{\text{removed}} = \frac{\Vert{}G - \tilde{G}\Vert{}_F^2}{\Vert{}G\Vert{}_F^2 + 10^{-12}}$；

   * **SVD 能量诊断**：在每个任务末 `update_from_lora_a` 时记录 $\Vert{}A_t\Vert{}_F$、行向量 L2 范数分布（min/median/mean/max）、拼接矩阵 `[U_hist, A_t.T]` 的奇异值谱与 95% 截断后的新方向保留率；

   * **生成样例保存**：评估 GSM8K / 自由生成时保存前 20 条原始输出文本及格式解析失败率。

## 二、预注册实验矩阵（共 5 个工作包，合计 35 次独立运行）

### WP1：核心因果拆解与 Qwen2.5-1.5B 三种子配对实验（`P0` — 最高优先级）

| 组别 ID | 方法变体 | 层范围 | $\lambda_B$ | $\tau$ | SVD 模式 | 种子 | 运行次数 | 预计单次/总耗时 | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **G1-Seq** | `seq_lora` | N/A | `0.0` | N/A | N/A | `42, 1024, 2026` | 3 | `11.1m / 33.3m` | 
| **G1-Bonly** | `b_anchor_only` | All (L0–27) | `0.05` | N/A | N/A | `42, 1024, 2026` | 3 | `11.4m / 34.2m` | 
| **G1-Aonly** | `a_proj_only` | Mid (L8–21) | `0.0` | `-0.15` | 原始 SVD | `42, 1024, 2026` | 3 | `11.2m / 33.6m` | 
| **G1-AGSO** | `mid_agso_lora` | Mid (L8–21) | `0.05` | `-0.15` | 原始 SVD | `42, 1024, 2026` | 3 | `11.2m / 33.6m` | 

* **回答的科学问题**：在同一代码版本与 3 随机种子下，**精确因果拆解** `B-anchor` 单独贡献、`A-projection` 单独贡献以及两者交互增益；检验 `mid_agso_lora` 相对 `seq_lora` 及 `b_anchor_only` 的配对差值是否具备方向一致性与真实 $R_{\text{removed}}$ 支撑。

* **主要评价指标**：`OP`、`BWT`、`Forgetting`、`CCS`、`MMLU Retention`、3-seed mean±std、配对差值与 `R_removed` / `Peak_VRAM_MB`。

### WP2：同 $\lambda_B$ 下的层定位受控消融（`P0` — 解决 $\lambda_B$ 混杂）

在 Qwen2.5-1.5B、`seed=42`、统一固定 $\lambda_B = 0.05$、$\tau = -0.15$（同时加测 $\tau = 0.0$ 一组以观察高触发率下的层敏感性）条件下运行：

| 组别 ID | 投影层范围（Qwen 28 层） | $B$ 锚定范围 | $\lambda_B$ | $\tau$ | 种子 | 运行次数 | 预计耗时 | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **G2-All** | All（L0–27，100%） | All（L0–27） | `0.05` | `-0.15` | `42` | 1 | `11.3m` | 
| **G2-Shallow** | Shallow（L0–7，0%–29%） | All（L0–27） | `0.05` | `-0.15` | `42` | 1 | `11.2m` | 
| **G2-Mid** | Mid（L8–21，30%–75%） | 复用 **G1-AGSO (s42)** | `0.05` | `-0.15` | `42` | (0) | `0m` | 
| **G2-Deep** | Deep（L22–27，76%–100%） | All（L0–27） | `0.05` | `-0.15` | `42` | 1 | `11.2m` | 
| **G2-MidB-MidA** | Mid（L8–21） | Mid（L8–21） | `0.05` | `-0.15` | `42` | 1 | `11.2m` | 

* **回答的科学问题**：在完全剥离 $\lambda_B$ 混杂后，中层 $A$ 投影是否确实优于全层/浅层/深层？以及 $B$ 锚定“全层 vs 仅中层”是否影响防遗忘效果？

* **主要评价指标**：`OP`、`BWT`、`FWT`、`CCS`、`R_removed`。

### WP3：$\tau$ 阈值与原始 SVD vs. 归一化 SVD 变体对照（`P1` — 机制深度验证）

在 Qwen2.5-1.5B、`seed=42`、Mid (L8–21)、$\lambda_B=0.05$ 下：

| 组别 ID | 变量维度 | 具体配置 | 种子 | 运行次数 | 预计耗时 | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **G3-Tau-Scan** | 不同 $\tau$ 阈值对照 | $\tau \in \{+\infty\text{ (strict)}, \; 0.0, \; -0.05, \; -0.30\}$（`-0.15` 复用 G1-AGSO） | `42` | 4 | `44.8m` | 
| **G3-NormSVD** | 归一化 SVD 变体 | `norm_svd`（对 `A_t.T` 按列做 L2 归一化后再与 `U_hist` 拼接 SVD）分别配 $\tau=0.0$ 与 $\tau=-0.15$ | `42` | 2 | `22.4m` | 

* **回答的科学问题**：① 随 $\tau$ 从 $+\infty$ 降至 $-0.30$，`gate_ratio` 与 $R_{\text{removed}}$ 如何单调变化，是否存在“适度稀疏投影最优窗口”？② 原始未归一化 SVD 与列归一化 SVD 在奇异值谱、新方向保留率与最终 `OP/BWT` 上是否存在实质差异？

* **主要评价指标**：`OP`、`BWT`、`CCS`、`gate_ratio`、`R_removed`、`A_t` 范数与新方向保留率。

### WP4：SmolLM2-1.7B 跨模型必要对照（`P1` — 消除单种子与缺消融局限）

在 `HuggingFaceTB/SmolLM2-1.7B-Instruct`（24 层，Mid L7–18）上，固定 $\lambda_B=0.05, \tau=-0.15$：

| 组别 ID | 方法变体 | 种子 | 运行次数 | 预计耗时 | 
| ----- | ----- | ----- | ----- | ----- | 
| **G4-Smol-Seq** | `seq_lora` | `42, 1024, 2026` | 3 | `23.7m` | 
| **G4-Smol-Bonly** | `b_anchor_only` | `42, 1024, 2026` | 3 | `23.7m` | 
| **G4-Smol-Aonly** | `a_proj_only` ($\lambda_B=0.0$) | `42` | 1 | `7.9m` | 
| **G4-Smol-AGSO** | `mid_agso_lora` | `42, 1024, 2026` | 3 | `23.7m` | 

* **回答的科学问题**：SmolLM2-1.7B 上观察到的 `+5.83 pp BWT` 增益在多种子下是否稳定？该增益同样主要来自 $B$-anchor 还是包含显著的 $A$-proj 贡献？

* **主要评价指标**：`OP`、`BWT`、`CCS`、`MMLU Retention`、3-seed mean±std、`R_removed`、`Peak_VRAM_MB`。

### WP5：可选增强对照（`P2` — 视计算预算决定）

* **G5-SelfAnchor-Diag**（1 run, `~11.3m`）：复现 `mid_agso_self_anchor`（`run_007` 配置）并保存生成样例与格式解析失败率，验证此前性能退化是否确由“格式坍塌”引起。

* **G5-Fair-OLoRA / EWC**（2 runs, `~25m`）：在同数据集与同代码下补充真正的多分支 `O-LoRA` 与 `EWC` 外部基线。

## 三、总计算预算与执行顺序

| 优先级 | 工作包 | 运行次数 | 预计 GPU 时间（Tesla T4） | 预期产出 | 
| ----- | ----- | ----- | ----- | ----- | 
| **P0** | WP1 (Qwen 3-seed 4方法) + WP2 (层定位消融) | 12 + 4 = **16 runs** | **\~179.6 min (\~3.0 h)** | 核心因果结论与层定位证据 | 
| **P1** | WP3 ($\tau$ 扫描 + 归一化 SVD) + WP4 (SmolLM2 对照) | 6 + 10 = **16 runs** | **\~166.2 min (\~2.8 h)** | 机制边界、SVD 诊断与跨模型稳健性 | 
| **P2** | WP5 (格式诊断 + 外部公平基线) | **3 runs** | **\~36.3 min (\~0.6 h)** | 负结果实证与公平基线 | 
| **总计** | **WP1–WP5** | **35 runs** | **\~382.1 min (\~6.4 h)** | 完整顶会级可复现实验体系 | 

> **执行闸门**：本预注册方案在获得用户明确批准前**不生成新代码分支、不修改原训练脚本、不启动 Kaggle GPU**。