# Phase 2.1 完整项目与实验数据只读审计报告 (`PHASE_2_1_AUDIT_REPORT.md`)

* **审计日期**：2026-12-01

* **审计对象**：`43aquarius/agso-lora-continual-learning`（当前分支 `main`，HEAD Commit SHA：`58ffeba`）

* **审计性质**：严格只读审计（未修改任何历史代码、原始数据、日志或论文源码）

* **配套交付物**：`experiment_registry.csv`（包含全部 18 组成功运行的独立重算指标与证据路径）

## 一、总体审计结论

1. **原始数据真实性与可追溯性（通过）**：全部 18 组实验（`run_001`–`run_018`）均为 Kaggle Tesla T4 GPU 真实运行产出。独立脚本从各轮原始 JSON 的 `acc_matrix`、`zero_shot_acc`、`held_out_init/final` 重新计算了 `OP`、`BWT`、标准 Chaudhry `Forgetting`、`FWT`、`HeldOut_Retention` 与 `CCS`，**与 JSON 记录误差为 0（0/18 不一致）**，且 **18/18 均在对应的 Kaggle 原始运行日志（`kernel.log`、`kernel_v3.log`、`kernel_v4.log`、`kernel_v5.log`）中存在完整的 `[run_xxx] DONE` 输出**。

2. **关键严谨性与一致性缺陷（发现 6 项，必须在进入投稿前修复）**：

   * 论文源码存在 **12-run 与 18-run 描述撕裂**，且混杂了 2-seed（$\tau=0.0$）与 3-seed（$\tau=-0.15$）统计段落。

   * 论文与 README 报告的 3-seed 标准差采用的是**总体标准差（`ddof=0`）而非无偏样本标准差（`ddof=1`）**，小样本（$N=3$）下方差被系统性低估约 22.5%。

   * `run_009/010/014/015/016` 的多随机种子仅改变了 LoRA 权重初始化与 epoch 批次打乱顺序，**未改变 400 条训练样本的子集划分**（`build_datasets()` 写死了 `SEED=42`）。

   * `research-state.yaml` 的 `trajectory` 字段停留在 `run_012`（漏录 `run_013`–`run_018`），仅顶部 `total_runs` 改为了 `18`。

   * 论文作者栏包含 `Autonomous Research Agent` 及 `ARA Seal Level 2 Verified` 内部自审背书，不符合真实期刊投稿规范。

   * `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` 第 493 行残留不可达的 `mid_agso_salience_topk` 死代码分支（不影响 `run_013`–`run_018` 数值，但属代码冗余缺陷）。

## 二、仓库与 Git 历史核查

* **当前分支**：`main`（与 `origin/main` 同步，最新 Commit `58ffeba`）。

* **实验脚本与日志分布**：

  * `Inner Loop 1`（Kernel v2，`run_001`–`run_004`）：`data/results_h1_h2.json` + `experiments/h1-h2-baseline-and-agso/results/kernel.log`（注：Kernel v1 因 Kaggle 预装 `torchao 0.10.0` 与 `peft` 冲突在第 71 秒报错中止，未产出训练数据，原总表未显式登记该失败记录，特此补记）。

  * `Inner Loop 2`（Kernel v3，`run_005`–`run_007`）：`data/results_h3_h4.json` + `experiments/h3-h4-optimizer-and-self-anchor/results/kernel_v3.log`。

  * `Inner Loop 3`（Kernel v4，`run_008`–`run_012`）：`data/results_rigor_loop3.json` + `experiments/h5-rigor-ablation-multiseed/results/kernel_v4.log`。

  * `Inner Loop 4`（Kernel v5，`run_013`–`run_018`）：`data/results_loop4.json` + `experiments/h6-ablation-and-cross-model/results/kernel_v5.log`。

* **累计真实 GPU 耗时**：`45.88 + 34.63 + 59.36 + 60.02 = 199.89 分钟`（约 3.33 小时，全部运行于 Kaggle Tesla T4 16GB）。

## 三、Phase 2.1 必查的 8 个核心问题逐项解答

### 1. 18 次实验的真实构成是什么？

* **总计 18 组成功运行（无任何重复拷贝充数）**，按模型与方法细分：

  * `Qwen/Qwen2.5-1.5B-Instruct`（16 组）：

    * `seq_lora` 基线：3 组（`run_001` s42、`run_009` s1024、`run_015` s2026）

    * `o_lora`（二次损失惩罚 $\lambda=0.5$）：1 组（`run_002` s42）

    * `asym_lora`（中层 L8–21 严格正交 + $\lambda_B=0.05$）：1 组（`run_003` s42）

    * `agso_lora`（全层 L0–27，$\tau=0.0, \lambda_B=0.02$）：1 组（`run_004` s42）

    * `mid_agso_lora`（中层 L8–21，$\tau=0.0$）：3 组（`run_005` s42 $\lambda_B=0.035$；`run_008` s42 $\lambda_B=0.05$；`run_010` s1024 $\lambda_B=0.05$）

    * `mid_agso_lora`（中层 L8–21，$\tau=-0.15, \lambda_B=0.05$）：3 组（`run_011` s42、`run_014` s1024、`run_016` s2026）

    * `b_anchor_only`（纯 B 锚定 $\lambda_B=0.05$，无 A 投影）：1 组（`run_013` s42）

    * `mid_agso_salience_topk`（中层 AGSO + Top-50% 秩掩码）：1 组（`run_006` s42）

    * `mid_agso_self_anchor`（24-tok 短自锚定）：1 组（`run_007` s42）

    * `mid_agso_long_anchor`（160-tok 长思维链自锚定）：1 组（`run_012` s42）

  * `HuggingFaceTB/SmolLM2-1.7B-Instruct`（2 组，均 s42）：

    * `seq_lora`（`run_017`）与 `mid_agso_lora`（$\tau=-0.15, \lambda_B=0.05$，`run_018`）

* **历史失败记录（1 次，原表未计入）**：Kaggle Kernel v1（2026-11-29，`ImportError: torchao 0.10.0 incompatible with peft`，第 71 秒中止，状态 `FAILED`，0 组完成）。

### 2. 哪些实验真正使用了三个随机种子？

* **仅以下两组配置在 `Qwen2.5-1.5B-Instruct` 上真正完成了 3 个随机种子（`42, 1024, 2026`）**：

  1. `seq_lora`：`run_001` (s42)、`run_009` (s1024)、`run_015` (s2026)

  2. `mid_agso_lora`（$\tau=-0.15, \lambda_B=0.05$）：`run_011` (s42)、`run_014` (s1024)、`run_016` (s2026)

* **重要发现（随机种子作用范围限制）**：`seed=1024 / 2026` 仅作用于模型 LoRA 初始化与 epoch 批次打乱，**未改变 400 条训练数据的采样划分**（`build_datasets()` 固定使用 `SEED=42`）。

* **其他所有变体均未做 3-seed**：`b_anchor_only`、`asym_lora`、`agso_lora`、`SmolLM2-1.7B` 均为单种子（`seed=42`）；`mid_agso_lora` ($\tau=0.0, \lambda_B=0.05$) 仅做了 2 个种子（`run_008` s42、`run_010` s1024）。

### 3. 哪些实验使用了 $\tau=-0.15$？

* 共 **4 组**：`run_011` (Qwen s42)、`run_014` (Qwen s1024)、`run_016` (Qwen s2026)、`run_018` (SmolLM2 s42)。实测门控拦截率分别为 `0.0002`、`0.0002`、`0.0003`、`0.0016`。

### 4. 是否存在 $\tau=0$ 和 $\tau=-0.15$ 的结果混合？

* **在数据层面没有混合计算均值**，但在**论文叙事层面存在混杂**：

  * `paper/agso_lora_paper.tex` 第 5.2 节报告的是 $\tau=0.0$ 的 **2-seed 均值**（`run_008` + `run_010`：`71.36% ± 1.88%`），而第 5.4 节报告的是 $\tau=-0.15$ 的 **3-seed 均值**（`run_011` + `run_014` + `run_016`：`72.61% ± 2.22%`），且未在正文中显式说明两节使用了不同阈值和不同样本量。

  * 此外，3-seed 的无偏样本标准差（`ddof=1`）重算结果为：

    * `OP`：`mid_agso_lora` ($\tau=-0.15$) `72.61% ± 2.71%` vs `seq_lora` `70.83% ± 1.88%`（均值差 `+1.77%`）

    * `BWT`：`mid_agso_lora` `-4.03% ± 3.84%` vs `seq_lora` `-4.77% ± 2.06%`

    * `Forgetting (Chaudhry)`：`mid_agso_lora` `4.63% ± 3.22%` vs `seq_lora` `5.46% ± 1.67%`

    * `CCS`：`mid_agso_lora` `84.95 ± 2.34` vs `seq_lora` `83.80 ± 1.35`

### 5. README、论文摘要、正文、图表是否使用同一套结果？

* **否，存在明显版本滞后与不一致**：

  * `README.md` 与 `agso_lora_paper.tex` 标题栏/第 5.4 节为 **18-run** 版本；

  * `agso_lora_paper.tex` Abstract（第 55 行）、Table 1（第 136 行）、Section 5.1（第 172 行）与 Figure 2（CCS 柱状图）停留在 **12-run / 139.9 GPU-minutes** 版本；

  * `research-state.yaml` 顶部写了 `total_runs: 18`，但 `trajectory` 列表仅包含 `run_001`–`run_012`（缺 `run_013`–`run_018`）；

  * `to_human/final-report-004.html` 仍为 12-run 报告，未包含 Loop 4。

### 6. `Qwen2.5-1.5B-Instruct` 和 `SmolLM2-1.7B-Instruct` 的评价标准是否一致？

* **代码评测逻辑完全一致**（同一 4-任务数据、同一 prompt 模板、同一 logit/生成解析函数、同一 `CCS` 公式），但**基准起点存在显著差异，必须注意口径**：

  * `SmolLM2-1.7B` 在 `T3_GSM8K_Math` 上零样本准确率为 **`0.00%`**（`Qwen2.5-1.5B` 为 `25.00%`）；

  * `SmolLM2-1.7B` 在 `MMLU-mini` 上初始准确率为 **`36.88%`**（自由生成仅 `6.88%`），微调后升至 **`45.62%`**；由于公式定义 `HeldOut_Retention = 100 * min(1.0, final/init)`，其保留率显示为 **`100.00%`**，但**绝对准确率仅为 `45.62%`**，绝不能混淆为“准确率 100%”。

### 7. 是否存在重复运行被当作独立实验的情况？

* **不存在**。18 组运行中没有任何两组的 `(model, method, seed, lambda_b, tau)` 五元组完全相同（`run_005` 与 `run_008` 仅 $\lambda_B$ 不同：`0.035` vs `0.05`；`run_008` 与 `run_011` 仅 $\tau$ 不同：`0.0` vs `-0.15`；`run_010` 与 `run_014` 在 seed 1024 上 $\tau$ 不同：`0.0` vs `-0.15`）。

### 8. 结果能否从原始日志重新计算？

* **完全可以**。全部 18 组运行的 `acc_matrix` 与 `held_out_init/final` 均可直接从 4 个 JSON 及对应 `kernel*.log` 还原，独立重算结果与已存储指标完全一致（最大浮点舍入差 `< 0.01`），完整登记表已输出至 `experiment_registry.csv`。

## 四、审计暂停声明

Phase 2.1 只读审计已完成，已交付 `PHASE_2_1_AUDIT_REPORT.md` 与 `experiment_registry.csv`。按照阶段门控要求，现**暂停等待你的审核确认**；确认无误后我将进入 **Phase 2.2（方法实现代码逐行审计、死代码定位与严格数学定义整理）**。