# Phase 2.4 两项机制验证前置核验报告（Preflight Audit）

- **核验时间**：2026-12-13
- **代码分支**：`exp/phase-2-3-freeze`
- **核验范围**：`data/phase24_ablation_screen/` 全部 9 项交付物、`data/phase24_stress_pilot/results_phase24_stress_pilot.json`、以及执行脚本 `kaggle_kernels/phase24_ablation_screen/run_ablation_screen.py`
- **核验结论**：**PASS（无阻断项，所有公式与基准配置完全可复现、可复用）**

## 1. 交付物完整性与 SHA256 校验

对 `data/phase24_ablation_screen/SHA256SUMS.txt` 执行 `sha256sum -c`：全部 **9/9 文件校验通过（OK）**，包括 `raw_result_audit.md`、`config_verification.md`、`experiment_config.json`、`run_manifest.json`、`metrics_by_task.csv`、`metrics_summary.csv`、`gradient_intervention.csv`、`ablation_analysis.md` 与 `results_phase24_ablation_screen.json`。

## 2. 四组消融与基准配置核对（条目 1–2）

| Run ID | 方法 | `train_seed` / `data_split_seed` | `lr` / `epochs` / `n` | `svd_mode` | `agso_tau` | `lam_b` | `a_proj_layers` | `b_anchor_layers` (`b_norm_mode`) | 复用角色 |
|---|---|---|---|---|---|---:|---|---|---|
| `p24_stress_pilot_seq_s42` | `seq_lora` | `42 / 42` | `5e-4 / 3 / 800` | `raw` | `-0.15` (未启用) | `0.0` | `none` | `none` (`raw_sum`) | 无干预参考基准 |
| `p24_bonly_s42` | `b_anchor_only` | `42 / 42` | `5e-4 / 3 / 800` | `raw` | `0.0` (未启用) | `0.05` | `none` | `all` (`raw_sum`) | **实验 B 对照组（$\lambda_B=0.05$）** |
| `p24_aonly_tau0_s42` | `a_proj_only` | `42 / 42` | `5e-4 / 3 / 800` | `raw` | `0.0` | `0.0` | `mid` | `none` (`raw_sum`) | **实验 A 对照组（`svd_mode="raw"`）** |
| `p24_aonly_strict_s42` | `a_proj_only` | `42 / 42` | `5e-4 / 3 / 800` | `raw` | `+inf` | `0.0` | `mid` | `none` (`raw_sum`) | 强正交参考组 |
| `p24_agso_tau0_s42` | `mid_agso_lora` | `42 / 42` | `5e-4 / 3 / 800` | `raw` | `0.0` | `0.05` | `mid` | `all` (`raw_sum`) | 组合参考组 |

- **六任务顺序与划分一致**：`T1_Finance (120) -> T2_ARC_Science (120) -> T3_GSM8K_Math (80) -> T4_BoolQ (120) -> T5_CommonsenseQA (120) -> T6_AGNews (120)` + Held-Out `MMLU-mini (160)`。
- **零样本基线完全一致**：五组运行的 `zero_shot_acc` 逐项完全相同 `[43.33, 76.67, 27.5, 68.33, 65.0, 87.5]`，`held_out_init` 完全相同 `58.75%`（`94/160`）。
- **固定超参数完全一致**：`Qwen/Qwen2.5-1.5B-Instruct`、`BATCH_SIZE=4`、`GRAD_ACCUM=4`、`MAX_LEN=384`、`LORA_R=16`、`LORA_ALPHA=32`、`lora_dropout=0.05`、`TARGET_MODULES=["q_proj","v_proj","up_proj","down_proj"]`、`energy_threshold=0.95`、`max_basis_dim=64`。

## 3. 原始指标独立重算核验（条目 3）

直接从 `acc_matrix`、`zero_shot_acc`、`held_out_init` 与 `held_out_final` 按代码公式（`run_ablation_screen.py` L684–696）重算全部核心指标：
- $\text{OP} = \frac{1}{T}\sum_{i=1}^T A_{T,i}$
- $\text{BWT} = \frac{1}{T-1}\sum_{i=1}^{T-1}(A_{T,i} - A_{i,i})$
- $\text{FWT} = \frac{1}{T-1}\sum_{i=2}^{T}(A_{i-1,i} - A_{0,i})$
- $\text{HeldOut\_Retention} = 100 \times \min\!\left(1.0,\; \frac{\text{held\_out\_final}}{\text{held\_out\_init}}\right)$
- $\text{CCS} = 0.5 \cdot \text{OP} + 0.3 \cdot \text{HeldOut\_Retention} + 0.2 \cdot \max(0, 100 + \text{BWT})$

全部 5 组运行重算结果与 JSON 存储值完全吻合（`p24_bonly_s42`、`p24_aonly_tau0_s42`、`p24_aonly_strict_s42` 最大绝对差 $\le 0.00004$；`p24_agso_tau0_s42` 最大差 `0.00856` 仅源于 JSON 中 `held_out_final` 四舍五入存储为 `55.62`，而内部计算使用了精确分数 `89/160 = 55.625`）。

## 4. 关键机制指标公式核验（条目 4–8）

### 条目 4：`novel_direction_retention`（重要语义澄清）
- **代码位置**：`run_ablation_screen.py` L1343–1366（`_compute_novel_retention_after_update`）与 L1626–1638。
- **精确定义**：
  1. 设当前任务结束后某中层模块 `lora_A` 权重转置为 $V = A_t^\top \in \mathbb{R}^{d_{\text{in}} \times r}$，更新前历史子空间正交基为 $U_{\text{old}} \in \mathbb{R}^{d_{\text{in}} \times k_{\text{old}}}$。
  2. 计算 $V$ 在 $U_{\text{old}}$ 正交补上的残差 $R = V - U_{\text{old}}(U_{\text{old}}^\top V)$，对其做薄 SVD 得 $R = U_{\text{res}}\Sigma_{\text{res}}W_{\text{res}}^\top$。
  3. 取有效奇异值 $\sigma_j > 10^{-6}\sigma_1$ 对应的左奇异向量组成 $Q_\perp \in \mathbb{R}^{d_{\text{in}} \times m_{\text{true}}}$（分母 $m_{\text{true}}$ 为新方向有效秩）。
  4. 调用 `bank.update_from_lora_a` 对拼接矩阵 $[U_{\text{old}}, \tilde{V}]$ 做 SVD 并按 `energy_threshold=0.95`（上限 `max_basis_dim=64`）截断得到 $U_{\text{new}}$。
  5. **计算公式**：
     $$\text{novel\_direction\_retention} = \frac{\|Q_\perp^\top U_{\text{new}}\|_F^2}{m_{\text{true}}} \in [0, 1]$$
     最终对全部 56 个中层 `lora_A` 模块取算术平均。
- **关键语义澄清**：该指标衡量的是 **任务结束后 `SubspaceBank` 在 SVD 95% 能量截断时对当前任务新方向 $Q_\perp$ 的吸收/保留比例**，**并非**训练步中梯度投影后的梯度保留比例！
- **物理机制解释**：在 `svd_mode="raw"` 下，$U_{\text{old}}$ 的列是单位范数（$\|u_j\|_2=1$），而未归一化的 $A_t^\top$ 列范数远小于 $1$（LoRA 初始化量级 $\sim O(1/\sqrt{d_{\text{in}}})$）。因此拼接 $[U_{\text{old}}, A_t^\top]$ 的奇异值能量几乎被 $U_{\text{old}}$ 垄断，95% 能量截断直接丢弃了 $A_t^\top$ 的新增方向，导致 T2–T6 的 `novel_direction_retention` 骤降至 `0.96%–2.46%`（实际上更像是历史子空间**停止吸收新任务**，而不是直接冻结梯度）。在 `svd_mode="norm_cols"` 下（L312–320），$A_t^\top$ 的每一列先归一化为单位 L2 范数再拼接，因此实验 A 将直接检验该尺度失衡机制，并同时补测训练过程中的梯度范数与夹角以区分“子空间吸收”与“梯度投影”。

### 条目 5：`R_removed`
- **代码位置**：`run_ablation_screen.py` L403–422、L1558–1572、L1598、L1702。
- **精确定义**：对每个优化器步（gradient accumulation 后）中所有处于 `a_proj_layers="mid"`（28 层模型中第 `8..21` 层，共 14 层 × 4 模块 = 56 个 `lora_A` 矩阵）且已有历史基的模块：
  $$R_{\text{removed}} = \frac{\sum_{m \in \mathcal{M}_{\text{mid}}} \|G_m - \tilde{G}_m\|_F^2}{\sum_{m \in \mathcal{M}_{\text{mid}}} \|G_m\|_F^2 + 10^{-12}}$$
  其中 `task_r_removed_energy_ratio` 为单任务所有步分子分母分别累加之比，`global_r_removed` 为 T2–T6 全局分子分母累加之比。

### 条目 6：Anchor Loss 占总损失比例
- **代码位置**：`run_ablation_screen.py` L1510–1534、L1614–1623。
- **精确定义**：在 T2–T6 的每个 microbatch 上（`b_anchor_layers="all"`，`b_norm_mode="raw_sum"`）：
  $$\mathcal{L}_{\text{anchor}} = \lambda_B \sum_{n \in \text{all lora\_B}} \|B_n - B_{n,\text{prev}}\|_F^2,\qquad \text{anchor\_loss\_ratio} = \frac{\mathcal{L}_{\text{anchor}}}{\mathcal{L}_{\text{CE}} + \mathcal{L}_{\text{anchor}} + 10^{-12}}$$
  `anchor_loss_ratio_mean` 为该任务所有 microbatch 比例的算术平均。

### 条目 7：`τ=0.0` 与 `τ=+∞` 的真实代码语义
- **代码位置**：`run_ablation_screen.py` L393–400 与 L1549–1556。
- **精确定义**：设 `coeffs = g @ U_hist`（形状 `(r, k)`），`update_cos = -coeffs / clamp(||g||_row, 1e-8)`，门控掩码为：
  $$\text{conflict\_mask} = \mathbb{I}(\text{update\_cos} < \tau)$$
  投影更新为 $\tilde{G} = G - (\text{coeffs} \odot \text{conflict\_mask}) U_{\text{hist}}^\top$。
- **核实结论**：
  - `τ=0.0` 仅投影掉与历史基呈负余弦（冲突半空间）的分量，因此触发比例自然接近 `50.0%`（实测 `50.01%`）。
  - `τ=+∞` 时条件 `update_cos < +inf` 对所有有限浮点元素恒为真，因此触发比例必然为 **`100.0%`**，其数学效果等价于无门控的**全量正交投影（strict）**，**绝不是零干预组**。

### 条目 8：`MMLU Ret.` 计算公式与括号内数值关系
- **代码位置**：`run_ablation_screen.py` L694。
- **精确定义**：在 160 题 `MMLU-mini` 上，初始零样本准确率为 `held_out_init = 58.75%`（`94/160`），最终准确率为 `held_out_final`。
  $$\text{MMLU Ret.} = 100 \times \min\!\left(1.0,\; \frac{\text{held\_out\_final}}{58.75}\right)$$
  括号内标注的是未截断的原始最终准确率 `held_out_final`（例如 `100.00% (60.62%)` 表示最终答对 `97/160 = 60.625%`，高于初始 `58.75%`，故保持率封顶为 `100.00%`）。
