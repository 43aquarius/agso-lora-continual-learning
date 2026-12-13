# Phase 2.4 收官数据核验与梯度比值审计报告

- **审计时间**：2026-12-13
- **数据来源声明**：所有核验均直接读取本地工作区已落盘的 Kaggle 原始输出与校验文件（`data/phase24_stress_pilot/`、`data/phase24_ablation_screen/`、`data/phase24_mechanism_validation/`），未声称远程 GitHub 已包含上述未推送文件，亦未声称任何分支保护已启用。
- **审计结论**：**`READY_FOR_USER_APPROVAL`**

## 一、原始交付物完整性与配置一致性核验

1. **SHA256 校验**：
   - `data/phase24_ablation_screen/SHA256SUMS.txt`：**9/9 OK**
   - `data/phase24_mechanism_validation/SHA256SUMS.txt`：**11/11 OK**（含 `results_phase24_mechanism_validation.json` 与 `agso-lora-phase-2-4-mechanism-validation.log`）
2. **模型、种子、数据划分与训练步数**：
   - 全部 6 组运行（`seq_lora`、`a_proj_only raw`、`a_proj_only norm_cols`、`b_anchor_only 0.05 / 0.01 / 0.005`）均使用 `Qwen/Qwen2.5-1.5B-Instruct`、`data_split_seed=42`、`train_seed=42`、六任务顺序 `T1_Finance -> T2_ARC_Science -> T3_GSM8K_Math -> T4_BoolQ -> T5_CommonsenseQA -> T6_AGNews` + `MMLU-mini (160)`、`n=800`、`epochs=3`、`BATCH_SIZE=4`、`GRAD_ACCUM=4`、`lr=5e-4`、`MAX_LEN=384`、`LORA_R=16`、`LORA_ALPHA=32`、`lora_dropout=0.05`、`TARGET_MODULES=["q_proj","v_proj","up_proj","down_proj"]`。
   - 每任务优化器步数严格一致：`ceil(800 / 16) * 3 = 150` 步（原始 JSON 中 `count = 150` 证实）。
   - 零样本基线逐项完全一致：`[43.33, 76.67, 27.5, 68.33, 65.0, 87.5]`，`held_out_init = 58.75%`（`94/160`）。
3. **单变量隔离核对（JSON `config` 逐键比对）**：
   - `raw` vs `norm_cols`：唯一差异键为 `{'svd_mode': ('raw', 'norm_cols')}`。
   - `λB=0.05` vs `0.01`：唯一差异键为 `{'lam_b': (0.05, 0.01)}`。
   - `λB=0.05` vs `0.005`：唯一差异键为 `{'lam_b': (0.05, 0.005)}`。
   - `seq_lora` vs `λB=0.05`：除 `method`、`lam_b`、`b_anchor_layers` 外，仅 `agso_tau`（两组均 `a_proj_layers="none"` 未启用）与 `lr` 字段存放位置不同（`stress_pilot` 将 `lr=0.0005` 存于顶层 `stress_hyperparams`），实际训练与评测协议完全一致。
4. **三次新增 GPU 运行时长与预算核对**：
   - `p24_aonly_tau0_normcols_s42`：`29.81 min`（`11217.01 MB`）
   - `p24_bonly_lam001_s42`：`30.36 min`（`11235.97 MB`）
   - `p24_bonly_lam0005_s42`：`30.34 min`（`11235.50 MB`）
   - 合计：`90.51 min`（`1.5085 GPU h`），较 `90.0 min` 名义上限多出 `0.51 min`（31 秒）。日志证实运行环境为 `PyTorch 2.11.0+cu130`、`Tesla T4`。

## 二、梯度范数比值不一致根因定位（完全解决）

### 1. 差异来源：均值之比 vs 逐步行比值之均值（Jensen 不等式）

核查 `kaggle_kernels/phase24_mechanism_validation/run_mechanism_validation.py`（`_exact_b_anchor_grad_stats`）与 `results_phase24_mechanism_validation.json` 原始统计字段后确认：**没有混用加权前后或不同参数集合的梯度**，两个范数和比值均在同一参数集合（全部 28 层 × 4 模块 = 112 个 `lora_B` 矩阵）、同一时刻（gradient accumulation 后、`clip_grad_norm_` 之前）以 FP32 全局 L2 范数计算：

- $\|g_{\text{anc}}^{(s)}\|_2 = \sqrt{\sum_{n \in \text{lora\_B}} \|g_{\text{anc},n}^{(s)}\|_F^2}$，其中 $g_{\text{anc},n}^{(s)} = 2\lambda_B \frac{m_{\text{accum}}}{\text{GRAD\_ACCUM}}(B_n - B_{n,\text{prev}})$
- $\|g_{\text{ce}}^{(s)}\|_2 = \sqrt{\sum_{n \in \text{lora\_B}} \|p_n.\text{grad} - g_{\text{anc},n}^{(s)}\|_F^2}$
- 报告中括号内的 `anchor_to_ce_grad_ratio_mean` 为 **150 个优化器步的逐步行比值均值**：$\frac{1}{S}\sum_{s=1}^S \frac{\|g_{\text{anc}}^{(s)}\|_2}{\|g_{\text{ce}}^{(s)}\|_2 + 10^{-12}}$；而用两个均值直接相除得到的是 **均值之比**：$\frac{\frac{1}{S}\sum_s \|g_{\text{anc}}^{(s)}\|_2}{\frac{1}{S}\sum_s \|g_{\text{ce}}^{(s)}\|_2}$。

在分类任务（如 T2 ARC）上，前期 $\|g_{\text{ce}}^{(s)}\|_2$ 极大（峰值 `6.36–8.33`），后期分类 CE 接近零时 $\|g_{\text{ce}}^{(s)}\|_2$ 骤降至 `0.035–0.046`（跨度达 **180 倍**），导致后期单步比值飙升至 `0.89–1.74`，由 Jensen 不等式必然出现 $\mathbb{E}[\|g_{\text{anc}}\|/\|g_{\text{ce}}\|] \gg \mathbb{E}[\|g_{\text{anc}}\|]/\mathbb{E}[\|g_{\text{ce}}\|]$；而在 T3 GSM8K 上 $\|g_{\text{ce}}^{(s)}\|_2$ 分布紧凑（`0.33–1.01`），因此两种口径非常接近。

### 2. 原始 JSON 完整口径对照还原（`count = 150` 步）

| 组别 / 任务 | `mean(g_anc)` | `mean(g_ce)` | 均值之比 `mean(g_anc)/mean(g_ce)` | 逐步行比值均值 `mean(g_anc/g_ce)` | 逐步行比值中位数 `P50` | `P90` / `max` | `||g_ce||` 范围 `[min, max]` |
|---|---:|---:|---:|---:|---:|---:|---|
| λB=0.01 / T2 ARC | 0.064048 | 1.273112 | **0.050308** | **0.300847** | 0.065098 | 0.9255 / 1.7353 | `[0.0352, 6.3576]` |
| λB=0.01 / T3 GSM8K | 0.042623 | 0.507083 | **0.084055** | **0.089658** | 0.089339 | 0.1223 / 0.1633 | `[0.3346, 1.0079]` |
| λB=0.005 / T2 ARC | 0.039141 | 1.310918 | **0.029858** | **0.205900** | 0.056984 | 0.6224 / 0.8884 | `[0.0458, 8.3255]` |
| λB=0.005 / T3 GSM8K | 0.029764 | 0.614065 | **0.048471** | **0.061038** | 0.062725 | 0.0870 / 0.1073 | `[0.3150, 9.6183]` |

### 3. 其他三项遥测指标精确定义与解释边界

- **梯度夹角（`angle_anchor_ce_deg`）**：在全部 `lora_B` 展平向量上计算 $\arccos(\text{clip}(\frac{\langle g_{\text{anc}}^{(s)}, g_{\text{ce}}^{(s)}\rangle}{\|g_{\text{anc}}^{(s)}\|_2 \|g_{\text{ce}}^{(s)}\|_2}, -1, 1))$（单位：度），对 150 步取均值。
- **Anchor 损失占比（`anchor_loss_ratio`）**：每 microbatch 计算 $\frac{\lambda_B \sum \|B_n - B_{n,\text{prev}}\|_F^2}{\mathcal{L}_{\text{CE}} + \lambda_B \sum \|B_n - B_{n,\text{prev}}\|_F^2 + 10^{-12}}$。**严格区分**：损失标量占比不等于梯度贡献占比（例如高维参数空间下大漂移配合小 $\lambda_B$ 仍可产生高损失占比但低梯度范数）。
- **`lora_B` 漂移平方（`end_b_drift_sq_by_layer_group`）**：任务结束时按浅层（`0..7`）、中层（`8..21`）、深层（`22..27`）分别累加 $\sum \|B_{n,\text{end}} - B_{n,\text{prev}}\|_F^2$。
- **AdamW 更新比例边界**：由于 AdamW 对每个参数独立按一阶/二阶矩自适应归一化（$m_t / (\sqrt{v_t}+\epsilon)$），原始梯度 L2 范数比值（无论是均值之比还是逐步行比值均值）**不可直接等同于 AdamW 最终参数更新量的比例**。后续报告将同时并列呈现“均值之比”与“逐步行比值中位数 `P50` / 均值”，杜绝歧义。
