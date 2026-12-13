# Phase 2.4 两项机制假设与可检验预测

本轮仅做单变量独立验证，严格隔离两个机制（**不同时修改 `svd_mode` 与 $\lambda_B$**），全部运行固定 `seed=42`、六任务压力基准与超参数，不作统计显著性声称。

## 实验 A：SVD 子空间构建方式（`svd_mode`: `raw` vs `norm_cols`）

### 机制假设（Hypothesis A）
在 `a_proj_only`（`tau=0.0`, `a_proj_layers="mid"`, `lam_b=0.0`）下：
- `svd_mode="raw"` 将单位范数的历史基 $U_{\text{old}}$ 与较小范数的原始 $A_t^\top$ 直接拼接做 SVD 并按 95% 能量截断，导致 T2–T6 的新方向几乎未被历史子空间吸收（`novel_direction_retention` 仅 `0.96%–2.46%`），使历史子空间实际上长期停留在 T1 子空间附近。
- 改为 `svd_mode="norm_cols"`（将 $A_t^\top$ 每列归一化为单位范数后再与 $U_{\text{old}}$ 拼接）后，新任务方向获得与历史基可比的奇异值权重，历史子空间能够真实随任务演进。

### 可检验预测与判定标准
| 判定结论 | 需满足的实证条件 |
|---|---|
| `HYPOTHESIS_SUPPORTED` | (1) T2–T6 `novel_direction_retention` 从 `<3%` 显著恢复（如 `>20%`）且子空间维度 $k_t$ 随任务增长；(2) `R_removed` 未退化为零（非靠“投影消失”换取表面改善）；(3) 相比 `raw` 对照组（`OP=65.90, BWT=-8.25, Fin=-23.34, GSM8K=-16.25`），`OP` 与 `BWT` 同步改善（至少 `+1.5 pp`），且未引入新的严重任务退化或 GSM8K 学习崩塌。 |
| `HYPOTHESIS_PARTIALLY_SUPPORTED` | (1) `novel_direction_retention` 与子空间演进明显恢复，确认尺度失衡机制存在；但 (2) 实际任务表现仅部分改善（例如改善了 Finance/BWT 但 OP 无提升，或提升了学习能力但遗忘无改善），或仅与 `seq_lora`（`OP=69.72, BWT=-5.75`）持平。 |
| `HYPOTHESIS_NOT_SUPPORTED` | `norm_cols` 既未有效恢复新方向吸收/未带来有意义的下游任务改善，或导致 OP/BWT/GSM8K 明显恶化（注：若仅保留率上升而下游表现无改善，不得称为方法改进）。 |
| `INCONCLUSIVE` | 出现 NaN/OOM、配置偏离或预算不足导致实验未能完成。 |

## 实验 B：B-anchor 正则化强度（$\lambda_B \in \{0.05, 0.01, 0.005\}$）

### 机制假设（Hypothesis B）
在 `b_anchor_only`（`b_anchor_layers="all"`, `b_norm_mode="raw_sum"`, `a_proj_layers="none"`）下：
- $\lambda_B=0.05$ 在分类任务 T2/T4/T5/T6 上造成 `anchor_loss_ratio` 高达 `57.6%–72.0%`，虽极强保持了 T1 Finance（`-0.83 pp`），却明显压制了 T3 GSM8K 学习准确率（`43.75%`，低于 `seq_lora` 的 `48.75%`）并导致 GSM8K 最终遗忘达到 `-20.00 pp`。
- 将 $\lambda_B$ 降至 `0.01` 或 `0.005` 应能将 Anchor 损失与梯度拉回合理约束区间，恢复 GSM8K 的新任务学习能力并缩小数学与分类任务的失衡，同时不使 Finance 等旧任务遗忘大幅恶化。

### 可检验预测与判定标准
| 判定结论 | 需满足的实证条件 |
|---|---|
| `HYPOTHESIS_SUPPORTED` | 至少一个较低 $\lambda_B \in \{0.01, 0.005\}$ 满足：(1) 分类任务 `anchor_loss_ratio` 明显下降至合理约束区（如 `<40%`）且 Anchor/CE 梯度比回落；(2) GSM8K 学习准确率较 `43.75%` 明显恢复（接近或达到 `seq_lora` 的 `48.75%`）；(3) T1 Finance 遗忘仍明显优于 `seq_lora`（`-9.17 pp`），未出现大幅崩塌；(4) 整体 `OP` 与 `BWT` 均优于或同步改善于 `seq_lora`（`69.72 / -5.75`）且较 $\lambda_B=0.05$（`70.90 / -3.67`）展现更优的学习-保持平衡。 |
| `HYPOTHESIS_PARTIALLY_SUPPORTED` | Anchor 占比下降且 GSM8K 学习恢复（证实过强正则化压制学习的机制），但伴随 Finance 遗忘明显加剧或 `OP` / `BWT` 无法同时改善（典型的精度-遗忘权衡，而非帕累托改进）。 |
| `HYPOTHESIS_NOT_SUPPORTED` | 降低 $\lambda_B$ 后 GSM8K 学习未恢复，或整体性能全面不如 $\lambda_B=0.05$ 与 `seq_lora`。 |
| `INCONCLUSIVE` | 出现 NaN/OOM、配置偏离或预算中断导致无法完成对照。 |
