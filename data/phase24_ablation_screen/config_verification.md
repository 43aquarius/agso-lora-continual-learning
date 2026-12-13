# 四组候选方法代码实现与配置核验报告 (`config_verification.md`)

- **核验依据源码**：
  - 核心训练与投影实现：`kaggle_kernels/phase23_confirmatory/train_phase23.py`
  - 六任务压力基准驱动：`kaggle_kernels/phase24_stress_pilot/run_stress_pilot.py`
- **历史基线保护**：不修改 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`、`paper/` 或任何历史结果目录。

---

## 一、逐项代码实现核验（回答第 1–7 核对点）

### 1. B-anchor 实际约束参数与损失计算
- **代码位置**：`train_phase23.py` `compute_b_anchor_loss`（L195–231）、训练期调用（L1030–1039）、任务末快照更新（L1092–1094）。
- **实际行为**：
  - 仅在 `use_b_anchor = cfg.method in ("b_anchor_only", "mid_agso_lora", "mid_agso_self_anchor") and cfg.lam_b > 0`（L927）且 `t_idx > 0` 时生效。
  - 默认 `b_anchor_layers="all"`，`layer_in_scope` 对全部 28 层（每层 `q_proj, v_proj, up_proj, down_proj` 共 112 个 `lora_B` 参数张量）均返回 `True`。
  - 默认 `b_norm_mode="raw_sum"`，计算未归一化平方和 $\mathcal{L}_B = \sum_{n \in \text{all}} \|B_n - B_{n,\text{prev}}\|_F^2$，总损失为 `loss = loss + cfg.lam_b * b_reg`（`lam_b = 0.05`）。
  - 每个任务结束后，将 `prev_b_snapshots[n]` 更新为当前任务的 `lora_B` 权重快照（即锚定到**紧邻上一任务 $t-1$** 的参数）。

### 2. A-projection 实际作用梯度与触发条件
- **代码位置**：`train_phase23.py` `use_a_proj`（L926）、梯度投影循环（L1050–1068）、`SubspaceBank.project_grad_agso`（L367–410）。
- **实际行为**：
  - 仅在 `use_a_proj = cfg.method in ("a_proj_only", "mid_agso_lora", "mid_agso_self_anchor")`、`t_idx > 0`、且满足 `layer_in_scope(n, cfg.a_proj_layers, num_layers=28)` 时触发。
  - `a_proj_layers="mid"` 时，`mid_lo = int(28*0.30) = 8`、`mid_hi = int(28*0.75) = 21`，即作用于 **第 8–21 层（共 14 层、56 个 `lora_A` 张量）** 的梯度。
  - 在 `optimizer.step()` 与 `clip_grad_norm_` 之前，在 FP32 下计算更新方向 $-g_i$ 与历史正交基 $u_j$ 的余弦对齐度 $c_{i,j} = -\frac{(G U_{\text{hist}})_{i,j}}{\|g_i\|_2 + \epsilon}$，当 $c_{i,j} < \tau$ 时将对应历史基分量从梯度中减去。

### 3. $\tau = 0.0$ 的真实代码语义
- **代码位置**：`train_phase23.py` L394–399。
- **实际行为**：`conflict_mask = (update_cos < 0.0).float()`，即只要更新方向 `-g_i` 与历史基 `u_j` 成钝角（余弦为负，等价于梯度与历史基正相关），就触发投影移除；无任何隐藏特殊分支。在高维各向同性近似下约触发 **50%** 的 `(rank, basis_dim)` 对，属于实质性的半空间冲突正交投影（干预强度远高于 $\tau=-0.15$ 的 `<0.05%`）。

### 4. $\tau = +\infty$ 的真实代码语义（关键核验！）
- **代码位置**：`train_phase23.py` L396。
- **重要纠偏**：`conflict_mask = (update_cos < tau).float()`。当 `tau = float("inf")`（`+∞`）时，对于所有有限浮点数 `update_cos`，`update_cos < +inf` **恒为 `True`（`1.0`）**。
- 因此，在代码中 **`tau = +∞` 意味着移除 100% 历史子空间分量（即 `strict` 严格正交投影对照，`gate_ratio = 1.0`）**，**绝不是**“不移除梯度方向”（若不移除则应为 `tau = -inf`）。这与 `PHASE_2_3_PREREGISTRATION.md` 第 3.1 节及配置表名称 `A-projection strict 对照 | τ=+∞` 完全一致。

### 5. `mid_agso_lora` 是否同时启用两种机制
- **已确认**：`cfg.method == "mid_agso_lora"` 同时满足 `use_a_proj=True`（L926）和 `use_b_anchor=True`（`lam_b=0.05 > 0`, L927），在 `t_idx > 0` 时既向 loss 添加 `lam_b * b_reg`，又在反向后对 L8–21 的 `lora_A` 梯度执行 `project_grad_agso`。

### 6. 四组固定控制条件一致性
- 四组均严格锁定：`Qwen/Qwen2.5-1.5B-Instruct`、`train_seed=42`、`data_split_seed=42`、6 任务顺序 `T1_Finance -> T2_ARC_Science -> T3_GSM8K_Math -> T4_BoolQ -> T5_CommonsenseQA -> T6_AGNews` + 相同 160 题 `MMLU-mini`、`STRESS_TRAIN_SAMPLES=800`、`STRESS_EPOCHS=3`、`STRESS_LR=5e-4`、`BATCH_SIZE=4`、`GRAD_ACCUM=4`、`AdamW(lr=5e-4, wd=0.01)`、`LoraConfig(r=16, alpha=32, dropout=0.05, target_modules=["q_proj","v_proj","up_proj","down_proj"])`，且在每组模型初始化前调用 `set_seed_frozen(42)` 保证初始 LoRA 权重一致。

### 7. $\lambda_B=0.05$ 的实际正则强度可比性与遥测补齐需求
- 组 A（`b_anchor_only`）与组 D（`mid_agso_lora`）均使用相同的 `b_anchor_layers="all"` 与 `b_norm_mode="raw_sum"`，名义公式完全一致；但由于组 D 同时对 `A` 施加梯度投影会间接改变 `B` 的梯度轨迹，两组**实际产生的 `b_anchor_loss` 与占比可能不同**。
- **代码遥测缺口（将在独立新目录 `kaggle_kernels/phase24_ablation_screen/` 中无侵入补齐，不改 `train_phase23.py` 与 `train_loop4.py`）**：
  1. 补齐 `intervention_trigger_count`（精确整数触发次数与总元素数）及按任务的 `R_removed`、`novel_a_subspace_coverage`（新方向保留比例）；
  2. 补齐按任务的 `b_anchor_loss` 均值/末值、`b_anchor_loss / total_loss` 占比及分模块类型/层组（shallow/mid/deep）的 `lora_B` 约束漂移统计。

---

## 二、四组候选实验实际配置映射表

| 实验组 | `run_id` | `method` | `a_proj_layers` | `agso_tau` | `b_anchor_layers` | `lam_b` | `b_norm_mode` | 实际执行路径 |
|---|---|---|---|---|---|---|---|---|
| **A** | `p24_bonly_s42` | `b_anchor_only` | `none` | `0.0`（未启用） | `all` (L0–27) | `0.05` | `raw_sum` | 仅启用 `compute_b_anchor_loss` |
| **B** | `p24_aonly_tau0_s42` | `a_proj_only` | `mid` (L8–21) | `0.0` | `none` | `0.0` | `raw_sum` | 仅启用半空间 `project_grad_agso` |
| **C** | `p24_aonly_strict_s42` | `a_proj_only` | `mid` (L8–21) | `+inf` | `none` | `0.0` | `raw_sum` | `update_cos < +inf` 恒真，100% 严格正交 |
| **D** | `p24_agso_tau0_s42` | `mid_agso_lora` | `mid` (L8–21) | `0.0` | `all` (L0–27) | `0.05` | `raw_sum` | 同时启用 `B-anchor` + `Mid-AGSO (τ=0.0)` |

---

## 三、GPU 预算与资源预估（等待授权后执行）

- **单 run 实测基准**（来自 `results_phase24_stress_pilot.json`）：`29.35 min` / run，峰值显存 `11215.27 MB`（T4 16 GB 显存余量 ~4.8 GB，无 OOM 风险）。
- **四组初筛总预算**（复用已完成的 `seq_lora` s42，仅跑 A/B/C/D 4 组）：预计 **`4 × 30 min ≈ 120 min`（约 `2.00 GPU 小时`）**。
- **当前状态**：前置核验全部通过，**`READY_FOR_SINGLE_SEED_SCREEN`**，尚未启动任何新 GPU 任务，等待你的明确授权后即可推送运行。
