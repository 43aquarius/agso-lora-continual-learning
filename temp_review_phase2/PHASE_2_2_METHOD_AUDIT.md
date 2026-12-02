# Phase 2.2 方法实现与专项代码独立审计报告 (`PHASE_2_2_METHOD_AUDIT.md`)

- **仓库分支**：`main`
- **完整 HEAD Commit SHA**：`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`
- **审计检查的核心源码文件**：
  - `kaggle_kernels/h1_h2_inner_loop/train_h1_h2.py`（579 行，Commit `7f3a82081f70`）
  - `kaggle_kernels/h3_h4_inner_loop/train_h3_h4.py`（600 行，Commit `8467dd1f42c5`）
  - `kaggle_kernels/rigor_loop3/train_loop3.py`（607 行，Commit `9c1b24fbb3f2`）
  - `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`（608 行，Commit `fca67a204eb6`）
  - `src/subspace_utils.py`、`src/eval_metrics.py`、`paper/agso_lora_paper.tex`

---

## 一、从实际代码还原 AGSO-LoRA 真实算法流程（以 `train_loop4.py` 为准）

### 1.1 模型与 LoRA 结构（L49–62, L365–385）
- **基础模型**：`Qwen/Qwen2.5-1.5B-Instruct`（28 层，`d_model=1536, d_ff=8960`）与 `HuggingFaceTB/SmolLM2-1.7B-Instruct`（24 层，`d_model=2048, d_ff=8192`），冻结权重以 `torch.float16` 加载至单张 Tesla T4 GPU（`use_cache=False`）。
- **LoRA 注入配置（L372–379）**：`r=16`、`lora_alpha=32`、`lora_dropout=0.05`、`bias="none"`、`target_modules=["q_proj", "v_proj", "up_proj", "down_proj"]`（每层 4 个线性投影）。
- **A / B 矩阵形状与数值精度**：`lora_A` 形状为 `(r, d_in)`，`lora_B` 形状为 `(d_out, r)`；所有 `requires_grad=True` 参数在 L381–383 显式转换为 `float32`，前向传播使用 `torch.amp.autocast('cuda', dtype=torch.float16)`。
- **中间层选择规则（L173–179）**：`is_mid_layer(module_name, num_layers)` 解析模块名中的 `.layers.<idx>.`，判定 `int(num_layers * 0.30) <= idx <= int(num_layers * 0.75)`。
  - `Qwen2.5-1.5B`（28 层）：选中 **L8–L21（14 层，50%）**。
  - `SmolLM2-1.7B`（24 层）：选中 **L7–L18（12 层，50%）**。代码确实实现了按 `model.config.num_hidden_layers` 的动态适配，但**目前从未实现过随机层（Random-layer）对照**。

### 1.2 历史子空间构建的真实方式（重要发现！L111–129）
- **代码实际保存的是历史 LoRA-$A$ 权重的行空间，而非历史梯度样本的 SVD！**
- 在任务 $t$ 训练结束时（L510–513），对每个中层 `lora_A` 参数 $A_t \in \mathbb{R}^{r \times d_{\text{in}}}$，执行 `SubspaceBank.update_from_lora_a()`（L119–129）：
  1. 转置得 `new_vecs = A_t.detach().float().t()` $\in \mathbb{R}^{d_{\text{in}} \times r}$。
  2. 若 `module_name` 已有历史基 `U_hist` $\in \mathbb{R}^{d_{\text{in}} \times k}$，直接列拼接 `combined = torch.cat([U_hist, new_vecs], dim=1)` $\in \mathbb{R}^{d_{\text{in}} \times (k+r)}$。
  3. 对 `combined` 做 Thin SVD：`u, s, _ = torch.linalg.svd(combined, full_matrices=False)`。
  4. 按奇异值平方累积能量占比 $\ge 0.95$ 截断，且上限 `max_basis_dim = 64`，保存 `u[:, :k].cpu()`。
- **关键数值隐患（已确认）**：`U_hist` 的列向量均为单位范数（$\|u_j\|_2 = 1$），而未经归一化的 `new_vecs = A_t.T` 每列范数通常显著小于 1（Kaiming 初始化尺度 $\sim O(1/\sqrt{d_{\text{in}}})$）。**直接拼接而不对 `new_vecs` 做列归一化或正交化，会导致 SVD 奇异值能量天然偏向旧基 `U_hist`，新任务子空间在 95% 能量截断下容易被低估或丢弃！**

### 1.3 Alignment-Gated Projection 逐行追踪（L146–170, L486–504）
- 仅当 `t_idx > 0` 且处于梯度累积步末端（`step_acc % GRAD_ACCUM == 0` 或最后一批）时执行（L486–492）：
  1. 取出已累积的 `float32` 梯度 `g = p.grad.float()` $\in \mathbb{R}^{r \times d_{\text{in}}}$，此时 `g` 是 4 个 micro-batch 除以 `GRAD_ACCUM=4` 后反向传播累加的结果。
  2. 计算内积系数 `coeffs = g @ u_hist` $\in \mathbb{R}^{r \times k}$（L163）。
  3. 计算每行梯度范数 `row_norms = norm(g, dim=1, keepdim=True).clamp(min=1e-8)`（L164）。
  4. 计算更新方向 `-g` 与单位正交基 `u_hist` 的逐元素余弦对齐度：`update_cos = -coeffs / row_norms`（L165）。
  5. 生成冲突掩码 `conflict_mask = (update_cos < tau).float()`（L166），并记录 `conflict_mask.mean()`。
  6. 计算冲突投影 `proj_conflict = (coeffs * conflict_mask) @ u_hist.t()`（L168–169），输出 `p.grad = (g - proj_conflict).to(orig_dtype)`（L170）。
- **投影后的后续处理（关键优化器交互隐患！）**：
  - 紧接在投影之后（L501–504），代码依次执行：`clip_grad_norm_(trainable_params, 1.0)` → `optimizer.step()` → `scheduler.step()` → `optimizer.zero_grad()`。
  - **已确认问题**：`optimizer` 是 `AdamW(lr=2e-4, weight_decay=0.01)`（L410）。`AdamW` 会对投影后的梯度做逐元素动量加权与二阶矩自适应缩放（各坐标缩放因子不同），并叠加解耦权重衰减 `W <- (1 - lr*wd)*W`。因此，**实际施加在 $A$ 上的参数更新 $\Delta A$ 并不严格正交于被门控的历史基向量**。

### 1.4 A / B 非对称处理（L470–475, L514–515）
- **LoRA-$A$**：仅在**中层**（L8–21 / L7–18）执行反向传播后梯度空间正交投影，无显式权重惩罚。
- **LoRA-$B$**：在**全部层**（L0–27 / L0–23）加入损失函数惩罚 `loss = loss + lam_b * sum((p - prev_b_snapshots[n]) ** 2)`（L471–475），其中 `prev_b_snapshots[n]` 在每个任务结束时更新为上一个任务的快照 $B_{t-1}^{(l)}$（滚动锚定，L515）。

---

## 二、专项代码问题检查（`train_loop4.py` 与全局训练循环）

### 2.1 `train_loop4.py` 中 `mid_agso_salience_topk` 不可达分支核查
1. **死代码是否确实存在？** **是，已确凿证实。** 在 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` 中，L488 外层判断为 `if method in ("mid_agso_lora", "mid_agso_long_anchor") and t_idx > 0:`，而其内部的 L493 写着 `if method == "mid_agso_salience_topk":`。因为 `"mid_agso_salience_topk"` 不在外层元组中，L493–499 为 **100% 不可达死代码**。同理，L467 的 `if method == "o_lora"` 在 Loop 4 中也从未被调用。
2. **`run_006` 是否实际执行了 `salience_topk`？** **是，确凿执行。** `run_006` 运行于 Inner Loop 2 的 `kaggle_kernels/h3_h4_inner_loop/train_h3_h4.py`（Commit `8467dd1f`），该脚本 L486 的外层判断为 `if method in ("mid_agso_lora", "mid_agso_salience_topk", "mid_agso_self_anchor") and t_idx > 0:`，L491–497 完全可达且实际执行。`kernel_v3.log` 完整记录了 `[run_006]` 与 `[run_005]` 在 T2–T4 上截然不同的精度轨迹（`OP=72.81%` vs `73.86%`，`FWT=+4.72%` vs `+4.17%`，`BWT=-4.03%` vs `-0.41%`）。
3. **对原始实验有效性的影响**：**不影响 `run_006` 或 `run_013`–`run_018` 的任何数值结果**，仅属于从 `train_h3_h4.py` 复制演进到 `train_loop3.py` / `train_loop4.py` 时未清理干净的冗余代码。

### 2.2 其他潜在实现问题逐项检查

| 检查项 | 审计结果 | 代码行号与详细说明 |
|---|---|---|
| 梯度是否意外累积 / 错误时机清零 | **正常** | L439 循环前清零；L482 按 `loss / GRAD_ACCUM` 反向传播；L486 每满 `GRAD_ACCUM=4` 或末批触发更新并在 L504 清零。 |
| 投影是否发生在 `optimizer.step()` 之前 | **正常** | L492 投影 → L501 梯度裁剪 → L502 `optimizer.step()`，顺序正确。 |
| 权重衰减是否影响比较公平性 | **同条件一致，但影响正交严格性** | 所有方法统一使用 `AdamW(lr=2e-4, weight_decay=0.01)`（L410），横向公平；但如 1.3 节所述，AdamW 自适应缩放与 `wd=0.01` 会削弱投影后的严格正交性。 |
| 任务边界优化器状态是否重置 | **所有方法均重置** | L410 在 `for t_idx, task in enumerate(tasks):` 内部重建 `AdamW`，所有方法（含 `seq_lora`）在任务切换时均清空动量。 |
| 不同参数组是否采用不同学习率 | **否** | 所有 `requires_grad` 参数共用 `lr=2e-4`。 |
| 历史状态是否意外跨实验污染 | **无污染** | 每次 `run_experiment()` 独立重新加载 `base_model`、新建 `SubspaceBank()` 与空字典 `prev_b_snapshots`，并在末尾 `del model, base_model; gc.collect(); torch.cuda.empty_cache()`（L556–559）。 |
| 评估阶段是否错误改变模型状态 | **安全** | `eval_mc_task` / `eval_gsm8k_task` 均带 `@torch.no_grad()` 与 `model.eval()`；`eval_gsm8k_task` 临时将 `tokenizer.padding_side = "left"` 并在结束时恢复为 `"right"`（L318, L340）；下一个任务训练前 L408 显式调用 `model.train()`。 |
| `o_lora` 惩罚项实现公平性（重要！） | **与原论文设定不同** | 原版 O-LoRA（Wang et al., EMNLP 2023）为每个任务新建独立 $(A_t, B_t)$ 分支并冻结旧分支；本仓库 `run_002` 将惩罚项施加在**单个共享活跃 $A$ 矩阵**上（L468–469），因此 `run_002` 只能代表“单共享适配器下直接套用 O-LoRA 惩罚项的失效”，**不能代表多分支原版 O-LoRA 的性能**，论文中必须严格区分。 |

---

## 三、论文描述与真实代码不一致清单

1. **SVD 拼接未归一化**：论文 Eq.(1) 写为 $\text{SVD}([U_{\text{hist}}^{(l)}, (A_t^{(l)})^\top])$，与代码一致，但未披露两者列范数不匹配导致的奇异值能量偏置。
2. **AdamW 破坏严格正交性未说明**：论文 Eq.(4) 仅写投影梯度 $\tilde{G}_{\text{AGSO}}$，未说明后续 `AdamW` 逐元素自适应缩放与 `weight_decay=0.01` 使实际权重增量偏离投影子空间。
3. **方法命名与真实核心贡献的偏差**：`run_013`（纯 `b_anchor_only`）已达到 `CCS=86.38`（贡献了相对 `seq_lora` 约 83% 的 CCS 增量），而 `run_011` 中 `0.02%` 门控仅提供额外 `+0.63% OP / +0.72 CCS`（且目前仅在单种子 `seed=42` 对比了 `b_anchor_only`）。论文标题和摘要当前过度突出“Alignment-Gated Projection”，对“$B$-矩阵滚动 L2 锚定”的主导作用交代不足。
4. **文本版本撕裂**：如 Phase 2.1 所述，论文 Abstract / Table 1 / Section 5.1 仍残留 `12-run / 139.9 GPU-minutes`，作者栏含 `Autonomous Research Agent` 与内部自审背书。
