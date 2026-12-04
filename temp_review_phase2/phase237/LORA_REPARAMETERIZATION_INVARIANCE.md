# Phase 2.3.7 Task 1：LoRA $GL(r)$ 参数化不变性审计（`LORA_REPARAMETERIZATION_INVARIANCE.md`）

> **原始数据**：`temp_review_phase2/phase237/output/task1_lora_reparameterization_invariance.csv`（Tesla T4，种子 `23701`，35 行 = 7 种 $GL(r)$ 变换 × 5 种方法）。

---

## 1. 数学推导：变量替换下的精确链式变换

设 LoRA 有效权重增量为 $\Delta W = B A$（$B \in \mathbb{R}^{d_{\text{out}} \times r}$，$A \in \mathbb{R}^{r \times d_{\text{in}}}$）。对任意可逆矩阵 $S \in GL(r)$，定义等价参数化：
$$B' = B S, \qquad A' = S^{-1} A \implies B' A' = B S S^{-1} A = B A$$
记原坐标与新坐标之间映射为 $A = S A'$，则损失函数 $\mathcal{L}(B A) = \mathcal{L}(B' A')$ 对 $A'$ 的梯度与历史位移满足**不同的逆变/协变法则**：
1. **梯度（协变）**：由链式法则 $\langle \nabla_{A'} \mathcal{L}, \delta A' \rangle_F = \langle \nabla_A \mathcal{L}, S \delta A' \rangle_F = \langle S^\top \nabla_A \mathcal{L}, \delta A' \rangle_F$，得：
   $$\nabla_{A'} \mathcal{L} = S^\top \nabla_A \mathcal{L}$$
2. **历史参数位移（逆变）**：
   $$\Delta A'_{\text{old}} = S^{-1} \Delta A_{\text{old}}$$
3. **投影后梯度回映检验**：若算法在坐标变换下协变，则新坐标投影结果 $G'_{\text{out}}$ 回映到原坐标 $S^{-\top} G'_{\text{out}}$ 须等于原坐标投影结果 $G_{\text{out}}$；同时在自然/黎曼度量 $M = B^\top B$ 下的有效权重更新 $\Delta W_{\text{nat}} = -\eta B (B^\top B)^{-1} G_{\text{out}}$ 须保持不变。

---

## 2. 实测结果（全部 7 类变换均验证 $e_W \le 3.0 \times 10^{-15}$，容差 `1e-4`）

| 方法 | `01_identity` | `02_rand_orth` ($O(r)$) | `03_rot_90_180` | `04_perm` | `05_diag_100x` | `06_cond10` | `07_cond100` | `grad_cov` | `effW_sgd` | `effW_nat` |
|---|---|---|---|---|---|---|---|---:|---:|---:|
| **`D_orig_agso`** | `0.0` (T) | `0.2069` (**F**) | `0.1877` (**F**) | `0.0` (T) | `5e-8` (T) | `0.3471` (**F**) | `2.2165` (**F**) | `3/7` | `2/7` | `3/7` |
| **`F_rowwise`** | `0.0` (T) | `0.0889` (**F**) | `0.0` (T) | `0.0` (T) | `4e-8` (T) | `1.0103` (**F**) | `2.2784` (**F**) | `4/7` | `3/7` | `4/7` |
| **`G_rowwise`** | `0.0` (T) | `0.0538` (**F**) | `0.0` (T) | `0.0` (T) | `4e-8` (T) | `0.2619` (**F**) | `1.8440` (**F**) | `4/7` | `3/7` | `4/7` |
| **`F_matrix_fro`** (方案 B) | `0.0` (T) | `4e-8` (**T**) | `0.0` (**T**) | `0.0` (**T**) | `1.9489` (**F**) | `1.1814` (**F**) | `1.7337` (**F**) | `4/7` | `4/7` | `4/7` |
| **`F_eff_W_metric`** (方案 C/D) | `0.0` (T) | `4e-8` (**T**) | `0.0` (**T**) | `0.0` (**T**) | `4e-8` (**T**) | `7e-8` (**T**) | `3.9e-7` (**T**) | **`7/7`** | `4/7`\* | **`7/7`** |

> \*注：普通欧氏 SGD 步本身（$- \eta B G_A$）在非正交 $S \in GL(r)$ 下不具有 $GL(r)$ 不变性（$B' G'_A = B S S^\top G_A \ne B G_A$），仅在 $O(r)$ 下不变（故 `F_eff_W_metric` 在 `effW_sgd` 上为 `4/7`，而在 $GL(r)$ 协变梯度 `grad_cov` 与有效权重自然步 `effW_nat` 上均为 **`7/7` 精确通过**）。

---

## 3. 核心缺陷确认与五类改进方向分析（Task 1.5）

**明确裁决**：Phase 2.3.6 中的逐行 **`F_rowwise` 与 `G_rowwise` 存在真实的 LoRA rank 坐标参数化缺陷**——即使在最基本的随机正交 rank 旋转 $S \in O(r)$ 下，两者仍产生 `5.4%–9.2%` 的梯度与有效权重更新差异；在非正交 $GL(r)$（`cond=10/100`）下差异飙升至 `26%–228%` 并引发 `12.5%–25%` 掩码翻转。

| 改进方向 | 数学定义与不变性 | 复杂度（计算 / 存储） | 语义变化与 T4 适用性 | 潜在退化风险 |
|---|---|---|---|---|
| **A. 保留逐行参考 + 坐标规范** | 类似 `SOAR`（`arXiv:2610.16664`）将 $A$ 约束在 Stiefel 流形或固定坐标；不改算法则仍非 $O(r)$ 不变 | $O(rd)$ / $O(rd)$ | 依赖额外正交约束优化器，偏离标准 AdamW LoRA | 若无显式流形约束，训练中 rank 坐标仍会自由旋转 |
| **B. 整体矩阵 Frobenius 门控 (`F_matrix_fro`)** | $\kappa = \frac{-\langle G_A, R_\Delta \rangle_F}{\|G_A\|_F \|R_\Delta\|_F}$；**分子精确 $GL(r)$ 不变**（$\operatorname{tr}(-(S^\top G)^\top S^{-1} R) = -\operatorname{tr}(G^\top R)$），整体精确 **$O(r)$ 不变**（4/7） | $O(rd)$ / $O(rd)$ | 从逐行门控变为逐模块整矩阵门控；极适合 T4 | 非正交缩放下分母不不变；单模块仅 1 个标量门控，粒度较粗 |
| **C/D. 有效权重空间度量投影 (`F_eff_W_metric`)** | 以 $M = B^\top B \in \mathbb{R}^{r \times r}$ 为度量（不显式构造 $d_{\text{out}} \times d_{\text{in}}$）：$\kappa = \frac{-\langle G_A, R_\Delta \rangle_F}{\sqrt{\langle R_\Delta, M R_\Delta \rangle_F \langle G_A, M^{-1} G_A \rangle_F}}$，$G_{\text{out}} = G_A - \mathbb{I}[\kappa < \tau] \frac{\langle G_A, R_\Delta \rangle_F}{\langle R_\Delta, M R_\Delta \rangle_F} M R_\Delta$；**精确 $GL(r)$ 协变（7/7）** | $O(r^2 d + r^3)$ / $O(rd)$ | 直接衡量有效权重空间 $\Delta W = B A$ 冲突；**极适合 T4**（$r=16$ 时 $r^3$ 可忽略） | 当 $B = 0$（任务 1 初始）或 $B$ 秩亏时 $M = B^\top B$ 奇异，需阻尼 $M + \lambda I$ 并在 $\|B\|_F=0$ 时旁路 |
| **E. `G_eff_W_metric`（C/D + 子空间投影 $P$）** | 将 C/D 中的 $R_\Delta$ 替换为 $R_\Delta P$，同时满足 **输入子空间 $O(k)$ 旋转不变** 与 **LoRA rank $GL(r)$ 协变** | $O(rkd + r^2 d)$ / $O(d(k+r))$ | 统一有效权重空间与历史输入子空间；适合 T4 | 同 C/D 的 $B$ 奇异保护 + 需 `‖R_Δ P‖/‖R_Δ‖` 相对范数守卫 |
