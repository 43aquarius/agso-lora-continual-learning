# Phase 2.3.8 严格数学推导文档（`EFFECTIVE_WEIGHT_METRIC_AND_QP_PROOFS.md`）

## 1. `F_eff_W_metric` 在 $GL(r)$ 下的完整协变性证明（Task 1）

设 $W_{\text{eff}} = B A$，$M = B^\top B \in \mathbb{R}^{r \times r}$（满列秩），历史锚点 $R = \Delta A_{\text{old}} \in \mathbb{R}^{r \times d_{\text{in}}}$，梯度 $G_A = \nabla_A \mathcal{L} \in \mathbb{R}^{r \times d_{\text{in}}}$。对任意 $S \in GL(r)$：
$$B' = B S, \quad A' = S^{-1} A, \quad R' = S^{-1} R, \quad G_A' = S^\top G_A, \quad M' = B'^\top B' = S^\top M S$$
逐项推导：
1. **分子**：$\langle G_A', R' \rangle_F = \operatorname{tr}\!\left((S^\top G_A)^\top (S^{-1} R)\right) = \operatorname{tr}\!\left(G_A^\top S S^{-1} R\right) = \langle G_A, R \rangle_F$（**严格 $GL(r)$ 不变**）。
2. **锚点有效权重范数平方**：$\langle R', M' R' \rangle_F = \operatorname{tr}\!\left(R^\top S^{-\top} S^\top M S S^{-1} R\right) = \langle R, M R \rangle_F = \|B R\|_F^2$（**严格 $GL(r)$ 不变**）。
3. **自然梯度有效权重范数平方**（无固定阻尼）：
   $$\langle G_A', (M')^{-1} G_A' \rangle_F = \operatorname{tr}\!\left(G_A^\top S (S^{-1} M^{-1} S^{-\top}) S^\top G_A\right) = \langle G_A, M^{-1} G_A \rangle_F$$
   （**严格 $GL(r)$ 不变**）。若改用 QR 分解 $B = Q_B R_B$（$Q_B^\top Q_B = I_r$），则 $M = R_B^\top R_B$，令 $Y = R_B^{-\top} G_A$，有 $\|Y\|_F^2 = \langle G_A, M^{-1} G_A \rangle_F$，无需显式构造 $M^{-1}$ 或平方条件数。
4. **冲突分数与门控**：$\kappa' = \kappa$，故 $\mathbb{I}[\kappa' < \tau_{\text{dir}}] = \mathbb{I}[\kappa < \tau_{\text{dir}}]$（**严格 $GL(r)$ 不变**）。
5. **输出梯度协变性**：
   $$G_{\text{out}}' = G_A' - \alpha M' R' = S^\top G_A - \alpha (S^\top M S)(S^{-1} R) = S^\top (G_A - \alpha M R) = S^\top G_{\text{out}}$$
   其中 $\alpha = \mathbb{I}[\kappa < \tau_{\text{dir}}] \frac{\langle G_A, R \rangle_F}{\langle R, M R \rangle_F}$（标量不变）。故投影算子**严格 $GL(r)$ 协变**。
6. **固定 $B$ 下的自然梯度有效权重更新不变性**：
   $$\Delta W_{\text{nat}}' = -\eta B' (M')^{-1} G_{\text{out}}' = -\eta (BS)(S^{-1} M^{-1} S^{-\top})(S^\top G_{\text{out}}) = -\eta B M^{-1} G_{\text{out}} = \Delta W_{\text{nat}}$$
   （**严格 $GL(r)$ 不变**）。
7. **固定各向同性阻尼的破坏**：若用 $M_{\text{reg}} = M + \lambda I_r$（$\lambda > 0$），则 $M' + \lambda I_r = S^\top (M + \lambda S^{-\top} S^{-1}) S \ne S^\top (M + \lambda I_r) S$（除非 $S \in O(r)$），因此当 $S$ 非正交且 $\lambda$ 不可忽略时，$\kappa'$ 发生漂移（Task 1 实测：`fixed_damping_1e-04` 在 `cond(S)=1000` 时 `Δκ = 0.1137`）。
8. **秩亏 $B$ 的真反向传播条件**：在真实反向传播中 $G_A = B^\top \nabla_W \mathcal{L} \in \operatorname{range}(M)$，此时使用相对阈值 SVD 伪逆 $M^+$ 满足 $M^+ M = \Pi_{\operatorname{range}(M)}$，保持协变；而 Task 1 中人工构造的 `rank4_deficient` 合成 $G_A$ 含 $\ker(B)$ 非零分量（真实反传不可能出现），导致 $|\kappa| > 1$（实测 `k0 = -1.0018`），提示实现中应对 `B` 秩亏或 $\|B\|_F = 0$ 做零/低秩旁路保护。

---

## 2. 实际优化器（SGD / AdamW）与 $A/B$ 联合更新的不变性边界（Task 2）

- **联合 $A/B$ 欧氏 SGD**：$\Delta W_{\text{SGD}} = -\eta (B G_A + G_B A) + \eta^2 G_B G_A$。在 $S \in O(r)$ 下 $S S^\top = I_r$，故联合 SGD **严格 $O(r)$ 不变**；在非正交 $S \in GL(r)$ 下 $S S^\top \ne I_r$，故欧氏 SGD 本身不具 $GL(r)$ 不变性。
- **联合 $A/B$ AdamW**：AdamW 的二阶矩 $v_t = \beta_2 v_{t-1} + (1 - \beta_2) (G_A \odot G_A)$ 为**逐元素坐标轴对齐预处理**，即便在纯正交变换 $S \in O(r)$ 下，$(S^\top G_A)^{\odot 2} \ne S^\top (G_A^{\odot 2})$，因此 **AdamW 本身在无任何投影时也不满足 $O(r)$ 或 $GL(r)$ 不变性**（仅满足置换矩阵 $S$ 不变性）。

---

## 3. `G_eff_W_metric` 的双重不变性（$O(k) \times GL(r)$，Task 3）

定义 $R_\parallel = R P = (R U) U^\top$（$P = U U^\top$，FP64 构造），叠加相对子空间能量守卫 $\frac{\|R_\parallel\|_F}{\|R\|_F} > 10^{-4}$，再将 $R_\parallel$ 代入无阻尼 `F_eff_W_metric`：
- **输入子空间 $O(k)$ 不变**：$U \mapsto U Q$（$Q \in O(k)$）不改变 $P = U U^\top$，故 $R_\parallel$ 严格不变；
- **LoRA rank $GL(r)$ 协变**：$R'_\parallel = (S^{-1} R) P = S^{-1} R_\parallel$，保持与 $R$ 完全相同的逆变法则，故整体**同时严格满足 $O(k)$ 不变与 $GL(r)$ 协变**（Task 3 实测 `10/10 PASS`）。

---

## 4. 多历史联合约束精确对偶 QP（Task 4）

### 4.1 一次性顺序投影（F4）的反例
设两个非正交历史锚点 $R_1 = e_1$，$R_2 = -0.7 e_1 + 0.7 e_2$（在有效权重度量 $M$ 下夹角为钝角），当前梯度 $G_A = M(0.3 e_1 + 1.0 e_2)$ 同时与 $R_1, R_2$ 冲突（$\langle G_A, R_1 \rangle > 0, \langle G_A, R_2 \rangle > 0$）。一次性顺序投影先消去 $R_1$ 分量，再对 $R_2$ 投影时会沿 $-M R_2 = +0.7 M e_1 - 0.7 M e_2$ 偏移，重新引入与 $R_1$ 的正冲突（Task 4 实测 `S1_onepass_seq` 最大约束违反达 **`1.762`**，且严重依赖历史顺序 `order_diff = 0.739`）。

### 4.2 $GL(r)$-协变精确对偶二次规划（Dual QP）
在自然梯度有效权重度量 $\|\cdot\|_{M^{-1}}$ 下求解最小扰动联合约束：
$$\min_{G_{\text{out}}} \frac{1}{2} \langle G_{\text{out}} - G_A,\; M^{-1}(G_{\text{out}} - G_A) \rangle_F \quad \text{s.t.} \quad \langle G_{\text{out}}, R_s \rangle_F \le 0, \;\; \forall s \in \{1, \dots, m\}$$
由于 $G_{\text{out}} = 0$ 恒为可行解，约束锥**永远非空且闭凸**（即使 $R_2 = -R_1$ 时退化为超平面 $\langle G_{\text{out}}, R_1 \rangle_F = 0$）。由 KKT 条件，设 $K_{ij} = \langle R_i, M R_j \rangle_F = \langle H_i, H_j \rangle_F$（$m \times m$，$GL(r)$ 不变）、$b_s = \langle G_A, R_s \rangle_F$（$GL(r)$ 不变），对偶问题为：
$$\lambda^* = \arg\min_{\lambda \in \mathbb{R}_{\ge 0}^m} \frac{1}{2} \lambda^\top K \lambda - b^\top \lambda, \qquad G_{\text{out}}^* = G_A - \sum_{s=1}^m \lambda_s^* M R_s$$
- **全部 $m$ 个约束同时满足**：$\max_s \langle G_{\text{out}}^*, R_s \rangle_F = 0$；
- **严格顺序无关且 $GL(r)$ 协变**：$K, b, \lambda^*$ 均为 $GL(r)$ 标量不变量，仅依赖于锚点集合而非顺序；
- **极低开销**：在 4 任务流中 $m \le 3$，枚举 $2^m \le 8$ 个有效集（校验原始+对偶可行性）仅需 FP64 小矩阵求解。
