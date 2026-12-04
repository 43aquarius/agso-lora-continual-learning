# Phase 2.3.6 数学推导文档（`MATHEMATICAL_DERIVATIONS.md`）

> **范围与边界说明**：本文档仅包含严格数学推导（理论证明）与已核验源码公式（`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` L111–170），不将理论推导与真实 LLM 持续学习效果混为一谈。

---

## 1. 原 AGSO 生产实现的严格数学基线

对应 `train_loop4.py` L119–170，设当前梯度 $G \in \mathbb{R}^{r \times d}$（第 $i$ 行为 $g_i^\top \in \mathbb{R}^{1 \times d}$，参数更新方向为 $-g_i$），历史子空间正交基 $U \in \mathbb{R}^{d \times k}$ 满足 $U^\top U = I_k$，正交投影算子为：
$$P = U U^\top \in \mathbb{R}^{d \times d}, \quad P^2 = P = P^\top$$
逐列系数、归一化余弦、掩码与输出梯度定义为：
$$C = G U \in \mathbb{R}^{r \times k}, \qquad \tilde{n}_i = \max(\|g_i\|_2, \epsilon) \; (\epsilon = 10^{-8})$$
$$c_{ij} = -\frac{C_{ij}}{\tilde{n}_i} = -\frac{\langle g_i, u_j \rangle}{\tilde{n}_i}, \qquad M_{ij}(U) = \mathbb{I}\!\left[c_{ij} < \tau\right]$$
$$G'(U) = G - \left(C \odot M(U)\right) U^\top = G - \sum_{j=1}^k (G u_j \odot m_j(U)) u_j^\top$$
其中 $m_j(U) \in \{0,1\}^r$ 为掩码矩阵 $M(U)$ 的第 $j$ 列。

---

## 2. 正交基变换下的严格推导（Task 1）

### 2.1 全局符号翻转：$U_1 = -U$
1. **投影算子**：$P_1 = (-U)(-U)^\top = U U^\top = P$（**不变**）。
2. **子空间投影梯度**：$G P_1 = G P$（**不变**）。
3. **系数矩阵**：$C_1 = G (-U) = -C$（**变号**）。
4. **逐列余弦**：$c_{ij}^{(1)} = -\frac{-C_{ij}}{\tilde{n}_i} = -c_{ij}$（**变号**）。
5. **逐坐标掩码**：$M_{ij}(-U) = \mathbb{I}[-c_{ij} < \tau] = \mathbb{I}[c_{ij} > -\tau]$。
   - 当 $\tau = 0$ 且 $c_{ij} \ne 0$ 时，$M_{ij}(-U) = 1 - M_{ij}(U)$（**100% 互补翻转**）；
   - 当 $\tau < 0$（如 $\tau = -0.15$）时，原来满足 $c_{ij} < -0.15$ 的分量变为 $-c_{ij} > +0.15 \ge \tau$（被放行），而原来满足 $c_{ij} > +0.15$ 的“正向对齐”分量变为 $-c_{ij} < -0.15$（被截断）。
6. **最终梯度**：
$$G'(-U) = G - ((-C) \odot M(-U))(-U)^\top = G - (C \odot M(-U)) U^\top$$
由于 $M(-U) \ne M(U)$，一般有：
$$G'(-U) - G'(U) = \left(C \odot (M(U) - M(-U))\right) U^\top \ne 0$$
（当 $\tau = 0$ 时，$M(U) + M(-U) = \mathbf{1}_{r \times k}$，故 $G'(U) + G'(-U) = 2G - GP$，仅其均值等于半投影，二者本身差值可达 $\|GP\|_F$。）

### 2.2 任意逐列符号翻转：$U_2 = U D$，$D = \operatorname{diag}(s_1, \dots, s_k),\, s_j \in \{-1, +1\}$
1. **投影算子**：$P_2 = U D D^\top U^\top = U I_k U^\top = P$（**不变**），$G P_2 = G P$（**不变**）。
2. **系数与余弦**：$C_2 = G U D$，即 $(C_2)_{ij} = s_j C_{ij}$，$c_{ij}^{(2)} = s_j c_{ij}$。
3. **掩码**：对 $s_j = +1$ 的列 $M_{ij}(UD) = M_{ij}(U)$；对 $s_j = -1$ 的列 $M_{ij}(UD) = \mathbb{I}[c_{ij} > -\tau]$。
4. **最终梯度**：
$$G'(UD) = G - \sum_{j=1}^k \left((s_j G u_j) \odot m_j(UD)\right)(s_j u_j)^\top = G - \sum_{j=1}^k \left((G u_j) \odot m_j(UD)\right) u_j^\top$$
虽然外层 $s_j^2 = 1$ 抵消，但 $m_j(UD)$ 对所有 $s_j = -1$ 的列已发生改变，故一般 $G'(UD) \ne G'(U)$。

### 2.3 任意正交基旋转：$U_3 = U Q$，$Q \in O(k)$（$Q^\top Q = Q Q^\top = I_k$）
1. **投影算子与 `strict` 投影**：
$$P_3 = (UQ)(UQ)^\top = U (Q Q^\top) U^\top = U U^\top = P, \qquad G P_3 = G P$$
因此 `strict` 模式 $\tilde{G}_{\text{strict}}(UQ) = G - G P_3 = \tilde{G}_{\text{strict}}(U)$ **严格旋转不变**。
2. **系数与掩码**：$C_3 = G U Q = C Q$，其第 $(i,j)$ 分量为 $c_{ij}^{(3)} = -\frac{(C Q)_{ij}}{\tilde{n}_i} = \sum_{l=1}^k c_{il} Q_{lj}$。
3. **最终梯度**：
$$G'(UQ) = G - \left((C Q) \odot M(UQ)\right) Q^\top U^\top$$
由于 Hadamard 积 $\odot$ 在非线性阶跃掩码 $M(UQ)$ 作用下**不与正交矩阵 $Q$ 交换**，即：
$$\left((C Q) \odot M(UQ)\right) Q^\top \ne C \odot M(U)$$
故一般 $G'(UQ) \ne G'(U)$。

---

## 3. 不可能性定理：一般非恒定逐坐标有符号阈值门控无法满足正交基旋转不变性

**命题 1（反证与显式构造反例）**：设 $k \ge 2$，对单行梯度 $g \in \mathbb{R}^d$（$\|g\|_2 = 1$，且 $g \in \operatorname{col}(U)$），定义坐标门控算子 $\mathcal{T}_U(g) = g - \sum_{j=1}^k \mathbb{I}[-\langle g, u_j \rangle < \tau]\,\langle g, u_j \rangle u_j$，其中阈值 $\tau \in (-1, 1)$ 使得门控非恒定（既非恒为 0 也非恒为 1）。则 **不存在** $\tau \in (-1, 1)$ 使得对所有 $Q \in O(k)$ 均有 $\mathcal{T}_{UQ}(g) = \mathcal{T}_U(g)$。

**严格证明（显式反例）**：
取 $k = 2$，$U = [e_1, e_2] \in \mathbb{R}^{d \times 2}$，并取单位向量 $g = e_1 \in \operatorname{col}(U)$。
- **情形 1（$\tau \in (-1, 0]$）**：
  - 在基 $U_1 = [e_1, e_2]$ 下：$-\langle g, e_1 \rangle = -1 < \tau$，$-\langle g, e_2 \rangle = 0 \ge \tau$，故仅第 1 分量被去除，得 $\mathcal{T}_{U_1}(g) = g - e_1 = 0$。
  - 取正交矩阵 $Q = -I_2 \in O(2)$，则 $U_2 = U_1 Q = [-e_1, -e_2]$。此时 $-\langle g, -e_1 \rangle = +1 \ge \tau$，$-\langle g, -e_2 \rangle = 0 \ge \tau$，两分量均不被去除，得 $\mathcal{T}_{U_2}(g) = g = e_1 \ne 0$。
  - 甚至限制在纯旋转群 $SO(2)$（$\det Q = +1$）：取 $Q = \begin{pmatrix}-1 & 0\\ 0 & -1\end{pmatrix} \in SO(2)$（平面 $180^\circ$ 旋转），同样有 $\mathcal{T}_{U_1 Q}(g) = e_1 \ne 0 = \mathcal{T}_{U_1}(g)$！
- **情形 2（$\tau \in (0, 1)$）**：
  - 同取 $g = e_1$，$U_1 = [e_1, e_2]$：$-\langle g, e_1 \rangle = -1 < \tau$ 且 $-\langle g, e_2 \rangle = 0 < \tau$，得 $\mathcal{T}_{U_1}(g) = 0$。
  - 取 $Q = -I_2 \in SO(2)$：$-\langle g, -e_1 \rangle = +1 > \tau$（不被去除），$-\langle g, -e_2 \rangle = 0 < \tau$（系数为 0），得 $\mathcal{T}_{U_1 Q}(g) = e_1 \ne 0$。

**推论**：只要门控依赖任意单个基向量 $u_j$ 的有符号坐标 $-\langle g, u_j \rangle$，它在 $SO(k)$（哪怕仅 $180^\circ$ 旋转）下都**必然破坏表示不变性**。

### 严格区分两个概念
1. **数值确定性（Numerical Determinism）**：固定输入矩阵 $M$ 与固定规范化规则（如 Candidate A 最大绝对值项取正），同一实现重复运行得到相同输出。它**不消除**子空间基非唯一性，也**不赋予**奇异向量物理方向语义。
2. **数学表示不变性（Mathematical Representation Invariance）**：对同一历史子空间 $\mathcal{S}$ 的任意合法正交基 $U$ 与 $UQ$（$Q \in O(k)$），算子输出严格一致，即算子仅是子空间投影 $P = UU^\top$（及独立于基的外部有向参考）的函数。

---

## 4. 三类“冲突”语义的严格区分（Task 2）

| 概念 | 数学定义 | 检测的几何对象 | 仅依赖历史子空间？ | 需额外有向参考？ | 满足 $O(k)$ 旋转不变？ | 与原 AGSO 宣称目标的匹配度 |
|---|---|---|---|---|---|---|
| **A. 子空间占用程度** | $\rho_i = \frac{\|g_i P\|_2}{\max(\|g_i\|_2, \epsilon)} \in [0, 1]$ | 梯度落在历史子空间内的能量占比（对称、无符号） | **是** | 否 | **是**（已证明：仅依赖 $P=UU^\top$） | **部分偏离**：无法区分建设性正迁移与破坏性遗忘 |
| **B. 有向参考冲突** | $\kappa_i = \frac{\langle -g_i, r_i \rangle}{\max(\|g_i\|_2 \|r_i\|_2, \epsilon)} \in [-1, 1]$ | 新任务更新方向 $-g_i$ 与明确历史方向 $r_i$ 的夹角余弦 | 否（可结合 $r_{i,\parallel}=r_i P$） | **是** | **是**（已证明：不依赖基 $U$ 或仅依赖 $P$） | **最接近原研究目标**：真正区分同向（正迁移）与反向（冲突） |
| **C. 基坐标冲突（原 AGSO）** | $c_{ij} = -\frac{\langle g_i, u_j \rangle}{\max(\|g_i\|_2, \epsilon)}$ | 梯度在某任意 SVD 基列 $u_j$ 上的有符号坐标 | 形式上是，但**良定性失败** | 否 | **否**（命题 1 已证不可能） | **表面接近、实质失真**：正负号由 SVD 任意决定，无物理冲突语义 |
