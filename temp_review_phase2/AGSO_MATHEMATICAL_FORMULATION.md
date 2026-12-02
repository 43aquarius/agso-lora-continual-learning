# AGSO-LoRA 严格数学形式化文档（修正版 `AGSO_MATHEMATICAL_FORMULATION.md`）

> 本文档严格依据仓库真实代码（`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`，Commit `fca67a204eb6`，仓库 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`）建立数学定义，保留原始算法定义而不擅自增删操作，并对全部 4 个历史训练脚本进行了逐行交叉核验。

---

## 1. 参数化与符号定义

设冻结的预训练 Transformer 模型共有 $L$ 层（`Qwen2.5-1.5B-Instruct`: $L=28$；`SmolLM2-1.7B-Instruct`: $L=24$）。在每一层 $l \in \{0, \dots, L-1\}$ 的目标线性投影集合 $\mathcal{M} = \{W_q, W_v, W_{\text{up}}, W_{\text{down}}\}$ 上，挂载**单个跨任务共享**的低秩适配器 $(A^{(l,m)}, B^{(l,m)})$（`train_loop4.py` L56–59, L372–379）：
$$W^{(l,m)} = W_0^{(l,m)} + \frac{\alpha}{r} B^{(l,m)} A^{(l,m)}, \quad A^{(l,m)} \in \mathbb{R}^{r \times d_{\text{in}}^{(m)}}, \quad B^{(l,m)} \in \mathbb{R}^{d_{\text{out}}^{(m)} \times r}$$
其中秩 $r = 16$，缩放系数 $\alpha = 32$。下文为简洁起见在局部公式中省去上标 $m$。

定义中层保护集合（对应 `is_mid_layer()`, `train_loop4.py` L173–179）：
$$\mathcal{L}_{\text{mid}} = \left\{ l \in \{0, \dots, L-1\} \;\middle|\; \lfloor 0.30 L \rfloor \le l \le \lfloor 0.75 L \rfloor \right\}$$

---

## 2. 目标函数与 $B$-矩阵滚动 L2 快照约束（源码核验修正）

### 2.1 全部 4 个训练脚本的真实代码核验
经逐行核对仓库全部 4 个训练脚本，**实际运行代码均使用未经元素数量归一化的 Frobenius 范数平方之和（`torch.sum`），而非逐矩阵 `mean()`**：
- `kaggle_kernels/h1_h2_inner_loop/train_h1_h2.py` L453：`b_reg = b_reg + torch.sum((p - prev_b_snapshots[n].to(device)) ** 2)`
- `kaggle_kernels/h3_h4_inner_loop/train_h3_h4.py` L472：`b_reg = b_reg + torch.sum((p - prev_b_snapshots[n].to(device)) ** 2)`
- `kaggle_kernels/rigor_loop3/train_loop3.py` L474：`b_reg = b_reg + torch.sum((p - prev_b_snapshots[n].to(device)) ** 2)`
- `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` L474：`b_reg = b_reg + torch.sum((p - prev_b_snapshots[n].to(device)) ** 2)`

> **勘误说明**：此前伪代码文档 `AGSO_ALGORITHM_PSEUDOCODE.md` L48 误写为 `mean((B_cur - B_prev)^2)`，已确认系伪代码笔误；**真实训练代码执行的是 `torch.sum`（即未归一化 Frobenius 范数平方之和）**。按保留原始算法定义原则，下文目标函数严格维持 `torch.sum` 形式，并显式标注其各矩阵尺寸权重不均的性质。

### 2.2 真实目标函数
在连续任务流 $t \in \{1, \dots, T\}$ 上，当 $t = 1$ 时仅优化交叉熵损失 $\mathcal{L}_{\text{CE}}^{(1)}$；当 $t > 1$ 时，对**全部 $L$ 层**的 $B^{(l,m)}$ 施加相对**上一任务结束时快照** $B_{t-1}^{(l,m)}$ 的未归一化 Frobenius 范数平方惩罚（`train_loop4.py` L470–475）：
$$\mathcal{L}_{\text{total}}^{(t)}(\Theta) = \mathcal{L}_{\text{CE}}^{(t)}(\Theta) + \lambda_B \sum_{l=0}^{L-1} \sum_{m \in \mathcal{M}} \left\| B^{(l,m)} - B_{t-1}^{(l,m)} \right\|_F^2$$
其中 $\lambda_B \ge 0$（核心配置 $\lambda_B = 0.05$）。任务 $t$ 结束后，将快照保存至 CPU RAM：`prev_b_snapshots[n] = p.detach().float().cpu().clone()`（`train_loop4.py` L515）。

- **未归一化求和的直接推论**：各模块 $B^{(l,m)}$ 拥有 $d_{\text{out}}^{(m)} \cdot r$ 个元素（如 `up_proj` 的 $d_{\text{out}} = d_{\text{ff}} = 8960$，显著大于 `q_proj`/`down_proj` 的 $d_{\text{model}} = 1536$ 或 GQA `v_proj` 的 $d_{\text{kv}}$）。因此 `torch.sum` 对高维输出模块施加了更大的总平方误差权重，且不随模型宽度自动缩放。

---

## 3. 历史权重子空间 $U_{t-1}^{(l)}$ 的增量构建（L119–129）

> **代码事实说明**：本实现维护的是历史 LoRA-$A$ **权重矩阵行空间**的正交基，而非样本梯度或输入激活协方差的 SVD。

记任务 $t-1$ 结束后保存于 CPU RAM 的正交基矩阵为 $U_{t-1}^{(l)} \in \mathbb{R}^{d_{\text{in}} \times k_{t-1}}$，满足 $(U_{t-1}^{(l)})^\top U_{t-1}^{(l)} = I_{k_{t-1}}$。任务 $t$ 训练结束后，对中层 $l \in \mathcal{L}_{\text{mid}}$ 将当前权重转置 $(A_t^{(l)})^\top \in \mathbb{R}^{d_{\text{in}} \times r}$ 与旧基在未归一化状态下直接拼接并执行 Thin SVD：
$$M_t^{(l)} = \begin{cases} (A_1^{(l)})^\top, & t = 1 \\ \left[ U_{t-1}^{(l)}, \; (A_t^{(l)})^\top \right] \in \mathbb{R}^{d_{\text{in}} \times (k_{t-1} + r)}, & t > 1 \end{cases}, \quad M_t^{(l)} = \tilde{U} \Sigma \tilde{V}^\top$$
令奇异值为 $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_q \ge 0$，选取最小截断维度 $k_t$ 满足累计能量阈值 $\rho = 0.95$ 与上限 $K_{\max} = 64$：
$$k_t = \min\!\left( K_{\max}, \; q, \; \min\left\{ k \;\middle|\; \frac{\sum_{j=1}^k \sigma_j^2}{\sum_{j=1}^q \sigma_j^2 + 10^{-12}} \ge 0.95 \right\} \right), \quad U_t^{(l)} = \tilde{U}_{:, \, 1:k_t} \in \mathbb{R}^{d_{\text{in}} \times k_t}$$

### 3.1 严格区分元素尺度与整行向量 L2 范数（勘误修正）
此前审计报告曾错误将 Kaiming 初始化下单个元素尺度 $O(1/\sqrt{d_{\text{in}}})$ 混淆为整行向量 L2 范数。现严格修正如下：
1. **元素尺度 vs. 整行向量 L2 范数**：在 PyTorch/PEFT 默认 Kaiming 均匀初始化（`a = sqrt(5)`）下，$A_0 \in \mathbb{R}^{r \times d_{\text{in}}}$ 的**单个元素**服从均匀分布 $\mathcal{U}(-1/\sqrt{d_{\text{in}}}, \, 1/\sqrt{d_{\text{in}}})$，方差为 $\frac{1}{3 d_{\text{in}}}$。对长度为 $d_{\text{in}}$ 的整行向量 $a_{0,i}$，其期望 L2 范数平方为：
   $$\mathbb{E}\!\left[\|a_{0,i}\|_2^2\right] = d_{\text{in}} \cdot \frac{1}{3 d_{\text{in}}} = \frac{1}{3} \implies \|a_{0,i}\|_2 = O(1) \approx \frac{1}{\sqrt{3}} \approx 0.577$$
   因此，**整行向量的 L2 范数是 $O(1)$ 量级，而非 $O(1/\sqrt{d_{\text{in}}})$**。
2. **新旧基总能量对比作为待验证问题（保留原始定义不改代码）**：
   - 拼接矩阵 $M_t^{(l)} = [U_{t-1}^{(l)}, (A_t^{(l)})^\top]$ 中，旧基各列严格满足 $\|u_j\|_2 = 1$，总 Frobenius 能量 $\|U_{t-1}^{(l)}\|_F^2 = k_{t-1}$；而新矩阵 $(A_t^{(l)})^\top$ 经 `AdamW(lr=2e-4, wd=0.01)` 训练 $t$ 个任务后，其总能量 $\|A_t^{(l)}\|_F^2 = \sum_{i=1}^r \|a_{t,i}^{(l)}\|_2^2$ 与 $k_{t-1}$ 的相对比例**在现有日志中未被记录，属于待验证的经验问题**。
   - **后续诊断要求（Phase 2.3）**：必须实测并统计各任务结束后 $A_t^{(l)}$ 的 Frobenius 范数 $\|A_t^{(l)}\|_F$、行范数分布（min / median / mean / max / std）、`combined` 矩阵奇异值谱 $\{\sigma_j\}$ 以及 95% 能量截断后新任务方向的实际保留率，再对照原始 SVD 与列归一化 SVD 变体的实测差异。

---

## 4. Alignment-Gated Projection（对齐门控选择性正交投影，L146–170）

在任务 $t > 1$ 的每个有效优化步（每累积 $S_{\text{acc}} = 4$ 个 micro-batch），令中层 $l \in \mathcal{L}_{\text{mid}}$ 的 LoRA-$A$ 累积梯度为 $G_t^{(l)} = \nabla_{A^{(l)}} \mathcal{L}_{\text{CE}}^{(t)} \in \mathbb{R}^{r \times d_{\text{in}}}$：

1. **投影系数矩阵**：
   $$C_t^{(l)} = G_t^{(l)} U_{t-1}^{(l)} \in \mathbb{R}^{r \times k_{t-1}}, \quad (C_t^{(l)})_{i,j} = \langle g_{t,i}^{(l)}, \, u_j \rangle$$
2. **更新方向与历史基的余弦对齐度矩阵**（下降方向为 $-g_{t,i}^{(l)}$，且 $\|u_j\|_2 = 1$）：
   $$(\mathcal{A}_t^{(l)})_{i,j} = \cos\!\left(-g_{t,i}^{(l)}, \, u_j\right) = -\frac{(C_t^{(l)})_{i,j}}{\max\!\left(\|g_{t,i}^{(l)}\|_2, \, 10^{-8}\right)} \in [-1, 1]$$
3. **逐基向量二值冲突门控函数**（对应 `conflict_mask = (update_cos < tau).float()`, L166）：
   $$\left(M_t^{(l)}(\tau)\right)_{i,j} = \mathbb{I}\!\left[ (\mathcal{A}_t^{(l)})_{i,j} < \tau \right]$$
4. **门控投影后的梯度**：
   $$\tilde{G}_t^{(l)} = G_t^{(l)} - \left( C_t^{(l)} \odot M_t^{(l)}(\tau) \right) \left(U_{t-1}^{(l)}\right)^\top \in \mathbb{R}^{r \times d_{\text{in}}}$$
5. **补充度量：被投影梯度能量占比 $R_{\text{removed}}$（Phase 2.3 必测统计量）**：
   除二值门控比例 `gate_ratio` $= \frac{1}{r k_{t-1}}\sum_{i,j} M_{i,j}(\tau)$ 外，定义实际被移除梯度分量的能量占比：
   $$R_{\text{removed}}^{(l)} = \frac{\|G_t^{(l)} - \tilde{G}_t^{(l)}\|_F^2}{\|G_t^{(l)}\|_F^2 + 10^{-12}} = \frac{\sum_{i=1}^r \sum_{j=1}^{k_{t-1}} M_{i,j}(\tau) \, (C_{t,i,j}^{(l)})^2}{\|G_t^{(l)}\|_F^2 + 10^{-12}} \in [0, 1]$$
   `gate_ratio` 仅反映被激活方向的计数占比，而 $R_{\text{removed}}$ 直接度量投影对梯度更新幅值的真实干预强度。

---

## 5. 已知偏差与符号勘误声明

1. **原论文 Table 1 $\tau$ 极值符号错误**：依据 `conflict_mask = (update_cos < tau)`（L166），严格正交投影（门控恒为 1）对应 $\tau > 1$（或 $\tau \to +\infty$），而 $\tau = -\infty$ 对应完全不投影（门控恒为 0）。原论文 Table 1 将 `run_003` 误记为 $\tau = -\infty$，必须在论文修稿阶段修正。
2. **AdamW 优化器正交性泄露**：L492 投影之后依次执行 `clip_grad_norm_(1.0)`（L501）与 `AdamW(lr=2e-4, wd=0.01)`（L502），二阶矩逐坐标缩放与权重衰减使实际参数更新 $\Delta A_t$ 不再严格正交于被门控基。
3. **跨层未归一化 $B$-anchor 权重差异**：`torch.sum` 使不同输出维度模块（`up_proj` vs `q_proj`/`v_proj`）在惩罚项中具有不同隐式权重。
