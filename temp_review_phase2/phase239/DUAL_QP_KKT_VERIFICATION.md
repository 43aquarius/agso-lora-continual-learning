# Phase 2.3.9 Task 1：S3 Exact Dual QP 完整 KKT 审计（`DUAL_QP_KKT_VERIFICATION.md`）

> **原始数据**：`output/task1_dual_qp_kkt_audit.csv`（15 项命名场景）、`output/task1_random_200_kkt_summary.json`（200 组随机测试，种子 `23901`）。

---

## 1. 完整 KKT 验证机制
针对对偶二次规划 $\min_{\lambda \ge 0} \frac{1}{2} \lambda^\top K \lambda - b^\top \lambda$（$K_{ij} = \langle R_i, M R_j \rangle_F, b_i = \langle G, R_i \rangle_F$），新求解器 `solve_dual_qp_kkt()` 在枚举全部 $2^m$ 活跃集时，**必须同时显式检验以下全部条件**，否则拒绝候选解（无合格候选则返回显式 `FAIL`）：
1. **原始 $K$ 矩阵性质**：对称化前先记录原始不对称误差 `raw_sym_err = max|K_raw - K_raw^T|`，并计算最小特征值 `min_eig`、条件数 `cond_K` 与数值秩 `num_rank`；
2. **活跃子系统一致性**：`‖K_sub λ_sub - b_sub‖ <= 1e-7 * max(‖b_sub‖, 1)`（拒绝奇异子系统返回的无效 `lstsq` 解）；
3. **原始可行性**：$s = K \lambda - b \ge 0$（`primal_viol <= 1e-8 * scale`）；
4. **对偶可行性**：$\lambda \ge 0$（`dual_viol <= 1e-8 * scale`）；
5. **互补松弛**：$\max_i |\lambda_i s_i| \le 10^{-8} \cdot \text{scale}^2$；
6. **驻点条件**：$\|(K_{\text{raw}} \lambda - b) - s\|_\infty \le 10^{-8} \cdot \text{scale}$。

---

## 2. 15 项命名场景与 200 组随机测试结果

- **15 项命名场景**：**`15/15` PASS**（涵盖单任务、非正交、完全相反 `H2=-H1`、完全相同 `H2=H1`、正交、三任务相关/随机、线性相关、$K$ 完全秩亏、$K$ 近秩亏 `1e-7`、已可行、理论零输出、全冲突、多约束激活、部分激活）。全部 15 项 `raw_sym_err <= 1e-16`、`primal_viol <= 1e-15`、`dual_viol = 0.0`、`comp_viol <= 1e-16`、`stat_viol <= 1e-16`、最终输出约束违反 `max_out_constraint_viol <= 1e-15`。
- **200 组随机测试**（$m \in \{1, 2, 3, 4\}$，含 10% 强制奇异/反向 $K$）：**`200/200` PASS（0 FAIL）**，全集最大残差：
  - `max_primal_viol = 1.39e-16`
  - `max_dual_viol = 0.0`
  - `max_comp_viol = 1.93e-17`
  - `max_stat_viol = 0.0`
- **多等价最优解说明**：当 $K$ 秩亏（如 $R_2 = R_1$ 或线性相关）时，对偶变量 $\lambda^*$ 不唯一，但投影到有效权重空间的原始最优解 $G_{\text{out}}^* = G - \sum_i \lambda_i^* M R_i$ 由强凸目标 $\frac{1}{2}\|G_{\text{out}} - G\|_{M^{-1}}^2$ 保证**唯一**。
