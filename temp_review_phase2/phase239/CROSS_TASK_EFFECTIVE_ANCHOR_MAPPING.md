# Phase 2.3.9 Task 3：跨任务有效权重锚点映射审计（`CROSS_TASK_EFFECTIVE_ANCHOR_MAPPING.md`）

> **原始数据**：`output/task3_cross_task_anchor_mapping.csv`（种子 `23903`，8 种跨任务 $B$ 漂移场景）。

---

## 1. 数学推导与免物化高效映射
第 $s$ 个历史任务的真实有效权重增量为 $H_s = B_s \Delta A_s \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$。在当前任务 $t$（输出因子为 $B_t$，度量 $M_t = B_t^\top B_t$）下，固定 $B_t$ 的自然梯度有效权重步为 $\Delta W_t = -\eta B_t M_t^{-1} G_A$。其与 $H_s$ 的精确内积满足：
$$\langle \Delta W_t, H_s \rangle_F = -\eta \operatorname{tr}\!\left(G_A^\top M_t^{-1} B_t^\top H_s\right) = -\eta \langle G_A, R_s^{(t)} \rangle_F$$
其中定义当前 $A$ 坐标下的等效锚点与中间矩阵：
$$Q_s = B_t^\top H_s = \underbrace{(B_t^\top B_s)}_{r \times r} \Delta A_s \in \mathbb{R}^{r \times d_{\text{in}}}, \qquad R_s^{(t)} = M_t^{-1} Q_s \implies M_t R_s^{(t)} = Q_s$$
**关键计算性质**：只需在 CPU 保存每个历史任务的低秩因子对 $(B_s, \Delta A_s)$（单任务 56 模块仅 ~15 MB，4 任务 ~45 MB），计算 $Q_s = (B_t^\top B_s) \Delta A_s$ 仅需 $O(r^2 (d_{\text{out}} + d_{\text{in}}))$，**完全无需物化 $d_{\text{out}} \times d_{\text{in}}$ 稠密矩阵 $H_s$**！

---

## 2. 八类跨任务 $B$ 漂移场景实测（**`8/8` PASS**）

| 场景 | 可表示比例 `rep_frac` | 不可表示残差 `unrep` | 朴素 `ΔA_s` 相对误差 | 重映射 $R_s^{(t)}$ 相对误差 | 判定 |
|---|---:|---:|---:|---:|---|
| `01_B_unchanged` | `1.000` | `0.000` | `0.000` | `7.02e-16` | **PASS** |
| `02_B_orth_rot` | `1.000` | `0.000` | **`1.113`** | `3.05e-15` | **PASS** |
| `03_B_nonorth_GL` | `1.000` | `0.000` | **`6.169`** | `2.04e-13` | **PASS** |
| `04_B_scaled_5x` | `1.000` | `0.000` | **`4.000`** | `1.42e-14` | **PASS** |
| `05_B_colspace_shifted_50pct` | `0.869` | `0.495` | `0.137` | `1.54e-16` | **PASS** |
| `06_H_orth_to_Bt` | **`0.000`** | **`1.000`** | **`4.72e+11`** | `8.62e-06` | **PASS** |
| `07_H_partial_50pct_in_Bt` | `0.870` | `0.494` | **`2.374`** | `5.03e-16` | **PASS** |
| `08_H_fully_in_Bt_reparam` | `1.000` | `0.000` | **`0.993`** | `1.84e-15` | **PASS** |

---

## 3. 列空间不可表示部分的理论处理与四任务存储结构
- **列空间正交分解**：将 $H_s$ 分解为当前 $\operatorname{col}(B_t)$ 内的**可表示部分** $H_{s,\text{rep}} = B_t R_s^{(t)} = P_{B_t} H_s$ 与**不可表示残差** $H_{s,\text{unrep}} = (I - P_{B_t}) H_s$。固定 $B_t$ 时，任何 $A$ 更新 $B_t \Delta A$ 恒与 $H_{s,\text{unrep}}$ 正交（$\langle B_t \Delta A, H_{s,\text{unrep}} \rangle_F \equiv 0$），因此 $A$ 空间约束**精确且完整地保护了可表示部分**；而对不可表示部分 $H_{s,\text{unrep}}$ 的保护，必须依赖 $B$ 空间约束（即本项目的 $B$-anchor $\lambda_B \|B - B_{t-1}\|_F^2$ 或 Task 4 中的后验有效权重修正）。
- **四任务历史存储锁定**：保存各历史任务的低秩因子对 $\{(B_s, \Delta A_s)\}_{s=1}^{t-1}$（CPU RAM ~45 MB），每步按当前 $B_t$ 动态计算 $Q_s = (B_t^\top B_s) \Delta A_s$，绝不复用失效旧坐标。
