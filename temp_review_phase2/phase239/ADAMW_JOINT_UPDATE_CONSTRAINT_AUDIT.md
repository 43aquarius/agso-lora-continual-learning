# Phase 2.3.9 Task 4：AdamW 下 $A/B$ 联合更新的实际约束审计（`ADAMW_JOINT_UPDATE_CONSTRAINT_AUDIT.md`）

> **原始数据**：`output/task4_adamw_joint_constraints.csv`（5 步真实 PyTorch `AdamW` + `clip_grad_norm_(1.0)` + `weight_decay=0.01`，5 种方法 × 4 类 $GL(r)$ 变换 = 20 行）。

---

## 1. 完整有效权重更新分解
生产训练同时更新 $A$ 和 $B$，单步实际有效权重变化为：
$$\Delta W_{\text{total}} = B \Delta A + \Delta B A + \Delta B \Delta A = \Delta W_A + \Delta W_B + \Delta W_{\text{cross}}$$
实际历史约束要求对每个历史锚点 $H_s$ 满足 $c_s = \langle \Delta W_{\text{total}}, H_s \rangle_F \ge 0$。

---

## 2. 五种方法实测对比（5 步 AdamW，两历史锚点 $H_1, H_2$）

| 方法 | 零违反运行数 (`viol=0/5`) | `identity` 违反步数 (`min_c`) | `orthogonal` 违反步数 (`min_c`) | `diag_10x` 违反步数 (`min_c`) | 5 步轨迹 $GL(r)$ 最大差 | 实际保证 $\langle \Delta W_{\text{total}}, H_s \rangle \ge 0$？ |
|---|---:|---|---|---|---|---|
| `M1_unproj_adamw` | `1/4` | `2/5` (`-7.14e-3`) | `2/5` (`-6.84e-3`) | `1/5` (`-1.19e-2`) | `2.5819` | **否** |
| `M2_proj_A_grad` | `1/4` | `1/5` (`-6.49e-3`) | `2/5` (`-6.04e-3`) | `1/5` (`-1.13e-2`) | `2.5814` | **否**（仅保证 $G_A$ 理想投影协变） |
| `M3_proj_B_grad` | `1/4` | `1/5` (`-2.54e-3`) | `2/5` (`-3.60e-3`) | `1/5` (`-8.12e-3`) | `2.5873` | **否** |
| `M4_proj_AB_joint_grad` | `1/4` | `1/5` (`-1.89e-3`) | `2/5` (`-2.80e-3`) | `1/5` (`-7.58e-3`) | `2.5868` | **否**（AdamW 动量/二阶矩/WD/交叉项仍绕过约束） |
| **`M5_post_adamw_effW_corr`** | **`4/4` (PASS)** | **`0/5` (`-1.7e-18`)** | **`0/5` (`+2.1e-17`)** | **`0/5` (`-6.7e-17`)** | `2.5807` | **是（100% 精确保证！）** |

---

## 3. 核心结论与三层性质严格区分
1. **梯度投影不能保证 AdamW 实际更新不违反约束**：即便同时投影 $G_A$ 和 $G_B$（M4），AdamW 的一阶动量 $m_t$、逐坐标二阶矩 $v_t$、解耦 weight decay 与二阶交叉项 $\Delta B \Delta A$ 仍会在更新步中重新引入负内积冲突（M2/M3/M4 均在 3/4 变换中出现实际约束违反）。
2. **M5（Post-AdamW 有效权重后验 Dual QP 修正）是唯一能保证实际 $\langle \Delta W_{\text{total}}, H_s \rangle_F \ge 0$ 的方法**：在 `optimizer.step()` 之后，计算候选总位移 $\Delta W_{\text{cand}} = B_{\text{new}} A_{\text{new}} - B_{\text{prev}} A_{\text{prev}}$，在 $M_{\text{new}} = B_{\text{new}}^\top B_{\text{new}}$ 度量下用精确 Dual QP 求解最小有效权重修正 $\Delta A_{\text{corr}} = \sum_i \lambda_i^* M_{\text{new}}^{-1} Q_i$ 并直接加至 $A_{\text{new}}$（免物化计算：$\langle \Delta W_{\text{cand}}, H_s \rangle_F = \langle (B_{\text{new}}^\top B_s) \Delta A_s, A_{\text{new}} \rangle_F - \langle (B_{\text{prev}}^\top B_s) \Delta A_s, A_{\text{prev}} \rangle_F$），无需重置 AdamW 状态，实测 **`4/4` 零违反（`min_c >= -6.7e-17`）**！
3. **三层区分**：(i) 投影算子协变性（M2/M5 满足）；(ii) 实际 AdamW 轨迹 $GL(r)$ 不变性（所有方法均因 AdamW 自身而**不满足**，`traj_diff ≈ 2.58`）；(iii) 实际有效权重历史约束满足（**仅 M5 严格满足**）。
