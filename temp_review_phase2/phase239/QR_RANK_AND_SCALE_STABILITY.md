# Phase 2.3.9 Task 5：QR 满秩、近秩亏、秩亏与极端尺度稳定性审计（`QR_RANK_AND_SCALE_STABILITY.md`）

> **原始数据**：`output/task5_qr_rank_and_scale_audit.csv`（32 组测试：9 类 $B$ 矩阵工况 × 3 求解器 + 5 个数量级极端 $S = c I$ 缩放，使用真实 PyTorch `autograd` 反向传播梯度 $G_A = B^\top \nabla_W \mathcal{L}$）。

---

## 1. 九类 $B$ 工况实测对比（`QR_raw` vs `QR_rank_checked` vs `SVD_rel_pinv`）

- 全部 **32/32 组测试均有限（无 NaN/Inf）且 $|\kappa| \le 1$**。
- **关键区分（精确秩亏 `03_exact_rank4_real_autograd`，`rank=4`, `cond=4.63e16`）**：
  - `QR_raw`（无秩检查直接三角求解）：因 $R_B$ 末尾 4 个对角元接近 0 导致严重数值放大，算出**错误**的 `kappa = -0.008058`；
  - **`QR_rank_checked`**（检查 $\min |R_{B,ii}| > 10^{-10} \max |R_{B,ii}|$，不足时自动回退至相对阈值 `rcond=1e-12` 的 `SVD_rel_pinv`）：准确恢复真实反传有效权重余弦 **`kappa = -0.021972`**（与 `SVD_rel_pinv` 逐位一致）！
- **人工非法输入对照（`04_exact_rank4_ILLEGAL_grad`，含 $\ker(B)$ 非法分量）**：三者均安全返回有限值（`QR_rank_checked` 与 `SVD_rel_pinv` 一致给出 `0.204764`），同时明确声明该输入不满足真实反向传播条件 $G_A \in \operatorname{range}(B^\top)$，不对其提供数学等价保证。
- **其他工况**：满秩、近秩亏（`1e-11`）、`B=0`（安全旁路返回 `0.0`）、极小尺度 `1e-10`、极大尺度 `1e6`、非均匀列尺度 `1e8`、高条件数 `1e6` 下，`QR_rank_checked` 与 `SVD_rel_pinv` 全部一致且数值稳定。

---

## 2. 极端尺度 $S = c I$（跨越 12 个数量级 $c \in [10^{-6}, 10^6]$）

使用纯相对判据（仅对精确 `0.0` 旁路，取消固定 `1e-30` 触发的尺度不对称风险），`QR_rank_checked` 在 $c \in \{10^{-6}, 10^{-3}, 1, 10^3, 10^6\}$ 全部 5 个数量级上输出**精确一致的 8 位小数 `kappa = -0.05275263`**（误差 `<= 1e-9`），无任何静默关门控或 NaN/Inf。
