# Phase 2.2 勘误与审核修订报告（`PHASE_2_2_CORRECTION_REPORT.md`）

- **审计基准**：`main` 分支 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`；临时评审分支 `review/phase-2-2-temp`（本轮修订前父 Commit `4288494b2decf84121eac5f837d0dbc2a410c514`，祖父 `07226dab03df82aac17d0b63940dc66d0d3e5628`）

---

## 一、本轮 4 项数学与测试规范修订汇总（仅修改 3 份文档）

1. **45° 边界采用共享奇异值判定（`PHASE_2_3_PREREGISTRATION.md` 3.3 节 C & `PHASE_2_3_PREFREEZE_TESTS.md` 2.3 节）**
   - **问题根源**：此前分别对 $M = Q_{\perp}^\top U_{\text{det}}$ 与 $N = U_{\text{det}} - Q_{\perp} M$ 做两次独立 SVD，浮点误差差异可能导致 45° 附近出现双重判定或双重漏判。
   - **修复方案**：仅对 $M$ 做一次共享 SVD 得 $p = \min(m_{\text{true}}, k_{\text{det}})$ 个奇异值 $\{\sigma_i\}$，定义 `m_cov = count(sigma_i >= 1/sqrt(2))` 与 `spurious_subspace_dim = (k_det - p) + count(sigma_i < 1/sqrt(2))`，代数上恒满足 `m_cov + spurious_subspace_dim == k_det`，对 $Q_{\perp}$ 和 $U_{\text{det}}$ 列基底正交旋转严格不变，覆盖全部 4 类维度/空矩阵情形；保留 `N = U_det - Q_perp @ M` 仅用于计算 `spurious_subspace_energy = ||N||_F^2`（不再二次 SVD）；新增纯诊断标记 `boundary_ambiguous`（不改变互补判定规则）。
2. **细化四类错误类型**
   - 将原先过宽的错误分类拆分为 **`INVALID_SHAPE`**、**`NON_FINITE_INPUT`**、**`INVALID_NON_ORTHONORMAL_INPUT`** 与 **`NUMERIC_BOUND_VIOLATION`**，并同步更新测试 `#10a/#10b/#10c` 与 `#11c`。
3. **完善正交性容差验证规范**
   - 继续保留 FP64 `1e-11` 与 FP32 `1e-5` 为 **`provisional`**，新增不同列数（$k_{\text{cols}} \in \{1,4,20,64\}$）、不同维度与 `CPU/CUDA` 校准设计，记录 `dtype`、形状、`||X.T@X-I||_F`、`max_abs(X.T@X-I)` 及 PyTorch/CUDA/BLAS/LAPACK 版本，不擅自放宽或替换容差。
4. **将连续能量测试 `#11` 拆分为 `#11a / #11b / #11c` 三项独立子测试**
   - 分别验证合法正交输入真实能量计算（`#11a`）、边界处理函数轻微越界保留 `raw_*` 且容差内裁剪（`#11b`）、明显越界（`-0.05` / `k_det + 0.05`）触发 `NUMERIC_BOUND_VIOLATION`（`#11c`）。

---

## 二、交叉一致性、保护范围与未执行状态确认

- **三文档完全一致**：5 项指标（`subspace_miss_fraction`、`uncovered_gt_energy`、`spurious_subspace_dim`、`spurious_subspace_energy`、`rank_deficit_fraction`）、共享奇异值公式与 `boundary_ambiguous`、4 类错误类型、`#1`–`#11c` 测试编号、**1,350 次重复 / 2,250 次 FP64 QR / 1,350 次 FP32 SVD / Bootstrap 2,000 次**、正式预算 **36 runs / `373.3 min (~6.22 h)`** 全部对齐。
- **保护范围与未执行状态**：仅修改 `temp_review_phase2/` 下上述 3 份文档；所有训练源码、`main` 分支、论文正文、历史实验结果与正式实验注册表均未修改；**本轮未实际执行任何代码测试或 GPU 实验，绝不声称未运行测试已通过**。
