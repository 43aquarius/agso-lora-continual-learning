# Phase 2.2 勘误与审核修订报告（`PHASE_2_2_CORRECTION_REPORT.md`）

- **审计基准**：`main` 分支 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`；临时评审分支 `review/phase-2-2-temp`（本轮修订前父 Commit `07226dab03df82aac17d0b63940dc66d0d3e5628`，祖父 `63c5072ff38b52408ac08e7debf0c8015afde97c`）

---

## 一、本轮剩余数学与实现规范补齐汇总（仅修改 3 份文档）

1. **明确四个子空间指标的列正交输入前置条件（`PHASE_2_3_PREREGISTRATION.md` 3.3 节 C & `PHASE_2_3_PREFREEZE_TESTS.md` 2.3 节）**
   - 规定 `Q_perp`（`d_in × m_true`）与 `U_det`（`d_in × k_det`）必须行数一致、有限实数且非空时满足列正交性 `||X.T @ X - I||_F <= tol_orth`（FP64 `1e-11` / FP32 `1e-5` *provisional*）；明确违规时**直接抛出 `ValueError`（`INVALID_NON_ORTHONORMAL_INPUT`）拒绝**，严禁静默接受或隐式 QR 重正交化，并新增测试 `#10`。
2. **明确禁止显式构造 $d_{\text{in}} \times d_{\text{in}}$ 单位矩阵**
   - 规定 `N` 必须通过低秩投影 **`N = U_det - Q_perp @ (Q_perp.T @ U_det)`**（复用 `M = Q_perp.T @ U_det`）计算，避免在 `d_in=8960` 时构造 8960×8960 单位矩阵。
3. **统一 45° 阈值边界语义说明并新增恰好 45° 解析测试（测试 `#9`）**
   - 说明 `subspace_miss_fraction`（$\sigma_i(M) \ge 1/\sqrt{2}$，闭区间 $[0^\circ, 45^\circ]$）与 `spurious_subspace_dim`（$\sigma_i(N) > 1/\sqrt{2}$，开区间 $(45^\circ, 90^\circ]$）为有意互补设计，防止恰好 45° 的主角度被双重判定或双重漏判；新增测试 `#9`（45° 及 $44.99^\circ / 45.01^\circ$ 两侧检验，并注明浮点边界翻转风险）。
4. **补齐连续能量指标数值边界与原始值保存规范（测试 `#11`）**
   - 区分 `uncovered_gt_energy ∈ [0, 1]` 与 `spurious_subspace_energy ∈ [0, k_det]` 的理论范围与浮点实测范围；强制保存原始未裁剪值 `raw_*`；仅在越界幅度 $\le \tau_{\text{clip}}$（FP64 `1e-12` / FP32 `1e-5` *provisional*）时允许输出裁剪展示值，超容差触发 `NUMERIC_BOUND_VIOLATION` 报错，绝不通过裁剪掩盖错误。

---

## 二、三文档交叉核验与保护范围确认

- **交叉一致项核验通过**：四个子空间指标（`subspace_miss_fraction`、`uncovered_gt_energy`、`spurious_subspace_dim`、`spurious_subspace_energy`）及 `rank_deficit_fraction` 公式、列正交前置条件、45° 互补边界、空矩阵处理、8 项核心 + 3 项新增边界解析测试、**1,350 次重复 / 2,250 次 FP64 QR / 1,350 次 FP32 SVD**、**Bootstrap 2,000 次**、正式实验预算 **36 runs / `373.3 min (~6.22 h)`** 在三份文档中完全一致。
- **保护范围与未执行状态**：仅修改 `temp_review_phase2/` 下上述 3 份文档；所有训练源码、`main` 分支、论文正文、历史实验结果与正式实验注册表均未修改；**本轮未执行任何代码测试或 GPU 实验，绝不声称未运行测试已通过**。
