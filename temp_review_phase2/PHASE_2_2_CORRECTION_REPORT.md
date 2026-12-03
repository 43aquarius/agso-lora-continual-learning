# Phase 2.2 勘误与审核修订报告（`PHASE_2_2_CORRECTION_REPORT.md`）

- **审计基准**：`main` 分支 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`；临时评审分支 `review/phase-2-2-temp`（本轮修订前父 Commit `679021369da8bf70e3952ee91d3f4c27f915bdcb`，祖父 `4288494b2decf84121eac5f837d0dbc2a410c514`）

---

## 一、本轮 5 项精细化修订汇总（仅修改 3 份文档）

1. **严格区分三层分类概念（`PHASE_2_3_PREREGISTRATION.md` 3.3 节 C & `PHASE_2_3_PREFREEZE_TESTS.md` 2.3 节）**
   - 保留单次共享 SVD（`M = Q_perp.T @ U_det`），明确区分 `raw_classification`（按实测 $\hat{\sigma}_i$ 分类）、`boundary_ambiguous`（仅提示对浮点扰动敏感，绝不改变 `raw_classification`）与 `theoretical_boundary_expectation`（精确数学预期）；明示共享 SVD 解决双 SVD 不一致，但不保证浮点结果必与精确数学边界一致。
2. **拆分 45° 测试 `#9` 为 `#9A / #9B / #9C`（`PHASE_2_3_PREFREEZE_TESTS.md` 2.3 节）**
   - `#9A` 验证精确数学预期，`#9B` 验证实际浮点分类恒满足 `m_cov + spurious_subspace_dim == 1`（不强求所有设备/dtype 与 `#9A` 一致），`#9C` 验证 `boundary_ambiguous` 触发及 `44.99° / 45.01°` 两侧稳健性（无法可靠区分时记录实测，绝不放宽阈值）。
3. **统一 `spurious_subspace_dim` 的准确语义边界（三份文档同步）**
   - 保留原字段名与公式 `k_det - m_cov`，统一措辞为 **“45° 主夹角阈值下，检出子空间中被判定为污染的维度数量”**，明确其不是实际噪声方向数、无条件错误子空间维数或独立错误方向数。
4. **新增 60° 一维同时非零解析示例（`#8b`）**
   - 给出 $m_{\text{true}}=1, k_{\text{det}}=1, \phi=60^\circ$ 示例：`subspace_miss_fraction=1.0`、`spurious_subspace_dim=1`、`rank_deficit_fraction=0.0`、`uncovered_gt_energy=0.75`、`spurious_subspace_energy=0.75`，阐明两统计指标非互斥且不可相加为总错误率，`m_cov + spurious_subspace_dim = k_det` 仅作用于检出子空间维度分类。
5. **补齐正交性容差校准验收原则**
   - 保持 FP64 `1e-11` 与 FP32 `1e-5` 标记为 **`provisional`**，完整规定 `d_in ∈ {64, 1536, 8960}` × `k_cols ∈ {1, 4, 20, 64}` × `FP64/FP32` × `CPU/CUDA` 校准网格与全套版本/误差日志，未实测前不宣称已验证，不合理时先报告数据而不随意放宽。

---

## 二、10 项交叉一致性核验与未执行状态确认

- **10 项全齐一致**：① 共享 SVD 公式；② 45° 边界规则；③ `boundary_ambiguous` / `raw_classification` / `theoretical_boundary_expectation` 解释；④ 四类错误类型（`INVALID_SHAPE`、`NON_FINITE_INPUT`、`INVALID_NON_ORTHONORMAL_INPUT`、`NUMERIC_BOUND_VIOLATION`）；⑤ `#1`–`#11c`（含 `#8b` 与 `#9A/#9B/#9C`）测试编号与预期；⑥ 五项指标（`subspace_miss_fraction`、`uncovered_gt_energy`、`spurious_subspace_dim`、`spurious_subspace_energy`、`rank_deficit_fraction`）定义与语义边界；⑦ 正交容差 `provisional` 标注；⑧ **1,350 次重复 / 2,250 次 FP64 QR / 1,350 次 FP32 SVD / Bootstrap 2,000 次**；⑨ 正式实验预算 **36 runs / `373.3 min (~6.22 h)`**；⑩ 明确当前未执行任何测试。
- **保护范围与未执行状态**：仅修改 `temp_review_phase2/` 下上述 3 份文档；`main`、训练源码、论文正文、历史实验结果与正式实验注册表均未修改；**未执行任何代码测试、GPU 冒烟测试或正式实验**。
