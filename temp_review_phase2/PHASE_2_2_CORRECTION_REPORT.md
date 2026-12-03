# Phase 2.2 勘误与审核修订报告（`PHASE_2_2_CORRECTION_REPORT.md`）

- **审计基准**：`main` 分支 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`；临时评审分支 `review/phase-2-2-temp`（本轮修订前父 Commit `8c6e8255134b7c954d13e1b806b87cf84a9626f7`，祖父 `3e7147442726ecfa82fae4d1da975b3d22ed619c`）

---

## 一、本轮修订与交叉复核汇总（仅修改 3 份文档）

1. **修复 FNR 指标定义盲区（`PHASE_2_3_PREFREEZE_TESTS.md` 第 2.3 节 & `PHASE_2_3_PREREGISTRATION.md` 第 3.3 节 C）**
   - **问题根源**：原 `m_miss = max(0, m_true - Δk_add)` 仅比较秩数量，当 2 个真实方向漏检且 2 个伪方向越过阈值时会错误得到 `0`。
   - **修复方案**：
     - 将原数量差指标正式更名为 **`rank_deficit_fraction`**，明确其仅度量秩缺失比例而非方向级漏检率；
     - 利用已知 Ground Truth $Q_{\perp}$ 定义旋转不变的方向级漏检率 **`direction_fnr`**（基于 $\|U_{\text{det}}^\top q_{\perp, j}\|_2^2 < 0.5$，对简并子空间正交旋转不变），同步记录连续未覆盖能量 `uncovered_gt_energy` 与伪检出方向数 `spurious_fp_count`；
     - 新增反例解析测试 `test_direction_fnr_vs_rank_deficit_oracle`（2 真实捕获 + 2 漏检 + 2 伪方向 $\implies$ `rank_deficit_fraction == 0.0`、`direction_fnr == 0.5`、`spurious_fp_count == 2`）；
     - 新增**情景 9（真实夹角 $\theta=0.01^\circ$ `gt=4` + 人工扰动 $\|E\|_2=10^{-5}$ 混合情景）**，统计敏感性测试更新为 3 维度 × 9 情景 × 50 重复 = **1,350 次重复**（2,250 次 FP64 QR，1,350 次 FP32 SVD，独立预算 `~2.5–7 min` CPU / `< 1 min` GPU）。
2. **三文档统计定义与数学问题完整交叉复核**
   - 确认 `PHASE_2_3_PREREGISTRATION.md`、`PHASE_2_3_PREFREEZE_TESTS.md` 与本报告在 `direction_fnr`、`rank_deficit_fraction`、重复级 Bootstrap 95% CI、试次级 Wilson 95% CI（`N_rep=50`，`0/50` 上界 `7.13%`）、统一 $\delta$ 网格及三层独立测试预算上 100% 一致；
   - 复核已知夹角 `QR(U_rot)` 严格满足投影奇异值 $=\sin(\theta)$、FP64 QR 正交误差门禁合理、FP32 subnormal 尺度（`3.7434e-23` / `1.0842e-19` / `2.6470e-23`）准确、四级预算严格隔离。

---

## 二、预算、保护范围与执行状态确认

- **正式实验预算无变化**：仍为 **36 runs / `373.3 min (~6.22 h)`**。
- **保护范围**：仅修改 `temp_review_phase2/` 下上述 3 份文档；所有训练源码、`main` 分支、论文正文、历史实验结果与正式实验注册表均未修改。
- **已执行 vs 仅设计边界**：本轮仅完成文档修订与数学/一致性核查；**快速 CPU 单元测试、独立统计敏感性测试套件（1,350 次重复）、T4 GPU 冒烟测试及正式 36 runs 实验均处于“仅设计、尚未执行”状态**，绝不声称任何测试已通过。
