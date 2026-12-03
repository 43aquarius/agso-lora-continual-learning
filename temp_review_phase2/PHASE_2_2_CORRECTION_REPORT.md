# Phase 2.2 勘误与审核修订报告（`PHASE_2_2_CORRECTION_REPORT.md`）

- **审计基准**：`main` 分支 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`；临时评审分支 `review/phase-2-2-temp`（本轮修订前父 Commit `63c5072ff38b52408ac08e7debf0c8015afde97c`）

---

## 一、本轮基底无关子空间指标修订汇总（仅修改 3 份文档）

1. **修复原 `direction_fnr` 一对多误判 → 改为 `subspace_miss_fraction`（`PHASE_2_3_PREREGISTRATION.md` 第 3.3 节 C & `PHASE_2_3_PREFREEZE_TESTS.md` 第 2.3 节）**
   - **问题根源**：逐列判据 $\|U_{\text{det}}^\top q_{\perp,j}\|_2^2 < 0.5$ 在 $Q_{\perp}=[e_1, e_2], U_{\text{det}}=[(e_1+e_2)/\sqrt{2}]$ 反例中把两个真实方向都判为捕获（尽管检出子空间仅一维）。
   - **修正方案**：改用 $M = Q_{\perp}^\top U_{\text{det}}$ 的主角度 SVD 奇异值 $\sigma_i(M) = \cos(\phi_i)$，定义被覆盖维度 $m_{\text{cov}} = \text{count}(\sigma_i(M) \ge 1/\sqrt{2}) \le \min(m_{\text{true}}, k_{\text{det}})$ 与 `subspace_miss_fraction = 1 - m_cov / m_true`（反例下 $m_{\text{cov}}=1$，漏检比例严格等于 `0.5`），对 $Q_{\perp} \to Q_{\perp} R_1$ 与 $U_{\text{det}} \to U_{\text{det}} R_2$ 严格双正交旋转不变，并规范 `m_true=0`、`U_det` 为空及维度不等边界。
2. **修复原 `spurious_fp_count` 列基底依赖 → 改为 `spurious_subspace_dim` + `spurious_subspace_energy`**
   - **问题根源**：逐列判据 $\|Q_{\perp}^\top u_i\|_2^2 < 0.5$ 在 $U_{\text{det}}=[e_1, e_5]$ 经 45° 正交旋转后会改变伪方向计数。
   - **修正方案**：改用 $N = (I - Q_{\perp}Q_{\perp}^\top) U_{\text{det}}$ 的 SVD 奇异值定义 `spurious_subspace_dim = count(σ_i(N) > 1/√2)`（严格双正交旋转不变），并保留连续指标 `spurious_subspace_energy = ||N||_F^2`。
3. **新增 8 项精确解析测试与统计一致性核验**
   - 覆盖 1 维覆 2 维反例、1 真 1 伪、$U_{\text{det}}$ 任意旋转、$Q_{\perp}$ 任意旋转、完全相同、完全正交、检出维 $>$ 真实维及 3 类空边界；全部断言精确解析值。
   - 确认 5 个指标（`subspace_miss_fraction`、`uncovered_gt_energy`、`spurious_subspace_dim`、`spurious_subspace_energy`、`rank_deficit_fraction`）含义互不重叠、重复 $r \in \{1,\dots,50\}$ 仍为唯一独立统计单位、Bootstrap 与试次级 Wilson CI（`0/50` 上界 `7.13%`）严格对齐；情景 9 无需新增，测试预算保持 **1,350 次重复 / 2,250 次 FP64 QR / `~2.5–7 min` CPU**，正式实验预算保持 **36 runs / `373.3 min (~6.22 h)`**。

---

## 二、保护范围与执行状态确认

- **未修改**：所有训练源码、`main` 分支、论文正文、历史实验结果与正式实验注册表均未修改。
- **未执行测试**：本轮未运行快速 CPU 单元测试、独立统计敏感性测试套件、T4 GPU 冒烟测试或正式 36 runs 实验，仅完成文档数学修正与跨文档一致性核查。
