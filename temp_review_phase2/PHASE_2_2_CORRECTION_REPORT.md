# Phase 2.2 勘误与审核修订报告（`PHASE_2_2_CORRECTION_REPORT.md`）

- **审计基准**：`main` 分支 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`；临时评审分支 `review/phase-2-2-temp`（本轮修订前父 Commit `3e7147442726ecfa82fae4d1da975b3d22ed619c`，祖父 `2aa1048fb402f8b5e619a6a97f5bd6f27b31fdee`）

---

## 一、本轮 5 项关键修订汇总（仅修改 3 份文档）

1. **修复已知夹角 Ground Truth 构造（`PHASE_2_3_PREFREEZE_TESTS.md` 第 2.1 节）**
   - **修订前**：将旋转后的新方向 $u_{\text{new}}$ 与 $Q_{\text{old}}$ 拼接再做 QR，导致 $(I - Q_{\text{old}}Q_{\text{old}}^\top)U_t$ 奇异值错误变为 `1.0` 而非 $\sin(\theta)$。
   - **修订后**：改为仅对旋转方向矩阵 $U_{\text{rot}}$ 做 QR 得 $U_t$（严禁把 $Q_{\text{old}}$ 拼入 QR 输入矩阵），并要求对 $\theta \in \{90^\circ, 10^\circ, 1^\circ, 0.1^\circ, 0.01^\circ\}$ 分别比对并记录理论值 $\sin(\theta)$、FP64 构造值与 FP32 投影实测值及其误差。
2. **修复 FNR / FPR 统计推断与置信区间（`PHASE_2_3_PREFREEZE_TESTS.md` 第 2.3 节 & `PHASE_2_3_PREREGISTRATION.md` 第 3.3 节 C）**
   - 取消跨重复合并方向后套用 Wilson 区间的不合理独立假设；改为以每次重复 $r \in \{1,\dots,50\}$ 为独立统计单位，报告 FNR 分布与**重复级 Bootstrap 95% CI**（$B=2000$）；Wilson 95% CI 仅用于分母明确为 $N_{\text{rep}}=50$ 的试次级二值事件；显式指出 `0/50` 误报的 95% Wilson 上界仍为 `7.13%`，不能证明误报率极低。
3. **修正 FP64 QR 正交误差规范（`PHASE_2_3_PREFREEZE_TESTS.md` 第 2.1 节）**
   - 删除无条件 `< 1e-15` 保证；要求每次构造实测记录 `||Q.T @ Q - I||_F`、`max_abs(Q.T @ Q - I)`、维度、`dtype` 与计算环境，对照暂定门禁（`max_abs <= 1e-12, F <= 1e-11` *provisional*），超标即标 `CONSTRUCTION_FAILED` 并剔除出统计。
4. **重新核算 FP32 `subnormal` 范数范围（`PHASE_2_3_PREREGISTRATION.md` 第 3.3 节 A & `PHASE_2_3_PREFREEZE_TESTS.md` 测试 2）**
   - 修正此前错误计算的 `1.18e-23` 为精确平方根参考尺度 $\sqrt{2^{-149}} \approx 3.7434\times 10^{-23}$（对应 $\sqrt{2^{-126}} \approx 1.0842\times 10^{-19}$）；严格区分单元素理论尺度、多元素逐元素平方舍入为零（$|v_j| < \sqrt{2^{-150}} \approx 2.647\times 10^{-23}$）、求和累加效应与 CUDA FTZ 设备实测差异，明确 `new_energy` 分类不构成对所有矩阵范数的普遍区间保证。
5. **核算 50 次敏感性测试预算并拆分测试层级（`PHASE_2_3_PREFREEZE_TESTS.md` 第 2.2 节 & `PHASE_2_3_PREREGISTRATION.md` 第五节）**
   - 明确 3 维度 × 8 情景 × 50 重复 = **1,200 次重复**（1,950 次 FP64 QR + 1,200 次 FP32 SVD，含 `d_in=8960` 400 次重复），保持 50 次重复不缩减，将非正式测试拆分为**快速 CPU 单元测试（`< 2 min`）**、**独立统计敏感性测试套件（`~2–6 min` CPU / `< 1 min` GPU）**与 **T4 GPU 冒烟测试（`~2.5 min`）**三层独立核算；正式实验预算保持 **36 runs / `373.3 min (~6.22 h)`**。

---

## 二、保护范围与未执行状态确认

- **未修改**：所有训练源码（含 `train_loop4.py`）、`main` 分支、论文正文、历史实验数据与正式实验注册表均未修改。
- **未运行测试**：快速 CPU 单元测试、独立统计敏感性测试套件（1,200 次重复）、T4 GPU 冒烟测试及正式 36 runs GPU 实验**均未执行**，文档修订不代表测试通过。
