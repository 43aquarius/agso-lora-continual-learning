# Phase 2.2 勘误与审核修订报告（`PHASE_2_2_CORRECTION_REPORT.md`）

- **审计基准**：`main` 分支 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`；临时评审分支 `review/phase-2-2-temp`（本轮修订前父 Commit `420da0c0fdf1a5bd6998afc6272be1f92a179590`，祖父 `1a787b12982f67dea7a9997c32ac8f836ee25f9c`）

---

## 一、本轮修订内容（共 3 份文档）

1. **重新审查 $\Delta k_{\text{add}}$ 数值阈值与多阈值报告规范（`PHASE_2_3_PREREGISTRATION.md` 第 3.3 节 C & `PHASE_2_3_PREFREEZE_TESTS.md` 测试 4 Part B）**
   - 将 $\sqrt{\min(d_{\text{in}}, k+r)}\cdot\epsilon_{\text{fp32}}\cdot\sigma_1$ 明确降级为启发式尺度估计（非严格误差上界），对照标准 $\max(m,n)\epsilon_{\text{mach}}\sigma_1$ 数值秩判据并区分四类残差来源；将主报告阈值 `1e-6` 显式标记为 **`provisional`（暂定）**，补齐覆盖 6 类情景、同时观察误报率与漏报率的合成敏感性测试，以及多阈值+奇异值谱+不稳定区间报告规范。
2. **分析历史基能量掩盖弱新方向问题（`PHASE_2_3_PREREGISTRATION.md` 第 3.3 节 B & `PHASE_2_3_PREFREEZE_TESTS.md` 测试 2 Case Z5）**
   - 对“20 个历史正交方向 + 1 个 `1e-7` 正交新方向”场景给出明确分析（当前 95% 能量截断会丢弃该弱方向并使 `novel_a_subspace_coverage = 0.0`，属于能量截断策略设计取舍而非数值不稳定），中性对比 4 类处理方案的算法变化、开销、副作用与公平比较要求（不擅自选定或改动 `raw` 默认实现），并在测试规范中新增 `Case Z5`。
3. **校准回归测试与诊断无干扰测试容差表述（`PHASE_2_3_PREFREEZE_TESTS.md` 测试 1 & 测试 5）**
   - 明确 6 类比较对象各自的度量方式（标量绝对差 / Frobenius 范数 / 逐元素 `max_abs`），区分理论精确一致与潜在 GPU 并行归约误差，将所有未经实测校准的 `atol/rtol` 显式标记为 **`provisional`（暂定）**；修正测试 5 损失与参数张量的标准组合判据公式，并说明变更精度、GPU 型号或算子实现时须重新校准容差。

---

## 二、预算与状态确认

- **正式实验预算无变化**：仍为 **36 runs / `373.3 min (~6.22 h)`**（独立测试预算 `<2m CPU + ~2.5m GPU 冒烟`）。
- **严格保护与未执行状态**：源码（含 `train_loop4.py`）、`main` 分支、论文正文与历史数据/注册表均未修改；CPU 单测、GPU 冒烟测试与正式 36 runs 实验均**尚未执行**。
