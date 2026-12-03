# Phase 2.2 勘误与审核修订报告（`PHASE_2_2_CORRECTION_REPORT.md`）

- **审计基准**：`main` 分支 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`；临时评审分支 `review/phase-2-2-temp`（本轮修订前父 Commit `1a787b12982f67dea7a9997c32ac8f836ee25f9c`）

---

## 一、本轮修订内容（共 3 份文档）

1. **修订 `SubspaceBank` `F0` 数值保护策略（`PHASE_2_3_PREREGISTRATION.md` 第 3.3 节 & `PHASE_2_3_PREFREEZE_TESTS.md` 测试 2）**
   - **修订前**：使用绝对阈值 `||V_new||_F <= 1e-6` 直接跳过更新，存在误丢弃有效小幅度新方向的风险。
   - **修订后**：改为三层分离策略——① 精确零输入早期安全返回（空历史不建基、有历史原样保留 $U_{\text{old}}$）；② 数值下溢保护（$\le \text{finfo(float32).tiny}$）及对正常非零小信号使用纯信号能量归一化（移除固定 `+ 1e-12`）；③ 相对机器精度噪声过滤 $\sqrt{\min(d_{\text{in}}, k+r)}\cdot \epsilon_{\text{fp32}} \cdot \sigma_1$ 并明示其适用局限；同步更新测试 Z3 预期结果。
2. **修正回归测试误差判据（`PHASE_2_3_PREFREEZE_TESTS.md` 测试 1）**
   - **修订前**：`abs_diff <= atol` 与 `rel_diff <= rtol`（含 `delta_floor=1e-8`）组合导致参考值近零时收紧至 `1e-14`。
   - **修订后**：改用标准组合判据 `|a-b| <= atol + rtol * max(|a|, |b|)` 与 `||X-Y||_F <= atol + rtol * max(||X||_F, ||Y||_F)`，为 6 类比对对象（含 2 步 AdamW 参数、`exp_avg`、`exp_avg_sq`、`step`）逐项给出 `atol/rtol`、理论依据与 dtype 边界。
3. **补充 $\Delta k_{\text{add}}$ 奇异值阈值依据与敏感性检查（`PHASE_2_3_PREREGISTRATION.md` 第 3.3 节 & `PHASE_2_3_PREFREEZE_TESTS.md` 测试 4 Part B）**
   - 说明 $\sigma_i(U_{\text{add,raw}}) = \sin(\theta_i)$ 的几何含义及大维度（$d_{\text{in}}=8960$）下 FP32 SVD 舍入误差上界（$\sim 1.1\times 10^{-5}$），新增多尺度网格 $\delta \in \{10^{-7}, 10^{-6}, 10^{-5}, 10^{-4}, 10^{-3}\}$ 阈值敏感性审计方案（严禁用于调整实验结果）。

---

## 二、预算与状态确认

- **正式实验预算无变化**：仍为 **36 runs / `373.3 min (~6.22 h)`**（独立测试预算 `<2m CPU + ~2.5m GPU 冒烟`）。
- **状态边界**：仅完成文档审查修订；`train_loop4.py` 等源码未修改，`main`、论文与历史数据未修改；CPU 单测、GPU 冒烟与正式 36 runs 均**尚未执行**。
