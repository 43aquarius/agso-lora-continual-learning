# Phase 2.2 勘误与审核修订报告（`PHASE_2_2_CORRECTION_REPORT.md`）

- **审计基准**：`main` 分支 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`；临时评审分支 `review/phase-2-2-temp`（本轮修订前父 Commit `a82fad6af15c45273e8727703a37e4e9c34af417`）

---

## 一、本轮独立审查修订内容（共 3 份文档）

1. **揭露并规划修复 `SubspaceBank` 全零/极小能量退化问题（`PHASE_2_3_PREREGISTRATION.md` 第 3.3 节 & `PHASE_2_3_PREFREEZE_TESTS.md` 测试 2）**
   - **标记为现有源码待修复问题**：核实 `train_loop4.py` L125–129 `energy = cumsum(s**2) / (sum(s**2) + 1e-12)` 与 `searchsorted(energy, 0.95) + 1` 在“空历史基 + 全零输入”下返回 `k = r` 导致存入虚假正交基；在“非空历史基（$k_{\text{old}} \ge 20$）+ 全零输入”下因重复 95% 截断损失约 5% 既有历史维度；在“空历史基 + 极小能量输入（$\sum s_i^2 \ll 10^{-12}$）”下因固定 `+ 1e-12` 压低能量比而使 95% 截断失效。
   - **未来代码修复方案（列入 `F0`，本轮未改源码）**：对 $\|V_{\text{new}}\|_F \le 10^{-6}$（或总能量 $\le 10^{-12}$）执行早期安全返回；仅在有效能量 $> 10^{-12}$ 时以纯信号总能量归一化。新增 4 项冻结前测试（Z1–Z4）。
2. **明确 $\Delta k_{\text{add}}$ 含义并补充历史子空间保留指标（`PHASE_2_3_PREREGISTRATION.md` 第 3.3 节）**
   - 明确 $\Delta k_{\text{add}} = \text{rank}((I - U_{\text{old}}U_{\text{old}}^\top)U_t)$ 表示更新后子空间在旧子空间正交补中的有效方向数，不一定等于净增长量 $k_t - k_{\text{old}}$；新增 `hist_subspace_retention = ||U_t^T U_old||_F^2 / k_old` 以严格区分旧方向保留、新方向加入与历史方向丢失。
3. **消除 GPU 冒烟测试范围矛盾与 1 MB 概念混淆（`PHASE_2_3_PREFREEZE_TESTS.md` 测试 4 Part C & 测试 6）**
   - 将原属于 `T3` 的 GSM8K 原始生成文本与格式解析失败率验收从 `T1 -> T2` GPU 冒烟测试中移出，独立建立 CPU/合成单测 `test_gsm8k_format_parsing_and_raw_dump`；纠正 `memory_allocated()` 不含 CUDA 上下文元数据的概念混淆，明确 `alloc_baseline` 测量时点及 `1 MB` 为 PyTorch 内部小缓冲区波动容差。
4. **完善回归测试容差公式与 AdamW 状态比对（`PHASE_2_3_PREFREEZE_TESTS.md` 测试 1）**
   - 给出带 $\delta_{\text{floor}} = 10^{-8}$ 的 `rel_diff` / `rel_F_diff` 公式，说明 FP32 机器精度不可作为通用绝对误差依据，并将 2 步 `exp_avg`、`exp_avg_sq` 与 `step` 计数器纳入对比。

---

## 二、预算与阶段状态严格边界

- **正式实验预算无变化**：仍为 **36 runs / `373.3 min (~6.22 h)`**（P0 `190.8m`、P1 `146.2m`、P2 `36.3m`），独立测试预算（CPU `<2m` + GPU 冒烟 `~2.5m`）不计入正式预算。
- **严格状态区分**：
  1. **已完成**：Phase 2.1/2.2/2.3 文档审查修订（仅位于 `review/phase-2-2-temp` 分支 `temp_review_phase2/`）；
  2. **尚未实施**：`F0`–`F6` 及 `SubspaceBank` 全零保护的训练源码修改；
  3. **尚未执行**：全部冻结前 CPU 单元测试；
  4. **尚未执行**：`T1 -> T2` T4 GPU 冒烟测试；
  5. **尚未执行**：Phase 2.3 正式 36 runs GPU 实验。
