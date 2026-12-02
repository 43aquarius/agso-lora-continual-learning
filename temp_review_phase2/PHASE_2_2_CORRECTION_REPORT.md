# Phase 2.2 勘误与第五轮终稿修订报告 (`PHASE_2_2_CORRECTION_REPORT.md`)

- **审计基准**：`main` 分支 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`；临时评审分支 `review/phase-2-2-temp`（本轮修订前父 Commit `70c61ea273229077a5c1c206b5fbc10e3c09d185`）
- **只读与保护声明**：本轮为最后一轮文档与测试规范修订，仅修改 `review/phase-2-2-temp` 分支 `temp_review_phase2/` 目录下的 3 份文档；`main` 分支、训练源码、论文正文与历史实验数据均未改动，未启动任何 GPU 实验。

---

## 一、第五轮修订核心差异汇总

1. **修正 New-Direction Retention Rate 定义（`PHASE_2_3_PREREGISTRATION.md` 第 3.3 节 & `PHASE_2_3_PREFREEZE_TESTS.md` 测试 3）**
   - **修订前**：使用 `||U_t^T V_new||_F^2 / (||V_new||_F^2 + ε)`，当新方向位于历史子空间 $U_{\text{old}}$ 内时会被历史方向污染而错判为高保留率。
   - **修订后**：先提取正交于历史子空间的新方向分量 $V_{\perp} = (I - U_{\text{old}}U_{\text{old}}^\top)V_{\text{new}}$，再以 $\text{Retention}_{\text{new}} = \|U_t^\top V_{\perp}\|_F^2 / (\|V_{\perp}\|_F^2 + \varepsilon)$（当 $\|V_{\perp}\|_F^2 \le 10^{-12}$ 时定义为 `0.0` 并标记 `has_novel=False`）衡量真正保留的新方向能量占比，并给出基于能量加权的多层多模块聚合公式与 5 项解析验证案例（完全正交、完全在历史内、部分在历史内、95% 截断丢失、零矩阵）。
2. **修正 T4 GPU 冒烟测试验收标准（`PHASE_2_3_PREFREEZE_TESTS.md` 测试 5）**
   - **修订前**：使用固定经验区间（`2500–12000 MB`、`<= 100 MB` 泄漏及无同步位置的 `!= 0` 计时）。
   - **修订后**：改为可跨环境复核的无硬编码阈值规则，显式区分 `memory_allocated`、`memory_reserved` 与 `max_memory_allocated`，规定在 `t > 0` 投影循环前后显式调用 `torch.cuda.synchronize()` 再计时，并以运行清理后活跃显存回落至运行前基线（`memory_allocated() - alloc_baseline <= 1 MB`）判定无真实显存泄漏。
3. **加强默认 AGSO 回归测试（`PHASE_2_3_PREFREEZE_TESTS.md` 测试 1）**
   - **修订前**：仅概括性列出 5 类对比指标，未明确区分 `clip_grad_norm_` 前后与“旧版 vs 新版 `SubspaceBank` 互比”。
   - **修订后**：明确在完全相同初始参数、输入、历史子空间、快照、随机种子与计算精度下，逐项比对 6 个精确对象（`b_reg`、投影前梯度、投影后梯度、裁剪后梯度、AdamW 更新后参数、旧版 vs 新版 `SubspaceBank` 投影矩阵 $P_{\text{old}}$ vs $P_{\text{new}}$），并规定失败时落盘最小复现信息 `repro_failure_default_agso.json`。

---

## 二、正式实验预算与未解决问题状态

- **正式实验预算无变化**：维持 **36 runs / `373.3 min (~6.22 h)`**（P0 `190.8m`、P1 `146.2m`、P2 `36.3m`），独立测试预算（CPU `<2m` + T4 冒烟 1 次 `~2.5m`）不计入正式预算。
- **未解决问题**：`F0`–`F6` 尚未写入冻结代码、全部冻结前测试尚未执行、历史 18 runs 的 `Peak_VRAM_MB`/$R_{\text{removed}}$/`run_007` 生成文本仍为未采集状态、Phase 2.3 核心组件与跨模型实验尚未运行。
