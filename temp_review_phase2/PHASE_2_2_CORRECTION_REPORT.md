# Phase 2.2 勘误与终稿修订报告 (`PHASE_2_2_CORRECTION_REPORT.md`)

- **审计基准**：`main` 分支 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`；临时评审分支 `review/phase-2-2-temp`（本轮修订前父 Commit `9f7244f54ea5d2fd5b66df4f9601d51b49bdc458`）
- **状态与保护声明**：本轮仅修订 `review/phase-2-2-temp` 分支 `temp_review_phase2/` 目录下的 3 份文档；`main` 分支、训练源码、论文正文与历史实验数据均未修改，未启动 GPU，所有冻结前测试目前仍处于**未执行**状态。

---

## 一、本轮终稿修订前后差异汇总

1. **修正新增子空间维度 $\Delta k_{\text{add}}$ 数学定义（`PHASE_2_3_PREREGISTRATION.md` 第 3.3 节）**
   - **修订前**：误将矩阵能量 `||U_add_raw||_F^2` 定义为有效新增维度 $\Delta k_{\text{add}}$。
   - **修订后**：严格区分新增方向能量 $E_{\text{add}} = \|U_{\text{add,raw}}\|_F^2$ 与有效新增维度（秩）$\Delta k_{\text{add}} = \text{count}(\sigma_i(U_{\text{add,raw}}) > 10^{-6})$，保持 `Retention_new` 主公式与 `SubspaceBank` 算法不变。
2. **明确 `Retention_new` 指标解释边界与日志字段命名（`PHASE_2_3_PREREGISTRATION.md` 第 3.3 节）**
   - **修订前**：仅给出数学定义，未显式划清与任务长期记忆率的边界。
   - **修订后**：明确该指标衡量 **`SubspaceBank` 对新任务 LoRA-$A$ 正交新方向能量的覆盖率 / 压缩保留率**，**不等同于模型对新任务知识的长期记忆率**；推荐使用 `novel_a_subspace_coverage` 为主日志字段，并保留 `retention_new` 兼容别名。
3. **修正 GPU 冒烟测试显存验收条件（`PHASE_2_3_PREFREEZE_TESTS.md` 测试 5）**
   - **修订前**：包含 `memory_reserved() >= max_memory_allocated()` 绝对条件及无条件 `del model, base_model, optimizer`。
   - **修订后**：改为仅记录并报告 `memory_reserved()` 与 `max_memory_allocated()`（不因 allocator 正常释放缓存误判失败）；明确 `memory_allocated()` 为判断泄漏的主依据；标明 `1 MB` 为测量噪声容差并要求报告基线、峰值、清理后及实际差值；对照 `train_loop4.py` L561 采用 `try/finally` 条件安全释放；保留 `torch.cuda.synchronize()` 计时规范。
4. **明确默认 AGSO 回归测试浮点容差依据（`PHASE_2_3_PREFREEZE_TESTS.md` 测试 1）**
   - **修订前**：仅给出单一口径绝对误差阈值。
   - **修订后**：在同硬件、同精度、同输入与同随机种子前提下，为 6 类比对对象分别规定**绝对误差 + 相对误差**双阈值，并给出 FP32 机器精度、AdamW 链式运算与 SVD 投影矩阵唯一性的阈值依据。

---

## 二、预算与已审/待办边界确认

- **正式实验预算无变化**：仍为 **36 runs / `373.3 min (~6.22 h)`**（P0 `190.8m`、P1 `146.2m`、P2 `36.3m`），独立测试预算（CPU `<2m` + GPU 冒烟 `~2.5m`）不计入正式预算。
- **已完成 vs. 尚未执行**：文档与测试规范审查修订已完成；代码实现（`F0`–`F6`）、冻结前自动化测试、GPU 冒烟测试与 Phase 2.3 正式实验均**尚未执行**。
