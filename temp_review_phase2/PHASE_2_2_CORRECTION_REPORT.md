# Phase 2.2 勘误与证据补充报告 (`PHASE_2_2_CORRECTION_REPORT.md`)

- **审计基准**：仓库 `main` 分支 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`
- **只读与分支保护声明**：全部修订仅提交于临时评审分支 `review/phase-2-2-temp` 的 `temp_review_phase2/` 目录；`main` 分支、训练源码、论文 `.tex` 源码与原始历史实验数据均未改动，未启动 GPU，未运行新实验。

---

## 一、第一轮勘误与源码核验汇总

### 1. 数学形式化勘误（`AGSO_MATHEMATICAL_FORMULATION.md`）
1. **B-anchor 损失函数的源码交叉核验**：
   - 逐行检查仓库全部 4 个 Kaggle 训练脚本（`train_h1_h2.py` L453、`train_h3_h4.py` L472、`train_loop3.py` L474、`train_loop4.py` L474），确认全部使用未归一化平方和 `torch.sum((p - prev_b_snapshots[n].to(device)) ** 2)`。数学形式化保留原始 `torch.sum` 定义并注明不同输出维度模块的权重差异。
2. **SVD 尺度偏差的理论纠正**：
   - 区分元素尺度 $O(1/\sqrt{d_{\text{in}}})$ 与整行向量 L2 范数 $O(1) \approx 0.577$；将新旧基总能量比较列为 Phase 2.3 待实测问题，不擅自修改原始 SVD 算法定义。

### 2. 复杂度分析勘误（`AGSO_COMPLEXITY_ANALYSIS.md`）
1. 按单模块两次矩阵乘 $\approx 4 r k d_{\text{in}}$ 重算单步投影 FLOPs（Qwen2.5-1.5B 约 `0.778 GFLOPs/步`，SmolLM2-1.7B 约 `0.705 GFLOPs/步`），移除“亚毫秒耗时”推断。
2. 按源码 `.cpu()` 与 `.to(device)` 区分 **CPU RAM 常驻**（Qwen `≤72.9 MB` / SmolLM2 `≤66.0 MB`）、**GPU 常驻额外显存**（`0 MB`）与 **GPU 临时张量理论数据规模**；所有实测显存与微基准耗时标注 **`NOT MEASURED`**。

### 3. 创新贡献归因勘误（`AGSO_CLAIM_EVIDENCE_MATRIX.md`）
1. 将 `83.2% OP` / `79.4% CCS` 限定为 `run_001/011/013`（三个不同代码版本）在 Seed 42 上的观测比例，不得认定为已证明的因果贡献。
2. 补充梯度能量移除率 $R_{\text{removed}}$ 定义；将 `run_007` “格式坍塌”降级为严重性能退化（缺生成样例统计）；将 SmolLM2 定位为单种子跨模型初步验证。

### 4. 实验登记表规范化（`experiment_registry_v2.csv`）
- 保留旧版 `experiment_registry.csv`；规范化 `experiment_registry_v2.csv`（19 行 × 31 列，纯数字 `Seed`、新增 `Peak_VRAM_MB` 并统一 `N/A` / `NOT MEASURED`）。

---

## 二、第二轮独立审核遗留问题修订清单

1. **修复 `AGSO_ALGORITHM_PSEUDOCODE.md`**：
   - 将 Algorithm 1 中 `L_B` 更新由错误的 `mean((B_cur - prev_b_snapshots[name])^2)` 修复为严格对齐真实代码（`train_loop4.py` L474）与数学形式化的 `sum((B_cur - prev_b_snapshots[name].to(GPU))^2)`。
   - 完整核对并显式标注 5 项实现细节：全层 $4L$ 模块求和范围、任务末 CPU RAM 滚动快照覆写（L515）、`SubspaceBank` 与 `prev_b_snapshots` 的 CPU↔GPU 按模块拷贝、累积 backward → 中层 $A$ 梯度投影 → 全局 `clip_grad_norm_(1.0)` → `AdamW.step()` 的严格顺序，以及任务边界 `AdamW` 重置；同步修正文末对照表中 SVD 尺度与单种子观测比例表述。
2. **修正 `PHASE_2_3_PREREGISTRATION.md` 计算预算**：
   - 重新核算全部工作包：WP1 `134.7 min` + WP2 `44.9 min` = **P0 `179.6 min (~2.99 h)`**；WP3 `67.2 min` + WP4 `79.0 min` = **P1 `146.2 min (~2.44 h)`**（原误算为 `166.2 min`）；WP5 = **P2 `36.3 min (~0.61 h)`**；总计 **35 runs，362.1 min (~6.04 h)**（原误算为 `382.1 min`）。
3. **修正 `AGSO_COMPLEXITY_ANALYSIS.md` 显存表述**：
   - 明确 `≤ 24.3 MB`（Qwen）/ `≤ 22.0 MB`（SmolLM2）仅为 `prev_b_snapshots` 的**理论快照数据规模**，不包含 autograd 中间图、缓存分配器与显存碎片，不得作为完整 GPU 临时峰值显存的严格上界；实际 GPU 临时显存峰值严格标注为 **`NOT MEASURED`**。
4. **优化 `PHASE_2_3_PREREGISTRATION.md` 统计设计表述**：
   - 将 WP1 中的“精确因果拆解 / 核心因果结论”全部修订为**“配对消融下的组件效应与交互效应估计”**，注明 3 种子不足以支撑严格统计因果定论。
   - 在随机种子策略中显式增加泛化边界声明：**所有训练种子共用 `Data_Split_Seed=42`，本轮实验主要评估训练随机性，不代表不同数据划分下的泛化能力**。

---

## 三、交付文件清单（`review/phase-2-2-temp` 分支 `temp_review_phase2/`）

1. `PHASE_2_2_CORRECTION_REPORT.md`（本报告，已更新至第二轮修订）
2. `AGSO_ALGORITHM_PSEUDOCODE.md`（已修复 `sum` 形式与全部实现细节）
3. `AGSO_MATHEMATICAL_FORMULATION.md`（修正版，与伪代码交叉核验一致）
4. `AGSO_COMPLEXITY_ANALYSIS.md`（已修正快照理论数据规模表述）
5. `AGSO_CLAIM_EVIDENCE_MATRIX.md`（修正版）
6. `PHASE_2_3_PREREGISTRATION.md`（已修正计算预算与统计设计表述）
7. `experiment_registry_v2.csv`（规范化更新版，旧版 `experiment_registry.csv` 保留）
