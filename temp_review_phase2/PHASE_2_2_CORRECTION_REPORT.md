# Phase 2.2 勘误与证据补充报告（第三轮更新版 `PHASE_2_2_CORRECTION_REPORT.md`）

- **审计基准**：仓库 `main` 分支 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`
- **只读与分支保护声明**：全部修订仅提交于临时评审分支 `review/phase-2-2-temp` 的 `temp_review_phase2/` 目录；`main` 分支、训练源码、论文 `.tex` 源码与原始历史实验数据均未改动，未启动 GPU，未运行新实验。

---

## 一、第一轮勘误与源码核验汇总

1. **数学形式化（`AGSO_MATHEMATICAL_FORMULATION.md`）**：逐行核验全部 4 个训练脚本（`train_h1_h2.py` L453、`train_h3_h4.py` L472、`train_loop3.py` L474、`train_loop4.py` L474），确认全部使用未归一化 `torch.sum`；区分 Kaiming 初始化元素尺度 $O(1/\sqrt{d_{\text{in}}})$ 与整行 L2 范数 $O(1) \approx 0.577$，将新旧基总能量比较列为待验证经验问题。
2. **复杂度分析（`AGSO_COMPLEXITY_ANALYSIS.md`）**：按单模块 $\approx 4 r k d_{\text{in}}$ 重算单步投影 FLOPs（Qwen `~0.778 GFLOPs/步`，SmolLM2 `~0.705 GFLOPs/步`），移除亚毫秒耗时推断；按源码 `.cpu()` 与 `.to(device)` 区分 CPU RAM 常驻、GPU 常驻（`0 MB`）与临时拷贝数据规模，所有实测显存与微基准均标注 `NOT MEASURED`。
3. **创新贡献归因（`AGSO_CLAIM_EVIDENCE_MATRIX.md`）**：将 `83.2% OP` / `79.4% CCS` 限定为跨版本 Seed 42 观测比例；补充 $R_{\text{removed}}$ 定义；将 `run_007` 降级为严重性能退化（缺生成样例统计）；将 SmolLM2 定位为单种子跨模型初步验证。
4. **实验登记表（`experiment_registry_v2.csv`）**：保留旧版 `experiment_registry.csv`；规范化 `experiment_registry_v2.csv`（19 行 × 31 列，纯数字 `Seed`、新增 `Peak_VRAM_MB` 并统一 `N/A` / `NOT MEASURED`）。

---

## 二、第二轮修订汇总（Commit `affb544`）

1. 修复 `AGSO_ALGORITHM_PSEUDOCODE.md` 中 `L_B` 求和形式为 `sum(...)`，显式标注 CPU/GPU 设备转换、快照更新与投影-裁剪-AdamW 顺序。
2. 修正 `PHASE_2_3_PREREGISTRATION.md` 计算预算：P0 `179.6 min`、P1 `146.2 min`（WP3 `67.2m` + WP4 `79.0m`）、P2 `36.3 min`、总计 **35 runs / `362.1 min (~6.04 h)`**。
3. 明确 `AGSO_COMPLEXITY_ANALYSIS.md` 中 `≤ 24.3 MB` / `≤ 22.0 MB` 仅表示快照理论数据规模，不作为完整 GPU 临时峰值显存上界。
4. 将 WP1 表述修订为“配对消融下的组件效应与交互效应估计”，并明示共用 `Data_Split_Seed=42` 不代表不同数据划分泛化能力。

---

## 三、第三轮修订汇总（本轮）

1. **进一步对齐 `AGSO_ALGORITHM_PSEUDOCODE.md` 与 `train_loop4.py` 真实实现**：
   - 将调度器由误写的 `CosineAnnealingLR(opt, total_steps)` 修复为真实源码的 `get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(2, total_steps // 10), num_training_steps=total_steps)`（`train_loop4.py` L435–436），并注明 `total_steps = max(1, ceil(len(train_data) / (B_micro * G_acc)) * E)`。
   - 精确修正 5 处循环细节：`opt.zero_grad()` 位于 epoch 循环外（L439）；每 epoch 开头执行 `Random(run_seed + t*100 + epoch).shuffle(train_data)`（L442）并重置 `step_acc=0`（L443）；手动切片遍历微批而非 `DataLoader`（L444–445）；补充 `NaN/Inf` 中断检查（L477–480）及末个不完整累积窗口仍除以 `GRAD_ACCUM=4` 的行为说明（L482, L486）。
   - 明确界定伪代码仅覆盖 `train_loop4.py` 已有行为，Phase 2.3 新变体均标注为计划功能。
2. **在 `PHASE_2_3_PREREGISTRATION.md` 新增独立“代码实现与冻结前检查”章节**：
   - 逐项细化 `F0`–`F6` 计划功能：`a_proj_only`、独立 `a_proj_layers/b_anchor_layers` 参数化（保护默认中层 A + 全层 B 行为）、`norm_svd` 独立开关（禁止静默替换 `raw` SVD）、全套诊断采集（`R_removed`、峰值 VRAM、投影耗时、$A_t$ 范数/奇异值谱、新方向保留率、生成样例与格式解析失败率）。
   - 严格区分“纯诊断采集（不影响训练数学与轨迹）”与“会改变训练算法或训练结果的变更”。
3. **修订随机种子冻结协议（`PHASE_2_3_PREREGISTRATION.md` 第一节）**：
   - 明确计划设置的 Python/NumPy/PyTorch CPU/CUDA 种子与 `cudnn.deterministic=True / cudnn.benchmark=False`，保留 `Data_Split_Seed=42` 与 `Train_Seed` 分离，显式声明**不能保证所有 GPU 算子完全确定性**，制定 Phase 2.3 新版 `Seed_Implementation` 字段记录规范，且不将未实现项写作已完成。
4. **完善实验矩阵依赖标记与冻结前测试门禁（`PHASE_2_3_PREREGISTRATION.md` 第三、四节）**：
   - 保留已核对的 **35 runs / `362.1 min (~6.04 h)`** 预算（无重复计数、无漏计），在每个实验组中逐行标注依赖的新代码功能编号（`F0`–`F6`），并补充 WP1、WP2、WP3 冻结前必须通过的 8 项自动化测试门禁。

---

## 四、本轮修改文件清单（`review/phase-2-2-temp` 分支 `temp_review_phase2/`）

1. `temp_review_phase2/AGSO_ALGORITHM_PSEUDOCODE.md`
2. `temp_review_phase2/PHASE_2_3_PREREGISTRATION.md`
3. `temp_review_phase2/PHASE_2_2_CORRECTION_REPORT.md`
