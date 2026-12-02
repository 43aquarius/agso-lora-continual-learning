# Phase 2.2 勘误与证据补充报告 (`PHASE_2_2_CORRECTION_REPORT.md`)

- **审计基准**：仓库 `main` 分支 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`
- **只读声明**：本轮勘误严格保持只读，未修改任何训练源码、论文 `.tex` 源码或原始实验结果，未启动 GPU，未推送 GitHub。

---

## 一、逐项勘误与源码核验汇总

### 1. 数学形式化勘误（`AGSO_MATHEMATICAL_FORMULATION.md`）
1. **B-anchor 损失函数的源码交叉核验（重要发现）**：
   - 逐行检查仓库全部 4 个 Kaggle 训练脚本：
     - `kaggle_kernels/h1_h2_inner_loop/train_h1_h2.py` L453
     - `kaggle_kernels/h3_h4_inner_loop/train_h3_h4.py` L472
     - `kaggle_kernels/rigor_loop3/train_loop3.py` L474
     - `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` L474
   - **核验结论**：4 个脚本**全部使用未归一化的平方和 `torch.sum((p - prev_b_snapshots[n].to(device)) ** 2)`**，而非逐矩阵 `mean()`。此前伪代码文件 `AGSO_ALGORITHM_PSEUDOCODE.md` 第 48 行误写为 `mean((B_cur - B_prev)^2)`，系伪代码笔误；数学形式化文档中的 $\sum_{l,m} \|B^{(l,m)} - B_{t-1}^{(l,m)}\|_F^2$ 与实际运行代码一致，本轮已保留原始定义并在文档中显式标出“未归一化求和导致大输出维度模块权重更高”的性质。
2. **SVD 尺度偏差的理论纠正**：
   - 此前 `PHASE_2_2_METHOD_AUDIT.md` L31 将“Kaiming 初始化单元素尺度 $O(1/\sqrt{d_{\text{in}}})$”混淆为“整行向量 L2 范数”。现严格区分：元素标准差 $\sim O(1/\sqrt{d_{\text{in}}})$ 时，长度为 $d_{\text{in}}$ 的整行向量期望 L2 范数为 $\mathbb{E}[\|a_{0,i}\|_2^2] = d_{\text{in}} \cdot \frac{1}{3 d_{\text{in}}} = \frac{1}{3}$，即 **$\|a_{0,i}\|_2 = O(1) \approx 0.577$**。
   - 因此，新旧基总能量比较（$\|A_t\|_F^2$ vs $\|U_{\text{hist}}\|_F^2 = k_{t-1}$）**列为待验证经验问题**，明确后续必须统计各任务 $A_t$ 的 Frobenius 范数、行范数分布、奇异值谱及 95% 截断后的新方向保留率，不擅自修改原始 SVD 定义。

### 2. 复杂度分析勘误（`AGSO_COMPLEXITY_ANALYSIS.md`）
1. **单步投影 FLOPs 明确展开**：两次矩阵乘合计 $\approx 4 r k d_{\text{in}}$ FLOPs；按 $\sum_{m \in \mathcal{M}} d_{\text{in}}^{(m)} = 3 d_{\text{model}} + d_{\text{ff}}$ 重新严谨核算，Qwen2.5-1.5B 为 `~0.778 GFLOPs/步`，SmolLM2-1.7B 为 `~0.705 GFLOPs/步`。
2. **剔除不严谨耗时推断**：移除“单步投影耗时在亚毫秒量级”的表述，明确 Python 循环调度、CPU→GPU 拷贝与 kernel 启动延迟不可仅由 FLOPs 推断，实测微基准耗时标注为 **`NOT MEASURED`**。
3. **CPU 与 GPU 内存严格分层**：依据 `train_loop4.py` L129（`.cpu()`）、L515（`.cpu()`）、L157 与 L474（`.to(device)`），将理论空间拆分为 **CPU RAM 常驻**（`≤72.9 MB` Qwen / `≤66.0 MB` SmolLM2）、**GPU 常驻额外显存**（`0 MB`）与 **GPU 临时峰值增量**（逐模块拷贝与 `b_reg` 计算图激活）。所有实测内存/显存均标注 **`NOT MEASURED`**。

### 3. 创新贡献归因勘误（`AGSO_CLAIM_EVIDENCE_MATRIX.md`）
1. 将 `83.2% OP` 与 `79.4% CCS` 严格降级为**现有 Seed 42 跨版本实验中的观测比例**，明确指出 `run_001`（`train_h1_h2.py@7f3a8208`）、`run_011`（`train_loop3.py@9c1b24fb`）与 `run_013`（`train_loop4.py@fca67a20`）来自三个不同代码版本，在同版本多种子受控消融完成前不得认定因果贡献比例。
2. 补充**被投影梯度能量占比 $R_{\text{removed}} = \|G - \tilde{G}\|_F^2 / (\|G\|_F^2 + 10^{-12})$** 定义，说明不可仅依赖 `gate_ratio` 评价 $A$ 投影作用。
3. 将 `run_007` 的“格式坍塌”宣称降级为**严重性能退化（疑似格式受损）**，因现有日志未保存生成样例或格式解析失败率。
4. 将 `SmolLM2-1.7B` 结果严格定位为**单种子跨模型初步验证**。

### 4. 实验登记表规范化（`experiment_registry_v2.csv`）
- 保留原版 `experiment_registry.csv` 未动；更新 `experiment_registry_v2.csv`（19 行 × 31 列）。
- `Seed` 统一为纯整数（`42`、`1024`、`2026`），随机性来源由 `Seed_Implementation` 单独记录；新增 `Peak_VRAM_MB` 列并统一空值语义（`N/A` 仅用于不适用/失败前中止项，`NOT MEASURED` 用于未采集指标，`None` 已全部清除）。

### 5. Phase 2.3 预注册实验方案（`PHASE_2_3_PREREGISTRATION.md`）
- 设计了涵盖 WP1–WP5 共 35 次运行（总预算约 `382.1 min / ~6.4 h` on T4）的完整预注册方案，覆盖 `seq_lora`、`b_anchor_only`、`a_proj_only`、`mid_agso_lora`、同 $\lambda_B$ 四层区对照、原始 vs 归一化 SVD、$\tau$ 扫描、Qwen 3-seed 配对及 SmolLM2 3-seed/消融对照，并明确科学问题、主指标、预算与 `P0/P1/P2` 优先级。

---

## 二、本轮交付文件清单（共 6 份）

1. `PHASE_2_2_CORRECTION_REPORT.md`（本报告）
2. `AGSO_MATHEMATICAL_FORMULATION.md`（修正版）
3. `AGSO_COMPLEXITY_ANALYSIS.md`（修正版）
4. `AGSO_CLAIM_EVIDENCE_MATRIX.md`（修正版）
5. `experiment_registry_v2.csv`（规范化更新版）
6. `PHASE_2_3_PREREGISTRATION.md`（Phase 2.3 预注册方案）
