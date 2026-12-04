# Phase 2.3.6 执行与算法决策报告（`PHASE_2_3_6_ALGORITHM_DECISION_REPORT.md`）

- **阶段**：Phase 2.3.6（AGSO 算法定义重构与方向冲突语义裁决）
- **目标分支**：`review/phase-2-2-temp`（基于父提交 `d6bfaeef8bcc25a3ec8971b4d202edfbe324a869`）
- **保护边界确认**：`main`（`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`）、`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`、论文、历史结果、正式实验登记表及 Phase 2.3.1–2.3.5 全部文件均**零修改、零覆盖**；正式 Phase 2.3 的 36 组 GPU 实验运行次数仍为 **0**。
- **本阶段独立测试内核**：[`merivirrat/agso-lora-phase236-math-bench`](https://www.kaggle.com/code/merivirrat/agso-lora-phase236-math-bench)（v1 完成于 `2026-12-04 03:49 UTC`，执行耗时 `6.86 s`）
- **运行环境与种子**（动态采集）：`Tesla T4 (14911.7 MB)` | `Python 3.13.16` | `PyTorch 2.11.0+cu130` | `CUDA 13.0` | `cuDNN 92700` | `NumPy 2.1.3` | `scipy-openblas 0.3.27`；Task 6 种子 `23601`，Task 8 种子 `80000 + d + 10k + r`。

---

## 1. 严格区分：理论证明 vs 已有实测 vs 待验证假设

| 层级 | 核心结论 | 证据来源 |
|---|---|---|
| **严格理论证明** | 原 AGSO 逐列有符号门控在 $U \mapsto -U, UD, UQ$ 下均不保持不变；且**已证明不可能性定理**：对任意 $k \ge 2$ 与非恒定 $\tau \in (-1, 1)$，逐坐标有符号阈值门控不可能对 $SO(k)$ 旋转不变。`C1/C2/C3` 与 `E/F/G` 均严格满足正交基旋转不变，但仅 `E/F/G` 具备区分建设性/破坏性方向的能力。 | `MATHEMATICAL_DERIVATIONS.md` |
| **已有数值/GPU 实测** | (1) Task 6（15 项可证伪测试）：`E/F` **15/15**、`G` **14/15**（仅 FP32 SVD `cond=1e5` 漂移）、`C1/C2/C3` **13/15**（同向建设性梯度被误删 100%）、`A` **10/15**、`D` **8/15**（同向建设性梯度被误删 75.4%）。<br>(2) Task 8（384 组公平独立单次 T4 基准）：最大形状（$d=8960, k=32, r=16$，FP32）下全部 8 候选延迟仅 **`0.181 ~ 0.397 ms`**，峰值 `alloc 11.96 ~ 13.05 MB`（`res 26.0 MB`）。<br>(3) Phase 2.3.5 真实 LLM 实测：`tau=-0.15` 在 114,688 个坐标中 **0 触发**（`min=-0.1283`）。 | `output/task6_falsifiable_correctness.csv`<br>`output/task8_isolated_gpu_benchmark.csv`<br>`../phase235/output/real_llm_gate_distribution.json` |
| **待验证假设（尚未实验）** | `F`、`G`、`C2` 在真实 4 任务 LLM（`Finance→ARC→GSM8K→AGNews`）上相对 `b_anchor_only` 与 `strict` 的实际 OP/BWT/FWT/CCS 表现；以及 $\tau_{\text{dir}}=0.0$ 在真实多任务流上的自然门控率与遗忘抑制效果。 | `MINIMAL_VALIDATION_PLAN.md`（待审核批准后执行） |

---

## 2. 十项核心研究决策逐项裁决（Section 十）

### Q1. 原始 AGSO（Candidate D）是否应该保留？
- **结论：仅保留作为历史对照组（Baseline/Control），不应继续作为论文核心主方法推进。**
- 理由：Phase 2.3.5–2.3.6 已同时从理论与实测证明其存在双重根本缺陷：(a) 数学不良定（任意基翻号与旋转改变梯度高达 `77%–100%`，Task 6 仅 `8/15`，对纯同向建设性梯度误删 `75.4%`）；(b) 在真实 LLM 正式阈值 `tau=-0.15` 下 `114,688` 次实测全为零触发。

### Q2. 如果保留原始 AGSO，必须放弃哪些数学声明？
若在任何文档或对照实验中保留原 AGSO，**必须彻底放弃以下四项声明**：
1. 放弃“检测历史子空间方向冲突（Subspace-Level Conflict Detection）”声明（实际依赖任意 SVD 坐标轴）；
2. 放弃“$c_{ij} < \tau$ 对应破坏性反向冲突、$c_{ij} \ge \tau$ 对应建设性正迁移”的语义声明（SVD 符号任意）；
3. 放弃“$U$ 仅表征历史子空间”的几何不变性声明；
4. 放弃“$\tau = -0.15$ 有效拦截了 $>6\sigma$ 反向冲突尖峰”的实证声明（实测零触发，除非在全 4 任务真实日志中证实非零触发）。

### Q3. Candidate C（几何能量门控）是否值得发展为独立的新算法？
- **结论：值得作为无符号软正交基线（优先 C2 连续无参软投影 `g' = g - ρ g P`）纳入对比，但不应作为“方向冲突门控”主方法。**
- 理由：C1/C2/C3 严格满足符号与旋转不变性且计算极快（C2 仅 `0.181 ms`），但无法区分建设性与破坏性梯度（Task 6 Case 10 均误删 100%），本质上是 O-LoRA/GPM 的软正交松弛，创新性与论文主线（方向对齐门控）存在偏离。

### Q4. 是否应该引入有向参考向量来恢复真正的任务间方向冲突检测？
- **结论：应该。这是数学上唯一能够同时满足“正交基不变性”与“真实区分建设性/破坏性方向冲突”的路径。**
- 理由：不可能性定理表明，仅凭无符号子空间 $P = UU^\top$ 无法定义有向冲突；只有引入带有明确优化方向的外部历史参考（如 $\Delta A_{\text{old}}$），冲突余弦 $\kappa_i = \cos(-g_i, r_i)$ 才具有真实物理语义且可在零超参钝角阈值 $\tau_{\text{dir}} = 0.0$ 下自然生效。

### Q5. Candidate E / F / G 中哪一个最值得优先研究？
**明确排序：`G (子空间 + ΔA 有向锚点)` $\ge$ `F (历史净更新方向 ΔA)` $>$ `E (历史任务梯度参考)`**
1. **第一优先：Candidate G（FP64 子空间 $P$ + $\Delta A_{\text{old}}$ 有向锚点）** — 兼顾历史子空间去噪（滤除 $\Delta A_{\text{old}}$ 的低能量噪声尾部）与严格旋转不变的真实方向冲突检测，同时自然承接项目既有的 `SubspaceBank` 框架；单次延迟仅 `0.374 ms`（56 模块共 ~21 ms/step）。
2. **并列优先（极简消融对照）：Candidate F（纯 $\Delta A_{\text{old}}$ 有向更新参考）** — 零 SVD、零额外反向传播、`15/15` 全通过、单次仅 `0.274 ms`，必须与 G 直接对比以检验子空间投影 $P$ 是否提供真实增量价值（若 G 不优于 F，则应果断采用更简洁的 F！）。
3. **第三顺位：Candidate E（历史任务梯度参考）** — 虽也获 `15/15`，但历史瞬时梯度易受 mini-batch 噪声与参数点漂移过时影响，不如净参数位移 $\Delta A_{\text{old}}$ 稳定且需额外梯度聚合逻辑。

### Q6. 哪些方案只是工程修复，哪些方案属于新算法？
- **仅属工程/数值修复（不解决算法数学良定性）**：**Candidate A**（确定性符号规范化）、**Candidate B**（确定性基构造）、FP64 SVD 替换 FP32 SVD。
- **属于全新算法变体（必须重新命名、重新推导并在论文中明确定义）**：**Candidate C1/C2/C3**（几何能量/软正交门控）、**Candidate E**（历史梯度有向参考）、**Candidate F**（历史净更新方向冲突投影）、**Candidate G**（子空间锚定有向冲突投影）。

### Q7. 哪些方案最有可能在有限 GPU 资源（Kaggle T4）下完成充分实验？
**排序：F > C2 > G > E。**
Task 8 实测证明所有候选的单步投影延迟均 `< 0.40 ms`、显存 `< 14 MB`，因此 T4 资源瓶颈**不在单步开销，而在超参搜索维度**：F（$\tau_{\text{dir}} = 0.0$，零阈值调参）、C2（$\alpha = \rho_i$，零超参）与 G（$\tau_{\text{dir}} = 0.0$ + 已有 95% 能量阈值）均无需昂贵的阈值网格搜索，最适合在有限 T4 预算下完成多随机种子、跨架构的充分验证。

### Q8. 哪个方案最适合最终 SCI Q2 或更高水平论文的研究目标？
- **首选：Candidate G（与 Candidate F 作为核心消融并列验证）**。
- 理由：SCI Q2+ 审稿人最看重 **(1) 数学良定性与不变性证明、(2) 机制真实生效的诊断证据（非零门控与可解释冲突）、(3) 干净的消融链（`b_anchor_only` → `F` → `G` vs `strict` / `C2`）**。以“基于净更新锚点的子空间不变有向冲突投影（或若 F 胜出，则以极简净更新方向投影为核心，结合中层定位 + $B$-anchor）”重构方法，既能讲清原 AGSO 为什么失败（高维集中 + SVD 符号非唯一性），又能提出数学严格成立的新方法，具备清晰的理论贡献与方法学深度。

### Q9. 目前是否有任何方案已经具备进入 `F0`–`F6` 生产代码修改阶段的资格？
- **结论：否。目前没有任何方案具备直接进入 `F0`–`F6` 或启动 36 组正式实验的资格。**
- 原因：(a) 尚未由独立审核裁决最终采用的新算法定义（G / F / C2）；(b) 候选新方法（F/G/C2）尚未在真实 4 任务 LLM 上通过最小 5 组证伪预实验（`MINIMAL_VALIDATION_PLAN.md`），存在真实持续学习效果不如 `b_anchor_only` 的风险。

### Q10. 下一阶段应该进行哪一组最小实验，才能最大程度排除错误研究方向？
- **执行 `MINIMAL_VALIDATION_PLAN.md` 中的 5 组单种子最小证伪实验（约 50–55 T4 GPU 分钟）**：
  `M1 (b_anchor_only)` vs `M2 (strict_mid_lora)` vs `M3 (Candidate F, τ_dir=0)` vs `M4 (Candidate G, τ_dir=0)` vs `M5 (Candidate C2)`。
- 这 5 组实验能一次性回答四个决定性问题：(1) 仅靠 $B$-anchor 能做到多好；(2) 有向参考（F/G）在真实 LLM $\tau_{\text{dir}}=0$ 下是否稳定触发并产生正向收益；(3) 子空间去噪（G）是否真优于纯更新方向（F）；(4) 无符号软投影（C2）能否替代有向检测。

---

## 3. 交付清单与复现说明（全部位于 `temp_review_phase2/phase236/`）

- **复现方法**：将 `temp_review_phase2/phase236/` 推送至 Kaggle Tesla T4（无需联网）或在具备 PyTorch CUDA 的环境中运行 `python3 verify_phase236.py`。
- **交付文件**：
  1. `temp_review_phase2/phase236/PHASE_2_3_6_ALGORITHM_DECISION_REPORT.md`（本决策报告）
  2. `temp_review_phase2/phase236/MATHEMATICAL_DERIVATIONS.md`（Task 1 & 2 完整数学推导与不可能性证明）
  3. `temp_review_phase2/phase236/CANDIDATE_ALGORITHM_COMPARISON.md`（Task 3, 4, 5 统一候选算法对比）
  4. `temp_review_phase2/phase236/THRESHOLD_ANALYSIS.md`（Task 7 阈值理论、零触发分析与防泄漏协议）
  5. `temp_review_phase2/phase236/MINIMAL_VALIDATION_PLAN.md`（Task 6 & 8 总结与下一阶段 5 组最小证伪方案）
  6. `temp_review_phase2/phase236/verify_phase236.py` 与 `kernel-metadata.json`
  7. `temp_review_phase2/phase236/output/task6_falsifiable_correctness.csv`（120 行：8 候选 × 15 项可证伪测试）
  8. `temp_review_phase2/phase236/output/task8_isolated_gpu_benchmark.csv`（384 行：公平独立单次 GPU 性能基准）
  9. `temp_review_phase2/phase236/output/full_execution.log`（完整 Kaggle 执行日志）
