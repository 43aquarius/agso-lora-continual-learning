# Phase 2.3.7 独立准入审计总报告（`PHASE_2_3_7_INDEPENDENT_AUDIT_REPORT.md`）

- **阶段**：Phase 2.3.7（LoRA 参数化不变性、有向锚点有效性与最小实验准入审计）
- **目标分支**：`review/phase-2-2-temp`（基于父提交 `beef38c3065746898c3c35e9d6dfba572b032433`）
- **保护边界确认**：`main`（`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`）、`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`、论文、历史结果、正式实验登记表及 Phase 2.3.1–2.3.6 全部文件均**零修改、零覆盖**；正式 36 组 GPU 实验运行次数为 **0**；M1–M5 完整真实 LLM 训练运行次数为 **0**。
- **GitHub Workflow 状态**：仓库根目录无 `.github/workflows`（`NO_GITHUB_WORKFLOWS`）。
- **T4 GPU 实际使用情况**：仅运行短时数值验证内核 [`merivirrat/agso-lora-phase237-readiness-audit`](https://www.kaggle.com/code/merivirrat/agso-lora-phase237-readiness-audit)（`2026-12-04 05:37 UTC` 完成，总 GPU 执行耗时仅 **`3.25 s`**，无大模型下载或训练）。
- **运行环境与种子**：`Tesla T4 (14911.7 MB)` | `Python 3.13.16` | `PyTorch 2.11.0+cu130` | `CUDA 13.0` | `cuDNN 92700` | `NumPy 2.1.3` | `scipy-openblas 0.3.27`；种子：Task 1 `23701`，Task 2 `23702`，Task 3 `23703`。

---

## 1. 实测结果总览与证据层级严格划分（Task 6）

| 审计模块 | 实测通过 / 失败计数 | 证据层级 | 核心结论 |
|---|---|---|---|
| **Task 1：LoRA $GL(r)$ 参数化不变性** | `D: 3/7` \| `F_row: 4/7` \| `G_row: 4/7` \| `F_matrix_fro: 4/7` \| **`F_eff_W_metric: 7/7`**（`grad_cov` 与 `effW_nat`） | **[数学证明 + 合成测试支持]** | 逐行 `F_row`/`G_row` 存在真实 $O(r)/GL(r)$ 缺陷；有效权重度量 `F_eff_W_metric` 精确恢复 $GL(r)$ 协变 |
| **Task 2A：G 子空间去噪（8 工况）** | 20%–100% 子空间与 3× 噪声下 G 全 `100%` 抑制 / `0%` 正交补损伤；`0%` 暴露舍入残留 | **[合成测试支持；真实 LLM 未验证]** | 若噪声在子空间外，G 显著优于 F；但需增加相对范数守卫 `‖r_par‖/‖r‖ > 1e-4` |
| **Task 2B：SVD 精度对比（4 条件数 × 4 方案）** | 非简并（`1e2~1e5`）下 `FP32_in_FP64_SVD` `g_err <= 8e-8`（`7.1~10.0 ms`, `18.5 MB`） | **[GPU 微基准支持]** | 推荐每任务末采用 FP64 SVD，总开销 `< 0.5 s`/task |
| **Task 3：阈值与尺度稳定性** | 角度边界 `28/28`；参考尺度 `raw 4/6 (FAIL)` vs **`safe 6/6 (PASS)`**；梯度尺度 `12/12` | **[合成测试支持]** | 原 `eps=1e-8` 存在尺度失活缺陷；FP64 尺度安全归一化已修复 |
| **Task 4：多任务聚合（F1–F5 × 7 场景）** | `F1: 2/7 early` \| `F2: 3/7` \| `F5: 5/7` \| **`F3/F4: 7/7 early & 7/7 latest`** | **[合成测试支持；真实 LLM 未验证]** | 4 任务下必须锁定 **F4（逐历史任务独立顺序投影）**，淘汰 F1/F2/F5 |
| **Task 5：文献与创新性审查** | 核验 12 篇核心文献（含 2026 `I-GEM`, `SLICE`, `SOAR`, `Janus-LoRA`） | **[文献核验；新颖性待实证]** | 逐行 E/F 创新性不足；**无回放 + 单共享 LoRA + $GL(r)$ 协变有效权重投影**具备清晰差异化定位 |
| **Task 8：M1–M5 准入判定** | 12 项中 `8 PASS / 4 FAIL` | **[准入审计裁决]** | 原定逐行版 M1–M5 判定为 **`BLOCKED`**；升级为 `F/G_eff_W_metric + F4 + safe` 并获批后可解锁 |

### Task 6 七项核心评价回答
1. **F 是否存在参数化不变性问题？** 逐行版 `F_rowwise` **存在**（$O(r)$ 误差 `8.9%`，$GL(r)$ 误差 `228%`）；升级为 `F_eff_W_metric` 后已消除（`7/7`）。
2. **G 是否存在参数化不变性问题？** 逐行版 `G_rowwise` **存在**（$O(r)$ 误差 `5.4%`，$GL(r)$ 误差 `184%`）；升级为 `G_eff_W_metric` 后可同步消除。
3. **F 与 G 哪个更适合作为主方法？** 理论完整度上 **`G_eff_W_metric`**（兼具 $O(k)$ 与 $GL(r)$ 不变性及去噪能力）最完整，但必须与极简版 **`F_eff_W_metric`** 在真实 LLM 上直接消融，谁优用谁。
4. **G 的子空间去噪是否有独立增量价值？** 合成测试中已证实有显著去噪价值；真实 LLM 上**尚未验证**。
5. **C2 是否应作为无向投影基线？** **是**，C2 零超参、旋转不变，是检验“有向冲突 vs 无向软正交”的最佳对照。
6. **D（原 AGSO）是否只保留历史对照？** **是**。
7. **是否有比逐行 F/G 更严格、更简单的定义？** **有**：`F_eff_W_metric`（单步仅 $O(r^2 d + r^3)$，免物化 $d_{\text{out}} \times d_{\text{in}}$，精确 $GL(r)$ 协变）。

---

## 2. Phase 2.3.6 表述与测试缺陷修正清单（Task 7，不修改旧文件）

| # | Phase 2.3.6 缺陷项 | 严重等级 | 本阶段核验结果与后续处理建议 |
|---:|---|---|---|
| 1 | Task 6 默认 `tau_dir = -0.15` 与报告推荐 `0.0` 不一致 | **高** | 本阶段已全部显式传入 `tau_dir ∈ {-0.15, -0.05, 0.0, 0.05}`，禁止依赖默认参数 |
| 2 | E/F 的 SVD 稳定性得分（3/3）因结构性不依赖 $U$ 而易被夸大 | **中** | 明确声明 E/F 对 $U$ 变换为“结构性无关（vacuous invariance）”，不构成完整数值稳定性证明 |
| 3 | Phase 2.3.6 中 G 的锚点构造在 $U$ 内无法验证去噪 | **高** | Task 2 已重构含噪 $R_\Delta = R_\parallel + R_\perp$ 测试并补测 8 种比例 |
| 4 | 参考向量绝对 `eps = 1e-8` 阈值破坏尺度不变性 | **高** | Task 3 已实证 `1e-9 / 1e-12` 失活，改为 FP64 + `1e-30` 零向量守卫 + G 相对能量守卫 `1e-4` |
| 5 | C2 在 $g_{i,\parallel} = 0$ 处的可微性表述不严谨 | **低** | 修正表述：$\alpha_{\text{C2}}(\rho_i) = \rho_i$ 在 $g_{i,\parallel} \ne 0$ 处 $C^\infty$，在 $g_{i,\parallel} = 0$ 处连续但 $\rho_i$ 不可微（梯度本身为 0 故次梯度有界） |
| 6 | C3 Sigmoid 在有限温度 $T > 0$ 下无法精确退化为 `0` 或 `1` | **低** | 修正表述：$\tau_c \to \pm\infty$ 或 $T \to 0^+$ 才趋近硬开关，有限 $T$ 下输出严格在 $(0, 1)$ 开区间内 |
| 7 | Q4/Q5 理论排序与 Q7 资源排序标准未显式对齐 | **中** | 统一明确：研究价值优先看“数学良定 + 方向语义 + 创新性”，执行顺序优先测 `F_eff_W_metric` 与 `G_eff_W_metric` 并列消融 |
| 8 | Task 8 单次 GPU 微基准不能等同完整训练吞吐 | **中** | 明确标注 Task 8 仅为单次算子微基准，完整训练吞吐（含 DataLoader、优化器与同步）须在真实 LLM 中实测 |
| 9 | 未审计 LoRA $GL(r)$ 参数化对逐行 F/G 的破坏 | **极高** | Task 1 已完成全套 $GL(r)$ 审计并提出精确协变公式 `F_eff_W_metric` |
| 10 | 缺少系统文献对照（`I-GEM`, `SLICE`, `SOAR`, `PEGP`, `InfLoRA`） | **高** | Task 5 已完成 12 篇原文核验与差异化定位 |

---

## 3. 交付文件与复现说明（全部位于 `temp_review_phase2/phase237/`）

- 复现命令：推送 `temp_review_phase2/phase237/` 至 Kaggle Tesla T4（无需联网）或本地 PyTorch CUDA 运行 `python3 verify_phase237.py`。
- 新增文件清单：
  1. `PHASE_2_3_7_INDEPENDENT_AUDIT_REPORT.md`（本总报告）
  2. `LORA_REPARAMETERIZATION_INVARIANCE.md`
  3. `G_ANCHOR_DENOISING_AUDIT.md`
  4. `REFERENCE_SCALE_AND_THRESHOLD_AUDIT.md`
  5. `MULTI_TASK_ANCHOR_AGGREGATION.md`
  6. `RELATED_WORK_AND_NOVELTY_REVIEW.md`
  7. `M1_M5_READINESS_DECISION.md`
  8. `verify_phase237.py` 与 `kernel-metadata.json`
  9. `output/task1_lora_reparameterization_invariance.csv`
  10. `output/task2_g_denoising_audit.csv` 与 `output/task2_svd_precision_audit.csv`
  11. `output/task3_scale_and_threshold_audit.csv`
  12. `output/task4_multitask_aggregation_audit.csv`
  13. `output/full_execution.log`（及原始 `agso-lora-phase237-readiness-audit.log`）
