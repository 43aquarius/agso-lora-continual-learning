# Phase 2.3.6 最小可证伪验证方案（`MINIMAL_VALIDATION_PLAN.md`）

> **目的**：设计在进入大规模 36 组正式 GPU 实验前，能以**最低 GPU 预算**最大程度排除错误研究方向的最小可证伪实验（Minimal Falsifiable Experiments），严格区分本阶段已完成的数学/性能验证与下一阶段待执行的真实 LLM 消融预实验。

---

## 1. 本阶段已执行的最小数学与性能验证（Task 6 & Task 8，已完成）

脚本：`temp_review_phase2/phase236/verify_phase236.py`（Kaggle Tesla T4 实测完成，耗时 `6.86 s`）。

### 1.1 Part A：15 项可证伪正确性套件（`output/task6_falsifiable_correctness.csv`）
在完全相同输入（$d=128, k=16, r=16$，种子 `23601`，严格测试真 $U \mapsto U Q$ 而非 $M \mapsto M Q$）下覆盖 15 项测试（4 项表示不变性 + 3 项奇异值/病态稳定性 + 8 项语义与边界）：
- **通过情况**：`E_hist_grad_ref` **15/15** | `F_hist_delta_ref` **15/15** | `G_subspace_anchor` **14/15**（仅 `cond=1e5` FP32 SVD 漂移 `8.02e-5`，换 FP64 SVD 即 15/15）| `C1/C2/C3` **13/15**（全部在 Case 10 建设性同向梯度上误删 100% 失败）| `A_sign_canon` **10/15**（旋转、重复/近简并 SV、同向误删全失败）| `D_orig_agso` **8/15**（符号、旋转、重复/近简并 SV、同向误删全失败）。

### 1.2 Part B：公平独立单次 GPU 性能基准（`output/task8_isolated_gpu_benchmark.csv`）
与正确性测试完全分离；覆盖 $d \in \{1536, 4096, 8960\}$、$k \in \{8, 16, 32, 64\}$、$r \in \{8, 16\}$、`FP32` 与 `FP16-in/FP32-acc`（共 384 组，每组 5 次预热 + `cuda.synchronize` + 30 次重复，区分 `peak_allocated` 与 `peak_reserved`）：
- 在最大实测形状（$d=8960, k=32, r=16$，FP32）下，全部 8 个候选的单次调用中位数延迟均在 **`0.181 ms ~ 0.397 ms`**，峰值 `allocated` 均在 **`11.96 ~ 13.05 MB`**（`reserved = 26.0 MB`），表明计算延迟与显存均**不是**候选算法之间的瓶颈。

---

## 2. 下一阶段（Phase 2.4 候补）最小真实 LLM 证伪实验设计（尚未执行）

**目标**：在不消耗 36 组正式预算的前提下，用 **5 组单种子全 4 任务快速对照（约 50–55 GPU 分钟，Tesla T4）** 一次性证伪三个核心假设：

| Run | 候选方法 | 精确配置（固定 `Qwen2.5-1.5B-Instruct`, 4 任务 `Finance→ARC→GSM8K→AGNews`, `seed=42`, `λ_B=0.05`） | 要证伪的核心假设 |
|---:|---|---|---|
| **M1** | `b_anchor_only`（无 $A$ 投影基线） | 仅保留 $B$-anchor（`λ_B=0.05`），不对 $A$ 做任何投影 | **零假设**：如果原 `mid_agso_lora(tau=-0.15)` 实际几乎零触发，其全部收益是否仅来自 `b_anchor_only`？ |
| **M2** | `strict_mid_lora`（无门控全正交基线） | 中层 FP64 SVD + `strict` 投影 $G - GP$ | **正交困境假设**：严格全投影是否确实压制 `GSM8K`/`ARC` 的 FWT 与 OP？ |
| **M3** | **Candidate F**（$\Delta A_{\text{old}}$ 有向更新参考，`τ_dir = 0.0`） | 中层逐行 $\Delta A_{t-1}$ 有向投影，零超参钝角阈值 $\tau_{\text{dir}} = 0.0$ | **有向冲突假设 #1**：真实 LLM 上 $\kappa_i^{(F)} < 0$ 是否稳定触发（目标非零门控率），且相对 M1/M2 改善 OP 与 BWT？ |
| **M4** | **Candidate G**（FP64 子空间 + $\Delta A_{\text{old}}$ 锚点，`τ_dir = 0.0`） | 中层 FP64 SVD 历史子空间 $P$ + $r_{i,\parallel} = \Delta A_{t-1} P$，$\tau_{\text{dir}} = 0.0$ | **有向冲突假设 #2**：增加子空间去噪 $P$ 相对纯 Candidate F（M3）是否带来额外 BWT/OP 增益，还是冗余？ |
| **M5** | **Candidate C2**（连续软几何能量投影） | 中层 FP64 SVD + 无参软投影 $g_i' = g_i - \rho_i g_i P$ | **无符号软投影假设**：无需方向信息的连续软正交投影能否媲美或超越有向冲突检测（M3/M4）？ |

### 2.1 强制记录的诊断与证伪判据（防止假阳性）
每次运行必须记录并自动检验：
1. **门控真实生效**：`avg_gate_ratio`、`R_removed`（去除梯度能量占比）与 `‖G_pre - G_post‖_F / ‖G_pre‖_F`；若某方法的 `R_removed < 0.1%`，自动标记为“实质退化为 M1 (`b_anchor_only`)”，**直接证伪**。
2. **相对基线的最小增益门槛**：候选方法（M3/M4/M5）必须在 4 任务 `OP`、`BWT` 或 `CCS` 上同时展示出相对于 M1（无投影）与 M2（全投影）的可解释帕累托权衡；若均不如 M1，则直接停止投入，转入重新审视问题设定。
3. **跨任务门控分布**：完整记录 T2/T3/T4 每层的 $\kappa_i$（M3/M4）与 $\rho_i$（M5）分布，验证在 $\tau_{\text{dir}} = 0.0$ 下是否天然稳定触发且无需手工调参。
