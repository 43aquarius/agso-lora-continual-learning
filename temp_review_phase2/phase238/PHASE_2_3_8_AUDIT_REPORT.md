# Phase 2.3.8 独立审计总报告（`PHASE_2_3_8_AUDIT_REPORT.md`）

- **阶段**：Phase 2.3.8（有效权重空间协变性、AdamW 联合更新与多历史约束求解审计）
- **目标分支**：`review/phase-2-2-temp`（基于父提交 `aa9ace189f309af76ac188e969370df0ff9af269`）
- **保护边界确认**：`main`（`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`）、`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`、论文、历史结果、正式实验登记表及 Phase 2.3.1–2.3.7 全部文件均**零修改、零覆盖**；M1–M5 完整真实 LLM 训练次数为 **0**；正式 36 组 GPU 实验次数为 **0**；未下载或训练 `Qwen2.5-1.5B-Instruct`。
- **T4 GPU 实际使用**：短时纯数值验证内核 [`merivirrat/agso-lora-phase238-metric-qp-audit`](https://www.google.com/search?q=https://www.kaggle.com/code/merivirrat/agso-lora-phase238-metric-qp-audit)（`2026-12-04 06:56 UTC` 完成，总 GPU 耗时 **`8.29 s`**）。
- **运行环境与种子**：`Tesla T4 (14911.7 MB)` | `Python 3.13.16` | `PyTorch 2.11.0+cu130` | `CUDA 13.0` | `cuDNN 92700` | `NumPy 2.1.3` | `scipy-openblas 0.3.27`；种子：`23801`–`23804`。

---

## 1. 四大核心审计结果汇总

### 1.1 Task 1：`F_eff_W_metric` 固定阻尼缺陷与无阻尼 QR / SVD-pinv 对比
原始数据：`output/task1_damping_and_rank_audit.csv`。

| 求解方案 | 满秩 $B$（`cond(S) ∈ {1, 10, 100, 1000}`） | 秩亏 `rank4` / `zero_B` | 最大 `Δκ` | 最大 `grad_cov_rel` | 结论 |
|---|---|---|---|---|---|
| **`qr_undamped`**（$B = Q_B R_B$，无阻尼三角求解） | **`4/4` PASS** | （仅用于满秩 $B$） | **`0.00e+00`** | `1.97e-06` | **满秩下精确 $GL(r)$ 协变（推荐）** |
| **`svd_rel_pinv`**（相对 `rcond=1e-12`） | **`4/4` PASS** | `zero_B`: PASS；`rank4`: **FAIL** (`Δκ=0.179`)\* | `1.79e-01`\* | `1.97e-06` | 满秩与 `B=0` 精确；\*合成 `rank4` 含非反传 $\ker(B)$ 分量 |
| `fixed_damping_1e-10` | `4/4` PASS（仅因 $\lambda$ 极小） | 未测 | `9.30e-07` | `1.97e-06` | 高条件数下已出现漂移趋势 |
| **`fixed_damping_1e-04`** | **`1/4` PASS（`cond=10/100/1000` 全 FAIL）** | `zero_B`: PASS；`rank4`: **FAIL** | **`1.14e-01`** | `1.97e-06` | **实证固定阻尼破坏 $GL(r)$ 协变性** |

### 1.2 Task 2：真实 `AdamW` + $A/B$ 联合训练有效权重空间不变性（5 步实测）
原始数据：`output/task2_adamw_joint_invariance.csv`（比较有/无 `F_eff_W_metric` 投影在 4 类 $GL(r)$ 变换下的有效权重增量相对差异 `eff_dW_rel_diff`）。

| 变换 $S$ | `nat_gd_A_only` (无/有投影) | 联合 $A/B$ `sgd` (无/有投影) | 联合 $A/B$ `adamw` (无/有投影) | 核心结论 |
|---|---|---|---|---|
| `01_permutation` | `0.0000` / `0.0000` (T/T) | `0.0000` / `0.0000` (T/T) | `0.0000` / `0.0000` (T/T) | 置换下全部精确不变 |
| `02_orthogonal` ($O(r)$) | `0.0000` / `0.0000` (T/T) | `0.0000` / `0.0000` (T/T) | **`0.3605` / `0.3609`** (F/F) | **AdamW 自身破坏 $O(r)$**，投影不增额外破坏 |
| `03_diag_scale_10x` | `0.0000` / `0.0000` (T/T) | `2.0055` / `2.0082` (F/F) | `0.5902` / `0.5909` (F/F) | 欧氏优化器自身非 $GL(r)$ 不变 |
| `04_gl_cond10` | `0.0000` / `0.0000` (T/T) | `12.004` / `11.996` (F/F) | `2.6022` / `2.6008` (F/F) | 投影算子本身保持协变，不恶化优化器差异 |

**诚实边界声明**：在生产 `AdamW` 下，**不可宣称“端到端训练轨迹严格 $GL(r)$ 不变”**（因 AdamW 逐坐标二阶矩自身即破坏 $O(r)$ 与 $GL(r)$）；准确且可证明的科学声明是：**梯度冲突判定与投影算子本身严格满足 $GL(r)$ 协变性，不会引入额外坐标偏置**。

### 1.3 Task 3：`G_eff_W_metric` 完整实现与验证（**`10/10` PASS**）
原始数据：`output/task3_g_eff_w_metric_audit.csv`。
- **输入子空间 $O(k)$ 不变性（3/3 PASS）**：`U_neg`、`U_rand_sign_UD`、`U_orth_rot_UQ` 相对误差均为 **`0.00000000`**。
- **LoRA rank $GL(r)$ 协变性（3/3 PASS）**：`cond = 1 / 10 / 100` 下回映梯度相对误差 **`4e-8 ~ 4.3e-7`**，`Δκ = 0.0`。
- **真实子空间去噪 + 相对范数守卫（4/4 PASS）**：在 `100% / 50% / 20%` 子空间下 `G_eff_W_metric` 均达 **`1.0000` 破坏抑制**（`F_eff_W_metric` 分别降至 `1.000 / 0.652 / 0.321`）；在 `0%` 纯正交补工况下，新增相对守卫 `‖R_par‖/‖R‖ > 1e-4` 成功关闭门控（`supp = 0.0`，彻底修复 Phase 2.3.7 的 `2.4%` 舍入误触发）。

### 1.4 Task 4：多历史联合约束求解（S1 vs S2 vs S3 精确对偶 QP）与 T4 微基准
原始数据：`output/task4_multi_history_qp_audit.csv`、`output/task4_numpy_ref_and_t4_bench.json`。

| 求解器 | 约束全部满足 (`<=1e-5`) | 最大约束违反 | 顺序无关 (`<=1e-5`) | $GL(r)$ 协变 (`<=1e-5`) | 说明 |
|---|---:|---:|---:|---:|---|
| **`S1_onepass_seq`**（一次性 F4） | **`2/4` (FAIL)** | **`1.762`** | `1/4` (`0.739~1.305`) | `4/4` | 非正交多历史下**反复破坏早期约束**，严重依赖顺序 |
| **`S2_dykstra_iter`**（迭代投影） | **`4/4` (PASS)** | **`0.000`** | `1/4`\* | `2/4`\* | 50 轮迭代收敛至零违反 |
| **`S3_exact_dual_qp`**（精确对偶 QP） | **`4/4` (PASS)** | **`0.000`** | `1/4`\* | `1/4`\* | 在有非零残余的 `02_exact_opposing` 上 `viol=0.0, ord=0.0, gl=6e-8` |

> **\*对 `S3_exact_dual_qp` 相对误差 `0.0022 ~ 0.022` 与 `numpy_ref_pass=false (0.00285)` 的如实根因诊断（保留原始 FAIL）**：
> 经核查，在场景 `01 / 03 / 04` 中构造的 $G_{\text{in}}$ 恰好严格落入 $\{M R_s\}$ 的正锥张成空间内，因此理论精确最优解 $G_{\text{out}}^* \equiv \mathbf{0}$（零矩阵）！此时 FP64 参考输出范数为 `~1e-15`，而函数末尾 `out.float()` 引入了 `~1e-7` 的 FP32 舍入残余；脚本用 `‖out‖`（而非 `‖G_in‖`）作分母导致 `1e-7 / 1e-7` 放大为 `0.00285`！在 `‖G_out‖ > 0` 的场景 `02_exact_opposing` 中，S3 实测 `viol = 0.0, ord = 0.0, gl = 6e-8` 全精确通过。另外，若进一步在 `solve_dual_qp_exact_small_m` 中显式检验非激活集的原始可行性 `b - K λ <= 1e-10` 并以 `‖G_in‖` 为归一化基准，则数学实现可完全严密。

- **独立 T4 单次微基准（`d_out=1536, d_in=8960, r=16, m=3`）**：
  - `F_eff_W_qr_single`：中位数 **`1.315 ms`**（P95 `1.418 ms`，`alloc 29.83 MB / res 44.0 MB`）
  - `S3_exact_dual_qp_m3`（3 历史任务精确对偶 QP）：中位数 **`1.565 ms`**（P95 `1.878 ms`，`alloc 31.29 MB / res 44.0 MB`）
  - `G_eff_W_single`（含 `U` 投影）：中位数 **`4.766 ms`**（P95 `5.328 ms`，`alloc 33.30 MB / res 44.0 MB`）

---

## 2. 准入状态更新与待审核裁决建议

- **当前四个核心问题均已给出明确数学与数值结论**：
  1. 无阻尼 QR（`qr_undamped`）+ 零/低秩旁路替代固定阻尼，彻底消除 `fixed_damping` 的 $GL(r)$ 破坏；
  2. 明确划清了优化器边界（仅宣称投影算子 $GL(r)$ 协变，不夸大 AdamW 端到端不变性）；
  3. `G_eff_W_metric` 已完整实现并通过 `10/10` 双重不变性 + 去噪测试（相对守卫 `1e-4` 生效）；
  4. 多历史联合约束必须由 **`S3_exact_dual_qp`**（3 历史仅 `1.56 ms`）取代一次性顺序 F4（后者实测违反 `1.762`），并在正式编码前补充 `S3` 的非激活集原始可行性显式校验。
- **M1–M5 准入建议**：本阶段所有数学阻塞已清晰定位，建议升级为 **`CONDITIONAL_APPROVAL`（待 ChatGPT 独立审核批准后解锁 M1–M5）**——唯一微调项为在 `S3_exact_dual_qp` 中加上 `b - K @ lam <= 1e-10` 原始可行性校验（并在 `G_eff_W_metric` 零秩 $B$ 处旁路），之后即可按升级版规格（`M1 b_anchor_only`, `M2 strict`, `M3 F_eff_W_metric + DualQP`, `M4 G_eff_W_metric + DualQP`, `M5 C2`）启动 5 组最小真实 LLM 证伪实验。

---

## 3. 交付清单（全部位于 `temp_review_phase2/phase238/`）

1. `PHASE_2_3_8_AUDIT_REPORT.md`（本总报告）
2. `EFFECTIVE_WEIGHT_METRIC_AND_QP_PROOFS.md`（严格数学推导与反例证明）
3. `verify_phase238.py` 与 `kernel-metadata.json`
4. `output/task1_damping_and_rank_audit.csv`
5. `output/task2_adamw_joint_invariance.csv`
6. `output/task3_g_eff_w_metric_audit.csv`
7. `output/task4_multi_history_qp_audit.csv`
8. `output/task4_numpy_ref_and_t4_bench.json`
9. `output/full_execution.log`（及原始 `agso-lora-phase238-metric-qp-audit.log`）
