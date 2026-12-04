# Phase 2.3.5 执行报告：AGSO 基向量表示不变性与门控数学有效性审计

- **阶段**：Phase 2.3.5（AGSO Basis Representation Invariance & Gating Mathematical Validity Audit）
- **目标分支**：`review/phase-2-2-temp`（基于父提交 `e62d48ce17c89d9f2695854e28955ae808aef44f`）
- **保护边界核验**：执行前核对 `main` 为 `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`、`review/phase-2-2-temp` 为 `e62d48ce17c89d9f2695854e28955ae808aef44f`、工作区干净。`main`、`train_loop4.py`、论文、历史结果、正式实验登记表及 Phase 2.3.1–2.3.4 全部文件均**零修改、零覆盖**；正式 Phase 2.3 的 36 组 GPU 实验运行次数仍为 **0**；未修改正式阈值 `tau = -0.15`，未伪造冲突梯度。
- **Kaggle 审计内核**：[`merivirrat/agso-lora-phase235-invariance-audit`](https://www.kaggle.com/code/merivirrat/agso-lora-phase235-invariance-audit)（v1 完成于 `2026-12-04 03:08 UTC`，总耗时 `48.02 s`）
- **运行环境与依赖版本**（动态采集）：`Tesla T4 (14911.7 MB)` | `Python 3.13.16` | `PyTorch 2.11.0+cu130` | `CUDA 13.0` | `cuDNN 92700` | `NumPy 2.1.3` | `scipy-openblas 0.3.27`
- **随机种子**：Task 1 (`10000..10099`) | Task 2 (`20000..20099`) | Task 3 (`30000..30404`) | Task 4 (`torch/numpy/dataset = 42`) | Task 5 (`np.random.default_rng(55555)`)。

---

## 1. 研究问题与数学定义

**核心研究问题**：当前 AGSO 的梯度冲突判断是否依赖 SVD/QR 输出的任意基向量表示（符号与正交旋转），而非仅依赖历史子空间 $\mathcal{S} = \operatorname{col}(U_{\text{hist}})$ 本身？

- **当前生产实现 / 论文公式（Eq. 1–4）**：
  - 历史基更新：$U, \Sigma, V^\top = \operatorname{SVD}([U_{\text{hist}}, A_t^\top])$，截取能量 $\ge 95\%$ 的前 $k$ 列 $U_{\text{hist}} \in \mathbb{R}^{d \times k}$。
  - `strict` 投影：$\tilde{G}_{\text{strict}} = G - G P$，其中 $P = U_{\text{hist}} U_{\text{hist}}^\top$。
  - `agso` 逐列有符号门控：$c_{i,j} = -\frac{(G U_{\text{hist}})_{i,j}}{\max(\|g_i\|_2, 10^{-8})}$，$M_{i,j}(\tau) = \mathbb{I}[c_{i,j} < \tau]$，$\tilde{G}_{\text{AGSO}} = G - ((G U_{\text{hist}}) \odot M(\tau)) U_{\text{hist}}^\top$。
- **数学关键矛盾**：线性子空间 $\mathcal{S}$ 的正交基仅定义到任意正交变换 $U \mapsto U Q$（含符号翻转特例 $U \mapsto U D$，$D = \operatorname{diag}(\pm 1)$）。`strict` 投影仅依赖 $P = U U^\top = (UQ)(UQ)^\top$，天然具备基不变性；而 `agso` 的 $c_{i,j}$ 直接对单个奇异向量 $u_j$ 取有符号内积，将 $u_j \to -u_j$ 会直接反转 $c_{i,j} \to -c_{i,j}$。

---

## 2. Task 1：基向量符号不变性测试（100 组 × 4 阈值 = 400 行）

原始数据：`temp_review_phase2/phase235/output/sign_invariance_results.csv`（覆盖 $d \in \{32, 64, 256, 1536\}$、$k \in \{4, 8, 16, 32\}$、梯度尺度 $\{10^{-3}, 1, 10^2\}$ 及各向同性/子空间对齐梯度，比较 $U_1=U, U_2=-U, U_3=UD$，容差 `1e-5`）。

| `tau` | 样本数 | `strict` 符号不变 | `agso` 符号不变 | `agso` 掩码翻转均值 (`-U` / `UD`) | `agso` 梯度最大相对差 (`-U` / `UD`) |
|---:|---:|---:|---:|---:|---:|
| `0.0` | 100 | **100/100** | **0/100** | `1.0000` / `0.4872` | `1.0000` / `0.8139` |
| `-0.10` | 100 | **100/100** | **0/100** | `0.4960` / `0.2387` | `0.9806` / `0.7940` |
| **`-0.15`** | 100 | **100/100** | **4/100** | `0.3571` / `0.1696` | **`0.9328`** / **`0.7592`** |
| `-0.20` | 100 | **100/100** | **19/100** | `0.2597` / `0.1229` | `0.8625` / `0.6999` |

- **解释与论文含义核对**：
  1. `strict` 模式 `400/400` 严格符号不变；
  2. `agso` 仅 `23/400` 不变（且均发生在 $|c_{i,j}| < |\tau|$ 零门控样本上）。当任意一列 $u_j$ 翻号时，$c_{i,j}$ 与 $-c_{i,j}$ 互换，论文中所谓“破坏性冲突（$c_{i,j} < \tau$）”与“建设性对齐（$c_{i,j} > |\tau|$）”会直接颠倒。因为 SVD 奇异向量与 LoRA 分解 $BA = (-B)(-A)$ 均无内禀正负号，这种符号依赖**与论文声称的语义冲突判别含义存在根本矛盾**。

---

## 3. Task 2：正交基旋转不变性测试（100 组 × 4 阈值 = 400 行）

原始数据：`temp_review_phase2/phase235/output/rotation_invariance_results.csv`（构造 $U_2 = U Q$，$Q^\top Q = I$，覆盖 $k \in \{4,8,16,32\}$、条件数 $\{1, 10, 10^3, 10^5\}$、三种梯度分布 `normal / heavy_tail_t3 / subspace_aligned`）。

| `tau` | 样本数 | `strict` 旋转不变 | `agso` 旋转不变 | `agso` 门控率最大绝对差 | `agso` 梯度最大相对差 |
|---:|---:|---:|---:|---:|---:|
| `0.0` | 100 | **100/100** | **0/100** | `0.1406` | `0.7879` |
| `-0.10` | 100 | **100/100** | **33/100** | `0.1719` | `0.7848` |
| **`-0.15`** | 100 | **100/100** | **44/100** | `0.1250` | **`0.7705`** |
| `-0.20` | 100 | **100/100** | **61/100** | `0.1094` | `0.7519` |

- **性质区分**：
  - **天然旋转不变**：子空间投影 $P = U U^\top$、投影梯度 $G_\parallel = G P$、投影能量 $\|g_i P\|_2$、`strict` 模式（`400/400` PASS）。
  - **基坐标相关（非旋转不变）**：逐列投影系数 $g_i u_j$、逐列余弦 $c_{i,j}$、逐列掩码 $M_{i,j}(\tau)$（`agso` 在 `tau=-0.15` 下 `56/100` 失败，最大梯度相对差 `0.7705`）。
  - 当前算法并无理论理由保留对任意正交旋转 $Q$ 的依赖；若强行保留，论文不得再将其表述为“子空间级冲突门控”，而必须明确声明其依赖具体 SVD 坐标轴及其符号约定。

---

## 4. Task 3：四种候选算法比较（25 组 × 4 候选 = 100 行，`tau = -0.15`）

原始数据：`temp_review_phase2/phase235/output/candidate_algorithm_comparison.csv`（覆盖 5 类工况：`well_cond`, `ill_cond_1e3`, `near_degenerate (Δσ=1e-6)`, `large_d_8960`, `near_degen_8960`）。

### 4.1 候选方案数学定义
- **Candidate A（确定性符号规范化）**：FP64 SVD 后将每列绝对值最大分量固定为正，再执行原 `agso`。
- **Candidate B（确定性基构造）**：先按列 L2 范数对输入矩阵 $M$ 降序排列，再执行 FP64 SVD + 确定性符号规范化 + 正对角 $R$ 的 FP64 QR，再执行原 `agso`。
- **Candidate C（子空间整体几何门控 — 新算法变体，非原 AGSO 等价实现）**：对梯度每行 $g_i$ 计算整体子空间投影 $g_{i,\parallel} = (g_i U) U^\top = g_i P$ 与子空间对齐能量比 $\rho_i = \frac{\|g_{i,\parallel}\|_2}{\max(\|g_i\|_2, 10^{-8})} \in [0, 1]$；当 $\rho_i > |\tau|$ 时整行投影去除：$\tilde{g}_i = g_i - \mathbb{I}[\rho_i > |\tau|]\, g_{i,\parallel}$。
- **Candidate D（原算法对照组）**：原始 FP32 SVD + 有符号 `agso`。

### 4.2 实测对比汇总（均基于相同输入、梯度与种子）

| 候选方案 | 正交性 (`<=1e-5`, `max`) | 符号不变 (`M→-M`) | 列排列不变 (`M→MP`) | 旋转测试 (`max_rel`) | 相对 D 梯度最大差 | 平均门控率 | 均值耗时 (ms) | 峰值 `alloc` (MB) |
|---|---|---|---|---|---:|---:|---:|---:|
| **A (`A_sign_canon`)** | **25/25** (`4.31e-7`) | **25/25** (`0.0`) | **25/25** (`1.88e-8`) | **0/25** (`0.5576`) | `0.5717` | `0.2095` | `13.15` | `45.65` |
| **B (`B_det_basis`)** | **25/25** (`4.31e-7`) | **25/25** (`0.0`) | **25/25** (`0.0`) | **25/25**\* (`2.01e-8`) | `0.5717` | `0.2095` | `20.67` | `47.30` |
| **C (`C_geom_subspace`)** | **25/25** (`4.31e-7`) | **25/25** (`0.0`) | **25/25** (`2.96e-8`) | **25/25** (`1.40e-7`) | `0.5790` | `1.0000` | `8.41` | `45.11` |
| **D (`D_orig_agso`)** | **13/25** (`1.39e-5`) | **0/25** (`0.6976`) | **0/25** (`0.5178`) | **0/25** (`0.5607`) | `0.0000` | `0.2008` | `1.52` | `33.58` |

> **\*对 Candidate B 局限的如实说明**：B 的 `rot=25/25` 测试的是输入矩阵右乘 $M \mapsto M Q$（由于 $(MQ)(MQ)^\top = M M^\top$，左奇异空间与奇异向量本就不变），**并非**对直接旋转基 $U \mapsto U Q$ 的数学不变性；数值确定性不等同于数学不变性。此外，当存在精确或扰动下交叉的重复奇异值时，SVD 内部特征子空间仍可发生旋转，且 A/B 均未赋予基向量符号任何物理语义。
> **对 Candidate C 的如实说明**：C 是唯一真正同时满足正交性、符号不变性、列排列不变性与子空间基旋转不变性的方案，但因为 $\rho_i \ge 0$ 不再区分“正/负对齐”，其在子空间对齐梯度下门控率达 `1.0000`（原 D 为 `0.2008`），**已构成新的对称能量门控算法变体，不能称为原 AGSO 的等价实现**。

---

## 5. Task 4：真实 LLM 自然冲突门控深度分析（无梯度篡改，`tau = -0.15`）

原始数据：`temp_review_phase2/phase235/output/real_llm_gate_distribution.json`（与 Phase 2.3.4 完全一致的代理设置：`Qwen2.5-1.5B-Instruct`，`seed=42`，128 样本 / 8 步，`T1 Finance → T2 ARC`，中层 8–21 共 56 个模块）。

- **自动判定**：**`FAIL_NOT_TRIGGERED`**（T2 全部 `114,688` 个 `update_cos` 值中，**`count(< -0.15) = 0`，`frac = 0.0%`**）。
- **全局 `update_cos` 分布**：`mean = +0.000207`，`std = 0.028428`，`p50 = +0.000218`，`p05 = -0.045948`，`p01 = -0.070917`，`p0.1 = -0.104321`，`min = -0.128309`，`max = +0.127829`（高度左右对称，`|-0.1283| ≈ |+0.1278|`）。
- **逐层差异（Layer 8–21）**：极值集中在较深中层（`layer_16: min=-0.1283, max=+0.1278`；`layer_17: min=-0.1230, std=0.0315`；`layer_20: std=0.0333, p01=-0.0934`），浅中层分布更窄（`layer_8: min=-0.0957, std=0.0245`；`layer_9: min=-0.0864, std=0.0245`）。全部 14 层均无一例 `< -0.15`。
- **逐训练步差异（Step 1–8）**：随着 T2 Loss 从 `11.03` 降至 `0.69`，梯度范数均值从 `0.5599` 降至 `0.0304`，投影系数范数从 `0.0646` 降至 `0.0032`，但归一化后的 `coeff/grad` 比值稳定在 `0.1053 ~ 0.1280`，`min_cos` 始终在 `-0.1164 ~ -0.1283` 之间。
- **`strict` vs `agso` 梯度差异**：因 `agso(tau=-0.15)` 全程 `0` 触发（实质为恒等无投影），`strict` 与 `agso` 的相对梯度差异达 **`10.37% ~ 13.26%`**（各层均值 `0.0954 ~ 0.1326`）。
- **实际生效阈值位置**：若要达到 1% 门控率需 `tau ≈ -0.0709`，0.1% 门控率需 `tau ≈ -0.1043`，即使取全集最小值也仅达 `-0.1283`；正式阈值 `-0.15` 落在了分布支撑集之外。

---

## 6. Task 5：独立 NumPy FP64 参考实现对照（110 常规 + 4 边界）

原始数据：`temp_review_phase2/phase235/output/numpy_reference_comparison.json`。

- **总体判定**：**PASS**（`110/110` 常规测试全通过，`4/4` 边界测试全通过，零掩码不一致）。
- **分类结果**：`standard` / `sign_flip` / `rotation` / `near_degenerate (Δσ=1e-6)` / `ill_conditioned (cond=1e6)` 每类 22 组均 `22/22 PASS`；投影矩阵最大 Frobenius 差 `<= 1.12e-07`，Candidate A 梯度最大相对差 `<= 1.03e-07`，Candidate C 梯度最大相对差 `<= 1.33e-07`，掩码失配均为 `0`。
- **边界测试**：`zero_grad` 与 `tiny_grad_1e12` 均有限且最大绝对差 `0.0`；`nan_grad` 与 `inf_grad` 在 PyTorch 与 NumPy 中一致传播非有限值（未静默清零或崩溃）。

---

## 7. 对论文算法定义的影响与七大决策问题回答

1. **当前 AGSO 是否具有明确且合理的数学定义？** 代码定义明确，但论文宣称的“历史子空间方向冲突门控”在数学上**不良定（ill-posed）**——子空间正交基无内禀符号，SVD 输出符号任意。
2. **是否依赖任意基向量符号？** **是**（Task 1：`agso` 在 `tau=-0.15` 仅 `4/100` 不变，最大梯度相对差 `0.9328`）。
3. **是否依赖同一子空间的任意正交基旋转？** **是**（Task 2：`agso` 在 `tau=-0.15` 仅 `44/100` 不变，最大梯度相对差 `0.7705`）。
4. **是否符合原始设计意图？** **不符合**。`c_{i,j}` 的正负号不区分“建设性 vs 破坏性”，只反映 SVD 实现的任意符号约定。
5. **是否存在既稳定又符合原意图的修复方案？** **不存在同时满足两者的等价修复**：A/B 只能固定数值复现性而不能赋予基符号语义或实现基旋转不变性；C 满足全部几何不变性但已改变门控语义。
6. **改变门控定义是否构成新算法变体？** **是**。Candidate C（子空间整体能量门控）是新变体，需重新命名、重新推导并在论文中诚实区分。
7. **是否建议进入下一阶段（F0–F6 / 生产验证）？** **不建议直接进入 `F0`–`F6`。** 必须先由独立审核在算法定义层面拍板：(a) 明确采用良定的几何门控新变体还是重新界定原算法；(b) 正视真实 LLM 上 `tau=-0.15` 在 `114,688` 个样本中 `0` 次触发（实质退化为无投影）的事实，避免在核心机制处于“数学不良定 + 实际零触发”状态下消耗 36 组正式 GPU 预算。

---

## 8. 交付文件与复现说明（全部位于 `temp_review_phase2/phase235/`）

- 复现命令：将 `temp_review_phase2/phase235/` 推送至 Kaggle Tesla T4（或具备 PyTorch CUDA 的环境执行 `python3 verify_phase235.py`）。
- 交付清单：
  1. `temp_review_phase2/phase235/PHASE_2_3_5_EXECUTION_REPORT.md`
  2. `temp_review_phase2/phase235/verify_phase235.py`
  3. `temp_review_phase2/phase235/kernel-metadata.json`
  4. `temp_review_phase2/phase235/output/sign_invariance_results.csv`
  5. `temp_review_phase2/phase235/output/rotation_invariance_results.csv`
  6. `temp_review_phase2/phase235/output/candidate_algorithm_comparison.csv`
  7. `temp_review_phase2/phase235/output/real_llm_gate_distribution.json`
  8. `temp_review_phase2/phase235/output/numpy_reference_comparison.json`
  9. `temp_review_phase2/phase235/output/full_execution.log`（及原始 `agso-lora-phase235-invariance-audit.log`）
