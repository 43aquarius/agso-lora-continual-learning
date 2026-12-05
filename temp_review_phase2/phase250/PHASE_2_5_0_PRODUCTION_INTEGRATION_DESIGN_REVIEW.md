# Phase 2.5.0 — 生产集成设计审查报告（Production Integration Design Review）

**项目**：AGSO-LoRA LLM Continual Learning（`43aquarius/agso-lora-continual-learning`）  
**审查类型**：**只读**代码级生产集成设计审查（零生产源码改动、零 Kaggle GPU/CPU Kernel 运行、零模型/数据集下载、`GPU runs = 0`）  
**审查分支 / 父提交**：`review/phase-2-2-temp`（Parent SHA：`d0e2e485fe50129a6e12352fb73e6a614268267c`，Phase 2.4.4）  
**受保护 `main` HEAD（本地与远端一致）**：`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`  
**审查日期**：2026-12-05  
**最终 Go/No-Go 结论**：**A. `READY_FOR_CPU_INTEGRATION_PROTOTYPE`**（仅允许进入独立 CPU 集成原型验证；**严禁**直接修改生产源码、**严禁**启动 GPU Pilot 或正式实验）

## 0. 八项核心问题直接结论

1. **M5 插入位置**：必须插入 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` **L502（`optimizer.step()`）之后、L503（`scheduler.step()`）之前**；事务快照点在 **L501（`clip_grad_norm_`）之后、L502 之前**。`src/run_kaggle_experiment.py` 仅做初始化与配置导出，**无训练循环**，不可误作插入点。
2. **单步事务边界**：包裹 L501.5–L504，覆盖全部 LoRA 参数（Qwen 112 / SmolLM2 96 模块）、全部 `AdamW` 状态（`step`, `exp_avg`, `exp_avg_sq`，含首步 `None` 态）、`scheduler.state_dict()` **及显式 `param_groups['lr']`**、以及 `finally:` 块内的 `optimizer.zero_grad(set_to_none=True)`。`FactoredAnchorBank` 在 Task 末（L510）独立提交。RNG 显式声明为非原子状态。
3. **保存、提交与回滚机制**：单步快照存于 **CPU RAM**（mid-56 为 `66.28 MB`；含非中间层全 112 为 `132.56 MB`）。可恢复单模块失败（`FAIL_RANK` / `FAIL_INFEASIBLE` / `FAIL_POSTCAST` / 模块内 `Exception`）仅逐位恢复该模块；`KeyboardInterrupt` / `SystemExit` / 循环中途异常触发全步原子回滚并**原样重抛中断**；任意回滚失败先对剩余非损坏模块做 best-effort 恢复，再由管理器**自身**锁存 `FATAL_CORRUPTED` 并在统一入口拒绝 Step N+1。
4. **AdamW 动量策略选择**：**当前没有任何策略具备“下一步随机更新零反弹”的完整数学保证。** 建议 CPU 原型默认候选采用 **`S1_KEEP_ORIGINAL`**（最简零耦合基线，全部约束由步后 M5 硬兜底），同时保留 **`S3c_PROJ_M_AB_EUCLID`**（经验低反弹对照：`43.61%` 反弹、最快 `54.73 ms/step`，但零梯度下仍有 `18.81%` 违约）与 **`S3f_JOINT_AB_PRECOND_WD`**（一阶零梯度理论严格对照：`0.0000%` 一阶含 WD 违约，但全双线性违约 `34.35%`、随机反弹 `78.28%`）作为受控对照；淘汰 `S2b / S2d / S3d / S3e`。
5. **FP32 安全裕度推荐参数与失败处理**：采用单调不动点认证求解器 **`gamma = 1.5`、`max_margin_shift_ratio = 0.05`（5% 偏移上限）、`max_margin_iters = 8`**，**`tol_rel` 严格保持不变**。超 5% 上限或不收敛一律 fail-closed 返回 `FAIL_INFEASIBLE` 并逐位回滚该模块；无论内部认证结果如何，**实际写入 `float32` 后的模型回读检查是唯一最终权威判据**。
6. **GradScaler 需求**：**推荐方案 A——保持当前 `FP32 LoRA + torch.amp.autocast('cuda', float16)`，不引入 `GradScaler`**（`train_loop4.py` 明确注释 L381 为避免 P100/T4 `GradScaler` NaN 而将 LoRA 转为 FP32）。Phase 2.4.4 仅测过 `MockStatefulGradScaler`，不能代表真实 `torch.amp.GradScaler`。
7. **T4 / Qwen2.5-1.5B 开销预算**：锚点与快照全部驻留 CPU RAM 时，常驻额外 GPU 显存 **≈ `0 MB`**（单模块临时传输 `~1.9 MB`），CPU RAM 增量 **`~397.7 MB`**（4-task 3 锚点 FP64 `265.12 MB` + 全 112 快照 `132.56 MB`；对比稠密 FP64 需 **`9,702 MB`**）。最坏全 56 模块激活时单步约 **`11.39 GFLOPs`（S1）/ `13.62 GFLOPs`（S3）**，4-task 共 150 个受约束步，估算增时 **`~0.6–1.4 min/run`**（对比历史实测 `10.82–11.39 min/run`），具体须 GPU Profile 实测。
8. **下一阶段准入**：**允许**进入独立 CPU 集成原型（`temp_review_phase2/phase251/`），**禁止**修改 `train_loop4.py` 或启动 GPU Pilot；原型中必须先修复 **TX7 断言空洞与回滚隔离**、验证 `b_reg / project_grad_agso` 与 M5 的耦合、补齐 `LlamaForCausalLM`（SmolLM2 架构）CPU 测试、以及修复 `train_loop4.py` 既有的 `NaN break` 梯度泄漏。

## 1. Git 基线与只读源码 SHA 核验

独立 worktree（基于 `review/phase-2-2-temp`）创建前后的本地与远端核验均完全一致：

| 对象 | 路径 / 引用 | SHA / 值 | 状态 |
| :--- | :--- | :--- | :---: |
| 本地 & 远端 `main` HEAD | `refs/heads/main` | `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f` | 只读未变 |
| 远端 `review/phase-2-2-temp`（父提交） | `refs/heads/review/phase-2-2-temp` | `d0e2e485fe50129a6e12352fb73e6a614268267c` | 一致 |
| Phase 2.4.3 提交（祖父提交） | `HEAD~1` | `22b7b3cc0e4e889a99dee28c5979d528ab47f347` | 一致 |
| 生产训练主文件（Blob / SHA-256） | `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` | Blob `9462f2c5aeb8509f52223ebb381a3fecaab4bab5`; SHA-256 `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87` | 只读未变 |
| 轻量入口脚本（Blob / SHA-256） | `src/run_kaggle_experiment.py` | Blob `544026b55a82498efbba8cf5a0791deebe7c3e63`; SHA-256 `b1435fdd4e0c8a6a1221f084a0134c840e3230eaf941914f20c12185339850b5` | 只读未变 |
| 锁定实验协议（Blob / SHA-256） | `experiments/h6-ablation-and-cross-model/protocol.md` | Blob `99e7decb144759f4b5fc66fc854677d27cebfea1`; SHA-256 `938f582636b3e1641718bc34e1390bb056290e7fa91057dee552c60f33b541d1` | 只读未变 |

> 注：实际生产目录为 `kaggle_kernels/loop4_ablation_cross_arch/`（`608` 行）。

### 1.1 从真实源码重新确认的关键事实与既有缺陷
核对 `train_loop4.py` 全部 608 行：
- **核心超参（L49–62, L366–384, L410, L435–436）**：`MODEL_NAME="Qwen/Qwen2.5-1.5B-Instruct"`、`TRAIN_SAMPLES=400`、`EPOCHS=2`、`BATCH_SIZE=4`、`GRAD_ACCUM=4`（每任务 `total_steps = ceil(400/16)*2 = 50` 步，`num_warmup_steps = max(2, 50//10) = 5`，其中 **Step 0 `lr=0.0`**，实际 49 个非零更新步）、`LR=2e-4`、`weight_decay=0.01`、`clip_grad_norm_(1.0)`、`LORA_R=16`、`LORA_ALPHA=32`、`lora_dropout=0.05`、`TARGET_MODULES=["q_proj","v_proj","up_proj","down_proj"]`、`bias="none"`、CUDA 下 base FP16、所有 `requires_grad` LoRA 显式 `.float()`（FP32）、`autocast('cuda', dtype=float16)`、**无 `GradScaler`**。
- **每 Task 重建优化器与调度器（L406–410, L436）**：`AdamW` 状态**不跨 Task 连续**，每个新 Task 第 1 步 `opt.state[p]` 为空字典/`None`。
- **真实训练顺序（L462–504）**：`autocast forward` → `out.loss.float()` → `b_reg`（**对全部 `lora_B`**，L470–475）→ `NaN/Inf break`（L477–480）→ `(loss / GRAD_ACCUM).backward()`（L482）→ `[每 4 步或尾 batch]` `bank.project_grad_agso`（**仅中间层 `lora_A.grad`**，L488–492）→ `clip_grad_norm_(1.0)`（L501）→ `optimizer.step()`（L502）→ `scheduler.step()`（L503）→ `optimizer.zero_grad()`（L504）。
- **模块范围不对称（重要！）**：`is_mid_layer(name, num_layers)`（L173–179）定义为 `int(L*0.30) <= idx <= int(L*0.75)`：
  - `Qwen2.5-1.5B-Instruct`（28 层）：中间层 `8..21`（14 层 × 4 = **56/112 模块**）。
  - `SmolLM2-1.7B-Instruct`（`LlamaForCausalLM`，24 层）：中间层 `7..18`（12 层 × 4 = **48/96 模块**）。
  - **关键区别**：当前 `project_grad_agso` 与 `SubspaceBank` 仅覆盖中间层（56 / 48 模块），而 **`prev_b_snapshots`（L514）与 `b_reg`（L473）覆盖全部 `lora_B`（112 / 96 模块）**，且 `prev_b_snapshots` 为**单槽覆盖式**（只留最近 1 个 Task）。
- **静态发现的 4 处既有代码缺陷/瑕疵（本阶段保持只读不改）**：
  1. **L477–480（HIGH）**：`NaN/Inf` loss 触发 `break` 退出 batch 循环时**未调用 `optimizer.zero_grad()`**，会泄漏已累积的 micro-batch 梯度至下一 epoch。
  2. **L493（LOW）**：`if method == "mid_agso_salience_topk":` 嵌套在 `L488 if method in ("mid_agso_lora", "mid_agso_long_anchor"):` 内，属**不可达死代码**。
  3. **L486（LOW）**：尾 batch 仍按 `GRAD_ACCUM=4` 缩放；常规 400 样本整除（100 micro-batch），但 `mid_agso_long_anchor` 追加 20 条样本后为 420（105 micro-batch，尾部仅 1 个 micro-batch 却除以 4）。
  4. **L1–5 & L602（LOW）**：注释与日志写“4 runs”，实际 `planned_runs`（L574–581）为 **6 runs**（`run_013..run_018`）。

## 2. Phase 2.4.4 证据机器复核与差异勘误

使用独立脚本 `reverify_phase244_metrics.py` 直接读取 `temp_review_phase2/phase244/` 全部原始 CSV、JSON 与源码，结果已固化至 `reverified_phase244_audit.json`：

### 2.1 `2,812` vs `2,810` 汇总数字差异勘误（已确认）
直接对 `fp32_margin_gamma_sweep.csv` 中 12 行正 $\gamma$（`gamma ∈ {1.05, 1.25, 1.5, 2.0, 3.0, 4.0}` × `{uncapped, capped_5pct}`）求和：
- `uncapped` 正 $\gamma$ `fp64_active`：`[239, 239, 239, 239, 239, 239]` → 合计 **`1,434`**
- `capped_5pct` 正 $\gamma$ `fp64_active`：`[231, 229, 229, 229, 229, 229]` → 合计 **`1,376`**（被 5% 上限拒绝合计 `8 + 5×10 = 58`）
- **真实精确总计**：`1,434 + 1,376 =` **`2,810`**（`2,810 / 2,810` 全部通过 `FP32_COMMIT_PASS`，`0` 次 `FAIL_POSTCAST`）。
- **差异来源**：Phase 2.4.4 正文报告手工心算多加了 `+2`（误写为 `2,812/2,812`）。本报告及全部 Phase 2.5.0 文件一律采用经原始 CSV 核实的 **`2,810 / 2,810`**。

### 2.2 其他历史一致性复核结果
- **Task C 激活总数三源完全一致**：`adamw_strategy_per_seed.csv`（70 行）、`multistep_constraint_drift_10seed.csv`（2,940 行）与 `phase244_summary.json` 合计均为 **`25,970`**（`25,970 / 25,970` 通过，`0` 次 `FAIL_POSTCAST`，`0` 次回滚）。
- **标准差口径**：`adamw_strategy_comparison_10seed.csv` 采用 `np.std`（`ddof=0` 总体标准差）；本阶段 `adamw_integration_decision_matrix.csv` 同时给出 `ddof=0`、`ddof=1` 样本标准差及 micro-pooled（`sum(hit)/sum(opp)`）反弹率，零不一致。
- **Phase 2.4.0 vs 2.4.1–2.4.4 锚点内存口径差异**：Phase 2.4.0 `cost_and_structure_estimates.json` 中的 `132.56 MB`（3 任务 FP64）基于**旧的秩 $r$（宽 16）假设**；Phase 2.4.1 已证秩 $r$ 误差高达 `62.4%`，精确端点差必须为**宽 $2r$（宽 32）**，因此 3 锚点 FP64 实际为 **`265.12 MB`**（Qwen2.5-1.5B）/ **`252.00 MB`**（SmolLM2-1.7B）；Phase 2.4.3/2.4.4 中的 `441.88 MB` 对应 **5 锚点（6-task 最坏场景）**。
- **`TX7`（`fatal_single`）测试断言空洞确认**：在 `verify_phase244.py` **L2033–2049** 中，`non_corrupted_ok` 默认 `True`，4 个 `if` 分支均**未包含** `sc_kind == "fatal_single"`，故 `non_corrupted_bit_exact=True` 为**空真（vacuous truth）**。此外 **L1153** `except FatalTransactionError: raise` 绕过了 `_restore_all_best_effort()`，导致 `TX7` 故障后 **`restored_of_24 = 0`**（模块 0 已 M5 提交、模块 1 半恢复、模块 2..23 停在 post-`opt.step()`、`scaler` 已递增、`scheduler` 未递增）。不过管理器自持有的 `FATAL_CORRUPTED` 锁存与 Step N+1 拒绝**已真实生效**。详细修复规范见 `transaction_state_machine.md` 第 4 节。
- **GradScaler Mock 边界**：Phase 2.4.4 使用的是 `MockStatefulGradScaler`，**并非** `torch.amp.GradScaler`，不得据此宣称真实 AMP `GradScaler` 回滚已验证。

## 3. FP32 安全裕度方案评估（`gamma=1.5`, `max_margin_shift_ratio=0.05`）

| 证据层级 | 具体内容 |
| :--- | :--- |
| **严格数学证明** | 对任意最终 FP64 矩阵 $A_{\text{final}}$ 与因子化 $G_s = (B_{\text{new}}^T \tilde{B}_s)\tilde{A}_s$，IEEE-754 binary32 RN 舍入误差满足 $\|\langle B_{\text{new}}(\text{fp32}(A)-A), H_s\rangle\| \le \sum_{i,j}(u_{32}\|A_{ij}\|+\tfrac{1}{2}\eta_{\text{sub}})\|(G_s)_{ij}\| =: b_s(A)$（无溢出前提）。当不动点满足 $c_s(A_{\text{final}}) \ge b_s(A_{\text{final}}) + \delta_{\text{fp64},s}$ 时，精确回读约束必然 $\ge 0 > -\text{tol\_rel}$。 |
| **有限数值支持（CPU）** | 10 种子 × 260 案例扫描（`3,380` 次评测）：原始 `gamma=0` 仅 `94/209`（`44.98%`）通过、`115` 次 `FAIL_POSTCAST`；全部正 $\gamma$ 合计 **`2,810 / 2,810`（`100%`）** 通过、上界覆盖率 `100%`（最大比值 `0.1337`）。`gamma=1.5` 一步收敛（`1.000` iter），真实 PEFT 裕度偏移 `<= 2.69e-7`；`5%` 上限拒绝 `10/10` 极端 `cond(B)=1e7`；`cond(B)=1e9` 跨谱非收敛测试真实触发 `MARGIN_FIXPOINT_NONCONVERGENT` 并 fail-closed。10 种子 Task C **`25,970 / 25,970`** 通过。 |
| **尚未验证（GPU / 1.5B）** | 真实 `8960×1536` 维度、FP16 激活反传、200+ 步长训练下的实际 $b_s(A)$ 分布、5% 上限拒绝率与精度影响均属 **`NOT_TESTED`**。 |

**结论**：`gamma = 1.5, max_margin_shift_ratio = 0.05, max_margin_iters = 8` **适合作为下一阶段 CPU 集成原型的默认候选配置**；`tol_rel` 严格保持不变；FP32 实际写入后的回读校验保持为唯一最终权威判据。

## 4. AdamW 实际更新空间策略对比与三种执行顺序设计

经原始 `adamw_strategy_per_seed.csv`（70 行）重新核验的核心数据（完整 24 列见 `adamw_integration_decision_matrix.csv`）：

| 策略 | 理论保证范围 | 零梯度 FP32 动量违约 | 零梯度 FP32 含 WD 违约 | 零梯度 FP32 全双线性违约 | 实际随机下一步反弹率（`macro ± ddof0 / ddof1`） | Micro 反弹率 | M5 均激活 / 修正比 | CPU 耗时 (`ms/step`) | T2 / T3 Loss | 决策角色 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`S1_KEEP_ORIGINAL`** | 仅依赖步后 M5 硬保证 | `99.96%` | `100.00%` | `99.98%` | `94.05% ± 1.50% / 1.58%` | `94.16%` | `476.2` / `0.1263` | 64.18 | 5.56188 / 5.55173 | **原型默认候选** |
| `S2b_RESET_A_MOM_ONLY` | 无（忽略 `B`） | `99.96%` | `99.96%` | `99.96%` | `94.17% ± 1.36% / 1.44%` | `94.28%` | `477.1` / `0.1278` | 64.22 | 5.56189 / 5.55175 | 淘汰 |
| `S2d_RESET_AB_MOM_ONLY` | 动量=0，WD 100% 违约 | `0.00%` | `100.00%` | `100.00%` | `79.85% ± 1.78% / 1.87%` | `79.94%` | `367.4` / `0.0745` | 57.19 | 5.56275 / 5.55297 | 淘汰（`||dW||` -36.4%） |
| **`S3c_PROJ_M_AB_EUCLID`** | **经验策略（非理论保证）** | **`18.81%`** | **`18.86%`** | `18.90%` | **`43.61% ± 3.92% / 4.14%`** | `43.98%` | **`231.8` / `0.0299`** | **54.73** | 5.56193 / 5.55185 | **经验对照候选** |
| `S3d_PROJ_M_AB_PRECOND` | 启发式（被 S3f 支配） | `7.64%` | `63.36%` | `52.22%` | `77.74% ± 3.20% / 3.37%` | `77.94%` | `346.3` / `0.0380` | 68.46 | 5.56191 / 5.55181 | 淘汰 |
| `S3e_JOINT_AB_PRECOND` | 仅一阶动量（被 S3f 支配） | `0.00%` | `100.00%` | `86.52%` | `78.29% ± 3.23% / 3.41%` | `78.46%` | `349.2` / `0.0379` | 67.40 | 5.56191 / 5.55181 | 淘汰 |
| **`S3f_JOINT_AB_PRECOND_WD`** | **一阶零梯度动量+WD（不含 $\Delta B\Delta A$ 与 $g_{t+1}$）** | **`0.00%`** | **`0.00%`** | **`34.35%`** | `78.28% ± 3.18% / 3.35%` | `78.45%` | `349.0` / `0.0379` | 67.82 | 5.56191 / 5.55181 | **理论对照候选** |

- **关于 `S3c` 的严格边界**：`43.61%` 的反弹率**绝不等于**已解决下一步冲突（仍有 `43.61%` 未解决反弹，且零梯度下 `18.81%` 违背真实预条件更新方向，最差单种子 `33.51%`）。其低反弹源于欧氏/$D$ 度量失配的正向过投影缓冲。
- **关于 `S3f` 的严格边界**：虽是唯一在真实存储 FP32 `exp_avg` 上达到零梯度一阶含 WD `0.0000%` 违约的策略，但不包含二阶双线性项 $\Delta B \Delta A$（违约 `34.35%`）与未观测新梯度 $g_{t+1}$（随机反弹 `78.28%`），**绝非**完整下一步安全保证。
- **三种可比较的 AdamW–M5 集成顺序**：
  1. **顺序 1（`S1`，推荐默认候选）**：`SNAPSHOT → opt.step() → M5_SOLVE → FP32_WRITE → FP32_READBACK → POSTCHECK → scheduler.step()`。不改 `opt.state`，快照仅用于回滚，实现最简、零额外状态写入风险；全部冲突由步后 M5 硬兜底。
  2. **顺序 2（`S3c`，经验对照）**：在 `POSTCHECK` 通过后追加 `project_exp_avg_euclid(m_A, m_B)`（`exp_avg_sq` 严禁修改）。不扩大 snapshot 范围（本就已快照全部 `m, v, step`），额外写入 `m_A, m_B`；若 `S3c` 写入失败则触发单模块回滚（清除部分写入并恢复 `A, B, m, v, step`）。
  3. **顺序 3（`S3f`，理论对照）**：在 `POSTCHECK` 通过后追加 `project_joint_precond_wd(m_A, m_B; D_A, D_B, wd, fp32_guard)`（`exp_avg_sq` 严禁修改）。不扩大 snapshot 范围，计算最重（`+12.3 ms/step` CPU），同样须由下一步步后 M5 做最终硬校验。
  - **共同原则**：`exp_avg_sq` 严禁线性投影（Phase 2.4.3 真实 PEFT 已证产生 `275/2048` 负值/NaN）；**任何动量策略均不可替代步后 M5 的 FP32 回读校验**。

## 5. 生产集成调用链与模块映射设计

完整 21 步调用链见 `production_training_callgraph.csv`，完整 208 行（Qwen 112 + SmolLM2 96）模块映射见 `m5_parameter_module_mapping.csv`。核心插入位置（`train_loop4.py`）：

```text
L406  Task 初始化 -> 新建 AdamW(L410) & Scheduler(L436) -> 记录 Task 起点端点 (B_start, A_start) [保留 FactoredAnchorBank]
L462  autocast('cuda', float16) Forward -> loss = out.loss.float() [+ 可选 b_reg(L470-475)]
L477  [修复] NaN/Inf break 前必须 optimizer.zero_grad(set_to_none=True)
L482  (loss / GRAD_ACCUM).backward()
L486  if step_acc % GRAD_ACCUM == 0 or last_batch:
L488      [消融开关] project_grad_agso(仅中间层 lora_A.grad)
L501      clip_grad_norm_(trainable_params, 1.0)
          ┌─────────── M5TransactionalStepManager.execute_step() ───────────┐
          │ PREPARE (检查 healthy 锁) -> SNAPSHOT (全112/96 A,B,AdamW + sched + pg_lrs) │
L502      │ optimizer.step()                                                │
[NEW]     │ if t_idx > 0 and anchor_bank non-empty:                         │
          │   for each mid_layer module (56 Qwen / 48 SmolLM2):             │
          │     M5_SOLVE (FP64, gamma=1.5, cap=5%, max_iter=8, exact zero-upd guard) │
          │     FP32_WRITEBACK -> FP32_READBACK -> POSTCHECK (unchanged tol_rel)     │
          │     [可选] ADAMW_STATE_SYNC (S1 noop / S3c / S3f)               │
          │     失败 -> SINGLE_ROLLBACK -> 失败则全步best-effort + FATAL_CORRUPTED │
L503      │ scheduler.step()  [+ 方案B时 scaler.update() 同位顺延至此]       │
L504      │ finally: optimizer.zero_grad(set_to_none=True)                  │
          └─────────────────────────────────────────────────────────────────┘
L510  Task 结束独立边界 -> 构建精确宽 2r 锚点 H_t=[B_end,B_start][A_end;-A_start] (FP64, CPU) -> 写 Task 边界 checkpoint
```

- **不触发 M5 的情形**：(1) `t_idx == 0`（无历史锚点）；(2) warmup 首步 `lr == 0.0`（精确 `np.array_equal` 零更新守卫）；(3) 非中间层模块（`layers 0..7, 22..27` on Qwen；`0..6, 19..23` on SmolLM2）；(4) 预检已满足 `c_before_norm >= -tol_rel`。
- **跨架构维度动态发现**：严禁硬编码层数或 `v_proj` 维度；须在 `run_experiment()` L386 运行时通过 `model.named_parameters()` 自动配对 `(lora_A, lora_B)` 并记录真实 `shape` 与 `rank`（当前离线状态下未下载权重，SmolLM2 `v_proj` 维度标记 `runtime_config=NOT_AVAILABLE`）。

## 6. AMP 与 GradScaler 方案比较

| 方案 | 具体做法 | 优点 | 风险与限制 | 推荐状态 |
| :--- | :--- | :--- | :--- | :---: |
| **A（当前推荐）** | 保持 `train_loop4.py` 现有路径：`base_model` FP16 + `autocast('cuda', float16)` + LoRA 显式 FP32 + **无 `GradScaler`** | 100% 忠实锁定协议与 18-run 历史基线（`results_loop4.json` 全部 `nan_detected=False`）；避免 `skipped-step` 与 `unscale` 事务复杂性 | 极端小梯度在 FP16 激活反传阶段存在潜在下溢风险（需 GPU Pilot 核查 `.grad.dtype` 与零梯度比） | **RECOMMENDED** |
| **B（未来可选）** | 启用真实 `torch.amp.GradScaler('cuda')`，将 `scale / unscale_ / step / update` 纳入事务（`update()` 置于 M5 循环后） | 缓解 FP16 激活下溢 | 改变现有数值路径；若 `scaler.step()` 因 Inf 跳过更新，M5 必须检测跳过步；**Phase 2.4.4 仅用 Mock，真实 scaler 未验证** | 暂不启用（启用前须补 CUDA `GradScaler` 专项验证） |

## 7. Kaggle T4 16GB 运行成本与内存预算（标注估算口径）

> **口径标签**：`[EXACT]` = 数学/代码精确计算；`[ARCH_EST]` = 基于架构维度推算（未下载权重，须运行时 `model.config` 复核）；`[GPU_PROFILE]` = 必须真实 T4 实测，严禁虚构。

| 指标 | `Qwen2.5-1.5B` (`L=28, mid=56/112, d_kv=256`) | `SmolLM2-1.7B` (`L=24, mid=48/96, MHA d_kv=2048`) | 敏感性：`SmolLM2` 若 `GQA d_kv=512` | 口径 |
| :--- | :---: | :---: | :---: | :---: |
| 全部 LoRA 可训练参数量 (`r=16`) | `11,583,488` | `11,010,048` | `10,420,224` | `[ARCH_EST]` |
| M5 中间层参数量 (`r=16`) | `5,791,744` | `5,505,024` | `5,210,112` | `[ARCH_EST]` |
| FP32 参数快照（mid / all） | `22.09` / `44.19 MB` | `21.00` / `42.00 MB` | `19.88` / `39.75 MB` | `[EXACT]` |
| FP32 AdamW `m+v` 快照（mid / all） | `44.19` / `88.38 MB` | `42.00` / `84.00 MB` | `39.75` / `79.50 MB` | `[EXACT]` |
| 单步总快照（`p+m+v`，mid / all） | **`66.28` / `132.56 MB`** | `63.00` / `126.00 MB` | `59.62` / `119.25 MB` | `[EXACT]` |
| 精确宽 `2r=32` 锚点 FP64（3 锚点 / 5 锚点） | **`265.12` / `441.88 MB`** | `252.00` / `420.00 MB` | `238.50` / `397.50 MB` | `[EXACT]` |
| 对比：稠密 FP64 锚点（3 锚点 / 5 锚点） | `9,702.00` / `16,170.00 MB` | `11,520.00` / `19,200.00 MB` | `10,656.00` / `17,760.00 MB` | `[EXACT]` |
| 额外常驻 GPU VRAM（锚点与快照放 CPU RAM） | **~`0 MB`**（单模块临时 `< 2 MB`） | **~`0 MB`** | **~`0 MB`** | `[ARCH_EST]` |
| 额外 CPU RAM（4-task 3 锚点 + all 快照） | **`397.68 MB`**（Kaggle CPU RAM 13–30 GB） | `378.00 MB` | `357.75 MB` | `[EXACT]` |
| 单步最坏 MFLOPs（$k=3$ 全激活：S1 / S3）* | `11,393.5` / `13,617.5` | `10,842.1` / `12,956.1` | `10,247.6` / `12,248.3` | `[ARCH_EST]` |
| 单步最坏 MFLOPs（$k=5$ 全激活：S1 / S3） | `17,330.3` / `21,037.0` | `16,484.8` / `20,008.0` | `15,588.3` / `18,922.7` | `[ARCH_EST]` |
| 历史 T4 4-task 实测总耗时基线 | `10.82–11.39 min/run` (`results_loop4.json`) | `7.82–7.93 min/run` | — | `[EXACT]` |
| 150 受约束步预计增时（CPU/T4 FP64）† | 粗估 `~0.6–1.4 min/run` | 粗估 `~0.5–1.3 min/run` | — | `[GPU_PROFILE]` |

*\*优化提示：`|G_s| = |B^T H_s| = |V_r diag(s_r) Z_s|` 可直接复用 `Z_s`，将 `bnd` 开销从 `1,121 MFLOPs` 降至 `~18 MFLOPs`；且 `S3c` 因激活率减半可进一步降低实际步均 FLOPs。*  
*†Tesla T4 FP64 峰值仅 ~`0.25 TFLOPS`（FP32 的 1/32），故推荐在 **CPU FP64（OpenBLAS/MKL）** 上执行因子化 M5，既节省 `~400 MB` VRAM 又避免 T4 FP64 瓶颈；22 MB PCIe 3.0 往返理论仅 ~`3.6 ms/step`。真实耗时与 CUDA 缓存峰值必须由 GPU Profile 实测确认。*

## 8. 风险闭环、五级门槛区分与最终设计决策表

完整 16 项验证缺口矩阵（含 `PASS` / `CONDITIONAL` / `NOT_TESTED` 状态与三级阻断标志）见 `integration_validation_gap_matrix.csv`。其中 **`PASS`: 4 项**、**`CONDITIONAL`: 5 项**、**`NOT_TESTED`: 7 项**（无一将 `CONDITIONAL` 或 `NOT_TESTED` 夸大为 `PASS`）。

### 8.1 五级门槛严格区分
1. **生产集成设计审查（Phase 2.5.0）**：**本次已完成**。
2. **独立 CPU 集成原型（建议 Phase 2.5.1，`temp_review_phase2/phase251/`）**：**本次推荐准入**（不改 `train_loop4.py`，`GPU runs = 0`）。
3. **GPU Pilot 设计审查**：**尚未满足**（须先完成 CPU 原型并修复 TX7、验证 `b_reg/agso` 交互与 `LlamaForCausalLM`）。
4. **真实模型 GPU Pilot 执行**：**未获授权**。
5. **正式实验（F0–F6 / M1–M5 / 36-run）与生产代码合并**：**未获授权**。

### 8.2 最终设计决策表

| 设计项目 | 推荐方案 | 备选方案 | 依据 | 尚存风险 | 决策状态 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **M5 触发范围** | 仅 `is_mid_layer(n, num_layers)` 中间层（Qwen `8..21` 56 模块；SmolLM2 `7..18` 48 模块），动态读取 `model.config` | 全部 112 / 96 模块 | 与 `train_loop4.py` AGSO 范围一致，兼顾可塑性与抗遗忘 | 与全层 `b_reg`（112/96）范围不对称，需原型消融 | `PROPOSED_FOR_PROTOTYPE` |
| **FP32 margin `gamma`** | `gamma = 1.5`（单调不动点，`max_iter = 8`） | `gamma = 1.25` 或 `2.0` | `2,810/2,810` 正 $\gamma$ 全通过、1 步收敛、真实 PEFT 偏移 `<= 2.69e-7`、`tol_rel` 未放宽 | 真实 1.5B 维度下 `b_s(A)` 分布 `NOT_TESTED` | `PROPOSED_FOR_PROTOTYPE` |
| **5% 偏移上限** | `max_margin_shift_ratio = 0.05`，超限返回 `FAIL_INFEASIBLE` | `0.02` 或 `0.10` | 精确拦截 `10/10` 极端 `cond(B)=1e7` 过度推进，避免破坏任务学习 | 早期 `B≈0` 时 5% 上限触发率需 GPU 实测 | `PROPOSED_FOR_PROTOTYPE` |
| **AdamW 动量策略** | 默认 **`S1_KEEP_ORIGINAL`**；并行保留 **`S3c`**（经验）与 **`S3f`**（一阶理论）对照；淘汰 `S2b/S2d/S3d/S3e` | 直接选 `S3c` 或 `S3f` | 无策略能保证随机下一步零反弹；`S1` 零耦合最稳健，`S3c/S3f` 需真实 `b_reg` 与 1.5B 任务指标裁决 | `S1` 反弹率 `94.05%` 可能推高激活耗时 | `OPEN_BENCHMARK_3WAY` |
| **优化器更新顺序** | `clip_grad_norm_` → `SNAPSHOT` → `opt.step()` → `M5` → `FP32_READBACK` → `[可选动量同步]` | `pre-AdamW` 梯度投影 | `pre-AdamW` 无法约束 AdamW 非线性缩放、解耦 WD 与 `dB@A` | 与既有 `project_grad_agso` 叠加关系未测 | `LOCKED_DESIGN` |
| **Scheduler 更新顺序** | 置于 M5 循环成功完成之后（L503）；全步中止时恢复 `state_dict` **+ `pg_lrs`** | 全部 56 模块自然回滚时跳过 `scheduler.step()` | 单模块回滚时其余 111 模块已提交；`LambdaLR` 不自动回写 `lr` | 56/56 全自然回滚时 scheduler 推进策略待评审确认 | `LOCKED_DESIGN` |
| **GradScaler** | **方案 A：不引入 `GradScaler`**（维持 FP32 LoRA + FP16 autocast） | 方案 B：真实 `torch.amp.GradScaler` 纳入事务 | 忠实 `train_loop4.py` L381–384 现有基线（0 NaN）；Mock 不代表真实 scaler | FP16 激活反传下溢风险待 GPU Pilot 核查 | `LOCKED_FOR_PHASE251` |
| **Transaction snapshot** | L501 后全量 112/96 模块 `B, A, opt.state` + `sched + pg_lrs` 快照至 **CPU RAM**（`132.56 MB`） | 仅 mid-56 快照（`66.28 MB`） | 支持 `TX4–TX6`（`KeyboardInterrupt/SystemExit`）全步 100% 一致回滚，0 额外 VRAM | CPU 拷贝延迟须 GPU Profile 实测 | `PROPOSED_FOR_PROTOTYPE` |
| **Rollback 失败策略** | **TX7 修复版**：先对其余非损坏模块+`sched`+`scaler` 做 best-effort 恢复，再由管理器锁存 `FATAL_CORRUPTED` 并拒绝 Step N+1 | 立即抛错不恢复其他模块（旧 TX7） | 隔离损坏范围至 `corrupted_module_ids`，杜绝静默带病训练 | 须在 Phase 2.5.1 补全 23 模块逐位断言 | `FIX_REQUIRED_IN_PROTOTYPE` |
| **Checkpoint 恢复点** | 新增 **Task 边界轻量 checkpoint**（LoRA + 宽 `2r` 锚点，约 `133–310 MB` 原子覆盖写） | 沿用现状（重跑整个 4-task run） | `train_loop4.py` 当前无权重 checkpoint；Task 边界与每 Task 重建 `AdamW` 天然对齐 | 需验证重载后跨 Task 指标一致性 | `PROPOSED_FOR_PROTOTYPE` |
| **T4 内存方案** | FP64 宽 `2r` 锚点 + FP32 快照驻留 **CPU RAM**（`~398 MB`），CPU BLAS 做 FP64 因子化 M5 | GPU VRAM 存锚点 + T4 FP64 求解 | 省 ~400 MB VRAM 且规避 T4 FP64 1/32 吞吐瓶颈；比稠密省 `36.6×` | PCIe D2H/H2D 同步开销需 GPU Profile | `PROPOSED_FOR_PROTOTYPE` |

## 9. 最终 Go/No-Go 结论

**选定结论：A. `READY_FOR_CPU_INTEGRATION_PROTOTYPE`**

**逐项理由**：
- **为何不是 B（`READY_FOR_GPU_PILOT_DESIGN_REVIEW`）**：尚缺 (1) 修复后的 `TX7` 断言与单模块致命回滚隔离验证；(2) 既有 `b_reg`（`lam_b=0.05`）+ `project_grad_agso` 与 M5 的耦合实测；(3) `LlamaForCausalLM`（SmolLM2 架构）CPU PEFT 测试；(4) `train_loop4.py` `NaN break` 梯度清理与 420 样本尾 batch 集成测试。
- **为何是 A 而非 C（`HOLD_FOR_ADDITIONAL_EVIDENCE`）**：所有核心数学与数值基础（宽 $2r$ 精确因子化、单调不动点 FP32 认证、`2,810/2,810` + `25,970/25,970` 零 `FAIL_POSTCAST`、AdamW 更新空间 7 策略复核、`BaseException` 管理器架构、逐行调用链、208 模块映射、T4 内存预算）均已齐备，上述 4 项缺口均为**代码级集成验证项**，最适合在**独立的 CPU 集成原型（Phase 2.5.1，`temp_review_phase2/phase251/`）**中一次性闭环验证，同时继续严格冻结 `train_loop4.py` 与 `main` 且保持 `GPU runs = 0`。

**强制暂停**：Phase 2.5.0 交付物已全部提交至 `review/phase-2-2-temp` 并清理临时 worktree，主仓库维持干净 `main`，**立即停止等待独立审核**。
