# Phase 2.4.2 独立审计报告：真实 PEFT M5 功能验收、单模块回滚隔离与失败诊断

**阶段**：Phase 2.4.2（Real PEFT M5 Functional Acceptance, Rollback Isolation & Failure Diagnostics）  
**基准分支 / 父提交**：`review/phase-2-2-temp`（Parent SHA：`4983cdcde3ab677dd429b529c21969a1d87096ea`）  
**执行环境**：Kaggle CPU 内核 `merivirrat/agso-lora-phase242-peft-accept`（`enable_gpu: false`，`GPU runs = 0`）  
**核查日期**：2026-12-04  
**最终验收结论**：**`READY_FOR_PRODUCTION_INTEGRATION_DESIGN_REVIEW`**（门禁 A–H 全部独立通过；按规定停止，等待独立审核，未进入生产代码集成，未启动 GPU）

---

## 1. 执行环境与真实 PEFT 配置核查

全部验收在 Kaggle CPU 容器中一次性运行完成（耗时 `2.12s`，`cuda_available = false`，未下载任何外部模型权重）：

- **运行时版本**：Python `3.13.18` / NumPy `2.1.3` / SciPy `1.16.3` / PyTorch `2.11.0+cpu` / Transformers `5.20.2` / PEFT `0.21.2`
- **真实模型与 PEFT 装配**：本地随机初始化 6 层 `Qwen2ForCausalLM`（`hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, vocab_size=256`）+ `peft.get_peft_model` + 生产级 `LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "v_proj", "up_proj", "down_proj"], bias="none", task_type="CAUSAL_LM")`
- **优化与训练配置**：FP32 LoRA 参数（24 个 LoRA 模块，其中中间层 `layers.1..4` 共 16 个受 M5 管控，非中间层 `layers.0` 与 `layers.5` 共 8 个不受管控）、`AdamW(lr=2e-4, weight_decay=0.01)`、`GRAD_ACCUM=4`、`clip_grad_norm_(1.0)`、`get_cosine_schedule_with_warmup(num_warmup_steps=1)`

---

## 2. Phase 2.4.1 全员 `FAIL_POSTCHECK` 根因修复说明

在 Phase 2.4.1 中，Task 2 的第 1 步（`opt_step=1`）全部 16 个中间层模块均触发 `FAIL_POSTCHECK`。Phase 2.4.2 诊断并精确修复了该问题，**未放宽任何数学容差**：

1. **根因定位**：`get_cosine_schedule_with_warmup(..., num_warmup_steps=1)` 在 `opt_step=1` 时的初始学习率为 `lr = 0.0`，导致 `optimizer.step()` 后 `B_new == B_old` 且 `A_new == A_old`（零更新，$\Delta W = 0$）。在 Phase 2.4.1 的实现中，未对精确零更新做前置判别，直接将 $[B_{\text{new}}, B_{\text{old}}]$ 送入 QR 分解计算 $\|\Delta W\|_F$，由于浮点舍入噪声（约 `1e-16`）除以近零范数导致 `kappa_cancel = 1e16`，触发相对误差护栏 `kappa_cancel * eps > 1e-6` 而误判为 `FAIL_POSTCHECK`。
2. **修复机制**：在 `factored_m5_solve_with_diag()` 入口增加严格逐位零更新判别 `if np.array_equal(B_new, B_old) and np.array_equal(A_new, A_old):`（直接返回 `PASS_FEASIBLE`、`code_branch="ZERO_UPDATE_NOOP"`、`activated=False`），并在 Task 1（6 步）、Task 2（4 步正常 + 第 5 步单模块故障注入 + 第 6 步 Step N+1 恢复）、Task 3（3 步联合双锚点）中覆盖 `lr > 0` 的多步后预热训练，确保真实非零 $\Delta W$ 下 M5 正常触发与提交。

---

## 3. 正常 PEFT 功能性验收与 Warmup 逐拍审计

完整结果见 `output/step_warmup_and_functional_audit.csv`。报告严格区分 `optimizer.step()` 调用次数与实际产生非零参数更新（`nonzero_update_mods > 0`）的步数：

| Task 阶段 | `opt_step` | `sched_step` | `lr_used` | `mean_A_norm` | `mean_B_norm` | `mean_dW_norm` | 非零更新模块数 | `m5_pass` | `m5_activated` | `m5_rollbacks` | `max_dense_vs_factored_diff` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Task1 | 1 | 1 | `0.000000e+00` | 2.32720 | 0.00000 | `0.000e+00` | 0 | 16 | 0 | 0 | N/A |
| Task1 | 2 | 2 | `2.000000e-04` | 2.32720 | 0.00468 | `2.925e-03` | 16 | 16 | 0 | 0 | N/A |
| Task1 | 3 | 3 | `1.809017e-04` | 2.32729 | 0.00770 | `2.179e-03` | 16 | 16 | 0 | 0 | N/A |
| Task1 | 4 | 4 | `1.309017e-04` | 2.32736 | 0.00946 | `1.384e-03` | 16 | 16 | 0 | 0 | N/A |
| Task1 | 5 | 5 | `6.909830e-05` | 2.32739 | 0.01022 | `6.592e-04` | 16 | 16 | 0 | 0 | N/A |
| Task1 | 6 | 6 | `1.909830e-05` | 2.32739 | 0.01040 | `1.685e-04` | 16 | 16 | 0 | 0 | N/A |
| Task2_Normal | 1 | 1 | `0.000000e+00` | 2.32739 | 0.01040 | `0.000e+00` | 0 | 16 | 0 | 0 | `0.00e+00` |
| Task2_Normal | 2 | 2 | `2.000000e-04` | 2.34407 | 0.01142 | `2.912e-03` | 16 | 16 | 6 | 0 | `6.77e-16` |
| Task2_Normal | 3 | 3 | `1.900969e-04` | 2.36106 | 0.01300 | `2.316e-03` | 16 | 16 | 7 | 0 | `2.04e-16` |
| Task2_Normal | 4 | 4 | `1.623490e-04` | 2.37363 | 0.01440 | `1.742e-03` | 16 | 16 | 9 | 0 | `2.07e-16` |
| Task3_Joint2Anchors | 1 | 1 | `0.000000e+00` | 2.38459 | 0.01588 | `0.000e+00` | 0 | 16 | 0 | 0 | `0.00e+00` |
| Task3_Joint2Anchors | 2 | 2 | `2.000000e-04` | 2.42181 | 0.01641 | `2.991e-03` | 16 | 16 | 15 | 0 | `1.60e-15` |
| Task3_Joint2Anchors | 3 | 3 | `1.809017e-04` | 2.44769 | 0.01736 | `2.253e-03` | 16 | 16 | 15 | 0 | `2.70e-16` |

- **有效更新区分**：Task 1 共调用 `opt.step()` 6 次，其中 5 次为有效非零更新（Step 1 因 warmup `lr=0` 为 0 更新）；Task 2 正常段共调用 4 次，其中 **3 次为有效非零更新**（共 `48` 模块-步次），`mean_dW_norm` 处于 `1.742e-03 ~ 2.912e-03`，**48/48 全部正常通过并提交**，**22/48 触发了真实有效的 M5 投影修正**（Step 2: 6 个，Step 3: 7 个，Step 4: 9 个），**0 次回滚**。
- **Dense vs. Factored 等价性**：Task 2 正常段最大逐元素差异为 **`6.77e-16`**，Task 3 联合双锚点段最大逐元素差异为 **`1.60e-15`**，均达到双精度机器极限。

---

## 4. 严格单模块选择性回滚与全部 24 模块清单

在 Task 2 的第 5 步（`opt_step=5`），仅对单个中间层模块 `base_model.model.model.layers.1.mlp.up_proj` 注入不可行历史约束（零投影但违背约束），严格执行断言 `len(rolled_back_ids) == 1`。完整 24 模块状态见 `output/single_module_rollback_manifest_24mods.csv`：

| 模块 ID | 层分组 | M5 状态 | 执行动作 | M5 修正激活 | 参数逐位一致 | AdamW 状态逐位一致 | 步后 `adamw_step` |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `layers.1.mlp.down_proj` | `mid_layer` | `PASS_FEASIBLE` | `COMMITTED` | False | True | True | 5 |
| **`layers.1.mlp.up_proj`** | **`mid_layer`** | **`FAIL_INFEASIBLE`** | **`ROLLED_BACK`** | **False** | **True** | **True** | **4** |
| `layers.1.self_attn.q_proj` | `mid_layer` | `PASS_FEASIBLE` | `COMMITTED` | False | True | True | 5 |
| `layers.1.self_attn.v_proj` | `mid_layer` | `PASS_FEASIBLE` | `COMMITTED` | False | True | True | 5 |
| `layers.2.mlp.down_proj` | `mid_layer` | `PASS_FEASIBLE` | `COMMITTED` | True | True | True | 5 |
| `layers.2.mlp.up_proj` | `mid_layer` | `PASS_FEASIBLE` | `COMMITTED` | True | True | True | 5 |
| `layers.2.self_attn.q_proj` | `mid_layer` | `PASS_FEASIBLE` | `COMMITTED` | True | True | True | 5 |
| `layers.2.self_attn.v_proj` | `mid_layer` | `PASS_FEASIBLE` | `COMMITTED` | True | True | True | 5 |
| `layers.3.mlp.down_proj` | `mid_layer` | `PASS_FEASIBLE` | `COMMITTED` | True | True | True | 5 |
| `layers.3.mlp.up_proj` | `mid_layer` | `PASS_FEASIBLE` | `COMMITTED` | False | True | True | 5 |
| `layers.3.self_attn.q_proj` | `mid_layer` | `PASS_FEASIBLE` | `COMMITTED` | False | True | True | 5 |
| `layers.3.self_attn.v_proj` | `mid_layer` | `PASS_FEASIBLE` | `COMMITTED` | False | True | True | 5 |
| `layers.4.mlp.down_proj` | `mid_layer` | `PASS_FEASIBLE` | `COMMITTED` | False | True | True | 5 |
| `layers.4.mlp.up_proj` | `mid_layer` | `PASS_FEASIBLE` | `COMMITTED` | True | True | True | 5 |
| `layers.4.self_attn.q_proj` | `mid_layer` | `PASS_FEASIBLE` | `COMMITTED` | True | True | True | 5 |
| `layers.4.self_attn.v_proj` | `mid_layer` | `PASS_FEASIBLE` | `COMMITTED` | True | True | True | 5 |
| `layers.0.{down,up,q,v}_proj` (4个) | `non_mid_layer` | `NOT_MANAGED` | `COMMITTED_NON_MID` | False | True | True | 5 |
| `layers.5.{down,up,q,v}_proj` (4个) | `non_mid_layer` | `NOT_MANAGED` | `COMMITTED_NON_MID` | False | True | True | 5 |

- **严格隔离验证**：`rolled_back_ids = ["base_model.model.model.layers.1.mlp.up_proj"]`（`count == 1`）；该故障模块的 A/B 参数与全部 AdamW 状态（`step=4`, `exp_avg`, `exp_avg_sq`）与事务前快照逐位一致；其余 **15 个中间层模块全部正常提交**（其中 7 个激活 M5 修正，参数与优化器状态与预期逐位一致，`adamw_step=5`）；全部 **8 个非中间层模块未被回滚逻辑误触**（`adamw_step=5`，逐位一致）；全部 `.grad` 已清理。
- **Step N+1 恢复**：第 6 步（`opt_step=6`）正常执行，故障模块从 `step=4` 正常推进并成功通过 M5 提交，无残留状态污染。

---

## 5. 模块级诊断分类审计（`per_module_diagnostics.json`）

`output/per_module_diagnostics.json` 共记录 17 条完整结构化诊断（Task 2 Step 3 全部 16 个中间层模块 + Task 2 Step 5 故障注入模块），每条均包含 `sigma_max`、16 维完整 `singular_values`、`rank_rtol`（`1e-12`）、`eff_rank`、`cond_B`、`norm_W_old`、`norm_W_new`、`norm_dW_candidate`、`c_before`、`c_after`、`kappa_cancel`、`tol_rel`、`code_branch` 与五分类 `final_status`（`PASS_FEASIBLE` / `FAIL_NUMERICAL` / `FAIL_RANK` / `FAIL_INFEASIBLE` / `FAIL_POSTCHECK`）：

- **正常步（16 条）**：全部 16 个模块均为满秩 `eff_rank = 16`，条件数 `cond_B` 介于 `2.82 ~ 12.97`，`kappa_cancel` 介于 `6.19 ~ 7.12`，`tol_rel` 介于 `4.37e-12 ~ 9.04e-12`。其中 9 个进入 `PRECHECK_ALREADY_FEASIBLE`（`c_before > 0`），7 个进入 `M5_CORRECTED_PASS`（`c_before` 介于 `-2.34e-06 ~ -1.12e-07`，修正后 `|c_after| <= 1.36e-20`，远满足精度约束）。
- **注入故障模块（1 条）**：`layers.1.mlp.up_proj` 满秩 `eff_rank = 16`、`cond_B = 2.93`，明确落入 `final_status = "FAIL_INFEASIBLE"`、`code_branch = "ZERO_PROJECTION_UNREPRESENTABLE"`（`c_before = -1.55e-06`，`tol_rel = 2.01e-11`），精确区分于 `FAIL_RANK` 与 `FAIL_POSTCHECK`，未将失败笼统归因于 $B$ 矩阵低秩。

---

## 6. 三任务连续多锚点持久性验证

模拟 Task 1 → Task 2 → Task 3 连续学习流程，每个新任务重新初始化 `AdamW` 优化器与学习率调度器：

1. **完整有效权重变化表示**：Task 1 结束构建精确宽 $2r$（最大宽度 `<= 32`）历史锚点 $H_1 = \Delta W^{(1)}$；Task 2 结束构建第二个历史锚点 $H_2 = \Delta W^{(2)} = [B_2, B_1][A_2; -A_1]$（宽度 32，验证 `t3_anchor_max_err = 1.29e-16`，未把单一 $B$ 快照或 $A$ 子空间误作历史权重变化）。
2. **优化器重置持久性**：Task 3 重建全新 `AdamW` 后，$H_1, H_2$ 完整保留且同时参与约束。
3. **双锚点联合求解与等价性**：Task 3 在 `lr > 0` 的 2 个有效步（Steps 2–3）中，**32/32 模块-步次全部通过**，其中 **30/32 触发联合双锚点 M5 修正**，Factored M5 与 Dense Reference 最大差异为 **`1.60e-15`**。

---

## 7. 独立验收门禁逐项判定（A–H）

| 门禁 | 验收项 | 独立判定 | 量化证据 |
| :---: | :--- | :---: | :--- |
| **A** | Factored M5 数学等价性 | **PASS** | Task 2 最大差异 `6.77e-16`；Task 3 双锚点最大差异 `1.60e-15` |
| **B** | 正常 PEFT 功能性 | **PASS** | Task 2 有效非零更新 3 步，`48/48` 正常提交，`22/48` 有效激活 M5 修正，0 回滚 |
| **C** | 单模块选择性回滚 | **PASS** | 严格断言 `len(rolled_back_ids) == 1`；15 个中间层模块正常提交，8 个非中间层未受误改 |
| **D** | 优化器状态与参数逐位回滚 | **PASS** | 全部 24 模块 `param_bit_exact=True`、`opt_state_bit_exact=True`；故障模块 `adamw_step` 精确回退至 4 |
| **E** | Step N+1 恢复执行 | **PASS** | Task 2 Step 6 正常执行并恢复更新与 M5 提交 |
| **F** | 多任务（3-Task）历史锚点持久性 | **PASS** | 精确 $2r$ 宽度（误差 `1.29e-16`），新任务重建 `AdamW` 不丢锚点，Task 3 `32/32` PASS（`30/32` 激活修正） |
| **G** | 失败原因诊断 | **PASS** | 完整记录 17 条结构化诊断，精确区分五类状态与代码分支，未放宽容差 |
| **H** | 保护边界合规性 | **PASS** | `main` HEAD 维持 `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`；`train_loop4.py` Blob SHA `9462f2c5aeb8509f52223ebb381a3fecaab4bab5` / SHA-256 `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87` 未变；仅新增 `temp_review_phase2/phase242/`；`GPU runs = 0` |

**总评结论**：由于门禁 A–H 全部独立满足，本阶段标记为 **`READY_FOR_PRODUCTION_INTEGRATION_DESIGN_REVIEW`**。

---

## 8. 交付文件清单与强制暂停声明

所有新增文件严格位于 `temp_review_phase2/phase242/`：
- `verify_phase242.py`（完整独立可复现验证脚本）
- `kernel-metadata.json`（Kaggle CPU 内核配置）
- `output/step_warmup_and_functional_audit.csv`（Warmup 与功能性逐拍审计表）
- `output/single_module_rollback_manifest_24mods.csv`（24 模块提交/回滚清单）
- `output/per_module_diagnostics.json`（模块级诊断 JSON）
- `output/phase242_summary.json`（阶段门禁汇总 JSON）
- `output/agso-lora-phase242-peft-accept.log`（Kaggle CPU 完整执行日志）
- `PHASE_2_4_2_REAL_PEFT_ACCEPTANCE_REPORT.md`（本独立审计报告）

**强制暂停**：已按要求提交至 `review/phase-2-2-temp` 并切回 `main`，**立即停止**，不进入生产代码集成，不启动任何 GPU 或正式实验，等待独立审核。
