# Phase 2.5.5-R1 最终报告：真实大模型 M5 受控冲突激活、Checkpoint 与显存清理定向补测

**总体判定状态：`PARTIAL_REAL_MODEL_REMEDIATION`**

- **`Qwen/Qwen2.5-1.5B-Instruct`（`@ 989aa7980e4cf806f80c7fef2b1adb7bc71aa306`）**：**`FAIL_MEMORY_CLEANUP`**
- **`HuggingFaceTB/SmolLM2-1.7B-Instruct`（`@ 31b70e2e869a7173562077fd711b654946d38674`）**：**`PASS_PHASE_2_5_5_R1_TARGETED_REMEDIATION`**

> **授权边界声明**：本阶段为 Phase 2.5.5 Version 2 的独立定向补测，所有原始输出均原样保留（`kaggle_outputs_sha256.txt` **52/52 OK**），未修改任何阈值、未修改核心算法、未改写历史 `phase255/` 的 `FAIL_REAL_MODEL_COMPATIBILITY` 结论。**即使通过 R1 仍不代表 M1–M5 正式实验获得授权，且本次总体判定为 `PARTIAL_REAL_MODEL_REMEDIATION`（Qwen2.5 P5 清理差值 `17.875 MiB > 8.0 MiB`）。**

## 1. 仓库基线、保护边界与历史报告勘误

- **仓库与分支**：`43aquarius/agso-lora-continual-learning` | 工作分支 `review/phase-2-2-temp`（起始提交 `8082c3c658bc114544c8c8e6c131ee67770ec3f3`，Parent `19897f90590d5f96dff14a219743b9980a8fe849`）
- **受保护 `main` HEAD**：`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`（未修改、未合并）
- **受保护生产脚本**：`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`（Blob SHA `9462f2c5aeb8509f52223ebb381a3fecaab4bab5`、SHA-256 `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87`，未修改）
- **历史阶段目录**：`phase251_r2_1`、`phase252`、`phase253`、`phase253_r1`、`phase254`、`phase254_r1`、`phase255` 共 7 个历史目录 100% 未修改（`evidence/history_protection_verification.json`）。
- **独立勘误**：历史 Phase 2.5.5 报告中的参数解释与 P5 计分错误已在同目录独立文件 `PHASE_2_5_5_ERRATUM.md` 中完整纠正，未改动原报告。
- **被测源码完整性**：`temp_review_phase2/phase253_r1/cpu_prototype/` 共 7 个 `.py` 文件原文内嵌并在导入前逐文件校验 SHA-256 **7/7 匹配**（`kaggle_outputs/cpu_prototype_sha256_verification.json`）。

## 2. Kaggle 运行环境、M5 运行时参数核验与 GPU 配额审计

- **账号与内核**：`merivirrat` | `merivirrat/agso-lora-phase-2-5-5-r1-targeted-remediation`（Version 1，终态 `COMPLETE`，`failureMessage: null`，`is_private=true`，`machine_shape=NvidiaTeslaT4`，`CUDA_VISIBLE_DEVICES=0` 强制单卡顺序运行，无第二账号、无并行 Notebook）
- **网络与依赖合规**：仅用于拉取上述两个固定 40 位 SHA 的官方权重（排除 `onnx/` 与 `runs/`），**零训练数据集下载、零 `pip` 安装/升级/卸载**，**实际模型权重未提交至 GitHub**。
- **GPU 配额实测消耗（`evidence/kaggle_quota_audit.json`）**：
  - 脚本执行窗口：`2026-12-07T20:07:57.725289Z` 至 `2026-12-07T20:12:48.744653Z`，挂钟 **`291.017s`**（Qwen2.5 `126.015s`、SmolLM2 `136.597s`，均远低于单模型 15 分钟 / 合计 30 分钟上限）。
  - Kaggle GPU 计费：由上次累计 `394.417s` 增至 `705.738s`，本次实际计费 **`311.321s`**（约 `5.19` 分钟）；剩余配额 `20,894.262s / 21,600s`（`timeReserved=0s`，刷新时间 `2026-12-12T00:00:00.000Z`）。
- **M5 运行时真实默认参数核验（`kaggle_outputs/m5_default_params_audit.json`）**：
  - `m5_math.DEFAULT_MARGIN_GAMMA = 1.5`、`m5_math.DEFAULT_MAX_MARGIN_ITERS = 8`、`m5_math.DEFAULT_MAX_MARGIN_SHIFT_RATIO = 0.05`
  - `M5TransactionalStepManager.margin_gamma = 1.5`、`max_margin_iters = 8`、`max_margin_shift_ratio = 0.05`
  - `defaults_match_phase253_r1_exact = true`，`defaults_overridden_anywhere = false`。

## 3. 两模型分阶段定向补测结果总表

| 阶段 | 执行表面 | Qwen/Qwen2.5-1.5B-Instruct | HuggingFaceTB/SmolLM2-1.7B-Instruct | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `PRE_00` / `PRE_01` | `CPU_REAL` / `REAL_CUDA` | **PASS** (`7/7` + `1/1`) | **PASS** (`7/7` + `1/1`) | 7 个原型文件 SHA-256 匹配；单卡 Tesla T4 + M5 默认参数一致 |
| **P0** 权重资格 | `CPU_REAL` | **PASS** (`1/1`, `2.8861 GiB`, `21.663s`) | **PASS** (`1/1`, `3.191 GiB`, `21.210s`) | 固定 40 位 SHA，`model.safetensors` 官方 LFS SHA-256 100% 匹配 |
| **P1** Scheme A | `REAL_CUDA` | **PASS** (`1/1`, `112` 模块 / `56` middle) | **PASS** (`1/1`, `96` 模块 / `48` middle) | Base 全 FP16、LoRA 全 FP32、`r=16`、目标模块存在 |
| **P3-A** 自然训练对照 | `REAL_CUDA` | **`CONTROL_OBSERVED_ZERO_ACTIVATION`** (`tot_act=0`) | **`CONTROL_OBSERVED_ZERO_ACTIVATION`** (`tot_act=0`) | 原样保留自然对照：`56/56` 与 `48/48` 全走 `PRECHECK_ALREADY_FEASIBLE`，与 P3-B 严格分离 |
| **P3-B-CPU** 数学预验证 | `CPU_REAL` | **PASS** (`11/11`, `0.084s`) | **PASS** (`11/11`, `0.083s`) | `CONTROLLED_ADVERSARIAL_TEST` CPU 门控通过，未改任何阈值 |
| **P3-B-CUDA** 受控激活 | `REAL_CUDA` | **PASS** (`13/13`, `12.812s`, `act=1`) | **PASS** (`13/13`, `13.283s`, `act=1`) | `CONTROLLED_ADVERSARIAL_TEST` 真实 `AdamW` + `M5TransactionalStepManager` 激活并提交 |
| **P4** 真实 Checkpoint | `REAL_CUDA` | **PASS** (`6/6`, `221.159 MiB`, `54.874s`) | **PASS** (`6/6`, `209.281 MiB`, `66.713s`) | 解耦执行；LoRA/Banks/RNG bit-exact，续训通过；Opt/Sched 标为 `NOT_SAVED_RESET_PER_TASK` |
| **P5** 无条件显存清理 | `REAL_CUDA` | **`FAIL_MEMORY_CLEANUP`** (`8/9`, `delta=+17.875 MiB`) | **PASS** (`9/9`, `delta=0.000 MiB`) | 两模型均完整记录 `01..09` 共 9 个里程碑，健康探针 `True`；Qwen2.5 首模型进程级常驻 `17.875 MiB > 8.0 MiB` |
| **Base 全程不变性** | `REAL_CUDA` | **PASS**（5 节点 SHA-256 全一致） | **PASS**（5 节点 SHA-256 全一致） | `52e39304...` 与 `1d765196...` 全程 bit-exact 无漂移 |
| **Policy 隔离项** | `FAKE_CUDA_MOCK` | `EXCLUDED_BY_POLICY_NOT_RUN_ON_REAL_GPU` | `EXCLUDED_BY_POLICY_NOT_RUN_ON_REAL_GPU` | 未在真实 GPU 触发 sticky CUDA error |

## 4. 关键分项实测与逐模块诊断摘要

### 4.1 P3-A 自然训练对照（严格分离）

- **Qwen2.5-1.5B-Instruct**（`qwen25/p3a_natural_m5.json` / `p3a_natural_module_diagnostics.csv`）：
  - 2 步 Task-0 后构建 `AnchorBank`（`88.38 MiB` CPU）与 `SubspaceBank`（`11.59 MiB` CPU）。
  - Task-1 Step 0：`56/56` 模块全为 `PRECHECK_ALREADY_FEASIBLE`，`c_before_norm ∈ [0.701298, 0.865402]`，`tol_rel_max = 3.345e-10`，`activated = 0`。
  - Task-1 Step 1：`56/56` 模块全为 `PRECHECK_ALREADY_FEASIBLE`，`c_before_norm ∈ [0.567591, 0.813579]`，`tol_rel_max = 5.201e-10`，`activated = 0`。
- **SmolLM2-1.7B-Instruct**（`smollm2/p3a_natural_m5.json` / `p3a_natural_module_diagnostics.csv`）：
  - 2 步 Task-0 后构建 `AnchorBank`（`84.00 MiB` CPU）与 `SubspaceBank`（`10.50 MiB` CPU）。
  - Task-1 Step 0：`48/48` 模块全为 `PRECHECK_ALREADY_FEASIBLE`，`c_before_norm ∈ [0.660783, 0.854897]`，`tol_rel_max = 3.676e-10`，`activated = 0`。
  - Task-1 Step 1：`48/48` 模块全为 `PRECHECK_ALREADY_FEASIBLE`，`c_before_norm ∈ [0.475112, 0.783586]`，`tol_rel_max = 5.927e-10`，`activated = 0`。
- **结论边界**：自然对照 `tot_act = 0` 原样记录，仅反映当前 2 步合成自然输入未产生负向历史投影，并不构成 M5 算法失效，亦不阻断后续 P3-B 与 P4。

### 4.2 P3-B 受控对抗冲突激活测试（`CONTROLLED_ADVERSARIAL_TEST`）

> **明确标记**：本测试属于 `CONTROLLED_ADVERSARIAL_TEST`（在真实预训练模型真实 LoRA 参数形状上构造的可验证轻微负投影），**不是**自然任务训练结果，不能据此声称自然训练必然触发 M5。

两模型均选取真实 middle LoRA 模块 `base_model.model.model.layers.12.self_attn.q_proj`（`betas=(0,0)`、`weight_decay=0`、`lr0=lr1=1e-3`、`delta_rows=8`），先通过 **11/11 CPU 数学预验证**（`p3b_cpu_preverify.json`），再在单卡 Tesla T4 上经真实 `torch.optim.AdamW` + 原始 `M5TransactionalStepManager` 执行并全部通过 **13/13 项核验**（`p3b_cuda_controlled_m5.json` / `p3b_cuda_module_diagnostics.csv`）：

- **Qwen2.5-1.5B-Instruct（`B: [1536, 16]`, `A: [16, 1536]`）**：
  - 事务状态 `COMMITTED_ALL`，目标模块 `activated = True`，`branch = M5_CORRECTED_PASS`，`fp64_status = FP64_SOLVER_PASS`，`commit_status = FP32_COMMIT_PASS`，`fp_certified = True`，`fp_iters = 1`，`eff_rank = 16`，`cond_B = 40.659`。
  - 求解前违约 `c_before_norm = -0.01041667`（严格低于 `-tol_rel = -5.700e-11`）；求解后 FP64 `c_after_norm = +2.4836e-07`；FP32 写回并独立回读 `c_act_norm_min = +2.4828e-07`（`PASS_FEASIBLE`）；`margin_shift_ratio = 3.5608e-07 <= 0.05`；`dW_corr_ratio = 0.014782`。
  - 其余 `55` 个 middle 模块为 `EXACT_ZERO_UPDATE`，`other_lora_changed_count = 0`，冻结 Base SHA-256 0 变化，全部参数有限，CUDA 探针通过；测后已将 LoRA 恢复至 P3-A 自然状态（`bit_exact = True`）避免污染 P4。
- **SmolLM2-1.7B-Instruct（`B: [2048, 16]`, `A: [16, 2048]`）**：
  - 事务状态 `COMMITTED_ALL`，目标模块 `activated = True`，`branch = M5_CORRECTED_PASS`，`fp64_status = FP64_SOLVER_PASS`，`commit_status = FP32_COMMIT_PASS`，`fp_certified = True`，`fp_iters = 1`，`eff_rank = 16`，`cond_B = 34.954`。
  - 求解前违约 `c_before_norm = -0.00781251`（严格低于 `-tol_rel = -7.573e-11`）；求解后 FP64 `c_after_norm = +2.5010e-07`；FP32 写回并独立回读 `c_act_norm_min = +2.4932e-07`（`PASS_FEASIBLE`）；`margin_shift_ratio = 3.5715e-07 <= 0.05`；`dW_corr_ratio = 0.011071`。
  - 其余 `47` 个 middle 模块为 `EXACT_ZERO_UPDATE`，`other_lora_changed_count = 0`，冻结 Base SHA-256 0 变化，全部参数有限，CUDA 探针通过；测后恢复 P3-A 自然状态 `bit_exact = True`。

### 4.3 P4 真实大模型 Task 边界 Checkpoint（独立解耦执行）

两模型均独立执行并 **6/6 PASS**（`qwen25/p4_checkpoint.json`、`smollm2/p4_checkpoint.json`）：

- **Qwen2.5-1.5B-Instruct**：Checkpoint 体积 `221.159 MiB`（`save 14.250s` / `load 14.066s`，`is_synthetic_model=False`，`cuda_rng_saved=True`）；原模型销毁后重建并加载，`224/224` LoRA 与 `prev_b_snapshots` 0 偏差，`AnchorBank` / `SubspaceBank` / Base SHA-256 / Python+CPU+CUDA RNG 及随机流全部 bit-exact；真实 CUDA 续训 1 步 `COMMITTED_ALL`（`loss=10.853889`，`224/224` LoRA 更新，其中 `layers.8.self_attn.q_proj` 与 `layers.15.self_attn.q_proj` 2 个模块在续训中自然触发 `M5_CORRECTED_PASS` 并 `FP32_COMMIT_PASS`，Base 权重 0 变化）。
- **SmolLM2-1.7B-Instruct**：Checkpoint 体积 `209.281 MiB`（`save 16.068s` / `load 16.254s`，`is_synthetic_model=False`，`cuda_rng_saved=True`）；重建加载后 `192/192` LoRA、`prev_b_snapshots`、`AnchorBank`、`SubspaceBank`、Base SHA-256 及三类 RNG 状态/随机流全部 bit-exact；真实 CUDA 续训 1 步 `COMMITTED_ALL`（`loss=10.541445`，`192/192` LoRA 更新，`m5_activated=0`，Base 权重 0 变化）。
- **覆盖边界显式标注**：两模型 `optimizer_state` 与 `scheduler_state` 均明确标记为 **`NOT_SAVED_RESET_PER_TASK`**（不支持 Task 中途恢复优化器动量）。

### 4.4 P5 无条件显存清理与 `01..09` 里程碑核验

两模型均在独立函数作用域退出后的外层 `finally:` 中完成无条件清理，且完整记录 **`01..09` 全部 9 个显存里程碑**（不再因失败而归零 `passed_subtests`）：

- **Qwen2.5-1.5B-Instruct（`FAIL_MEMORY_CLEANUP`，`8/9` 通过、`1/9` 失败、`0` 未执行）**：
  - `baseline_alloc = 0.0000 MiB`（`reserved = 0.0 MiB`，`dev_used = 120.88 MiB`）→ 清理后 `post_cleanup_alloc = 17.8750 MiB`（`18,743,296 B`，`reserved = 42.0 MiB`，`dev_used = 196.88 MiB`），**`cleanup_delta_mib = +17.8750 MiB > 8.0 MiB`**，健康探针 `True`。
  - 与 Phase 2.5.5 遗留 `+150.9248 MiB` 相比已释放绝大部分对象引用，但因首次模型运行在进程内引入了 `18,743,296 B`（`17.8750 MiB`）的进程级常驻 CUDA 分配，未满足原定 `<= 8.0 MiB` 阈值，故严格按标准判为 **`FAIL_MEMORY_CLEANUP`**。
- **SmolLM2-1.7B-Instruct（`PASS`，`9/9` 通过、`0` 失败、`0` 未执行）**：
  - `baseline_alloc = 17.8750 MiB`（`18,743,296 B`，`reserved = 42.0 MiB`，`dev_used = 196.88 MiB`）→ 清理后 `post_cleanup_alloc = 17.8750 MiB`（`18,743,296 B`，`reserved = 42.0 MiB`，`dev_used = 196.88 MiB`），**`cleanup_delta_mib = 0.0000 MiB <= 8.0 MiB`**，健康探针 `True`。
  - 两模型清理后残留字节数精确一致（`18,743,296 B`），表明该 `17.8750 MiB` 是一次性进程级常驻分配而非随模型累加的泄漏；但在未改变 `8.0 MiB` 阈值且未单独剥离首模型预热基线的前提下，仍如实维持 Qwen2.5 `FAIL_MEMORY_CLEANUP` 与总体 `PARTIAL_REAL_MODEL_REMEDIATION`。

## 5. 无法独立核验的项目及原因

1. **自然长程训练下的 M5 触发率与稳定性**：本次仅执行 2 步合成自然对照（P3-A）及单步受控对抗激活（P3-B）与单步续训（P4），无法代表多小时真实数据集长程训练的触发频率或收敛表现。
2. **Qwen2.5 首次清理后 `17.8750 MiB`（`18,743,296 B`）常驻分配的精确内部归属**：从连续两模型均精确停在 `18,743,296 B`（SmolLM2 增量 `0.0 MiB`）可观察到其为一次性进程级分配，但本次未启用 `torch.cuda.memory._snapshot()` 逐块栈追踪，无法在离线日志中精确拆分至具体 PyTorch/cuBLAS/transformers 全局缓存对象。
3. **实际模型权重二进制文件与 Kaggle 运行时容器现场**：依归档禁令，实际 `.safetensors` 权重未入库（仅保留来源、40 位 commit SHA 与逐文件 SHA-256 清单）；Kaggle 容器已随运行结束销毁，离线复核以 `52/52 OK` 的原始输出与日志为准。
4. **Sticky CUDA 错误（illegal memory access / device-side assert）**：依安全策略禁止在真实 GPU 触发，仅由 Phase 2.5.3-R1 `FakeCudaAdapter` 单测覆盖。
