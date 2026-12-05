# Phase 2.5.1-R1 — CPU 集成原型审计修正与全量回归验证报告

**最终判定：`CPU_AUDIT_REMEDIATION_COMPLETE_AWAITING_REVIEW`（11/11 测试套件全部 PASS，7/7 独立审核发现均为 `FIXED_AND_TESTED`，12/12 最终验收条件全部满足；仅代表 CPU 原型审计修正完成，**不代表** GPU Pilot 已获准）**

## 1. 执行摘要与保护边界核查

针对 Phase 2.5.1（提交 `a3533cdbcbc8f10ea5c0f30b51e77578550bb6cb`）独立审核指出的 7 项工程与测试缺口，Phase 2.5.1-R1 在完全隔离的 `temp_review_phase2/phase251_r1/` 目录内完成了代码修复、新增边界负测试以及**全量重新执行的 CPU 回归测试**（未复制任何历史测试结果）。

| 核查项 | 基线 / 约束要求 | 实际状态 |
| :--- | :--- | :--- |
| 仓库与工作分支 | `43aquarius/agso-lora-continual-learning` / `review/phase-2-2-temp` | 一致 |
| 起始父提交（Phase 2.5.1） | `a3533cdbcbc8f10ea5c0f30b51e77578550bb6cb` | 一致（其父提交为 Phase 2.5.0 `b27a9fc8e977b840527b6f9a7fe6d271bab2c2a7`） |
| 受保护 `main` HEAD | `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f` | 未修改、未合并 |
| 生产文件 `train_loop4.py` | Blob SHA `9462f2c5aeb8509f52223ebb381a3fecaab4bab5` | **零修改**（SHA-256 `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87`） |
| 历史目录（Phase 2.3–2.5.1） | 严格只读（含 `temp_review_phase2/phase251/`） | **零修改** |
| 允许改动路径 | 仅新增 `temp_review_phase2/phase251_r1/` | 全部为新增文件 |
| 算力与下载限制 | 仅限本地 CPU，零 GPU / Kaggle / 权重 / 数据集下载 | `GPU runs = 0`，`Kaggle Kernels = 0`，**零外部下载** |
| 数值约束超参 | 保持 `gamma=1.5`、`max_margin_shift_ratio=0.05`、`max_margin_iters=8` 及原 `tol_rel` | 严格保持未放宽 |
| 运行环境 | Python `3.11.2` / PyTorch `2.15.0+cpu` / Transformers `5.26.0` / PEFT `0.22.0` / NumPy `2.1.3` / SciPy `1.15.2` | `cpu_count = 2`，`cuda_available = false` |
| 单次完整执行结果 | 全量新鲜运行 `run_all_tests_r1.py` | **`449.77 s`，`11/11` 套件 PASS** |

## 2. 独立审核发现闭环总表（`audit_findings_closure.csv`）

所有 7 项独立审核发现均严格采用允许的状态枚举（`FIXED_AND_TESTED` / `FIXED_NOT_FULLY_TESTED` / `OPEN` / `NOT_APPLICABLE`），并由自动化 CSV 校验器核验：

| ID | 级别 | 审计领域 | Phase 2.5.1 缺口 | R1 修复要点 | 证据文件 | 状态 |
| :---: | :---: | :--- | :--- | :--- | :--- | :---: |
| `AF-01` | HIGH | 事务参数覆盖范围（TX15） | TX15 场景 B 仅传 56 模块，但 `tr_q` 与 optimizer 含 112 模块，误判全量回滚 | `execute_step()` 入口新增 `validate_transaction_coverage()`，三集合恒等且零重复校验 | `tx15_complete_coverage_validation.json` | **`FIXED_AND_TESTED`** |
| `AF-02` | HIGH | Checkpoint 模型身份与版本 | 仅校验 SHA-256 与 adapter 键/shape，未强制校验 `model_name`、`revision` 与 `model_config` | `load_task_checkpoint()` 强制预写校验名称、不可变 revision、规范化 config、LoRA config 与可选基座指纹 | `checkpoint_identity_validation.json` | **`FIXED_AND_TESTED`** |
| `AF-03` | MEDIUM | 内存预算与实际 `dtype` 一致性 | `trainer.py` 保存 FP64 起点（`44.1875 MiB`），与 `419.78 MiB`（FP32 `22.09375 MiB`）矛盾 | 改为原生 FP32 起点快照、构造锚点时逐模块升 FP64；全局统一 MiB 单位（`tracemalloc_peak_mib`） | `memory_budget_final.json` | **`FIXED_AND_TESTED`** |
| `AF-04` | HIGH | 普通 `RuntimeError` 回滚后 Trainer 行为 | 忽略 `CLEAN_STEP_ROLLBACK` 的 `aborted_error`，静默跳过失败 batch | 新增 fail-closed `RecoverableStepAbort`，中止 Task、不推进步数、不写完成 ckpt | `trainer_failure_path_validation.json` | **`FIXED_AND_TESTED`** |
| `AF-05` | MEDIUM | 真实 Trainer NaN/Inf 路径测试 | 原 T6 在 `run_single_task()` 外手工测试清理 | 新增 `loss_fault_injector` 与 `NonFiniteLossAbort`，真实进入 Trainer 分支并从 T0 重载恢复 | `trainer_failure_path_validation.json` | **`FIXED_AND_TESTED`** |
| `AF-06` | MEDIUM | 真实 Trainer 420 样本尾部窗口测试 | 原 T6 用手工张量比较 `loss/1` 与 `loss/4` | 新增 `pre_step_inspect_hook`，真实跑完 420 样本 `105` micro-batch / `27` 步并与独立参考比对 | `trainer_failure_path_validation.json` | **`FIXED_AND_TESTED`** |
| `AF-07` | HIGH | TX13 / TX14 真实变更后故障注入 | 原 TX13/TX14 在真实 `step()` 之前抛错 | 新增真实后置/部分参数更新故障钩子及空 `opt.state` 精确 `in` 成员恢复 | `tx13_tx14_partial_mutation_results.csv` | **`FIXED_AND_TESTED`** |

## 3. 六项核心修复详述与实测证据

### 3.1 修复一：事务参数覆盖范围完整性与 TX15 重构（`AF-01`）

在 `cpu_prototype/tx_manager.py` 的 `M5TransactionalStepManager.execute_step()` 中，于 `FATAL_CORRUPTED` 门禁之后、任何梯度裁剪 / 快照 / `optimizer.step()` 之前，强制调用 `validate_transaction_coverage()`：

1. 收集 `mid_mods + non_mid_mods` 的全部 A/B 参数对象标识 `id(p)`，禁止重复 `module_id` 与重复参数对象。
2. 收集 `all_trainable` 的全部参数对象标识，禁止重复。
3. 收集 `optimizer.param_groups` 的全部参数对象标识，禁止重复。
4. 断言三集合非空且**严格相等**（`managed_ids == trainable_ids == opt_ids`）；否则立即抛出 `TransactionCoverageError(ValueError)`，零权重/状态/调度器/梯度变更，管理器保持健康。

`tx15_complete_coverage_validation.json` 验证结果（全部 **PASS**）：

- **场景 A（有效部分提交）**：112 模块全覆盖；56/56 中间层求解故障回滚（参数与 AdamW 逐位恢复），56 非中间层正常提交（`112/112` 张量变更），`tx_state = PARTIAL_COMMIT_CLEAN_ROLLBACK`，Scheduler 推进 1 次（`1 -> 2`），Step N+1 正常提交。
- **场景 B（真正的全量回滚）**：Optimizer 仅持有 56 个中间层模块（`112` 个张量），`all_trainable` 与 `mid_mods` 同步覆盖这 56 个模块、`non_mid_mods = []`。对全部 56 个模块注入求解失败后，全部 56 模块参数与 AdamW 状态**逐位恢复**、全模型 112 个 adapter 均未改变、`tx_state = CLEAN_STEP_ROLLBACK`、Scheduler 与 `lr` 与 Scaler **均未推进且逐位一致**、Step N+1 正常执行并推进 Scheduler。
- **负测试 C1–C5（全部在 `optimizer.step()` 调用前拒绝，`opt.step called = False`，零变更）**：
  - `C1_opt112_train112_managed56_legacy_bug`（精确复现 Phase 2.5.1 TX15 缺陷）：抛出 `TransactionCoverageError` 拒绝。
  - `C2_opt112_train56_managed56`：拒绝。
  - `C3_duplicate_module_id`：拒绝。
  - `C4_duplicate_param_in_trainable`：拒绝。
  - `C5_extra_param_in_optimizer`（双 param group 含未纳管参数）：拒绝。

### 3.2 修复二：Checkpoint 模型身份、不可变 Revision 与 Config 预写校验（`AF-02`）

`cpu_prototype/checkpoint.py`（`CHECKPOINT_SCHEMA_VERSION = "1.1.0"`）将 `expected_model_name` 与 `expected_model_revision` 设为 `load_task_checkpoint()` 的**必选关键字参数**，在向 `model` 写入**任何** adapter 参数之前依次完成 8 步预写校验（并通过写入前备份防中途 `copy_` 异常）：

1. 信封版本与 payload SHA-256 摘要校验，以及全部 17 个必选 payload 键、8 个 metric 键、9 个 hyperparam 键存在性。
2. `model_name == expected_model_name`。
3. `model_revision == expected_model_revision`；**始终拒绝**可变分支/别名（`main`、`master`、`head`、`latest`、`default`、`dev`、`develop`、`nightly`、`trunk`）；当 `require_immutable_hf_revision=True` 时强制要求 40 位十六进制 Git commit SHA（离线合成测试显式使用 `synthetic_random_init_no_download`）。
4. 规范化 `canonicalize_model_config()` 逐键比对（覆盖 `model_type`、`architectures`、`num_hidden_layers`、`hidden_size`、`intermediate_size`、`num_attention_heads`、`num_key_value_heads`、`head_dim`、`vocab_size`、`hidden_act`、`rms_norm_eps`、`rope_theta`、`rope_parameters`、`rope_scaling`、`max_position_embeddings`、`tie_word_embeddings` 等），即使 LoRA A/B 形状完全相同也能拦截配置差异。
5. 实时 PEFT `LoRA` 配置比对（`lora_r`、`lora_alpha`、`lora_dropout`、排序后的 `target_modules`）。
6. 可选冻结基座权重指纹 `compute_base_weight_fingerprint()`（算法：`sha256_streaming_frozen_base_params`，覆盖全部排序后的非 `.lora_A.` / `.lora_B.` 参数；在 28L 微型 Qwen2 上共 `339` 张量、`4,223,232 bytes`，耗时 `5.514 ms`）。明确区分：**`model_revision`** 以 $O(1)$ 成本验证不可变来源标识；**基座指纹**以 $O(\text{model\_bytes})$ 成本（1.5B FP16 约 3 GiB 读取）验证内存中的实际冻结权重字节。
7. `FactoredAnchorBank`（`width <= 2r`、有限值、`lora_r` 一致）与 `SubspaceBank`（`bases`、`energy_threshold`、`max_basis_dim`、有限值）重建校验。
8. Adapter 键集合、`torch.float32` dtype、逐张量 shape 与有限值校验。

`checkpoint_identity_validation.json` 覆盖 **`18/18` 用例全部 PASS**（2 正例 `P1/P2` + 12 身份/配置/LoRA/键/shape/指纹负例 `N1–N9` 含 `N3b` 保存拒绝 + 4 历史损坏负例 `C1–C4`）：**所有负测试均断言并证实 `zero_partial_adapter_write = True`（224 个 LoRA 张量逐位未变）**。

### 3.3 修复三：Task 起点快照 `dtype` 对齐与全 MiB 内存预算（`AF-03`）

`trainer.py` 将默认 `task_start_snapshot_dtype` 由 Phase 2.5.1 的 `float64` 修正为原生 **`float32`**（`.detach().cpu().clone()`），并在 `m5_math.py` 的 `FactoredAnchorBank.append_from_endpoints()` 中**逐模块**临时提升至 `float64` 构造宽 $2r$ 锚点。

**FP32 vs FP64 严格逐位等价实测（`Suite R4`）**：

| 架构 | 中间层模块数 | 检查 Task 数 | 检查锚点总数 | 端点与锚点逐位一致 | Step Loss 逐位一致 | 最大宽度 | 起点快照字节（旧 FP64 → 新 FP32） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen2 28L | `56` | `3` | `168` | **`True`** | **`True`** | `32 <= 32` | `1,089,536 -> 544,768`（`2.0x` 节省） |
| Llama 24L | `48` | `3` | `144` | **`True`** | **`True`** | `32 <= 32` | `983,040 -> 491,520`（`2.0x` 节省） |

全部内存与遥测字段统一使用二进制 **MiB（$1\ \text{MiB} = 1,048,576\ \text{bytes}$）**，CSV 列名已由 `tracemalloc_peak_mb` 修正为 `tracemalloc_peak_mib`。详见第 5 节完整预算表。

### 3.4 修复四：普通 `RuntimeError` 全步回滚后的 Trainer Fail-Closed（`AF-04`）

`trainer.py` 新增 `RecoverableStepAbort(RuntimeError)`：在 `run_single_task()` 每次调用 `tx_mgr.execute_step()` 后显式检查 `tx_out.get("aborted_error") is not None or tx_out["tx_state"] == "CLEAN_STEP_ROLLBACK"`。一旦命中：

- 立即确认全部 `.grad is None`；
- **不**递增 `opt_step_idx`；
- **不**消费下一个 micro-batch / 窗口；
- **不**更新 `anchor_bank`、`subspace_bank`、`prev_b_snapshots`；
- **不**生成错误的 Task 完成 checkpoint；
- 抛出 `RecoverableStepAbort`，由调用方从最近 Task 边界 checkpoint 重载并重跑当前 Task。

`trainer_failure_path_validation.json` 实测（`optimizer.step()` 后置 `RuntimeError` 与 `scheduler.step()` 后置 `RuntimeError` 两组均通过 `run_full_prototype_experiment()` 真实执行）：均在 Task 1 step 3 精确中止（`opt_steps_completed = 3`、`micro_batches_stopped_at = 16 / 48`、`scheduler_last_epoch = 3`、step-2 权重逐位恢复、`anchor_bank` 仍为 `1`、`tfail_after_t1.pt` 未创建），从 `after_t0.pt` 重载后重跑 Task 1 **与不中断参考逐位一致**。

### 3.5 修复五：真实 Trainer NaN/Inf 与 420 样本尾部累积集成测试（`AF-05`、`AF-06`）

- **真实 NaN / Inf 分支（`Fix 5.1`）**：在 `run_full_prototype_experiment()` 的 Task 1 `epoch=0, mb_i=14`（`mb_i=12, 13` 已完成真实 `backward()`）分别注入 `NaN` 与 `Inf`：
  - 注入前实测非零累积梯度张量 **`48/48`**（总梯度范数 **`0.607292`**）；
  - 真实进入 Trainer 非有限 loss 分支并抛出 `NonFiniteLossAbort`；
  - 退出后 **全部 `p.grad is None`**、`opt_steps_completed = 3`、`scheduler_last_epoch = 3`、`micro_batches_stopped_at = 15 / 48`、模型权重与 step 2 逐位一致、**未生成** `tfail_after_t1.pt`；
  - 从 `after_t0.pt` 重载并重跑 Task 1 逐位一致完成；
  - 同期未修补对照（`fix_nan_grad_leak=False, nan_fail_closed=False`）实测泄漏 **`24` 个非零梯度张量**；
  - 确认 `PyTorch 2.15.0+cpu` `Optimizer.zero_grad` 默认 `set_to_none=True`。
- **真实 420 样本尾部窗口（`Fix 5.2`）**：通过 `run_single_task()` 完整运行 `samples = 420`、`batch_size = 4`、`grad_accum = 4`、`epochs = 1`：
  - 实测处理 **`105` 个 micro-batches** = **`26` 个完整窗口**（`actual_win_len=4, denom=4.0`）+ **`1` 个尾部窗口**（`actual_win_len=1, denom=1.0`），总计 **`27` 个 optimizer steps**；
  - 通过 `pre_step_inspect_hook` 捕获第 27 步真实累积梯度，与独立参考实现（同权重、同尾部 4 样本、同 seed）比对：修正版 vs `loss/1` **`max_abs_diff = 0.0`**；未修补 `fix_tail_accum_scaling=False` vs `loss/4` **`max_abs_diff = 0.0`**；修正版 / 生产版梯度范数比值 **`4.000000`**（误差 **`0.0`**）。

### 3.6 修复六：强化 TX13 / TX14 真实变更后故障注入（`AF-07`）

`tx13_tx14_partial_mutation_results.csv` 全部 **`5/5` PASS**（全部先确认真实变更已发生，再抛 `RuntimeError`，再逐位核验恢复与 Step N+1）：

| 场景 | 目标 | 初始 `opt.state` 为空 | 抛错前已确认变更 | 恢复结果（参数 / AdamW / Sched+LR / Scaler / Grads） | Step N+1 |
| :--- | :--- | :---: | :--- | :---: | :---: |
| `TX13a_POST_FULL_REAL_OPT_STEP` | `optimizer.step()` | `False` | `48/48` 参数与 `step/m/v` 全部变更 | 全部逐位恢复 (`CLEAN_STEP_ROLLBACK`) | **PASS** |
| `TX13b_PARTIAL_24_OF_48_ADAMW_WRAPPER` | `optimizer.step()` | `False` | 前 `24/48` 参数与状态变更，后 `24` 未动 | 全部 `48/48` 逐位恢复 | **PASS** |
| `TX13c_UNINITIALIZED_STEP0_EMPTY_OPT_STATE` | `optimizer.step()` | **`True`** | `opt.state` `0 -> 48`，`48/48` 参数变更 | 恢复至空 `len(opt.state)=0`；Step N+1 `step=1.0` | **PASS** |
| `TX14a_POST_SCHED_STEP_WARMUP_INCREASE` | `scheduler.step()+scaler` | `True` | `ep 1->2`, `lr 5.000e-05->1.000e-04`, `gt 13->14` | 全部逐位恢复 | **PASS** |
| `TX14b_POST_SCHED_STEP_COSINE_DECAY` | `scheduler.step()+scaler` | `False` | `ep 3->4`, `lr 1.951057e-04->1.809017e-04`, `gt 13->14` | 全部逐位恢复 | **PASS** |

## 4. 全量新鲜回归测试结果（Phase 2.5.1-R1 实测）

### 4.1 架构映射、4-Task CPU 训练与三策略对照（原生 FP32 起点）

- **架构映射（`R1_ARCH_MAPPING_REG`）**：Qwen2 28L（`112/56`，mid `8..21`，`272,384` 参数）与 Llama 24L（`96/48`，mid `7..18`，`245,760` 参数）全部 7 项动态断言 PASS。
- **`m5_cpu_integration_metrics_r1.csv` 总账**：**`848` 行 × `22` 列**（共享 T0 `50` 步耗时 `12.3 s` + 5 组 Qwen2 28L T1–T3 各 `150` 步 + Llama 24L `48` 步），总 M5 激活 **`30,340`**，**`FAIL_POSTCAST = 0`**、`cap_rejections = 0`、`single_mod_rollbacks = 0`、`full_step_rollbacks = 0`。

| `run_id` | 作用域 (`b_reg/agso/m5`) | 策略 | M5 激活 | 反弹率 `hit/opp` | `pred_mom / pred_wd / pred_full` | 激活步最小 `min_c`* | 最大裕度偏移 | 均时 (ms) | T1–T3 耗时 (s) | T3 末步 Loss |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `q28_pure_m5_s1` | `0 / 0 / 56` | `S1` | `6,793` | `6,423/6,666` (`96.35%`) | `—` | `6.6841e-07` | `0.0048727` | `345.73` | `53.44` | `4.76457` |
| `q28_breg_m5_s1` | `112 / 0 / 56` | `S1` | `6,150` | `5,663/6,043` (`93.71%`) | `—` | `5.7737e-07` | `0.0061112` | `373.46` | `57.57` | `4.78776` |
| `q28_agso_breg_m5_s1`† | `112 / 56 / 56` | `S1` | `6,182` | `5,692/6,076` (`93.68%`) | `0.9998 / 1.0000 / 1.0000` | `5.7252e-07` | `0.0061978` | `759.31`† | `118.07`† | `4.78799` |
| `q28_agso_breg_m5_s3c` | `112 / 56 / 56` | `S3c` | `4,330` | `2,578/4,226` (`61.00%`) | `0.2802 / 0.2809 / 0.2809` | `1.2079e-06` | `0.0095579` | `373.95` | `59.35` | `4.79276` |
| `q28_agso_breg_m5_s3f` | `112 / 56 / 56` | `S3f` | `5,557` | `4,607/5,455` (`84.45%`) | `0.0000 / 0.0000 / 0.6383` | `1.0503e-06` | `0.0093989` | `379.51` | `60.64` | `4.79208` |

> *\*注*：`phase251_r1_summary.json` 中 `min_c_actual_norm = 0.0` 包含各 Task 第 0 步（cosine warmup `lr = 0.0`、`dW = 0` → `c_act = 0.0`，每组共 3 步）；上表报告的是其余 `147` 个 `m5_activated > 0` 步的严格正下界。
> *†注*：`q28_agso_breg_m5_s1` 是唯一开启 `track_tracemalloc=True` 的旗舰运行（`tracemalloc_peak_mib = 1.889 MiB`），故 CPU 耗时约翻倍。`S3c` 仅作经验对照，无理论保证；`S3f` 仅覆盖零新梯度一阶动量 + weight decay 线性项，不覆盖双线性项 `dB @ dA`（`pred_full = 0.6383`）及未来新梯度。合成随机 token Loss 不可解释为真实模型效果。

- **6L Qwen2 3-Seed × 3 策略不变量回归**：`9/9 PASS`，总激活 **`2,042`**（Seed `101`: `288/155/253`；`202`: `275/145/244`；`303`: `290/147/245`），`FAIL_POSTCAST = 0`，`S3f pred_wd_viol = 0`。
- **24L Llama 跨架构 4-Task 训练**：`48` 步耗时 `14.41 s`，`m5_activated = 1,328`（33 激活步最小 `min_c = 1.9610e-07`），`FAIL_POSTCAST = 0`，FP32 起点快照 `491,520 bytes`（`0.46875 MiB`），AnchorBank `7,864,320 bytes`（`7.5 MiB`），SubspaceBank `221,696 bytes`（`0.21143 MiB`）。

### 4.2 TX1–TX15 全量回归与 28L Checkpoint 销毁恢复回归

- **`tx1_tx15_fault_injection_results_r1.csv`**：**`15/15 PASS`**。`TX1–TX3, TX10–TX12` 单模块回滚 `1/24` (`PARTIAL_COMMIT_CLEAN_ROLLBACK`)；`TX4–TX6, TX13(后置), TX14(后置)` 全步回滚 `24/24` (`CLEAN_STEP_ROLLBACK`，`KeyboardInterrupt`/`SystemExit` 原样重抛)；`TX7` `23/24`、`TX8` `22/24`、`TX9` `23/24` 均自锁 `FATAL_CORRUPTED` 并直接拒绝 Step N+1；`TX15` 含 A/B/C 完整覆盖校验。
- **`checkpoint_restore_validation_r1.json`**：`ckpt0 = 5,975,661 bytes`（`5.699 MiB`），`ckpt1 = 10,227,821 bytes`（`9.754 MiB`）；销毁重建后 7/7 逐位核验为 `True`（含基座指纹）；`full_rng_saved` 模式下 Task 1 `12/12` loss、最终 adapter、全部 `56` 个 `SubspaceBank.bases` **逐位一致**（`deterministic_task_reseed_claims_bit_exact = false`）；仅靠 Task 1 最终 LoRA A 重建 `SubspaceBank.bases` 在 **`56/56`** 模块失真；Task 2 Step 4 注入 FATAL 后从 Task 1 ckpt 重载重跑 `12` 步成功（`3` 锚点、`0` `FAIL_POSTCAST`）。

### 4.3 RFC-4180 CSV Schema 自动校验（`5/5 PASS`）

`csv_schema_validation_r1.json` 确认全部 5 个 R1 CSV（`audit_findings_closure.csv` `7×8`、`m5_cpu_integration_metrics_r1.csv` `848×22`、`test_execution_manifest_r1.csv` `11×5`、`tx13_tx14_partial_mutation_results.csv` `5×16`、`tx1_tx15_fault_injection_results_r1.csv` `15×16`）均为 `0` 列数异常、`0` `DictReader` 错位、且 `audit_findings_closure.csv` 状态枚举完全合法。

## 5. 最终全 MiB 内存预算对照（`memory_budget_final.json`）

单位严格统一为 **MiB（$1,048,576\ \text{bytes}$）**：

### 5.1 微型 CPU 模型实测（`Qwen2 28L` & `Llama 24L`，`hidden = 64`）

- 进程峰值 RSS：**`597.63 MiB`**；`q28_agso_breg_m5_s1` 单步 `tracemalloc` 峰值：**`1.889 MiB`**。
- Qwen2 28L：Adapter FP32 `1.03906 MiB`；4-Task AnchorBank FP64 `8.3125 MiB`；SubspaceBank (`56` 模块 FP32) `0.24512 MiB`；`prev_b` (`112` 模块 FP32) `0.49219 MiB`；单步事务快照 `3.11804 MiB`；**Task 起点快照：R1 实际 FP32 `0.51953 MiB`（`544,768 B`） vs 旧 2.5.1 FP64 `1.03906 MiB`（`1,089,536 B`）**。
- Llama 24L：4-Task AnchorBank FP64 `7.5 MiB`；SubspaceBank (`48` 模块 FP32) `0.21143 MiB`；Task 起点 FP32 `0.46875 MiB`（`491,520 B`）。

### 5.2 真实模型维度架构估算（`ESTIMATED_FROM_ARCH`，零权重下载）

| 内存项（单位：MiB） | `Qwen2.5-1.5B-Instruct`（`11,583,488` 全 / `5,791,744` 中） | `SmolLM2-1.7B-Instruct`（假定 MHA `d_kv=2048`，`11,010,048` / `5,505,024`） |
| :--- | :---: | :---: |
| 3 组历史锚点（FP64，宽 `2r=32`；括号为 5 组） | `265.125`（`441.875`） | `252.0`（`420.0`） |
| 全部 LoRA 参数 + AdamW `m/v` 快照（FP32） | `132.5625`（`44.1875 + 88.375`） | `126.0` |
| Task 起点 A/B 快照：**R1 实际 FP32** / 旧 2.5.1 FP64 | **`22.09375`** / `44.1875` | **`21.0`** / `42.0` |
| **核心三项合计：R1 实际 FP32 / 旧 2.5.1 FP64** | **`419.78125`** / **`441.875`** | **`399.0`** / **`420.0`** |
| `SubspaceBank.bases`（FP32，`k=48` / `k=64` 上限） | `34.78125` / `46.375` | `31.5` / `42.0` |
| `prev_b_snapshots`（全体 B 参数 FP32） | `21.0` | `21.0` |
| **完整常驻最坏合计（`k=64`）：R1 FP32 / 旧 FP64** | **`487.15625`** / **`509.25`** | **`462.0`** / **`483.0`** |
| 瞬时：M5 单模块 FP64 工作区 / 单模块双向传输缓冲 | `12.03125` / `1.28125`（全中间层 `22.09375`） | `11.0` / — |
| 瞬时：稳态 + 单模块求解 + 双向传输（`k=64`，R1 FP32） | `500.46875` | — |
| Task Checkpoint 载荷（`k=48` / `k=64`） | `344.09375` / `355.6875` | `325.5` / `336.0` |
| 序列化临时峰值 `2×`（`k=48` / `k=64`） | `688.1875` / `711.375` | `651.0` / `672.0` |
| **稳态 + 序列化联合峰值（`k=48`）：R1 FP32 / 旧 FP64** | **`1,163.75`** / **`1,185.84375`** | — |
| **稳态 + 序列化联合峰值（`k=64`）：R1 FP32 / 旧 FP64** | **`1,198.53125`** / **`1,220.625`** | **`1,134.0`** / **`1,155.0`** |

> **口径说明**：Phase 2.5.1 曾将 `k=64` 常驻（`487.15625`）与 `k=48` 序列化峰值（`688.1875`）相加得 `1,175.34 MiB`；R1 已严格对齐同 `k` 口径，同时给出 `k=48`（`1,163.75 MiB`）与 `k=64`（`1,198.53125 MiB`）。

**尚未经过 Tesla T4 GPU 实测项（均标注 `NOT_TESTED`，严禁由 CPU 速度外推）**：T4 16 GiB FP16 autocast 真实峰值 VRAM；CUDA caching allocator 碎片化；PCIe 3.0 D2H/H2D 同步延迟；`8960 × 1536` 真实矩阵 FP64 薄 SVD/QR 耗时；真实 HF `model.config`（尤其 `SmolLM2-1.7B` `num_key_value_heads`）；真实 `torch.amp.GradScaler` 溢出交互；以及 FP64 运算保护项的端到端形式化证明。

## 6. 十二项最终验收条件逐条核验

| # | 验收条件 | R1 实测证据 | 判定 |
| :---: | :--- | :--- | :---: |
| 1 | 事务管理器验证 optimizer 参数集合与管理模块集合完全一致 | `validate_transaction_coverage()`；`C1–C5` 均在 `opt.step()` 前拒 | **PASS** |
| 2 | TX15 全量回滚场景确实恢复全部被 optimizer 更新的参数 | `TX15-B`：56-only optimizer 全部 56 模块逐位恢复，scheduler 不推进 | **PASS** |
| 3 | Checkpoint 加载前验证模型身份、revision 和 config | `schema_version 1.1.0`，强制 `expected_model_name/revision` + 规范化 config + LoRA config | **PASS** |
| 4 | 模型身份不一致时不发生任何部分参数写入 | `16/16` 负测试全部断言 `zero_partial_adapter_write = True` | **PASS** |
| 5 | Task 起点快照 dtype 和内存预算完全一致 | `trainer.py` 原生 FP32；`168 + 144` 锚点逐位等价；全 MiB 预算对齐 | **PASS** |
| 6 | 普通 RuntimeError 不会导致训练 batch 静默跳过 | `opt/sched` 故障均抛 `RecoverableStepAbort`，停在 `mb=16/48`，无误存 ckpt | **PASS** |
| 7 | NaN 测试真实进入 Trainer 分支 | `loss_fault_injector` 注入 NaN/Inf，48 累积梯度清零，抛 `NonFiniteLossAbort` | **PASS** |
| 8 | 420 样本测试真实走完 Trainer 尾部累积窗口 | `105 mbs = 26×4 + 1×1 = 27 steps`，尾部梯度 `ref_diff = 0.0`、`ratio = 4.000000` | **PASS** |
| 9 | TX13 实测更新后的 optimizer/model 回滚 | `TX13a`（48/48）、`TX13b`（24/48 部分）、`TX13c`（空 `opt.state` `0->48->0`）全过 | **PASS** |
| 10 | TX14 实测 scheduler 更新后的恢复 | `TX14a`（warmup 升 LR）与 `TX14b`（cosine 降 LR）+ scaler 均逐位恢复 | **PASS** |
| 11 | 原有 TX1–TX15 全部回归通过 | `tx1_tx15_fault_injection_results_r1.csv` **`15/15 PASS`**（含 `TX7` `23/24`） | **PASS** |
| 12 | Checkpoint 销毁、恢复和 FATAL 重启测试通过 | `checkpoint_restore_validation_r1.json` 28L 全项 `True` + T2 FATAL 恢复成功 | **PASS** |

## 7. 测试套件清单与停止声明

`test_execution_manifest_r1.csv` 全部 11 项套件耗时合计 `449.77 s`（含 `5,678` 行 R1 原型与测试代码）：`R1_ARCH_MAPPING_REG` (`0.46 s`)、`R4_FP32_VS_FP64_START_EQUIV` (`11.46 s`)、`R5_TX15_COVERAGE_INTEGRITY` (`3.36 s`)、`R6_TX13_TX14_PARTIAL_MUTATION` (`0.81 s`)、`R7_TX1_TX15_FULL_REGRESSION` (`2.52 s`)、`R8_CHECKPOINT_IDENTITY_RECOVERY` (`20.83 s`)、`R9_TRAINER_FAIL_PATHS_AND_420_TAIL` (`9.70 s`)、`R3_LLAMA24_4TASK_TRAIN_REG` (`14.51 s`)、`R2_QWEN28_4TASK_50STEP_REG` (`385.42 s`)、`R10_MEMORY_BUDGET_FINAL` (`0.00 s`)、`R11_AUDIT_CLOSURE_AND_CSV_SCHEMA` (`0.01 s`) — 全部 **PASS**。

**停止声明**：Phase 2.5.1-R1 审计修正与全量 CPU 回归已完成并提交至 `review/phase-2-2-temp`。本结论仅表明 CPU 原型审计修正完成，**不代表 GPU Pilot 已获准**。执行至此**立即停止**，等待独立审核；未下载任何模型权重或数据集，未启动 Kaggle T4，未修改生产代码或任何历史交付物。
