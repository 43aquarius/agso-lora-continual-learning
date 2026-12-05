# Phase 2.5.1 — 独立 CPU 生产集成原型验证报告

**最终判定：`CPU_PROTOTYPE_COMPLETE_AWAITING_REVIEW`（8/8 测试套件全部 PASS，11/11 验收标准全部满足，等待独立审核；未进入 Phase 2.5.2 / GPU Pilot / 生产合并）**

## 1. 执行摘要与保护边界核查

Phase 2.5.1 在不修改任何生产代码、受保护分支或历史审核文件的前提下，在独立目录 `temp_review_phase2/phase251/` 中构建并实际运行了端到端 CPU 生产集成原型。该原型首次将 **AGSO 梯度投影、`b_reg` 正则、AdamW 实际更新、精确宽 $2r$ Factored M5 多锚点约束求解、FP32 安全裕度认证与写入回读、S1 / S3c / S3f 优化器状态策略、单模块选择性回滚、全步事务回滚、以及含 `SubspaceBank.bases` 的 Task 边界原子 Checkpoint** 纳入同一可运行事务状态机。

| 核查项 | 基线 / 约束要求 | 实际状态 |
| :--- | :--- | :--- |
| 仓库与工作分支 | `43aquarius/agso-lora-continual-learning` / `review/phase-2-2-temp` | 一致 |
| 起始父提交（Phase 2.5.0） | `b27a9fc8e977b840527b6f9a7fe6d271bab2c2a7` | 一致（其父提交为 Phase 2.4.4 `d0e2e485fe50129a6e12352fb73e6a614268267c`） |
| 受保护 `main` HEAD | `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f` | 未修改、未合并 |
| 生产训练文件 `train_loop4.py` | Blob SHA `9462f2c5aeb8509f52223ebb381a3fecaab4bab5` | **零修改**（SHA-256 `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87`） |
| 历史审核目录（Phase 2.3–2.5.0） | 严格只读 | **零修改** |
| 允许改动路径 | 仅新增 `temp_review_phase2/phase251/` | 全部为新增文件 |
| 算力与外部下载限制 | 禁止 GPU、Kaggle Kernel、权重/数据集下载 | `GPU runs = 0`，`Kaggle Kernels = 0`，**零外部下载** |
| 数值约束超参 | 保持 `gamma=1.5`、`max_margin_shift_ratio=0.05`、`max_margin_iters=8` 及原 `tol_rel` | 严格保持未放宽 |
| 总测试耗时与结果 | 实际运行全部 CPU 集成测试 | `411.33 s`，**`8/8` 套件 PASS** |

所有汇总数字均可直接从同目录原始交付文件（`phase251_summary.json`、`m5_cpu_integration_metrics.csv`、`tx1_tx9_fault_injection_results.csv`、`checkpoint_restore_validation.json`、`memory_budget_revised.json`、`csv_schema_validation.json`、`test_execution_manifest.csv`、`integration_test.log`）逐项复算。

## 2. CPU 运行环境与依赖版本

以下环境元数据直接摘自 `phase251_summary.json` 与 `integration_test.log`：

| 项目 | 实测值 |
| :--- | :--- |
| 执行平面 | `LOCAL_VM_CPU_ONLY`（`cuda_available = false`） |
| 操作系统与架构 | `Linux-6.12.105+-x86_64-with-glibc2.36` |
| CPU 线程配置 | `cpu_count = 2`，`torch_num_threads = 2` |
| Python | `3.11.2` |
| PyTorch | `2.15.0+cpu` |
| Transformers | `5.26.0` |
| PEFT | `0.22.0` |
| NumPy / SciPy | `2.1.3` / `1.15.2` |
| 浮点机器常量 | `eps_fp64 = 2.220446049250313e-16`、`eps_fp32 = 1.1920928955078125e-07`、`u_fp32_rn = 5.960464477539063e-08` |

## 3. 原型代码结构与测试套件清单

独立原型源码与可重复测试脚本共计 `9` 个 Python 文件、`4,174` 行：

| 文件路径（相对 `temp_review_phase2/phase251/`） | 行数 | 职责 |
| :--- | :---: | :--- |
| `cpu_prototype/__init__.py` | 54 | 包导出接口 |
| `cpu_prototype/m5_math.py` | 578 | 精确宽 $2r$ `FactoredAnchorBank`、可无损序列化 `SubspaceBank`、认证 FP32 内点裕度求解器、原始 `postcheck_diag` |
| `cpu_prototype/adamw_sync.py` | 245 | `S1_KEEP_ORIGINAL`、`S3c_PROJ_M_AB_EUCLID`、`S3f_JOINT_AB_PRECOND_WD` 策略与非负 `exp_avg_sq` 守护 |
| `cpu_prototype/model_adapter.py` | 245 | 随机初始化 `Qwen2ForCausalLM` / `LlamaForCausalLM` + PEFT FP32 LoRA 构造器与运行时动态模块发现 |
| `cpu_prototype/tx_manager.py` | 626 | 11 步事务管理器、单模块与全步回滚、TX7 best-effort 修复、`FATAL_CORRUPTED` 自锁与 Scheduler 规则 |
| `cpu_prototype/checkpoint.py` | 316 | SHA-256 信封、`fsync + os.replace` 原子写入、损坏拒绝与完整 Task 边界恢复 |
| `cpu_prototype/trainer.py` | 434 | 4-Task 连续训练循环、AGSO 投影、`b_reg`、NaN 梯度清理与尾部累积修正 |
| `tests/build_and_validate_csvs.py` | 330 | 修正版 RFC-4180 `production_training_callgraph.csv` 生成与自动化 CSV Schema 校验 |
| `tests/run_all_tests.py` | 1,346 | 端到端 CPU 集成测试主入口（一键复现全部产物与日志） |

`test_execution_manifest.csv` 记录的 8 项测试执行清单如下（`8/8 PASS`，合计 `411.33 s`）：

| `test_id` | 套件 | 状态 | 耗时 (s) | 关键结果摘要 |
| :--- | :--- | :---: | :---: | :--- |
| `T1_ARCH_MAPPING` | `model_adapter` | PASS | 0.36 | Qwen2 28L (112/56, mid `8..21`) 与 Llama 24L (96/48, mid `7..18`) 全部 7 项动态断言通过 |
| `T2_T3_QWEN28_4TASK_50STEP` | `trainer_m5_adamw` | PASS | 372.49 | 5 组 200 步（共享 50 步 T0 + 150 步 T1–T3）+ 9 组 3-Seed 不变量；`0` `FAIL_POSTCAST`；`S3f pred_wd=0.0` |
| `T4_LLAMA24_4TASK_TRAIN` | `trainer_cross_arch` | PASS | 14.01 | Llama 24L 4 Tasks（48 步），`act=1,063`，`0` `FAIL_POSTCAST`，`b_reg=96, agso=48, m5=48` |
| `T5_FAULT_INJECTION_TX1_TX15` | `tx_manager` | PASS | 3.63 | `15/15` PASS，含修复版 `TX7`（`23/24` 逐位恢复）、`KeyboardInterrupt`、`SystemExit`、56/56 Scheduler 规则 |
| `T6_PROD_LOOP_BUGS` | `trainer_fixes` | PASS | 0.20 | NaN break 泄漏修复（`24 -> 0`）；420 样本尾部 `4.0x` 缩放修复；`zero_grad` 默认 `set_to_none=True` |
| `T7_CHECKPOINT_AND_FATAL_RECOVERY` | `checkpoint` | PASS | 20.64 | 28L 销毁重载逐位一致；T1 `12/12` 逐位一致；T2 中途 FATAL 恢复；`4/4` 损坏拒绝 |
| `T8_MEMORY_BUDGET_REVISED` | `memory_audit` | PASS | 0.00 | Qwen2.5-1.5B 核心三项 `397.68 -> 419.78 MiB`（`+22.09 MiB`）；进程峰值 RSS `638.98 MiB` |
| `T9_CSV_SCHEMA_VALIDATION` | `csv_schema` | PASS | 0.01 | 重建 RFC-4180 `production_training_callgraph.csv`（`21×9`）；`4/4` CSV 通过 `csv.reader` + `csv.DictReader` |

## 4. Phase 2.5.0 独立审核五项修正落实情况

### 4.1 Task Checkpoint 状态完整性（补齐 `SubspaceBank.bases`）

生产代码中 `SubspaceBank.update_from_lora_a()` 将历史基底与新 LoRA A 拼接后再做 SVD（`combined = torch.cat([self.bases[module_name], new_vecs], dim=1)`），因此无法仅从最终 LoRA A 参数重建历史子空间。`checkpoint_schema.json`（`schema_version = "1.0.0"`）已将全部必选状态纳入 SHA-256 校验信封（`schema_version`、`payload_sha256`、`payload_bytes`）：

- 全部 16 项 `required_payload_keys`：`run_id`、`method`、`seed`、`data_seed`、`completed_task_idx`、`model_name`、`model_revision`、`model_config`、`hyperparams`、`adapter_state`、`factored_anchor_bank`、`subspace_bank`、`metrics`、`rng_mode`、`rng_state`、`optimizer_reset_note`。
- `subspace_bank` 完整保存 `energy_threshold`（`0.95`）、`max_basis_dim`（`64`）、逐模块 `bases` 与 `conflict_ratios`。
- `metrics` 完整保存 `zero_shot_acc`、`zero_shot_free`、`ho_init`、`ho_init_free`、`acc_matrix`、`free_matrix`、`task_losses`、`nan_detected`。
- `hyperparams` 完整保存 `lr`、`lora_r`、`lora_alpha`、`lora_dropout`、`target_modules`、`lambda_b`、`agso_tau`、`adamw_config`、`m5_config`。
- `model_revision`：离线合成原型记录 `synthetic_random_init_no_download`；真实 HuggingFace 模型恢复场景强制要求记录不可变 commit SHA。
- `prev_b_snapshots`：由恢复后的 FP32 `lora_B` 参数重建，并在测试中与保存前快照逐位核验一致。
- 优化器与调度器：`train_loop4.py` 在每个 Task 起始（`L410` 与 `L436`）均重新构造全新 AdamW 与 cosine warmup scheduler，因此 Task 边界恢复时重建全新实例与生产循环等价，且已在 `T7` 续训中获逐位一致实证。

### 4.2 修正 CPU 内存预算

Phase 2.5.0 报告的 `397.68 MiB` 遗漏了中间层 56 个模块的 Task 起点 A/B 快照（`22.09375 MiB` FP32 / `44.1875 MiB` FP64）。精确算术修正为：

$$265.125 + 132.5625 + 22.09375 = 419.78125\ \text{MiB}$$

按两位小数分别展示再相加为 `265.12 + 132.56 + 22.09 = 419.77 MiB`，直接对精确值四舍五入为 **`419.78 MiB`**（若 Task 起点直接常驻 FP64 则为 **`441.88 MiB`**）。完整常驻与瞬时峰值拆解见第 10 节。

### 4.3 修正 CSV 交付格式

Phase 2.5.0 历史文件 `temp_review_phase2/phase250/production_training_callgraph.csv` **保持只读未修改**。本阶段在 `temp_review_phase2/phase251/production_training_callgraph.csv` 中以严格 RFC-4180（`csv.QUOTE_ALL`）重新生成 `21` 行 × `9` 列标准 CSV，并通过自动化校验（详见第 11 节）。

### 4.4 修正 PyTorch `zero_grad` 默认参数描述

实测 `PyTorch 2.15.0+cpu` 中 `torch.optim.Optimizer.zero_grad` 的默认参数确为 `set_to_none=True`，而非默认填充零张量。原型中所有清理点均显式调用 `optimizer.zero_grad(set_to_none=True)` 并断言 `.grad is None`。同时独立保留了 NaN/Inf 早期 break 清理测试，证明修改默认参数描述**不能**自动消除未执行 `zero_grad` 的跨 Epoch 残留梯度（详见第 8 节）。

### 4.5 数值证明边界（严格三层区分）

原型保留 `gamma = 1.5`、`max_margin_shift_ratio = 0.05`、`max_margin_iters = 8` 及未放宽的原始容差：

$$\text{tol}_{\text{rel}} = \min\!\left(10^{-9},\ \max\!\left(10^{-12},\ 64 \cdot \varepsilon_{\text{FP64}} \cdot \sqrt{d_{\text{out}} d_{\text{in}}} \cdot \kappa_{\text{cancel}}\right)\right)$$

明确区分以下三层认识论地位，**在未对 FP64 运算保护项给出完整形式化证明前，不宣称整个浮点认证程序已获端到端形式化证明**：

1. **数学已证结论（IEEE-754 FP32 cast error bound）**：在无上溢前提下，基于三角不等式与 binary32 就近舍入到偶数（RN）单位舍入误差 $u_{32} = 2^{-24} \approx 5.960464 \times 10^{-8}$，对 $|\langle B_{\text{new}}(\operatorname{fp32}(A) - A), H_s \rangle|$ 的逐元素上界 `sum((u_32 * |A_fp64| + 0.5 * subnormal_fp32) * |G|)` 在数学上成立。
2. **数值工程启发式（FP64 运算保护项）**：`fp64_eval_guard`（按 `64 * eps_64 * sqrt(d_out * d_in) * ...` 缩放）用于吸收 FP64 矩阵乘/QR/内积计算中的舍入误差，属于稳健的数值工程设计，**不是**端到端形式化证明。
3. **最终权威运行时验收（FP32 写入回读 `postcheck_diag`）**：每次实际写入 FP32 LoRA 权重后必须强制回读并按原始未放宽的 `tol_rel` 检验；任何未通过回读检验的模块立即触发 `FAIL_POSTCAST` 与单模块回滚。

## 5. 微型 PEFT 架构配置与运行时动态模块映射

两类随机初始化模型均通过标准 `transformers` Config + `peft` FP32 LoRA（`lora_r=16`、`lora_alpha=32`、`lora_dropout=0.05`、`vocab_size=128`、目标模块 `q_proj, v_proj, up_proj, down_proj`）构造，**零外部权重下载**，并通过 `model.named_parameters()` 动态发现 A/B 配对（禁止硬编码 CSV 维度）。

| 架构项 | 模型 A：`Qwen2ForCausalLM` | 模型 B：`LlamaForCausalLM` |
| :--- | :---: | :---: |
| 总层数 `num_layers` | `28` | `24` |
| `hidden_size` / `intermediate_size` | `64` / `128` | `64` / `128` |
| `num_attention_heads` / `num_key_value_heads` | `4` / `2`（GQA） | `4` / `4`（MHA） |
| 总 LoRA 模块数 / 可训练张量数 | `112` / `224` | `96` / `192` |
| 中间层范围 / 层数 | `8..21` / `14` 层 | `7..18` / `12` 层 |
| M5 候选模块数 / 非中间层模块数 | `56` / `56` | `48` / `48` |
| 全部 LoRA 参数量 / 中间层 LoRA 参数量 | `272,384` / `136,192` | `245,760` / `122,880` |
| 全部 FP32 & 形状匹配 Config | `True` / `True` | `True` / `True` |

两类模型均通过全部 7 项动态断言：每个 A/B 配对唯一、A/B rank 一致、所有可训练参数均属 LoRA A/B、LoRA 参数全为 FP32、全部 M5 候选模块具备对应参数与锚点接口、无未识别模块或错误配对、实际 PEFT 参数 shape 与 `model.config` 一致。

> **范围限定**：本测试仅验证架构调用链与动态参数映射机制，**不代表**真实 1.5B/1.7B 预训练权重上的数值表现。

## 6. 完整 CPU 集成训练、三组交互与 AdamW 策略对比

### 6.1 实验设置与指标总账

28 层 Qwen2 主集成矩阵采用 **4 个合成 Task**（`samples_per_task = 400`、`seq_len = 12`、`vocab_size = 128`、`data_seed = 2510`、`batch_size = 4`、`grad_accum = 4`、`epochs = 2` → 每 Task 恰好 `50` 个 optimizer steps，`4` Tasks 共 `200` 步），优化配置为 `lr = 2e-4`、`weight_decay = 0.01`、`clip_grad_norm = 1.0`、`lambda_b = 0.05`、`agso_tau = -0.15`。5 组对比运行共享同一完成后的 Task 0 起点（`50` 步，耗时 `11.5 s`），再各自连续执行 Task 1–3（每组 `150` 个受约束步）。

`m5_cpu_integration_metrics.csv` 合计 **`848` 行 × `22` 列**（`50` 共享 T0 + `5 × 150` Qwen2 28L T1–T3 + `48` Llama 24L T0–T3）：

- 总 M5 激活次数：`sum(m5_activated) = 29,328`
- 总 `FAIL_POSTCAST`：**`0`**
- 总 `cap_rejections`：**`0`**
- 总 `single_mod_rollbacks`：**`0`**
- 总 `full_step_rollbacks`：**`0`**

### 6.2 Qwen2 28L 三组交互与三种 AdamW 策略实测结果（Task 1–3，各 150 步）

| `run_id` | 作用范围 (`b_reg` / `agso` / `m5`) | 策略 | M5 激活 | 反弹率 `hit/opp` | `pred_mom` / `pred_wd` / `pred_full` 违约率 | 最小回读 `min_c` | 最大裕度偏移 | 单步均时 (ms) | T1–T3 耗时 (s) | T3 末步 Loss |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `q28_pure_m5_s1` | `0 / 0 / 56` | `S1` | `6,581` | `6,192/6,448` (`96.03%`) | `—` | `6.0826e-07` | `0.0056643` | `306.86` | `47.46` | `4.72012` |
| `q28_breg_m5_s1` | `112 / 0 / 56` | `S1` | `5,997` | `5,471/5,887` (`92.93%`) | `—` | `7.5640e-07` | `0.0072674` | `348.00` | `53.69` | `4.74597` |
| `q28_agso_breg_m5_s1`* | `112 / 56 / 56` | `S1` | `6,046` | `5,521/5,936` (`93.01%`) | `0.9995` / `0.9998` / `0.9998` | `7.3898e-07` | `0.0071611` | `725.65`* | `112.95`* | `4.74657` |
| `q28_agso_breg_m5_s3c` | `112 / 56 / 56` | `S3c` | `4,079` | `2,292/3,964` (`57.82%`) | `0.3254` / `0.3264` / `0.3262` | `1.2334e-06` | `0.0095369` | `372.07` | `58.99` | `4.75512` |
| `q28_agso_breg_m5_s3f` | `112 / 56 / 56` | `S3f` | `5,562` | `4,570/5,434` (`84.10%`) | `0.0000` / `0.0000` / `0.6704` | `9.6010e-07` | `0.0085294` | `387.95` | `61.99` | `4.75443` |

> *\*计时说明*：`q28_agso_breg_m5_s1` 是 5 组中**唯一**开启 `track_tracemalloc=True` 的旗舰运行（用于采集 `tracemalloc_peak_mb = 1.874 MiB` 并避免 5 组全部承受约 2× Python 内存追踪开销）。因此其 `725.65 ms/step`（`112.95 s`）反映的是开启 `tracemalloc` 后的开销，而非 AGSO 本身比 `b_reg` 慢一倍；未开 `tracemalloc` 的 `s3c`（`372.07 ms`）与 `s3f`（`387.95 ms`）已包含完整 AGSO + `b_reg` + M5。

**三组交互验证结论**：

- **作用范围隔离精确**：`b_reg` 仅作用于全部 `112` 个 LoRA B；AGSO 梯度投影仅作用于中间层 `56` 个 LoRA A 梯度；M5 仅约束中间层 `56` 个有效权重更新（最大锚点宽度严格为 `2r = 32`）。
- **无过度约束或异常不可行**：叠加 `b_reg` 后 M5 激活从 `6,581` 降至 `5,997`；继续叠加 AGSO 为 `6,046`；全部 5 组最大 `margin_shift_ratio` 为 `0.0095369`（远低于 `0.05` 上限），`fail_postcast = 0`、`cap_rejections = 0`。

**AdamW 状态策略认识论边界与不变量**：

- **`S1_KEEP_ORIGINAL`（默认基线）**：不修改 `exp_avg` 或 `exp_avg_sq`，零新梯度一阶预测违约率高达 `0.9998`，实际反弹率 `93.01%`（由下步 M5 再次约束）。
- **`S3c_PROJ_M_AB_EUCLID`（仅经验性对照）**：欧氏投影 `exp_avg` 将本合成任务反弹率压低至 `57.82%`、激活降至 `4,079`，但 `pred_mom = 0.3254` / `pred_wd = 0.3264`，**不具备理论可行性保证，严禁写成理论保证**。
- **`S3f_JOINT_AB_PRECOND_WD`（受限一阶保证）**：仅保证在**零新梯度**条件下的**一阶动量 + weight decay** 线性项满足约束（实测 `pred_mom = 0.0`、`pred_wd = 0.0`）；一旦计入**双线性项 `dB @ dA`**，预测违约率即升至 `0.6704`，叠加未来真实新梯度 $g_{t+1}$ 后实际反弹率为 `84.10%`。
- **优化器状态安全**：`S3c/S3f` 均**不对 `exp_avg_sq` 做线性投影**，全程保持 `exp_avg_sq >= 0`；写入失败时按 `TX3` 完整恢复原始 optimizer state；动量同步仅作用于后续 step，绝不冒充当前参数更新已被重新认证。
- **Loss 免责声明**：上述 `t3_last_loss`（`4.72–4.76`）来自 `vocab_size=128` 合成随机 token 与随机初始化微型模型（$\ln 128 \approx 4.852$），**不得**解释为真实模型学习效果或策略优劣排序。

### 6.3 多种子不变量复验与 24L Llama 跨架构训练

因 28L Qwen2 单次全矩阵运行耗时约 `346.6 s`（含共享 T0 `11.5 s` + 5 组 T1–T3 合计 `335.08 s`；连同 3-Seed 套件共 `372.49 s`），完整 5 组 200 步矩阵限定在单种子上执行，并补充了 **6 层 Qwen2 三种子（`101, 202, 303`）× 三策略（`9` 次运行，`3 Tasks × 96 samples, seq_len=10, bs=4, ga=4, epochs=2`）** 独立不变量复验：

| Seed | `S1` 激活 | `S3c` 激活 | `S3f` 激活 | `fail_postcast` | `S3f pred_wd_viol` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `101` | `288` | `155` | `253` | `0 / 0 / 0` | `0` |
| `202` | `275` | `145` | `244` | `0 / 0 / 0` | `0` |
| `303` | `290` | `147` | `245` | `0 / 0 / 0` | `0` |
| **合计** | **`853`** | **`447`** | **`742`** | **`0`（总激活 `2,042`）** | **`0`（9/9 PASS）** |

**跨架构 24 层 Llama（SmolLM2 架构）集成训练**：`4 Tasks × 12 opt steps = 48` 步（`96 samples, seq_len=12, bs=4, ga=4, epochs=2, data_seed=3510`），耗时 `14.0 s`，`m5_activated = 1,063`，`fail_postcast = 0`，作用域精确匹配 `b_reg = 96`、`agso = 48`、`m5 = 48`，AnchorBank `7,864,320 bytes`（`7.5000 MiB`），SubspaceBank `221,440 bytes`（`0.2112 MiB`）。

## 7. 事务状态机、TX7 强制修复与 TX1–TX15 故障注入结果

### 7.1 候选事务顺序与 Scheduler 锁定规则

所有状态变更均由 `tx_manager.py` 严格按 11 步执行：`PREPARE` → `SNAPSHOT` → `optimizer.step()` → `M5 solve` → `FP32 writeback` → `FP32 readback` → `postcheck` → `optional AdamW state sync` → `scheduler.step()` → `commit` → `optimizer.zero_grad(set_to_none=True)`。

Scheduler 推进规则锁定并实测验证如下：

1. **全步回滚**（`TX4–TX6, TX13–TX14`）：Scheduler 恢复至快照状态，**不推进**。
2. **部分提交 + 选择性单模块回滚**（含 `TX15` 中 **56/56 中间层全部回滚、但 56 个非中间层仍提交更新**）：因仍有参数提交，Scheduler **推进 1 次**。
3. **全量恢复**（`optimizer.step()` 后所有在册模块均被回滚，`non_mid = []`）：Scheduler **保持不推进**。

### 7.2 TX7 修复前后对比（消除 Phase 2.4.4 空真断言）

| 对比维度 | Phase 2.4.4 旧版 TX7 | Phase 2.5.1 修复版 `TX7_SINGLE_ROLLBACK_FAIL_FIXED` |
| :--- | :--- | :--- |
| 触发故障模块 | 单模块回滚抛出异常（24 模块夹具） | `base_model.model.model.layers.1.mlp.down_proj` 回滚异常 |
| 其余 23 模块行为 | 提前中止，**`0/24`** 恢复 | 对剩余所有非损坏模块执行 best-effort 回滚，**`23/24` 逐位恢复** |
| 损坏模块标记 | 未显式隔离 | 记入 `corrupted_module_ids`，断言**不被误标为已恢复** |
| 断言有效性 | `non_corrupted_ok` 对空集合呈空真（vacuous `True`） | 显式断言 `restored_count == 23` 且 `23/23` 逐位一致 |
| Scheduler / Scaler | 未完整核验 | 尽力恢复并逐位断言 `scheduler_restored = True, scaler_restored = True` |
| FATAL 锁存与 Step N+1 | 依赖外部调用方判断 | 管理器**自身**锁存 `FATAL_CORRUPTED`（`manager_healthy = False`），`execute_step()` 直接拒绝 Step N+1 |

### 7.3 全部 TX1–TX15 故障注入结果（`15/15 PASS`）

数据逐行核对自 `tx1_tx9_fault_injection_results.csv`（`TX1–TX14` 为 24 模块夹具，`TX15` 为 28L Qwen2 112 模块夹具；全部场景 `grads_cleared = True`、`non_corrupted_bit_exact = True`、`pass = True`）：

| 场景 | 抛出异常 | 故障后事务状态 | 恢复计数 | `sched/scaler` 恢复 | Step N+1 | 关键细节 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `TX1_SOLVER_RUNTIME_ERROR` | `NONE` | `PARTIAL_COMMIT_CLEAN_ROLLBACK` | `1/24` | `F / F` | 成功 | `EXCEPTION_ROLLED_BACK` |
| `TX2_FP32_COPY_EXCEPTION` | `NONE` | `PARTIAL_COMMIT_CLEAN_ROLLBACK` | `1/24` | `F / F` | 成功 | `EXCEPTION_ROLLED_BACK` |
| `TX3_ADAMW_STATE_SYNC_EXCEPTION` | `NONE` | `PARTIAL_COMMIT_CLEAN_ROLLBACK` | `1/24` | `F / F` | 成功 | 恢复原 AdamW `exp_avg/exp_avg_sq` |
| `TX4_KEYBOARD_INTERRUPT_MID_STEP` | `KeyboardInterrupt` | `CLEAN_STEP_ROLLBACK` | `24/24` | `T / T` | 成功 | 原样重抛 `KeyboardInterrupt` |
| `TX5_SYSTEM_EXIT_MID_STEP` | `SystemExit` | `CLEAN_STEP_ROLLBACK` | `24/24` | `T / T` | 成功 | 原样重抛 `SystemExit` |
| `TX6_MID_LOOP_RUNTIME_ERROR` | `NONE` | `CLEAN_STEP_ROLLBACK` | `24/24` | `T / T` | 成功 | 全步干净回滚 |
| **`TX7_SINGLE_ROLLBACK_FAIL_FIXED`** | `FatalTransactionError` | `FATAL_CORRUPTED` | **`23/24`** | `T / T` | **阻断** | 1 损坏模块隔离，23/23 逐位一致 |
| `TX8_MULTI_MOD_PARTIAL_RB_FAIL` | `FatalTransactionError` | `FATAL_CORRUPTED` | `22/24` | `T / T` | **阻断** | 2 损坏模块（`l1.q_proj; l2.up_proj`）隔离 |
| `TX9_SIGINT_DURING_ROLLBACK` | `KeyboardInterrupt` | `FATAL_CORRUPTED` | `23/24` | `T / T` | **阻断** | 回滚期 SIGINT 仍完成 23/24 并原样重抛 |
| `TX10_RANK_ZERO_FAIL_RANK` | `NONE` | `PARTIAL_COMMIT_CLEAN_ROLLBACK` | `1/24` | `F / F` | 成功 | `FAIL_RANK (SVD_RANK_ZERO)` |
| `TX11_MARGIN_CAP_REJECTED` | `NONE` | `PARTIAL_COMMIT_CLEAN_ROLLBACK` | `1/24` | `F / F` | 成功 | `MARGIN_EXCESS_PERTURBATION` |
| `TX12_READBACK_FAIL_POSTCAST` | `NONE` | `PARTIAL_COMMIT_CLEAN_ROLLBACK` | `1/24` | `F / F` | 成功 | `FAIL_POSTCAST` 真实回读拦截 |
| `TX13_OPTIMIZER_STEP_EXCEPTION` | `NONE` | `CLEAN_STEP_ROLLBACK` | `24/24` | `T / T` | 成功 | `optimizer.step()` 异常全回滚 |
| `TX14_SCHEDULER_STEP_EXCEPTION` | `NONE` | `CLEAN_STEP_ROLLBACK` | `24/24` | `T / T` | 成功 | `scheduler.step()` 异常全回滚 |
| `TX15_ALL_56_MID_RB_SCHED_RULE` | `NONE` | `PARTIAL_COMMIT_CLEAN_ROLLBACK` | `56/112` | `F / F` | 成功 | 56 非中间层提交→推进1次；全恢复→不推进 |

## 8. 生产循环缺陷复现与独立原型修复验证

本节修复**仅在独立原型中验证，未修改生产文件 `train_loop4.py`**：

1. **NaN/Inf 早期 `break` 跨 Epoch 梯度泄漏**：模拟多个 micro-batch 已执行 `backward()` 后某 micro-batch 出现 NaN 并提前 `break`。未修补路径残留 **`24` 个未清零梯度张量**进入下一 Epoch；修补路径在退出前显式调用 `optimizer.zero_grad(set_to_none=True)`，残留梯度降为 **`0`**，所有 `.grad is None`，下一 Epoch 与无故障洁净起点**逐位一致**。
2. **420 样本尾部累积缩放差异**：模拟 `n_samples = 420`、`batch_size = 4`、`grad_accum = 4`，共 `ceil(420/4) = 105` 个 micro-batches，拆分为 `26` 个完整窗口（各 4 micro-batches）+ **`1` 个尾部窗口（仅 `1` 个 micro-batch）**。当前生产源码无条件执行 `loss / 4`，将尾部梯度缩小 4 倍；原型按 `loss / actual_win_len`（此处 `loss / 1`）缩放。实测修正版与生产版尾部梯度范数比值为 **`4.000000`**（`max_err = 0.00e+00`）。

## 9. Task 边界 Checkpoint 完整恢复与 Task 2 FATAL 演练

测试对象为 28 层 Qwen2（`112` LoRA 模块、`56` 中间层、`3 Tasks × 96 samples, seq_len=10, bs=4, ga=4, epochs=2, data_seed=25170`，每 Task `12` 步）。结果核对自 `checkpoint_restore_validation.json`：

- **文件体积**：Task 0 Checkpoint `5,975,277 bytes`（**`5.698 MiB`**）；Task 1 Checkpoint `10,226,925 bytes`（`9.753 MiB`）。
- **完全销毁与重建后逐位核验（6/6 `True`）**：销毁原模型、optimizer、scheduler、`SubspaceBank` 与 `FactoredAnchorBank`，新建模型实例并重载后，`112` 组 adapter 参数、`56` 组 `FactoredAnchorBank`、`56` 组 `SubspaceBank.bases`（含 `energy_threshold` 与 `max_basis_dim`）、由 `lora_B` 重建的 `112` 组 `prev_b_snapshots`、全部 locked metrics、以及 RNG 状态均**逐位一致**。
- **`SubspaceBank.bases` 不可省略的实证**：在 Task 1 结束后，对比真实 `SubspaceBank.bases` 与仅从 Task 1 最终 LoRA A 参数重新 SVD 重建的基底，**`56/56` 个中间层模块全部存在差异**。
- **Task 1 续训对比（`full_rng_saved` 模式）**：与不中断连续训练相比，Task 1 **`12/12` 个 step loss、最终 adapters、以及全部 `56` 个 `SubspaceBank.bases` 全部逐位一致**。
- **三类恢复保证的明确区分**：
  - *模型与学习状态恢复正确*：两种 RNG 模式均保证（adapter、anchor bank、subspace bank、`prev_b_snapshots`、metrics 全部逐位一致）。
  - *随机流逐位一致恢复*：**仅 `full_rng_saved` 模式保证**（保存 `random.getstate()` + `torch.get_rng_state()`）。
  - *训练轨迹统计一致*：`deterministic_task_reseed` 模式不保存实时 RNG 流，代码与 JSON 中显式标注 `deterministic_task_reseed_claims_bit_exact = false`，**不宣称**对未重新设种的随机流逐位复现。
- **Task 2 中途 `FATAL_CORRUPTED` 演练**：在 Task 2 第 `4` 步注入 FATAL 故障 → 确认异常抛出且管理器锁存不健康状态 → 丢弃损坏实例 → 从 Task 1 Checkpoint 重载 → 成功重跑完整 Task 2（`12` 步，最终 `3` 组锚点，`0` `FAIL_POSTCAST`，新管理器 `healthy = True`）。
- **损坏 Checkpoint 拒绝测试（`4/4 True`）**：截断文件（`truncated`）、篡改 SHA-256（`bad_sha256`）、缺失 `SubspaceBank.bases`（`missing_subspace_bases`）、非法锚点宽度 `> 2r`（`invalid_anchor_width_gt_2r`）均被严格拒绝。

## 10. 修正版内存预算与实测统计

单位统一为 **MiB（$1\ \text{MiB} = 1,048,576\ \text{bytes}$）**，全部数据核对自 `memory_budget_revised.json`。

### 10.1 微型 CPU 模型实测内存（Qwen2 28L & Llama 24L，`hidden=64`）

| 实测项 | 字节数 (bytes) | 体积 (MiB) |
| :--- | :---: | :---: |
| Python 进程峰值 RSS（整个测试套件） | — | `638.98` |
| `q28_agso_breg_m5_s1` `tracemalloc` 单步峰值 | — | `1.874` |
| Qwen2 28L Adapter FP32 (`272,384` 参数) | `1,089,536` | `1.0391` |
| Qwen2 28L AnchorBank 4-Task FP64 (`2r=32`) | `8,716,288` | `8.3125` |
| Qwen2 28L SubspaceBank (`56` 模块 FP32) | `255,488` | `0.2437` |
| Qwen2 28L `prev_b_snapshots` (`112` 模块 FP32) | `516,096` | `0.4922` |
| Qwen2 28L 单步事务快照（参数 + AdamW m/v） | `3,269,504` | `3.1180` |
| Qwen2 28L Task 起点快照（中间层 `56` 模块 FP64） | `1,089,536` | `1.0391` |
| Llama 24L AnchorBank 4-Task FP64 / SubspaceBank (`48` 模块) | `7,864,320` / `221,440` | `7.5000` / `0.2112` |

### 10.2 真实模型维度架构估算（`ESTIMATED_FROM_ARCH`，零权重下载）

| 内存项 | `Qwen2.5-1.5B-Instruct`（`11,583,488` 全 / `5,791,744` 中） | `SmolLM2-1.7B-Instruct`（假定 MHA `d_kv=2048`，`11,010,048` / `5,505,024`） |
| :--- | :---: | :---: |
| 3 组历史锚点（FP64，宽 `2r=32`） | `265.12`（精确 `265.125`；5 组 `441.88`） | `252.00`（5 组 `420.00`） |
| 全部 LoRA 参数 + AdamW `m/v` 快照（FP32） | `132.56`（`44.19 + 88.38`，精确 `132.5625`） | `126.00`（`42.00 + 84.00`） |
| **补齐项**：中间层 Task 起点 A/B 快照 | **`22.09`** FP32（精确 `22.09375`） / `44.19` FP64 | **`21.00`** FP32 / `42.00` FP64 |
| **核心三项合计（FP32 起点 / FP64 起点）** | **`419.78`**（旧 `397.68`；两小数和 `419.77`） / **`441.88`** | **`399.00`** / **`420.00`** |
| `SubspaceBank.bases`（FP32，`k=48` / `k=64` 上限） | `34.78` / `46.38` | `31.50` / `42.00` |
| `prev_b_snapshots`（全部模块 FP32） | `21.00` | `21.00` |
| **完整常驻最坏合计（`k=64`，FP32 起点）** | **`487.16`** | **`462.00`** |
| 瞬时：M5 单模块 FP64 求解工作区 | `12.031` | `11.00` |
| 瞬时：CPU/GPU 传输缓冲（单模块 / 全中间层 FP32） | `1.094` / `22.09` | `1.00` / `21.00` |
| 瞬时：Task Checkpoint 载荷（`k=48`）/ 序列化临时峰值 | `344.09` / `688.19` | `325.50` / `651.00` |
| **稳态常驻 + Checkpoint 序列化联合峰值** | **`1,175.34`** | **`1,113.00`** |

> **严禁性能外推**：微型 CPU 模型（`hidden=64`）的单步耗时（`306.86–387.95 ms`）受 Python/框架调度主导，**严禁**线性外推为真实 1.5B/1.7B 模型（如 `8960 × 1536` MLP 投影矩阵）在 Tesla T4 GPU 上的运行速度或显存占用。

## 11. CSV Schema 自动化校验结果

所有 Phase 2.5.1 生成的 CSV 均通过 `csv.reader` 与 `csv.DictReader` 双重校验（`4/4 PASS`，`0` 列数异常、`0` `None` 额外键、`0` `None` 缺失值、无重复/空表头）：

| 文件 | 表头列数 | 数据行数 | 列数异常行 | `DictReader` 错位 | 状态 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `m5_cpu_integration_metrics.csv` | `22` | `848` | `0` | `0` | **PASS** |
| `production_training_callgraph.csv`（Phase 2.5.1 修正版） | `9` | `21` | `0` | `0` | **PASS** |
| `test_execution_manifest.csv` | `5` | `8` | `0` | `0` | **PASS** |
| `tx1_tx9_fault_injection_results.csv` | `16` | `15` | `0` | `0` | **PASS** |
| *对照（只读未改）*：`phase250/production_training_callgraph.csv` | `9` | `21` | **`10`** | **`10`** | *历史缺陷留存* |

只读核查确认 Phase 2.5.0 旧版 `production_training_callgraph.csv` 的 10 个异常数据行（1-based 数据行号及实测列数）为：`4 (16列), 5 (14列), 7 (12列), 9 (10列), 10 (13列), 11 (10列), 15 (12列), 16 (11列), 17 (11列), 20 (10列)`，原文件保持原封不动。

## 12. 尚未验证的 GPU 与真实模型问题

以下事项超出本阶段 CPU 原型边界，**均标注为 `NOT_TESTED`**，须留待独立审核批准后的后续阶段实测：

1. **Tesla T4 16 GB 真实峰值 VRAM**：FP16 autocast 前向/反向激活值与 LoRA FP32 权重共存时的真实显存水位。
2. **PyTorch CUDA Caching Allocator 碎片化**：跨 Task 重建 AdamW、AnchorBank 增长与长序列微批引发的显存碎片。
3. **PCIe 3.0 D2H / H2D 同步延迟**：FP32 LoRA 权重、AdamW `m/v` 状态及回读验证在真实 GPU–CPU 间的传输耗时。
4. **真实大矩阵 FP64 薄 SVD / QR 开销**：`Qwen2.5-1.5B`（`8960 × 1536`）与 `SmolLM2-1.7B` 在 CPU 或 T4（FP64 吞吐受限）上的实际 wall-clock 耗时。
5. **真实 `model.config` 维度核验**：特别是 `SmolLM2-1.7B-Instruct` 的 `num_key_value_heads`（当前按 MHA `d_kv=2048` 估算）须通过在线/本地真实配置确认。
6. **真实数据集与预训练权重下的持续学习精度**：遗忘率、前向迁移、真实 `GradScaler` 动态 `loss_scale` 溢出交互，以及真实权重下的 `margin_shift_ratio` 与 `FAIL_POSTCAST` 分布。
7. **FP64 运算保护项的完整形式化误差分析**：当前仍为工程启发式 + FP32 回读兜底。

## 13. 十一项测试验收标准逐条核验

| # | 验收标准 | 实测证据 | 判定 |
| :---: | :--- | :--- | :---: |
| 1 | 两类微型 PEFT 架构运行时模块映射均通过 | `T1_ARCH_MAPPING`：Qwen2 28L (`112/56`) & Llama 24L (`96/48`) 7/7 断言通过 | **PASS** |
| 2 | 完成真实 CPU forward/backward/AdamW/M5/scheduler 连续训练 | `T2_T3`（5 组 × 200 步 + 9 组 3-Seed）& `T4`（48 步），共 `848` 步记录 | **PASS** |
| 3 | M5 多锚点约束和 FP32 readback 检查通过 | `29,328` 次主矩阵激活 + `2,042` 次 3-Seed 激活，**`0` `FAIL_POSTCAST`**，原 `tol_rel` 未放宽 | **PASS** |
| 4 | S1/S3c/S3f 状态策略未破坏 optimizer state | `exp_avg_sq` 严禁投影且全程非负；`TX3` 写入失败完整恢复；`S3f pred_wd=0.0` | **PASS** |
| 5 | TX1–TX9 全部通过，包括修复后的 TX7 | `T5`：`TX1–TX15` 全部 **`15/15 PASS`**，`TX7` `23/24` 逐位恢复且消除空真断言 | **PASS** |
| 6 | Checkpoint 销毁后重载并成功继续训练 | `T7`：28L 销毁重建逐位一致；T1 `12/12` loss/权重逐位一致；T2 中途 FATAL 恢复成功 | **PASS** |
| 7 | `SubspaceBank` 历史 basis 恢复正确 | `56/56` 基底逐位一致；并实证仅靠最终 LoRA A 重建在 `56/56` 模块上全部失真 | **PASS** |
| 8 | NaN/Inf 和尾部 gradient accumulation 测试通过 | `T6`：NaN 残留 `24 -> 0`；420 样本尾部梯度比 `4.000000` (`max_err=0.00e+00`) | **PASS** |
| 9 | CSV schema 检查全部通过 | `T9`：`4/4` Phase 2.5.1 CSV 零错位、零异常列 | **PASS** |
| 10 | 无未处理的 FATAL 后 Step N+1 执行 | `TX7/TX8/TX9` 均由管理器自锁 `FATAL_CORRUPTED` 并直接拒绝 Step N+1 | **PASS** |
| 11 | 没有修改任何生产文件 | `train_loop4.py` Blob SHA `9462f2c5aeb8509f52223ebb381a3fecaab4bab5` 零修改；`main` 与历史目录零改动 | **PASS** |

## 14. 交付文件清单与停止声明

`temp_review_phase2/phase251/` 包含全部 12 项必选交付物及 1 项机器汇总 JSON（`phase251_summary.json`）：

1. `PHASE_2_5_1_CPU_INTEGRATION_PROTOTYPE_REPORT.md`（本报告）
2. `cpu_prototype/`（7 个独立原型模块）
3. `tests/`（2 个可重复测试与校验脚本）
4. `test_execution_manifest.csv`
5. `tx1_tx9_fault_injection_results.csv`
6. `checkpoint_schema.json`
7. `checkpoint_restore_validation.json`
8. `m5_cpu_integration_metrics.csv`
9. `memory_budget_revised.json`
10. `production_training_callgraph.csv`（RFC-4180 修正版）
11. `csv_schema_validation.json`
12. `integration_test.log`
13. `phase251_summary.json`（附加机器可读汇总）

**停止声明**：Phase 2.5.1 CPU 集成原型已全部完成并提交至 `review/phase-2-2-temp`。执行至此**立即停止**，等待独立审核决定；未启动任何 GPU Pilot、真实权重下载、正式实验或生产代码合并。
