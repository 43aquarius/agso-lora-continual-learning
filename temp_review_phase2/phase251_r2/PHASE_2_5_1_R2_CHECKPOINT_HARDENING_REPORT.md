# Phase 2.5.1-R2 — Checkpoint 身份校验、RNG 原子性与配置完整性加固报告

**最终判定：`CPU_CHECKPOINT_HARDENING_COMPLETE_AWAITING_REVIEW`（`5/5` 测试套件 PASS，共 `90` 项专项用例 + 28L 完整销毁恢复回归全部通过，`14/14` 验收门槛全部满足；仅表明 checkpoint CPU 安全门禁更完整，**不代表** GPU Pilot 已获批准）**

> **阶段定位说明**：Phase 2.5.1-R2 为**定向 checkpoint 加固与专项 CPU 回归阶段**，并非全量 4-Task × 50-Step 重新训练阶段。所有 R2 结果均来自本次 `run_all_tests_r2.py` 的真实新鲜执行（总耗时 **`22.35 s`**），未复制任何 R1 历史测试结果。

## 1. Git 基线、保护边界与运行环境

| 核查项 | 基线 / 约束要求 | 实际状态 |
| :--- | :--- | :--- |
| 仓库与工作分支 | `43aquarius/agso-lora-continual-learning` / `review/phase-2-2-temp` | 一致 |
| 起始父提交（Phase 2.5.1-R1） | `ab40a3449efa499bf300d298c0b9715b33dcb0f3` | 一致（其父提交为 Phase 2.5.1 `a3533cdbcbc8f10ea5c0f30b51e77578550bb6cb`） |
| 远端受保护 `main` HEAD | `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f` | 未修改、未合并 |
| 生产文件 `train_loop4.py` | Blob SHA `9462f2c5aeb8509f52223ebb381a3fecaab4bab5` | **零修改**（SHA-256 `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87`） |
| 历史目录（Phase 2.3–2.5.1-R1） | 严格只读 | **零修改** |
| 允许改动路径 | 仅新增 `temp_review_phase2/phase251_r2/` | 全部为新增文件 |
| 算力与外部下载 | `GPU runs = 0`、`Kaggle Kernels = 0`、零外部下载 | 严格满足 |
| Checkpoint Schema 版本 | `CHECKPOINT_SCHEMA_VERSION = "1.2.0"` | 升级并强制校验 |
| CPU 运行环境 | Python `3.11.2` / PyTorch `2.15.0+cpu` / Transformers `5.26.0` / PEFT `0.22.0` / NumPy `2.1.3` / SciPy `1.15.2` | `Linux-6.12.105+-x86_64-with-glibc2.36`，`cpu_count=2`，`cuda_available=false` |

## 2. 三项核心加固与缺失 PEFT 配置修复

### 2.1 修复一：不可变 HF Revision 默认 fail-closed 强制（`test_checkpoint_identity_r2.py`）

- **移除宽松开关**：`save_task_checkpoint()` 与 `load_task_checkpoint()` 彻底移除 `require_immutable_hf_revision=False` 旁路参数，统一无条件调用单一策略函数 `validate_model_identity_policy(model_name, model_revision)`。
- **真实 HF 模型规则**：所有非合成模型名**必须**提供精确 40 位十六进制 commit SHA（`^[0-9a-fA-F]{40}$`）；`main`、`master`、`head`、`latest`、`default`、`dev`、`develop`、`nightly`、`trunk`、普通 tag（如 `release-2026-q4`）、语义版本 tag（如 `v1.0.0`）、39 位/41 位字符串、非十六进制 40 位字符串及空字符串均默认拒绝。
- **离线合成模型隔离**：`synthetic_random_init_no_download` **仅允许**配合显式合成命名空间前缀 `synthetic/` 或 `synthetic_`（如 `synthetic/qwen2-4l-tiny`、`synthetic_tiny_qwen2`）。真实 HF 模型（如 `Qwen/Qwen2.5-1.5B-Instruct`、`HuggingFaceTB/SmolLM2-1.7B-Instruct`、`myorg/synthetic-model`）借用 synthetic token 立即抛出 `CheckpointIdentityError`。
- **Trainer 入口继承**：`trainer.py` 中 `run_full_prototype_experiment()` 在 `checkpoint_dir is not None` 时于训练前即调用 `validate_model_identity_policy()`，且保存时直接调用默认强制的 `save_task_checkpoint()`，无任何内部关闭开关。
- **缺失 live PEFT config 禁止静默跳过（第 6.1 节）**：当 checkpoint 包含 `.lora_A.` / `.lora_B.` 参数而 live `extract_live_lora_config(model)` 返回 `None` 时，拒绝加载；除非调用方提供完整 4 键 `expected_lora_config`（`lora_r`、`lora_alpha`、`lora_dropout`、`target_modules`）且与 checkpoint 严格一致。
- **实测结果（`checkpoint_identity_matrix_r2.csv`）**：**`52/52` PASS**（`11` 个 `ALLOW`、`41` 个 `REJECT`），覆盖保存侧（20）、加载侧（20）、篡改/重签/不匹配（5）、Trainer 继承（3）与缺失 live PEFT config（4）；**全部 `41/41` 拒绝用例均验证 `zero_partial_adapter_write = True` 且 `rng_unchanged_on_reject = True`**。

### 2.2 修复二：RNG 隔离预验证与 Adapter + RNG 事务性提交/回滚（`test_rng_atomicity_r2.py`）

`load_task_checkpoint()` 重构为严格 12 步事务顺序：

1. 读取信封 → 校验 `schema_version == "1.2.0"` 与 SHA-256 摘要。
2. 反序列化 payload → 校验全部必选 payload / metric / hyperparam 键。
3. 统一策略校验调用方与 checkpoint 的 `model_name`、`model_revision`、`is_synthetic_model`。
4. 严格类型保持比对规范化 `model_config`。
5. 校验 LoRA 配置（缺失 live `peft_config` 时 fail-closed）。
6. 可选校验冻结基座权重流式 SHA-256 指纹。
7. 重建并校验 `FactoredAnchorBank`（`width <= 2r`）与 `SubspaceBank`。
8. 校验 adapter 键集合、`torch.float32` dtype、shape 与有限值。
9. **在写入任何 adapter 之前**，调用 `validate_rng_payload_isolated()`：
   - 仅允许 `full_rng_saved` 或 `deterministic_task_reseed`；
   - `full_rng_saved` 使用**隔离临时** `random.Random()`（校验 3-tuple、625-tuple 整型状态、round-trip 与 probe）及**隔离临时** `torch.Generator(device="cpu")`（校验 CPU、`torch.uint8`、1D 长度 `5056`、round-trip 与有限 probe），**绝不**触碰全局 RNG；
   - `deterministic_task_reseed` 强制固定 6 键 schema（`schema="deterministic_task_reseed_v1"`、`reseed_policy="explicit_task_level_seed"`、`seed`、`data_seed`、`completed_task_idx`、`bit_exact_stream_guaranteed=False`）。
10. 备份当前 live adapter 张量 **与** 当前全局 Python / PyTorch CPU RNG 状态。
11. 写入 adapter → 恢复目标 RNG（若 `restore_rng=True` 且 `full_rng_saved`） → 后置回读核验。
12. 任意异常（含 `BaseException`）：同时 best-effort 回滚**全部 adapter 与全部全局 RNG** 并逐位核验；若回滚自身失败，抛出 `FatalCheckpointLoadError`（`status = "FATAL_CHECKPOINT_LOAD"`）。

**实测结果（`rng_atomicity_validation_r2.json`）**：**`26/26` PASS**（全部 payload 级负测试均构造**合法重签 SHA-256 信封**，记录前后 Adapter / Python RNG / PyTorch CPU RNG 的 SHA-256 摘要）：

- `R2_NEG_01`–`R2_NEG_08d`（**15 项**隔离预验证拒绝）：未知 `rng_mode`、`rng_state=None`、缺 `python_random`、缺 `torch_cpu`、Python RNG 3 类非法状态（元组长度/版本号/MT 游标）、Torch RNG 错误 dtype（`int64`/`float32`）与错误 shape/长度（`(128,)`/`(1, 5056)`）、`deterministic_task_reseed` 4 类非法 schema — 全部抛 `CheckpointRNGError`，Adapter 与全局 RNG **100% 逐位未变**。
- `R2_NEG_09`（adapter `copy_` 第 10/224 张量中途抛 `RuntimeError`）：全部 224 个 adapter 与双 RNG **逐位恢复**。
- `R2_NEG_10a/10b/10c`（全部 224 个 adapter 写入后，分别在 `random.setstate` 后、`torch.set_rng_state` 后、以及 `KeyboardInterrupt` 注入异常）：全部 224 个 adapter 与双 RNG **逐位恢复**，且 `KeyboardInterrupt` 原样重抛。
- `R2_NEG_11`（回滚过程自身二次故障）：抛出 `FatalCheckpointLoadError`，`status = "FATAL_CHECKPOINT_LOAD"`，未误报成功。
- `R2_POS_12` & `R2_POS_13`：`deterministic_task_reseed`（`rng_restored_bit_exact=False`，全局 RNG 不动）与 `full_rng_saved`（adapter + 双 CPU RNG 逐位恢复）均返回 `LOAD_COMMITTED`。
- `LEGACY_C1`–`LEGACY_C4`：4 项历史损坏测试（`truncated`、`bad_sha256`、`missing_subspace_bases`、`invalid_anchor_width_gt_2r`）全部拒绝且 Adapter/RNG 逐位未变。

### 2.3 修复三：完整类型安全 Canonical Model Config（`test_model_config_integrity_r2.py`）

基于当前实装 `transformers 5.26.0` 中 `Qwen2Config` 与 `LlamaConfig` 的真实字段，采用**全量 `config.to_dict()` 减去显式 30 项非行为元数据键（`NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS`）**的规范化策略，并通过 `strict_typed_equal()` 保留 `bool` / `int` / `float` / `str` / `None` / `list` / `dict` 严格类型区分（`True != 1`、`0 != 0.0`、**禁止** `str()` 扁平化）：

- Live `Qwen2Config` 保留 **`24` 个行为键**（含 `attention_dropout`、`layer_types`、`rope_parameters`、`sliding_window`、`use_sliding_window`、`max_window_layers`、`num_key_value_heads`、`hidden_act`、`rms_norm_eps`、`tie_word_embeddings` 等）。
- Live `LlamaConfig` 保留 **`24` 个行为键**（含 `attention_dropout`、`attention_bias`、`mlp_bias`、`head_dim`、`pretraining_tp`、`rope_parameters` 等）。
- 排除的 30 项非行为元数据（如 `transformers_version`、`_name_or_path`、`use_cache`、`return_dict`、`output_attentions`、`output_hidden_states`、`id2label`、`label2id` 等）详见 `checkpoint_schema_r2.json` 与 `model_config_integrity_r2.json`。

**实测结果（`model_config_integrity_r2.json`）**：**`12/12` PASS**（全部 5 项必需配置变体均在真实 PEFT 模型上断言 LoRA rank、模块名与全部 A/B shape **100% 相同**，且全部在写入前拒绝、零部分写入）：

| 用例 | 变更字段 | 预期 / 实测 | 相同 LoRA shape | 实际 diff 键 |
| :--- | :--- | :---: | :---: | :--- |
| `POS_01_exact_match_qwen2` | 无（完全一致） | `ALLOW` / **PASS** | `True` | `[]` |
| `POS_02_non_behavioral_metadata_ignored` | `transformers_version`, `_name_or_path`, `use_cache` 等 | `ALLOW` / **PASS** | `True` | `[]` |
| `NEG_01_attention_dropout` | `0.0 -> 0.1` | `REJECT` / **PASS** | `True` | `['attention_dropout']` |
| `NEG_02_layer_types` | 首层 `full_attention -> sliding_attention`（同 `sliding_window=16`） | `REJECT` / **PASS** | `True` | `['layer_types']` |
| `NEG_03_rope_theta_in_rope_parameters` | `rope_theta: 10000.0 -> 500000.0` | `REJECT` / **PASS** | `True` | `['rope_parameters']` |
| `NEG_04_num_key_value_heads_same_vproj_shape` | `(heads=4,kv=2) -> (heads=8,kv=4)`（同 `v_proj=(32,64)`） | `REJECT` / **PASS** | `True` | `['num_attention_heads', 'num_key_value_heads']` |
| `NEG_05_hidden_act` | `silu -> gelu` | `REJECT` / **PASS** | `True` | `['hidden_act']` |
| `NEG_06_top_level_rope_theta_mismatch` | 顶层遗留 `rope_theta=500000.0`（重签） | `REJECT` / **PASS** | `True` | `['rope_theta']` |
| `NEG_07_type_int_vs_float_attention_dropout` | `0.0 (float) -> 0 (int)`（重签） | `REJECT` / **PASS** | `True` | 类型失配 |
| `NEG_08_type_int_vs_bool_tie_word_embeddings` | `False (bool) -> 0 (int)`（重签） | `REJECT` / **PASS** | `True` | 类型失配 |
| `POS_03` / `NEG_09`（Llama 4L） | 一致正例 / `attention_dropout: 0.0 -> 0.2` | **PASS** / **PASS** | `True` | `[]` / `['attention_dropout']` |

## 3. 28L Qwen2 销毁重载回归与 CSV Schema 校验

- **`checkpoint_restore_validation_r2.json`（`15.22 s`，PASS）**：28L Qwen2（`112` LoRA、`56` 中间层、FP32 Task 起点）`ckpt0 = 5,972,909 bytes`（`5.696 MiB`），`ckpt1 = 10,224,877 bytes`（`9.751 MiB`）；销毁原实例后以 `schema_version 1.2.0` 重载返回 `LOAD_COMMITTED`，`112` adapters、`56` anchors、`56` `SubspaceBank.bases`、`112` 重建 `prev_b_snapshots`、全部 metrics、CPU RNG 与基座指纹 **7/7 逐位一致**；Task 1 **`12/12`** step losses、最终 adapters 与 `56` 个 bases **逐位一致**；仅靠 Task 1 最终 LoRA A 重建在 **`56/56`** 模块失真；Task 2 第 4 步注入 FATAL 后从 Task 1 ckpt 重载重跑 `12` 步成功（`3` 锚点、`0` `FAIL_POSTCAST`）。
- **`csv_schema_validation_r2.json`（PASS）**：`checkpoint_identity_matrix_r2.csv`（`52 × 11`）与 `test_execution_manifest_r2.csv`（`5 × 5`）均 `0` 列数异常、`0` `DictReader` 错位。

## 4. 边界声明与测试覆盖四分法

- **RNG 恢复声明边界（第 6.2 节）**：当前**仅**支持 CPU Python `random` 与 PyTorch CPU RNG，仅证明同等 CPU 软硬件环境下的恢复行为；**不宣称** CUDA RNG 逐位恢复，亦未验证真实 CUDA `torch.amp.GradScaler` 溢出路径。未来 GPU checkpoint 须另行持久化 CUDA RNG（及任何额外随机源）。
- **Checkpoint 安全信任边界（第 6.3 节）**：SHA-256 envelope **仅用于检测意外损坏与截断，不是来源认证或数字签名机制**。因 `torch.load(..., weights_only=False)` 使用 Python pickle 反序列化，SHA-256 **不能**阻止恶意构造的不可信 checkpoint 执行任意代码；仅应加载受信任来源的文件。

| 分类 | 具体事项 |
| :--- | :--- |
| **测试已通过（R2 实测）** | 默认不可变 HF revision（`52/52`）；缺失 live `peft_config` fail-closed；隔离预验证 RNG 与事务回滚 + `FATAL_CHECKPOINT_LOAD` + 4 项旧损坏（`26/26`）；完整类型安全 canonical config 含 `attention_dropout` / `layer_types`（`12/12`）；28L 销毁重载 & T2 FATAL 恢复；`2/2` R2 CSV schema 校验。 |
| **尚未测试（本阶段范围外）** | 全量 4-Task × 50-Step 重训矩阵（已于 R1 `ab40a34` 新鲜实测，非 R2 范围）；密码学签名 / 不可信 pickle 沙箱或纯 `safetensors` 迁移。 |
| **测试运行环境限制** | 仅 2 核 CPU 本地容器、`hidden_size=64` 随机初始化微型模型、合成 token、`transformers 5.26.0` 单版本。 |
| **GPU 相关未测试事项** | CUDA RNG 状态保存与逐位恢复；真实 `torch.amp.GradScaler` 溢出/跳过；真实 Qwen2.5-1.5B / SmolLM2-1.7B 权重与在线 HF commit SHA 下载；Tesla T4 16 GiB 峰值 VRAM 与 PCIe D2H/H2D 延迟。 |

## 5. 十四项验收门槛逐条核验

| # | 验收门槛 | R2 实测证据 | 判定 |
| :---: | :--- | :--- | :---: |
| 1 | 真实 HF save/load 默认拒绝非 40 位 revision | `checkpoint_identity_matrix_r2.csv`（save/load/trainer 均无旁路） | **PASS** |
| 2 | Synthetic checkpoint 只能在明确 synthetic identity 下使用 synthetic token | `synthetic/` 与 `synthetic_` 允许；真实 HF 借用被拒 | **PASS** |
| 3 | R1 已有正常 checkpoint 恢复仍然逐位一致 | `checkpoint_restore_validation_r2.json` 7/7 逐位一致 | **PASS** |
| 4 | 未知 RNG mode 必须拒绝 | `R2_NEG_01_invalid_rng_mode` (`CheckpointRNGError`) | **PASS** |
| 5 | 不完整或非法 RNG state 必须在 Adapter 写入前拒绝 | `R2_NEG_02`–`R2_NEG_08d`（14 项重签 SHA 均预写拒绝） | **PASS** |
| 6 | Adapter 写入中途失败能恢复全部 Adapter | `R2_NEG_09_mid_adapter_copy_exception`（224 张量逐位恢复） | **PASS** |
| 7 | RNG 恢复失败能恢复 Adapter 与全局 RNG | `R2_NEG_10a/10b/10c`（含 `KeyboardInterrupt`）全部逐位恢复 | **PASS** |
| 8 | 所有拒绝路径都不能留下部分 Adapter 写入 | `41/41` 身份 + `23/23` RNG/损坏 + `9/9` 配置负例全为 `True` | **PASS** |
| 9 | `attention_dropout` 配置不一致必须拒绝 | `NEG_01_attention_dropout` + `NEG_09_llama_attention_dropout` | **PASS** |
| 10 | `layer_types` 配置不一致必须拒绝 | `NEG_02_layer_types`（同 `sliding_window=16`、同 LoRA shape） | **PASS** |
| 11 | 所有已有 checkpoint 4 项损坏拒绝测试继续通过 | `LEGACY_C1`–`LEGACY_C4` 全部拒绝且 Adapter/RNG 未变 | **PASS** |
| 12 | 旧的 R1 Task 销毁、重载和连续训练 bit-exact 测试继续通过 | `R2_S4_28L_DESTROY_RELOAD_REG` T1 `12/12` 逐位一致 | **PASS** |
| 13 | PEFT config 缺失不能静默绕过配置验证 | `MISSING_PEFT_CFG_*` 4 项（缺/不全/错 alpha 拒，完整匹配过） | **PASS** |
| 14 | 所有新 CSV schema 校验通过 | `csv_schema_validation_r2.json` **`2/2` PASS** | **PASS** |

## 6. 交付清单与停止声明

`temp_review_phase2/phase251_r2/` 包含全部 12 项必选交付物及 `checkpoint_schema_r2.json`、`csv_schema_validation_r2.json`、`tests/run_all_tests_r2.py` 与完整独立 `cpu_prototype/` 支持模块。`test_execution_manifest_r2.csv` 全部 5 套件耗时：`0.84 + 5.83 + 0.46 + 15.22 + 0.00 = 22.35 s`。

**停止声明**：Phase 2.5.1-R2 已完成并提交至 `review/phase-2-2-temp`。执行至此**立即停止**，等待独立审核；未下载真实模型权重、未启动 Kaggle T4、未进入 GPU Pilot、未修改生产代码或任何历史交付物。
