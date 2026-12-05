# Phase 2.5.1-R2.1 — Checkpoint 提交后原子性与 `pruned_heads` 配置闭环报告

**最终判定：`CPU_CHECKPOINT_ATOMICITY_CLOSURE_COMPLETE_AWAITING_REVIEW`（`exit_code = 0`，`7/7` 套件 PASS，共 `113` 项离散用例 + 28L 完整销毁重载回归全部新鲜通过，总耗时 `28.30 s`；仅关闭两项剩余 checkpoint 审核问题，**不代表** GPU Pilot 已获准）**

## 1. 任务范围与两项定向修复

本阶段为基于 Phase 2.5.1-R2（`2a64780c6bb81b6f86a215d22c53c1330367594a`）的小范围 CPU 定向补丁，仅修改 `temp_review_phase2/phase251_r2_1/cpu_prototype/checkpoint.py` 中的两处逻辑（其余 6 个 `cpu_prototype/` 模块与 R2 逐字节一致），**未修改**任何生产源码、受保护 `main`（`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`）或历史阶段文件（详见 `git_diff_and_boundary_verification_r2_1.md`）。

### 1.1 修复 A：将 `prev_b_snapshots` 重建与校验纳入原子事务

**原问题**：R2 中 `rebuild_and_verify_prev_b_snapshots(model)` 位于 `load_task_checkpoint()` 的 Adapter + RNG `try / except BaseException` 块之外，若该步抛错会留下已提交的 Adapter 与全局 RNG。

**修复实现**：

1. 将 `rebuild_and_verify_prev_b_snapshots(model)` 移入 `try / except BaseException` 事务提交块内部，位于 Adapter 写入、RNG 写入、Adapter 后置回读与 RNG 后置回读之后。
2. 在事务内新增严格完整性校验：返回对象必须为 `dict`；键集合必须精确等于 `{n for n in target_params if "lora_B" in n}`；每个张量必须为 `torch.float32`、shape 与对应 live `lora_B` 一致、全部有限（`torch.isfinite`）、且与已提交 `lora_B` 参数**逐位一致**（`torch.equal`）。
3. 事务块内任意异常（含 `RuntimeError`、`KeyboardInterrupt`、`SystemExit`）均触发全部 Adapter + Python RNG + PyTorch CPU RNG 逐位回滚，成功后**原样重抛**原异常；回滚失败则抛出 `FatalCheckpointLoadError`（`status = "FATAL_CHECKPOINT_LOAD"`）。
4. 事务块之外仅保留纯字典 `return { ... }` 语句，**零**可失败校验或函数调用。

**实测证据（`post_commit_atomicity_validation_r2_1.json`，`12/12` PASS，耗时 `2.26 s`，全部通过完整 `load_task_checkpoint()` 触发）**：

| 用例 | 触发方式 | 确认故障前已写入 Adapter+双RNG | 抛出异常 | Adapter(224) & 双CPU RNG 恢复 | 判定 |
| :--- | :--- | :---: | :--- | :---: | :---: |
| `PC_01_runtime_error_hook_in_prev_b` | `_inject_prev_b_rebuild_fault` | 是（回读之后） | `RuntimeError` | 逐位恢复 | **PASS** |
| `PC_02_monkeypatch_prev_b_runtime_error` | monkeypatch `rebuild_and_verify_prev_b_snapshots` | **`True / True / True`** | `RuntimeError` | 逐位恢复 | **PASS** |
| `PC_03_monkeypatch_prev_b_keyboard_interrupt` | 同上 | **`True / True / True`** | `KeyboardInterrupt` | 逐位恢复（原样重抛） | **PASS** |
| `PC_04_monkeypatch_prev_b_system_exit` | 同上 | **`True / True / True`** | `SystemExit(137)` | 逐位恢复（原样重抛） | **PASS** |
| `PC_05_double_fault_prev_b_and_rollback_FATAL` | `prev_b` 异常 + `_inject_rollback_fault` | **`True / True / True`** | `FatalCheckpointLoadError` | `FATAL_CHECKPOINT_LOAD` | **PASS** |
| `PC_06a`–`PC_06e`（5 项非法 `prev_b` 返回） | 缺键 / `float64` / 转置 shape / `NaN` / 值偏移 | **`True / True / True`** | `CheckpointCorruptionError` | 全部逐位恢复 | **PASS** |
| `PC_07_positive_load_prev_b_112_bit_exact` | 正常加载 | — | `NONE` (`LOAD_COMMITTED`) | `112/112` `lora_B` 逐位一致 | **PASS** |
| `PC_08_ast_zero_failable_ops_after_try_except` | `inspect` + `ast` 静态检查 | — | — | `trailing=['Return']`, `0` calls | **PASS** |

### 1.2 修复 B：从排除列表移除 `pruned_heads`

**原问题**：R2 中 `NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS`（原 `30` 项）误含 `"pruned_heads"`。

**修复实现**：将 `"pruned_heads"` 从 `NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS` 移除（现 **`29` 项**），并列入 `DOCUMENTED_KEY_BEHAVIORAL_CONFIG_FIELDS`，由 `canonicalize_model_config()` 自动作为行为配置保留与严格类型比对。

> **物理剪枝诚实声明**：在实装 `transformers 5.26.0` 中，`Qwen2Config(pruned_heads=...)` 与 `LlamaConfig(pruned_heads=...)` 在显式传入时会将 `pruned_heads` 写入 `config.to_dict()`（默认省略），但 `Qwen2ForCausalLM.__init__` / `LlamaForCausalLM.__init__` **不会**据此物理裁剪注意力投影矩阵。因此下列测试严格验证的是 **live PEFT `load_task_checkpoint()` 配置级保留与预写拒绝**（以及 `canonicalize_model_config()` 字典级规则），**不伪造**物理 head pruning 结构变化。

**实测证据（`pruned_heads_config_validation_r2_1.json`，`11/11` PASS，耗时 `0.28 s`）**：

- **3 项正例（`ALLOW`）**：完全相同的非空 `pruned_heads={0:[1], 2:[0,3]}`（`PH_POS_01`）、双方默认省略（`PH_POS_02`）、双方显式空字典 `{}`（`PH_POS_03`）。
- **7 项负例（`REJECT(CheckpointIdentityError)`，LoRA rank/模块名/全部 A/B shape 100% 相同，唯一 diff 键为 `['pruned_heads']`，全部验证零部分 Adapter 写入且 Python / PyTorch CPU RNG 未变）**：有值 vs 默认省略（`PH_NEG_01`）、同层不同 head 索引（`PH_NEG_02`）、不同层索引（`PH_NEG_03`）、不同 head 数量（`PH_NEG_04`）、非空 vs 空字典 `{}`（`PH_NEG_05`）、合法重签 SHA-256 篡改 `pruned_heads`（`PH_NEG_06`）、Llama 4L `pruned_heads` 不一致（`PH_NEG_07`）。
- **字典级规范化校验（`PH_DICT_08`）**：列表顺序差异（`[1,2]` vs `[2,1]`）、类型差异（`int 1` vs `float 1.0`）、空字典 `{}` vs 省略均被精确检出。

## 2. 完整测试执行清单与三类范围区分

所有 7 个套件均在本地 CPU（Python `3.11.2`、PyTorch `2.15.0+cpu`、Transformers `5.26.0`、PEFT `0.22.0`、`cuda_available=false`）由 `run_all_tests_r2_1.py` **本次实际新鲜执行**（总退出码 **`0`**，总耗时 **`28.30 s`**，完整原始日志见 `integration_test_r2_1.log`）：

| `test_id` | 类型 | 套件 | 退出码 | 耗时 (s) | 结果 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `R21_S1_POST_COMMIT_ATOMICITY` | **本阶段新增** | `test_post_commit_atomicity_r2_1` | `0` | `2.26` | **PASS**（`12/12`） |
| `R21_S2_PRUNED_HEADS_CONFIG` | **本阶段新增** | `test_pruned_heads_config_r2_1` | `0` | `0.28` | **PASS**（`11/11`） |
| `R21_S3_IDENTITY_AND_REVISION_REG` | **本阶段新鲜重跑 R2** | `test_checkpoint_identity_r2` | `0` | `0.76` | **PASS**（`52/52`） |
| `R21_S4_RNG_ATOMICITY_REG` | **本阶段新鲜重跑 R2** | `test_rng_atomicity_r2` | `0` | `6.13` | **PASS**（`26/26`） |
| `R21_S5_MODEL_CONFIG_INTEGRITY_REG` | **本阶段新鲜重跑 R2** | `test_model_config_integrity_r2` | `0` | `0.32` | **PASS**（`12/12`） |
| `R21_S6_28L_DESTROY_RELOAD_REG` | **本阶段新鲜重跑 R2** | `checkpoint_restore_28l` | `0` | `18.54` | **PASS**（`ckpt0=5.696 MiB`，T1 `12/12` exact，T2 FATAL 恢复） |
| `R21_S7_CSV_SCHEMA_VALIDATION` | **本阶段新增** | `csv_schema` | `0` | `0.00` | **PASS**（`2/2` RFC-4180 clean） |

**严格区分三类证据来源**：

1. **本阶段实际新执行的测试**：上述全部 `7/7` 套件（`23` 项 R2.1 新增用例 + `90` 项 R2 专项用例 + 28L 3-Task 销毁重载与 FATAL 恢复回归），均直接运行在打补丁后的 R2.1 `checkpoint.py` 上；**零份 R2 旧日志被直接复用**。
2. **复用的历史阶段结果（未在本小补丁重跑）**：Phase 2.5.1-R1（`ab40a3449efa499bf300d298c0b9715b33dcb0f3`）的全量 4-Task × 50-Step Qwen2-28L 五组训练矩阵（`848` 行、`30,340` 次激活、`0` `FAIL_POSTCAST`）、6L 3-Seed 不变量、TX1–TX15、`TX13/TX14` 真实变更后故障、以及真实 Trainer NaN/Inf 与 420 样本尾部窗口测试（因本补丁未改动 `tx_manager.py`、`trainer.py`、`m5_math.py`、`adamw_sync.py`、`model_adapter.py`）。
3. **仍未测试的 GPU / CUDA 与安全项**：CUDA RNG 状态保存与逐位恢复；真实 `torch.amp.GradScaler` 溢出/跳过；真实 Qwen2.5-1.5B / SmolLM2-1.7B 权重与在线 HF Hub commit SHA 下载；Tesla T4 16 GiB 峰值 VRAM 与 PCIe D2H/H2D 延迟；支持物理 `.prune_heads()` 架构的张量缩减验证；以及密码学数字签名 / 不可信 pickle 反序列化防护（SHA-256 仅防意外损坏）。

## 3. 交付物清单与停止声明

`temp_review_phase2/phase251_r2_1/` 包含全部 8 类必选交付物：主报告 `PHASE_2_5_1_R2_1_ATOMICITY_CLOSURE_REPORT.md`、独立 `cpu_prototype/`（含补丁版 `checkpoint.py`）、`tests/`（`test_post_commit_atomicity_r2_1.py`、`test_pruned_heads_config_r2_1.py`、3 个 R2 回归测试模块及 `run_all_tests_r2_1.py`）、原始日志 `integration_test_r2_1.log`、`post_commit_atomicity_validation_r2_1.json`、`pruned_heads_config_validation_r2_1.json`、执行清单 `test_execution_manifest_r2_1.csv`、`git_diff_and_boundary_verification_r2_1.md`、总结 `phase251_r2_1_summary.json` 以及 R2 回归重跑产出的配套 JSON/CSV。

**停止声明**：`GPU runs = 0`、`Kaggle Kernels = 0`、零外部下载、零生产代码修改。提交并推送至 `review/phase-2-2-temp` 后**立即停止**，等待独立审核；未进入 GPU Pilot，未合并至 `main`。
