# 模型结构与运行环境版本兼容性加固报告 (`MODEL_COMPATIBILITY_REMEDIATION.md`)

- **状态**：`VERSION_GATE_IMPLEMENTED_CPU_TESTED`（**未下载真实模型权重；真实 `1.54B`/`1.71B` 权重加载与 CUDA 训练待 GPU Pilot 实测**）
- **修改范围**：`model_adapter.py`、`checkpoint.py`、`trainer.py`
- **对应 CPU 测试**：Suite `H_COMPAT_AND_6H_MEMORY`（`4/4 PASS`）+ R2.1 Suite `A2_R21_PRUNED_HEADS_CONFIG`（`11/11 PASS`）+ Suite `A5_R21_MODEL_CONFIG_INTEGRITY`（`12/12 PASS`）

## 1. 十项兼容性检查与加固汇总

| # | 检查项 | 加固实现 / 代码位置 | 验证结果（CPU-only） |
|---|---|---|---|
| 1 | **`transformers` 4.x / 5.x canonical config 漂移** | `model_adapter.py:281, 297` 新增 `get_runtime_env_versions()` 与 `check_runtime_env_compatibility()`；`checkpoint.py:220, 842, 984` 保存 `runtime_env` 并在加载 Step 2b 强制校验主版本（`transformers` / `torch` / `peft`），跨主版本默认抛 **`CheckpointVersionError`**（需显式 `allow_cross_major_version=True` 才允许覆盖）。 | Suite `H3` PASS（`4.49.0` → `5.26.0` 默认拒绝；opt-in 允许） |
| 2 | **`peft` 版本差异** | 纳入 `strict_major_libs = ("transformers", "torch", "peft")` 门控；保留 live `peft_config` 完整性校验（缺失时 fail-closed 除非提供完整 `expected_lora_config`）。 | Suite `A3` (52/52) & `H3` PASS |
| 3 | **`head_dim=None` 兼容性** | `model_adapter.py:34` `_expected_proj_dims` 改为显式 `if raw_hd is None:` 回退 `h // n_heads`（并断言 `h % n_heads == 0` 与 `head_dim > 0`），消除 `int(None)` `TypeError`。 | Suite `H1` PASS（含显式非标准 `head_dim=128` 测试） |
| 4 | **Qwen GQA 非方阵 `v_proj`** | `v_proj` 维度 `(n_kv * head_dim, h) = (256, 1536)`（6:1 GQA）。 | Suite `H1` + `H2`（28L 实测 `B.shape[0] != A.shape[1]`）PASS |
| 5 | **SmolLM2 MHA 方阵 `v_proj`** | `v_proj` 维度 `(n_kv * head_dim, h) = (2048, 2048)`（1:1 MHA）。 | Suite `H1` + `H2`（24L 实测 `B.shape[0] == A.shape[1]`）PASS |
| 6 | **`attention_mask` 透传** | `trainer.py:180` `prepare_batch_inputs` 为变长/字典样本生成并迁移 `attention_mask` 至模型设备，训练与评估双路径透传。 | Suite `B3`, `B4`, `B6`, `B8` PASS |
| 7 | **`labels=-100` 屏蔽与全屏蔽防护** | 支持 prompt `-100` 屏蔽；全 `-100` 及因果 LM 移位后 `labels[:, 1:]` 全 `-100` 均 fail-closed 抛出 `ALL_LABELS_MASKED_ABORT`。 | Suite `B4`, `B5` PASS |
| 8 | **Tied embeddings** | `named_parameters()` 在 PyTorch 中对共享 `embed_tokens`/`lm_head` 去重；`compute_base_weight_fingerprint` 按排序后的参数名流式哈希。 | Suite `H2` & `F4` PASS（**真实双端 `from_pretrained` 权重待 GPU Pilot 复核**） |
| 9 | **`pruned_heads` 身份校验** | 保持 R2.1 策略：不列入 `NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS`（29 键），完整参与严格类型 canonical config 对比。 | Suite `A2` (11/11) PASS |
| 10 | **LoRA 参数命名与覆盖** | `base_model.model.model.layers.{i}.{self_attn.{q,v}_proj\|mlp.{up,down}_proj}.lora_{A\|B}.default.weight`；Qwen 28L=`112/56` (`8..21`)，SmolLM2 24L=`96/48` (`7..18`)。 | Suite `H2` & `A6` PASS |

## 2. 候选原型环境版本约束策略（供 GPU Pilot 执行）

1. **同一实验序列内锁定单套环境**：保存与恢复任务边界 checkpoint 必须在相同主版本的 `torch`、`transformers` 与 `peft` 下进行；默认拒绝跨主版本加载（`CheckpointVersionError`）。
2. **禁止静默跨 `transformers 4.x ↔ 5.x` 恢复**：因 `4.x` 扁平 `rope_theta` 与 `5.x` 嵌套 `rope_parameters`/`layer_types` 序列化差异，即便显式设置 `allow_cross_major_version=True`，仍会经过严格的 `canonical_model_config` 差异校验（fail-closed）。
3. **Kaggle Pilot 阶段 A 必须记录 `get_runtime_env_versions()` 快照**，并与真实 `from_pretrained` 使用的 **40 位十六进制不可变 HF commit SHA** 一并归档。
4. **明确兼容性分层**：当前已通过**同深度随机初始化小模型（28L/24L）的 CPU 配置/命名/PEFT 注入/前向测试**；**尚未验证**真实 `1.54B`/`1.71B` 权重加载与真实 CUDA 训练（待批准后的 GPU Pilot 执行）。
