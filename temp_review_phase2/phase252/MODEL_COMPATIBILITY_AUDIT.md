# 真实模型结构兼容性审查 (`MODEL_COMPATIBILITY_AUDIT.md`)

- **审查对象**：`Qwen/Qwen2.5-1.5B-Instruct`（`Qwen2ForCausalLM`）与 `HuggingFaceTB/SmolLM2-1.7B-Instruct`（`LlamaForCausalLM`）
- **元数据来源**：公开 HuggingFace `config.json`（`evidence/hf_public_config_metadata.json`，**未下载真实模型权重**）+ 仓库历史记录 `results_loop4.json` + 静态代码审查 `model_adapter.py` / `checkpoint.py` / `m5_math.py` / `trainer.py`

## 1. 五层兼容性分离结论（绝不混为一谈）

| 兼容性层级 | Qwen2.5-1.5B-Instruct | SmolLM2-1.7B-Instruct | 证据等级与说明 |
|---|---|---|---|
| **1. 配置兼容**（`config.json` 与 canonicalization） | **部分通过（存在 `transformers 4.x/5.x` 漂移风险）** | **部分通过（同左）** | 已由静态代码审查证明 + CPU 随机初始化测试；跨版本 `rope_theta`/`rope_parameters`/`layer_types` 需验证 |
| **2. 参数命名兼容**（LoRA prefix / `is_mid_layer` / key 映射） | **静态兼容（28 层 / 112 模块 / 中间层 `8..21` = 56）** | **静态兼容（24 层 / 96 模块 / 中间层 `7..18` = 48）** | 已由 CPU 随机初始化 28L/24L 同深度模型测试 + 静态审查证明 |
| **3. PEFT 注入兼容**（`LoraConfig` + FP32 提升 + 维度断言） | **静态兼容（真实全尺寸未实例化）** | **静态兼容（真实全尺寸未实例化）** | `train_loop4.py` 曾在 T4 跑通 `run_013–018`（历史证明）；`model_adapter.py` 仅在 `h=64` 小模型跑过 |
| **4. 实际前向传播兼容**（真实权重加载 + tokenizer + mask） | **基线 `train_loop4.py` 历史已验证；`phase251_r2_1` 未验证** | **基线 `train_loop4.py` 历史已验证；`phase251_r2_1` 未验证** | `trainer.py:250` 仅传 `input_ids=inp, labels=inp`，未传 `attention_mask`，且未加载真实权重 |
| **5. 实际 CUDA 训练兼容**（`phase251_r2_1` 原型在 T4 上运行） | **不兼容（3 个 P0 阻塞器未修）** | **不兼容（3 个 P0 阻塞器未修）** | 已由静态代码审查证明（缺 `.to(device)`、`autocast`、CUDA RNG、AMP/grad gate） |

**核心结论**：两个模型**尚未达到** `phase251_r2_1` 真实 CUDA 模型兼容验证标准；仅达到了“同深度随机初始化小模型的静态命名与配置兼容”以及“不含 M5 的历史 `train_loop4.py` 曾跑通”。

## 2. 十一项逐项结构兼容性审查

| # | 审查项 | Qwen2.5-1.5B-Instruct | SmolLM2-1.7B-Instruct | 代码路径与核查结果 |
|---|---|---|---|---|
| 1 | Transformer 层数与隐藏维度 | `L=28, h=1536, inter=8960, V=151936` | `L=24, h=2048, inter=8192, V=49152` | `model_adapter.py:33-48` 动态从 `model.config` 读取，无硬编码维度。**PASS（静态）** |
| 2 | Attention 结构 | `Qwen2Attention`（**有 QKV bias** `has_qkv_bias=true`，`o_proj` 无 bias；`sliding_window=32768`, `use_sliding_window=false`, `max_window_layers=21`） | `LlamaAttention`（**无 QKV bias** `attention_bias=false`, `mlp_bias=false`；无 sliding window） | `LoraConfig(bias="none")` 冻结全部 bias，不影响可训练参数集合；但需注意 Qwen bias 属于冻结基座指纹覆盖范围（`checkpoint.py:635-637`） |
| 3 | GQA / KV heads | **GQA 6:1**：`nh=12, nkv=2, head_dim=128, dkv=256`（`v_proj` 形状 `(256, 1536)` 非方阵！） | **MHA 1:1**：`nh=32, nkv=32, head_dim=64, dkv=2048`（`v_proj` 形状 `(2048, 2048)` 方阵） | `model_adapter.py:42-43` 使用 `n_kv * head_dim`，正确区分 GQA 非方阵 `v_proj`！**提示**：若 `config` 显式携带 `head_dim != h // nh`（如 Qwen3 系列），`L39` `getattr(cfg, "head_dim", h // n_heads)` 已兼容；但在部分 `transformers` 版本中 `head_dim` 可能为 `None`，直接 `int(None)` 会报 `TypeError`！（建议改为 `cfg.head_dim if getattr(cfg, "head_dim", None) is not None else h // n_heads`） |
| 4 | LoRA `target_modules` | `["q_proj", "v_proj", "up_proj", "down_proj"]` | `["q_proj", "v_proj", "up_proj", "down_proj"]` | 与 `train_loop4.py:62` 及 `model_adapter.py:20` 一致 |
| 5 | LoRA 参数实际命名 | `base_model.model.model.layers.{i}.{self_attn.{q,v}_proj\|mlp.{up,down}_proj}.lora_{A\|B}.default.weight` | 同左（`LlamaForCausalLM` 与 `Qwen2ForCausalLM` 在 PEFT CAUSAL_LM 包装下共享命名约定） | `model_adapter.py:75-85` 按 `.lora_A.` / `.lora_B.` 切分 `prefix`；`is_mid_layer`（`L23-30`）按 `.layers.<digit>.` 提取层号。**注意**：若未来引入多 adapter（非 `default`），`L78/84` 的单 `lora_A`/`lora_B` 断言将按预期 fail-closed 报错 |
| 6 | Adapter 参数完整覆盖 | `28 × 4 = 112` 模块（`224` 个 FP32 张量），`mid = 8..21`（`14 × 4 = 56` 模块），`non_mid = 56` 模块 | `24 × 4 = 96` 模块（`192` 个 FP32 张量），`mid = 7..18`（`12 × 4 = 48` 模块），`non_mid = 48` 模块 | `tx_manager.py:153-160` 强制核对 `managed == trainable == optimizer_params`；`model_adapter.py:141` 强制核对 `mid_layer_indices == range(mid_lo, mid_hi + 1)` |
| 7 | `AnchorBank` 参数映射 | 键为 `m["id"]`（PEFT module `prefix`，如 `base_model.model.model.layers.8.self_attn.q_proj`），仅含 `56` 个中间层模块 | 同左，仅含 `48` 个中间层模块 | `trainer.py:505` + `m5_math.py:114` 按排序后的 `mid_mods` ID 初始化；`append_from_endpoints`（`L129-148`）按 `mid` 严格配对 |
| 8 | `SubspaceBank` 参数映射 | 键为完整参数名 `n`（含 `.lora_A.default.weight`），仅含 `56` 个中间层 `lora_A` | 同左，仅含 `48` 个中间层 `lora_A` | **命名粒度差异提醒**：`AnchorBank` 键是 `module prefix`，`SubspaceBank` 键是 `lora_A` 参数全名，`prev_b_snapshots` 键是 `lora_B` 参数全名（`trainer.py:453-458`）。三者内部一致，但开发者维护时不可混用键名 |
| 9 | 模型结构差异导致的遗漏 | **基座发布 dtype 为 `bfloat16`**，T4 (`sm_75`) **不支持原生 BF16 Tensor Core**，必须显式转 `float16` 加载；`tie_word_embeddings=true` | 同左（发布 dtype 为 `bfloat16`，T4 需转 `float16`）；`tie_word_embeddings=true` | **缺陷 `BLK-05`**：若任何路径以 `bfloat16` 加载基座，`checkpoint.py:641` `arr.numpy().tobytes()` 直接抛出 `TypeError: Got unsupported ScalarType BFloat16`！**tied embeddings 提醒**：`named_parameters()` 在 PyTorch 中对共享权重去重（仅 yield `embed_tokens.weight`），不同加载方式须确认 `lm_head.weight` 不会在保存/恢复两端出现去重差异 |
| 10 | 模型配置 canonicalization | `NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS`（`checkpoint.py:88-118`，共 **29** 个键） | 同左 | **保留全部行为字段**（`attention_dropout`、`layer_types`、`pruned_heads`、`rope_parameters`、`rope_theta`、`sliding_window`、`num_key_value_heads` 等）。**跨版本风险（`BLK-06`）**：`transformers 4.43–4.49` 输出扁平 `rope_theta` 且无 `layer_types`，而本地 `transformers 5.26.0` 可能自动合成 `rope_parameters` / `layer_types`；若在 Kaggle（4.x）保存而在 5.x 恢复（或反之），canonical config 校验将** fail-closed 拒绝加载**（这是安全设计，但须锁定同一 `transformers` 版本！） |
| 11 | `pruned_heads` 等字段身份校验 | **已纳入**（R2.1 已从排除表移除，并列入 `DOCUMENTED_KEY_BEHAVIORAL_CONFIG_FIELDS` `checkpoint.py:135`） | **已纳入**（同左） | 经静态代码审查确认：`checkpoint.py:88-118` 中不含 `"pruned_heads"`，共 29 个非行为排除键 |

## 3. 逐模块 LoRA 维度与 Anchor 形状核对表（`r=16`，width-$2r=32$）

| 模型 | 投影 | `lora_A` `(r, d_in)` | `lora_B` `(d_out, r)` | 单模块 LoRA 参数量 | 单 Anchor FP64 大小 `(d_out+d_in)·32·8 B` |
|---|---|---:|---:|---:|---:|
| Qwen2.5-1.5B | `q_proj` | `(16, 1536)` | `(1536, 16)` | `49,152` | `0.75 MiB` |
| Qwen2.5-1.5B | `v_proj` (GQA) | `(16, 1536)` | `(256, 16)` | `28,672` | `0.4375 MiB` |
| Qwen2.5-1.5B | `up_proj` | `(16, 1536)` | `(8960, 16)` | `167,936` | `2.5625 MiB` |
| Qwen2.5-1.5B | `down_proj` | `(16, 8960)` | `(1536, 16)` | `167,936` | `2.5625 MiB` |
| SmolLM2-1.7B | `q_proj` | `(16, 2048)` | `(2048, 16)` | `65,536` | `1.00 MiB` |
| SmolLM2-1.7B | `v_proj` (MHA) | `(16, 2048)` | `(2048, 16)` | `65,536` | `1.00 MiB` |
| SmolLM2-1.7B | `up_proj` | `(16, 2048)` | `(8192, 16)` | `163,840` | `2.50 MiB` |
| SmolLM2-1.7B | `down_proj` | `(16, 8192)` | `(2048, 16)` | `163,840` | `2.50 MiB` |

> **核验交叉检查**：
> - Qwen 单层 LoRA = `49,152 + 28,672 + 167,936 + 167,936 = 413,696`；× 28 层 = **`11,583,488`**（与 JSON 一致）。单层 Anchor = `6.3125 MiB`；× 14 中间层 × 3 任务 = **`265.125 MiB`**（与 JSON 一致）。
> - SmolLM2 单层 LoRA = `65,536 + 65,536 + 163,840 + 163,840 = 458,752`；× 24 层 = **`11,010,048`**（与 JSON 一致）。单层 Anchor = `7.00 MiB`；× 12 中间层 × 3 任务 = **`252.00 MiB`**（与 JSON 一致）。

## 4. `trainer.py` 与真实任务输入的接口缺口（非结构但影响真实前向）

- `trainer.py:249-250` 仅支持定长 `torch.stack(...)` 且调用 `model(input_ids=inp, labels=inp)`，**不支持** `attention_mask` padding 掩码与 prompt token `labels=-100` 屏蔽（对比 `train_loop4.py:458-463`）。
- 正式接入真实数据前，必须将 `attention_mask` 与 `-100` label masking 透传至前向调用，并验证 `loss` 在 padding token 比例变化时不会产生 `NaN`（如整批全 `-100` 导致的 `0/0`）。
- `model_adapter.py:9-15` 通过 monkey-patch 禁用 `peft` 的 `torchao` 导入检测（规避环境兼容问题）；在 Kaggle CUDA 环境需确认该补丁无副作用或在新版本 `peft` 中不再必需。
