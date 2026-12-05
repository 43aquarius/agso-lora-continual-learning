# Kaggle T4 显存预算审计 (`GPU_MEMORY_BUDGET.md`)

- **目标硬件**：NVIDIA Tesla T4（标称 `16 GB = 16,384 MiB`，物理可用 GDDR6 **`15,360 MiB = 15.0 GiB`**，ECC 启用后常见可用约 `14,900–15,102 MiB`，本审计以 `15,360 MiB` 为基准上限并在安全余量中显式考虑 ECC 与驱动保留开销）
- **目标模型**：`Qwen/Qwen2.5-1.5B-Instruct` 与 `HuggingFaceTB/SmolLM2-1.7B-Instruct`
- **计算复现脚本**：`evidence/compute_t4_audit.py`（输出 `evidence/t4_memory_and_pcie_budget.json`、`evidence/t4_sensitivity_matrix.csv`）
- **重要声明**：本报告所有显存数值均属于 **公式估算（基于公开 HuggingFace `config.json` 元数据 + 代码静态分析）**，**未下载真实权重，未在真实 T4 上运行 `torch.cuda.max_memory_allocated()` 实测**。历史 `results_loop4.json` 仅证明不含 M5 事务层的 `train_loop4.py` 在 T4 上完成过 `run_013–run_018` 且无 OOM，但历史日志**未记录**实际峰值显存。

## 1. 核心结论先行

**在 T4 16GB 上，现有设计在锁定超参（`B=4, S=384, r=16, grad_accum=4, fp16 base + fp32 LoRA`）下具有正显存余量，但安全余量高度依赖注意力内核后端（SDPA vs Math）与序列长度 `S`；且该结论目前仅由公式估算与不含 M5 的历史基线支撑，尚未经真实 GPU `max_memory_reserved()` 实测验证。**

- **Qwen2.5-1.5B**（`B=4, S=384, r=16`）：代码估算（无 GC、内存高效 SDPA）`8,383.78 MiB`（余量 `+6,976.22 MiB`）；保守上界（无 GC、含 FP32 Math SDPA 注意力矩阵与 `2,048 MiB` allocator 碎片）`11,522.96 MiB`（余量 **`+3,837.04 MiB`**）；若开启 gradient checkpointing，保守上界降至 `7,223.65 MiB`（余量 `+8,136.35 MiB`）。
- **SmolLM2-1.7B**（`B=4, S=384, r=16`）：代码估算（无 GC、SDPA）`7,649.69 MiB`（余量 `+7,710.31 MiB`）；保守上界（无 GC）`11,640.19 MiB`（余量 **`+3,719.81 MiB`**，因其 MHA `nh=32` 的注意力矩阵远大于 Qwen 的 `nh=12`）；开启 gradient checkpointing 后保守上界 `6,053.88 MiB`（余量 `+9,306.12 MiB`）。
- **OOM 临界翻转阈值**：若序列长度放大至 `S=1024`（`B=4`）且不开启 gradient checkpointing，两模型保守上界均**严重 OOM**（Qwen `26,966.09 MiB`、SmolLM2 `33,247.69 MiB`）；`B=8, S=384` 无 GC 同样 OOM（Qwen `17,764.84 MiB`、SmolLM2 `17,692.69 MiB`）。

## 2. 依赖参数与数据来源

训练超参锁定自生产脚本 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py:50-62`（只读核验）：`BATCH_SIZE=4`、`GRAD_ACCUM=4`、`MAX_LEN=384`、`LORA_R=16`、`LORA_ALPHA=32`、`lora_dropout=0.05`、`TARGET_MODULES=["q_proj","v_proj","up_proj","down_proj"]`、`use_cache=False`、**未开启 `gradient_checkpointing`**、**未启用 `GradScaler`**（Scheme A：`float16` 冻结基座 + `float32` 可训练 LoRA，`L366-384`）。

模型结构参数来源于公开 HuggingFace `config.json` 元数据（详见 `evidence/hf_public_config_metadata.json`，零权重下载，**须在 GPU Pilot 阶段核对真实 commit SHA**）：

| 参数符号 | 含义 | Qwen2.5-1.5B-Instruct | SmolLM2-1.7B-Instruct | 来源与状态 |
|---|---|---:|---:|---|
| 架构 | HF Architecture | `Qwen2ForCausalLM` | `LlamaForCausalLM` | 公开 HF `config.json` |
| $L$ | Transformer 层数 | `28` | `24` | 公开 HF `config.json` |
| $L_{\text{mid}}$ | 中间层范围 `int(0.30L)..int(0.75L)` | `14`（`8..21`） | `12`（`7..18`） | `model_adapter.py:23-29` & `train_loop4.py:173-179` |
| $h$ | `hidden_size` | `1,536` | `2,048` | 公开 HF `config.json` |
| $d_{\text{ff}}$ | `intermediate_size` | `8,960` | `8,192` | 公开 HF `config.json` |
| $n_h / n_{kv}$ | 注意力头 / KV 头 | `12 / 2`（GQA 6:1） | `32 / 32`（MHA 1:1） | 公开 HF `config.json` |
| $d_h / d_{kv}$ | 单头维度 / KV 投影总维度 | `128 / 256` | `64 / 2,048` | 推导 $h/n_h$ |
| $V$ | `vocab_size` | `151,936` | `49,152` | 公开 HF `config.json` |
| `tie_word_embeddings` | 词表嵌入共享 | `true` | `true` | 公开 HF `config.json` |
| `qkv_bias` | 注意力 QKV 偏置 | `true` | `false` | 公开 HF `config.json` |
| $P_{\text{base}}$ | 冻结基座精确参数量 | `1,543,714,304`（`1.5437B`） | `1,711,376,384`（`1.7114B`） | 公式精确计算（见 §3） |
| $N_{\text{mod}} / N_{\text{mid}}$ | LoRA 模块总数 / 中间层数 | `112 / 56` | `96 / 48` | $4L$ / $4L_{\text{mid}}$ |
| $P_{\text{LoRA}}$ | 全部 LoRA A+B 参数量 | `11,583,488` | `11,010,048` | 公式精确计算 |
| $P_{\text{LoRA,mid}}$ | 中间层 LoRA A+B 参数量 | `5,791,744` | `5,505,024` | 公式精确计算 |
| $P_{B,\text{all}}$ | 全部 `lora_B` 参数量 | `5,505,024` | `5,505,024` | 公式精确计算 |
| $P_{A,\text{mid}}$ | 中间层 `lora_A` 参数量 | `3,039,232` | `2,752,512` | 公式精确计算 |

> **历史公开参考链接**：
> - Qwen2.5-1.5B-Instruct：`https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json`
> - SmolLM2-1.7B-Instruct：`https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/blob/main/config.json`

## 3. 参数化通用计算公式

- **基座参数量**（SwiGLU + RMSNorm + tied embedding）：
  $$P_{\text{base}} = Vh + L\cdot\big(h^2 + 2h d_{kv} + h^2 + 3h d_{\text{ff}} + 2h + \mathbb{I}_{\text{qkv\_bias}}(h + 2d_{kv})\big) + h$$
- **单层 4 目标 LoRA 参数量**（`q_proj, v_proj, up_proj, down_proj`，秩 $r$）：
  $$P_{\text{LoRA,layer}} = r\big[(h+h) + (d_{kv}+h) + (d_{\text{ff}}+h) + (h+d_{\text{ff}})\big] = r(5h + d_{kv} + 2d_{\text{ff}})$$
- **单层 `lora_B` 参数量**：$P_{B,\text{layer}} = r(h + d_{kv} + d_{\text{ff}} + h) = r(2h + d_{kv} + d_{\text{ff}})$
- **单层 `lora_A` 参数量**：$P_{A,\text{layer}} = r(h + h + h + d_{\text{ff}}) = r(3h + d_{\text{ff}})$
- **字节转 MiB**：$\text{MiB} = \text{bytes} / 2^{20}$；`FP16 = 2 B`，`FP32 = 4 B`，`FP64 = 8 B`。
- **注意**：`b_reg` 项与 `M5` 锚点均在 `evidence/compute_t4_audit.py` 中逐项显式编码，绝不将 CPU 原型的 FP32/FP64 `tracemalloc` 统计直接当作 GPU 峰值显存。

## 4. Qwen2.5-1.5B-Instruct 14 项显存预算拆分（`B=4, S=384, r=16`，单位：MiB）

| # | 预算项目 | 存放设备 | 理论最小值 | 按实际代码估算 | 保守上界 | 公式 / 依赖参数 | 数据来源 | 代码已验证？ | 不确定性与说明 |
|---|---|---|---:|---:|---:|---|---|---|---|
| 1 | Base model 权重（FP16） | GPU | `2,944.40` | `2,944.40` | `2,944.40` | $2 \cdot P_{\text{base}} / 2^{20}$ | HF `config.json` + `train_loop4.py:368` | 否（未加载真实权重） | 若加载为 FP32 将翻倍至 `5,888.80 MiB` |
| 2 | LoRA A/B 参数（FP32） | GPU | `44.19` | `44.19` | `44.19` | $4 \cdot P_{\text{LoRA}} / 2^{20}$ | `model_adapter.py:178-180`, `train_loop4.py:382-384` | 部分（CPU 小模型已验证 dtype=FP32） | 低；严格 `float32` 断言 |
| 3 | LoRA 梯度（FP32） | GPU | `44.19` | `44.19` | `44.19` | $4 \cdot P_{\text{LoRA}} / 2^{20}$ | PyTorch autograd（`p.grad` 同 dtype） | 否（GPU 未测） | `execute_step` 末尾 `zero_grad(set_to_none=True)` 释放 |
| 4 | AdamW 一阶状态 `exp_avg` | GPU | `44.19` | `44.19` | `44.19` | $4 \cdot P_{\text{LoRA}} / 2^{20}$ | `trainer.py:175` | 否（GPU 未测） | 首次 `opt.step()` 后常驻；S3c/S3f 在 CPU 投影 |
| 5 | AdamW 二阶状态 `exp_avg_sq` | GPU | `44.19` | `44.19` | `44.19` | $4 \cdot P_{\text{LoRA}} / 2^{20}$ | `trainer.py:175` | 否（GPU 未测） | 永不投影修改；低不确定性 |
| 6 | FP32 master weights | GPU | `0.00` | `0.00` | `0.00` | Scheme A 下可训练权重本身即 FP32 | `train_loop4.py:382-384` | 是（静态代码审查） | 若改为 FP16 LoRA+master 则额外 `+22.09 MiB` |
| 7 | Activations（不含注意力矩阵与 logits） | GPU | `228.94`（GC） | `2,882.25`（无 GC） | `2,882.25`（无 GC） | $L \cdot B S \cdot (c_{\text{act}} h + c_{\text{ff}} d_{\text{ff}}) \cdot 2 / 2^{20}$ | `compute_t4_audit.py` + `use_cache=False` | **否（仅公式估算）** | **高不确定性（±25–40%）**：取决于 PyTorch autograd 保存策略、dropout mask 与 `transformers` 版本 |
| 8 | Attention 中间张量 + Logits/CE Loss | GPU | `445.13`（FP16 logits + Flash/MemEff SDPA） | `1,335.38`（FP16+FP32 CE logits，SDPA） | `2,091.38`（+FP32 Math SDPA `756.00`） | Attn: $L\cdot B n_h S^2 \cdot \{2,4\}$；Logits: $B S V \cdot \{2,4\}$ | HF `config.json`（$V=151,936$） | **否（仅公式估算）** | **高**：T4（sm_75）**不支持 FlashAttention-2**，依赖 PyTorch `mem_efficient` SDPA；若因 mask 回退到 `math` SDPA 则骤增 `+378.00`（FP16）或 `+756.00`（FP32）MiB |
| 9 | AnchorBank（width-$2r$, FP64） | **CPU 常驻**（GPU `0.00`） | `0.00`（GPU） | `0.00`（GPU） | `0.00`（GPU） | GPU 常驻 `0`；CPU 3 任务 `265.13 MiB` / 5 任务 `441.88 MiB` | `m5_math.py:109-148` | 是（静态审查 + CPU 测试） | 确定；若未来迁回 GPU 将直接占用 `265–442 MiB` |
| 10 | SubspaceBank（SVD 瞬态 & AGSO 投影） | **CPU 常驻**，GPU 瞬态 | `0.00` | `10.94`（SVD 瞬态） | `10.94` | `update_from_lora_a` 单层最大 `down_proj` $(8960\times 80)$ FP32 | `m5_math.py:181-191` | 是（静态审查） | 仅任务结束执行 SVD；步内投影按单模块 H2D 瞬态占用 |
| 11 | Task-start snapshots | **CPU 常驻**（GPU `0.00`） | `0.00`（GPU） | `0.00`（GPU） | `0.00`（GPU） | CPU 常驻 FP32 `22.09 MiB` | `trainer.py:186-195` | 是（静态审查 + CPU 测试） | R1 Fix 3 已改为原生 FP32 存储 |
| 12 | Checkpoint 临时副本 + `b_reg` autograd | **CPU** + GPU `21.00` | `0.00` | `21.00`（`b_reg` 瞬态） | `21.00` | `b_reg` 每 micro-batch 将 `prev_b_snapshots` 复制到 GPU 留存于计算图 | `trainer.py:258`, `checkpoint.py:818-835` | 是（静态审查） | Checkpoint 本身在 CPU RAM 产生 `2×–3×` 峰值（`1,198.53–1,554.22 MiB`） |
| 13 | CUDA context、allocator 与碎片开销 | GPU | `0.00`（理论） | `1,024.00` | `2,048.00` | 经验区间（driver + cuBLAS/cuSOLVER + CUDACachingAllocator 碎片） | **尚无法静态精确确定（TBD）** | **否（无证据）** | **高不确定性**：须在 Kaggle T4 上实测 `reserved - allocated` |
| 14 | 事务回滚期间额外峰值显存 | GPU | `0.00` | `3.84`（单模块） | `90.94`（整步+`_clone_to_device`双分配） | `tx_manager.py:181` `.to(dev).clone()` 双份拷贝 | `tx_manager.py:181, 327, 333` | 是（静态审查） | 与反向传播峰值**错峰**发生（处于 `zero_grad` 前/后），保守上界按叠加计入 |
| **合计** | **训练峰值总显存（vs T4 `15,360 MiB`）** | **GPU** | **`4,685.46`**（含 GC/无 ctx） | **`8,383.78`**（无 GC, SDPA） | **`11,522.96`**（无 GC, 保守上界） | 见 `evidence/t4_memory_and_pcie_budget.json` | `compute_t4_audit.py` | **仅公式估算** | **余量**：估算 `+6,976.22` / 保守 `+3,837.04` / 含 GC 保守 `+8,136.35 MiB` |

> **评估阶段显存附加项（GSM8K `B=16` prefill，与训练错峰）**：`eval_gsm8k_b16_prefill_logits_fp16 = 1,780.50 MiB` + `KV cache = 238.00 MiB` + 静态基座 `2,944.40 MiB` + ctx `1,024–2,048 MiB` ≈ `6.0–7.0 GiB`（在 `torch.no_grad()` 下远低于训练峰值）。

## 5. SmolLM2-1.7B-Instruct 14 项显存预算拆分（`B=4, S=384, r=16`，单位：MiB）

| # | 预算项目 | 存放设备 | 理论最小值 | 按实际代码估算 | 保守上界 | 相对 Qwen 的关键差异 |
|---|---|---|---:|---:|---:|---|
| 1 | Base model 权重（FP16） | GPU | `3,264.19` | `3,264.19` | `3,264.19` | 基座重 `+319.79 MiB`（`1.7114B` vs `1.5437B`） |
| 2 | LoRA A/B 参数（FP32） | GPU | `42.00` | `42.00` | `42.00` | 略小（24 层 vs 28 层，96 vs 112 模块） |
| 3 | LoRA 梯度（FP32） | GPU | `42.00` | `42.00` | `42.00` | 同上 |
| 4 | AdamW 一阶状态 `exp_avg` | GPU | `42.00` | `42.00` | `42.00` | 同上 |
| 5 | AdamW 二阶状态 `exp_avg_sq` | GPU | `42.00` | `42.00` | `42.00` | 同上 |
| 6 | FP32 master weights | GPU | `0.00` | `0.00` | `0.00` | Scheme A 原生 FP32 LoRA |
| 7 | Activations（不含注意力与 logits） | GPU | `258.19`（GC） | `2,740.50`（无 GC） | `2,740.50`（无 GC） | 层数少但 $h=2048$ 更大，与 Qwen 接近 |
| 8 | Attention 中间张量 + Logits/CE Loss | GPU | `144.00`（FP16 logits） | `432.00`（FP16+FP32 logits，SDPA） | `2,160.00`（+FP32 Math SDPA **`1,728.00`**） | 词表仅 `49,152`（logits 省 `903 MiB`），但 **MHA `nh=32` 导致 Math SDPA 注意力矩阵暴增至 `1,728 MiB`（Qwen 的 2.29×）** |
| 9 | AnchorBank（FP64） | **CPU 常驻** | `0.00`（GPU） | `0.00`（GPU） | `0.00`（GPU） | CPU 3 任务 `252.00 MiB` / 5 任务 `420.00 MiB` |
| 10 | SubspaceBank（SVD 瞬态） | **CPU 常驻**，GPU 瞬态 | `0.00` | `10.00` | `10.00` | 单层最大 `down_proj` $(8192\times 80)$ FP32 |
| 11 | Task-start snapshots | **CPU 常驻** | `0.00`（GPU） | `0.00`（GPU） | `0.00`（GPU） | CPU FP32 `21.00 MiB` |
| 12 | Checkpoint 临时副本 + `b_reg` autograd | **CPU** + GPU `21.00` | `0.00` | `21.00` | `21.00` | `P_{B,all}` 恰好同为 `5,505,024`（`21.00 MiB`） |
| 13 | CUDA context、allocator 与碎片 | GPU | `0.00` | `1,024.00` | `2,048.00` | **尚无法静态精确确定（TBD）** |
| 14 | 事务回滚额外峰值显存 | GPU | `0.00` | `3.75`（单模块） | `86.50`（整步+双分配） | `_clone_to_device` 同样存在双分配问题 |
| **合计** | **训练峰值总显存（vs T4 `15,360 MiB`）** | **GPU** | **`4,122.38`**（含 GC/无 ctx） | **`7,649.69`**（无 GC, SDPA） | **`11,640.19`**（无 GC, 保守上界） | **余量**：估算 `+7,710.31` / 保守 `+3,719.81` / 含 GC 保守 `+9,306.12 MiB` |

> **评估阶段 KV cache 注意**：SmolLM2 为 MHA（`nkv=32`），GSM8K `B=16` 评估时 KV cache 达 **`1,632.00 MiB`**（Qwen GQA `nkv=2` 仅 `238.00 MiB`，**6.86× 差距**），但 `prefill_logits_fp16` 仅 `576.00 MiB`。

## 6. 主机 CPU RAM 预算（Kaggle 免费实例通常约 29–30 GB，仍须实测）

| CPU 内存项（单位：MiB） | Qwen2.5-1.5B | SmolLM2-1.7B | 代码位置 |
|---|---:|---:|---|
| `FactoredAnchorBank`（3 个历史任务，width-$2r$，FP64） | `265.13` | `252.00` | `m5_math.py:109-148` |
| `FactoredAnchorBank`（5 个历史任务，扩展估算） | `441.88` | `420.00` | `m5_math.py:109-148` |
| 单步事务快照 `snaps`（全模块参数 + AdamW $m, v$，FP32） | `132.56` | `126.00` | `tx_manager.py:487-498` |
| `task_start_B/A`（中间层，FP32） | `22.09` | `21.00` | `trainer.py:186-195` |
| `SubspaceBank`（`k=48` / `k=64`，FP32） | `34.78` / `46.38` | `31.50` / `42.00` | `m5_math.py:171-191` |
| `prev_b_snapshots`（全层 `lora_B`，FP32） | `21.00` | `21.00` | `trainer.py:458` |
| 单模块 FP64 求解器工作区 | `12.03` | `11.00` | `m5_math.py:468-568` |
| **稳态全常驻小计（3 任务，`k=64`）** | **`487.16`** | **`462.00`** | — |
| 单份 Checkpoint 载荷（`k=48` / `k=64`） | `344.09` / `355.69` | `325.50` / `336.00` | `checkpoint.py:795-827` |
| **稳态 + Checkpoint 序列化 `2×` / `3×` 峰值** | **`1,198.53` / `1,554.22`** | **`1,134.00` / `1,470.00`** | `checkpoint.py:818-832`（`BytesIO` + `envelope`） |
| 基座指纹最大单张量（`embed_tokens` FP16） | `445.12` | `192.00` | `checkpoint.py:638-641` |

> **关键发现**：`checkpoint.py:818-832` 先将整个 `payload` `torch.save` 进内存 `io.BytesIO()`，再复制 `buf.getvalue()` 为 `payload_bytes` 打包进 `envelope` 落盘，导致保存/加载瞬间同时持有 `payload` + `BytesIO` + `bytes`（`2×–3×` 内存尖峰）。在 Kaggle 30 GB CPU RAM 下尚可控，但若扩展至 10+ 任务或 7B 模型需改为流式文件哈希。

## 7. 敏感性矩阵精选（完整 40 行见 `evidence/t4_sensitivity_matrix.csv`）

| 模型 | $B$ | $S$ | 代码估算（无 GC, SDPA） | 保守上界（无 GC） | 无 GC 余量 | 能否放下 | 保守上界（含 GC） | 含 GC 余量 |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Qwen2.5-1.5B | 2 | 384 | `6,274.96` | `8,402.03` | `+6,957.97` | True | `5,996.37` | `+9,363.63` |
| **Qwen2.5-1.5B** | **4** | **384** | **`8,383.78`** | **`11,522.96`** | **`+3,837.04`** | **True** | **`7,223.65`** | **`+8,136.35`** |
| Qwen2.5-1.5B | 4 | 512 | `9,789.65` | `14,107.59` | `+1,252.41` | True（偏紧） | `8,041.84` | `+7,318.16` |
| Qwen2.5-1.5B | 4 | 1024 | `15,413.15` | `26,966.09` | **`-11,606.09`** | **False (OOM)** | `11,314.59` | `+4,045.41` |
| Qwen2.5-1.5B | 8 | 384 | `12,601.40` | `17,764.84` | **`-2,404.84`** | **False (OOM)** | `9,678.21` | `+5,681.79` |
| Qwen2.5-1.5B | 8 | 1024 | `26,660.15` | `48,651.09` | **`-33,291.09`** | **False (OOM)** | `17,860.09` | **`-2,500.09` (OOM)** |
| SmolLM2-1.7B | 2 | 384 | `6,063.44` | `8,613.94` | `+6,746.06` | True | `5,564.79` | `+9,795.21` |
| **SmolLM2-1.7B** | **4** | **384** | **`7,649.69`** | **`11,640.19`** | **`+3,719.81`** | **True** | **`6,053.88`** | **`+9,306.12`** |
| SmolLM2-1.7B | 4 | 512 | `8,707.19` | `14,809.69` | `+550.31` | True（极紧） | `6,379.94` | `+8,980.06` |
| SmolLM2-1.7B | 4 | 1024 | `12,937.19` | `33,247.69` | **`-17,887.69`** | **False (OOM)** | `7,684.19` | `+7,675.81` |
| SmolLM2-1.7B | 8 | 384 | `10,822.19` | `17,692.69` | **`-2,332.69`** | **False (OOM)** | `7,032.07` | `+8,327.93` |

## 8. 尚无法静态确定的部分（TBD，须由 GPU Pilot 实测）

1. Kaggle 当前容器下实际 ECC 扣除后的可用显存（`torch.cuda.mem_get_info()`）。
2. PyTorch/transformers 在 T4 (`sm_75`) 上针对 `attention_mask` 实际调度的 SDPA 后端（`mem_efficient` vs `math`）。
3. `CUDACachingAllocator` 在多任务切换与 `optimizer` 重建后的长期碎片率（`max_memory_reserved - max_memory_allocated`）。
4. 真实 `cross_entropy` 内部是否产生额外 FP32 `log_softmax` 临时缓冲区（Qwen $V=151,936$ 下单份即 `890.25 MiB`）。
5. 真实 `from_pretrained(..., torch_dtype=torch.float16)` 加载过程中的瞬态 CPU/GPU 峰值。
