# AGSO-LoRA 时间与空间复杂度分析（修正版 `AGSO_COMPLEXITY_ANALYSIS.md`）

- **审计基准**：`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`（HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`）及 `data/results_loop*.json`
- **诚实性声明**：全部 4 个训练脚本均未采集峰值 GPU 显存（`torch.cuda.max_memory_allocated()`）、CPU 内存峰值或单步投影微基准耗时（micro-benchmark）。下文所有实测显存与微基准耗时均严格标注为 **`NOT MEASURED`**；理论空间开销则严格按真实代码的存储位置拆分为 **CPU RAM 常驻**、**GPU 常驻** 与 **GPU 临时拷贝的理论数据规模**（不作为完整峰值显存严格上界）。

---

## 1. 模型与 LoRA 配置参数（源码核验）

依据 `train_loop4.py` L56–59、L111–115、L173–179：

| 参数 | `Qwen2.5-1.5B-Instruct` | `SmolLM2-1.7B-Instruct` | 源码出处 |
|---|---|---|---|
| 总层数 $L$ | 28 | 24 | 模型配置 / `is_mid_layer` L173–179 |
| 中层区间 $[ \lfloor 0.30L \rfloor, \lfloor 0.75L \rfloor ]$ | L8–L21（$L_{\text{mid}} = 14$ 层，50%） | L7–L18（$L_{\text{mid}} = 12$ 层，50%） | `train_loop4.py` L173–179 |
| 目标模块 `TARGET_MODULES` | `q_proj, v_proj, up_proj, down_proj`（4 个/层） | 同左（4 个/层） | `train_loop4.py` L59 |
| 中层 `lora_A` 投影模块数 | $14 \times 4 = 56$ | $12 \times 4 = 48$ | `train_loop4.py` L489–492 |
| 全层 `lora_B` 锚定模块数 | $28 \times 4 = 112$ | $24 \times 4 = 96$ | `train_loop4.py` L470–475 |
| 隐藏维度 $d_{\text{model}}$ / FFN 维度 $d_{\text{ff}}$ | $1536$ / $8960$ | $2048$ / $8192$ | 模型架构 |
| 单层 $\sum_{m \in \mathcal{M}} d_{\text{in}}^{(m)}$（`3*d_model + d_ff`） | $3 \times 1536 + 8960 = 13{,}568$ | $3 \times 2048 + 8192 = 14{,}336$ | `q,v,up: d_model`; `down: d_ff` |
| LoRA 秩 $r$ / 最大基维度 $k_{\max}$ | $r = 16$, $k_{\max} = 64$ | $r = 16$, $k_{\max} = 64$ | L57, L114 |
| 单任务优化器步数 | $\lceil 400 / (4 \times 4) \rceil \times 2 = 50$ 步/任务 | 同左（50 步/任务） | L50, L53–55 |

---

## 2. 时间复杂度分析（理论 FLOPs 与非等效说明）

### 2.1 单步中层 $A$ 梯度投影（`project_grad_agso`, L146–170）
每个中层 `lora_A` 模块在每次梯度累积完成时（每任务 50 次，仅 $t > 0$ 执行）包含两次矩阵乘法：
1. `coeffs = g @ u_hist`（L163）：$[r, d_{\text{in}}] \times [d_{\text{in}}, k]$，乘加运算共 **$2 r k d_{\text{in}}$ FLOPs**。
2. `row_norms` + `update_cos` + `conflict_mask`（L164–166）：$O(r d_{\text{in}} + r k)$ FLOPs（相对矩阵乘可忽略为低阶项）。
3. `proj_conflict = (coeffs * conflict_mask) @ u_hist.t()`（L168–169）：$[r, k] \times [k, d_{\text{in}}]$，乘加运算共 **$2 r k d_{\text{in}}$ FLOPs**。
4. 减法与类型转换（L170）：$O(r d_{\text{in}})$ FLOPs。

- **单模块投影主项 FLOPs**：$\approx \mathbf{4 r k d_{\text{in}}}$ FLOPs。
- **整模型单优化步总投影计算量（按最坏 $k = k_{\max} = 64, \, r = 16$ 计）**：
  $$\text{FLOPs}_{\text{step}} = L_{\text{mid}} \cdot (4 r k) \cdot \sum_{m \in \mathcal{M}} d_{\text{in}}^{(m)} = L_{\text{mid}} \cdot (4 \times 16 \times 64) \cdot (3 d_{\text{model}} + d_{\text{ff}})$$
  - **Qwen2.5-1.5B**：$14 \times 4096 \times 13{,}568 = 778{,}043{,}392 \text{ FLOPs} \approx \mathbf{0.778\text{ GFLOPs/步}}$。
  - **SmolLM2-1.7B**：$12 \times 4096 \times 14{,}336 = 704{,}643{,}072 \text{ FLOPs} \approx \mathbf{0.705\text{ GFLOPs/步}}$。

> **重要方法论警告（不可将理论 FLOPs 直接等同于实际耗时）**：上述 `0.778 GFLOPs` / `0.705 GFLOPs` 仅衡量纯浮点算术次数，**不代表实际运行耗时处于亚毫秒量级**。在 `train_loop4.py` 中，每步投影需执行 56 次（Qwen）或 48 次（SmolLM2）串行 Python 循环、56/48 次 CPU→GPU 张量拷贝（`self.bases[module_name].to(g.device)`, L157）以及多次小矩阵 CUDA kernel 启动开销，实际调度与访存延迟通常远高于纯 FLOPs 估算。由于未做微基准计时，单步投影真实耗时标注为 **`NOT MEASURED`**。

### 2.2 单步全层 $B$ 矩阵 L2 锚定（L470–475）
每个 micro-batch 对全部 $4L$ 个 `lora_B` 参数执行 `torch.sum((p - prev_b_snapshots[n].to(device)) ** 2)`：
- **单模块复杂度**：$O(d_{\text{out}} r)$；每 micro-batch 伴随 $4L$ 次 CPU→GPU 张量传输（`prev_b_snapshots[n].to(device)`, L474）。
- **微基准耗时**：**`NOT MEASURED`**。

### 2.3 任务末增量 SVD 更新（`update_from_lora_a`, L119–129）
每完成一个任务执行 1 次，对 $[U_{t-1}^{(l)}, A_t^\top] \in \mathbb{R}^{d_{\text{in}} \times (k + r)}$ 执行 Thin SVD（$k+r \le 80$）：
- **单模块复杂度**：$O(d_{\text{in}} (k + r)^2)$；整模型单任务复杂度 $O(L_{\text{mid}} (3 d_{\text{model}} + d_{\text{ff}}) (k + r)^2)$。
- **实测 SVD 耗时**：**`NOT MEASURED`**。

---

## 3. 空间复杂度分析（严格区分 CPU 常驻、GPU 常驻与临时张量理论数据规模）

根据 `train_loop4.py` 真实内存放置位置（L129 `u[:, :k].cpu()`、L515 `p.detach().float().cpu().clone()`、L157 与 L474 逐模块 `.to(device)`）：

| 存储层级 | 组件与源码依据 | 理论渐近复杂度 | Qwen2.5-1.5B 理论数据规模（FP32, $k=64$） | SmolLM2-1.7B 理论数据规模（FP32, $k=64$） | 实测峰值状态 |
|---|---|---|---|---|---|
| **CPU RAM 常驻** | `SubspaceBank.bases`（L129 `.cpu()`） | $O(L_{\text{mid}} (3 d_{\text{model}} + d_{\text{ff}}) k)$ | $\approx \mathbf{48.6\text{ MB}}$ | $\approx \mathbf{44.0\text{ MB}}$ | **NOT MEASURED** |
| **CPU RAM 常驻** | `prev_b_snapshots`（L515 `.cpu()`） | $O(L \cdot r \cdot \sum_m d_{\text{out}}^{(m)})$ | 理论快照数据规模 $\le \mathbf{24.3\text{ MB}}^*$ | 理论快照数据规模 $\le \mathbf{22.0\text{ MB}}^*$ | **NOT MEASURED** |
| **CPU RAM 常驻合计** | 上述两项之和 | $O(L_{\text{mid}} d_{\text{in}} k + L d_{\text{out}} r)$ | **$\le 72.9\text{ MB}$** | **$\le 66.0\text{ MB}$** | **NOT MEASURED** |
| **GPU 常驻额外显存** | 无（`bases` 与 `prev_b_snapshots` 均不在 GPU 常驻） | $O(1)$ | **$0\text{ MB}$** | **$0\text{ MB}$** | **NOT MEASURED** |
| **GPU 临时张量理论数据规模** | ① 投影时单模块 `u_hist.to(gpu)`（L157，最大为 `down_proj`）<br>② `b_reg` 循环中 `prev_b_snapshots[n].to(gpu)` 拷贝的快照张量本体（L474） | $O(d_{\text{in,max}} k)$ / $O(L r \sum_m d_{\text{out}}^{(m)})$ | ① 单模块基张量约 `2.2 MB`<br>② `b_reg` 快照数据规模约 `≤ 24.3 MB`（**仅为快照张量理论数据规模，不含 autograd 中间图、缓存分配器与碎片，不代表完整 GPU 临时显存峰值上界**） | ① 单模块基张量约 `2.0 MB`<br>② `b_reg` 快照数据规模约 `≤ 22.0 MB`（**仅为快照张量理论数据规模，不代表完整 GPU 临时显存峰值上界**） | **实际 GPU 临时显存峰值：NOT MEASURED** |

> \*注：`v_proj` 在 GQA 下输出维度 $d_{\text{kv}} < d_{\text{model}}$，此处统一按 $d_{\text{model}}$ 给出快照数据规模的理论估算。需要特别强调：`b_reg` 在微批次前向阶段会构建反向传播计算图并产生中间差值张量，同时受 PyTorch CUDA caching allocator 与碎片影响，因此 **~24.3 MB / ~22.0 MB 仅代表快照数据本体规模，绝不能等同于完整 GPU 临时峰值显存上界**；实际峰值显存严格为 **`NOT MEASURED`**。此外，推理阶段不保存上述两种训练状态，单共享适配器推理参数量与 `seq_lora` 完全一致。

---

## 4. 实测墙钟训练时间对比（来自 `data/results_*.json`）

以下时间包含完整的 4 任务训练 + 每任务后评估（含 MMLU 评测），硬件为 Kaggle Tesla T4 (16GB)：

| 模型 / 实验组 | 方法 | Run IDs | 单次耗时（min） | 均值（min） | 相对 `seq_lora` 开销 |
|---|---|---|---|---|---|
| **Qwen2.5-1.5B (3-Seed)** | `seq_lora` | `run_001 / 009 / 015` | `11.57 / 10.81 / 10.82` | `11.07` | Baseline (0.0%) |
| **Qwen2.5-1.5B (3-Seed)** | `mid_agso_lora` ($\tau=-0.15, \lambda_B=0.05$) | `run_011 / 014 / 016` | `11.17 / 11.12 / 11.05` | `11.11` | **+0.04m (+0.4%)** |
| **Qwen2.5-1.5B (Seed 42)** | `b_anchor_only` ($\lambda_B=0.05$) | `run_013` | `11.39` | `11.39` | -0.18m (-1.6% vs `run_001`) |
| **Qwen2.5-1.5B (Seed 42)** | `mid_agso_lora` ($\tau=0.0, \lambda_B=0.05$) | `run_008` | `11.42` | `11.42` | -0.15m (-1.3% vs `run_001`) |
| **Qwen2.5-1.5B (Seed 42)** | `mid_agso_long_anchor` (160-tok CoT 回放) | `run_012` | `14.77` | `14.77` | **+3.20m (+27.7% vs `run_001`)** |
| **SmolLM2-1.7B (Seed 42)** | `seq_lora` | `run_017` | `7.93` | `7.93` | Baseline (0.0%) |
| **SmolLM2-1.7B (Seed 42)** | `mid_agso_lora` ($\tau=-0.15, \lambda_B=0.05$) | `run_018` | `7.82` | `7.82` | **-0.11m (-1.4%)** |

> 端到端墙钟时间未见显著额外开销，但受云端 GPU 波动与评估耗时占比影响，**仍需在 Phase 2.3 中显式记录 `torch.cuda.max_memory_allocated()` 与每阶段微基准计时**。
