# Phase 2.5.2 T4 显存预算公式修正与不确定性勘误报告 (`GPU_MEMORY_BUDGET_CORRECTION.md`)

> **历史文件不可变性说明（Boundary Compliance Note）**：Phase 2.5.3 指令同时要求“修正 `compute_t4_audit.py` 少算 `1*h` 的公式并更新对应数值（§八）”与“**不得修改 Phase 2.5.2 的任何历史文件、所有修改仅发生在 `temp_review_phase2/phase253/`（§一第 4–5 条、§十二、§十三第 1–2 条）**”。为严格遵守保护基线（历史 Phase 2.5.2 Commit `b91be2d8` 与目录 `temp_review_phase2/phase252/` **零字节改动**），本报告与重新生成的修正版脚本/JSON/CSV 全部交付于 `temp_review_phase2/phase253/`，并以逐项 Before→After 勘误表形式完整覆盖 `GPU_MEMORY_BUDGET.md` 与 `PHASE_2_5_2_FINAL_REPORT.md` 的全部对应数值。

> **证据等级声明**：本报告全部数值仍属于**公式修正估算值**（基于公开 HuggingFace `config.json` 元数据），**绝非真实 Kaggle T4 GPU `torch.cuda.max_memory_reserved()` 实测值**。

## 1. 核查结论：确认 Phase 2.5.2 确实少算了 `1 × h`

核查只读历史文件 `temp_review_phase2/phase252/evidence/compute_t4_audit.py:122-123`：

```python
# Line 122 (comment):
# attn_in(h) + q,k,v(h+2*dkv) + attn_out(h) + mlp_in(h) + gate,up,silu(3*inter) + 2*norm(2*h) + 4*LoRA_r
# Line 123 (Phase 2.5.2 buggy code):
act_pl_mib = (2 * B * S * (5 * h + 2 * dkv + 3 * inter + 4 * r)) / MIB
```

逐项求和注释中的 `h` 系数：`attn_in (1h) + q (1h) + attn_out (1h) + mlp_in (1h) + 2*norm (2h) = 6*h`（**而非 `5*h`**）！

- **少算增量公式**：$\Delta_{\text{no-GC}} = L \cdot 2 B S h / 2^{20}$；$\Delta_{\text{with-GC}} = 2 B S h / 2^{20}$。
- **Qwen2.5-1.5B**（`L=28, B=4, S=384, h=1536`）：单层少算 **`+4.50 MiB`**，28 层无 GC 少算 **`+126.00 MiB`**。
- **SmolLM2-1.7B**（`L=24, B=4, S=384, h=2048`）：单层少算 **`+6.00 MiB`**，24 层无 GC 少算 **`+144.00 MiB`**。
- 已在 `temp_review_phase2/phase253/evidence/compute_t4_audit.py` 中修正为 `6 * h + 2 * dkv + 3 * inter + 4 * r`，并由 `test_phase253_cuda_remediation.py` Suite `H4` 独立公式复核通过（误差 `< 1e-9`）。

## 2. 对应 `GPU_MEMORY_BUDGET.md` & `PHASE_2_5_2_FINAL_REPORT.md` 勘误对比表（`B=4, S=384, r=16`，单位：MiB）

### 2.1 Qwen2.5-1.5B-Instruct（`1.5437B`，vs T4 `15,360 MiB` / ECC `14,900 MiB`）

| 指标 | Phase 2.5.2 原值 (`5*h`) | Phase 2.5.3 修正值 (`6*h`) | 差值 $\Delta$ | 余量 vs `15,360 MiB` | 余量 vs `14,900 MiB` (ECC) |
|---|---:|---:|---:|---:|---:|
| `07_act_no_gc_mem_eff_sdpa` | `2,882.25` | **`3,008.25`** | `+126.00` | — | — |
| `07b_act_with_grad_ckpt` | `228.94` | **`233.44`** | `+4.50` | — | — |
| `total_theoretical_min_gc_no_ctx` | `4,685.46` | **`4,689.96`** | `+4.50` | — | — |
| `total_code_est_no_gc_sdpa` | `8,383.78` | **`8,509.78`** | `+126.00` | `+6,850.22` | `+6,390.22` |
| `total_code_est_with_gc` | `5,730.46` | **`5,734.96`** | `+4.50` | `+9,625.04` | `+9,165.04` |
| `total_conservative_upper_no_gc` (0% 误差) | `11,522.96` | **`11,648.96`** | `+126.00` | `+3,711.04` | `+3,251.04` |
| `total_conservative_upper_no_gc` (**+25% 激活误差**) | *未纳入* | **`12,401.03`** | `+752.06` vs 0% | `+2,958.97` | `+2,498.97` |
| `total_conservative_upper_no_gc` (**+40% 激活误差**) | *未纳入* | **`12,852.26`** | `+1,203.30` vs 0% | **`+2,507.74`** | **`+2,047.74`** |
| `total_conservative_upper_with_gc` (0% 误差) | `7,223.65` | **`7,228.15`** | `+4.50` | `+8,131.85` | `+7,671.85` |
| `total_conservative_upper_with_gc` (**+40% 激活误差**) | *未纳入* | **`7,321.53`** | `+93.38` vs 0% | **`+8,038.47`** | **`+7,578.47`** |

### 2.2 SmolLM2-1.7B-Instruct（`1.7114B`，vs T4 `15,360 MiB` / ECC `14,900 MiB`）

| 指标 | Phase 2.5.2 原值 (`5*h`) | Phase 2.5.3 修正值 (`6*h`) | 差值 $\Delta$ | 余量 vs `15,360 MiB` | 余量 vs `14,900 MiB` (ECC) |
|---|---:|---:|---:|---:|---:|
| `07_act_no_gc_mem_eff_sdpa` | `2,740.50` | **`2,884.50`** | `+144.00` | — | — |
| `07b_act_with_grad_ckpt` | `258.19` | **`264.19`** | `+6.00` | — | — |
| `total_theoretical_min_gc_no_ctx` | `4,122.38` | **`4,128.38`** | `+6.00` | — | — |
| `total_code_est_no_gc_sdpa` | `7,649.69` | **`7,793.69`** | `+144.00` | `+7,566.31` | `+7,106.31` |
| `total_code_est_with_gc` | `5,167.38` | **`5,173.38`** | `+6.00` | `+10,186.62` | `+9,726.62` |
| `total_conservative_upper_no_gc` (0% 误差) | `11,640.19` | **`11,784.19`** | `+144.00` | `+3,575.81` | `+3,115.81` |
| `total_conservative_upper_no_gc` (**+25% 激活误差**) | *未纳入* | **`12,505.32`** | `+721.13` vs 0% | `+2,854.68` | `+2,394.68` |
| `total_conservative_upper_no_gc` (**+40% 激活误差**) | *未纳入* | **`12,937.99`** | `+1,153.80` vs 0% | **`+2,422.01`** | **`+1,962.01`** |
| `total_conservative_upper_with_gc` (0% 误差) | `6,053.88` | **`6,059.88`** | `+6.00` | `+9,300.12` | `+8,840.12` |
| `total_conservative_upper_with_gc` (**+40% 激活误差**) | *未纳入* | **`6,165.55`** | `+105.68` vs 0% | **`+9,194.45`** | **`+8,734.45`** |

## 3. 关键新发现：纳入 `+40%` 激活误差后的临界翻转（`B=4, S=512` 翻转为 OOM！）

完整 40 行敏感性矩阵见 `evidence/t4_sensitivity_matrix.csv`；完整 **360 行多因子不确定性矩阵**（激活 `−40%, −25%, 0%, +25%, +40%` × SDPA `mem_efficient / math_fp16 / math_fp32_worst` × allocator `1024 / 1536 / 2048 MiB` × GC `False / True` × `S ∈ {384, 512}`）见 `evidence/t4_uncertainty_sensitivity.csv`。

| 模型 | $B$ | $S$ | 修正估算 (SDPA) | 保守上界 (0% 误差) | 保守上界 (**+40% 激活误差**) | 无 GC 能否放下 (+40%) | 含 GC 保守上界 (+40%) |
|---|---:|---:|---:|---:|---:|---|---:|
| Qwen2.5-1.5B | 2 | 384 | `6,337.96` | `8,465.03` | `9,066.68` | True | `6,045.31` |
| **Qwen2.5-1.5B** | **4** | **384** | **`8,509.78`** | **`11,648.96`** | **`12,852.26`** | **True (`+2,507.74`)** | **`7,321.53`** |
| Qwen2.5-1.5B | 4 | 512 | `9,957.65` | `14,275.59` | **`15,879.99`** | **False (OOM `-519.99`!)** | `8,172.34` |
| Qwen2.5-1.5B | 4 | 1024 | `15,749.15` | `27,302.09` | **`30,510.89`** | **False (OOM)** | `11,575.59` |
| Qwen2.5-1.5B | 8 | 384 | `12,853.40` | `18,016.84` | **`20,423.44`** | **False (OOM)** | `9,873.96` |
| SmolLM2-1.7B | 2 | 384 | `6,135.44` | `8,685.94` | `9,262.84` | True | `5,620.62` |
| **SmolLM2-1.7B** | **4** | **384** | **`7,793.69`** | **`11,784.19`** | **`12,937.99`** | **True (`+2,422.01`)** | **`6,165.55`** |
| SmolLM2-1.7B | 4 | 512 | `8,899.19` | `15,001.69` | **`16,540.09`** | **False (OOM `-1,180.09`!)** | `6,528.84` |
| SmolLM2-1.7B | 4 | 1024 | `13,321.19` | `33,631.69` | **`36,708.49`** | **False (OOM)** | `7,981.99` |
| SmolLM2-1.7B | 8 | 384 | `11,110.19` | `17,980.69` | **`20,288.29`** | **False (OOM)** | `7,255.42` |

- **对 Phase 2.5.2 原始结论的影响**：原始审计结论 **`CONDITIONAL_READY` 保持不变**（在锁定 `B=4, S=384` 下，即便同时叠加 `6*h` 修正、`+40%` 激活误差、worst-case `math_fp32` SDPA 与 `2,048 MiB` allocator 碎片，两模型仍分别保留 `+2,507.74 MiB` 与 `+2,422.01 MiB` 余量；扣除 ECC 后仍有 `+2,047.74 MiB` 与 `+1,962.01 MiB`）。
- **重要收紧**：若未来任务将 `MAX_LEN` 扩展到 `S=512`（`B=4`），**必须强制开启 `gradient_checkpointing` 或降为 `B=2, grad_accum=8`**，不能再认为无 GC 下安全。
- **Phase 2.5.3 GPU 缓存净开销**：启用 `use_gpu_runtime_cache=True` 仅增 `+55.78 MiB`（Qwen）/ `+52.50 MiB`（SmolLM2），而原地 `copy_` 回滚消除了 `90.94 MiB`（Qwen）/ `86.50 MiB`（SmolLM2）的整步回滚双分配峰值，**净峰值反而下降 ~`34–35 MiB`**。
