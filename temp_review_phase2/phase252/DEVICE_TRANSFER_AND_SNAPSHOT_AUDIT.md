# CPU/GPU 数据迁移与快照开销审计 (`DEVICE_TRANSFER_AND_SNAPSHOT_AUDIT.md`)

- **静态扫描证据**：`evidence/transfer_and_snapshot_sites.csv`（跨 8 个源文件共命中 **`165` 行**），`evidence/code_evidence_inventory.json`
- **传输量计算依据**：`evidence/compute_t4_audit.py` → `evidence/t4_memory_and_pcie_budget.json`
- **硬件假设**：Kaggle Tesla T4 典型通过 PCIe Gen3 x8/x16 连接主机，**实测 pageable（非 pinned）内存单向带宽常见约 `3–6 GB/s`**（pinned 内存约 `10–12 GB/s`），但**当前容器真实带宽尚无实测证据**，且原型代码中 `has_pin_memory = false`、`has_non_blocking_copy = false`（0 处使用）。

## 1. 七大核心操作 × 八项问题审查矩阵

| 操作 | 1. 实际存放设备 | 2. CPU↔GPU 拷贝 | 3. 同步阻塞 | 4. 隐式 `.cpu()/.to()/.clone()` | 5. 额外临时副本 | 6. 事务中 OOM 风险 | 7. 异步回滚不完整风险 | 8. 设备不一致风险 |
|---|---|---|---|---|---|---|---|---|
| **1. Adapter 参数快照** (`tx_manager.py:487-498`) | 源在 GPU，目标 `snaps` 在 **CPU** | **是（D2H）**：每步全模块 $A, B$ + AdamW $m, v$ | **是**：`.cpu()` 对 pageable 内存触发当前 stream 隐式同步 | `m["B"].detach().cpu().clone()` + `fast_clone_obj`（`L167` `.detach().cpu().clone()`） | **是（CPU 双份）**：`.cpu()` 在 CUDA 源上已分配新 CPU 张量，紧接 `.clone()` 再复制一份！ | 低（GPU 无新增；CPU `+132.56 MiB` Qwen） | 低（D2H 已同步） | 低（源在同设备） |
| **2. Adapter 参数恢复** (`tx_manager.py:307-341, 177-188`) | 快照 CPU → 写回 GPU | **是（H2D + 回读 D2H）** | **是**：`recursive_state_equal`（`L195`）与 `torch.equal(..., .cpu())`（`L336`）触发 D2H 同步 | **`_clone_to_device`（`L181`）执行 `.to(device=dev).clone()`** | **是（GPU 双份！）**：`opt.state[p]` 替换期间，旧 GPU 张量 + `.to(dev)` + `.clone()` 同时存活，整步回滚峰值 `+90.94 MiB`（Qwen） | **中（尤其在 OOM 触发回滚时！）** 见 §4 | 中：无 `torch.cuda.synchronize()` 覆盖异常 CUDA context | 低（显式取 `m["B"].device`） |
| **3. AnchorBank 创建与更新** (`m5_math.py:129-148`) | **CPU**（FP64 NumPy） | **是（D2H，每任务 1 次）** | **是**（`.cpu()`） | `m["B"].detach().cpu().double().numpy()`（`L143-144`） | 单模块逐一提升 FP64，CPU 瞬态低（`<12 MiB`） | 低（仅任务末尾执行） | 低（任务结束边界） | 低 |
| **4. SubspaceBank 创建/更新与 AGSO 投影** (`m5_math.py:181-216`) | 基 `self.bases` 存 **CPU**（FP32） | 更新：H2D+SVD+D2H；步内投影：每步 H2D | 更新：`L189 .item()` 与 `L191 .cpu()` 同步；投影：**`L213 .item()` 每模块同步 56 次/步！** | `L184 .to(new_vecs.device)`；`L205 .to(device=g.device)` | 更新时 GPU 瞬态 `combined` + SVD（最大 `10.94 MiB`） | 低 | 低 | 低（显式 `.to(device)`） |
| **5. Prev-B 快照与 `b_reg`** (`trainer.py:254-259, 458`) | 存 **CPU**（FP32 `21.00 MiB`） | **是（每 micro-batch H2D `21.00 MiB`！）** | 隐式 pageable H2D 阻塞 | `trainer.py:258` `prev_b_snapshots[n].to(p.device)` | **是（4 micro-batch/step = `84.00 MiB/step`）**，且留存于 autograd 计算图 | 低–中（`+21.00 MiB`/micro-batch） | 低 | **高（`BLK-01`）：`trainer.py:255` `b_reg = torch.tensor(0.0, dtype=torch.float32)` 在 CPU 创建，首次 `+` 虽依赖 PyTorch 0-D CPU 标量广播规则，但语义危险且 `trainer.py:249` 输入 `inp` 未 `.to(device)` 必崩！** |
| **6. Checkpoint 保存与加载** (`checkpoint.py:638-641, 818-835, 1069-1169`) | 磁盘 + **CPU** | 保存：D2H；加载：H2D + D2H 回读校验 | **是**（`.cpu()` + `os.fsync`） | `L638 .cpu().contiguous()`；`L1079 .to(device=p.device)`；`L1094 .cpu()` | **高（CPU `2×–3×` 峰值：`1,198.53–1,554.22 MiB`）** | 低（GPU 逐参数 `p.copy_`） | **中**：加载失败回滚无 `torch.cuda.synchronize()` | **`BLK-05`：`L641 arr.numpy().tobytes()` 遇 `bfloat16` 直接 `TypeError` 崩溃** |
| **7. RNG 状态保存与恢复** (`checkpoint.py:776-780, 1070-1089, 1154-1162`) | 仅 **CPU** | **无（缺失 CUDA RNG！）** | 无 | `torch.get_rng_state().clone()` | 极小（~5 KB） | 无 | **高（`BLK-03`）**：CUDA dropout/sampling 状态完全未保存或回滚 | `set_rng_state` 仅接收 CPU `ByteTensor` |

## 2. 迁移与快照数据量清单（`B=4, S=384, r=16, grad_accum=4`，`150` 优化步 = 3 个有锚点任务 × 50 步）

数据直接来自 `evidence/t4_memory_and_pcie_budget.json`：

| 函数 / 位置 | 张量内容 | 方向 | 频次 | Qwen2.5-1.5B (MiB/步) | SmolLM2-1.7B (MiB/步) | 公式 |
|---|---|---|---|---:|---:|---|
| `tx_manager.py:487-498` | 全模块 $A, B$ + AdamW $m, v$ (FP32) | D2H | 每步 1 次 | `132.56` | `126.00` | $3 \times 4 P_{\text{LoRA}} / 2^{20}$ |
| `tx_manager.py:564-565` | 中间层 $B_{\text{new}}, A_{\text{new}}$ (FP32) | D2H | 每步 1 次 | `22.09` | `21.00` | $4 P_{\text{LoRA,mid}} / 2^{20}$ |
| `tx_manager.py:598-605` | 中间层写回 $A_{\text{cast}}$ (FP32, 最坏全激活) | H2D | 每步 ≤1 次 | `11.59` | `10.50` | $4 P_{A,\text{mid}} / 2^{20}$ |
| `tx_manager.py:610-614` | 中间层权威回读 $B_{\text{act}}, A_{\text{act}}$ | D2H | 每步 1 次 | `22.09` | `21.00` | $4 P_{\text{LoRA,mid}} / 2^{20}$ |
| `trainer.py:258` | `prev_b_snapshots` × 4 micro-batch | H2D | **每步 4 次** | **`84.00`** | **`84.00`** | $\text{grad\_accum} \times 4 P_{B,\text{all}} / 2^{20}$ |
| `m5_math.py:205` | `SubspaceBank` `u_hist` (`k=48` FP32) | H2D | 每步 1 次 | `34.78` | `31.50` | $4 \sum_{\text{mid}} d_{\text{in}} k / 2^{20}$ |
| `adamw_sync.py:176-184` | S3c 额外：$m_A, m_B$ D2H + H2D（最坏全改） | D2H+H2D | 每步 ≤1 次 | `+44.19` | `+42.00` | $2 \times 4 P_{\text{LoRA,mid}} / 2^{20}$ |
| `adamw_sync.py:207-208` | S3f 额外再加：$v_A, v_B$ D2H | D2H | 每步 ≤1 次 | `+22.09` | `+21.00` | $4 P_{\text{LoRA,mid}} / 2^{20}$ |
| **合计（S1 保守基线）** | — | 双向 | 每步 / 150 步 | **`307.12` MiB/步 (`44.99 GiB`)** | **`294.00` MiB/步 (`43.07 GiB`)** | — |
| **合计（S3c）** | — | 双向 | 每步 / 150 步 | **`351.31` MiB/步 (`51.46 GiB`)** | **`336.00` MiB/步 (`49.22 GiB`)** | — |
| **合计（S3f）** | — | 双向 | 每步 / 150 步 | **`373.41` MiB/步 (`54.70 GiB`)** | **`357.00` MiB/步 (`52.29 GiB`)** | — |

> **显著冗余浪费**：仅 `trainer.py:258` 的 `prev_b_snapshots` 在 4 个 micro-batch 中重复 H2D，单个 150 步实验就白白传输 **`12.30 GiB`**（两模型相同），而该张量常驻 GPU 仅需 **`21.00 MiB`**（占 T4 显存的 **`0.14%`**）！

## 3. 四个重点深度分析

### 3.1 当前 CPU 测试中的快照时间能否外推到 T4？

**不能。** 原因有三：
1. **维度差两个数量级**：CPU 原型测试模型 `hidden_size=64, intermediate_size=128`（`model_adapter.py:187-188`），快照仅几百 KB，完全命中 L2/L3 CPU cache；真实模型快照为 **`132.56 MiB/步`（Qwen）/ `126.00 MiB/步`（SmolLM2）**，跨越主机 DRAM 与 PCIe 总线。
2. **拷贝路径本质不同**：CPU-only 下的 `.cpu().clone()` 是纯 `memcpy`；CUDA 下的 `.cpu()` 涉及 **CUDA stream 排空同步 + GPU GDDR6 读取 + PCIe DMA + 未锁页临时 staging buffer 分配**。
3. **隐式同步碎片化**：`tx_manager.py` 在循环内逐模块调用 `.cpu()` 与 `.item()`（`112×4 = 448` 次快照张量 D2H + `56` 次 AGSO `.item()` + `56×2` 次 M5 D2H/回读），产生超过 **600 次/步** 的小粒度 PCIe/同步往返，在真实 T4 上启动延迟（kernel launch + driver sync）不可忽略。

### 3.2 FP64 endpoint / M5 求解在 GPU vs CPU 上的额外开销

- **NVIDIA T4（Turing `sm_75`）硬件事实**：T4 的 FP64 峰值算力仅为 FP32 的 **`1/32`**（约 `0.25 TFLOPS` vs `8.1 TFLOPS` FP32 / `65 TFLOPS` FP16 Tensor Core），且无 FP64 Tensor Core。
- **当前架构选择合理性**：`phase251_r2_1` 将 FP64 `FactoredAnchorBank` 与薄 QR/SVD QP 求解全部放在 CPU NumPy/LAPACK 执行（`m5_math.py:252-257, 468`），**避免了 T4 1/32 速 FP64 瓶颈与额外 `265–442 MiB` GPU 显存占用**。
- **尚未验证的 CPU 侧瓶颈（`BLK-06`）**：Kaggle 免费 T4 实例通常仅分配 `2–4` 个共享 vCPU。真实维度下，每步需对 **`56` 个中间层模块（Qwen，最大 `8960×16` SVD + `8960×32` QR）** 执行 FP64 数值求解，全实验 150 步共 **`8,400` 次模块求解**（SmolLM2 为 `48×150 = 7,200` 次）。纯 PCIe 传输在 `4 GB/s` pageable 带宽下约 `77–93 ms/步`（150 步约 `11.5–14.0 s`），但 **CPU 多轮薄 QR/SVD + 600 次同步往返的实际墙钟时间尚无实测证据**，可能将原本 `~11.1 min`（Qwen）/ `~7.8 min`（SmolLM2）的运行时间显著拉长。

### 3.3 多层 LoRA 参数快照与回滚的峰值显存

- 若将 `snaps` 改为 GPU 常驻：占用 **`132.56 MiB`（Qwen）/ `126.00 MiB`（SmolLM2）**（仅占 T4 `15,360 MiB` 的 **`0.86%`**！）。
- 当前 CPU 快照在**回滚瞬间**由于 `tx_manager.py:181` 的 `_clone_to_device` 写成 `obj.detach().to(device=device).clone()`：
  - 当源 `obj` 在 CPU、目标 `device` 在 CUDA 时，`.to(device=device)` 已经创建了一个全新的 GPU 张量；
  - 紧随其后的 `.clone()` **在 GPU 上立即再分配第二份完全相同的张量**！
  - 叠加 `opt.state[p]` 尚未释放的旧 GPU 张量，单参数回滚瞬间 GPU 同时存在 **3 份**该参数状态张量。若回滚正是由 **CUDA OOM** 触发的，这种多余分配会**大幅提高二次 OOM 并锁存 `FATAL_CORRUPTED` 的概率**（`BLK-05`）。
  - 隔离修复建议：回滚 `opt.state[p]` 时若目标张量已存在且 shape/dtype/device 一致，改用**原地 `dst.copy_(src)`**（零新增 GPU 分配），`_clone_to_device` 仅在同设备时 `.clone()`。

### 3.4 CPU Offload 是否一定更好？（权衡分析，拒绝教条）

**不一定。对不同数据结构应区别对待，而非一刀切 CPU offload：**

| 数据结构 | GPU 占用（Qwen） | 放在 GPU 的利弊 | 放在 CPU 的利弊 | 推荐策略 |
|---|---:|---|---|---|
| `prev_b_snapshots` | **`21.00 MiB`**（0.14%） | 省掉 **`12.30 GiB`** 重复 H2D 传输（每步 4 次），零代码复杂度 | 每次 micro-batch 重复拷贝，白白拖慢训练 | **建议移回 GPU 常驻** |
| `SubspaceBank` (`k=48/64`) | **`34.78 / 46.38 MiB`**（0.30%） | 省掉每步 `34.78 MiB` H2D（150 步 `5.1 GiB`），消除 AGSO 拷贝 | 每次优化步全量 H2D 56 个矩阵 | **建议 GPU 常驻**（或保留开关） |
| 单步 `snaps`（$A,B,m,v$） | **`132.56 MiB`**（0.86%） | 省掉每步 `132.56 MiB` D2H（150 步 `19.4 GiB`），但 **OOM 或 CUDA context 损坏时快照一并受损** | 多 `19.4 GiB` 传输，但在可恢复场景下隔离于 GPU 显存压力之外 | **T4 16GB 下可先保留 CPU 快照保安全，或用 pinned memory 优化** |
| `FactoredAnchorBank`（FP64） | `265.13–441.88 MiB`（1.7–2.9%） | T4 FP64 仅 1/32 速，放 GPU 既占显存又慢 | 与 CPU NumPy/LAPACK FP64 求解器零拷贝衔接 | **必须保留 CPU 常驻** |

> 即使在 `B=4, S=384` 下把 `prev_b_snapshots` + `SubspaceBank`（合计 `55.8–67.4 MiB`）放回 GPU，总显存增幅不足 **`0.45%`**，却能立刻砍掉 **`118.78 MiB/步`（占 S1 总 PCIe 流量的 `38.7%`）**！反之，若把 `FactoredAnchorBank` 放上 T4，则是显存与算力双输。
