# Phase 2.5.2 最终审查报告：GPU Pilot Readiness Review (`PHASE_2_5_2_FINAL_REPORT.md`)

- **最终结论等级（唯一严格结论）**：**`CONDITIONAL_READY`**
- **执行日期**：2026-12-05
- **执行模式**：**CPU-only / Review-only / 未启动 GPU / 未下载真实模型权重 / 未安装任何依赖**
- **仓库与分支**：`43aquarius/agso-lora-continual-learning` @ `review/phase-2-2-temp`
- **基线 Commit**：Phase 2.5.1-R2.1 (`8ae7e646adfb2d0d37b4ae65aa08dd8bbdcf2e3b`, Parent `2a64780c6bb81b6f86a215d22c53c1330367594a`)
- **受保护 `main` HEAD**：`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`（未修改）
- **受保护生产文件**：仓库实际路径 **`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`**（指令中写作 `loop4_ablation_cross/train_loop4.py` 属于目录名拼写遗漏，如实披露），Blob SHA `9462f2c5aeb8509f52223ebb381a3fecaab4bab5`，SHA-256 `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87`（字节级一致，未修改）

---

## 一、六大关键问题直接回答（Mandatory Direct Answers）

### 1. 现有设计是否有合理把握在 Kaggle T4 16GB 上运行？
**在锁定超参（`B=4, S=384, r=16, grad_accum=4, FP16 基座 + FP32 LoRA`）下，核心显存与架构设计基本可行，但目前仅有“公式估算 + 不含 M5 的历史基线”支撑，尚无含 M5 事务层的真实 T4 峰值显存实测。**
- **Qwen2.5-1.5B**（vs T4 `15,360 MiB`）：代码估算（无 GC, SDPA）`8,383.78 MiB`（余量 `+6,976.22 MiB`）；保守上界（无 GC, 含 Math SDPA FP32 注意力矩阵 + `2,048 MiB` allocator 碎片）`11,522.96 MiB`（余量 **`+3,837.04 MiB`**）。
- **SmolLM2-1.7B**（vs T4 `15,360 MiB`）：代码估算 `7,649.69 MiB`（余量 `+7,710.31 MiB`）；保守上界 `11,640.19 MiB`（余量 **`+3,719.81 MiB`**，因其 MHA `nh=32` 导致 Math SDPA 注意力矩阵达 `1,728 MiB`）。
- **重要边界**：若序列长度放大至 `S=1024`（`B=4`）或 `B=8, S=384` 且不开启 `gradient_checkpointing`，两模型均**必然 OOM**（`17.7–33.2 GiB`）。

### 2. 当前事务系统是否真正适配 CUDA AMP / `GradScaler`？
**否。完全未适配。**
- `phase251_r2_1/cpu_prototype/` 中 `torch.amp.autocast`、`scaler.scale`、`scaler.unscale_`、`scaler.step`、`torch.cuda.synchronize` 与 `opt.step()` 前梯度 `isfinite` 检查 **全部为 `0` 处命中**（`evidence/code_evidence_inventory.json`）。
- 历史通过的 `MockStatefulGradScaler`（`tx_manager.py:248-268`）**仅是 CPU 字典读写桩测试，绝不等于真实 CUDA AMP 已验证**。
- 在 **Scheme B（真实 `GradScaler`）** 下：无 overflow 跳过检测会导致 `scheduler.step()` 在 `optimizer` 未更新时误前进（`tx_manager.py:696-705`），且回滚调用 `scaler.load_state_dict()`（`L384`）不复位内部 `_per_optimizer_states`，下一步必报 `unscale_() already called`。
- 在 **Scheme A（生产 `train_loop4.py` 无 `GradScaler` 方案）** 下：缺少 `autocast`（`trainer.py:250`）以及 `opt.step()` 前 `p.grad` `isfinite` 门控。

### 3. 当前快照和 rollback 设计是否存在显存峰值或异步执行风险？
**是，两者均存在明确代码级缺陷。**
- **回滚双份 GPU 分配与释放顺序错误（`BLK-05`）**：`tx_manager.py:181` `_clone_to_device` 写成 `obj.detach().to(device=device).clone()`，跨设备回滚时在 GPU 上分配**两份**拷贝（叠加旧 `opt.state[p]` 共 3 份，整步峰值 `+90.94 MiB` Qwen / `+86.50 MiB` SmolLM2）；且 `opt.zero_grad(set_to_none=True)` 放在 `finally:`（`L771`，回滚**之后**），OOM 触发回滚时极易引发**二次 OOM** 并锁存 `FATAL_CORRUPTED`。
- **异步执行错误逃逸（`BLK-04`）**：全仓 `0` 处 `torch.cuda.synchronize()`。在 `Task 0`（`not ancs`，`tx_manager.py:538-547`）或 `use_m5=False` 路径下，`opt.step()` 后无任何 `.cpu()` 同步，异步 CUDA 错误可能逃逸出 `execute_step()` 的 `try/except` 事务边界；同时 `except BaseException`（`L735`）未区分可恢复 OOM 与**不可恢复的毒化 CUDA context**（`illegal memory access` / `device-side assert`）。
- **冗余 PCIe 传输**：`trainer.py:258` 每 micro-batch 将 `prev_b_snapshots`（`21.00 MiB`）重复 H2D（4 次/步 = `84.00 MiB/步` = **`12.30 GiB / 150 步`**），总流量达 `307.12–373.41 MiB/步`（Qwen）/ `294.00–357.00 MiB/步`（SmolLM2），且 `has_pin_memory = false`。

### 4. Qwen2.5-1.5B 和 SmolLM2-1.7B 是否已达到真实模型兼容验证标准？
**否。尚未达到。** 必须严格区分五个层级（详见 `MODEL_COMPATIBILITY_AUDIT.md`）：
- **配置兼容**：静态基本兼容（`pruned_heads` 已在 R2.1 纳入校验），但存在 `transformers 4.x` vs `5.x`（`rope_theta` / `rope_parameters` / `layer_types`）跨版本漂移风险；
- **参数命名兼容**：静态及同深度（28L/24L）随机初始化小模型已验证（Qwen 112 模块 / 56 中间层 `8..21`；SmolLM2 96 模块 / 48 中间层 `7..18`；GQA 非方阵 `v_proj` 正确处理）；
- **PEFT 注入兼容**：仅在 `h=64` 小模型跑通 `model_adapter.py`，全尺寸 `1.54B`/`1.71B` 未实例化；
- **实际前向传播兼容**：不含 M5 的历史 `train_loop4.py` 曾在 T4 跑通 `run_013–run_018`（0 NaN），但 `phase251_r2_1` 未加载真实权重且缺 `attention_mask` 透传；
- **实际 CUDA 训练兼容**：**不兼容**（未修 `BLK-01`/`BLK-02`/`BLK-03` 前无法在 CUDA 上运行）。

### 5. 哪些风险可以通过最小 GPU Pilot 验证，哪些必须先修改代码？
- **必须先修改代码（在隔离新目录，经 CPU 回归与复审后再上 GPU）**：
  - `BLK-01 (P0)`：输入 `.to(device)`、`b_reg` device、`torch.amp.autocast('cuda', dtype=torch.float16)`、`attention_mask` 透传；
  - `BLK-02 (P0)`：锁定 Scheme A（加 `p.grad` `isfinite` 门控并 fail-closed 拒绝误传 `GradScaler`）和/或完整实现 Scheme B（`scale/unscale_/step` + overflow skip 检测 + `_per_optimizer_states` 复位）；
  - `BLK-03 (P0)`：`checkpoint.py` 补充 `torch.cuda.get_rng_state_all()` / `set_rng_state_all()` 隔离校验与原子回滚；
  - `BLK-04 (P1)`：非 M5 路径 `torch.cuda.synchronize()` + sticky CUDA context 错误分类器；
  - `BLK-05 (P1)`：`checkpoint.py:641` `bfloat16` 安全指纹（`view(torch.uint8)`）、`_clone_to_device` 改为原地 `copy_`、OOM 回滚前先 `zero_grad` + `empty_cache()`。
- **通过最小 GPU Pilot（零权重下载）实测验证**：
  - Kaggle T4 实际 ECC 后可用显存、`transformers` 版本与 SDPA 实际后端（`mem_efficient` vs `math`）；
  - 真实 `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` 与 allocator 碎片率；
  - 真实 AMP overflow / NaN 梯度 / CUDA OOM / Sticky error（子进程）/ CUDA RNG 比特一致恢复；
  - `307–373 MiB/步` pageable PCIe 传输 + 600 次/步同步 + `56` 模块 CPU FP64 薄 QR/SVD 实际墙钟耗时（`BLK-06`）。

### 6. 现在是否具备申请 GPU Pilot 授权的条件？
**暂不具备直接运行 unmodified `phase251_r2_1` 的授权条件；仅具备“按 `CONDITIONAL_READY` 批准前置整改清单与最小 GPU Pilot 设计方案”的条件。** 必须在独立候选目录完成上述 `BLK-01`–`BLK-05` 整改并再次通过 CPU-only 独立复审后，方可正式申请单次 Kaggle T4 最小 Pilot 执行授权。

---

## 二、为什么结论是 `CONDITIONAL_READY`（以及翻转至 `NOT_READY` 的精确条件）

在四个允许等级中：
- 排除 `READY_FOR_GPU_PILOT_DESIGN_APPROVAL`：存在 3 个 **P0** 代码硬阻塞，未经修改直接上 GPU 必然崩溃或破坏 AMP 语义。
- 排除 `INSUFFICIENT_EVIDENCE`：全部 7 个原型源文件（`3,716` 行）、生产脚本（`608` 行）、历史 6 组 T4 运行记录及两模型公开 HF `config.json` 均已逐行核验，关键问题已精确定位到行号。
- **选择 `CONDITIONAL_READY`** 而非 `NOT_READY`：核心架构（FP16 冻结基座 + FP32 LoRA + CPU 常驻 FP64 `FactoredAnchorBank` + 事务化单步提交 + 任务边界原子 checkpoint）**没有根本性架构或显存不可行缺陷**；T4 `15,360 MiB` 在锁定 `B=4, S=384` 下即使按保守上界仍有 `+3.72 ~ +3.84 GiB` 余量（开 GC 可达 `+8.14 ~ +9.31 GiB`），且 3 个 P0 均为**边界清晰、局部可修的工程集成缺口**。
- **翻转至 `NOT_READY` 的精确条件**（若满足任一条，须立即降级）：
  1. 有人试图**不修复 `BLK-01`–`BLK-03`** 直接用现版 `phase251_r2_1` 申请启动 GPU；
  2. 正式实验要求将序列长度提高至 `S >= 1024`（`B=4`）且禁止开启 `gradient_checkpointing`；
  3. GPU Pilot 阶段 D 实测发现 `peak_reserved_vram > 13,500 MiB`（开 GC 后仍超限）或 CPU FP64 M5 求解单步耗时 `> 4,000 ms` 导致单次实验超 Kaggle 免费配额/超时。

---

## 三、四类证据严格拆分表（严禁混包装）

| 证据类别 | 具体结论（每一项严格对应真实来源） |
|---|---|
| **1. 已由实际测试证明** | • `phase251_r2_1` 在 **CPU-only** 小模型（`h=64`, 28L/24L）上通过 `7/7` 测试套件（R2.1 `8ae7e646` 独立审核 `PASS`），含 `prev_b_snapshots` 原子回滚与 `pruned_heads` 校验。<br>• **不含 M5 事务层**的 `train_loop4.py` 曾在 Kaggle T4 (`PyTorch 2.11.0+cu130`) 跑通 `run_013–run_018`（Qwen `10.82–11.39 min`、SmolLM2 `7.82–7.93 min`，全部 `nan_detected=False`，0 OOM）。<br>• 本阶段基线核验命令、`compute_t4_audit.py` 与 `static_code_audit.py` 均在 CPU 复现运行通过（`exit 0`）。 |
| **2. 已由静态代码审查证明** | • `phase251_r2_1` 全部 13 项 CUDA/AMP/pinned/BF16 安全检查命中数为 `0`（`evidence/code_evidence_inventory.json`）。<br>• `BLK-01`（缺 `.to(device)`/`autocast`）、`BLK-02`（无 `scaler.scale/unscale_/step`、误推 `scheduler`、缺 `p.grad` `isfinite`）、`BLK-03`（缺 CUDA RNG）、`BLK-04`（缺 `synchronize` 与 sticky 错误分类）、`BLK-05`（`bfloat16` `.numpy()` 崩溃、`_clone_to_device` 双分配、`zero_grad` 晚于回滚、`b_reg` 每 micro-batch 重复 H2D）。<br>• 生产文件实际路径为 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`（Blob SHA 与 SHA-256 与基线完全一致）。 |
| **3. 仅由公式估算** | • 两模型 14 项 T4 显存预算（Qwen `8,383.78` 估算 / `11,522.96 MiB` 保守上界；SmolLM2 `7,649.69` / `11,640.19 MiB`）及 40 行敏感性矩阵。<br>• 两模型精确参数量（`1.5437B` / `1.7114B`）、AnchorBank CPU 占用（`265.13` / `252.00 MiB`）与 checkpoint `2×–3×` CPU 尖峰（`1.13–1.55 GiB`）。<br>• 每步 PCIe 传输量（Qwen `307.12–373.41 MiB/步`、SmolLM2 `294.00–357.00 MiB/步`、`b_reg` 冗余 `12.30 GiB / 150 步`）。 |
| **4. 尚无证据（TBD）** | • 真实 Kaggle T4 当前容器的 ECC 后可用显存、`torch.cuda.max_memory_reserved()` 与 allocator 碎片率。<br>• T4 (`sm_75`) 上带 padding `attention_mask` 实际调度的 SDPA 后端（`mem_efficient` vs `math`）。<br>• 真实 `torch.amp.GradScaler` 在 T4 上 overflow 跳过与事务回滚后的状态一致性。<br>• 真实 CUDA OOM / sticky error 下的回滚行为与 Kaggle 2–4 vCPU 上 `8,400` 次全尺寸 FP64 薄 QR/SVD 实际墙钟耗时。<br>• 真实 `Qwen2.5-1.5B-Instruct` 与 `SmolLM2-1.7B-Instruct` 权重（不可变 40-hex commit SHA）加载后的 `phase251` 端到端前向/训练兼容性。 |

---

## 四、本阶段交付文件清单（全部位于 `temp_review_phase2/phase252/`）

1. `BASELINE_VERIFICATION.md` — Git/SHA/环境基线核验与生产文件路径差异披露
2. `GPU_MEMORY_BUDGET.md` — Qwen2.5-1.5B 与 SmolLM2-1.7B 14 项显存预算、CPU RAM 预算与敏感性矩阵
3. `CUDA_AMP_TRANSACTION_AUDIT.md` — Scheme A vs B 对比、6 个必答问题与 11 项 AMP/GradScaler 审查
4. `DEVICE_TRANSFER_AND_SNAPSHOT_AUDIT.md` — 7 大操作 × 8 项问题矩阵、PCIe 清单、FP64 1/32 速与 CPU offload 权衡
5. `MODEL_COMPATIBILITY_AUDIT.md` — 5 层兼容性分离结论、11 项结构检查与逐模块 LoRA/Anchor 维度表
6. `CUDA_FAILURE_RECOVERY_MATRIX.md` — 10 类故障 × 8 项恢复问题矩阵与保守恢复策略
7. `GPU_PILOT_MINIMAL_TEST_PLAN.md` — A/B/C/D 最小 GPU Pilot 验证方案（设计文档，**未执行**）
8. `BLOCKER_REGISTER.md` — 7 项 P0/P1/P2 阻塞项登记表、精确代码行号与准出门槛
9. `PHASE_2_5_2_FINAL_REPORT.md` — 本最终审查报告
10. `evidence/` — 可复现 CPU-only 审计脚本与原始输出：
    - `compute_t4_audit.py`、`static_code_audit.py`
    - `t4_memory_and_pcie_budget.json`、`t4_sensitivity_matrix.csv`、`hf_public_config_metadata.json`
    - `code_evidence_inventory.json`、`transfer_and_snapshot_sites.csv`、`phase251_r2_1_integrity_sha256.csv`
    - `phase252_static_check.json`（交付完整性与 CSV/语法静态校验报告）
    - `SHA256SUMS.txt`（本阶段全部交付文件 SHA-256 清单）

---

## 五、停止与等待审核声明

按照 Phase 2.5.2 指令要求：本阶段在提交 `temp_review_phase2/phase252/` 至 `review/phase-2-2-temp` 并验证 `main`、生产文件与历史 `phase251_r2_1/` 零改动后**立即停止**。**不**自动合并 `main`，**不**自动修改历史/生产代码，**不**自行进入整改编码或启动任何 Kaggle GPU Pilot，等待独立审核意见。
