# Phase 2.5.4-R1 最终报告：Kaggle T4 真实 CUDA 最小试点

**最终判定状态：`PASS_REAL_CUDA_MINIMAL_PILOT`**

- **仓库**：`43aquarius/agso-lora-continual-learning`
- **工作分支**：`review/phase-2-2-temp`
- **起始提交**：`7e932eb6d1740a9b66f062af2c2ad2ef50c49281`（Phase 2.5.4）
- **被测候选代码来源**：`temp_review_phase2/phase253_r1/cpu_prototype/`（提交 `ccb39758572513dffb57b279cd8737275bc09818`，7 个 `.py` 文件原文内嵌并在导入前逐文件校验 SHA-256，**零修改**）
- **受保护 `main` HEAD**：`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`（未修改、未合并）
- **受保护生产脚本**：`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`（Blob SHA `9462f2c5aeb8509f52223ebb381a3fecaab4bab5`、SHA-256 `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87`，未修改）
- **Kaggle 账号标识**：`merivirrat`（仅记录账号标识，不包含任何密钥、Token 或 Cookie）
- **Kaggle 试点内核**：`merivirrat/agso-lora-phase-2-5-4-r1-minimal-cuda-pilot`（`https://www.kaggle.com/code/merivirrat/agso-lora-phase-2-5-4-r1-minimal-cuda-pilot`，私有 `is_private=true`，断网 `enable_internet=false`，硬超时 `1200s`）
- **授权边界声明**：本阶段仅为 Phase 2.5.4-R1 受控最小真实 CUDA 试点，**不是**正式训练实验，**不是** M1–M5，**不构成**后续所有 GPU 实验的自动授权。

## 1. 两次内核版本执行透明披露（v1 → v2）

为保证独立审核的 100% 透明性，仓库同时完整保留同一 Kaggle 内核 `merivirrat/agso-lora-phase-2-5-4-r1-minimal-cuda-pilot` 的 **Version 1**（`kaggle_outputs_v1/` 与 `kaggle_pulled_notebook_v1/`）与 **Version 2**（`kaggle_outputs/` 与 `kaggle_pulled_notebook/` 及顶层规范文件）全部原始证据。全程仅使用 **1 个 Kaggle 账号（`merivirrat`）**、**1 个内核（无并行 Notebook、无自动重试循环）**，且两次运行均 **100% 未修改 Phase 2.5.3-R1 候选代码**：

| 版本 | 授权来源 | 推送时间 (UTC) | 活跃窗口 (UTC) | Kaggle 状态 | 计费 GPU 时长 | 结果与变更说明 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Version 1** | Phase 2.5.4-R1 任务书首次试点 | `2026-12-06T04:19:39Z`（排队约 6h54m） | `11:13:46.38Z .. 11:14:43.83Z` | `ERROR` | `83.176s` | `PRE_00` (`7/7`)、`PRE_01` (`1/1`)、`P0` (`14/14`)、`P1` (`3/3`)、`P2` (`7/7`) 全部 `PASS`；`P3` `6/7`（仅 `P3_07` 因测试脚本新建 cosine scheduler 时设 `num_warmup_steps=1` 导致第 0 步 `lr=0.0`、`changed_lora=0/32`）；`P4`/`P5` 未执行（因测试脚本 Cell 7 顶层作用域使用 `nonlocal` 触发 `SyntaxError`）。 |
| **Version 2** | 用户审阅 v1 后明确授权补跑完整版 | `2026-12-06T12:01:35Z`（几乎零排队） | `12:01:52.62Z .. 12:02:52.48Z` | `COMPLETE` | `85.068s` | 仅修复测试 Notebook 自身 2 处脚本问题（`P3`/`P5` scheduler `num_warmup_steps: 1 -> 0` 使单步续训在 `lr=5e-4` 下生效；`P4` Cell 7 `nonlocal` 改为字典 `cum_peak`）及规范 slug 与 cell `id`。**Preflight + P0–P5 全部 100% 真实执行并通过**（`PASS_REAL_CUDA_MINIMAL_PILOT`）。 |

- **合计 Kaggle 计费 GPU 时长（v1 + v2）**：`168.244s`（约 **2 分 48.2 秒**；原始 API 字段 `"168.244.0s"`），仅占 20 分钟单次目标预算（`1200s`）的 **14.0%**，占账号 `merivirrat` 每周总额度（`21,600s` / 6 小时）的 **0.78%**，剩余 `21,431.756s`（`timeReserved = 0s`，配额下次刷新 `2026-12-12T00:00:00.000Z`）。
- **跨独立会话可复现性验证**：v1 与 v2 在两个独立调度的 Tesla T4 会话上，`P1` 三个随机种子的 `eval_nll_fp32` 完全一致（`4.87602` / `4.88677` / `4.85569`），`P2` 双卡 `randn` 张量 SHA-256 完全一致（`fd264ed07b978bb9774aaa081a43c266d7b81fb19409ccffd28fa44abacd6327`），`P3` 冻结 Base 指纹完全一致（`d3eca7fb272a3ab58e10327643869b8a250ca479abc0e90669b08039ba27ae38`）。

## 2. 真实 GPU 与预装环境核验（Version 2 权威结果）

来自 `device_report.json`、`environment_report.json` 与 `preflight.log`：

- **GPU 型号与数量**：`2 × NVIDIA Tesla T4`（`cuda:0` 与 `cuda:1`），Compute Capability `(7, 5)`，40 SMs，单卡 `total_memory = 15,636,037,632 bytes`（`14,911.69 MiB`；`nvidia-smi` 标称 `15360 MiB`），初始化前空闲 `14,806.81 MiB`（`15,526,068,224 bytes`）。
- **NVIDIA 驱动与 CUDA**：Driver `580.178.04` | `torch.version.cuda = 13.0` | CUDA Runtime `13000` | cuDNN `92700`。
- **容器镜像**：`gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf`
- **预装软件栈（零安装 / 零升级 / 零卸载）**：
  - Python `3.13.16`（`Linux-6.18.55+-x86_64-with-glibc2.39`）
  - `torch`: `2.11.0+cu130`（真实 CUDA 构建）
  - `transformers`: `5.20.2`
  - `peft`: `0.21.2`
  - `accelerate`: `1.15.0`
  - `numpy`: `2.1.3`
  - `scipy`: `1.16.3`
- **Section 3 指定最小探针**：`x = torch.tensor([1.0, 2.0], device="cuda"); y = x * 2; torch.cuda.synchronize()` 输出 `tensor([2., 4.], device='cuda:0')`（`ok=True`）。
- **源码逐文件 SHA-256 校验（`cpu_prototype_sha256_verification.json`，7/7 匹配）**：
  - `__init__.py` (`2,876 B`): `c26f732f84e5df1bde5d34fab422bdbf5efca312e2d66cc2fd1eb31b2fd6fa13`
  - `adamw_sync.py` (`10,868 B`): `cebe0df68594e65bbb054319969a8db319a0687eb05e8383a528494efc8a2311`
  - `checkpoint.py` (`69,828 B`): `9bcecc3087645017e636c42515641ad2b75f4b27a28636856cf158173b1eaf13`
  - `m5_math.py` (`31,805 B`): `41252e8806c932f8886984381b8e1a095ded78f10d94937449f75c5b36d58e78`
  - `model_adapter.py` (`26,780 B`): `1e1396f24a893dcbdd3f842345f82fe7bb70ff254cea5ecc9f75f81474aa5ebe`
  - `trainer.py` (`40,789 B`): `343b30911a3df916e33c4334bec1778a20410b6d2e0c7aba4f9305af273e2073`
  - `tx_manager.py` (`60,708 B`): `cd119fe85ffb96c90e162f3783bcd00e242847ac2c39cf803eef403e2b9c3d36`

## 3. 测试执行总览（严格区分 `REAL_CUDA` / `CPU_REAL` / `FAKE_CUDA_MOCK`）

来自 `test_execution_manifest.csv`（Version 2）：

| 测试 ID | 阶段 | 执行表面 | GPU 型号 | 是否真实执行 | 状态 | 子测试通过 | 耗时 (s) | 原始输出文件 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `PRE_00_SOURCE_SHA256_VERIFY` | Preflight | `CPU_REAL` | `N/A_PRE_CUDA` | `true` | `PASS` | `7 / 7` | `0.011` | `cpu_prototype_sha256_verification.json`; `preflight.log` |
| `PRE_01_CUDA_ENV_AND_DEVICE_ELIGIBILITY` | Preflight | `REAL_CUDA` | `Tesla T4` | `true` | `PASS` | `1 / 1` | `53.078` | `environment_report.json`; `device_report.json`; `preflight.log` |
| `P0_SCHEME_A_DTYPE_CONTRACT` | P0 | `REAL_CUDA` | `Tesla T4` | `true` | `PASS` | `14 / 14` | `0.610` | `scheme_a_validation.json`; `scheme_a_parameter_inventory.csv`; `scheme_a_test.log` |
| `P1_REAL_CUDA_TRAIN_STEP` | P1 | `REAL_CUDA` | `Tesla T4` | `true` | `PASS` | `3 / 3` (9 步) | `3.039` | `real_cuda_train_step.json`; `real_cuda_train_step.log` |
| `P2_REAL_CUDA_RNG` | P2 | `REAL_CUDA` | `Tesla T4` | `true` | `PASS` | `7 / 7` | `0.080` | `real_cuda_rng_report.json`; `real_cuda_rng.log` |
| `P3_REAL_CUDA_CHECKPOINT` | P3 | `REAL_CUDA` | `Tesla T4` | `true` | `PASS` | `7 / 7` | `1.125` | `real_cuda_checkpoint_report.json`; `real_cuda_checkpoint.log` |
| `P4_REAL_CUDA_MEMORY` | P4 | `REAL_CUDA` | `Tesla T4` | `true` | `PASS` | `7 / 7` | `0.587` | `real_cuda_memory_report.json`; `real_cuda_memory.csv`; `real_cuda_memory.log` |
| `P5_REAL_CUDA_FAULT_ISOLATION` | P5 | `REAL_CUDA` | `Tesla T4` | `true` | `PASS` | `7 / 7` | `0.959` | `real_cuda_fault_isolation.json`; `real_cuda_fault_isolation.log` |
| `P5_POLICY_EXCLUDED_STICKY_CUDA_ERRORS` | P5 | `FAKE_CUDA_MOCK` | `N/A_FORBIDDEN_ON_REAL_GPU` | `false` | `EXCLUDED_BY_POLICY_NOT_RUN_ON_REAL_GPU` | `0 / 0` | `0.000` | `real_cuda_fault_isolation.json` |

- `REAL_CUDA` 汇总：**Preflight + P0–P5 全部 7 项阶段 100% 真实执行并通过**，共 **`46 / 46`** 项真实 CUDA 子测试通过（含 `P0: 14`, `P1: 3 [9 次 AdamW 更新]`, `P2: 7`, `P3: 7`, `P4: 7`, `P5: 7`, `PRE_01: 1`）。
- `CPU_REAL` 汇总：`PRE_00` **`7 / 7`** 通过。
- `FAKE_CUDA_MOCK` 隔离项：`illegal_memory_access`、`device_side_assert`、`cuda_sticky_error`、`cuda_context_poisoning` 依任务书第五节 P5 规定**严禁**在真实 GPU 上触发，未计入 `REAL_CUDA PASS`（仅在 Phase 2.5.3-R1 CPU 单元测试中通过 `FakeCudaAdapter` 覆盖）。

## 4. 分项真实 CUDA 验证详情（P0–P5）

### P0：Scheme A 参数精度与设备契约（`14 / 14 PASS`，`0.610s`）
- **正向验证（4 项）**：Tiny Qwen2 (4L, `h=64`, `inter=128`, `r=8`, 51 Base FP16 + 32 LoRA FP32 = 83 张量) 经 `prepare_model_for_scheme_a()` 与 `.to("cuda")` 迁移后在 `cuda:0` 复验通过；Tiny Qwen2 直接 CUDA 构建通过；Tiny Llama (4L, 39 Base FP16 + 32 LoRA FP32 = 71 张量) 直接 CUDA 构建通过；`scheme_a_parameter_inventory.csv` 共 **154 行**逐参数清单 100% 符合契约（0 意外可训练参数）。
- **负向拦截（10 项，超出任务书 ≥5 项要求，全部抛出 `SchemeAPrecisionError`）**：
  1. `P0_NEG_01_BASE_FP32`：Base 参数保留 FP32 → 拦截（`base_not_fp16`）
  2. `P0_NEG_02A_LORA_A_FP16` & `P0_NEG_02B_LORA_B_FP16`：LoRA A / B 错变为 FP16 → 拦截（`lora_wrong_dtype`）
  3. `P0_NEG_03_FROZEN_BASE_UNFROZEN`：冻结 Base 投影层 `requires_grad=True` → 拦截（`unfrozen_base`）
  4. `P0_NEG_04A_NON_LORA_NORM_TRAINABLE` & `P0_NEG_04B_AUX_NON_LORA_PARAM_TRAINABLE`：非 LoRA RMSNorm 与外挂辅助 `nn.Parameter` 开启梯度 → 拦截（`unfrozen_base`）
  5. `P0_NEG_05A_WRONG_DEVICE_MIXED_CPU`、`P0_NEG_05B_WRONG_CUDA_INDEX`（跨卡 `cuda:0`/`cuda:1` 混放）、`P0_NEG_05C_EXPECTED_DEVICE_MISMATCH` → 全部拦截
  6. `P0_NEG_06_FORBID_FP16_OPT_OUT_ON_CUDA`：CUDA 上 `require_fp16_base=False` → 拦截（`FORBIDDEN on CUDA`）
- **非阻断诊断观察（`OBS_01_UNINDEXED_CUDA_DEVICE_EQ`）**：`validate_scheme_a_model()` 对 `torch.device` 做严格相等比较，传入无索引 `"cuda"`（`index=None`）与实际 `"cuda:0"` 不相等会被拒绝。调用方在 CUDA 上应统一传入规范索引设备（如 `"cuda:0"` 或 `get_model_device(model)`）。该观察已记录于 `blocker_matrix.csv`（严重级 `LOW_NON_BLOCKING_OBSERVATION`）。

### P1：真实 CUDA 训练步骤（`3 / 3 PASS`，3 seeds × 3 updates = 9 次更新，`3.039s`）
- 随机种子 `42`、`43`、`44`，每个种子执行 3 次 `AdamW` 更新（2 micro-batch 梯度累积、`torch.amp.autocast("cuda", dtype=torch.float16)`、**无 `GradScaler`**、`check_gradients_finite()`、`M5TransactionalStepManager.execute_step(..., scaler=None)`）。
- **每步梯度与更新证明**：
  - 所有梯度 `dtype` 均为 `torch.float32`，`32/32` 梯度 100% 有限（0 NaN / 0 Inf）。
  - 第 0 步因 PEFT 默认 `lora_B = 0`，`nz_grad(A=0, B=16)`（`lora_A` 出现 `6.258e-7` 变化来自 AdamW decoupled weight decay）；第 1、2 步 `lora_A` 与 `lora_B` 梯度均 `16/16` 非零（`max_abs_grad` 范围 `0.0583 .. 0.1184`）。
  - 累计 3 步后，全部 3 个种子的 `lora_A`（`16/16`）与 `lora_B`（`16/16`）全部真实更新（`step=2` 时 `max_dA ≈ 4.30e-4`，`max_dB ≈ 5.02e-4`），`tx_state = COMMITTED_ALL`，显式 `sync_events = 3`。
  - 冻结 Base（51 张量）前后 SHA-256 指纹与逐元素 `torch.equal` 100% 一致（`seed=42: 9b38a8e7b67c5a1c...`、`seed=43: 515c52bad0acf1e2...`、`seed=44: 837b04c7e259f1c3...`），`p.grad` 均为 `None`。
  - 真实 CUDA 下 `eval_synthetic_nll()` 返回有限 FP32 NLL（`4.87602` / `4.88677` / `4.85569`），且退出后正确恢复 `model.training = True`。

### P2：真实 CUDA RNG（`7 / 7 PASS`，`0.080s`，设备 `2 × Tesla T4`）
- `P2_01`：双卡 `torch.cuda.get_rng_state_all()`（shape `[[16], [16]]`）保存 → 生成 `randn(128, 64)` 与 `randint(256)` → 恢复 → 重生成，`cuda:0` 与 `cuda:1` 均逐元素 bit-exact 一致（`randn_sha256 = fd264ed07b978bb9774aaa081a43c266d7b81fb19409ccffd28fa44abacd6327`）。
- `P2_02`：CPU RNG（Python `random` + PyTorch CPU）与 CUDA RNG 独立保存恢复，互不污染。
- `P2_03`：Phase 2.5.3-R1 `capture_tx_rng_state()` / `restore_tx_rng_state()` 真实 CUDA 全链路 bit-exact。
- `P2_04`：`validate_rng_payload_isolated()` 接受真实双卡状态且不改变全局 CUDA RNG。
- `P2_05`–`P2_07`：设备数不匹配（`ckpt=3 vs live=2`）、CPU Checkpoint 缺 CUDA RNG 默认拒绝（显式 `allow_cpu_ckpt_without_cuda_rng=True` 后标记 `bit_exact_stream_guaranteed=False`）、损坏 shape `(7,)` 在隔离 CUDA Generator 上 fail-closed 拦截且不污染全局 RNG。

### P3：真实 CUDA Checkpoint（`7 / 7 PASS`，`1.125s`）
- 训练 2 步后写入 `605,293 B` Checkpoint（`payload_bytes = 431,318 B`，`schema_version = 1.3.0`，`payload_sha256 = 1dadb6cafad0b9fe65735dbcb3f12d6f289ca4e1c99382e83665e9c659f714b4`），销毁原模型/优化器/调度器/Banks、清理引用与 `empty_cache()`、扰乱全局 RNG、重建全新模型（并对新 LoRA 加噪 `+0.12345`）、新建全新 AdamW 与 Scheduler 后原子加载。
- **严格区分 6 类状态恢复覆盖边界**：

| 状态类别 | 是否保存于 Checkpoint | 覆盖状态标记 | 实测比对结果 |
| :--- | :--- | :--- | :--- |
| **Base 模型参数** | **否**（仅存 SHA-256 指纹） | `NOT_SAVED_VERIFIED_BY_SHA256_FINGERPRINT` | 与重建同种子 Base 逐张量 bit-exact，指纹 `d3eca7fb272a3ab5...` 校验通过 |
| **LoRA A/B 参数** | **是** | `SAVED_AND_RESTORED_BIT_EXACT` | `32/32` 张量 0 差异 bit-exact 恢复；`16` 个 `prev_b_snapshots` 事务内重建 bit-exact |
| **Anchor / Subspace Banks** | **是** | `SAVED_AND_RESTORED_BIT_EXACT` | `FactoredAnchorBank`（1 task）与 `SubspaceBank`（12 mid modules）bit-exact 恢复 |
| **Optimizer 状态** | **否（未覆盖）** | `NOT_SAVED_RESET_PER_TASK` | 保存前 `32` 条 AdamW 状态，重建后 **`0` 条**（按 Task 边界重置，对应 `train_loop4.py L410`；不可用于 Task 中途恢复动量） |
| **RNG 状态** | **是** | `SAVED_AND_RESTORED_BIT_EXACT` | Python `random`、PyTorch CPU、`2 × Tesla T4` CUDA RNG 状态张量及恢复后抽样流全部 bit-exact |
| **Scheduler 状态** | **否（未覆盖）** | `NOT_SAVED_RESET_PER_TASK` | 保存前 `last_epoch=2, lr=3.75e-4`，重建后 **`last_epoch=0, lr=5.0e-4`**（按 Task 边界重置，对应 `train_loop4.py L436`） |

- **恢复后续训步（`P3_07`）**：使用恢复的 `FactoredAnchorBank`、`SubspaceBank` 与 `prev_b_snapshots` 在 `cuda:0` 执行 1 次 Task 1 真实训练步（含 B-reg 正则 + AGSO GPU 缓存投影 + M5 对偶 QP 求解）：`loss_t1 = 4.86479`，`tx_state = COMMITTED_ALL`，`changed_lora = 32/32`，**`m5_activated = 6/12`**（FP64 求解 → FP32 回写 → FP32 回读复检全通过，0 回滚），`agso_cache_hits = 12`，`base_unchanged = True`。

### P4：真实 CUDA 显存测量（`7 / 7 PASS`，`0.587s` — **仅限微型模型，严禁外推至 1.5B / 1.7B**）
- 被测对象：微型随机初始化合成 `Qwen2ForCausalLM`（`4L, h=64, inter=128, r=8`，`base_fp16 = 0.3146 MiB` [`164,928` params]，`lora_fp32 = 0.0742 MiB` [`19,456` params]，`batch=4, seq_len=32`）。
- 透明说明：Stage 1 基线 `17.5405 MiB`（`18,392,576 B`）包含同一 Notebook 进程在 P0–P3 之后 PyTorch CUDA 运行时/cuBLAS 上下文常驻分配；模型净增量可直接由与 Stage 1 的差值读出：

| 阶段 | `memory_allocated` (MiB) | 相对基线增量 (MiB) | `phase_max_allocated` (MiB) | `cumulative_max_allocated` (MiB) | `max_memory_reserved` (MiB) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1. `01_cuda_init_baseline` | `17.5405` (`18,392,576 B`) | `0.0000` | `17.5405` | `17.5405` | `24.0000` (`25,165,824 B`) |
| 2. `02_post_model_load` | `17.9385` (`18,809,856 B`) | `+0.3980` | `17.9385` | `17.9385` | `24.0000` |
| 3. `03_forward_peak` | `19.7803` (`20,741,120 B`) | `+2.2397` | `19.8887` (`20,854,784 B`) | `19.8887` | `24.0000` |
| 4. `04_backward_peak` | `18.0464` (`18,923,008 B`) | `+0.5059` | **`19.9043`** (`20,871,168 B`) | **`19.9043`** | `24.0000` |
| 5. `05_post_optimizer_update_peak` | `18.0889` (`18,967,552 B`) | `+0.5483` | `18.2378` (`19,123,712 B`) | `19.9043` | `24.0000` |
| 6. `06_checkpoint_save_peak` | `18.0889` (`18,967,552 B`) | `+0.5483` | `18.0889` | `19.9043` | `24.0000` |
| 7. `07_post_cleanup` | `17.5405` (`18,392,576 B`) | **`0.0000` (0 B 泄漏)** | `17.5405` | `19.9043` | `24.0000` |

- **严禁外推声明**：`extrapolated_to_1_5b_or_1_7b = false`。上述显存数值仅适用于本次 4 层合成微型模型，**不得**外推为 `Qwen2.5-1.5B` 或 `SmolLM2-1.7B` 的真实显存需求。

### P5：安全可恢复故障隔离（`7 / 7 PASS`，`0.959s` — **零 sticky CUDA error**）
- `P5_01` 普通 Python 异常事务回滚：真实 `opt.step()` 修改权重与 AdamW 状态后抛出 `RuntimeError` → `CLEAN_STEP_ROLLBACK`，7 类状态（`lora`, `base`, `opt`, `sched`, `py_rng`, `cpu_rng`, `cuda_rng`）全部 bit-exact 回滚，管理器保持 `healthy=True`。
- `P5_02` 受控内存分配失败（**计划内安全测试，非意外训练 OOM**）：事务内执行真实 `opt.step()` 后申请 `128.00 GiB` `torch.empty((32,1024,1024,1024))` 触发真实 PyTorch `torch.OutOfMemoryError` → `classify_cuda_exception` 分类为 `RECOVERABLE_CUDA_OOM` → 依次完成 `grads_cleared_before_rollback=True`、`gc_collected=True`、`empty_cache_called=True`、`context_probe_passed=True`、`CLEAN_STEP_ROLLBACK`，7 类状态全部 bit-exact 恢复，后续 CUDA 矩阵乘健康探针通过。
- `P5_03` 损坏 Checkpoint 拒绝：截断文件、payload 位翻转（SHA-256 不匹配）、重签名篡改 `attention_dropout=0.25` 三种损坏全部 fail-closed 拦截，在线 CUDA 模型权重与 RNG 零变化。
- `P5_04` Checkpoint 提交阶段异常原子回滚：复制第 3 个 LoRA 张量时注入普通 `RuntimeError` → 全部 32 个在线 CUDA LoRA 权重及 CPU/CUDA RNG bit-exact 回滚。
- `P5_05` 真实 `torch.amp.GradScaler("cuda")` 拦截：Scheme A 下 fail-closed 抛出 `UnsupportedGradScalerError`，管理器保持健康。
- `P5_06` 普通回滚失败锁死：独立管理器中注入普通回滚 `RuntimeError` → 抛出 `FatalTransactionError`，锁死为 `state="FATAL_CORRUPTED"`、`healthy=False`、`cuda_context_poisoned=False`，后续步骤直接拒绝。
- `P5_07` 正常资源清理与终态探针：删除测试对象与临时文件、`empty_cache()`、`synchronize()` 后残留 `17.6152 MiB`（`18,470,912 B`），最终 CUDA 张量运算探针 `[3,4]*2 == [6,8]` 通过。

## 5. 任务书第十节 18 个必答题逐项回答

1. **实际使用的 Kaggle 账号是哪一个（只记录账号标识，不记录密钥或 Cookie）？**
   `merivirrat`（未使用第二个账号，未记录任何密钥、Token 或 Cookie）。
2. **实际使用的 GPU 是什么型号？**
   `2 × NVIDIA Tesla T4`（Compute Capability `7.5`，单卡 `15,636,037,632 bytes` = `14,911.69 MiB`；主测试设备 `cuda:0`，多卡 RNG 与跨卡负向校验同时使用 `cuda:0` 与 `cuda:1`）。
3. **GPU 是否真实可用？**
   **是**。`nvidia-smi`（Driver `580.178.04`）、`torch.cuda.is_available() == True`、`device_count() == 2` 及 Section 3 必跑探针 `tensor([2., 4.], device='cuda:0')` 与 P0–P5 全套真实 CUDA 计算均已验证。
4. **PyTorch 是否为 CUDA 构建？**
   **是**。Kaggle 预装 `torch 2.11.0+cu130`（`torch.version.cuda == "13.0"`，CUDA Runtime `13000`，cuDNN `92700`）。
5. **P0–P5 每项是否真实执行？**
   **是**（在 Version 2 中全部 6 项 P0–P5 均在 `Tesla T4` 上以 `REAL_CUDA` 真实执行；`P5` 中被政策禁止的 sticky CUDA error 除外，已显式单列为 `FAKE_CUDA_MOCK` 未在 GPU 运行）。
6. **每项测试通过了多少？**
   - `PRE_00` (`CPU_REAL`): `7 / 7`
   - `PRE_01` (`REAL_CUDA`): `1 / 1`
   - `P0` (`REAL_CUDA`): `14 / 14`（4 正向 + 10 负向，154 参数清单全合规）
   - `P1` (`REAL_CUDA`): `3 / 3`（3 随机种子 × 3 次 AdamW 更新 = `9 / 9` 步）
   - `P2` (`REAL_CUDA`): `7 / 7`
   - `P3` (`REAL_CUDA`): `7 / 7`
   - `P4` (`REAL_CUDA`): `7 / 7`（7 个显存里程碑）
   - `P5` (`REAL_CUDA`): `7 / 7`（安全可恢复故障；0 sticky CUDA errors）
   - 合计 `REAL_CUDA` 通过 **`46 / 46`**，总计 **`53 / 53`**。
7. **Base FP16 / LoRA FP32 是否得到真实验证？**
   **是**。`P0` 在真实 `Tesla T4` 上对 Tiny Qwen2（51 Base FP16 + 32 LoRA FP32）与 Tiny Llama（39 Base FP16 + 32 LoRA FP32）执行 `.to("cuda")` 后复验并通过 10 项负向拦截测试，全部 154 个参数记录于 `scheme_a_parameter_inventory.csv`。
8. **AdamW 是否在 CUDA 上真实更新了 LoRA？**
   **是**。`P1` 3 种子 × 3 步共 9 次真实 CUDA `AdamW` 更新（FP16 autocast，无 `GradScaler`），`16/16` `lora_A` 与 `16/16` `lora_B` 全部真实变化且保持有限；`P3_07` 恢复后续训步同样更新 `32/32` LoRA 张量（并触发 `6/12` 中间层 M5 投影回写）。
9. **Base 是否保持完全不变？**
   **是**。`P1` 全部 3 个种子（51 个冻结 Base 张量）与 `P3_07` 续训步前后逐元素 `torch.equal` 与流式 SHA-256 指纹 100% bit-exact 一致，且无任何 Base 梯度生成。
10. **CUDA RNG 是否 bit-exact？**
    **是**。`P2` 验证了双卡 `Tesla T4` 上 `torch.cuda.get_rng_state_all()` / `set_rng_state_all()` 及 `capture_tx_rng_state()` / `restore_tx_rng_state()` 的逐元素 bit-exact 恢复与 CPU/CUDA RNG 独立性；`P3_05` 验证了跨 Checkpoint 保存/销毁/重载的双卡 CUDA RNG 状态张量与抽样流 bit-exact。
11. **Checkpoint 是否恢复成功？具体覆盖哪些状态？**
    **是**（Task 边界原子恢复 `7 / 7 PASS`）。具体覆盖：
    - **已保存并 bit-exact 恢复**：LoRA A/B（`32/32`）及事务内重建的 `prev_b_snapshots`（`16/16`）、`FactoredAnchorBank`、`SubspaceBank`、RNG 状态（Python `random` + PyTorch CPU + 双卡 CUDA RNG）。
    - **未保存原始权重但通过 SHA-256 指纹校验**：冻结 Base 参数（`NOT_SAVED_VERIFIED_BY_SHA256_FINGERPRINT`）。
    - **明确未保存（按 Task 重置）**：**Optimizer 状态（`NOT_SAVED_RESET_PER_TASK`，32→0）** 与 **Scheduler 状态（`NOT_SAVED_RESET_PER_TASK`，`last_epoch` 2→0）**，因此不宣称支持 Task 中途优化器状态续训。
12. **实际峰值显存是多少？**
    仅针对本次 4 层微型合成 Qwen2 模型（`batch=4, seq_len=32`，**严禁外推至 1.5B/1.7B**）：
    - `torch.cuda.max_memory_allocated()` 峰值：**`19.9043 MiB`**（`20,871,168 bytes`，出现在反向传播 Stage 4；相对 Stage 1 进程基线 `17.5405 MiB` 净增 `+2.3638 MiB`）。
    - `torch.cuda.max_memory_reserved()` 峰值：**`24.0000 MiB`**（`25,165,824 bytes`）。
    - 清理后回到 `17.5405 MiB`（`cleanup_delta_bytes = 0`，零泄漏）。
13. **是否发生 OOM 或 CUDA 错误？**
    - **意外 OOM 或 CUDA 运行时错误**：**否（0 次）**，`accidental_oom_or_cuda_error = false`。
    - **计划内受控分配失败**：`P5_02` 按任务书要求安全触发了一次 `128.00 GiB` 受控 `torch.OutOfMemoryError`，已验证被 `M5TransactionalStepManager` 正确捕获、清理并 bit-exact 回滚恢复，CUDA 上下文完全健康。
    - **Sticky CUDA error**：**否（0 次）**，严格遵守禁令未在真实 GPU 触发。
14. **总共使用了多少 GPU 时间？**
    - Version 2 自身脚本耗时 `59.857s`（其中活跃 CUDA 测试耗时 `7.784s`），Kaggle 计费 `85.068s`。
    - 加上此前 Version 1 计费 `83.176s`，**累计总消耗 Kaggle GPU 配额 `168.244s`（约 2 分 48.2 秒）**，远低于 20 分钟（`1200s`）上限。
15. **是否发生依赖安装、权重下载或数据集下载？**
    **否**。`enable_internet = false` 容器级断网隔离，`packages_installed_or_upgraded = false`、`weights_or_datasets_downloaded = false`，全程零 `pip` 操作、零外部模型权重/数据集下载。
16. **是否修改任何受保护文件？**
    **否**。`main`（`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`）、生产脚本 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`（Blob SHA `9462f2c5aeb8509f52223ebb381a3fecaab4bab5`）及 5 个历史目录（`phase251_r2_1`、`phase252`、`phase253`、`phase253_r1`、`phase254`）经 `git_baseline.json` 与 `evidence/history_protection_verification.json` 校验 100% 完好无改动；所有新增文件均位于 `temp_review_phase2/phase254_r1/`。
17. **是否有任何测试被跳过？**
    - **必须执行的 P0–P5 项**：**否**（`any_required_p_stage_skipped = false`，全部真实执行）。
    - **政策禁止项**：`illegal_memory_access`、`device_side_assert`、`cuda_sticky_error`、`cuda_context_poisoning` 依任务书第五节 P5 规定严禁在真实 GPU 执行，已在清单中明确标为 `EXCLUDED_BY_POLICY_NOT_RUN_ON_REAL_GPU`（`FAKE_CUDA_MOCK`），未伪装为 `PASS`。
18. **是否满足 `PASS_REAL_CUDA_MINIMAL_PILOT` 条件？**
    **是**。Preflight 与 P0–P5 全部要求已在真实 `NVIDIA Tesla T4` CUDA 上使用**未修改的** Phase 2.5.3-R1 原文代码真实执行并通过（`46 / 46` `REAL_CUDA` 子测试通过），零意外 OOM/CUDA 错误、零依赖安装、零权重/数据集下载、零受保护文件改动、原始证据与 SHA-256 完整归档（含 v1 历史记录透明披露）。

## 6. 已知边界与停止声明

- 本结果**不证明** `Qwen2.5-1.5B` / `SmolLM2-1.7B` 真实权重加载与长序列训练的显存裕度（仅验证微型 4 层合成模型）。
- Checkpoint 当前为 **Task 边界恢复**，未保存 Optimizer 与 Scheduler 状态。
- Sticky CUDA 错误处理分支仅经 Phase 2.5.3-R1 CPU `FakeCudaAdapter` 单元测试覆盖，未在真实 GPU 注入。
- `validate_scheme_a_model()` 要求传入带索引的 CUDA 设备对象（如 `"cuda:0"`），无索引 `"cuda"` 会因严格相等比较被拒绝（`OBS_01`）。
- 现已按第九节要求完成归档并提交至 `review/phase-2-2-temp`，**未合并 `main`、未进入 Phase 2.5.5、未启动 M1–M5**，立即停止并等待 ChatGPT 独立审核。
