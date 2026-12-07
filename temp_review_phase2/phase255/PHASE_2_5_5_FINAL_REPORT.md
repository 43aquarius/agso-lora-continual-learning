# Phase 2.5.5 最终报告：真实大模型兼容性与显存试点（归档版）

**总体判定状态：`FAIL_REAL_MODEL_COMPATIBILITY`**

- **`Qwen/Qwen2.5-1.5B-Instruct`（`@ 989aa7980e4cf806f80c7fef2b1adb7bc71aa306`）**：**`FAIL_REAL_MODEL_COMPATIBILITY`**
- **`HuggingFaceTB/SmolLM2-1.7B-Instruct`（`@ 31b70e2e869a7173562077fd711b654946d38674`）**：**`FAIL_REAL_MODEL_COMPATIBILITY`**

本报告严格按 **Phase 2.5.5-R0** 归档要求，如实保存已完成执行的 Kaggle Version 2 全部原始证据（`kaggle_outputs_sha256.txt` **44/44 OK**），**未修改任何阈值、未删除失败记录、未把未执行项标为 PASS、未重跑或修改候选代码**。

## 1. 仓库基线与保护边界

- **仓库**：`43aquarius/agso-lora-continual-learning`
- **工作分支**：`review/phase-2-2-temp`（起始提交 `19897f90590d5f96dff14a219743b9980a8fe849`）
- **受保护 `main` HEAD**：`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`（未修改、未合并）
- **受保护生产脚本**：`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`（Blob SHA `9462f2c5aeb8509f52223ebb381a3fecaab4bab5`、SHA-256 `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87`，未修改）
- **历史阶段目录**：`phase251_r2_1`、`phase252`、`phase253`、`phase253_r1`、`phase254`、`phase254_r1` 经校验 100% 未修改。
- **被测候选代码**：`temp_review_phase2/phase253_r1/cpu_prototype/`（7 个 `.py` 文件原文内嵌并在导入前逐文件校验 SHA-256 7/7 匹配，`cpu_prototype_sha256_verification.json`）。

## 2. Kaggle 执行环境与配额消耗

- **账号与内核**：`merivirrat` | `merivirrat/agso-lora-phase-2-5-5-real-model-vram-pilot`（`is_private=true`，`machine_shape=NvidiaTeslaT4`，`CUDA_VISIBLE_DEVICES=0` 强制单卡顺序执行，无并行 Notebook、无第二账号）
- **授权网络与零数据集**：经用户明确授权开启 `enable_internet=true` 仅用于按固定 40 位 commit SHA 下载上述两个官方 `-Instruct` 模型（对齐生产 `train_loop4.py` L50, L575–580；排除 `onnx/` 与 `runs/`），**零训练数据集下载、零 `pip` 安装/升级/卸载**，且**实际模型权重文件未提交至 GitHub**（仅归档来源、commit SHA、文件清单与 SHA-256）。
- **实测硬件与软件栈（`device_report.json` / `environment_report.json`）**：
  - GPU：`NVIDIA Tesla T4`（单卡可见 `visible_cuda_device_count=1`，Compute Capability `(7, 5)`，总显存 `14,911.69 MiB` / `15,636,037,632 B`）
  - 驱动与 CUDA：Driver `580.178.04` | CUDA `13.0` | cuDNN `92700`
  - 预装库：Python `3.13.16` | `torch 2.11.0+cu130` | `transformers 5.20.2` | `peft 0.21.2` | `accelerate 1.15.0` | `huggingface_hub 1.33.0` | `safetensors 0.8.0` | `numpy 2.1.3` | `scipy 1.16.3`
- **GPU 时间消耗**：
  - Version 1（Cell 1 目录创建笔误 10s 中止，未下载权重）：计费 `18.106s`（原始日志保留在 `kaggle_outputs_v1/`）。
  - Version 2（完整执行，状态 `COMPLETE`）：脚本挂钟 `188.377s`（Qwen2.5 `80.455s`，SmolLM2 `76.983s`，均远低于单模型 15 分钟 / 合计 30 分钟上限），Kaggle 本次计费 **`208.067s`**；账号累计 `394.417s` / `21,600s`（`timeReserved=0s`）。

## 3. 两模型分阶段测试结果（严格区分 `REAL_CUDA` / `CPU_REAL` / `FAKE_CUDA_MOCK`）

| 测试阶段 | 执行表面 | Qwen/Qwen2.5-1.5B-Instruct | HuggingFaceTB/SmolLM2-1.7B-Instruct | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `PRE_00` / `PRE_01` | `CPU_REAL` / `REAL_CUDA` | **PASS** (`7/7` + `1/1`) | **PASS** (`7/7` + `1/1`) | 源码 SHA-256 7/7 匹配；单卡 T4 探针通过 |
| **P0** 权重与资格 | `CPU_REAL` | **PASS** (`1/1`, `2.8861 GiB`, `10` 文件) | **PASS** (`1/1`, `3.191 GiB`, `16` 文件) | 固定 40 位 SHA；官方 `model.safetensors` LFS SHA-256 100% 匹配，非随机初始化 |
| **P1** Scheme A 契约 | `REAL_CUDA` | **PASS** (`7/7`, `562` 参数全合规) | **PASS** (`7/7`, `410` 参数全合规) | Base 全 FP16、LoRA A/B 全 FP32、`r=16`、`112`/`96` 模块、6 项负向拦截全通过 |
| **P2** 前向/反向与 AdamW | `REAL_CUDA` | **PASS** (`11/11`, `24.384s`) | **PASS** (`11/11`, `20.495s`) | `B=1 S=128..1024` + `S=384 B=2/4` 无 GC + `B=4 S=384` 开 GC + 2 步 AdamW 全通过，Base SHA-256 0 变化 |
| **P3** M5 与事务回滚 | `REAL_CUDA` | **FAIL** (`2/3`, `18.249s`) | **FAIL** (`2/3`, `19.549s`) | `0` 事务失败、异常 7 类全状态回滚 **PASS** (`rb_ok=True`)，但 **`tot_act=0` 触发停止门控** |
| **P4** 真实模型 Checkpoint | `REAL_CUDA` | **SKIPPED** (`0/6`, `0.000s`) | **SKIPPED** (`0/6`, `0.000s`) | 因 P3 触发 `stop_flag["stopped"]=True` 而未执行 |
| **P5** 显存里程碑与清理 | `REAL_CUDA` | **FAIL** (`0/9`, `8/9` 里程碑, 残留 `+150.92 MiB`) | **FAIL** (`0/9`, `8/9` 里程碑, 残留 `+126.10 MiB`) | 缺 Milestone 8（随 P4 跳过），且 P3 提前停止遗留局部对象引用导致清理差值 `> 8.0 MiB`（CUDA 健康探针 `True`） |
| **Policy 隔离项** | `FAKE_CUDA_MOCK` | `EXCLUDED_BY_POLICY_NOT_RUN_ON_REAL_GPU` | `EXCLUDED_BY_POLICY_NOT_RUN_ON_REAL_GPU` | 依第 7 节禁令未在真实 GPU 触发 sticky CUDA error |

## 4. 失败项精确根因与原始日志证据（P3 / P4 / P5）

### 4.1 P3 实际边距分数、阈值与 `tot_act=0` 判定路径

- **M5 预设阈值（未做任何修改）**：`DEFAULT_MARGIN_GAMMA = 0.05`、`DEFAULT_MAX_MARGIN_SHIFT_RATIO = 0.05`（`cpu_prototype/m5_math.py`），触发条件要求约束偏差违反安全边距 $- \gamma \|h\|$（即需要足够强的正交冲突方向更新使投影激活）。
- **两模型 P3 实测指标（`qwen25_p3_m5_tx.json` / `smollm2_p3_m5_tx.json`）**：
  - **Qwen/Qwen2.5-1.5B-Instruct**：
    - `anchor_bank_cpu_mib = 88.375`、`subspace_bank_cpu_mib = 11.5938`、`agso_cache_hits = 112`（`56` 模块）。
    - Step 0：`tx_state = COMMITTED_ALL`、`checked = 56`、`activated = 0`、`checked_not_activated_committed = 56`、`rolled_back = 0`、`c_act_norm_min = 0.7053943924203816`、`fp64_solve_ms = 1629.53`、`fp32_readback_check_ms = 1116.87`。
    - Step 1：`tx_state = COMMITTED_ALL`、`checked = 56`、`activated = 0`、`checked_not_activated_committed = 56`、`rolled_back = 0`、`c_act_norm_min = 0.5728375417957066`、`fp64_solve_ms = 1290.1`、`fp32_readback_check_ms = 1204.09`。
    - 异常回滚测试：`pre_rollback_mutation_observed = True`、`tx_state = CLEAN_STEP_ROLLBACK`、`inplace_reused = 448`、`allocated_new = 224`、`state_bit_exact_comparison = {lora, opt, sched, py_rng, cpu_rng, cuda_rng, base: all True}`。
  - **HuggingFaceTB/SmolLM2-1.7B-Instruct**：
    - `anchor_bank_cpu_mib = 84.0`、`subspace_bank_cpu_mib = 10.5`、`agso_cache_hits = 96`（`48` 模块）。
    - Step 0：`tx_state = COMMITTED_ALL`、`checked = 48`、`activated = 0`、`checked_not_activated_committed = 48`、`rolled_back = 0`、`c_act_norm_min = 0.6590922279947605`、`fp64_solve_ms = 1516.17`、`fp32_readback_check_ms = 1032.92`。
    - Step 1：`tx_state = COMMITTED_ALL`、`checked = 48`、`activated = 0`、`checked_not_activated_committed = 48`、`rolled_back = 0`、`c_act_norm_min = 0.4786090176622829`、`fp64_solve_ms = 1191.58`、`fp32_readback_check_ms = 1119.75`。
    - 异常回滚测试：`pre_rollback_mutation_observed = True`、`tx_state = CLEAN_STEP_ROLLBACK`、`inplace_reused = 384`、`allocated_new = 192`、`state_bit_exact_comparison = {lora, opt, sched, py_rng, cpu_rng, cuda_rng, base: all True}`。
- **判定路径与原始停止日志**：试点脚本要求 `p3_ok = (tot_tx_fail == 0 and tot_activated > 0 and rb_ok and rb_cmp["base"] and cache_stats["cache_hits"] > 0)`。因高维真实模型（`h=1536/2048`）仅经 2 个 Task-0 步与 2 个 Task-1 步（`lr=2e-4`, `clip=1.0`），全部模块自然满足边距而未激活 M5（`tot_activated = 0`），触发 `trip_stop("P3", ..., "tot_act=0, tot_tx_fail=0, rb_ok=True")`：
  - `[2026-12-06T22:05:56.990000Z] [STOP:P3] QWEN25_P3_FAIL: tot_act=0, tot_tx_fail=0, rb_ok=True`
  - `[2026-12-06T22:07:13.998775Z] [STOP:P3] SMOLLM2_P3_FAIL: tot_act=0, tot_tx_fail=0, rb_ok=True`

### 4.2 P4 未执行原因与覆盖边界说明

- **P4 未执行原因**：Cell 3 中 P4 以 `if not stop_flag["stopped"] and within_budget() and model is not None:` 为前置门控，因 P3 已置位 `stop_flag["stopped"] = True`，两模型 P4 均被跳过（`qwen25_p4_checkpoint.json` 与 `smollm2_p4_checkpoint.json` 均为 `{"executed": false, "passed": false}`，`test_execution_manifest.csv` 明确标为 `SKIPPED`）。
- **设计覆盖边界提示**：按 `cpu_prototype/checkpoint.py` 设计，Task 边界 Checkpoint 不保存 `optimizer_state` 与 `scheduler_state`（`NOT_SAVED_RESET_PER_TASK`），即使在未来执行 P4，也不支持 Task 中途优化器动量恢复。

### 4.3 P5 第 9 项未通过原因（`8/9` 里程碑 + 清理残留显存）

- **里程碑数量**：两模型均为 `8/9`（记录了 Milestone `1..7` 与 `9`，缺少 Milestone `8: 08_checkpoint_save_peak`，因 P4 跳过）。
- **清理残留显存原因**：因 P4 被跳过，P4 内原本负责释放 `opt`, `tx_mgr`, `anchor_bank`, `subspace_bank` 及 `mid_mods`（持有 CUDA Tensor 引用）的 `del` 语句未运行，这些局部变量仍保留在 `run_real_model_pilot()` 函数作用域中直到函数返回；尽管 P5 删除了 `model` 并执行了 `gc.collect()` + `torch.cuda.empty_cache()`，仍有约 `150.9248 MiB`（Qwen2.5）与 `126.0977 MiB`（SmolLM2）的分配器残留，超出 `abs(cleanup_delta_mib) <= 8.0` 阈值，故两模型 P5 如实判定为 `FAIL`（P5 后 CUDA 计算健康探针 `[5,6]*3 == [15,18]` 均为 `True`）。

## 5. 实测显存 7 类拆解、扫描边界与偏差对比（第 8 节）

实测于单张 `NVIDIA Tesla T4`（`14,911.69 MiB`），未使用任何微型模型结果外推：

| 显存分项 / 实测配置 (MiB) | Qwen2.5-1.5B-Instruct (实测) | Qwen2.5 对比 2.5.3-R1 估算 | SmolLM2-1.7B-Instruct (实测) | SmolLM2 对比 2.5.3-R1 估算 |
| :--- | :--- | :--- | :--- | :--- |
| 1. 冻结 Base FP16 权重 | `2,944.4014`（加载增量 `2,945.2773`） | 估算 `2,944.4014`（差 `0.0000`） | `3,264.1914`（加载增量 `3,264.1924`） | 估算 `3,264.1914`（差 `0.0000`） |
| 2. LoRA A/B FP32 参数 | `44.1875` | 估算 `44.1875`（差 `0.0000`） | `42.0000` | 估算 `42.0000`（差 `0.0000`） |
| 3. LoRA FP32 梯度 | `44.1875` | 估算 `44.1875`（差 `0.0000`） | `42.0000` | 估算 `42.0000`（差 `0.0000`） |
| 4. AdamW FP32 状态 (`m+v`) | `88.3750` | 估算 `88.3750`（差 `0.0000`） | `84.0000` | 估算 `84.0000`（差 `0.0000`） |
| 5. 前向激活+Logits (`B=1,S=256,noGC`) | `1,381.4702` | — | `874.6187` | — |
| 6. 反向瞬态增量 (`B=1,S=256,noGC`) | `147.5288` | — | `46.8726` | — |
| 7. CUDA 上下文基线 / 清理差值 | 基线 `120.88` / 清理差 `+150.9248` | — | 基线 `198.88` / 清理差 `+126.0977` | — |
| `B=1` 实测最大稳定序列（无 GC） | **`1024`**（`peak_res=10,152.00`, `dev=10,294.88`） | — | **`1024`**（`peak_res=7,062.00`, `dev=7,216.88`） | — |
| `S=384` 实测最大稳定 `batch_size`（无 GC） | **`4`** | — | **`4`** | — |
| **OOM 边界** | `NOT_REACHED_WITHIN_TESTED_CONFIGS` | — | `NOT_REACHED_WITHIN_TESTED_CONFIGS` | — |
| **生产 `B=4, S=384`（无 GC）峰值** | `alloc 12,084.77` / `res 12,592.00` / `dev 12,734.88` | **比 `code_est (8,509.78)` 高 `+4,082.22`**（超 `cons_upper 11,648.96`） | `alloc 8,797.48` / `res 8,976.00` / `dev 9,130.88` | **比 `code_est (7,793.69)` 高 `+1,182.31`**（低于 `cons_upper 11,784.19`） |
| **生产 `B=4, S=384`（开启 GC）峰值** | `alloc 6,260.70` / `res 6,738.00` / `dev 6,880.88` | 比 `code_est (5,734.96)` 高 `+1,003.04`（低于 `cons_upper 7,228.15`） | `alloc 4,488.58` / `res 4,926.00` / `dev 5,080.88` | 比 `code_est (5,173.38)` 偏低 `-247.38` |

- **建议保守配置**：两个模型在单张 Tesla T4 上均强烈建议使用 **`batch_size=4, seq_len=384, grad_accum=4, gradient_checkpointing=True`**（Qwen2.5 峰值仅 `6,738 MiB` reserved、SmolLM2 仅 `4,926 MiB` reserved，均保留 `8+ GiB` 裕度；而 Qwen2.5 若关闭 GC 跑 `B=4, S=384`，`device_used = 12,734.88 MiB` 距 14.56 GiB 仅余约 `2.18 GiB`，不推荐无 GC 跑长程训练）。

## 6. 无法独立核验的项目及原因

以下项目在本次 Phase 2.5.5 归档中**未获得真实运行验证**（均已如实标记，未包装为 PASS）：
1. **两模型真实大模型 P4 Checkpoint 保存/销毁/重建/加载/续训**：因 P3 触发 `tot_act=0` 停止门控被跳过（`SKIPPED`）。
2. **两模型 M5 真正激活时的 FP64 求解 → FP32 回写 → FP32 回读复检链路**：因 2 步合成梯度未触及 `-0.05 ||h||` 边距，`m5_activated = 0`，未覆盖 M5 `activated=True` 分支在 1.5B/1.7B 上的真实运行。
3. **P5 第 8 里程碑（Checkpoint 保存峰值）及 P4 正常退出路径下的零泄漏清理**：随 P4 跳过及 P3 局部对象保留未完成验证。
4. **OOM 实际触发边界**：两模型测至 `B=1, S=1024` 与 `B=4, S=384` 均未触发 OOM，更大负载边界为 `NOT_TESTED`。
5. **多小时长程稳定性与 Sticky CUDA 错误分支**：单次试点（~3.5 分钟）不能替代长程稳定性验证；sticky CUDA 错误依安全禁令未在真实 GPU 触发。

## 7. 停止声明

本阶段仅完成 Phase 2.5.5 Version 2 真实失败/部分结果证据归档与 `review/phase-2-2-temp` 推送，**未合并 `main`、未启动新的 Kaggle Notebook、未进入 Phase 2.5.6 或 M1–M5**，立即停止等待 ChatGPT 独立审核。
