# Phase 2.3.1 执行报告：PyTorch CPU / Kaggle Tesla T4 实测验证与证据等级补强 (`PHASE_2_3_1_EXECUTION_REPORT.md`)

- **基准 Commit**：`1ccb1bba29652951b4a1da60133ab964552eb47b`（分支 `review/phase-2-2-temp`）
- **保护范围确认**：本阶段严格未修改 `main` 分支（HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`）、未修改 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` 或任何训练源码、未修改论文正文与历史实验结果/注册表；**正式 36 runs GPU 实验执行次数为 `0`**（未消耗正式预算）。

---

## 1. 实际运行环境（全部动态采集，无硬编码）

| 环境维度 | 本地 CPU 沙箱（NumPy 参考验证） | Kaggle Tesla T4 实例（PyTorch CPU + CUDA 验证） |
|---|---|---|
| **Python / OS** | `3.11.2` / `Linux-6.12.105+-x86_64` | `3.13.16` / `Linux-6.18.55+-x86_64` |
| **NumPy / SciPy** | `2.1.3` / `1.15.2` | `2.1.3` / (Kaggle 内置) |
| **BLAS / LAPACK** | `scipy-openblas 0.3.27`（`np.show_config(mode="dicts")` 动态采集） | `scipy-openblas 0.3.27`（动态采集） |
| **PyTorch** | `NOT INSTALLED` | **`2.11.0+cu130`** |
| **GPU / CUDA / cuDNN / cuBLAS** | `NOT AVAILABLE` | **`Tesla T4` (`14911.7 MB`) / `CUDA 13.0` / `cuDNN 92700` / `libcublas.so (CUDA 13.0)`** |
| **Kaggle Verification Kernel** | N/A | `merivirrat/agso-lora-phase231-prefreeze-verify`（v1, `COMPLETE`, 总耗时 **`38.01 s`**） |

---

## 2. 完整 PASS / FAIL / SKIP 统计（严格区分 NumPy 参考实现与 PyTorch/T4 实测）

| 验证套件 | 环境 | 总项数 | PASS | FAIL | SKIP | 证据等级说明 |
|---|---|---:|---:|---:|---:|---|
| **A. NumPy 参考实现：子空间数学指标 (`#1`–`#11c`, FP64+FP32)** | 本地 CPU | 32 | **32** | 0 | 0 | **NumPy 参考实现验证**（不代表训练源码通过） |
| **B. NumPy 参考实现：CPU 正交容差校准（24 组合 × 10 种子）** | 本地 CPU | 24 | **24** | 0 | 0 | **CPU 实测校准**（已消除 24 合并为 1 的计数问题） |
| **B'. 本地沙箱中无法运行的 CUDA/PyTorch 项** | 本地 CPU | 27 | 0 | 0 | **27** | 明确逐项展开为 24 个 CUDA 单元 + 3 个 PyTorch/GPU 项（均标 `SKIP`） |
| **C. PyTorch CPU 实际测试：原版 `SubspaceBank` 退化复现 (Z1–Z6)** | Kaggle CPU (`torch 2.11`) | 6 | 0 | **6** *(均复现预期源码缺陷)* | 0 | **PyTorch 动态实测复现源码缺陷**（见第 5 节） |
| **D. PyTorch CPU 实际测试：2 步 AGSO 投影与 AdamW 回归** | Kaggle CPU (`torch 2.11`) | 1 | **1** | 0 | 0 | **PyTorch 动态实测**（全项逐位相等 `0.0`） |
| **E. PyTorch CPU+CUDA 实际测试：随机种子与 cuDNN 标志** | Kaggle T4 (`torch 2.11`) | 1 | **1** | 0 | 0 | **PyTorch+CUDA 动态实测** |
| **F. T4 CUDA 正交容差校准（24 组合 × 10 种子 = 240 次 CUDA QR）** | Kaggle Tesla T4 | 24 | **24** | 0 | 0 | **T4 CUDA 实测校准** |
| **G. T4 CUDA 45° / 44.99° / 45.01° 边界实测 (FP64 + FP32)** | Kaggle Tesla T4 | 2 | **2** | 0 | 0 | **T4 CUDA 实测**（观测到 FP32 45° 翻转与 `ambiguous=True`） |
| **H. T4 `T1 -> T2` 16 样本冒烟测试 (`Qwen2.5-1.5B-Instruct`)** | Kaggle Tesla T4 | 1 | 0 | **1** | 0 | **T4 真实 `FAIL`**：清理后 `leak_delta_mb = 54.41 MB > 1.0 MB`（真实引用未释放！） |

---

## 3. PyTorch CPU 实际测试结果（`PyTorch 2.11.0+cu130`）

### 3.1 原版 `SubspaceBank.update_from_lora_a()` 数值退化实测（Z1–Z6）
直接复制 `train_loop4.py` L111–170 未修改代码在 PyTorch CPU 上实测：
- **Z1（空历史 + 全零 `(16, 64)`）**：`k_old=0 -> k_out=16`（存入 16 个虚假基向量，无异常）→ **`D1` PyTorch 动态复现确认**。
- **Z2（`k_old=24` + 全零 `(16, 64)`）**：`k_old=24 -> k_out=23`（重复 95% 截断丢失 1 维历史基）→ **`D2` PyTorch 动态复现确认**。
- **Z3（空历史 + 秩-1 范数 `1e-7`）**：`s_top5=[1e-7, 0, ...]`, `k_out=16`（固定 `+1e-12` 破坏 95% 截断）→ **`D3` PyTorch 动态复现确认**。
- **Z4（`k_old=4` + `NaN`）**：抛出 `_LinAlgError: linalg.svd: The algorithm failed to converge because the input matrix contained non-finite values.`（未污染原基但直接崩溃）→ **`D4` PyTorch 动态复现确认**。
- **Z5（`k_old=4` + `Inf`）**：抛出 `_LinAlgError: ... error code: 19`（直接崩溃）→ **`D4` PyTorch 动态复现确认**。
- **Z6（空历史 + `1e25` 极大输入导致平方上溢）**：`s_top5=[9.99999956e24, 0, ...]`, `s**2` 溢出为 `Inf` 致 `energy = NaN`，`searchsorted(NaN, 0.95)` 返回末端 **`k_out=16`**（静默存入 15 个虚假方向！）→ **新增 `D4b` PyTorch 动态复现确认**。

### 3.2 PyTorch CPU 2 步 AGSO 投影与 AdamW 回归实测
在合成 4 层 LoRA 模型上比较“关闭诊断”与“开启诊断”两套相同路径：
- `b_reg` 标量差 `0.0`、`G_pre` / `G_post` / `G_clip` / 2 步参数 / `AdamW exp_avg` / `exp_avg_sq` / `SubspaceBank` 投影矩阵 $P$ 全部 `frob_diff = 0.0`, `max_abs_diff = 0.0`, **`bitwise_equal = True`**，`step` 计数器精确相等（`2 == 2`）。
- **严格区分**：上述逐位一致仅适用于 **CPU 同进程同顺序执行**；不代表跨设备或 GPU 并行归约必然逐位一致。

### 3.3 随机种子测试（CPU + CUDA/cuDNN）
- `python_reproducible=True`、`numpy_reproducible=True`、`torch_cpu_reproducible=True`、`torch_cuda_reproducible=True`、`cudnn_deterministic=True`、`cudnn_benchmark=False` → **`PASS`**。

---

## 4. T4 CUDA 正交性校准与 45° 边界实测结果

### 4.1 CUDA 正交性校准（Tesla T4, 24 组合 × 10 种子 = 240 次 CUDA QR）
- **结果**：**`24 / 24 PASS`**（完整原始数据见 `temp_review_phase2/kaggle_phase231_t4/output/cuda_orthogonality_calibration_results.csv`）。
- **极值汇总**：
  - **CUDA FP64**（12 组合）：最大 Frobenius 误差 **`8.509e-15`**（`d=64, k=64`），`max_abs_max = 1.332e-15`，远低于暂定 `1e-11`（余量 `>1,100×`）；
  - **CUDA FP32**（12 组合）：最大 Frobenius 误差 **`7.030e-07`**（`d=64, k=64`），`max_abs_max = 2.980e-07`（`d=8960, k=20`），低于暂定 `1e-5`（余量 `>14×`）。
  - 结论：暂定容差 `FP64: 1e-11` 与 `FP32: 1e-5` 在 **CPU OpenBLAS 与 Tesla T4 CUDA 13.0** 上均全部通过，无需放宽。

### 4.2 CUDA 45° 边界实测（验证三层分类设计的必要性）
- **CUDA FP64**：`45.0°` $\hat{\sigma} = 0.7071067811865476$ → `m_cov=1, spur_dim=0, boundary_ambiguous=True`；`44.99°` → `m_cov=1, spur_dim=0, amb=False`；`45.01°` → `m_cov=0, spur_dim=1, amb=False`。
- **CUDA FP32**：`45.0°` $\hat{\sigma} = 0.7071067690849304 < 1/\sqrt{2}$ → **`m_cov=0, spur_dim=1, boundary_ambiguous=True`**（真实观测到 FP32 舍入导致 `raw_classification` 与 `theoretical_boundary_expectation` 相反，同时 `boundary_ambiguous=True` 准确报警且 `m_cov + spur_dim == 1` 严格保持！）；`44.99°` 与 `45.01°` 仍清晰分离无歧义。

---

## 5. T4 `T1 -> T2` 冒烟测试结果（实测 `FAIL` — 真实发现作用域引用残留）

在 Kaggle Tesla T4 上加载 `Qwen/Qwen2.5-1.5B-Instruct`（16 样本/任务，1 epoch，总耗时 `32.92 s`）：
- `alloc_baseline = 8.125 MB`
- **`T1_Finance_smoke`**：`max_memory_allocated = 4406.56 MB`、`memory_allocated = 3166.96 MB`、`memory_reserved = 5320.0 MB`、`t_proj_ms = 0.0`、`bank_modules = 56`、`prev_b_modules = 112`
- **`T2_ARC_smoke`**：`max_memory_allocated = 4830.34 MB`、`memory_allocated = 3188.92 MB`、`memory_reserved = 5974.0 MB`、**`t_proj_ms = 34.995 ms`**（CUDA 同步实测单步 56 模块投影耗时！）、`r_removed = [0.0]`、`avg_gate_ratio = 0.0`
- **清理后与失败原因（诚实报告 `FAIL`）**：
  - `memory_allocated_after = 62.54 MB`、`memory_reserved_after = 136.0 MB`、**`leak_delta = 54.4146 MB > 1.0 MB` → 判定 `FAIL`**。
  - **根因定位**：冒烟函数作用域内的 `trainable` 列表（持有全部 224 个 FP32 LoRA 参数及其 `.grad` 张量引用，约 `54.4 MB`）及循环变量 `p` / `inp` / `attn` / `b_reg` 在 `finally:` 块中未被 `del`，导致 `del model, base_model` 并未真正释放这部分显存！同样，原版 `train_loop4.py` L561 仅写了 `del model, base_model`，也存在相同的作用域引用残留风险（需待函数返回后才释放）。

---

## 6. 缺陷证据等级汇总（`D1`–`D4b` 全部升级为 PyTorch 动态复现）

| 缺陷编号 | 描述 | 上一版证据等级 | 本版最新证据等级 |
|---|---|---|---|
| **D1** | 空历史 + 全零输入存入 `k=16` 虚假基 | NumPy 镜像复现 | **PyTorch `2.11` 动态复现确认** (`k_out=16`) |
| **D2** | `k_old=24` + 全零输入缩水至 `k=23` | NumPy 镜像复现 | **PyTorch `2.11` 动态复现确认** (`k_out=23`) |
| **D3** | 空历史 + 秩-1 `1e-7` 退化为 `k=16` | NumPy 镜像复现 | **PyTorch `2.11` 动态复现确认** (`k_out=16`) |
| **D4** | `NaN` / `Inf` 输入无拦截导致 SVD 崩溃 | 仅静态风险 | **PyTorch `2.11` 动态复现确认** (`_LinAlgError`) |
| **D4b** *(新增)* | 极大值 `1e25` 导致 `s**2` 上溢 `Inf/Inf=NaN` 静默存入 `k=16` | 未覆盖 | **PyTorch `2.11` 动态复现确认** (`k_out=16`) |
| **D8** *(新增)* | 函数内仅 `del model, base_model` 未释放 `trainable` / 循环变量致 `54.4 MB` 残留 | 未观测 | **T4 冒烟实测 `FAIL` 确认** (`leak_delta=54.41 MB`) |

---

## 7. 尚未解决的问题与是否具备进入 `F0`–`F6` 源码修复阶段的条件

- **尚未解决的问题**：
  1. `train_loop4.py` 仍未实施 `F0`–`F6`（`D1`–`D8` 均待修复）；
  2. T4 冒烟测试因 `trainable` 等局部变量未显式清理导致 `leak_delta = 54.41 MB`（需在 `F0` 清理逻辑中修复后重跑冒烟验证归零）；
  3. 1,350 次重复的 $\Delta k_{\text{add}}(\delta)$ 统计敏感性测试尚未执行。
- **阶段准入建议**：
  - **已具备进入 `F0`–`F6` 源码修复与实现阶段的条件（`READY FOR F0-F6 IMPLEMENTATION`）**，因为：① CPU 与 T4 CUDA 全部 48 组正交容差校准均已实测通过；② `D1`–`D4b` 与 `D8` 全部获得 PyTorch/T4 动态复现证据与精确根因；③ 2 步 PyTorch 回归与随机种子验证链路已打通。
  - **仍不具备代码冻结条件（`NOT READY FOR FREEZE`）**：必须等待独立审核批准后实施 `F0`–`F6`、修复 `D1`–`D8`、重跑 T4 冒烟使 `leak_delta <= 1 MB` 并完成 1,350 次敏感性测试，方可进入冻结。

---

## 8. 原始日志与数据位置

- 本地 NumPy 验证日志：`temp_review_phase2/prefreeze_verification_log.json`（已动态采集 BLAS/LAPACK 并展开 24 个独立 CUDA SKIP 项）
- CPU 正交校准 CSV：`temp_review_phase2/orthogonality_calibration_results.csv`
- Kaggle T4 实测脚本：`temp_review_phase2/kaggle_phase231_t4/verify_phase231_t4.py`
- Kaggle T4 实测 JSON：`temp_review_phase2/kaggle_phase231_t4/output/phase231_t4_results.json`
- Kaggle T4 CUDA 正交校准 CSV：`temp_review_phase2/kaggle_phase231_t4/output/cuda_orthogonality_calibration_results.csv`
- Kaggle T4 运行日志：`temp_review_phase2/kaggle_phase231_t4/output/agso-lora-phase231-prefreeze-verify.log`
