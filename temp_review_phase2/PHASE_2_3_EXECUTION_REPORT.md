# Phase 2.3 预冻结验证执行报告 (`PHASE_2_3_EXECUTION_REPORT.md`)

- **基准 Commit**：`c466acffa9785405cb523f25aad1ad39de4f4a5c`（分支 `review/phase-2-2-temp`）
- **保护范围声明**：本轮严格只读，**未修改 `main` 分支、未修改 `train_loop4.py` 或任何训练源码、未修改论文正文、历史实验结果与正式实验注册表**；正式 GPU 实验执行次数为 **`0`**（正式预算 `36 runs / 373.3 min` 完全未动）。

---

## 1. 测试环境与版本信息

| 项目 | 实测值 |
|---|---|
| **Python** | `3.11.2` |
| **Platform** | `Linux-6.12.105+-x86_64-with-glibc2.36` |
| **NumPy** | `2.1.3` |
| **SciPy** | `1.15.2` |
| **BLAS / LAPACK** | `scipy-openblas 0.3.27` (`OpenBLAS 0.3.27 USE64BITINT DYNAMIC_ARCH`, AVX-512) |
| **PyTorch** | `NOT INSTALLED`（本地沙箱无 PyTorch） |
| **CUDA / cuBLAS** | `NOT AVAILABLE`（本地沙箱无 GPU / `nvidia-smi` 不可用） |
| **固定随机种子基数** | `20261202`（校准网格种子：`50000 + d_in*10 + k_cols*100 + s_idx`） |

---

## 2. 实际执行测试统计（PASS / FAIL / SKIP）

| 测试类别 | 总数 | PASS | FAIL | SKIP | 说明 |
|---|---:|---:|---:|---:|---|
| **子空间数学指标测试（#1–#11c, FP64 + FP32）** | 32 | **32** | 0 | 0 | 含 `#8b`、`#9A/B/C`、`#10a/b/c`、`#11a/b/c`，均验证 `svd_calls <= 1` 与 `m_cov + spur_dim == k_det` |
| **正交性容差校准（CPU 24 组合 × 10 种子 = 240 次 QR）** | 24 | **24** | 0 | 0 | 全部 24 组 CPU 组合通过暂定容差（FP64 `1e-11`, FP32 `1e-5`） |
| **正交性容差校准（CUDA 24 组合）** | 1 | 0 | 0 | **1** | 明确记录 `SKIP`（无 CUDA / PyTorch） |
| **PyTorch / GPU 依赖测试（回归、种子/cuDNN、T4 冒烟）** | 3 | 0 | 0 | **3** | 明确记录 `SKIP`（无 PyTorch / 无 T4 GPU） |
| **合计** | **60** | **56** | **0** | **4** | **未执行测试均标为 `SKIP`，绝不伪造 `PASS`** |

---

## 3. 失败项详情

- **本轮实际已执行的 56 项 CPU 测试中 `FAIL = 0`**。
- **4 项 `SKIP`（非通过，待 PyTorch + T4 环境补测）**：
  1. `CAL_CUDA_ALL_24_CELLS`：本地无 CUDA/PyTorch，24 组 CUDA 正交校准跳过；
  2. `TORCH_DEFAULT_AGSO_REGRESSION`：需 PyTorch 环境执行旧版 vs 新版 2 步 AdamW 回归比对；
  3. `TORCH_SEED_CUDNN_TEST`：需 PyTorch/CUDA 验证 `cudnn.deterministic` 与 `cudnn.benchmark`；
  4. `GPU_SMOKE_T4_T1_T2`：需 Kaggle T4 GPU 执行 `T1 -> T2` 冒烟验证。

---

## 4. 正交性容差实际校准数据与结论（CPU，每组 10 种子）

| Dtype | `d_in` | `k_cols` | 暂定容差 `tol_orth` | `frob_mean` | `frob_p95` | `frob_max` | `max_abs_max` | 判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| FP64 | 64 | 1 | `1e-11` | `1.332e-16` | `3.442e-16` | `4.441e-16` | `4.441e-16` | PASS |
| FP64 | 64 | 4 | `1e-11` | `6.058e-16` | `8.329e-16` | `8.645e-16` | `6.661e-16` | PASS |
| FP64 | 64 | 20 | `1e-11` | `1.761e-15` | `2.001e-15` | `2.005e-15` | `8.882e-16` | PASS |
| FP64 | 64 | 64 | `1e-11` | `5.580e-15` | `5.894e-15` | **`5.923e-15`** | `1.332e-15` | PASS |
| FP64 | 1536 | 64 | `1e-11` | `3.214e-15` | `3.388e-15` | `3.391e-15` | `1.110e-15` | PASS |
| FP64 | 8960 | 64 | `1e-11` | `2.590e-15` | `2.884e-15` | `2.927e-15` | `9.992e-16` | PASS |
| FP32 | 64 | 1 | `1e-5` | `5.960e-09` | `3.278e-08` | `5.960e-08` | `5.960e-08` | PASS |
| FP32 | 64 | 64 | `1e-5` | `1.117e-06` | `1.202e-06` | `1.205e-06` | `3.576e-07` | PASS |
| FP32 | 1536 | 1 | `1e-5` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | PASS |
| FP32 | 1536 | 4 | `1e-5` | `3.282e-07` | `4.626e-07` | `4.917e-07` | `3.576e-07` | PASS |
| FP32 | 1536 | 20 | `1e-5` | `7.127e-07` | `8.058e-07` | `8.329e-07` | `4.768e-07` | PASS |
| FP32 | 1536 | 64 | `1e-5` | `1.370e-06` | `1.477e-06` | **`1.481e-06`** | `4.768e-07` | PASS |
| FP32 | 8960 | 1 | `1e-5` | `1.192e-08` | `5.960e-08` | `5.960e-08` | `5.960e-08` | PASS |
| FP32 | 8960 | 64 | `1e-5` | `7.962e-07` | `8.515e-07` | `8.540e-07` | `2.980e-07` | PASS |

（全部 24 组完整数据保存在 `temp_review_phase2/orthogonality_calibration_results.csv`。）

- **校准结论**：
  1. 在 CPU（OpenBLAS 0.3.27）上，FP64 全部 12 组最大 Frobenius 误差为 `5.923e-15`（远低于 `1e-11`，余量 `>1,600×`）；FP32 全部 12 组最大 Frobenius 误差为 `1.481e-06`（低于 `1e-5`，余量 `~6.7×`）。
  2. 实测证实 Frobenius 误差确实随 `k_cols` 增大（如 FP32 `d=1536` 从 `k=1` 的 `0.0` 升至 `k=64` 的 `1.481e-6`），但在 `k_cols <= 64` 范围内，暂定阈值 `1e-11`（FP64）与 `1e-5`（FP32）在 CPU 上**全部适用、无需放宽**。
  3. **CUDA 尚未校准**：由于本地无 GPU，CUDA 24 组合为 `SKIP`，故两容差仍维持 `provisional` 直至 T4 实测完成。

---

## 5. 45° 边界在不同 dtype 下的实际表现（CPU）

| 角度 / 指标 | 精确数学预期 (`theoretical`) | CPU FP64 实测 (`raw_classification`) | CPU FP32 实测 (`raw_classification`) | CUDA 实测 |
|---|---|---|---|---|
| **45.00°** | $\sigma = 0.7071067811865475$, `m_cov=1, spur_dim=0` | $\hat{\sigma} = 0.7071067811865476$, `m_cov=1, spur_dim=0`, `ambiguous=True` | $\hat{\sigma} = 0.7071067690849304$, `m_cov=1, spur_dim=0`, `ambiguous=True` | `SKIP` |
| **44.99°** | `m_cov=1, spur_dim=0, ambiguous=False` | $\hat{\sigma} = 0.7072301838310177$, `m_cov=1, spur_dim=0, ambiguous=False` | $\hat{\sigma} = 0.7072302103042603$, `m_cov=1, spur_dim=0, ambiguous=False` | `SKIP` |
| **45.01°** | `m_cov=0, spur_dim=1, ambiguous=False` | $\hat{\sigma} = 0.7069833570023731$, `m_cov=0, spur_dim=1, ambiguous=False` | $\hat{\sigma} = 0.7069833278656006$, `m_cov=0, spur_dim=1, ambiguous=False` | `SKIP` |

- **关键观察**：FP32 实测 `45.00°` 奇异值为 `0.7071067690849304`（比 FP64 `1/sqrt(2)` 低 `1.21e-8`），`boundary_ambiguous=True` 准确捕获了该浮点边界敏感性，而共享 SVD 恒等式 `m_cov + spurious_subspace_dim == 1` 始终严格成立；`44.99°` 与 `45.01°` 在 FP64 与 FP32 上均清晰分离无歧义。

---

## 6. 现有源码与测试规范的差距及缺陷清单（只检查，未修复）

对 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` 执行只读静态核查与 NumPy 等价镜像复现，确认以下 **7 项缺陷/差距**：

| 编号 | 严重程度 | 文件与代码位置 | 复现输入 / 现状 | 实际结果 | 预期结果 | 是否影响正式实验 | 建议修复方式 |
|---|---|---|---|---|---|---|---|
| **D1** | **Critical** | `train_loop4.py` L125–129 | 空历史基 + 全零 `lora_A` `(16, 64)` | 存入 `k=16` 个虚假正交基向量 | `bases` 保持空（`k=0`） | **是**（退化场景污染后续投影） | `F0`：精确零早期返回 |
| **D2** | **High** | `train_loop4.py` L125–129 | 非空历史 `k_old=24` + 全零 `lora_A` | `k` 缩水至 `23`（丢弃历史基） | 原样保留 `k=24` 历史基 | **是**（无更新任务损耗历史基） | `F0`：零输入直接返回不重截断 |
| **D3** | **High** | `train_loop4.py` L126–128 | 空历史 + 秩-1 小信号 `norm=1e-7` | `k=16`（固定 `+1e-12` 破坏 95% 截断） | `k=1` | **是**（弱信号截断失效） | `F0`：移除 `+1e-12`，纯信号能量归一化 |
| **D4** | **High** | `train_loop4.py` L120–125 | 含 `NaN`/`Inf` 或平方溢出输入 | 无 `isfinite` 拦截，SVD 崩溃/污染 | 拒绝更新并记录标志 | **是**（异常训练崩溃） | `F0`：前置 `isfinite` 校验 |
| **D5** | **Medium** | `train_loop4.py` L159–161 | `selective_mode="strict"` | 提前返回，跳过 `conflict_ratios` | 正常统计 `gate_ratio=1.0` | **是**（WP3 基线缺日志） | `F4`：WP3 统一采用 `agso, tau=+inf` |
| **D6** | **Low** | `train_loop4.py` L493–499 | `method == "mid_agso_salience_topk"` | 100% 不可达死代码 | 清理死代码 | 否（维护隐患） | `F0`：清理 L493–499 |
| **D7** | **Blocker** | `train_loop4.py` 全局 | 缺少 `F0`–`F6` 能力 | 无 `a_proj_only`、层/归一化参数、`norm_svd`、`R_removed`、`max_memory_allocated`、NumPy/cuDNN 种子及 AdamW 状态回归钩子 | 完整支持预注册矩阵与回归验证 | **是**（阻塞 Phase 2.3） | 待审核批准后实施 `F0`–`F6` |

---

## 7. 是否具备进入代码冻结阶段的建议

- **明确建议：当前不具备进入代码冻结阶段（`NOT READY FOR FREEZE`）**。
- **原因**：
  1. 现有 `train_loop4.py` 存在 `D1`–`D4` 四项数值退化缺陷且尚未实现 `F0`–`F6`；
  2. 本地沙箱缺少 PyTorch 与 CUDA GPU，4 项 PyTorch/GPU 依赖测试（含 CUDA 24 组正交校准、2 步 AdamW 回归与 T4 冒烟）处于 `SKIP` 状态，必须在目标 PyTorch + T4 环境中补齐实测并通过后，方可进入代码冻结。

---

## 8. 测试脚本、日志与可复现命令位置

- 参考实现：`temp_review_phase2/subspace_metrics_ref.py`
- 验证入口：`temp_review_phase2/run_prefreeze_verification.py`
- 完整 JSON 日志：`temp_review_phase2/prefreeze_verification_log.json`
- 正交校准 CSV：`temp_review_phase2/orthogonality_calibration_results.csv`
- 可复现命令：
  ```bash
  python3 temp_review_phase2/run_prefreeze_verification.py
  ```
