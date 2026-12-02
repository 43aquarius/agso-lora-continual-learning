# Phase 2.3 代码冻结前自动化测试与 GPU 冒烟测试规范（终稿修订版 `PHASE_2_3_PREFREEZE_TESTS.md`）

- **状态声明**：本文件为 **Phase 2.3 代码冻结前测试设计规范**。当前尚未修改训练脚本、**尚未执行任何测试**、尚未启动正式 GPU 实验，不得将计划测试描述为已通过。
- **预算隔离原则**：本文件中的所有 CPU 单元测试与 T4 GPU 冒烟测试**不属于正式研究实验**，独立核算测试预算，**绝不混入 Phase 2.3 正式 36 次运行（373.3 min）预算**。

---

## 一、必须通过的 5 类核心冻结前测试（含输入、操作、预期结果与失败条件）

### 测试 1：默认 AGSO 回归测试（`test_default_agso_regression`）
- **目的**：验证引入 `F0`–`F6` 扩展与诊断开关后，默认 `mid_agso_lora` 完整计算路径的每一步数值与旧版 `train_loop4.py` 一致。
- **受控前提（强制）**：旧版参考实现与新版冻结候选代码（默认配置：`a_proj_layers="mid"`, `b_anchor_layers="all"`, `svd_mode="raw"`, `b_norm_mode="raw_sum"` + 开启 `F5` 诊断）必须在**完全相同的硬件（同设备）、相同的计算精度（`float16` autocast 前向 / `float32` 可训练参数及投影计算）、相同的 4 层合成模型初始化、相同的 2 批合成输入、相同的预置历史子空间 `U_hist` 与快照 `prev_b_snapshots`、以及相同的随机种子（含 `AdamW(lr=2e-4, wd=0.01)` 状态）**下运行。
- **逐项比较的 6 类对象及容差依据**（均须同时记录**最大绝对误差 `max_abs_diff`** 与 **相对误差 `rel_diff`**）：

| # | 比较对象 | 比较方式与容差要求 | 阈值依据 |
|---|---|---|---|
| 1 | `B-anchor loss`（`b_reg` 标量） | `abs_diff <= 1e-7` 且 `rel_diff <= 1e-6` | 相同 FP32 逐元素差平方求和，同硬件同精度下仅存在可忽略的浮点结合律舍入（FP32 机器精度 $\sim 1.19 \times 10^{-7}$）。 |
| 2 | **投影前梯度** `G_pre`（`backward()` 后） | `max_abs_diff <= 1e-7` 且 `rel_F_diff <= 1e-6` | 相同前向 autocast 与反向传播图，不含额外随机性或分支修改。 |
| 3 | **投影后梯度** `G_post`（`project_grad_agso` 后） | `max_abs_diff <= 1e-7` 且 `rel_F_diff <= 1e-6` | 单步 FP32 两次矩阵乘，同设备同输入下算术路径完全一致。 |
| 4 | **梯度裁剪后梯度** `G_clip`（`clip_grad_norm_(1.0)` 后） | `max_abs_diff <= 1e-7` 且 `rel_F_diff <= 1e-6` | 仅做全局范数缩放，FP32 误差保持在 $10^{-7}$ 量级。 |
| 5 | **AdamW 更新后参数** `A_after, B_after` | `max_abs_diff <= 1e-6` 且 `rel_F_diff <= 1e-5` | AdamW 串联一/二阶矩更新、$\sqrt{\hat{v}_t}+10^{-8}$ 除法与权重衰减，多步链式算术误差略高于单步梯度，故设 `1e-6 / 1e-5`。 |
| 6 | **旧版 vs 新版 `SubspaceBank` 投影矩阵** $P_{\text{old}} = U_{\text{old,out}}U_{\text{old,out}}^\top$ vs $P_{\text{new}} = U_{\text{new,out}}U_{\text{new,out}}^\top$ | `k_old == k_new`，且 $\|P_{\text{old}}-P_{\text{new}}\|_F \le 10^{-6}$ 与相对 Frobenius 误差 $\le 10^{-6}$ | 比较子空间投影矩阵而非直接比较奇异向量（避免奇异向量符号翻转或简并旋转）；小规模合成矩阵 FP32 Thin SVD 误差稳定在 $10^{-6}$ 内（明确：**比较旧版与新版输出，而非要求训练前后子空间保持不变**）。 |

- **失败条件**：任一对象超出上述绝对或相对误差容忍度，或截断维度 $k_{\text{old}} \ne k_{\text{new}}$。
- **失败时最小复现信息落盘**：自动保存 `repro_failure_default_agso.json`（含 `step_idx`、`param_name`、6 个比对对象的 `max_abs_diff` 与 `rel_diff`、`seed`、`dtype`、硬件标识及张量形状）。

### 测试 2：随机种子与确定性控制测试（`test_seed_reproducibility_and_isolation`）
- **测试操作**：验证新版 `set_seed(1024)` 后 Python `random`、NumPy `np.random`、PyTorch CPU `torch.randn` 的可复现性；检查 `cudnn.deterministic == True` 与 `cudnn.benchmark == False`；验证 `Random(1024 + 100*t + ep).shuffle` 与 `build_datasets()` 锁定 `Data_Split_Seed=42` 隔离。
- **不可保证项声明**：实际 CUDA GPU 上仍不保证跨算子/跨驱动的完全确定性。

### 测试 3：$R_{\text{removed}}$ 与 `novel_a_subspace_coverage`（$\text{Retention}_{\text{new}}$）正确性测试
- **Part A — $R_{\text{removed}}$ 解析测试**：覆盖未移除（`0.0`）、完全移除（`1.0`）、部分移除（`9/50 = 0.18`）、零梯度（`0.0`）、极小梯度（$10^{-10}$, 有限 $\in [0,1]$）及多层全局能量聚合（`(9+0)/(50+150)=0.045`），误差容忍度 $< 10^{-6}$。
- **Part B — 新方向覆盖率 `novel_a_subspace_coverage` 与 $\Delta k_{\text{add}}$ 5 项解析测试**：
  1. **完全正交**（$U_{\text{old}}=[e_1], V_{\text{new}}=[e_2]$）→ 预期 `coverage = 1.0`，$\Delta k_{\text{add}} = 1$；
  2. **完全位于历史子空间内**（$U_{\text{old}}=[e_1], V_{\text{new}}=[0.8 e_1]$）→ $V_{\perp}=\mathbf{0}$，预期 `coverage = 0.0`（`has_novel=False`），$\Delta k_{\text{add}} = 0$；
  3. **部分位于历史子空间内**（$U_{\text{old}}=[e_1], V_{\text{new}}=[0.6 e_1 + 0.8 e_2]$）→ $V_{\perp}=[0.8 e_2]$，预期 `coverage = 1.0`，$\Delta k_{\text{add}} = 1$；
  4. **因 95% 能量截断而丢失**（$U_{\text{old}}=[e_1], V_{\text{new}}=[0.01 e_2]$）→ $k_t=1, U_t=[e_1]$，预期 `coverage = 0.0`，$\Delta k_{\text{add}} = 0$；
  5. **零矩阵**（$V_{\text{new}}=\mathbf{0}$）→ 预期 `coverage = 0.0`，$\Delta k_{\text{add}} = 0$（无 `NaN`/`Inf`）。

### 测试 4：诊断无干扰测试（`test_diagnostics_non_interference`）
- **测试操作**：对比 `enable_diagnostics=False` 与 `enable_diagnostics=True`（开启 `R_removed`、计时、显存统计、张量拷贝、SVD 谱、`novel_a_subspace_coverage` / $\Delta k_{\text{add}}$、日志写入）。
- **预期结果**：全部训练损失误差 $\le 10^{-7}$，最终权重差 $\le 10^{-6}$，全局 RNG 状态步进完全一致（CUDA 同步计时仅影响墙钟时间而不改变张量数值轨迹）。

### 测试 5：T4 GPU 冒烟测试（`test_gpu_smoke_t4` — 显存状态分层、安全清理与同步计时）
- **测试输入**：在 Kaggle Tesla T4 上加载 `Qwen2.5-1.5B-Instruct`（LoRA $r=16$），每任务 `16` 条样本、2 个任务（`T1 -> T2`）、`EPOCHS=1`、`mid_agso_lora` + `enable_diagnostics=True`。
- **内存概念严格区分**：
  - `torch.cuda.memory_allocated()`：当前活跃张量占用的 GPU 显存（**判断活跃张量是否残留与显存泄漏的主要依据**）；
  - `torch.cuda.memory_reserved()`：PyTorch CUDA caching allocator 向驱动申请的总缓存池（allocator 可能正常释放或复用缓存块，**不能单独用于判定显存泄漏，也不强制要求 `memory_reserved() >= max_memory_allocated()` 在所有环境/阶段绝对成立**）；
  - `torch.cuda.max_memory_allocated()`：自上次 `reset_peak_memory_stats()` 以来的活跃张量峰值水位。
- **CUDA 同步与精确计时位置（保留不变）**：
  - 在 `t > 0` 优化步中，**必须在进入 `project_grad_agso` 循环前调用 `torch.cuda.synchronize()` 再记录 `t0 = time.perf_counter()`，并在循环结束后立即再次调用 `torch.cuda.synchronize()` 再记录 `t1 = time.perf_counter()`**。
- **安全、可复现的对象清理流程（对照真实 `train_loop4.py` L561）**：
  - 真实源码仅在函数末尾执行 `del model, base_model; gc.collect(); torch.cuda.empty_cache()`（未显式 `del optimizer` 且未考虑异常提前退出路径）。冒烟测试应将单次实验封装于独立作用域内，并在 `try ... finally` 中使用安全条件释放（对存在于当前作用域的 `"out"`, `"loss"`, `"optimizer"`, `"scheduler"`, `"model"`, `"base_model"` 逐一检查存在性后释放），再执行 `gc.collect()` 与 `torch.cuda.empty_cache()`。
- **最终验收标准（环境无关、无硬编码经验阈值）**：
  1. **显存指标记录与峰值有效性**：记录并报告 `alloc_baseline`、`peak_max_memory_allocated`、`memory_allocated_after`、`memory_reserved_after` 及 `memory_stats()` 摘要；要求任务期间 `max_memory_allocated() >= memory_allocated() > 0`，对 `memory_reserved()` 与 `max_memory_allocated()` 仅作记录报告，不因 allocator 正常释放缓存而误判失败；
  2. **同步计时有效性**：`t = 0` 投影耗时为 `0.0`；`t > 0` 同步计时 `t_proj_ms > 0` 且为有限正数；
  3. **真实显存泄漏判定**：以 `memory_allocated()` 为主要依据——记录并报告实际差值 `leak_delta = memory_allocated_after - alloc_baseline`、基线、峰值与清理后数值；要求任务循环内部 `T1 -> T2` 清理后活跃张量不呈线性增长，且运行清理后 `leak_delta <= 1 MB`（**明确标注：该 `1 MB` 仅作为 CUDA 上下文/驱动元数据的测量噪声容差，而非算法阈值**）；
  4. **诊断完整落盘**：`R_removed`、`gate_ratio`、显存指标、`t_proj_ms`、`A_t` 范数/谱、`novel_a_subspace_coverage` / $\Delta k_{\text{add}}$、GSM8K 原始生成文本与双口径格式失败率全部非空且无 `NaN`/`Inf`。
- **独立测试预算**：CPU 单元测试 `< 2 min`（零 GPU）；T4 GPU 冒烟测试 1 次 `~2.5 min`（**独立预算，不计入正式 36 runs / 373.3 min**）。

---

## 二、WP1 / WP2 / WP3 / strict / B-matched 专项单元测试清单

| 测试名称 | 测试输入与操作 | 预期结果 | 失败条件 |
|---|---|---|---|
| `test_wp1_a_proj_only_isolation` | 运行 `a_proj_only` 2 任务合成训练 | `b_reg == 0`、`prev_b_snapshots == {}`、仅指定层更新 `SubspaceBank` 且 $t>0$ 投影 | 任何层产生 `b_reg` 或写入 `prev_b_snapshots` |
| `test_wp2_layer_partition_disjoint_complete` | 对 $L=28, 24$ 调用层划分函数 | `shallow ∪ mid ∪ deep == all`，两两交集为空 | 漏层、重层或默认 `mid` 与 `train_loop4.py` 不一致 |
| `test_wp2_b_matched_sum_math` | 合成 4 层模型，`Mid` 含 2 层（$\frac{L}{|S|}=2$）；对比 `All(λ=0.05)` 与 `Mid(matched, λ=0.05)` | 当各层 $\Delta B_l$ 相等时，`b_reg_matched == b_reg_all`（误差 $<10^{-6}$），单中层梯度为 `raw_sum` 的 2 倍 | 缩放因子错误或修改了 `raw_sum` 默认行为 |
| `test_wp3_strict_vs_agso_inf_equiv` | 同一合成梯度分别调用 `selective_mode="strict"` 与 `selective_mode="agso", tau=float("inf")` | 投影梯度最大绝对误差 $\le 10^{-6}$；`agso(+inf)` 记录 `gate_ratio == 1.0` | 数值偏差 $> 10^{-6}$ 或 `agso(+inf)` 的 `gate_ratio != 1.0` |
| `test_wp3_svd_raw_vs_norm_isolation` | 同一未归一化 `A_t` 分别调用 `svd_mode="raw"` 与 `"norm_cols"` | `"norm_cols"` 拼接前各新列范数均为 `1.0`；`"raw"` 输出与旧版逐比特一致 | `"norm_cols"` 静默影响了 `"raw"` 默认路径 |
