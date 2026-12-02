# Phase 2.3 代码冻结前自动化测试与 GPU 冒烟测试规范（终稿 `PHASE_2_3_PREFREEZE_TESTS.md`）

- **状态声明**：本文件为 **Phase 2.3 代码冻结前测试设计规范**。当前尚未修改训练脚本、**尚未执行任何测试**、尚未启动正式 GPU 实验，不得将计划测试描述为已通过。
- **预算隔离原则**：本文件中的所有 CPU 单元测试与 T4 GPU 冒烟测试**不属于正式研究实验**，独立核算测试预算，**绝不混入 Phase 2.3 正式 36 次运行（373.3 min）预算**。

---

## 一、必须通过的 5 类核心冻结前测试（含输入、操作、预期结果与失败条件）

### 测试 1：默认 AGSO 回归测试（`test_default_agso_regression`）
- **目的**：验证引入 `F0`–`F6` 扩展与诊断开关后，默认 `mid_agso_lora` 的每一步计算结果与旧版 `train_loop4.py` 完全一致。
- **测试输入与受控条件**：
  - 使用**完全相同的** 4 层合成 Linear+LoRA 模型（$L=4, d_{\text{model}}=32, d_{\text{ff}}=64, r=4$，中层为 `[1, 2, 3]`）、完全相同的初始参数权重 $(\theta_0, A_0, B_0)$、完全相同的 2 批合成输入 $(x, y)$、完全相同的预置历史子空间 `U_hist` 与快照 `prev_b_snapshots`、完全相同的随机种子（含 `AdamW(lr=2e-4, wd=0.01)` 状态）与计算精度（`float16` autocast / `float32` 可训练参数）。
  - 新版默认配置严格锁定：`a_proj_layers="mid"`、`b_anchor_layers="all"`、`svd_mode="raw"`、`b_norm_mode="raw_sum"`，且开启 `F5` 全套诊断。
- **测试操作**：分别用“旧版 `train_loop4.py` 参考实现”与“新版冻结候选代码（默认配置）”各执行 2 步完整更新及 1 次任务末 `SubspaceBank.update_from_lora_a`，**逐项对比以下 6 个精确对象（明确：比较对象为“旧版 vs 新版”的 `SubspaceBank` 输出，而非要求训练前后子空间保持不变）**：
  1. `B-anchor loss`（`b_reg` 标量值）；
  2. **投影前梯度**（`G_pre`，即 `backward()` 累积完成、`project_grad_agso` 调用前的各中层 `lora_A.grad`）；
  3. **投影后梯度**（`G_post`，即 `project_grad_agso` 调用后的各中层 `lora_A.grad`）；
  4. **梯度裁剪后的梯度**（`G_clip`，即 `clip_grad_norm_(1.0)` 之后的可训练参数梯度）；
  5. **AdamW 更新后的参数**（`A_after, B_after`，即 `optimizer.step()` 后的全层权重）；
  6. **`SubspaceBank` 更新后的投影矩阵**（比较旧版输出 $P_{\text{old}} = U_{\text{out,old}} U_{\text{out,old}}^\top$ 与新版输出 $P_{\text{new}} = U_{\text{out,new}} U_{\text{out,new}}^\top$）。
- **预期结果**：上述 1–5 项最大绝对误差 $< 10^{-7}$（参数更新 $< 10^{-6}$）；第 6 项旧版与新版 `SubspaceBank` 截断维度 $k_{\text{old}} == k_{\text{new}}$ 且 $\|P_{\text{old}} - P_{\text{new}}\|_F < 10^{-6}$。
- **失败条件**：任一项超出容忍度，或默认配置意外触发 `norm_cols` / `layer_matched_sum`。
- **失败时最小复现信息落盘**：一旦失败，自动保存 `repro_failure_default_agso.json`（含失败步索引 `step_idx`、模块名 `param_name`、6 个比对对象的 `max_abs_diff`、`seed`、`dtype` 及张量形状），便于直接定位偏差环节。

### 测试 2：随机种子与确定性控制测试（`test_seed_reproducibility_and_isolation`）
- **测试输入**：`Train_Seed = 1024`，`Data_Split_Seed = 42`，合成数据集与小型 LoRA 模型。
- **测试操作**：验证新版 `set_seed(1024)` 后 Python `random`、NumPy `np.random`、PyTorch CPU `torch.randn` 的可复现性；检查 `cudnn.deterministic == True` 与 `cudnn.benchmark == False`；验证 `Random(1024 + 100*t + ep).shuffle` 与 `build_datasets()` 锁定 `Data_Split_Seed=42` 隔离。
- **预期结果**：Python/NumPy/PyTorch CPU 序列逐比特一致；cuDNN 标志生效；`Train_Seed` 不改变数据划分。
- **失败条件**：任一 RNG 不一致、cuDNN 标志未生效或数据划分随 `Train_Seed` 改变。
- **不可保证项声明**：实际 CUDA GPU 上仍不保证跨算子/跨驱动的完全确定性。

### 测试 3：$R_{\text{removed}}$ 与 $\text{Retention}_{\text{new}}$ 正确性测试（`test_r_removed_and_retention_exactness`）
- **Part A — $R_{\text{removed}}$ 解析测试**：覆盖未移除（`0.0`）、完全移除（`1.0`）、部分移除（`9/50 = 0.18`）、零梯度（`0.0`）、极小梯度（$10^{-10}$, 有限 $\in [0,1]$）及多层全局能量聚合（`(9+0)/(50+150)=0.045`），误差容忍度 $< 10^{-6}$。
- **Part B — 新方向保留率 $\text{Retention}_{\text{new}}$ 5 项解析测试**（$V_{\perp} = (I - U_{\text{old}}U_{\text{old}}^\top)V_{\text{new}}$，分母含 $\varepsilon = 10^{-12}$）：
  1. **完全正交**（$U_{\text{old}}=[e_1], V_{\text{new}}=[e_2]$）→ 预期 `1.0`；
  2. **完全位于历史子空间内**（$U_{\text{old}}=[e_1], V_{\text{new}}=[0.8 e_1]$）→ 预期 `0.0`（`has_novel=False`）；
  3. **部分位于历史子空间内**（$U_{\text{old}}=[e_1], V_{\text{new}}=[0.6 e_1 + 0.8 e_2]$）→ 预期 `1.0`；
  4. **因 95% 能量截断而丢失**（$U_{\text{old}}=[e_1], V_{\text{new}}=[0.01 e_2]$）→ 预期 `0.0`；
  5. **零矩阵**（$V_{\text{new}}=\mathbf{0}$）→ 预期 `0.0`（无 `NaN`/`Inf`）。
- **失败条件**：任一解析案例偏差 $> 10^{-6}$、历史方向污染导致 Case 2 > `0.0`、或出现 `NaN`/`Inf`。

### 测试 4：诊断无干扰测试（`test_diagnostics_non_interference`）
- **测试操作**：对比 `enable_diagnostics=False` 与 `enable_diagnostics=True`（开启 `R_removed`、计时、显存统计、张量拷贝、SVD 谱、$\text{Retention}_{\text{new}}$、日志写入）。
- **预期结果**：全部训练损失误差 $< 10^{-7}$，最终权重差 $< 10^{-6}$，全局 RNG 状态步进完全一致。
- **显式标注**：若开启 CUDA 精确计时而调用 `torch.cuda.synchronize()`，仅影响墙钟运行时间而不影响任何张量数值或训练轨迹，仍属于数值无干扰诊断；一旦发现任何诊断改变张量数值或消耗 RNG，必须立即剥离。

### 测试 5：T4 GPU 冒烟测试（`test_gpu_smoke_t4` — 可跨环境复核、无硬编码经验阈值）
- **测试输入**：在 Kaggle Tesla T4 上加载 `Qwen2.5-1.5B-Instruct`（LoRA $r=16$），每任务 `16` 条样本、2 个任务（`T1 -> T2`）、`EPOCHS=1`、`mid_agso_lora` + `enable_diagnostics=True`。
- **内存概念严格区分**：
  - `memory_allocated()`：当前活跃张量实际占用的 GPU 显存字节数（反映模型权重、LoRA 参数、活跃缓冲区与未释放引用）；
  - `memory_reserved()`：PyTorch CUDA caching allocator 向驱动申请并持有的总显存池（含已释放但缓存在池中待复用的显存块，**不代表泄漏**）；
  - `max_memory_allocated()`：自上次 `reset_peak_memory_stats()` 以来活跃张量显存的历史最高水位（真正峰值）。
- **CUDA 同步与精确计时位置**：
  - 在 `t > 0` 优化步中，**必须在进入 `project_grad_agso` 循环前调用 `torch.cuda.synchronize()` 再记录 `t0 = time.perf_counter()`，并在循环结束后立即再次调用 `torch.cuda.synchronize()` 再记录 `t1 = time.perf_counter()`**，防止异步 CUDA kernel 发射导致计时严重偏低。
- **环境无关、可复核的验收标准（禁止硬编码任何固定显存区间或固定泄漏 MB 经验阈值）**：
  1. **API 与峰值单调性**：每任务开始调用 `torch.cuda.reset_peak_memory_stats()`，任务训练期间及结束后满足 `max_memory_allocated() >= memory_allocated() > 0` 且 `memory_reserved() >= max_memory_allocated()`（证明显存统计与重置逻辑正常，不依赖具体硬件显存总量）；
  2. **同步计时有效性**：在 `t = 0`（无历史基）投影耗时为 `0.0`；在 `t > 0`（实际执行投影）时同步计时 `t_proj_ms > 0` 且为有限正数；
  3. **真正显存泄漏判定（基于活跃显存而非 `memory_reserved`）**：在 `run_experiment` 结束并执行 `del model, base_model, optimizer; gc.collect(); torch.cuda.empty_cache()` 后，对比运行前基线 `alloc_baseline`：`memory_allocated() - alloc_baseline == 0` 字节（允许 CUDA 上下文元数据极微波动 `<= 1 MB`），且在任务循环内部 `T1 -> T2` 结束清理后不出现活跃张量随任务线性累积；
  4. **诊断完整落盘**：`R_removed`、`gate_ratio`、`max_memory_allocated`、`memory_allocated`、`memory_reserved`、`t_proj_ms`、`A_t` 范数/谱、`Retention_new`、GSM8K 原始生成文本与双口径格式失败率全部非空且无 `NaN`/`Inf`。
- **失败条件**：OOM、峰值统计违背单调性、`t > 0` 投影计时为 `0`、清理后活跃显存 `memory_allocated()` 出现未释放残留增长，或诊断字段缺失/`NaN`。
- **独立测试预算**：CPU 单元测试 `< 2 min`（零 GPU）；T4 GPU 冒烟测试 1 次 `~2.5 min`（**独立预算，不计入正式 36 runs / 373.3 min**）。

---

## 二、WP1 / WP2 / WP3 / strict / B-matched 专项单元测试清单

| 测试名称 | 测试输入与操作 | 预期结果 | 失败条件 |
|---|---|---|---|
| `test_wp1_a_proj_only_isolation` | 运行 `a_proj_only` 2 任务合成训练 | `b_reg == 0`、`prev_b_snapshots == {}`、仅指定层更新 `SubspaceBank` 且 $t>0$ 投影 | 任何层产生 `b_reg` 或写入 `prev_b_snapshots` |
| `test_wp2_layer_partition_disjoint_complete` | 对 $L=28, 24$ 调用层划分函数 | `shallow ∪ mid ∪ deep == all`，两两交集为空 | 漏层、重层或默认 `mid` 与 `train_loop4.py` 不一致 |
| `test_wp2_b_matched_sum_math` | 合成 4 层模型，`Mid` 含 2 层（$\frac{L}{|S|}=2$）；对比 `All(λ=0.05)` 与 `Mid(matched, λ=0.05)` | 当各层 $\Delta B_l$ 相等时，`b_reg_matched == b_reg_all`（误差 $<10^{-6}$），单中层梯度为 `raw_sum` 的 2 倍 | 缩放因子错误或修改了 `raw_sum` 默认行为 |
| `test_wp3_strict_vs_agso_inf_equiv` | 同一合成梯度分别调用 `selective_mode="strict"` 与 `selective_mode="agso", tau=float("inf")` | 投影梯度最大绝对误差 $< 10^{-6}$；`agso(+inf)` 记录 `gate_ratio == 1.0` | 数值偏差 $\ge 10^{-6}$ 或 `agso(+inf)` 的 `gate_ratio != 1.0` |
| `test_wp3_svd_raw_vs_norm_isolation` | 同一未归一化 `A_t` 分别调用 `svd_mode="raw"` 与 `"norm_cols"` | `"norm_cols"` 拼接前各新列范数均为 `1.0`；`"raw"` 输出与旧版逐比特一致 | `"norm_cols"` 静默影响了 `"raw"` 默认路径 |
