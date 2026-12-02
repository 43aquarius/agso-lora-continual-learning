# Phase 2.3 代码冻结前自动化测试与 GPU 冒烟测试规范（`PHASE_2_3_PREFREEZE_TESTS.md`）

- **状态声明**：本文件为 **Phase 2.3 代码冻结前测试设计规范**。当前尚未修改训练脚本、**尚未执行任何测试**、尚未启动正式 GPU 实验，不得将计划测试描述为已通过。
- **预算隔离原则**：本文件中的所有 CPU 单元测试与 T4 GPU 冒烟测试**不属于正式研究实验**，独立核算测试预算，**绝不混入 Phase 2.3 正式 36 次运行（373.3 min）预算**。

---

## 一、必须通过的 6 类核心冻结前测试（含输入、操作、预期结果与失败条件）

### 测试 1：默认 AGSO 回归测试（`test_default_agso_regression`）
- **目的**：验证引入 `F0`–`F6` 扩展与诊断开关后，默认 `mid_agso_lora` 完整计算路径的每一步数值与 AdamW 优化器状态均与旧版 `train_loop4.py` 一致。
- **受控前提（强制）**：旧版参考实现与新版冻结候选代码（默认配置：`a_proj_layers="mid"`, `b_anchor_layers="all"`, `svd_mode="raw"`, `b_norm_mode="raw_sum"` + 开启 `F5` 诊断）必须在**完全相同的硬件（同设备）、相同的计算精度（`float16` autocast 前向 / `float32` 可训练参数及投影计算）、相同的 4 层合成模型初始化、相同的 2 批合成输入（非全零正常能量输入）、相同的预置历史子空间 `U_hist` 与快照 `prev_b_snapshots`、以及相同的随机种子（含 `AdamW(lr=2e-4, wd=0.01)` 状态）**下运行 2 步更新。
- **相对误差正式定义（处理参考值接近零的情形）**：
  $$\text{rel\_diff}(a, b) = \frac{|a - b|}{\max(|a|, |b|, \delta_{\text{floor}})}, \quad \text{rel\_F\_diff}(X, Y) = \frac{\|X - Y\|_F}{\max(\|X\|_F, \|Y\|_F, \delta_{\text{floor}})}, \quad \delta_{\text{floor}} = 10^{-8}$$
  当参考值接近零（如 `t=0` 时 `b_reg = 0` 或局部零梯度）时，$\delta_{\text{floor}} = 10^{-8}$ 可避免 `0/0` 或分母过小导致的虚假放大。
- **容差依据边界说明**：FP32 机器精度（$\epsilon_{\text{mach}} \approx 1.19\times 10^{-7}$）仅是单次标量运算的舍入单位，**不能直接作为所有张量的统一绝对误差依据**（张量误差随维度、范数累积，且前向 `float16` autocast 单元精度为 $2^{-10} \approx 9.77\times 10^{-4}$）。本测试之所以采用严格的 `1e-7 / 1e-6` 阈值，**严格依赖于受控前提**：两套代码在同硬件、同精度、同输入与同算术执行顺序下，除不可避免的局部归约顺序外不存在数值分歧。
- **逐项比较的对象与容差要求**（均须记录 `max_abs_diff` 与 `rel_diff`/`rel_F_diff`）：
  1. `B-anchor loss`（`b_reg` 标量）：`abs_diff <= 1e-7` 且 `rel_diff <= 1e-6`；
  2. **投影前梯度** `G_pre`：`max_abs_diff <= 1e-7` 且 `rel_F_diff <= 1e-6`；
  3. **投影后梯度** `G_post`：`max_abs_diff <= 1e-7` 且 `rel_F_diff <= 1e-6`；
  4. **梯度裁剪后梯度** `G_clip`：`max_abs_diff <= 1e-7` 且 `rel_F_diff <= 1e-6`；
  5. **AdamW 更新后参数与优化器内部状态（2 步连续验证）**：
     - 参数 `A_after, B_after`：`max_abs_diff <= 1e-6` 且 `rel_F_diff <= 1e-5`；
     - 优化器一阶矩 `exp_avg`：$m_t$ 的 `max_abs_diff <= 1e-6` 且 `rel_F_diff <= 1e-5`；
     - 优化器二阶矩 `exp_avg_sq`：$v_t$ 的 `max_abs_diff <= 1e-6` 且 `rel_F_diff <= 1e-5`；
     - 步数计数器 `optimizer.state[p]["step"]`：**精确相等**（`step_old == step_new == 2`）；
  6. **旧版 vs 新版 `SubspaceBank` 投影矩阵** $P_{\text{old}} = U_{\text{old,out}}U_{\text{old,out}}^\top$ vs $P_{\text{new}} = U_{\text{new,out}}U_{\text{new,out}}^\top$：`k_old == k_new`，且 $\|P_{\text{old}}-P_{\text{new}}\|_F \le 10^{-6}$、`rel_F_diff <= 1e-6`（明确比较旧版与新版输出，而非要求训练前后子空间保持不变）。
- **失败条件与最小复现落盘**：任一项超差或步数不等即判定失败，并自动落盘 `repro_failure_default_agso.json`。

### 测试 2：`SubspaceBank` 全零与极小能量输入退化测试（`test_subspace_bank_zero_and_tiny_energy`）
针对现有源码 `update_from_lora_a()`（`train_loop4.py` L119–129）缺陷及 `F0` 修复方案的强制冻结前验证：
1. **Case Z1（空历史基 + 全零输入 $V_{\text{new}} = \mathbf{0}$）**：
   - *预期结果*：`module_name` 仍不在 `bank.bases` 中（**不允许存入由零矩阵 SVD 产生的任意虚假正交基**）；后续任务调用 `project_grad_agso(g)` 时 `g` 保持原样不变（`R_removed == 0.0`）。
   - *失败条件*：写入了非空基矩阵或后续正常梯度被投影修改。
2. **Case Z2（已有历史基 $U_{\text{old}}$ + 全零输入 $V_{\text{new}} = \mathbf{0}$）**：
   - *预期结果*：即使 $k_{\text{old}} \ge 20$，**原样保留 $U_{\text{old}}$**（维度 $k_t == k_{\text{old}}$ 且 $P_t == U_{\text{old}}U_{\text{old}}^\top$），不引入新方向也不因重复 95% 截断丢失 5% 既有历史方向；`novel_a_subspace_coverage == 0.0`、$\Delta k_{\text{add}} == 0$、`hist_subspace_retention == 1.0`。
   - *失败条件*：历史基维度缩水、方向改变或新增虚假方向。
3. **Case Z3（极小能量输入，如 $V_{\text{new}}$ 第一列范数为 $10^{-7}$、$\sum s_i^2 = 10^{-14} \ll 10^{-12}$）**：
   - *预期结果*：不因固定 `+ 1e-12` 导致 95% 能量截断失效并保留噪声方向；按 `F0` 能量阈值保护逻辑安全跳过（无历史基时不创建虚假基，有历史基时原样保留 $U_{\text{old}}$）；或当有效能量 $> 10^{-12}$ 且纯信号归一化时，95% 截断精确按真实信号能量比工作。
   - *失败条件*：固定 `+ 1e-12` 压低归一化能量比从而保留全部 `r` 个奇异向量。
4. **Case Z4（后续梯度投影安全验证）**：在 Case Z1 与 Z2 之后输入非零随机梯度 $G$，验证 Z1 下 `G_post == G`（不误删任何梯度），Z2 下仅按原始 $U_{\text{old}}$ 投影而不受零输入干扰。

### 测试 3：随机种子与确定性控制测试（`test_seed_reproducibility_and_isolation`）
验证新版 `set_seed(1024)` 后 Python / NumPy / PyTorch CPU 可复现性、`cudnn.deterministic == True`、`cudnn.benchmark == False`，以及 `Data_Split_Seed=42` 与 `Train_Seed` 隔离（显式声明 GPU 算子仍不保证完全确定性）。

### 测试 4：$R_{\text{removed}}$、$\text{novel\_a\_subspace\_coverage}$、$\text{hist\_subspace\_retention}$ 及 GSM8K 独立解析单测
- **Part A — $R_{\text{removed}}$**：覆盖未移除（`0.0`）、完全移除（`1.0`）、部分移除（`0.18`）、零梯度（`0.0`）、极小梯度及多层全局聚合（`0.045`），误差 $< 10^{-6}$。
- **Part B — $\text{novel\_a\_subspace\_coverage}$、$\Delta k_{\text{add}}$ 与 $\text{hist\_subspace\_retention}$**：覆盖完全正交（`cov=1.0, Δk=1, hist=1.0`）、完全在历史内（`cov=0.0, Δk=0, hist=1.0`）、部分在历史内（`cov=1.0, Δk=1, hist=1.0`）、95% 截断丢失（`cov=0.0, Δk=0, hist=1.0`）、零矩阵（`cov=0.0, Δk=0, hist=1.0`）。
- **Part C — 独立 GSM8K 格式解析单测（`test_gsm8k_format_parsing_and_raw_dump`）**：从 `T1 -> T2` GPU 冒烟测试中**移出**，单独构造合成输出样例验证 `eval_gsm8k_task()`（`train_loop4.py` L333–342）正则 `r"####\s*([-+]?\d[\d,\.]*)"`（含正负号、逗号、小数、后置文本）、回退 `re.findall`、空提取 `""`、双口径失败率（`strict_hash_failure_rate`、`total_extraction_failure_rate`）与原始文本保存。

### 测试 5：诊断无干扰测试（`test_diagnostics_non_interference`）
对比 `enable_diagnostics=False` 与 `True`，要求损失差 $\le 10^{-7}$、参数差 $\le 10^{-6}$、全局 RNG 状态一致（CUDA 同步仅影响耗时而不改变数值）。

### 测试 6：T4 GPU 冒烟测试（`test_gpu_smoke_t4` — 范围 `T1 -> T2` 严格一致）
- **测试范围**：在 Kaggle T4 上加载 `Qwen2.5-1.5B-Instruct`，每任务 `16` 条样本，仅运行 **`T1 (Finance) -> T2 (ARC-Challenge)`**（`EPOCHS=1`），`mid_agso_lora` + `enable_diagnostics=True`。**与测试范围严格对齐：本冒烟测试仅验收 `T1/T2` 相关指标，不要求记录属于 `T3` 的 GSM8K 原始生成文本或格式解析失败率**（GSM8K 解析由测试 4 Part C 独立覆盖）。
- **显存与基线定义（纠正概念混淆）**：
  - `torch.cuda.memory_allocated()` 仅反映 PyTorch 活跃 CUDA 张量分配字节数，**不包含 CUDA 驱动/上下文自身元数据**；
  - `alloc_baseline` 在 CUDA 上下文初始化完成后、调用 `run_smoke_experiment()` **之前**测量；
  - 在 `run_smoke_experiment()` 独立作用域的 `try ... finally` 中按存在性条件释放 `"out", "loss", "optimizer", "scheduler", "model", "base_model"` 后执行 `gc.collect(); torch.cuda.empty_cache()`，再测量 `memory_allocated_after`；
  - 计算并报告 `alloc_baseline`、`peak_max_memory_allocated`、`memory_allocated_after`、`memory_reserved_after` 及真实差值 `leak_delta = memory_allocated_after - alloc_baseline`。
  - **验收标准**：`max_memory_allocated() >= memory_allocated() > 0`；`t=0` 投影耗时 `0.0`，`t>0` 前后调用 `torch.cuda.synchronize()` 后 `t_proj_ms > 0`；`leak_delta <= 1 MB`（**明确标注：`1 MB` 仅是 PyTorch 内部小缓冲区/统计波动的测量噪声容差，而非算法阈值或 CUDA 上下文元数据**）；`memory_reserved()` 仅作记录报告，不单独用于判定泄漏。`T1/T2` 诊断字段（`R_removed`、`gate_ratio`、显存、`t_proj_ms`、$A_t$ 谱、`novel_a_subspace_coverage`、$\Delta k_{\text{add}}$、`hist_subspace_retention`）完整落盘且无 `NaN`/`Inf`。
- **独立测试预算**：CPU 单元测试 `< 2 min`；T4 GPU 冒烟测试 1 次 `~2.5 min`（不计入正式 36 runs / 373.3 min）。

---

## 二、WP1 / WP2 / WP3 / strict / B-matched 专项单元测试清单

- `test_wp1_a_proj_only_isolation`
- `test_wp2_layer_partition_disjoint_complete`
- `test_wp2_b_matched_sum_math`
- `test_wp3_strict_vs_agso_inf_equiv`
- `test_wp3_svd_raw_vs_norm_isolation`
