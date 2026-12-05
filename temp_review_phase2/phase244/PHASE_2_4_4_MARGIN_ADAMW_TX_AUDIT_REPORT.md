# Phase 2.4.4 独立审计报告：FP32 安全裕度认证、AdamW 更新空间审计与 `BaseException` 事务安全

**阶段**：Phase 2.4.4（FP32-Safe M5 Margin Certification, AdamW Update-Space Audit & Transaction Safety）  
**分支 / 父提交**：`review/phase-2-2-temp`（Parent SHA：`22b7b3cc0e4e889a99dee28c5979d528ab47f347`，基于 Phase 2.4.3）  
**Kaggle CPU 凭证**：[`merivirrat/agso-lora-phase244-margin-tx`](https://www.kaggle.com/code/merivirrat/agso-lora-phase244-margin-tx)（Version 1，`enable_gpu: false`，耗时 `548.59s`，`torch_num_threads=1`，`GPU runs = 0`，未下载任何外部模型权重）  
**运行时环境**：Python `3.13.18` / NumPy `2.1.3` / SciPy `1.16.3` / PyTorch `2.11.0+cpu` / Transformers `5.20.2` / PEFT `0.21.2`（`eps_fp64 = 2.2204e-16`，`u_fp32_rn = 2^-24 = 5.9605e-08`，`tol_rel` **与 Phase 2.4.2/2.4.3 完全一致、未放宽**）  
**最终验收结论**：**`READY_FOR_PRODUCTION_INTEGRATION_DESIGN_REVIEW`**（CPU 门禁 A–H 全部独立通过；**声明：本结论仅表示具备进入“生产集成设计评审”的 CPU 证据基础，不代表已批准生产代码集成或 GPU Pilot**）

## 1. 认识论分级总览（严格区分证明、数值支持、经验策略与未证假设）

| 命题 / 机制 | 认识论层级 | 精确依据与适用边界 |
| :--- | :--- | :--- |
| 给定最终 `A_final` 与因子化 $G_s = (B_{\text{new}}^T \tilde{B}_s)\tilde{A}_s$，IEEE-754 binary32 舍入误差满足 $\|\langle B_{\text{new}}(\text{fp32}(A)-A), H_s\rangle\| \le \sum_{i,j}(u_{32}\|A_{ij}\|+\tfrac{1}{2}\eta_{\text{sub}})\|(G_s)_{ij}\| =: b_s(A)$ | **数学证明** | 三角不等式 + IEEE-754 最近偶数舍入逐元素误差界（无溢出至 `Inf` 前提下严格成立）。若不动点认证 $c_s(A_{\text{final}}) \ge b_s(A_{\text{final}}) + \delta_{\text{fp64},s}$，则精确 $c_s(\text{fp32}(A_{\text{final}})) \ge 0 > -\text{tol\_rel}$。 |
| 单锚点不动点 Lipschitz 常数：沿单一奇异方向 $u_k$ 时 $L \le \gamma u_{32}\sqrt{r d_{\text{in}}} \ll 1$ 与 $\kappa(B)$ 无关；跨谱（同时含 $u_1, u_r$）时 $L = O(\gamma u_{32}\kappa(B)\sqrt{r d_{\text{in}}})$ | **数学证明** | 由 $G_s = B^T H_s$ 与 $B^+$ 缩放直接推出；实测 `cond(B)=1e9` 跨谱锚点确实触发 `MARGIN_FIXPOINT_NONCONVERGENT`（`iters=4`）并 fail-closed。 |
| `S3f_JOINT_AB_PRECOND_WD` 在零新梯度（$g_{t+1}=0$）下消除一阶动量 + 解耦权重衰减的历史冲突 | **数学证明（一阶项）** | 在联合预条件度量 $D = \text{blkdiag}(D_A, D_B)$ 下求解对偶 QP 含 $-2\lambda \langle B_t A_t, H_s\rangle$ 与 FP32 动量舍入保护；10 种子实际存储 FP32 `exp_avg` 回读违约率为 **`0.0000 ± 0.0000`**。但不包含二阶双线性项 $\Delta B_0 \Delta A_0$（违约率 `34.35%`）。 |
| $\gamma=1.5$ + `5%` 裕度偏移上限在 10 种子真实 PEFT 与压力测试中 `0` 次 `FAIL_POSTCAST` | **数值实验支持** | Task A 全部正 $\gamma$ 激活样本 `2,812/2,812`、Task C 10 种子 `25,970/25,970` 全部通过 FP32 回读校验，上界覆盖率 `100.000%`（最大比值 `0.1337`）。 |
| `S3c_PROJ_M_AB_EUCLID` 将真实随机下一步反弹率从 `94.05%` 降至 `43.61%` | **经验策略（非理论保证）** | 在零新梯度下 `S3c` 违背实际预条件更新方向 **`18.81% ± 6.52%`**（最差 `33.51%`）；其更低随机反弹率来自欧氏与 $D$ 度量失配带来的正向内点过投影缓冲（`mean_next_c = +4.70e-3`）。 |
| 真实 `Qwen2.5-1.5B` 在 FP16/BF16 混合精度激活、长序列、1000+ 步 GPU 训练下的 M5 触发率与遗忘收益 | **尚未证明的假设** | 当前全部证据来自微型 6 层 CPU 模型与解析内存/FLOPs 估算，须经独立审核批准后由后续 GPU Pilot 实测验证。 |

## 2. 任务 A：FP32 内点安全裕度的严格认证（A1 / A2 / A3）

### A1. 单调不动点认证求解器与 Fail-Closed 机制
`factored_m5_solve_certified()` 对每个触发 M5 的模块严格记录 5 个独立量：求解前候选裕度 `pre_margin`、FP64 求解后候选约束 `c_fp64_min`、最终 `A_final` 的理论 FP32 舍入上界 `final_bound`、实际写入 `torch.float32` 并回读后的真实约束 `c_act_min`（`c_act_norm_min`）、以及最终权威状态 `commit_status`。

- **单调迭代**：从零裕度解 $A_{\text{zero}}$ 播种，$\mu_s^{(k)} = \max\big(\mu_s^{(k-1)}, \gamma (b_s(A^{(k)}) + \delta_{\text{fp64},s})\big)$（$\delta_{\text{fp64},s} = 64 \varepsilon_{64}\sqrt{d_{\text{out}}d_{\text{in}}}(\|W_{\text{old}}\|+\|W^{(k)}\|)\|H_s\|$），最大迭代 `max_margin_iters = 8`。仅当**全部可表征锚点**满足 $c_s(A^{(k)}) \ge b_s(A^{(k)}) + \delta_{\text{fp64},s}$ 时标记 `fp_certified = True`。
- **过度推进硬上限**：若裕度额外引入的有效权重偏移 $\|B_{\text{new}}(A^{(k)} - A_{\text{zero}})\|_F / \|\Delta W_{\text{cand}}\|_F > 0.05$（`5%`），立即 fail-closed 返回 **`FAIL_INFEASIBLE`（`MARGIN_EXCESS_PERTURBATION`）**，禁止无限制推进。
- **非收敛死代码验证**：构造 `cond(B) = 1e9` 且同时跨越 $u_1, u_r$ 的跨谱锚点（$L \gg 1$）：无上限模式在第 4 步（`max_margin_iters=4`）真实触发 **`FAIL_INFEASIBLE / MARGIN_FIXPOINT_NONCONVERGENT`**；有上限模式触发 **`FAIL_INFEASIBLE / MARGIN_EXCESS_PERTURBATION`**，二者均未写入未验证参数。
- **最终权威判据**：无论 `fp_certified` 真假，一律执行 FP32 实际写入 + 回读 + 未放宽的 `_postcheck_diag`。

### A2. Gamma 扫描与修正幅度权衡（10 种子 × 260 案例 = 3,380 次评测）
完整表见 `output/fp32_margin_gamma_sweep.csv`（以下列示 `gamma = 0.0` 基线及 `capped_5pct` / `uncapped` 关键行）：

| 上限模式 | `gamma` | 激活数 | FP32 通过 / `FAIL_POSTCAST` | 超 5% 上限拒绝 | 其他 FP64 失败 | 上界覆盖率（最大比值） | 最小 `c_actual_norm` | 中位裕度偏移比 | 最大裕度偏移比 | 平均/最大迭代 | 平均耗时 (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `uncapped` | `0.0` | 209 | 94 / **115** (`44.98%`) | 0 | 30* | 100% (`0.0757`) | **`-2.863e-03`** | `0.000e+00` | `0.000e+00` | 1.000 / 1 | 3.245 |
| `uncapped` | `1.05` | 239 | 239 / **0** | 0 | 0 | 100% (`0.1337`) | `+1.565e-08` | `2.357e-07` | `7.243e-02` | 1.042 / 2 | 4.035 |
| `uncapped` | `1.5` | 239 | 239 / **0** | 0 | 0 | 100% (`0.0877`) | `+2.178e-08` | `3.367e-07` | `9.198e-02` | 1.000 / 1 | 3.563 |
| `uncapped` | `4.0` | 239 | 239 / **0** | 0 | 0 | 100% (`0.0800`) | `+5.877e-08` | `8.980e-07` | `2.453e-01` | 1.000 / 1 | 3.690 |
| `capped_5pct` | `1.05` | 231 | 231 / **0** | 8 | 0 | 100% (`0.1337`) | `+1.565e-08` | `1.725e-07` | `4.940e-02` | 1.009 / 2 | 3.522 |
| `capped_5pct` | `1.25` | 229 | 229 / **0** | 10 | 0 | 100% (`0.1076`) | `+1.835e-08` | `2.049e-07` | `7.520e-03` | 1.000 / 1 | 3.435 |
| **`capped_5pct`** | **`1.5`** | **229** | **229 / 0** | **10** | **0** | **100% (`0.0877`)** | **`+2.178e-08`** | **`2.459e-07`** | **`9.024e-03`** | **1.000 / 1** | **3.396** |
| `capped_5pct` | `2.0` | 229 | 229 / **0** | 10 | 0 | 100% (`0.0959`) | `+2.933e-08` | `3.278e-07` | `1.203e-02` | 1.000 / 1 | 3.628 |
| `capped_5pct` | `3.0` | 229 | 229 / **0** | 10 | 0 | 100% (`0.0663`) | `+4.397e-08` | `4.917e-07` | `1.805e-02` | 1.000 / 1 | 3.920 |
| `capped_5pct` | `4.0` | 229 | 229 / **0** | 10 | 0 | 100% (`0.0800`) | `+5.877e-08` | `6.556e-07` | `2.407e-02` | 1.000 / 1 | 3.524 |

*\*`gamma = 0.0` 的 30 次 FP64 失败恰好对应 10 种子 × 3 尺度的 `6_fp32_rounding_sens`：该场景构造的锚点 $H_r = -\alpha \Delta W_r$ 与候选更新严格反向共线且完全落在 $\text{col}(B_0)$ 内，零裕度投影将 $\Delta W_{\text{zero}}$ 精确抵消至 `0` 而触发抵消噪声护栏；加入极小正裕度（`max_margin_shift_ratio = 1.12e-3`）后 $\Delta W_{\text{final}} = +(\mu/\|H_r\|^2)H_r$，因此其归一化余弦 `c_actual_norm` 自然接近 `+1.0`（`0.919–0.990`）。*

**推荐 $\gamma = 1.5$（配 `max_margin_shift_ratio = 0.05`）的综合理由（非仅凭通过率）**：
1. $\gamma = 1.05$ 过于贴近 1.0，仍需 2 次迭代（`1.042` / `1.009`）；$\gamma \ge 1.25$ 全部 1 步收敛。
2. $\gamma = 1.5$ 在确定性最坏上界外保留 50% 余量（对 `A_k` 轻度增长一步到位），同时中位裕度偏移仅 **`2.46e-7`**（占候选步长的 `0.000025%`），耗时最低（`3.396 ms`），避免 $\gamma = 3.0/4.0$ 将偏移无谓放大 2–3 倍。
3. `5%` 上限精确拦截全部 **`10/10`** 极端 `cond(B)=1e7` 过度推进样本（见 `output/fp32_margin_10seed_regimes_g15.csv`），将最大裕度偏移从 `9.20%` 压至 `0.90%`；而在 40 个真实 PEFT Qwen2 案例、5 锚点、大小更新、5 种 `||A||/||B||` 尺度比（`0.1..1000`）与高度相关锚点（`cos ∈ {±0.9, ±0.99, +0.999}`）上 **`0` 次被拒绝、`0` 次 `FAIL_POSTCAST`**（真实 PEFT 最大偏移仅 `2.69e-7`）。

## 3. 任务 B & C：AdamW 实际更新方向推导与 10 种子三任务验证

### B1. 精确 AdamW 参数更新表达式与有效权重变化
对 LoRA 因子 $X \in \{A, B\}$，第 $t+1$ 步实际更新为：
$$m_X^{(t+1)} = \beta_1 m_X^{(t)} + (1-\beta_1) g_X, \qquad v_X^{(t+1)} = \beta_2 v_X^{(t)} + (1-\beta_2)(g_X \odot g_X)$$
$$\hat{m}_X^{(t+1)} = \frac{m_X^{(t+1)}}{1 - \beta_1^{t_X+1}}, \qquad D_X^{(t+1)} = \frac{1}{\sqrt{v_X^{(t+1)}/(1 - \beta_2^{t_X+1})} + \varepsilon}$$
$$\Delta X = \underbrace{-\eta \lambda X_t}_{\text{解耦权重衰减}} \underbrace{- \eta \alpha_X D_X^{(t+1)} \odot m_X^{(t)}}_{\text{继承动量（第 }t\text{ 步末可知）}} \underbrace{- \eta \frac{1-\beta_1}{1-\beta_1^{t_X+1}} D_X^{(t+1)} \odot g_X}_{\text{未观测新梯度}}$$
其中 $\alpha_X = \beta_1/(1-\beta_1^{t_X+1})$。代入 $\Delta W = \Delta B\,A_t + B_t\,\Delta A + \Delta B\,\Delta A$：
- 零新梯度（$g_{t+1}=0$）下的一阶可预测约束变化为：
  $$\eta^{-1}\langle \Delta B_{\text{pred}} A_t + B_t \Delta A_{\text{pred}}, H_s \rangle = -\alpha_A \langle D_A m_A^{(t)}, G_s^A \rangle - \alpha_B \langle D_B m_B^{(t)}, G_s^B \rangle - 2\lambda \langle B_t A_t, H_s \rangle$$
- **为什么任何状态策略都不能数学保证下一步零反弹**：因为 $g_A^{(t+1)}, g_B^{(t+1)}$ 在第 $t$ 步末**严格不可观测**，且 $D_X^{(t+1)}$ 随 $g^2$ 变化、$\Delta B \Delta A$ 为双线性项。因此**历史约束的唯一硬数学保障是 `opt.step()` 之后的 M5 求解 + FP32 实际回读提交门禁**。

### B2 & C. 10 种子 × 3 任务 × 20 有效步/任务公平对比（`gamma = 1.5`，`5%` 上限）
所有 7 种策略（均严格不线性投影 `exp_avg_sq`）在 **10 个独立随机种子（`24401..24410`）** 上共享逐位相同的 Task 1 结束状态、输入 batch 与每步 dropout RNG 种子（共 `70` 组运行、`2,940` 条逐拍漂移记录，详见 `output/adamw_strategy_comparison_10seed.csv`、`adamw_strategy_per_seed.csv`、`multistep_constraint_drift_10seed.csv`）。

| 策略 | M5 激活数 (`mean±std`) | `FAIL_POSTCAST` 总计 | FP32 回读零梯度动量违约率 | FP32 回读零梯度含 WD 违约率 | FP32 回读零梯度全双线性违约率 | **真实下一步反弹率 (`mean±std`)** | `mean_next_c` | 平均 `||dW_corr|| / ||dW||` | T2 / T3 末步 Loss | 总开销 (`ms/step`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1_KEEP_ORIGINAL` | `476.2 ± 55.3` | **0** | `0.9996` | `1.0000` | `0.9998` | `94.05% ± 1.50%` | `-9.40e-2` | `0.1263` | 5.5619 / 5.5517 | 64.18 |
| `S2b_RESET_A_MOM_ONLY` | `477.1 ± 55.4` | **0** | `0.9996` | `0.9996` | `0.9996` | `94.17% ± 1.36%` | `-9.51e-2` | `0.1278` | 5.5619 / 5.5518 | 64.22 |
| `S2d_RESET_AB_MOM_ONLY` | `367.4 ± 42.4` | **0** | `0.0000` | `1.0000` | `1.0000` | `79.85% ± 1.78%` | `-4.61e-2` | `0.0745` | 5.5628 / 5.5530 | 57.19 |
| **`S3c_PROJ_M_AB_EUCLID`** | **`231.8 ± 29.4`** | **0** | **`0.1881 ± 0.0652`** | **`0.1886 ± 0.0650`** | `0.1890 ± 0.0654` | **`43.61% ± 3.92%`** | **`+4.70e-3`** | **`0.0299`** | 5.5619 / 5.5519 | **54.73** |
| `S3d_PROJ_M_AB_PRECOND` | `346.3 ± 40.6` | **0** | `0.0764 ± 0.0178` | `0.6336 ± 0.0274` | `0.5222 ± 0.0235` | `77.74% ± 3.20%` | `-1.95e-2` | `0.0380` | 5.5619 / 5.5518 | 68.46 |
| `S3e_JOINT_AB_PRECOND` | `349.2 ± 39.9` | **0** | `0.0000 ± 0.0000` | `1.0000 ± 0.0000` | `0.8652 ± 0.0274` | `78.29% ± 3.23%` | `-1.97e-2` | `0.0379` | 5.5619 / 5.5518 | 67.40 |
| **`S3f_JOINT_AB_PRECOND_WD`** | `349.0 ± 39.8` | **0** | **`0.0000 ± 0.0000`** | **`0.0000 ± 0.0000`** | `0.3435 ± 0.0585` | `78.28% ± 3.18%` | `-1.96e-2` | `0.0379` | 5.5619 / 5.5518 | 67.82 |

**关键几何洞见（为何 `S3f` 理论零违约而 `S3c` 随机反弹更低）**：
1. **`S3c` 并非理论保证**：在真实存储的 FP32 `exp_avg` 回读检查中，即使 $g_{t+1}=0$，`S3c` 仍有 **`18.81%`**（最差单种子 `33.51%`）违背实际 AdamW 预条件更新方向，因为它忽略了逐坐标缩放 $D_X$。
2. **`S3f` 严格兑现一阶理论**：含解耦 WD 与动量 FP32 舍入保护的 `S3f` 在全部 10 种子上均实现 **`0.0000%`（最大值 `0.0000`）** 零梯度一阶违约。但它将更新精确贴在超平面边界 `0` 处，没有留下应对 (a) 二阶双线性项 $\langle \Delta B_0 \Delta A_0, H_s\rangle$（`34.35%` 负）与 (b) 持续冲突新梯度 $g_{t+1}$ 的缓冲，因此真实随机反弹率仍为 **`78.28%`**（虽较 `S1` 降 `-15.8 pp`，且 M5 修正幅度缩小 **`3.3×`**：`0.1263 → 0.0379`）。
3. **`S3c` 的经验优势机制**：欧氏投影均匀减去 $\lambda G$，随后被 AdamW 乘以 $D_X$ 时对小二阶矩坐标产生**正向过投影**，在 81.2% 的步次把预期动量推入可行域正内部（`mean_next_c = +4.70e-3`），意外吸收了部分新梯度冲突，使真实反弹率降至 **`43.61%`**（**仍有 `43.61%` 未解决反弹！**）、M5 修正幅度缩小 **`4.2×`**（`0.0299`），且总耗时最快（`54.73 ms/step`）。**因此本报告严格将 `S3c` 标记为“高效经验策略”，不标记为“理论保证”。**
4. **全局约束与锚点指标**：全部 10 种子合计 **`25,970 / 25,970`（`100.0000%`）** 激活步通过 FP32 回读校验，**`0` 次 `FAIL_POSTCAST`、`0` 次回滚**；最差单步 `c_actual_norm = +1.719e-7`，最差累计历史漂移 `+1.719e-7`；全部参数与优化器状态 100% 有限且 `exp_avg_sq >= 0`；重建 `AdamW` 后历史锚点最大宽度 `32 <= 2r`，与稠密参考最大相对误差 **`3.355e-16`**。

## 4. 任务 D：`BaseException` 级自包含事务安全（9/9 PASS）

实现独立自包含类 `M5TransactionalStepManager`，内部持有 `state`、`healthy`、`corrupted_module_ids` 与 `last_error`，统一入口 `execute_step()` 开头强制检查 `if not self.healthy or self.state == "FATAL_CORRUPTED": raise FatalTransactionError(...)`，**绝不依赖任何测试脚本外围 wrapper 手动设置 fatal 标志**。完整清单见 `output/base_exception_fault_injection_manifest.csv`：

| 场景 | 注入异常 | 抛出异常 | 故障后事务状态 | `healthy` | 24 模块恢复数 | `corrupted_module_ids` | Sched / Scaler 恢复 | 梯度清理 | Step N+1 行为 | 判定 |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :--- | :---: |
| `TX1` | FP64 求解 `RuntimeError` | `NONE` | `PARTIAL_COMMIT_CLEAN_ROLLBACK` | True | 1 | `NONE` | False / False* | True | 正常成功 | **PASS** |
| `TX2` | FP32 写入后 `RuntimeError` | `NONE` | `PARTIAL_COMMIT_CLEAN_ROLLBACK` | True | 1 | `NONE` | False / False* | True | 正常成功 | **PASS** |
| `TX3` | AdamW 毒化 `999.0` + `RuntimeError` | `NONE` | `PARTIAL_COMMIT_CLEAN_ROLLBACK` | True | 1 | `NONE` | False / False* | True | 正常成功 | **PASS** |
| `TX4` | 中途 **`KeyboardInterrupt`** | **`KeyboardInterrupt`** | `CLEAN_STEP_ROLLBACK` | True | **24** | `NONE` | **True / True** | True | 正常成功 | **PASS** |
| `TX5` | 中途 **`SystemExit(137)`** | **`SystemExit`** | `CLEAN_STEP_ROLLBACK` | True | **24** | `NONE` | **True / True** | True | 正常成功 | **PASS** |
| `TX6` | 多模块中途 `RuntimeError` | `NONE` | `CLEAN_STEP_ROLLBACK` | True | **24** | `NONE` | **True / True** | True | 正常成功 | **PASS** |
| `TX7` | 单模块回滚 `RuntimeError` | **`FatalTransactionError`** | **`FATAL_CORRUPTED`** | **False** | 0 | `layers.1.mlp.up_proj` | True / False† | True | **管理器拒绝** | **PASS** |
| `TX8` | 多模块部分回滚失败（2 个） | **`FatalTransactionError`** | **`FATAL_CORRUPTED`** | **False** | **22** | `layers.1.self_attn.q_proj; layers.2.mlp.up_proj` | **True / True** | True | **管理器拒绝** | **PASS** |
| `TX9` | **回滚期间** `KeyboardInterrupt` | **`KeyboardInterrupt`** | **`FATAL_CORRUPTED`** | **False** | **23** | `layers.1.self_attn.v_proj` | **True / True** | True | **管理器拒绝** | **PASS** |

*\*`TX1–TX3` 为单模块选择性回滚，其余 23 模块正常提交，故 scheduler 与 scaler 正常推进。*  
*†透明记录：`TX7` 故障发生在 `scaler.update()` 之后、`scheduler.step()` 之前，管理器立即锁存 `FATAL_CORRUPTED` 并拒绝后续训练；在生产集成设计评审中，建议将 `scaler.update()` 顺延至 M5 循环结束后（与 `scheduler.step()` 同位）。*

## 5. `Qwen2.5-1.5B` 解析内存与计算成本估算（56 中间层模块 / 5 历史锚点）

- **FP64 因子化历史锚点（宽 `2r=32`）**：**`441.88 MB`**（对比稠密 M5 **`16,170.00 MB`**，节省 `36.6×`）
- **单步 FP32 事务快照**：仅中间层 56 模块 **`66.28 MB`**；含非中间层全 112 模块（支持 `TX4–TX6` 全步原子回滚）**`132.56 MB`**
- **单步因子化计算开销（全 56 模块）**：裕度上界 `1,868.55 MFLOPs/iter`（$\gamma=1.5$ 仅 1 轮）；FP32 回读校验 `4,448.06 MFLOPs`；联合 `m_A+m_B` 投影 `3,706.72 MFLOPs`

## 6. 独立验收门禁逐项判定（A–H）

| 门禁 | 验收项 | 独立判定 | 关键量化证据 |
| :---: | :--- | :---: | :--- |
| **A** | FP32 安全裕度的数学和数值可靠性 | **PASS** | 单调不动点 $\gamma=1.5$ 一步收敛（`1.000`），上界覆盖率 `100%`（最大比值 `0.1337`），全部正 $\gamma$ 激活样本 `0` `FAIL_POSTCAST`（对比 `gamma=0` `115/209` 失败）；`5%` 上限拒绝 `10/10` 极端 `cond(B)=1e7`；`cond(B)=1e9` 跨谱非收敛测试真实 fail-closed；`tol_rel` 未放宽。 |
| **B** | 实际 FP32 提交后的约束完整性 | **PASS** | 10 种子 Task C 全部 **`25,970/25,970`（`100%`）** 激活步通过 FP32 回读校验，`0` `FAIL_POSTCAST`，最差单步 `c_actual_norm = +1.719e-7`。 |
| **C** | AdamW 实际更新方向与状态策略的数学一致性 | **PASS** | 精确推导并验证 FP32 实际存储 `exp_avg`；`S3f` 零梯度一阶含 WD 违约率 **`0.0000%`**；如实将 `S3c`（`18.81%` 零梯度违约）降级标记为经验策略；`exp_avg_sq` 严禁线性投影。 |
| **D** | 多种子连续训练中的反弹情况 | **PASS** | 10 种子 × 3 任务 × 20 有效步如实量化未解决反弹（`S1: 94.05%`, `S3f: 78.28%`, `S3c: 43.61%`）；全部反弹均由步后 M5 + FP32 回读门禁拦截，最差累计漂移 `+1.719e-7`，100% 有限。 |
| **E** | 历史锚点持久性 | **PASS** | 每任务重建 `AdamW` 不丢锚点；最大宽度 `32 <= 2r`；与稠密参考最大误差 **`3.355e-16`**。 |
| **F** | `BaseException` 级事务完整性 | **PASS** | 自包含 `M5TransactionalStepManager` **`9/9 PASS`**（含 `KeyboardInterrupt`、`SystemExit`、部分回滚失败、回滚期中断、管理器自身 `FATAL_CORRUPTED` 锁存与 Step N+1 拒绝）。 |
| **G** | 计算成本、内存和修正幅度 | **PASS** | 实测 `ms/step` + `Qwen2.5-1.5B` 内存/FLOPs 表 + 裕度偏移比（真实 PEFT `<= 2.69e-7`）。 |
| **H** | 仓库保护边界 | **PASS** | `main` HEAD 维持 `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`；`train_loop4.py` Blob SHA `9462f2c5aeb8509f52223ebb381a3fecaab4bab5` / SHA-256 `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87` 未变；论文、注册表、Phase 2.3–2.4.3 未变；`GPU runs = 0`。 |

**最终结论**：**`READY_FOR_PRODUCTION_INTEGRATION_DESIGN_REVIEW`**（仍**未获准**生产代码集成或 GPU Pilot；提请设计评审裁定：(1) 默认动量策略选 `S1` 保守基线、`S3f` 一阶理论严格、还是 `S3c` 经验低反弹；(2) 将 `scaler.update()` 置于 M5 循环之后）。

已按要求提交至 `review/phase-2-2-temp` 并切回干净的 `main`，**立即停止**，等待独立审核。
