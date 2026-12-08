# Phase 2.5.5 历史报告勘误说明（Erratum）

> **只读保护声明**：本文件为独立新增勘误文件，位于 `temp_review_phase2/phase255_r1/PHASE_2_5_5_ERRATUM.md`。原始 `temp_review_phase2/phase255/` 目录下全部 60 个归档文件（含 `PHASE_2_5_5_FINAL_REPORT.md` 与 `44/44 OK` 的原始 Kaggle 输出）**保持 100% 原样未修改**，且 Phase 2.5.5 原始总体判定 `FAIL_REAL_MODEL_COMPATIBILITY` **维持不变**。

## 1. 勘误总览

经对照 Phase 2.5.3-R1 原始未改动源码 `temp_review_phase2/phase253_r1/cpu_prototype/m5_math.py`（SHA-256 `41252e8806c932f8886984381b8e1a095ded78f10d94937449f75c5b36d58e78`）与 `tx_manager.py`（SHA-256 见 `evidence/source_integrity.json`），发现历史归档报告 `temp_review_phase2/phase255/PHASE_2_5_5_FINAL_REPORT.md` 存在 **3 处参数与统计表述错误**（注：仅涉及报告文字与 P5 汇总计分逻辑，**未影响** Kaggle 运行时实际执行的 `cpu_prototype` 数学参数）。

| 编号 | 历史报告位置 | 历史错误表述 | 源码真实事实（以 `phase253_r1/cpu_prototype/` 为准） |
| :--- | :--- | :--- | :--- |
| **E-1** | `PHASE_2_5_5_FINAL_REPORT.md` 第 48 行 | `DEFAULT_MARGIN_GAMMA = 0.05` | 实际为 **`DEFAULT_MARGIN_GAMMA = 1.5`**（`m5_math.py` L28），`DEFAULT_MAX_MARGIN_ITERS = 8`（L29），`DEFAULT_MAX_MARGIN_SHIFT_RATIO = 0.05`（L30）。报告将 `DEFAULT_MARGIN_GAMMA` 与 `DEFAULT_MAX_MARGIN_SHIFT_RATIO` 的数值混淆。 |
| **E-2** | `PHASE_2_5_5_FINAL_REPORT.md` 第 48 行、第 99 行 | 触发条件为违反安全边距 $-\gamma \|h\|$（即 `-0.05 * ||h||`） | **错误**。`-0.05 * ||h||` **不是** M5 激活阈值。`m5_math.py` 中 `postcheck_diag()`（L376–426）的真实约束违反判据为归一化内积 $c_{\text{norm}} = \frac{\langle \Delta W, H_s \rangle}{\|\Delta W\|_F \|H_s\|_F} < -\text{tol}_{\text{rel}}$（其中 $\text{tol}_{\text{rel}} \in [10^{-12}, 10^{-9}]$）。`margin_gamma = 1.5` 是在**确认约束违反后**、求解器内部用于构造 FP32 舍入安全内边距的放大系数，而非求解前的激活阈值；`max_margin_shift_ratio = 0.05` 是安全内边距引入的额外偏移占候选更新范数的上限。 |
| **E-3** | `PHASE_2_5_5_FINAL_REPORT.md` 第 41 行及 `test_execution_manifest.csv` P5 行 | P5 `passed_subtests = 0 / 9` | Phase 2.5.5 实际执行并记录了 **8/9 个显存里程碑**（`01..07` 与 `09`，仅缺随 P4 跳过的 `08_checkpoint_save_peak`），其中 `01..07` 成功记录、`09_post_cleanup` 因残留显存超 `8.0 MiB` 失败。原脚本 `len(mem_rows) if p5_ok else 0` 因整体 P5 失败而将所有子测试通过数强行归零。 |

## 2. M5 实际默认参数（`m5_math.py` L28–30）

```python
DEFAULT_MARGIN_GAMMA = 1.5
DEFAULT_MAX_MARGIN_ITERS = 8
DEFAULT_MAX_MARGIN_SHIFT_RATIO = 0.05
```

三者各自精确数学含义：

1. **`DEFAULT_MARGIN_GAMMA = 1.5`**：单调不动点认证循环（`factored_m5_solve_certified()` L580–615）中的安全边距放大因子。在求得零边距 FP64 解 $A_{\text{zero}}$ 后，令初始内边距为
   $$\mu_s = \gamma \cdot \bigl(b_s(A_{\text{zero}}) + g_s\bigr)$$
   其中 $b_s$ 为 IEEE-754 binary32 就近偶舍入的严格上界（`factored_fp32_cast_bound_from_G()` L317–319），$g_s = 64 \varepsilon_{64} \sqrt{d_{\text{out}} d_{\text{in}}} (\|W_{\text{old}}\|_F + \|W_{\text{new}}\|_F) \|H_s\|_F$ 为 FP64 评估保护项。
2. **`DEFAULT_MAX_MARGIN_ITERS = 8`**：上述内边距不动点认证迭代的最大次数（`for it in range(1, max_margin_iters + 1)`，L588）。若 8 轮内未满足 $c_k[i] \ge b_k[i] + g_k[i]$，返回 `FAIL_INFEASIBLE`（分支 `MARGIN_FIXPOINT_NONCONVERGENT`）。
3. **`DEFAULT_MAX_MARGIN_SHIFT_RATIO = 0.05`**：内边距解 $A_k$ 相对于零边距解 $A_{\text{zero}}$ 的额外权重偏移比例上限（L596–600）：
   $$\text{margin\_shift\_ratio} = \frac{\|B_{\text{new}}(A_k - A_{\text{zero}})\|_F}{\max(\|\Delta W_{\text{cand}}\|_F, 10^{-300})} \le 0.05$$
   若超出 `0.05`，返回 `FAIL_INFEASIBLE`（分支 `MARGIN_EXCESS_PERTURBATION`）。

## 3. M5 激活与提交的 6 步真实判定链路

历史报告仅用全局汇总 `tot_act` 与后检值 `c_act_norm_min` 容易混淆“求解前已可行”与“求解后修正通过”。按 `m5_math.py` 与 `tx_manager.py` 实际代码，必须严格区分以下 6 个独立环节：

1. **候选更新是否违反历史 Anchor 约束（Precheck，`m5_math.py` L492–523）**
   - 对每个历史 Anchor $H_s$ 计算精确分解内积 $c_{\text{before}, s} = \langle \Delta W_{\text{cand}}, H_s \rangle$ 及归一化值 $c_{\text{before\_norm}, s} = c_{\text{before}, s} / (\|\Delta W_{\text{cand}}\|_F \|H_s\|_F)$。
   - 调用 `postcheck_diag()` 计算动态相对容差：
     $$\text{tol}_{\text{rel}} = \min\!\Bigl(10^{-9},\; \max\!\bigl(10^{-12},\; 64 \cdot \varepsilon_{64} \cdot \sqrt{d_{\text{out}} d_{\text{in}}} \cdot \kappa_{\text{cancel}}\bigr)\Bigr)$$
     其中 $\kappa_{\text{cancel}} = \max\!\bigl(1.0, (\|W_{\text{old}}\|_F + \|W_{\text{new}}\|_F) / \|\Delta W_{\text{cand}}\|_F\bigr)$。
   - 若所有 Anchor 均满足 $c_{\text{before\_norm}, s} \ge -\text{tol}_{\text{rel}}$，直接返回 `PASS_FEASIBLE`、`activated=False`、分支 `PRECHECK_ALREADY_FEASIBLE`（**不进入 QP 求解**）。
   - 若任一 Anchor 满足 $c_{\text{before\_norm}, s} < -\text{tol}_{\text{rel}}$，则进入第 2 步。
   - *注*：若 $\kappa_{\text{cancel}} \cdot \varepsilon_{64} > 10^{-6}$，返回 `FAIL_NUMERICAL`（`PRECHECK_CATASTROPHIC_CANCELLATION`）。

2. **FP64 零边距对偶 QP 求解是否成功（`m5_math.py` L525–573）**
   - 对 $B_{\text{new}}$ 做 reduced SVD，筛选 `s_b > rank_rtol * s_max`（`rank_rtol = 1e-12`）；若 `eff_rank == 0` 返回 `FAIL_RANK`（`SVD_RANK_ZERO`）。
   - 验证违约 Anchor 在 $B_{\text{new}}$ 列空间上的投影范数 $z_s = \|U_r^T H_s\|_F > 10^{-12} \|H_s\|_F$；否则返回 `FAIL_INFEASIBLE`（`ZERO_PROJECTION_UNREPRESENTABLE`）。
   - 调用 `solve_dual_qp_kkt_strict(K_hat, b_hat)` 严格检验 KKT 条件，求得零边距解 $A_{\text{zero}}$。

3. **FP32 安全内边距不动点认证是否通过（`m5_math.py` L580–639）**
   - 以 `margin_gamma = 1.5` 迭代最多 `max_margin_iters = 8` 轮，每轮求解带边距对偶 QP，检查 `margin_shift_ratio <= 0.05`，并验证所有活跃 Anchor 满足 $c_k[i] \ge b_k[i] + g_k[i]$（`fp_certified=True`）。
   - 认证通过后在 FP64 上再次执行 `postcheck_diag()`；通过才返回 `status="PASS_FEASIBLE"`、`activated=True`、分支 `M5_CORRECTED_PASS`。

4. **FP32 写回是否成功（`tx_manager.py` L1030–1041）**
   - 仅当 `res["activated"] == True` 时，将 `A_final`（FP64）转为目标设备 `torch.float32`，检查 `all(isfinite(A_cast))`，并通过 `m["A"].copy_(A_cast)` 原地写回。

5. **FP32 回读后的权威约束验证是否通过（`tx_manager.py` L1043–1093）**
   - 无论 `activated` 为 `True` 还是 `False`，均从目标设备重新读取实际存储的 `(B_act, A_act)`，转 FP64 重新计算 `c_act` 与 `norm_dW_act`，并再次调用 `postcheck_diag()`。
   - 若回读未通过，单模块原子回滚并记 `commit_status="FAIL_POSTCAST"`（或 `FAIL_NUMERICAL`）、`action="ROLLED_BACK"`。

6. **最终 `activated=True` 且提交（`tx_manager.py` L1103–1111）**
   - 仅当第 1–5 步全部通过时，`module_records` 中该模块记录 `fp64_status="FP64_SOLVER_PASS"`、`commit_status="FP32_COMMIT_PASS"`、`action="COMMITTED"`、`activated=True`、`branch="M5_CORRECTED_PASS"`。

## 4. 对 Phase 2.5.5 历史结果解释的影响

- Phase 2.5.5 实际运行时加载的仍是未修改的 `phase253_r1/cpu_prototype/`（7/7 SHA-256 校验通过），因此**当时 Kaggle 真实运行参数确为 `margin_gamma=1.5`、`max_margin_iters=8`、`max_margin_shift_ratio=0.05`**，而非报告误写的 `0.05`。
- 两模型在 Phase 2.5.5 自然测试中测得 `c_act_norm_min` 为 `0.5728–0.7054`（Qwen2.5）与 `0.4786–0.6591`（SmolLM2），说明全部被测模块在求解前均已严格为正（远高于 $-\text{tol}_{\text{rel}} \approx -10^{-11}$），走了 `PRECHECK_ALREADY_FEASIBLE` 分支，因而 `tot_act = 0`。这**仅说明**该自然 2 步合成输入未形成负向历史冲突，**不能**推断 M5 核心算法失效。
- Phase 2.5.5-R1 通过逐模块导出 `module_records` 全字段诊断、运行时打印并保存 `m5_default_params_audit.json`、保留自然对照 **P3-A**、新增受控对抗测试 **P3-B**（`CONTROLLED_ADVERSARIAL_TEST`）以及修正 P5 里程碑计分逻辑，对上述问题完成定向补测与纠正。
