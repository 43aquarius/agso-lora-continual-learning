# Phase 2.3.9 Task 2：零输出误差体系、全排列顺序无关性与 $GL(r)$ 协变性（`ZERO_OUTPUT_NUMERICAL_STABILITY.md`）

> **原始数据**：`output/task2_zero_output_and_perm_gl_audit.csv`（种子 `23902`）。

---

## 1. 三重误差度量与零输出判别
同时报告：绝对误差 $e_{\text{abs}} = \|X - Y\|_F$、输入尺度相对误差 $e_{\text{input}} = \|X - Y\|_F / \max(\|G_{\text{in}}\|_F, \epsilon)$、输出尺度相对误差 $e_{\text{output}} = \|X - Y\|_F / \max(\|G_{\text{ref}}\|_F, \epsilon)$，以及零输出标志 $\mathbb{I}[\|G_{\text{ref}}\|_F \le 10^{-6} \|G_{\text{in}}\|_F]$。

---

## 2. 全部 $m!$ 排列与 $GL(r)$ 协变性实测结果（**`9/9` PASS**）

| 测试类别 | 场景 | 子测试数 | 零输出? | `max_e_abs` | `max_e_input` | `max_e_output` | `max_eff_W_input_rel` | 判定 |
|---|---|---:|---|---:|---:|---:|---:|---|
| 全排列 | `perm_m3_nonzero` | 6 ($3!$) | False | `1.00e-14` | `2.55e-15` | `5.63e-15` | `2.59e-15` | **PASS** |
| 全排列 | `perm_m3_zero_out` | 6 ($3!$) | **True** | `1.02e-14` | **`3.01e-15`** | `4.36e+00`\* | **`3.06e-15`** | **PASS** |
| 全排列 | `perm_m4_nonzero` | 24 ($4!$) | False | `1.09e-14` | `1.47e-15` | `1.41e-14` | `1.46e-15` | **PASS** |
| $GL(r)$ | `gl_nonzero_cond1` | 1 | False | `3.66e-15` | `1.02e-15` | `2.06e-15` | `1.07e-15` | **PASS** |
| $GL(r)$ | `gl_nonzero_cond10` | 1 | False | `7.25e-15` | `2.03e-15` | `4.07e-15` | `2.63e-15` | **PASS** |
| $GL(r)$ | `gl_nonzero_cond100` | 1 | False | `7.89e-14` | `2.21e-14` | `4.44e-14` | `2.83e-14` | **PASS** |
| $GL(r)$ | `gl_zero_out_cond1` | 1 | **True** | `1.87e-15` | **`6.14e-16`** | `9.70e-01`\* | **`6.68e-16`** | **PASS** |
| $GL(r)$ | `gl_zero_out_cond10` | 1 | **True** | `4.49e-15` | **`1.47e-15`** | `2.33e+00`\* | **`1.49e-15`** | **PASS** |
| $GL(r)$ | `gl_zero_out_cond100` | 1 | **True** | `6.12e-13` | **`2.01e-13`** | `3.18e+02`\* | **`2.45e-13`** | **PASS** |

> \*注：在全部 4 个理论零输出场景中，`e_abs <= 6.12e-13`、`e_input <= 2.01e-13`、`eff_W <= 2.45e-13` 均达机器精度，而 `e_output` 仅因分母 `‖G_ref‖ ≈ 1e-15` 虚高至 `0.97 ~ 318`，彻底验证了 Phase 2.3.8 零输出指标缺陷的根因，并证实 S3 Dual QP 在 $m \le 4$ 全排列与 $GL(r)$ 下**严格顺序无关且精确协变**。
