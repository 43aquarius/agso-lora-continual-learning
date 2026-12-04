# Phase 2.3.9 Task 8：M1–M5 实验准入判定（`M1_M5_READINESS_DECISION.md`）

## 最终准入裁决：**`APPROVE_M1_M5`**（待 ChatGPT 独立审核批准后执行，本阶段不启动训练）

---

## 1. 明确声明 M3 / M4 实际保护的对象
- 采用 **M5 Post-AdamW 有效权重后验 Dual QP 修正**（`F-Post` / `G-Post`）后，M3 与 M4 保护的是 **AdamW 联合更新后的真实有效权重总变化 $\Delta W_{\text{total}} = B_{\text{new}} A_{\text{new}} - B_{\text{prev}} A_{\text{prev}}$**，使其在每一步后对所有历史有效权重锚点 $H_s = B_s \Delta A_s$ 的可表示部分严格满足 $\langle \Delta W_{\text{total}}, H_s \rangle_F \ge 0$。
- **诚实限制声明**：(1) AdamW 自身逐坐标预处理导致端到端训练轨迹仍非 $GL(r)$ 不变；(2) $H_s$ 在当前 $\operatorname{col}(B_t)$ 外的不可表示残差 $H_{s,\text{unrep}}$ 由 $B$-anchor（$\lambda_B = 0.05$）而非 $A$ 修正保护。

---

## 2. 十项准入条件逐条核验（`10/10` 满足）

| # | 准入条件 | 状态 | 实测证据 |
|---:|---|---|---|
| 1 | S3 完整 KKT 验证通过 | **PASS** | Task 1：命名 `15/15` + 随机 `200/200` 全通过（`max_p=1.39e-16`, `max_c=1.93e-17`） |
| 2 | 零输出误差度量修正 | **PASS** | Task 2：三重误差 `e_abs / e_input / e_output` + 零输出标志实测 `9/9` PASS |
| 3 | 多历史顺序无关性成立 | **PASS** | Task 2：$m=3$（6 排列）与 $m=4$（24 排列）全通过（`e_input <= 3.01e-15`） |
| 4 | $GL(r)$ 协变性通过 | **PASS** | Task 2：非零与零输出 `cond=1..100` 全部通过（`eff_W <= 2.45e-13`） |
| 5 | 历史有效权重跨任务坐标映射正确 | **PASS** | Task 3：免物化映射 $Q_s=(B_t^\top B_s)\Delta A_s$ 在 8 类 $B$ 漂移下 `8/8` PASS（`<= 2.04e-13`） |
| 6 | 秩亏与近秩亏有安全处理 | **PASS** | Task 5：`QR_rank_checked`（回退 `SVD_rel_pinv`）在真实反传秩亏与 12 数量级 $S=cI$ 下 `32/32` PASS |
| 7 | G 数值守卫具有合理依据 | **PASS** | Task 6：`1e-4` 严格隔离全部数值噪声底（`<= 7.62e-5`，`FP=0`）与真实信号（`>= 1e-3`） |
| 8 | AdamW 实际更新行为已经明确 | **PASS** | Task 4：证实前向梯度投影 M2–M4 均被 AdamW 绕过，**M5 后验修正 `4/4` 零违反（`min_c >= -6.7e-17`）** |
| 9 | 训练日志能记录实际有效权重约束违反量 | **PASS** | 免物化公式直接记录每步修正前/后 `min_c = min_s <ΔW_total, H_s>_F`、修正能量占比与激活率 |
| 10 | 五组实验使用相同数据、初始化、预算与顺序 | **PASS** | `Qwen2.5-1.5B-Instruct`, `Finance→ARC→GSM8K→AGNews`, `seed=42`, `λ_B=0.05` |

---

## 3. 待审核批准的 M1–M5 最终执行清单（未执行）
- **M1**：`b_anchor_only`（无 $A$ 约束基线）
- **M2**：`strict_mid_lora`（中层 FP64 SVD 无门控全正交基线）
- **M3**：`F-Post`（免物化跨任务锚点 + Post-AdamW 精确 KKT Dual QP 修正）
- **M4**：`G-Post`（F-Post + FP64 子空间去噪 + `1e-4` 相对守卫）
- **M5**：`C2_geom_soft`（中层 FP64 SVD 无向连续软几何投影基线）
