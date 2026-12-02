# Phase 2.2 勘误与第四轮修订报告 (`PHASE_2_2_CORRECTION_REPORT.md`)

- **审计基准**：`main` 分支 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`；临时评审分支 `review/phase-2-2-temp`（第四轮修订前父 Commit `1555d4b924e956091bf4dd084aa9b5096d3ea2d6`）
- **只读与保护声明**：全部修订仅提交于 `review/phase-2-2-temp` 分支的 `temp_review_phase2/` 目录；`main` 分支、训练源码、论文正文与历史实验数据均未修改，未启动任何 GPU 实验。

---

## 一、第四轮修订核心内容（修订前后差异）

1. **解决 WP2 层范围与惩罚强度混杂（`PHASE_2_3_PREREGISTRATION.md` 第二、五节）**
   - **修订前**：WP2 仅设 `G2-MidB-MidA`（`raw_sum`, $\lambda_B=0.05$），与全层 `All` 相比参数量减半，存在层位置与总惩罚规模混杂；共 35 runs / `362.1 min`。
   - **修订后**：明确拆分为**科学问题 A**（`raw_sum` 实际策略效果，`G2-MidB-Raw`）与**科学问题 B**（惩罚规模匹配下层位置效应，`G2-MidB-Matched` 采用 $\mathcal{L}_{B,\text{matched}}(S)=\frac{L}{|S|}\sum_{n\in S}\|B_n-B_{n,\text{prev}}\|_F^2$，$\lambda_B=0.05 \implies \lambda_B^{\text{eff}}=0.10$），保留原始 `raw_sum` 默认定义不变，并声明不宣称各层运行时梯度强度完全一致。新增 1 次正式运行（`+11.2 min`），正式实验预算更新为 **36 runs / `373.3 min (~6.22 h)`**。
2. **补全冻结前自动化测试与 GPU 冒烟测试（新增 `PHASE_2_3_PREFREEZE_TESTS.md`）**
   - **修订前**：仅列出简略测试名称，缺少默认 AGSO 回归、随机种子、`R_removed`、诊断无干扰与 GPU 冒烟测试的输入/操作/预期/失败条件。
   - **修订后**：新增独立测试规范 `PHASE_2_3_PREFREEZE_TESTS.md`，完整定义上述 5 类核心测试及 WP1/WP2/WP3/strict/B-matched/正交保留率单元测试，并单独核算非正式测试预算（CPU `<2 min` + T4 GPU 冒烟 1 次 `~2.5 min`），不混入正式 36 runs 预算。
3. **明确 `strict` 模式与诊断指标正式定义（`PHASE_2_3_PREREGISTRATION.md` 第三节）**
   - **修订前**：未明确 `selective_mode="strict"` 提前返回导致不记录 `gate_ratio` 的问题，也未给出 $R_{\text{removed}}$ 多层多模块全局能量聚合规则、新方向保留率数学公式及 `train_loop4.py` L333–342 的 GSM8K 格式失败率双口径定义。
   - **修订后**：WP3 正式选用 `selective_mode="agso", tau=float("inf")` 作为严格正交基线（既与 `strict` 在 FP32 等价 $<10^{-6}$，又正常进入 `conflict_ratios` 与 $R_{\text{removed}}$ 统计）；给出 $R_{\text{removed}}$ 全局分子/分母聚合与步骤分位数规则、新方向保留率公式及正交矩阵算例、基于真实正则的 GSM8K 双口径格式失败率与全量 80 条原始生成文本保存要求。

---

## 二、尚未解决的问题清单（留待后续代码实现或 Phase 2.3 实验回答）

1. **源码尚待实现项**：`F0`–`F6`（`a_proj_only`、层范围与 `b_norm_mode` 参数化、`norm_svd`、NumPy/cuDNN 种子设置、全套 F5 诊断采集）目前仅在预注册方案中定义，尚未写入冻结训练脚本。
2. **历史实验未测项**：`run_001`–`run_018` 的 `Peak_VRAM_MB`、$R_{\text{removed}}$、各任务 $A_t$ 范数/奇异值谱、以及 `run_007` 原始生成文本均未在历史日志中留存（已如实标为 `NOT MEASURED` / 降级表述）。
3. **未解科学问题**：`B-anchor` 与 `A-projection` 的同版本 3 种子组件效应拆解、中层定位剥离 $\lambda_B$ 后的净效应、原始 vs 归一化 SVD 的真实新方向保留率差异、以及 `SmolLM2-1.7B` 多种子稳健性，均需待 Phase 2.3 批准执行后方可回答。
4. **数据集划分外推边界**：Phase 2.3 仍共用 `Data_Split_Seed=42`，跨数据划分的泛化性需留待更后期工作。
