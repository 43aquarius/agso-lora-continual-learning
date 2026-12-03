# Phase 2.2 勘误与审核修订报告（`PHASE_2_2_CORRECTION_REPORT.md`）

- **审计基准**：`main` 分支 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`；临时评审分支 `review/phase-2-2-temp`（本轮修订前父 Commit `2aa1048fb402f8b5e619a6a97f5bd6f27b31fdee`）

---

## 一、本轮修订内容（共 3 份文档）

1. **修正 FP32 `tiny` / `subnormal` / `underflow` 概念与五类输入处理规范（`PHASE_2_3_PREREGISTRATION.md` 第 3.3 节 A & `PHASE_2_3_PREFREEZE_TESTS.md` 测试 2）**
   - 纠正此前将 `finfo(float32).tiny` 当作下溢边界的表述，明确 `tiny` 为最小正正规数而非最小可表示正数；分别给出精确零、正规非零、非正规数、真正舍入为零及 `NaN`/`Inf`（含平方溢出）五类输入的处理规范，明确丢弃非正规数属于数值可靠性策略（可能丢失 $\|V_{\text{new}}\|_F \in (\sim 1.18\times 10^{-23}, \sim 1.08\times 10^{-19})$），并新增 `Case Z6`–`Z9`（含 CPU vs CUDA 差异对比）。
2. **严格区分 SVD 后向稳定性、数值秩判据与实际投影残差（`PHASE_2_3_PREREGISTRATION.md` 第 3.3 节 C）**
   - 剥离 LAPACK `xGESVD` 后向稳定性、PyTorch `matrix_rank` 默认 tolerance 与实际投影残差的混淆表述，保留 $\Delta k_{\text{add}}(10^{-6})$ 为 `provisional`，补充 $\theta \in \{0.01^\circ, 0.1^\circ, 1^\circ, 10^\circ, 90^\circ\}$ 对应的 $\sin(\theta)$ 检出/漏报分析。
3. **完善 $\Delta k_{\text{add}}$ 合成敏感性测试的统计设计（`PHASE_2_3_PREFREEZE_TESTS.md` 测试 4 Part B & `PHASE_2_3_PREREGISTRATION.md` 统一网格）**
   - 统一两份文档的 $\delta$ 网格 $\{10^{-7}, 10^{-6}\text{ (provisional)}, 10^{-5}, 10^{-4}, 10^{-3}\}$；补充 $N_{\text{rep}}=50$ 重复次数、确定性种子规则、FP64 QR 高精度正交与已知夹角构造、确定性算法残差与随机扰动残差分离、FPR/FNR 公式与 Wilson Score 95% 置信区间。
4. **细化回归测试执行环境与简并子空间说明（`PHASE_2_3_PREFREEZE_TESTS.md` 测试 1）**
   - 分别说明 CPU 单线程、GPU 同设备与 GPU 跨设备的数值一致性边界，补充 SVD 简并奇异值边界间隙记录要求，保持 `step` 精确相等与所有未校准容差标记 `provisional`。

---

## 二、预算、保护范围与未验证不确定性确认

- **正式预算无变化**：仍为 **36 runs / `373.3 min (~6.22 h)`**（独立测试预算 `<2m CPU + ~2.5m GPU 冒烟`）。
- **未修改范围**：未修改 `train_loop4.py` 等任何源码、`main` 分支、论文正文、历史实验结果或正式实验注册表。
- **未执行状态**：未执行任何 CPU 测试、GPU 冒烟测试或正式 36 runs 实验。
- **仍然存在的不确定性（未验证）**：① T4 上 FP32 大维度（`8960`）真实 FPR/FNR 拐点；② CPU 与 T4 CUDA 对非正规数的实际 FTZ 行为差异；③ T4 同设备下 6 类回归对象的实测浮点残差分布与 `atol/rtol` 最终定标；④ 真实微调中 `lora_A` 正交分量是否实际落入能量掩盖区。
