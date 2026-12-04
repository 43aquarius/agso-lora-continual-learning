# Phase 2.3.9 Task 7：最终候选算法规格与整合比较（`FINAL_ALGORITHM_SPECIFICATION.md`）

## 1. 最终候选算法统一对比表

| 方案 | $GL(r)$ 协变性 | 历史坐标正确性 | 多历史约束 | AdamW 实际约束 $\langle \Delta W_{\text{total}}, H_s \rangle \ge 0$ | 单模块计算成本（T4） |
|---|---|---|---|---|---|
| **D（原 AGSO）** | **否** (`3/7`) | **否**（未重映射） | 无联合求解 | **否** | `0.20 ms`（仅作历史对照） |
| **C2（连续软几何投影）** | 仅 $O(k)$ 不变 | 依赖 $U$ | 子空间增量合并 | 无向投影（不区分方向） | `0.18 ms`（无向基线） |
| **F（梯度投影版 M2）** | **是**（算子协变） | **是**（$Q_s=(B_t^\top B_s)\Delta A_s$） | **S3 Dual QP (KKT 215/215)** | **否**（实测 `1/4` 零违反，被 AdamW 绕过） | `~1.56 ms` |
| **F-Post（M5 后验修正版）** | 修正算子协变 | **是**（免物化 $H_s$ 内积） | **S3 Dual QP (KKT 215/215)** | **是（`4/4` 零违反，`min_c >= -6.7e-17`）** | `~1.6 ms` |
| **G-Post（M5 + FP64 子空间去噪）** | $O(k) \times GL(r)$ 协变 | **是**（$H_{s,\parallel} = B_s (\Delta A_s P)$） | **S3 Dual QP (KKT 215/215)** | **是（`4/4` 零违反，含 `1e-4` 守卫）** | `~4.8 ms` |

---

## 2. 七项核心决策问题明确回答

1. **F 是否仍然值得作为主方法？** **是**——升级为 **F-Post（Post-AdamW 有效权重 Dual QP 修正）** 后，兼具无数据回放、单共享适配器、跨任务正确映射、免物化计算与**真实 AdamW 下 100% 满足历史约束**，简洁且无 SVD 额外假设。
2. **G 是否有独立增量价值？** **合成测试支持其去噪优势，但真实 LLM 增量价值尚未验证**——必须作为 M4（**G-Post**：在 `H_s` 的 $\Delta A_s$ 上叠加 FP64 子空间投影 $\Delta A_s P$ 与 `1e-4` 相对守卫）与 M3（F-Post）直接消融对比。
3. **S3 是否可以成为最终多任务约束求解器？** **是**——Task 1/2 已通过 `15/15` 命名 + `200/200` 随机 KKT 验证（`max_p = 1.39e-16`）以及 $m \le 4$ 全部 $m!$ 排列顺序无关与 $GL(r)$ 协变验证。
4. **是否需要改变 A/B 优化方式？** **无需替换 AdamW 或重置优化器状态**，但必须采用 **M5 Post-AdamW 有效权重后验修正**（在 `optimizer.step()` 后直接对 $A_{\text{new}}$ 施加最小有效权重范数 Dual QP 修正 $\Delta A_{\text{corr}}$），这是在不改动 AdamW 状态下唯一能保证实际 $\langle \Delta W_{\text{total}}, H_s \rangle_F \ge 0$ 的机制（且必须诚实声明：仅修正算子协变并保证实际约束满足，AdamW 端到端轨迹本身仍非 $GL(r)$ 不变）。
5. **是否有必要保留 C2？** **是**，作为 M5 无向软正交基线，验证“有向冲突保护”是否优于“无向软投影”。
6. **D（原 AGSO）是否只保留为历史对照？** **是**。
7. **最终推荐的 M3 / M4 算法定义**：
   - 历史状态：每完成一个任务 $s$，在 CPU 保存中层 56 模块的低秩对 $(B_s, \Delta A_s)$（G 额外保存 FP64 子空间基 $U$）；
   - 求解器：每步 `optimizer.step()` 后执行 `QR_rank_checked`（不足秩回退 `SVD_rel_pinv`）+ `solve_dual_qp_kkt`（完整 KKT 检验，免物化计算 $Q_s = (B_{\text{new}}^\top B_s)\Delta A_s$ 与候选总位移内积 $\langle \Delta W_{\text{cand}}, H_s \rangle_F$），对 $A_{\text{new}}$ 施加 $\Delta A_{\text{corr}}$ 使全部 $\langle \Delta W_{\text{total}}, H_s \rangle_F \ge 0$；
   - M3（F-Post）用原始 $\Delta A_s$，M4（G-Post）用经 `1e-4` 守卫的 $\Delta A_s P$。
