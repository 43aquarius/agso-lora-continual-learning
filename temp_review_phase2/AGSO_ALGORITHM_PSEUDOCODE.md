# AGSO-LoRA 算法伪代码（严格对齐真实代码实现）

- **审计基准代码**：`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`（Commit `fca67a204eb6`，仓库 `main` 分支 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`，SHA-256 `ad9ab4e57b3af47b`）
- **审计原则**：本文件中的所有伪代码均严格忠实于实际运行的 Python 代码（逐行标注源码行号），**不美化、不补全代码中未实现的逻辑**；对于代码中存在但与论文叙事或理论直觉有偏差的细节，在注释与文末“实现与理论差异清单”中显式标出。

---

## Algorithm 1: AGSO-LoRA 主训练与持续学习循环

对应源码：`train_loop4.py` L400–520（外层任务循环、优化器初始化、前向/正则损失、梯度投影、任务末子空间与锚点更新）。

```text
Algorithm 1: AGSO-LoRA Continual Fine-Tuning (Exact Code Implementation)
────────────────────────────────────────────────────────────────────────────────
Input:
  Base LLM θ_0 with L Transformer layers (Qwen2.5-1.5B: L=28; SmolLM2-1.7B: L=24)
  Single shared LoRA adapter {A_m, B_m}_{m ∈ M} with r=16, α=32 on
    M = {q_proj, v_proj, up_proj, down_proj} across all L layers         [L56–59]
  Sequential task datasets D_0, D_1, ..., D_{T-1} (|D_t| = 400, T = 4)   [L50, L199–270]
  Method ∈ {seq_lora, b_anchor_only, mid_agso_lora, mid_agso_long_anchor}
  Hyperparameters:
    η = 2e-4 (LR), wd = 0.01, E = 2 epochs, B_micro = 4, G_acc = 4       [L53–56, L410]
    τ (cosine conflict threshold, e.g., -0.15 or 0.0)
    λ_B (B-matrix L2 anchor weight, e.g., 0.05)
    E_thresh = 0.95 (SVD energy threshold), k_max = 64 (max basis dim)   [L111–115]

Initialize:
  SubspaceBank ← empty dictionary {module_name: U_hist}                  [L111–115]
  prev_b_snapshots ← empty dictionary {param_name: B_prev}               [L395]
  MidLayers ← {l ∈ [0, L-1] : floor(0.30·L) ≤ l ≤ floor(0.75·L)}         [L173–179]
    // Qwen2.5-1.5B (L=28): layers 8..21 (14/28)
    // SmolLM2-1.7B (L=24): layers 7..18 (12/24)

1:  for t = 0 to T - 1 do
2:      // Note: Optimizer & cosine scheduler are RE-CREATED per task      [L410–415]
3:      // (AdamW 1st/2nd moments reset at every task boundary for all methods)
4:      opt ← AdamW(trainable_params(A, B), lr=η, weight_decay=0.01)     [L410]
5:      sched ← CosineAnnealingLR(opt, total_steps)                      [L411–415]
6:
7:      for epoch = 1 to E do
8:          opt.zero_grad()                                              [L458]
9:          for step, batch in enumerate(DataLoader(D_t, B_micro)) do
10:             L_ce ← CausalLM_CrossEntropyLoss(model(batch))           [L464]
11:             L_total ← L_ce
12:
13:             // [Component 1] All-Layer lora_B L2 Anchoring (t > 0)   [L470–475]
14:             if λ_B > 0 and t > 0 and prev_b_snapshots is non-empty then
15:                 L_B ← 0
16:                 for each (name, B_cur) in all lora_B params (all L layers) do
17:                     // Anchors ONLY to previous task snapshot B^{(t-1)}
18:                     L_B ← L_B + mean((B_cur - prev_b_snapshots[name])^2)
19:                 end for
20:                 L_total ← L_total + λ_B · L_B
21:             end if
22:
23:             (L_total / G_acc).backward()                             [L482]
24:
25:             if (step + 1) mod G_acc == 0 or is_last_batch then       [L484]
26:                 // [Component 2] Mid-Layer lora_A Gated Subspace Projection
27:                 if Method ∈ {mid_agso_lora, mid_agso_long_anchor} and t > 0 then [L488]
28:                     for each (name, A_cur) in lora_A params do       [L489]
29:                         if layer_idx(name) ∈ MidLayers and A_cur.grad ≠ None then [L490–491]
30:                             A_cur.grad ← ProjectGradAGSO(            [L492]
31:                                 A_cur.grad, SubspaceBank[name], τ)
32:                         end if
33:                     end for
34:                     // [DEAD CODE in train_loop4.py L493]:
35:                     // `if method == "mid_agso_salience_topk":` is UNREACHABLE
36:                     // here because outer L488 excludes "mid_agso_salience_topk".
37:                     // (In Loop 2 train_h3_h4.py L486 it WAS reachable & executed in run_006.)
38:                 end if
39:
40:                 ClipGradNorm(trainable_params(A, B), max_norm=1.0)   [L501]
41:                 opt.step()      // Note: AdamW scaling + wd=0.01     [L502]
42:                 sched.step()                                         [L503]
43:                 opt.zero_grad()                                      [L504]
44:             end if
45:         end for
46:     end for
47:
48:     // End-of-Task State Update                                      [L510–515]
49:     if Method uses SubspaceBank then
50:         for each (name, A_cur) in lora_A params with layer_idx(name) ∈ MidLayers do
51:             SubspaceBank.UpdateFromLoraA(name, A_cur)                [L512–514]
52:         end for
53:     end if
54:     if λ_B > 0 then
55:         for each (name, B_cur) in all lora_B params (all L layers) do
56:             prev_b_snapshots[name] ← B_cur.detach().clone()          [L515]
57:         end for
58:     end if
59:
60:     Evaluate model on tasks 0..t and MMLU subset                     [L518–535]
61: end for
────────────────────────────────────────────────────────────────────────────────
```

---

## Algorithm 2: `ProjectGradAGSO` — 逐行逐基向量余弦门控梯度投影

对应源码：`train_loop4.py` L146–170（`SubspaceBank.project_grad_agso`）。

```text
Algorithm 2: ProjectGradAGSO(G, U_hist, τ)
────────────────────────────────────────────────────────────────────────────────
Input:
  G ∈ R^{r × d_in}          // Accumulated gradient ∂L/∂A for one mid-layer lora_A
  U_hist ∈ R^{d_in × k}     // Orthonormal historical row-space basis (U_hist^T U_hist = I_k)
  τ ∈ R                     // Conflict cosine threshold (e.g., -0.15 or 0.0)

Output:
  G_proj ∈ R^{r × d_in}     // Projected gradient cast back to G's original dtype

1:  if U_hist is None or k == 0 then
2:      return G                                                         [L152–153]
3:  end if
4:  orig_dtype ← G.dtype                                                 [L155]
5:  g ← float32(G)                                                       [L156]
6:  u ← float32(U_hist).to(g.device)                                     [L157]
7:
8:  // 1. Projection coefficients onto each orthonormal basis vector u_j
9:  coeffs ← g @ u                         // shape: [r, k]              [L163]
10:
11: // 2. Row-wise L2 norms of gradient G (clamped for numerical safety)
12: row_norms ← max(‖g‖_{2, dim=1}, 1e-8)  // shape: [r, 1]              [L164]
13:
14: // 3. Cosine similarity between descent direction (-g_i) and basis u_j
15: //    Note: because ‖u_j‖_2 = 1, cos(-g_i, u_j) = -(g_i · u_j) / ‖g_i‖_2
16: update_cos ← -coeffs / row_norms       // shape: [r, k]              [L165]
17:
18: // 4. Binary conflict gate (fires when descent direction opposes u_j beyond τ)
19: //    CRITICAL SIGN CHECK:
20: //      - τ → +∞ (or τ > 1): mask ≡ 1 everywhere  ⇒ strict orthogonal projection
21: //      - τ → -∞ (or τ < -1): mask ≡ 0 everywhere ⇒ NO projection (identity)
22: //      - (paper Table 1 erroneously wrote τ = -∞ for strict projection!)
23: conflict_mask ← 1[update_cos < τ]      // shape: [r, k], float32     [L166]
24:
25: // 5. Remove ONLY the gated conflict components along U_hist
26: proj_conflict ← (coeffs ⊙ conflict_mask) @ u^T  // shape: [r, d_in]  [L168–169]
27: G_proj ← cast(g - proj_conflict, orig_dtype)                         [L170]
28: return G_proj
────────────────────────────────────────────────────────────────────────────────
```

---

## Algorithm 3: `SubspaceBank.UpdateFromLoraA` — 历史权重行空间增量 SVD 更新

对应源码：`train_loop4.py` L119–129（`SubspaceBank.update_from_lora_a`）。

```text
Algorithm 3: SubspaceBank.UpdateFromLoraA(name, A_t)
────────────────────────────────────────────────────────────────────────────────
Input:
  name                      // Module identifier
  A_t ∈ R^{r × d_in}        // LoRA-A weight matrix after finishing task t
  E_thresh = 0.95           // Cumulative squared singular value energy ratio
  k_max = 64                // Hard cap on stored basis dimension

1:  // Extracts WEIGHT row-space (A_t^T), NOT activation covariance or sample gradients
2:  // Note: new_vecs is NOT column-normalized prior to concatenation
3:  new_vecs ← float32(A_t.detach()).T     // shape: [d_in, r]           [L120]
4:  if name ∈ SubspaceBank then
5:      M ← concat([SubspaceBank[name], new_vecs], dim=1)  // [d_in, k+r][L121–122]
6:  else
7:      M ← new_vecs                                       // [d_in, r]  [L123–124]
8:  end if
9:
10: U, S, V^T ← ThinSVD(M)                 // U ∈ R^{d_in × min(d_in, k+r)} [L125]
11: energy ← cumsum(S^2) / (sum(S^2) + 1e-12)                            [L126]
12: k_keep ← min(k_max, index_of_first(energy ≥ E_thresh) + 1)           [L127–128]
13: SubspaceBank[name] ← U[:, :k_keep].detach()                          [L129]
────────────────────────────────────────────────────────────────────────────────
```

---

## 关键跨脚本差异与实现偏差清单

| 维度 | `train_loop4.py` 真实实现 | 跨脚本差异 / 理论与论文偏差 |
|---|---|---|
| **历史子空间来源** | 存的是权重矩阵行空间 $A_t^\top$（L120），未对 `new_vecs` 做归一化即与单位正交基 `U_hist` 拼接后做 SVD（L122–125） | 若 $\|A_t\|_F$ 远小于 1，新任务在奇异值能量占比中权重偏小；与 InfLoRA（输入激活子空间）及 GPM/OGD（梯度子空间）本质不同 |
| **投影后的优化器更新** | 先投影梯度（L492），再做全局 `clip_grad_norm_(1.0)`（L501），再执行 `AdamW(wd=0.01)`（L502） | AdamW 的逐坐标二阶矩自适应缩放 $\hat{v}_t^{-1/2}$ 与解耦权重衰减 `wd=0.01` 会破坏实际权重增量 $\Delta A_t$ 对 $U_{\text{hist}}$ 的严格正交性 |
| **$\tau$ 符号与极值语义** | `conflict_mask = (update_cos < tau)`（L166） | 严格正交投影对应 $\tau > 1$（或 $+\infty$），无投影对应 $\tau < -1$（或 $-\infty$）；论文 `paper/agso_lora_paper.tex` Table 1 将 `run_003`（严格正交）误标为 $\tau = -\infty$ |
| **$B$ 矩阵锚定范围** | 覆盖**全部层**的 `lora_B`（L470–475），且仅锚定上一任务快照 $B^{(t-1)}$（L515 覆写），不累积 $B^{(0)}, \dots, B^{(t-2)}$ | 与 $A$ 仅在中层投影不同，$B$ 锚定是全层作用域；且在单种子消融 `run_013` 中贡献了 83.2% 的 OP 增益 |
| **死代码差异** | `train_loop4.py` L493 `mid_agso_salience_topk` 分支不可达；L467 `o_lora` 分支在 Loop 4 未调用 | Loop 2 `train_h3_h4.py` L486 中 `"mid_agso_salience_topk"` 在外层条件元组内，故 `run_006` 真实执行了该分支（已由 `kernel_v3.log` 核验） |
