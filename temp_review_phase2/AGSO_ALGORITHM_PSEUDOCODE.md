# AGSO-LoRA 算法伪代码（修正版 — 严格对齐真实代码与数学形式化）

- **审计基准代码**：`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`（Commit `fca67a204eb6`，仓库 `main` 分支 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`，SHA-256 `ad9ab4e57b3af47b`）
- **一致性核验对象**：已与修正版 `AGSO_MATHEMATICAL_FORMULATION.md` 及全部 4 个历史训练脚本（`train_h1_h2.py` L453、`train_h3_h4.py` L472、`train_loop3.py` L474、`train_loop4.py` L474）逐行核对。
- **审计原则**：所有伪代码均严格忠实于实际运行的 Python 代码（显式标注求和方式、CPU/GPU 设备转换、梯度投影与裁剪顺序、任务边界优化器重置），不美化、不补全代码中未实现的逻辑。

---

## Algorithm 1: AGSO-LoRA 主训练与持续学习循环

对应源码：`train_loop4.py` L388–525（状态初始化、外层任务循环、优化器重建、前向与全层 $B$-anchor 求和惩罚、中层 $A$ 梯度投影、梯度裁剪、AdamW 更新、任务末 CPU 快照与子空间更新）。

```text
Algorithm 1: AGSO-LoRA Continual Fine-Tuning (Exact Code Implementation)
────────────────────────────────────────────────────────────────────────────────
Input:
  Base LLM θ_0 (float16, frozen, on GPU) with L Transformer layers
    (Qwen2.5-1.5B: L=28; SmolLM2-1.7B: L=24)                             [L365–370]
  Single shared LoRA adapter {A_m, B_m}_{m ∈ M} (float32, requires_grad=True, on GPU)
    r=16, α=32, dropout=0.05, M = {q_proj, v_proj, up_proj, down_proj}   [L56–59, L372–383]
  Sequential task datasets D_0, D_1, ..., D_{T-1} (|D_t| = 400, T = 4)   [L50, L199–270]
  Method ∈ {seq_lora, b_anchor_only, mid_agso_lora, mid_agso_long_anchor}
  Hyperparameters:
    η = 2e-4 (LR), wd = 0.01, E = 2 epochs, B_micro = 4, G_acc = 4       [L53–56, L410]
    τ (cosine conflict threshold, e.g., -0.15 or 0.0)
    λ_B (B-matrix unnormalized L2 sum anchor weight, e.g., 0.05)
    E_thresh = 0.95 (SVD energy threshold), k_max = 64 (max basis dim)   [L111–115]

Initialize:
  SubspaceBank ← empty dictionary {module_name: U_hist (stored on CPU)}  [L111–115, L129]
  prev_b_snapshots ← empty dictionary {param_name: B_prev (on CPU)}      [L388, L515]
  MidLayers ← {l ∈ [0, L-1] : floor(0.30·L) ≤ l ≤ floor(0.75·L)}         [L173–179]
    // Qwen2.5-1.5B (L=28): layers 8..21 (14/28 layers, 56 lora_A modules)
    // SmolLM2-1.7B (L=24): layers 7..18 (12/24 layers, 48 lora_A modules)

1:  for t = 0 to T - 1 do
2:      // Optimizer & cosine scheduler are RE-CREATED at every task boundary [L410–415]
3:      // (AdamW 1st/2nd moment buffers reset at t = 0, 1, ..., T-1 for ALL methods)
4:      opt ← AdamW(trainable_params(A, B), lr=η, weight_decay=0.01)     [L410]
5:      sched ← CosineAnnealingLR(opt, total_steps)                      [L411–415]
6:
7:      for epoch = 1 to E do
8:          opt.zero_grad()                                              [L439]
9:          for step, batch in enumerate(DataLoader(D_t, B_micro)) do
10:             with autocast('cuda', dtype=float16):                    [L462]
11:                 L_ce ← float32(CausalLM_CrossEntropyLoss(model(batch))) [L463–464]
12:             L_total ← L_ce
13:
14:             // [Component 1] All-Layer lora_B Unnormalized L2 Sum Anchoring [L470–475]
15:             // Scope: ALL L layers × 4 target modules (requires_grad & in prev_b_snapshots)
16:             // Device: prev_b_snapshots[name] is copied CPU → GPU per module per micro-batch
17:             if Method ∈ {mid_agso_lora, mid_agso_long_anchor, b_anchor_only}
18:                and t > 0 and prev_b_snapshots is non-empty and λ_B > 0 then
19:                 L_B ← tensor(0.0, device=GPU)                        [L471]
20:                 for each (name, B_cur) in all lora_B params (all L layers) do [L472–473]
21:                     // Unnormalized Frobenius norm squared (torch.sum, NOT mean)
22:                     L_B ← L_B + sum((B_cur - prev_b_snapshots[name].to(GPU))^2) [L474]
23:                 end for
24:                 L_total ← L_total + λ_B · L_B                        [L475]
25:             end if
26:
27:             (L_total / G_acc).backward()                             [L482]
28:             step_acc ← step_acc + 1                                  [L484]
29:
30:             if step_acc mod G_acc == 0 or is_last_batch then         [L486]
31:                 // [Component 2] Mid-Layer lora_A Gated Subspace Projection [L488–492]
32:                 // Executed AFTER backward accumulation and BEFORE gradient clipping
33:                 if Method ∈ {mid_agso_lora, mid_agso_long_anchor} and t > 0 then [L488]
34:                     for each (name, A_cur) in lora_A params do       [L489]
35:                         if layer_idx(name) ∈ MidLayers and A_cur.grad ≠ None then [L490–491]
36:                             A_cur.grad ← ProjectGradAGSO(            [L492]
37:                                 A_cur.grad, SubspaceBank[name], τ)
38:                         end if
39:                     end for
40:                     // [DEAD CODE in train_loop4.py L493]:
41:                     // `if method == "mid_agso_salience_topk":` is UNREACHABLE
42:                     // because outer L488 excludes "mid_agso_salience_topk".
43:                     // (In Loop 2 train_h3_h4.py L486 it WAS reachable & executed in run_006.)
44:                 end if
45:
46:                 // Strict post-projection execution order: Clip → AdamW Step → Sched → ZeroGrad
47:                 ClipGradNorm(trainable_params(A, B), max_norm=1.0)   [L501]
48:                 opt.step()      // AdamW adaptive scaling + wd=0.01  [L502]
49:                 sched.step()                                         [L503]
50:                 opt.zero_grad()                                      [L504]
51:             end if
52:         end for
53:     end for
54:
55:     // End-of-Task State Update (Rolling Snapshot & Subspace Bank on CPU) [L510–515]
56:     if Method ∈ {mid_agso_lora, mid_agso_long_anchor, b_anchor_only} then [L510]
57:         for each (name, p) in trainable params do                    [L511]
58:             if Method ≠ b_anchor_only and "lora_A" in name
59:                and layer_idx(name) ∈ MidLayers then                  [L512]
60:                 SubspaceBank.UpdateFromLoraA(name, p)  // stores U_hist on CPU [L513]
61:             else if "lora_B" in name then                            [L514]
62:                 // Overwrites previous task snapshot; stored in CPU RAM as float32
63:                 prev_b_snapshots[name] ← p.detach().float().cpu().clone() [L515]
64:             end if
65:         end for
66:     end if
67:
68:     Evaluate model on tasks 0..T-1 and MMLU subset                   [L518–535]
69: end for
────────────────────────────────────────────────────────────────────────────────
```

---

## Algorithm 2: `ProjectGradAGSO` — 逐行逐基向量余弦门控梯度投影

对应源码：`train_loop4.py` L146–170（`SubspaceBank.project_grad_agso`）。

```text
Algorithm 2: ProjectGradAGSO(G, U_hist_cpu, τ)
────────────────────────────────────────────────────────────────────────────────
Input:
  G ∈ R^{r × d_in} (on GPU)           // Accumulated gradient ∂L/∂A for one mid-layer lora_A
  U_hist_cpu ∈ R^{d_in × k} (on CPU)  // Orthonormal historical row-space basis (U^T U = I_k)
  τ ∈ R                               // Conflict cosine threshold (e.g., -0.15 or 0.0)

Output:
  G_proj ∈ R^{r × d_in} (on GPU)      // Projected gradient cast back to G's original dtype

1:  if U_hist_cpu is None or k == 0 then
2:      return G                                                         [L153–154]
3:  end if
4:  orig_dtype ← G.dtype                                                 [L155]
5:  g ← float32(G)                                                       [L156]
6:  // Device transfer: copy single module's historical basis CPU → GPU (temporary)
7:  u ← U_hist_cpu.to(device=g.device, dtype=float32)                    [L157]
8:
9:  // 1. Projection coefficients onto each orthonormal basis vector u_j
10: coeffs ← g @ u                         // shape: [r, k]              [L163]
11:
12: // 2. Row-wise L2 norms of gradient G (clamped for numerical safety)
13: row_norms ← max(‖g‖_{2, dim=1}, 1e-8)  // shape: [r, 1]              [L164]
14:
15: // 3. Cosine similarity between descent direction (-g_i) and basis u_j
16: //    Because ‖u_j‖_2 = 1, cos(-g_i, u_j) = -(g_i · u_j) / ‖g_i‖_2
17: update_cos ← -coeffs / row_norms       // shape: [r, k]              [L165]
18:
19: // 4. Binary conflict gate (fires when descent direction opposes u_j beyond τ)
20: //    SIGN CHECK:
21: //      - τ > 1 (or +∞): mask ≡ 1 everywhere  ⇒ strict orthogonal projection
22: //      - τ < -1 (or -∞): mask ≡ 0 everywhere ⇒ NO projection (identity)
23: //      - (paper Table 1 erroneously wrote τ = -∞ for strict projection!)
24: conflict_mask ← 1[update_cos < τ]      // shape: [r, k], float32     [L166]
25:
26: // 5. Remove ONLY the gated conflict components along U_hist
27: proj_conflict ← (coeffs ⊙ conflict_mask) @ u^T  // shape: [r, d_in]  [L168–169]
28: G_proj ← cast(g - proj_conflict, orig_dtype)                         [L170]
29: return G_proj
────────────────────────────────────────────────────────────────────────────────
```

---

## Algorithm 3: `SubspaceBank.UpdateFromLoraA` — 历史权重行空间增量 SVD 更新

对应源码：`train_loop4.py` L119–129（`SubspaceBank.update_from_lora_a`）。

```text
Algorithm 3: SubspaceBank.UpdateFromLoraA(name, A_t)
────────────────────────────────────────────────────────────────────────────────
Input:
  name                          // Module identifier
  A_t ∈ R^{r × d_in} (on GPU)   // LoRA-A weight matrix after finishing task t
  E_thresh = 0.95               // Cumulative squared singular value energy ratio
  k_max = 64                    // Hard cap on stored basis dimension

1:  // Extracts WEIGHT row-space (A_t^T), NOT activation covariance or sample gradients
2:  // new_vecs is NOT column-normalized prior to concatenation
3:  new_vecs ← float32(A_t.detach()).T         // shape: [d_in, r], GPU  [L120]
4:  if name ∈ SubspaceBank then
5:      // Copy old basis CPU → GPU and concatenate horizontally
6:      M ← concat([SubspaceBank[name].to(new_vecs.device), new_vecs], dim=1) [L121–122]
7:  else
8:      M ← new_vecs                                                     [L123–124]
9:  end if
10:
11: U, S, V^T ← ThinSVD(M)                     // on GPU                 [L125]
12: energy ← cumsum(S^2) / (sum(S^2) + 1e-12)                            [L126]
13: k_keep ← min(k_max, u.shape[1], index_of_first(energy ≥ E_thresh) + 1) [L127–128]
14: // Store updated orthonormal basis back in CPU RAM (zero persistent GPU VRAM)
15: SubspaceBank[name] ← U[:, :k_keep].cpu()                             [L129]
────────────────────────────────────────────────────────────────────────────────
```

---

## 关键跨脚本差异与实现核对清单

| 核对维度 | `train_loop4.py` 真实实现 | 与数学形式化 / 论文的一致性说明 |
|---|---|---|
| **$B$-anchor 求和范围与形式** | 对全部 $L$ 层 $\times$ 4 模块的 `lora_B` 计算未归一化 `torch.sum((p - prev_b_snapshots[n].to(device)) ** 2)`（L470–475） | 与修正版 `AGSO_MATHEMATICAL_FORMULATION.md` 第 2 节（$\sum_{l,m}\|B^{(l,m)} - B_{t-1}^{(l,m)}\|_F^2$）完全一致；全部 4 个历史训练脚本均采用 `torch.sum` |
| **快照保存与更新机制** | 任务末 L515 覆写 `prev_b_snapshots[n] = p.detach().float().cpu().clone()`（仅锚定上一任务 $t-1$） | 与数学形式化第 2.2 节一致；未累积更早任务 $0 \dots t-2$ |
| **CPU/GPU 设备转换** | `SubspaceBank.bases`（L129）与 `prev_b_snapshots`（L515）均常驻 CPU RAM；投影（L157）、SVD 更新（L122）与 `b_reg`（L474）按模块临时 `.to(device)` 至 GPU | 与修正版 `AGSO_COMPLEXITY_ANALYSIS.md` 第 3 节完全一致 |
| **投影与裁剪、更新顺序** | 累积梯度 backward（L482）→ 中层 `lora_A` 梯度投影（L492）→ 全局 `clip_grad_norm_(1.0)`（L501）→ `AdamW.step()`（L502）→ `scheduler.step()`（L503）→ `zero_grad()`（L504） | `AdamW` 逐坐标自适应缩放与 `wd=0.01` 使实际权重步长 $\Delta A_t$ 不再严格正交于被门控基；任务边界 L410 重建 `AdamW` 对所有方法一致重置动量 |
| **SVD 未归一化拼接** | `new_vecs = A_t.T` 未做列归一化即与单位基 `U_hist` 拼接（L120–125） | Kaiming 初始化下元素为 $O(1/\sqrt{d_{\text{in}}})$ 但整行向量 L2 范数为 $O(1) \approx 0.577$；训练后新旧基总能量比与新方向保留率列为 Phase 2.3 待实测问题 |
| **$B$-anchor 贡献归因** | 现有 Seed 42 跨版本对比（`run_001/011/013`）中 `b_anchor_only` 占 `83.2% OP` 与 `79.4% CCS` 观测增量 | 与修正版 `AGSO_CLAIM_EVIDENCE_MATRIX.md` 一致：仅属跨版本单种子观测比例，尚未获同版本多种子因果确证 |
| **死代码差异** | `train_loop4.py` L493 `mid_agso_salience_topk` 分支不可达；L467 `o_lora` 在 Loop 4 未调用 | Loop 2 `train_h3_h4.py` L486 可达且 `run_006` 真实执行（已由 `kernel_v3.log` 核验） |
