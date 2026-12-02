# AGSO-LoRA 算法伪代码（第三轮修正版 — 100% 对齐 `train_loop4.py` 真实源码）

- **审计基准代码**：`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`（Commit `fca67a204eb6`，仓库 `main` 分支 HEAD `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`，SHA-256 `ad9ab4e57b3af47b`）
- **范围声明**：本文件 **仅描述 `train_loop4.py` 真实已实现的逻辑**（支持的方法：`seq_lora`、`b_anchor_only`、`mid_agso_lora`、`mid_agso_long_anchor`，另含未调用的 `o_lora` 与不可达死代码 `mid_agso_salience_topk`）。所有 Phase 2.3 新增变体（`a_proj_only`、层范围参数化 `All/Shallow/Deep/MidB`、`norm_svd`、NumPy/cuDNN 种子增强及 `R_removed`/VRAM 诊断）均**尚未在源码中实现**，仅作为计划功能列于 `PHASE_2_3_PREREGISTRATION.md`。
- **一致性核验对象**：已与修正版 `AGSO_MATHEMATICAL_FORMULATION.md` 及全部 4 个历史训练脚本逐行核对。

---

## Algorithm 1: AGSO-LoRA 主训练与持续学习循环（`train_loop4.py` 真实实现）

对应源码：`train_loop4.py` L45–70, L365–525。

```text
Algorithm 1: AGSO-LoRA Continual Fine-Tuning (Exact train_loop4.py Implementation)
────────────────────────────────────────────────────────────────────────────────
Input:
  Base LLM θ_0 (float16, frozen, on GPU) with L Transformer layers
    (Qwen2.5-1.5B: L=28; SmolLM2-1.7B: L=24)                             [L365–370]
  Single shared LoRA adapter {A_m, B_m}_{m ∈ M} (float32, requires_grad=True, on GPU)
    r=16, α=32, dropout=0.05, M = {q_proj, v_proj, up_proj, down_proj}   [L60–62, L372–383]
  Sequential task datasets D_0, D_1, ..., D_{T-1} (|D_t| = 400, T = 4)   [L51, L185–270]
    (Note: build_datasets() hardcodes SEED=42; set_seed() seeds Python/PyTorch CPU/CUDA only,
     NumPy is not imported/seeded, cudnn.deterministic/benchmark are NOT set) [L65–69]
  Method ∈ {seq_lora, b_anchor_only, mid_agso_lora, mid_agso_long_anchor}
  Hyperparameters:
    η = 2e-4 (LR), wd = 0.01, E = 2 epochs, B_micro = 4, G_acc = 4       [L55–58, L410]
    τ (cosine conflict threshold, e.g., -0.15 or 0.0)
    λ_B (B-matrix unnormalized L2 sum anchor weight, e.g., 0.05)
    E_thresh = 0.95 (SVD energy threshold), k_max = 64 (max basis dim)   [L112–114, L387]

Initialize:
  SubspaceBank ← empty dictionary {module_name: U_hist (stored on CPU)}  [L115, L129, L387]
  prev_b_snapshots ← empty dictionary {param_name: B_prev (on CPU)}      [L388, L515]
  MidLayers ← {l ∈ [0, L-1] : floor(0.30·L) ≤ l ≤ floor(0.75·L)}         [L173–179]
    // Qwen2.5-1.5B (L=28): layers 8..21 (14/28 layers, 56 lora_A modules)
    // SmolLM2-1.7B (L=24): layers 7..18 (12/24 layers, 48 lora_A modules)

1:  for t = 0 to T - 1 do                                                [L406]
2:      model.train()                                                    [L408]
3:      // Optimizer & warmup-cosine scheduler are RE-CREATED per task   [L410, L435–436]
4:      // (AdamW 1st/2nd moment buffers reset at every task boundary for ALL methods)
5:      opt ← AdamW(trainable_params(A, B), lr=η, weight_decay=0.01)     [L410]
6:      train_data ← copy(D_t)                                           [L412]
7:      if Method == mid_agso_long_anchor and t > 0 then                 [L413–434]
8:          train_data.extend(generate_20_self_anchors(model))           // 160-tok CoT / 16-tok MC
9:          model.train()                                                [L434]
10:     end if
11:     total_steps ← max(1, ceil(len(train_data) / (B_micro · G_acc)) · E) [L435]
12:     warmup_steps ← max(2, floor(total_steps / 10))                   [L436]
13:     sched ← get_cosine_schedule_with_warmup(                         [L436]
14:                 opt, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
15:     // e.g. for |train_data|=400, B_micro=4, G_acc=4, E=2: total_steps=50, warmup_steps=5
16:
17:     opt.zero_grad()    // Called ONCE before epoch loop              [L439]
18:
19:     for epoch = 0 to E - 1 do                                        [L441]
20:         // Deterministic per-epoch in-place shuffle via isolated RNG [L442]
21:         Random(run_seed + t · 100 + epoch).shuffle(train_data)       [L442]
22:         step_acc ← 0                                                 [L443]
23:
24:         // Manual slicing (NOT PyTorch DataLoader)                   [L444–445]
25:         for b_start = 0, B_micro, 2·B_micro, ... < len(train_data) do [L444]
26:             batch ← train_data[b_start : b_start + B_micro]          [L445]
27:             with autocast('cuda', dtype=float16):                    [L462]
28:                 L_ce ← float32(CausalLM_CrossEntropyLoss(model(batch))) [L463–464]
29:             L_total ← L_ce
30:
31:             // [Component 1] All-Layer lora_B Unnormalized L2 Sum Anchoring [L470–475]
32:             // Scope: ALL L layers × 4 target modules (requires_grad & in prev_b_snapshots)
33:             // Device: prev_b_snapshots[name] copied CPU → GPU per module per micro-batch
34:             if Method ∈ {mid_agso_lora, mid_agso_long_anchor, b_anchor_only}
35:                and t > 0 and prev_b_snapshots is non-empty and λ_B > 0 then [L470]
36:                 L_B ← tensor(0.0, device=GPU)                        [L471]
37:                 for each (name, B_cur) in all lora_B params (all L layers) do [L472–473]
38:                     // Unnormalized Frobenius norm squared (torch.sum, NOT mean)
39:                     L_B ← L_B + sum((B_cur - prev_b_snapshots[name].to(GPU))^2) [L474]
40:                 end for
41:                 L_total ← L_total + λ_B · L_B                        [L475]
42:             end if
43:
44:             if isnan(L_total) or isinf(L_total) then                 [L477–480]
45:                 nan_detected ← True; break                           // exits micro-batch loop
46:             end if
47:
48:             // Note: Even if the final accumulation window at epoch end has
49:             // fewer than G_acc micro-batches (e.g. |train_data|=420 → 105 micro-batches,
50:             // last window has 1 micro-batch), loss is still divided by G_acc=4.
51:             (L_total / G_acc).backward()                             [L482]
52:             step_acc ← step_acc + 1                                  [L484]
53:
54:             // Flush on every G_acc micro-batches OR final micro-batch of epoch [L486]
55:             if step_acc mod G_acc == 0 or (b_start + B_micro) ≥ len(train_data) then [L486]
56:                 // [Component 2] Mid-Layer lora_A Gated Subspace Projection [L488–492]
57:                 // Executed AFTER backward accumulation and BEFORE gradient clipping
58:                 if Method ∈ {mid_agso_lora, mid_agso_long_anchor} and t > 0 then [L488]
59:                     for each (name, A_cur) in lora_A params do       [L489]
60:                         if layer_idx(name) ∈ MidLayers and A_cur.grad ≠ None then [L490–491]
61:                             A_cur.grad ← ProjectGradAGSO(            [L492]
62:                                 A_cur.grad, SubspaceBank[name], τ)
63:                         end if
64:                     end for
65:                     // [DEAD CODE in train_loop4.py L493–499]:
66:                     // `if method == "mid_agso_salience_topk":` is UNREACHABLE
67:                     // because outer L488 excludes "mid_agso_salience_topk".
68:                     // (In Loop 2 train_h3_h4.py L486 it WAS reachable & executed in run_006.)
69:                 end if
70:
71:                 // Strict update order: Clip → AdamW Step → Warmup-Cosine Step → ZeroGrad
72:                 ClipGradNorm(trainable_params(A, B), max_norm=1.0)   [L501]
73:                 opt.step()      // AdamW adaptive scaling + wd=0.01  [L502]
74:                 sched.step()    // Updates LR per optimizer step     [L503]
75:                 opt.zero_grad()                                      [L504]
76:             end if
77:         end for
78:     end for
79:
80:     // End-of-Task State Update (Rolling Snapshot & Subspace Bank on CPU) [L510–515]
81:     if Method ∈ {mid_agso_lora, mid_agso_long_anchor, b_anchor_only} then [L510]
82:         for each (name, p) in trainable params do                    [L511]
83:             if Method ≠ b_anchor_only and "lora_A" in name
84:                and layer_idx(name) ∈ MidLayers then                  [L512]
85:                 SubspaceBank.UpdateFromLoraA(name, p)  // stores U_hist on CPU [L513]
86:             else if "lora_B" in name then                            [L514]
87:                 // Overwrites previous task snapshot; stored in CPU RAM as float32
88:                 prev_b_snapshots[name] ← p.detach().float().cpu().clone() [L515]
89:             end if
90:         end for
91:     end if
92:
93:     Evaluate model on tasks 0..T-1 and MMLU subset                   [L518–535]
94: end for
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

## 关键实现细节与计划功能边界清单

| 核对维度 | `train_loop4.py` 真实已实现行为 | 一致性 / 计划功能边界说明 |
|---|---|---|
| **学习率调度器与 Warmup** | `get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(2, total_steps // 10), num_training_steps=total_steps)`（L435–436），`total_steps = max(1, ceil(len(train_data) / (BATCH_SIZE * GRAD_ACCUM)) * EPOCHS)` | 已修正此前误写为 `CosineAnnealingLR` 的错误；每任务重建优化器与调度器，400 样本下为 `total_steps=50, warmup_steps=5` |
| **每 Epoch Shuffle 与微批遍历** | 每 epoch 开头 `random.Random(run_seed + t_idx * 100 + epoch).shuffle(train_data)`（L442），手动切片 `range(0, len(train_data), BATCH_SIZE)`（L444–445） | 未使用 PyTorch `DataLoader`；每 epoch 重置 `step_acc = 0`（L443） |
| **`zero_grad` 与末批梯度累积** | `optimizer.zero_grad()` 在 epoch 外调用一次（L439），并在每次累积满 `GRAD_ACCUM=4` 或到达末批 `(b_start + BATCH_SIZE) >= len(train_data)`（L486）执行 `step → sched.step → zero_grad`（L502–504） | 末个不完整累积窗口（如 `mid_agso_long_anchor` 420 样本的第 105 个 micro-batch）仍除以固定 `GRAD_ACCUM=4`（L482） |
| **$B$-anchor 求和与设备转换** | 对全部 $L$ 层 $\times$ 4 模块的 `lora_B` 计算未归一化 `torch.sum((p - prev_b_snapshots[n].to(device)) ** 2)`（L470–475），任务末 L515 覆写并存至 CPU RAM | 与 `AGSO_MATHEMATICAL_FORMULATION.md` 第 2 节 100% 一致 |
| **投影与裁剪、AdamW 顺序** | 累积 backward（L482）→ 中层 `lora_A` 投影（L492）→ 全局 `clip_grad_norm_(1.0)`（L501）→ `AdamW.step()`（L502）→ `scheduler.step()`（L503）→ `zero_grad()`（L504） | `AdamW` 自适应缩放与 `wd=0.01` 使实际权重步长 $\Delta A_t$ 不再严格正交 |
| **尚未实现的计划功能** | `train_loop4.py` **尚不支持** `a_proj_only`、`All/Shallow/Deep/MidB` 层参数化、`norm_svd`、`R_removed`/VRAM/SVD 诊断、NumPy/cuDNN 确定性设置 | 上述均属 **Phase 2.3 计划功能（Planned）**，具体变更与冻结前测试要求见 `PHASE_2_3_PREREGISTRATION.md` 第三节 |
