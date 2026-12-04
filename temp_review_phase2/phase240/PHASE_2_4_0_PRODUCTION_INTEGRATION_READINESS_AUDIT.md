# Phase 2.4.0 — Production Training Integration Readiness Audit (`train_loop4.py`)

**Date**: 2026-12-04  
**Audit Type**: **READ-ONLY** Production Integration Readiness Audit (zero edits to production code, zero GPU runs, zero model downloads)  
**Branch**: `review/phase-2-2-temp` (Parent SHA: `c18c43571171080b8d549088bf8015e61bd3b602`)  
**`main` Baseline HEAD**: `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`  
**Production File Audited**: `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` (`608` lines)  
- **Git Blob SHA**: `9462f2c5aeb8509f52223ebb381a3fecaab4bab5`  
- **SHA-256**: `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87`  
**Formal GPU Runs Executed**: **`0`**  
**Overall Integration Readiness Verdict**: **`NOT_READY_FOR_DIRECT_PRODUCTION_INTEGRATION`** *(Requires factored low-rank M5 rewrite + real PEFT CPU integration test before any GPU Pilot)*

---

## 1. Task 1: Exact Line-Numbered Production Training Call Chain (`train_loop4.py`)

| Step | Stage | Exact Line(s) | Exact Code / Function Behavior |
|---|---|---|---|
| 1 | PEFT LoRA initialization | `L366–384` | Loads `base_model` in `float16` (CUDA) / `float32` (CPU), sets `use_cache=False`, applies `get_peft_model(base_model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj","v_proj","up_proj","down_proj"], bias="none", task_type="CAUSAL_LM"))`, then casts **all `p.requires_grad` LoRA weights to `float32`** (`p.data = p.data.float()`, `L382–384`) — **no `GradScaler` is used**. |
| 2 | Historical structures init | `L386–388` | Reads `num_layers = getattr(model.config, "num_hidden_layers", 28)`, initializes `bank = SubspaceBank(energy_threshold=0.95, max_basis_dim=64)` and `prev_b_snapshots: Dict[str, torch.Tensor] = {}`. |
| 3 | Task loop & trainable param collection | `L406–409` | Per-task loop `for t_idx, task in enumerate(tasks):`; collects `trainable_params = [p for p in model.parameters() if p.requires_grad]`. |
| 4 | AdamW & scheduler init (per task) | `L410, L435–439` | Creates a **brand-new** single `optimizer = torch.optim.AdamW(trainable_params, lr=2e-4, weight_decay=0.01)` and `scheduler = get_cosine_schedule_with_warmup(optimizer, ...)` for each task; calls `optimizer.zero_grad()`. |
| 5 | Forward pass & loss + reg | `L444–475` | Under `torch.amp.autocast('cuda', dtype=torch.float16)`, computes `loss = out.loss.float()`. For `mid_agso_lora` / `mid_agso_long_anchor` / `b_anchor_only` (`t_idx > 0`), adds `lam_b * sum((p - prev_b_snapshots[n])**2)` on all `lora_B` (`L470–475`). |
| 6 | NaN/Inf early break | `L477–480` | If `isnan(loss)` or `isinf(loss)`: sets `nan_detected=True` and `break`s **without clearing accumulated `.grad`** (existing hazard!). |
| 7 | Gradient accumulation | `L482–486` | `(loss / GRAD_ACCUM).backward()` (`GRAD_ACCUM=4`, `BATCH_SIZE=4`); triggers update when `step_acc % GRAD_ACCUM == 0` OR on final tail batch `(b_start + BATCH_SIZE) >= len(train_data)`. |
| 8 | AGSO gradient projection | `L488–499` | Iterates `model.named_parameters()`: for `"lora_A" in n and p.requires_grad and p.grad is not None and is_mid_layer(n, num_layers)`, overwrites `p.grad = bank.project_grad_agso(n, p.grad, tau=agso_tau, selective_mode="agso")` (row-wise cosine gating on `lora_A.grad` **before** clipping and AdamW). |
| 9 | Gradient clipping | `L501` | `torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)` across **all** trainable LoRA parameters (both mid-layer and non-mid-layer). |
| 10 | Optimizer & scheduler step | `L502–504` | `optimizer.step()` $\rightarrow$ `scheduler.step()` $\rightarrow$ `optimizer.zero_grad()`. |
| 11 | Historical subspace & B snapshot update | `L510–515` | After task `t_idx` finishes (outside epoch loop): updates `bank.update_from_lora_a(n, p)` (SVD on `[U_hist, A^T]` keeping `k <= 64`) for mid-layer `lora_A`, and overwrites `prev_b_snapshots[n] = p.detach().float().cpu().clone()` for **all** `lora_B` (only 1 most recent snapshot kept!). |
| 12 | Evaluation & task switch | `L518–525` | Evaluates all 4 tasks, then advances to `t_idx + 1` where a fresh `AdamW` and `scheduler` are instantiated (`L410, L436`). |

---

## 2. Task 2: Real PEFT LoRA Parameter Structure Audit

| Question | Proven Fact from `train_loop4.py` | Requires Runtime PEFT Verification |
|---|---|---|
| Exact `lora_A` / `lora_B` parameter names | Matched by substring `"lora_A" in n` (`L468, L490, L512`) and `"lora_B" in n` (`L473, L514`). Standard PEFT naming: `base_model.model.model.layers.{i}.{self_attn,mlp}.{proj}.lora_{A,B}.default.weight`. | Exact prefix/adapter key string on installed PEFT version must be verified in a real PEFT CPU test. |
| Parameter shapes | `lora_A`: `(r, d_in)` (`r=16`); `lora_B`: `(d_out, r)` (`r=16`). Note `v_proj` in Qwen2.5-1.5B uses GQA (`d_out=256 != 1536`). | Confirm exact `v_proj` / `up_proj` / `down_proj` shapes from live config on target models. |
| Do all LoRA modules participate in AGSO? | **NO.** `is_mid_layer(n, num_layers)` (`L173–179`) selects `int(0.30*L) <= idx <= int(0.75*L)`: layers `8..21` (`14/28` layers = **`56` of `112` modules**) on Qwen2.5-1.5B; layers `7..18` (`12/24` = **`48` of `96`**) on SmolLM2-1.7B. | Confirm `num_hidden_layers` attribute on SmolLM2-1.7B config. |
| Does `optimizer` contain only LoRA params? | Statically **YES** under `LoraConfig(bias="none")` (`L377`), where `get_peft_model` freezes base weights and sets `requires_grad=True` only on LoRA A/B. **HOWEVER**, `optimizer` (`L410`) manages **both** the 56 mid-layer AGSO modules AND the 56 non-mid-layer LoRA modules. | Runtime assertion `all("lora_A" in n or "lora_B" in n for n, p in model.named_parameters() if p.requires_grad)` required before M5 integration. |
| Are A/B in the same dtype? | **YES — both FP32** (`L382–384` casts all `p.requires_grad` to `float32`), while base weights are FP16 on CUDA (`L368`). | Verify `.grad.dtype` under `torch.amp.autocast('cuda', dtype=torch.float16)` without `GradScaler` (expected FP32 matching `p.dtype`). |
| Optimizer state storage & per-module step | Single `AdamW` (`L410`) stores `opt.state[param]` per individual `Parameter` tensor (`step`, `exp_avg`, `exp_avg_sq` in FP32). Under selective per-module M5 rollback, **different modules CAN diverge in `opt.state[p]["step"]`** (verified on CPU in Phase 2.3.13–2.3.19). | Verify AdamW bias-correction behavior when different LoRA layers have slightly different `step` counts on real LLM training. |

---

## 3. Task 3: Mathematical Correspondence Between M5 and Real `train_loop4.py` Updates

For each mid-layer LoRA module, the effective weight change from one `optimizer.step()` (`L502`) is:
$$\Delta W = B_{\text{new}} A_{\text{new}} - B_{\text{old}} A_{\text{old}} = \Delta B A_{\text{old}} + B_{\text{old}} \Delta A + \Delta B \Delta A.$$

1. **Why Current `project_grad_agso` (`L492`) Cannot Guarantee $\langle \Delta W, H_s \rangle_F \ge 0$**:
   - `project_grad_agso` projects `lora_A.grad` *before* `clip_grad_norm_` (`L501`) and *before* `AdamW` (`L502`).
   - `AdamW` applies decoupled weight decay (`-lr * 0.01 * A_old`, `-lr * 0.01 * B_old`), nonlinear element-wise preconditioning (`exp_avg / sqrt(exp_avg_sq)`), AND updates `B` jointly (with `b_reg` gradient from `L474`), generating $\Delta B A_{\text{old}} + \Delta B \Delta A$ terms that bypass pre-AdamW gradient projection (proven in Phase 2.3.8–2.3.9).
2. **Gradient Clipping (`L501`) vs M5 Post-Correction**:
   - `clip_grad_norm_(trainable_params, 1.0)` must remain **before** `optimizer.step()`, while M5 runs **after** `optimizer.step()` on the actual realized $(B_{\text{old}}, A_{\text{old}}) \to (B_{\text{new}}, A_{\text{new}})$.
3. **A-Only Feasibility & Re-Mapping Historical Anchors After $B$ Updates**:
   - M5 adjusts only $A_{\text{new}} \leftarrow A_{\text{new}} + \delta A$, which changes $\Delta W$ by $B_{\text{new}} \delta A$.
   - Every historical task anchor $H_s$ MUST be projected onto the **current** $B_{\text{new}}$ column space via thin SVD $B_{\text{new}} = U_r \operatorname{diag}(s_r) V_r^T$: $Z_s = U_r^T H_s$.
   - **CRITICAL FACTORED REWRITE REQUIRED**: Instead of storing dense $H_s \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, each historical task $s$ must store factored low-rank anchors $(B_s, \Delta A_s)$ (or $(U_{B,s}, \Sigma_s, V_{A,s})$), computing:
     $$Z_s = (U_r^T B_s) \Delta A_s, \quad \langle \Delta W, H_s \rangle_F = \langle (B_{\text{new}}^T B_s) \Delta A_s, A_{\text{new}} \rangle_F - \langle (B_{\text{old}}^T B_s) \Delta A_s, A_{\text{old}} \rangle_F,$$
     which is algebraically **identical** to dense M5 while eliminating dense $d_{\text{out}} \times d_{\text{in}}$ materialization!
4. **CPU Harness Conclusions — What Transfers vs What Requires Real Environment**:
   - *Directly transferable*: Dual QP KKT/PSD validation, scale-invariant per-anchor postcheck, direct-SVD rank-deficiency handling, Farkas infeasibility detection, 5-state transaction semantics.
   - *Requires real environment validation*: Actual `unrep_residual_frac` under real LLM $B$ drift (`lam_b=0.05`), real `AB_ratio` drift over 200+ steps, wall-clock overhead of 56 SVDs/QPs per step, and factored-vs-dense FP64 rounding parity at `8960 × 1536`.

---

## 4. Task 4: Transaction Boundary & Training State Audit

### 4.1 Complete Training State Matrix

| Training State | Must Include in Transaction? | Current CPU Harness Status | Real Production Gap / Policy |
|---|---|---|---|
| LoRA-A params (56 mid-layer) | **MUST** | Verified (CPU) | Selective per-module snapshot & restore. |
| LoRA-B params (56 mid-layer) | **MUST** | Verified (CPU) | Selective per-module snapshot & restore. |
| AdamW `opt.state[A]` & `opt.state[B]` | **MUST** | Verified (CPU) | Selective per-param `opt.state[p]` copy/restore (never whole-optimizer `load_state_dict`). |
| Non-mid-layer LoRA params (56 modules) | **Policy Required** | Exposed limitation (2.3.16) | Outside M5 scope; remain committed on `optimizer.step()`. Must use `lora_only` grad clear if clearing mid-step, or rely on `L504` end-of-step `optimizer.zero_grad()`. |
| `scheduler` state (`L436, L503`) | **MUST Analyze** | **UNVERIFIED** | Place M5 **between `optimizer.step()` (`L502`) and `scheduler.step()` (`L503`)**. Because 56 non-mid-layer modules still update even if all 56 mid-layer modules roll back, `scheduler.step()` should still advance (unless a global-abort policy is chosen; must be explicitly locked). |
| `GradScaler` state | **N/A for `train_loop4.py`** | **UNVERIFIED** | `train_loop4.py` intentionally omits `GradScaler` (LoRA weights are FP32, `L382–384`). If `GradScaler` is ever added later, transaction audit must be re-run. |
| Gradient accumulation (`step_acc`, `.grad`) | **MUST** | Verified (CPU) | Snapshot **once** after accumulation completes (`L486`), right before `optimizer.step()` (`L502`). Also fix `L477–480` NaN-break to clear `.grad`! |
| RNG state (`random`, `torch`, CUDA) | **Documented Non-Atomic** | **UNVERIFIED** | Rollback does NOT rewind RNG; acceptable for training recovery, but means rolled-back runs are not bitwise-reproducible with non-rolled-back runs. |
| Historical `SubspaceBank` & `prev_b_snapshots` | **Separate Boundary** | **UNVERIFIED** | Updated **only once per task after training finishes** (`L510–515`), outside the per-step transaction. If bank update fails post-task, completed task weights are unaffected, but next task cannot start safely (must fail closed). |

### 4.2 Recommended Production Transaction Placement (Lines `501–505`)
```
L486: if step_acc % GRAD_ACCUM == 0 or last_batch:
L501:     clip_grad_norm_(trainable_params, 1.0)
  >>>     snap = m5_mgr.snapshot_mid_layers()      # snapshot ONLY 56 mid-layer (A, B, opt.state)
L502:     optimizer.step()
  >>>     tx_res = m5_mgr.commit_or_rollback_mid_layers(snap, factored_anchors)
  >>>     if tx_res.corrupted_state: raise CriticalRollbackError(...)  # halt training!
L503:     scheduler.step()                         # advances (non-mid-layers updated)
L504:     optimizer.zero_grad(set_to_none=True)    # guaranteed in finally:
```

---

## 5. Task 5: Multi-Module & Kaggle T4 16GB Cost Analysis (Theoretical Estimates — 0 GPU Runs)

Source: `temp_review_phase2/phase240/cost_and_structure_estimates.json` (pure theoretical math; **NO GPU measurements**).

| Metric | `Qwen/Qwen2.5-1.5B-Instruct` | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | T4 16GB Assessment |
|---|---:|---:|---|
| Total / Mid-layer LoRA modules | `112` / **`56`** (`layers 8..21`) | `96` / **`48`** (`layers 7..18`) | 50% of modules managed by M5 |
| Mid-layer LoRA params (`r=16`) | `5,791,744` | `5,505,024` | Small (`~5.8M` floats) |
| Mid-layer param snapshot (FP32) | **`22.09 MB`** | **`21.00 MB`** | Negligible on T4 |
| Mid-layer AdamW snapshot (FP32, `m + v`) | **`44.19 MB`** | **`42.00 MB`** | Negligible (`66.28 MB` total snap) |
| **NAIVE Dense 3-task anchors (FP64)** | **`9,702.00 MB` (~9.5 GB)** | **`11,520.00 MB` (~11.3 GB)** | **FATAL OOM BLOCKER on 16GB T4!** |
| **FACTORED 3-task anchors `(B_s, dA_s)` (FP32 / FP64)** | **`66.28 MB` / `132.56 MB`** | **`63.00 MB` / `126.00 MB`** | **Safe on T4 (73×–146× smaller)** |
| SVD / Dual QP calls per step (max) | `56` SVDs / `56` QPs | `48` SVDs / `48` QPs | Small `(d_out, 16)` thin SVDs |
| **NAIVE Dense M5 FLOPs/step ($m=3$)** | `40,693 MFLOPs` | `48,318 MFLOPs` | Heavy per-step overhead |
| **FACTORED M5 FLOPs/step ($m=3$)** | **`644.09 MFLOPs`** | **`616.56 MFLOPs`** | **63× faster** (feasible per step) |

---

## 6. Task 6: Categorized Risk Register & Integration Readiness Decision

### 6.1 Risk Register

| Severity | ID | Risk Description | Required Mitigation Before Production Integration |
|---|---|---|---|
| **BLOCKER** | `B1` | **Dense $H_s$ & $\Delta W$ OOM on T4 16GB**: CPU Harness materializes dense `d_out × d_in` matrices (`~9.7 GB` for 3 tasks in FP64 on Qwen2.5-1.5B). | Rewrite M5 solver to use **factored low-rank anchors `(B_s, dA_s)`** and factored inner products (zero dense `d_out × d_in` allocations) and prove numerical equivalence to dense M5 in FP64. |
| **BLOCKER** | `B2` | **Anchor Bank Representation Mismatch**: `train_loop4.py`'s `SubspaceBank` stores only `lora_A` SVD basis `U_hist` and overwrites `prev_b_snapshots` each task; it does NOT store per-task effective-weight anchors `(B_s, dA_s)`. | Design and unit-test a per-task factored effective-weight anchor store (`FactoredAnchorBank`) without breaking existing `b_reg` or `o_lora` paths. |
| **BLOCKER** | `B3` | **No Real PEFT Model CPU Integration Test**: All Phase 2.3.10–2.3.19 tests used synthetic raw `torch.nn.Parameter` dicts, never a real `peft.get_peft_model` module tree with mixed mid/non-mid layers and `lora_dropout=0.05`. | Build a tiny-Transformer real-PEFT CPU integration test verifying exact parameter discovery, pairing `(lora_A, lora_B)`, factored M5 equivalence, and selective rollback. |
| **HIGH** | `H1` | **Per-Module A/B Scale Drift (`AB_ratio`)**: Phase 2.3.13 exposed `A_norm = 61.04` (`AB_ratio = 100.32`) and `+0.1572` eval degradation on a single module under sustained A-only correction. | Mandatory per-module JSONL telemetry (`A_norm`, `B_norm`, `AB_ratio`, `W_eff_norm`, `corr_ratio`, `rollback_count`) in M1–M5 GPU Pilot. |
| **HIGH** | `H2` | **Existing `train_loop4.py` NaN-Break Leak (`L477–480`)**: Breaking on NaN loss without `optimizer.zero_grad()` leaves stale micro-batch gradients. | Wrap micro-batch loop with clean `zero_grad(set_to_none=True)` on NaN abort. |
| **HIGH** | `H3` | **CUDA AMP FP16 Forward + FP32 LoRA Backward Unverified**: Real CUDA numerical floor & SVD latency for 56 modules on T4 have never been run. | Measure in controlled M1–M5 GPU Pilot ONLY after `B1–B3` pass independent review. |
| **MEDIUM** | `M1` | **Non-Mid-Layer / Scheduler Asymmetry**: 56 non-mid-layer LoRA modules share the optimizer and advance even if all 56 mid-layer modules roll back. | Lock explicit policy (advance `scheduler` vs global rollback) and log mid vs non-mid step counts. |
| **MEDIUM** | `M2` | **Per-Task AdamW Reset (`L410`)**: `AdamW` is recreated per task; first step of each task has empty `opt.state[p]`, which must be handled cleanly (`state=None` snapshot). | Already supported in `AtomicAuditM5Manager` (`pop` on `None`), must verify in PEFT CPU test. |
| **LOW** | `L1` | **Tail Micro-Batch Scaling (`L486`)**: Last partial accumulation window divides by `GRAD_ACCUM=4` even if fewer than 4 micro-batches accumulated. | Documented existing behavior; do not alter baseline protocol without approval. |

### 6.2 Final Readiness Answers
1. **Is M5 ready for direct integration into `train_loop4.py` today?** **NO** (`NOT_READY_FOR_DIRECT_PRODUCTION_INTEGRATION` — blocked by `B1`, `B2`, `B3`).
2. **Directly reusable mechanisms**: `solve_dual_qp_kkt_strict`, scale-invariant per-anchor postcheck logic, selective per-param `opt.state[p]` rollback, BaseException-safe 5-state transaction state machine (`AtomicAuditM5Manager`).
3. **Must be rewritten / adapted**: Dense `dW` & dense `H_s` math $\rightarrow$ **factored low-rank M5** (`B1`); `SubspaceBank` $\rightarrow$ per-task **`FactoredAnchorBank`** (`B2`); parameter pairing adapter for real `peft.get_peft_model` (`B3`).
4. **Tests that MUST pass first**: (a) Factored-vs-Dense M5 FP64 numerical equivalence + scale/GL(r)/Farkas regression on CPU; (b) Real `peft.get_peft_model` tiny-Transformer CPU integration test (mixed mid/non-mid layers, fresh per-task `AdamW`, gradient accumulation, rollback).
5. **Recommend entering minimal production integration next?** **Not directly into `train_loop4.py` yet** — recommend **Phase 2.4.1**: factored low-rank M5 implementation + real PEFT tiny-model CPU integration test under `temp_review_phase2/phase241/` first, keeping `train_loop4.py` frozen until that passes independent review!

---

## 7. Protection Boundaries Confirmation
- `main` untouched (HEAD remains `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`).
- `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` verified **100% unmodified** (SHA-256 `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87`).
- Paper, formal registries, historical results, and Phase 2.3.1–2.3.19 files untouched.
- **Formal GPU runs = 0; M1–M5 / F0–F6 / 36-run NOT launched**; paused immediately awaiting ChatGPT independent review.
