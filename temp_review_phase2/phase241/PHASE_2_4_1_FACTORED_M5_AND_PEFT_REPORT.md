# Phase 2.4.1 — Exact Width-$2r$ Factored M5 Mathematics & Real PEFT CPU Integration Report

**Date**: 2026-12-04  
**Branch**: `review/phase-2-2-temp` (Parent SHA: `9c17cda7d50c0e5afbd4d5e0c1af1815162e2e8a`)  
**Kaggle CPU Kernel**: `merivirrat/agso-lora-phase241-factored-peft` (v3, `enable_gpu: false`, runtime `1.01s`)  
**Installed Versions**: Python `3.13.18`, NumPy `2.1.3`, SciPy `1.16.3`, PyTorch `2.11.0+cpu`, Transformers `5.20.2`, PEFT `0.21.2`  
**Formal GPU Runs Executed**: **`0`** (`train_loop4.py` untouched, SHA-256 `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87`)  
**Acceptance Status**: **`READY_FOR_REAL_PEFT_CPU_INTEGRATION_REVIEW`** *(Mandatory Hold Active — Do NOT launch GPU Pilot or edit `train_loop4.py` without independent review sign-off)*

---

## 1. Task 1: Exact Width-$2r$ Historical Anchor & Disproof of Naive Rank-$r$ Assumption
Evidence: `output/task1_factor_width_proof.json` (`d_out=48, d_in=32, r=6`)

For task $s$ transitioning $(B_{s-1}, A_{s-1}) \to (B_s, A_s)$, the exact historical effective weight change is:
$$H_s = B_s A_s - B_{s-1} A_{s-1} = \underbrace{\begin{bmatrix}B_s & B_{s-1}\end{bmatrix}}_{\widetilde B_s \in \mathbb{R}^{d_{\text{out}} \times 2r}} \underbrace{\begin{bmatrix}A_s \\ -A_{s-1}\end{bmatrix}}_{\widetilde A_s \in \mathbb{R}^{2r \times d_{\text{in}}}}.$$
- **Naive rank-$r$ `B_s @ (A_s - A_{s-1})`** relative error vs true $H_s$: **`0.624179` (62.4% error — mathematically invalid when $B$ changes!)**
- **Exact width-$2r$ `[B_s, B_{s-1}][A_s; -A_{s-1}]`** relative error: **`2.18e-16`** (FP64 machine precision; width `12`).
- **QR+SVD lossless compression (`rtol=1e-14`)**: width `12`, reported `trunc_err = 0.0`, actual relative error `2.57e-15`.
- **QR+SVD controlled lossy compression (`rtol=0.3`)**: width `8`, reported `trunc_err = 0.222874` matches actual relative error `0.222874` to 6 digits (never silently discarded).
- **Exact zero-update handling**: When `B_end == B_prev` and `A_end == A_prev`, `FactoredAnchor.from_task_endpoints()` returns a zero-width (`q=0`) anchor to avoid FP64 `[B, B][A; -A]` cancellation noise.

---

## 2. Tasks 2 & 3: Factored M5 vs Dense M5 Exact Equivalence (12/12 PASS)
Evidence: `output/task2_factored_vs_dense_ip.csv`, `output/task3_factored_vs_dense_solver.csv`

**Zero dense $d_{\text{out}} \times d_{\text{in}}$ matrices** are constructed anywhere inside `factored_m5_solve()`:
- Inner product: $\langle \widetilde B_\Delta \widetilde A_\Delta, \widetilde B_s \widetilde A_s \rangle_F = \operatorname{tr}((\widetilde B_\Delta^T \widetilde B_s)(\widetilde A_s \widetilde A_\Delta^T))$
- Frobenius norm: $\|\widetilde B \widetilde A\|_F = \|R_B R_A^T\|_F$ via thin QR ($\widetilde B = Q_B R_B$, $\widetilde A^T = Q_A R_A$)
- Projection: $Z_s = (U_r^T \widetilde B_s) \widetilde A_s \in \mathbb{R}^{r_{\text{eff}} \times d_{\text{in}}}$

| # | Regime | IP `norm_err_fp64` | IP `norm_err_fp32` | Dense vs Factored Status | `rel_dW_final_diff` | `rel_delta_A_diff` | Verdict |
|---|---|---:|---:|---|---:|---:|---|
| 01 | `random_full_rank_48x32` | `3.38e-18` | `1.06e-08` | `PASS_FEASIBLE` / `PASS_FEASIBLE` | `2.26e-16` | `5.79e-16` | **PASS** |
| 02 | `rank_deficient_B_32x48` | `8.53e-18` | `3.64e-09` | `PASS_FEASIBLE` / `PASS_FEASIBLE` | `1.16e-16` | `5.57e-16` | **PASS** |
| 03 | `ill_cond_B_1e4` | `8.09e-18` | `1.87e-08` | `PASS_FEASIBLE` / `PASS_FEASIBLE` | `4.24e-15` | `1.05e-15` | **PASS** |
| 04 | `AB_scale_imbalance_1e4` | `1.70e-16` | `1.40e-08` | `PASS_FEASIBLE` / `PASS_FEASIBLE` | `6.86e-16` | `7.17e-15` | **PASS** |
| 05 | `orthogonal_transform` | `4.39e-17` | `9.28e-08` | `PASS_FEASIBLE` / `PASS_FEASIBLE` | `3.33e-16` | `1.25e-14` | **PASS** |
| 06 | `glr_reparam_cond100` | `1.84e-15` | `1.72e-07` | `PASS_FEASIBLE` / `PASS_FEASIBLE` | `1.03e-14` | `1.23e-13` | **PASS** |
| 07 | `multi_task_3_anchors` | `1.08e-16` | `3.11e-08` | `PASS_FEASIBLE` / `PASS_FEASIBLE` | `5.37e-16` | `8.05e-15` | **PASS** |
| 08 | `zero_hist_update` | `0.00e+00` | `0.00e+00` | `PASS_FEASIBLE` / `PASS_FEASIBLE` | `0.00e+00` | `0.00e+00` | **PASS** |
| 09 | `near_zero_scale_1e7` | `1.19e-16` | `4.76e-08` | `PASS_FEASIBLE` / `PASS_FEASIBLE` | `4.88e-16` | `5.98e-15` | **PASS** |
| 10 | `infeasible_zero_proj` | `0.00e+00` | `5.16e-08` | `FAIL_QP` / `FAIL_QP` | `0.00e+00` | `0.00e+00` | **PASS** |
| 11 | `compressed_factor_lossless` | `7.10e-17` | `9.61e-08` | `PASS_FEASIBLE` / `PASS_FEASIBLE` | `5.20e-16` | `1.91e-14` | **PASS** |
| 12 | `fp32_vs_fp64_check` | `1.44e-16` | `3.79e-09` | `PASS_FEASIBLE` / `PASS_FEASIBLE` | `7.13e-16` | `8.78e-15` | **PASS** |

---

## 3. Tasks 4 & 5: Real `peft.get_peft_model` (`Qwen2ForCausalLM`) CPU Integration Test
Evidence: `output/task4_5_real_peft_cpu_integration.json`

- **Model**: Real `Qwen2ForCausalLM` (`Qwen2Config(hidden=64, intermediate=128, layers=6, heads=4, kv_heads=2)`, **0 downloads**) wrapped via real `peft.get_peft_model` with exact production `LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj","v_proj","up_proj","down_proj"], bias="none", task_type="CAUSAL_LM")`.
- **Verified**:
  - Exact PEFT parameter discovery & pairing: `16` mid-layer modules (`layers 1..4`) + `8` non-mid-layer modules (`layers 0, 5`) = `48` FP32 trainable tensors (`sample_A_name = base_model.model.model.layers.1.mlp.down_proj.lora_A.default.weight`), `0` unexpected non-LoRA trainable parameters.
  - Exact production loop compatibility: `GRAD_ACCUM=4`, `clip_grad_norm_(1.0)`, fresh per-task `AdamW(lr=2e-4, weight_decay=0.01)` (`fresh_adamw_state_empty_verified=True`), Factored M5 executed after `opt.step()` and before `get_cosine_schedule_with_warmup.step()`.
  - Selective rollback of failing mid-layer module (`selective_fail_mod_bit_exact=True`), all 8 non-mid-layer modules untouched (`non_mid_layers_untouched=True`), other mid-layer optimizer states untouched (`other_mid_opt_states_untouched=True`), `.grad` cleared (`grads_cleared=True`), Step N+1 recovered (`step_n1_recovered=True`), and Task 3 fresh `AdamW` preserved Task 1's width-32 factored anchors (`task3_fresh_opt_anchors_persisted=True`).
- **Honest Real-PEFT Observation (`t2_step1_statuses: {"FAIL_POSTCHECK": 16}`)**:
  - Because real PEFT initializes `lora_B = 0`, after only 2 steps of Task 1 (`lr=2e-4`), `lora_B` has very low effective rank / high $\kappa(B)$, so all 16 mid-layer modules cleanly failed closed (`FAIL_POSTCHECK`) and rolled back with `0` silent violations. This reveals an important practical engineering consideration for M1–M5: early-task `lora_B` spectra (when starting from `B=0`) may require monitoring `rank_rtol` vs rollback frequency on real 200-step tasks.
- **Explicitly `NOT_VERIFIED` on CPU**: CUDA FP16 `autocast` forward + FP32 LoRA backward latency, T4 16GB peak VRAM, and real `Qwen2.5-1.5B` convergence/forgetting metrics remain **`NOT_VERIFIED` / `NOT_RUN`**.

---

## 4. Task 6: Recomputed Memory & FLOPs for Exact Width-$2r$ Anchors (Theoretical Estimates)
Evidence: `output/task6_recomputed_costs.csv`

| Model (Mid-Layer Modules) | Factor Mode (Width $q$) | 1 Task FP32 / FP64 (MB) | 3 Tasks FP32 / FP64 (MB) | 4 Tasks FP32 / FP64 (MB) | Param + AdamW Snap (FP32, MB) | SVD Temp (FP64, MB) | 3-Task MFLOPs / Step |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-1.5B` (`56` mods) | `rank_r_16_INEXACT` ($q=16$) | `22.09` / `44.19` | `66.28` / `132.56` | `88.38` / `176.75` | `22.09 + 44.19 = 66.28` | `1.096` | `1,756.10` |
| **`Qwen2.5-1.5B` (`56` mods)** | **`exact_2r_32` ($q=32$)** | **`44.19` / `88.38`** | **`132.56` / `265.12`** | **`176.75` / `353.50`** | **`66.28`** | **`1.096`** | **`3,424.12`** |
| `Qwen2.5-1.5B` (`56` mods) | `compressed_est_24` ($q=24$) | `33.14` / `66.28` | `99.42` / `198.84` | `132.56` / `265.12` | `66.28` | `1.096` | `2,590.11` |
| **`SmolLM2-1.7B` (`48` mods)** | **`exact_2r_32` ($q=32$)** | **`42.00` / `84.00`** | **`126.00` / `252.00`** | **`168.00` / `336.00`** | **`21.00 + 42.00 = 63.00`** | **`1.002`** | **`3,258.97`** |

*Note*: Exact $2r$ anchors for 3 historical tasks + snapshots require **`198.84 MB` (FP32 anchors) / `331.41 MB` (FP64 anchors)** on Qwen2.5-1.5B — **29×–49× smaller** than dense FP64 (`9,702 MB`) and well within T4 16GB headroom (QP workspace is `0.156 KB`).

---

## 5. Task 7: 12-Point Acceptance Checklist & Protection Boundaries
All 12 Task 7 criteria are satisfied (`12/12` Dense-vs-Factored IP & Solver PASS, real PEFT `Qwen2ForCausalLM` CPU integration PASS, exact $2r$ costs recomputed, all GPU/AMP/early-`B` caveats disclosed) $\implies$ **`READY_FOR_REAL_PEFT_CPU_INTEGRATION_REVIEW`**.
- `main` untouched (`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`); `train_loop4.py` untouched; Phase 2.3.1–2.4.0 files untouched; **GPU runs = `0`**. Paused immediately awaiting ChatGPT independent review.
