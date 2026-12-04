# Phase 2.3.10 — Real-Dtype `G_eff_W_metric` Numerical Guard Audit

**Execution Kernel**: `merivirrat/agso-lora-phase2310-m5-closure` (CPU-only, PyTorch `2.11.0+cpu`)  
**Evidence Artifact**: `temp_review_phase2/phase2310/output/task5_g_guard_real_dtype.csv`

## 1. Audit Design (Eliminating Phase 2.3.9's Premature FP64 Bias)
Phase 2.3.9 tested `guard = 1e-4` after casting inputs to FP64, which masked real FP16 quantization noise. Phase 2.3.10 executes `G_eff_W_metric` projection natively across **4 real dtype modes** without premature FP64 casting:
1. `fp64_in_fp64_comp`: FP64 inputs, FP64 matmul/projection.
2. `fp32_in_fp32_comp`: FP32 inputs, FP32 matmul/projection.
3. `fp16_in_fp16_comp`: FP16 inputs, native FP16 matmul/projection.
4. `fp16_in_fp32_acc`: FP16 inputs, FP32 matmul accumulation (standard AMP pattern).

Each mode is swept across 2 matrix sizes (`d=128, k=16` and `d=512, k=32`), 4 regimes (`pure_orth_noise`, `nonorth_U_1e4`, `true_weak_1e3`, `true_weak_1e4`), 5 random seeds, and 5 guard thresholds (`1e-6`, `1e-5`, `1e-4`, `1e-3`, `1e-2`) — `160` grid cells (`800` total trials).

## 2. Aggregated FP / FN Summary by Dtype Mode and Guard Threshold

| Dtype Mode | Guard | Total FP | Total FN | Pure-Noise Max Retained Ratio | Weak-Signal Min Retained Ratio |
|---|---:|---:|---:|---:|---:|
| `fp64_in_fp64_comp` | `1e-6` | `10` | `0` | `2.500e-05` | `1.000e-04` |
| `fp64_in_fp64_comp` | `1e-5` | `10` | `0` | `2.500e-05` | `1.000e-04` |
| `fp64_in_fp64_comp` | `1e-4` | **`0`** | `10` (`true_weak_1e4`) | `2.500e-05` | `1.000e-04` |
| `fp64_in_fp64_comp` | `1e-3` | `0` | `20` | `2.500e-05` | `1.000e-04` |
| `fp32_in_fp32_comp` | `1e-6` | `10` | `0` | `2.500e-05` | `1.000e-04` |
| `fp32_in_fp32_comp` | `1e-5` | `10` | `0` | `2.500e-05` | `1.000e-04` |
| `fp32_in_fp32_comp` | `1e-4` | **`0`** | `4` (`true_weak_1e4`) | `2.500e-05` | `1.000e-04` |
| `fp32_in_fp32_comp` | `1e-3` | `0` | `15` | `2.500e-05` | `1.000e-04` |
| `fp16_in_fp16_comp` | `1e-5` | `20` | `0` | `1.145e-04` | `1.214e-04` |
| `fp16_in_fp16_comp` | `1e-4` | **`9`** | `0` | **`1.145e-04`** | `1.214e-04` |
| `fp16_in_fp16_comp` | `1e-3` | **`0`** | `11` | `1.145e-04` | `1.214e-04` |
| `fp16_in_fp32_acc` | `1e-5` | `20` | `0` | `1.145e-04` | `1.214e-04` |
| `fp16_in_fp32_acc` | `1e-4` | **`9`** | `0` | **`1.145e-04`** | `1.214e-04` |
| `fp16_in_fp32_acc` | `1e-3` | **`0`** | `11` | `1.145e-04` | `1.214e-04` |

## 3. Honest Re-Evaluation of `guard = 1e-4`
1. **Why Phase 2.3.9's `1e-4` conclusion was incomplete**: Under real FP16 inputs (`d=128, k=16`), pure orthogonal quantization noise alone produces a retained residual of `ret_mean = 1.055e-04` (`ret_max = 1.116e-04`), and `nonorth_U_1e4` reaches `ret_max = 1.145e-04`. Consequently, `guard = 1e-4` triggers **9/10 false positives** (`4/5` on `pure_orth_noise` + `5/5` on `nonorth_U_1e4`) in **both** `fp16_in_fp16_comp` and `fp16_in_fp32_acc`.
2. **Why FP32 accumulation alone does not fix FP16 inputs**: Because quantizing the inputs `(G, U)` to FP16 already introduces an $O(\epsilon_{\text{fp16}} / \sqrt{d}) \approx 10^{-4}$ orthogonalization floor prior to matmul, `fp16_in_fp32_acc` exhibits virtually the same noise floor (`1.145e-04`) as `fp16_in_fp16_comp`.
3. **Recommended Dtype-Aware Policy**:
   - **FP32 / FP64 inputs** (e.g., master FP32 LoRA parameters & gradients): `guard = 1e-4` achieves `FP = 0` with ample safety margin over the `2.5e-5` non-orthogonality floor.
   - **FP16 inputs**: `guard = 1e-4` is **too tight**; use a dtype-aware guard of **`5e-4`** (safely above the `1.15e-4` FP16 floor while preserving `1e-3` weak signals), or compute the `G_eff_W_metric` projection strictly from FP32 master weights/gradients.
4. **CPU vs GPU Mixed-Precision Limitation**: This audit ran on CPU `torch.float16`. Real CUDA mixed-precision training (BF16, TF32 Tensor Cores, and AMP `GradScaler` dynamic loss scaling) has different rounding/underflow floors and remains `NOT_RUN` until the first controlled GPU pilot.

## 4. Verdict
**PASS (Dtype-Aware Guard Revision Required)** — The real-dtype audit exposed the exact FP16 failure mode of a fixed `1e-4` guard (`FP = 9/10` at `d=128`) and established a concrete dtype-aware guard rule.
