# Algorithm & Operational Heuristics (`ara/logic/solution/algorithm.md`)

## Algorithm: Mid-Layer Alignment-Gated Selective Orthogonality (`mid_agso_lora`)

```text
Input: Frozen LLM W_0 (L layers), shared LoRA (A, B), task stream T_1..T_T,
       mid-layer range [0.30L, 0.75L], threshold tau = -0.15, lambda_B = 0.05
Initialize: SubspaceBank U_hist = {}, B_prev = {}

For task t = 1 .. T:
  For each mini-batch (x, y) in D_t:
    1. L_ce = CrossEntropy(model(x), y)
    2. If t > 1:
         L_b = lambda_B * sum_l ||B^(l) - B_prev^(l)||_F^2
       Else: L_b = 0
    3. Backpropagate L_ce + L_b
    4. If t > 1:
         For each LoRA-A parameter in middle layers l in [0.30L, 0.75L]:
           G = A^(l).grad
           C = -(G @ U_hist[l]) / (row_norm(G) + 1e-8)
           M = (C < tau).float()
           A^(l).grad = G - ((G @ U_hist[l]) * M) @ U_hist[l].T
    5. Clip grad norm (1.0), AdamW step
  After task t:
    - Update U_hist[l] via Thin SVD([U_hist[l], A^(l).T]) keeping 95% energy (k <= 64)
    - Snapshot B_prev[l] = B^(l).detach().clone()
```

## Production Heuristics (`H01`–`H03`)
- **H01 (Mixed-Precision Stability)**: Keep frozen base weights in `float16` and trainable LoRA parameters in `float32` under `torch.amp.autocast('cuda', dtype=torch.float16)` to achieve 0 NaN/Inf across T4/P100 GPUs without GradScaler instability.
- **H02 (Outlier Threshold Calibration)**: Default $\tau = -0.15$ for $d_{\text{in}} \in [1536, 8960]$; avoid $\tau = 0.0$ which unnecessarily gates ~50% of zero-mean thermal fluctuations.
- **H03 (Self-Anchor Horizon Rule)**: If combining with self-generated replay, never truncate anchor completions below the maximum CoT length of downstream reasoning tasks ($\ge 160$ tokens for GSM8K).
