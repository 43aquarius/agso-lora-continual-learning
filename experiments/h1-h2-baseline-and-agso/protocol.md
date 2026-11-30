# Experiment Protocol: H1 & H2 — Baselines, Asymmetric A/B, and AGSO-LoRA

- **Status**: LOCKED (Pre-registered before Kaggle GPU execution)
- **Date**: 2026-11-29
- **Hypotheses Tested**: `H1` (Factor & Layer Asymmetry), `H2` (Alignment-Gated Selective Orthogonality, AGSO-LoRA)
- **Compute Target**: Kaggle GPU (`T4 x 2` or `P100 16GB`, estimated 15–22 min per full 4-task run)

## 1. Fixed Experimental Setup (Locked Upfront)

- **Backbone**: `Qwen/Qwen2.5-1.5B-Instruct` (`torch.float16`, optional 4-bit NF4 via `bitsandbytes` if VRAM constrained).
- **LoRA Configuration**: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, target modules `["q_proj", "v_proj", "up_proj", "down_proj"]`.
- **Sequential Task Stream (4-Task TRACE-Inspired Fast Proxy)**:
  1. `T1`: **FOMC** (Financial policy hawkish/dovish/neutral 3-way classification — domain specialization)
  2. `T2`: **ScienceQA** (Text-only scientific multiple-choice reasoning — knowledge & reasoning)
  3. `T3`: **GSM8K-sub** (Grade-school math word problems — structured reasoning; tests positive forward transfer from `T2`)
  4. `T4`: **MBPP-sub / Code-QA** (Short Python code generation/completion — domain shift to stress-test retention of `T1–T3`)
  - *Split sizes (Fast Proxy)*: `600` train samples / `150` eval samples per task, fixed random seed `42`.
- **Held-Out General Capability Probe**: `200` stratified samples from `MMLU-mini` (never trained on) evaluated before `T1` ($R_{\text{init}}$) and after `T4` ($R_{\text{final}}$).
- **Optimization**: `lr=2e-4`, cosine schedule, `3` epochs per task, effective batch size `16` (`per_device_train_batch_size=4`, `grad_accum=4`), `max_seq_length=512`.

## 2. Locked Metrics (No Post-Hoc Metric Gaming)

Let $a_{t, i}$ denote evaluation accuracy (%) on task $i$ immediately after training on task $t$ ($i \le t$), and $a_{0, i}$ denote zero-shot accuracy before any continual training:

- **Overall Performance (OP)**: $\text{OP} = \frac{1}{T} \sum_{i=1}^{T} a_{T, i}$
- **Backward Transfer (BWT / Forgetting)**: $\text{BWT} = \frac{1}{T-1} \sum_{i=1}^{T-1} (a_{T, i} - a_{i, i})$ (closer to 0 or positive is better)
- **Forward Transfer (FWT)**: $\text{FWT} = \frac{1}{T-1} \sum_{i=2}^{T} (a_{i-1, i} - a_{0, i})$ (positive indicates constructive transfer)
- **Held-Out Retention**: $\text{Ret}_{\text{HO}} = 100 \times \min(1.0, R_{\text{final}} / R_{\text{init}})$
- **Primary Proxy Metric (CCS)**:
  $$\text{CCS} = 0.5 \cdot \text{OP} + 0.3 \cdot \text{Ret}_{\text{HO}} + 0.2 \cdot \max(0, 100 + \text{BWT})$$

## 3. Planned Runs (Confirmatory Matrix)

| Run ID | Method | Intervention | Prediction |
|---|---|---|---|
| `run_001` | `seq_lora` | Standard sequential LoRA baseline | Strong T4 plasticity, severe BWT (< -15%) and Held-Out drop |
| `run_002` | `o_lora` | Strict orthogonal penalty on all historical $A_{<t}$ subspaces ($\lambda_{\text{orth}}=0.5$) | Lower forgetting than `seq_lora`, but suppressed FWT on `T2 -> T3` |
| `run_003` | `asym_lora` (H1) | Orthogonal constraint on mid-layer (layers 9–20) $A$ only + L2 norm anchor on $B$ | BWT reduced by $\ge 25\%$ vs `seq_lora` with lower overhead than full O-LoRA |
| `run_004` | `agso_lora` (H2) | Alignment-Gated Selective Orthogonality ($\tau = 0.0$): project gradient orthogonally ONLY against historical basis directions with negative cosine alignment | OP $\ge +3.0$ pts over both `seq_lora` and `o_lora`, with positive FWT on `T2 -> T3` |

## 4. Mandatory Sanity Checks Before Analysis

1. Confirm zero `NaN`/`Inf` in training loss and monotonic decrease within each task.
2. Spot-check 5 decoded predictions per task to verify prompt formatting and answer parsing.
3. Verify `run_001` exhibits non-trivial forgetting ($\text{BWT} < -5\%$) so the benchmark has discriminative signal.
