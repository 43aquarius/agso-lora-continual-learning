# Declarative Verification Experiments (`ara/logic/experiments.md`)

## E01: Shared-Adapter Penalty vs. Mid-Layer Strict Gradient Projection
- **Verifies**: `C01`, `C02`
- **Setup**: `Qwen/Qwen2.5-1.5B-Instruct` ($r=16, \alpha=32$) trained sequentially on `T1_Finance -> T2_ARC_Science -> T3_GSM8K_Math -> T4_AGNews` (400 train samples/task, 2 epochs, cosine $\text{lr}=2\times 10^{-4}$) + held-out `MMLU-mini` (160 samples).
- **Procedure**: Compare unconstrained `seq_lora` (`run_001`), penalty-based `o_lora` ($\lambda=0.5$, `run_002`), and mid-layer strict gradient-projected `asym_lora` (layers 8–21 $A$ projection + $\lambda_B=0.05$ L2 anchor on $B$, `run_003`).
- **Metrics**: `OP`, `BWT`, `FWT`, `HeldOut_Retention`, `CCS`.
- **Expected outcome**: `o_lora` exhibits severe negative `BWT` due to penalty decay on shared active $A$, whereas `asym_lora` significantly reduces $|\text{BWT}|$ ($\ge 25\%$ relative reduction vs `seq_lora`) and increases `OP` and `CCS`.
- **Baselines**: `seq_lora` (`run_001`), `o_lora` (`run_002`).
- **Dependencies**: None.

## E02: Full-Layer vs. Mid-Layer Alignment-Gated Selective Orthogonality (AGSO-LoRA)
- **Verifies**: `C03`
- **Setup**: Same 4-task continual benchmark and backbone as `E01`.
- **Procedure**: Evaluate full-layer `agso_lora` ($\tau=0.0$, `run_004`), mid-layer `mid_agso_lora` (layers 8–21, $\tau=0.0$, $\lambda_B=0.035$ in `run_005` and $\lambda_B=0.05$ in `run_008`), $\tau$-sensitivity ablation ($\tau=-0.15$, `run_011`), and paired multi-seed replication at `seed=1024` (`run_009` vs `run_010`).
- **Metrics**: `OP`, `BWT`, `FWT`, `HeldOut_Retention`, `CCS`, empirical conflict gate ratio, and cross-seed `mean ± std`.
- **Expected outcome**: Restricting AGSO to middle layers (`mid_agso_lora`) achieves superior `OP` and near-zero `BWT` compared to both `seq_lora` and full-layer `agso_lora`, with consistent superiority across random seeds (`seed=42, 1024`).
- **Baselines**: `seq_lora` (`run_001`, `run_009`), `asym_lora` (`run_003`), `agso_lora` (`run_004`).
- **Dependencies**: `E01`.

## E03: Salience Rank Masking & Self-Anchoring Horizon Ablation
- **Verifies**: `C04`
- **Setup**: Same 4-task continual benchmark on `Qwen/Qwen2.5-1.5B-Instruct` with `mid_agso_lora` backbone.
- **Procedure**: Compare Top-50% gradient-salience rank masking (`run_006`), 5% short (`24`-token single-line) self-generated anchors (`run_007`), and 5% long-horizon (`160`-token full CoT) self-generated anchors (`run_012`).
- **Metrics**: `OP`, `BWT`, `FWT`, `T3_GSM8K_Math` accuracy trajectory, and `HeldOut_Retention`.
- **Expected outcome**: Short 24-token self-anchors preserve `MMLU-mini` but cause Length Truncation Collapse on `T3_GSM8K_Math`; restoring full 160-token CoT self-anchors (`run_012`) eliminates the truncation collapse while preserving high held-out retention.
- **Baselines**: `mid_agso_lora` (`run_005`, `run_008`), `mid_agso_self_anchor` (`run_007`).
- **Dependencies**: `E02`.
