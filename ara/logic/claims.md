# ARA Level 2 Epistemic Claims Registry (`ara/logic/claims.md`)

## C01: Shared-Adapter Penalty Drift
- **Statement**: In single-shared-adapter continual LoRA ($\Delta W = BA$), applying a quadratic orthogonality penalty ($\lambda \|A U_{\text{hist}}\|_F^2$) directly to the active $A$ matrix causes Destructive Penalty Drift, actively erasing prior task features compared to post-backward gradient projection.
- **Status**: supported
- **Falsification criteria**: Penalty-based `o_lora` (`run_002`) achieves $\text{BWT} \ge \text{BWT}(\text{seq\_lora})$ or matches gradient-projection `T1` retention ($\ge 75\%$).
- **Proof**: `run_001`, `run_002`, `run_003`, `run_004`, `run_005`, `run_008`, `run_011`
- **Dependencies**: None
- **Tags**: [mechanistic, negative-result, shared-adapter]

## C02: Mid-Layer Localization & Factor Asymmetry (H1)
- **Statement**: Restricting orthogonal gradient projection of LoRA-$A$ to middle transformer layers (layers 8--21 of 28) while anchoring LoRA-$B$ ($\lambda_B=0.05$) reduces backward forgetting by $\ge 25\%$ relative to unconstrained sequential LoRA.
- **Status**: supported
- **Falsification criteria**: `asym_lora` (`run_003`) reduces $|\text{BWT}|$ by $< 25\%$ vs `seq_lora` (`run_001`).
- **Proof**: `run_001`, `run_003` (71.1% forgetting reduction: `-5.28% -> -1.53%`)
- **Dependencies**: `C01`
- **Tags**: [layer-asymmetry, factor-asymmetry, confirmatory]

## C03: Mid-Layer Alignment-Gated Selective Orthogonality & High-Threshold Outlier Gating (H2.1)
- **Statement**: Combining middle-layer localization (L8--21) with Alignment-Gated Selective Orthogonality ($\cos(-\nabla_A, u_j) < \tau$) and output-factor $B$ L2 anchoring ($\lambda_B \in [0.035, 0.05]$) consistently outperforms unconstrained sequential LoRA across random seeds (`seed=42, 1024`), while setting a permissive outlier threshold $\tau = -0.15$ (`run_011`) achieves global Pareto optimality (`OP = 74.38%`, `BWT = -0.42%` [92.1% forgetting reduction], `MMLU Retention = 100.00%`, `CCS = 87.10`).
- **Status**: supported
- **Falsification criteria**: `mid_agso_lora` fails to beat paired `seq_lora` in OP and CCS across `seed=42` and `seed=1024`, or $\tau$-ablation fails to improve over strict mid-layer orthogonality (`run_003`, `CCS = 86.03`).
- **Proof**: `run_001`, `run_003`, `run_004`, `run_005`, `run_008`, `run_009`, `run_010`, `run_011`
- **Dependencies**: `C01`, `C02`
- **Tags**: [core-method, agso-lora, multi-seed, ablation-verified]

## C04: Causal Proof of Short-Anchor Length Truncation Collapse (H4 & H4.1)
- **Statement**: Mixing 5% short (24-token, single-line) self-generated anchors into a continual stream containing Chain-of-Thought math reasoning (`run_007`) causes Length Truncation Collapse on GSM8K (`30.00%` final accuracy, `-17.50` pts post-T4 drop); restoring full multi-line 160-token CoT generation for math anchors (`run_012`) causally eliminates this collapse, restoring GSM8K to `47.50%` (`0.00` pts post-T4 drop, `+17.50` pts causal recovery).
- **Status**: supported (causally verified via isolating intervention `run_007` vs `run_012`)
- **Falsification criteria**: `run_012` (`mid_agso_long_anchor`, 160-token CoT anchors) fails to recover GSM8K accuracy above `40.0%`.
- **Proof**: `run_005`, `run_007`, `run_008`, `run_012`
- **Dependencies**: `C03`
- **Tags**: [negative-result, causal-ablation, self-anchoring, length-collapse]
