# ARA Level 2 Epistemic Claims Registry (`ara/logic/claims.md`)

## C01: Shared-Adapter Penalty Drift
- **Statement**: In single-shared-adapter continual LoRA ($\Delta W = BA$), applying a quadratic orthogonality penalty ($\lambda \|A U_{\text{hist}}\|_F^2$) directly to the active $A$ matrix causes Destructive Penalty Drift, actively erasing prior task features compared to post-backward gradient projection.
- **Status**: supported
- **Falsification criteria**: Penalty-based `o_lora` (`run_002`) achieves $\text{BWT} \ge \text{BWT}(\text{seq\_lora})$ or matches gradient-projection `T1` retention ($\ge 75\%$).
- **Proof**: `run_001`, `run_002`, `run_003`, `run_004`, `run_005`
- **Dependencies**: None
- **Tags**: [mechanistic, negative-result, shared-adapter]

## C02: Mid-Layer Localization & Factor Asymmetry (H1)
- **Statement**: Restricting orthogonal gradient projection of LoRA-$A$ to middle transformer layers (layers 8--21 of 28) while anchoring LoRA-$B$ reduces backward forgetting by $\ge 25\%$ relative to unconstrained sequential LoRA.
- **Status**: supported
- **Falsification criteria**: `asym_lora` (`run_003`) reduces $|\text{BWT}|$ by $< 25\%$ vs `seq_lora` (`run_001`).
- **Proof**: `run_001`, `run_003`
- **Dependencies**: `C01`
- **Tags**: [layer-asymmetry, factor-asymmetry, confirmatory]

## C03: Mid-Layer Alignment-Gated Selective Orthogonality (H2.1)
- **Statement**: Projecting mid-layer LoRA-$A$ gradients orthogonally only against historical basis directions with negative cosine alignment ($\cos(-\nabla_A, u_j) < \tau$) resolves the Orthogonality Dilemma, outperforming both sequential LoRA and strict full-layer/mid-layer orthogonality in overall continual accuracy (OP) and backward transfer (BWT).
- **Status**: supported (pending multi-seed & $\lambda_B$-matched ablation in Inner Loop 3: `run_008`--`run_011`)
- **Falsification criteria**: Under matched $\lambda_B=0.05$ and across multiple random seeds (`seed=42, 1024`), `mid_agso_lora` fails to outperform `seq_lora` in OP and BWT.
- **Proof**: `run_001`, `run_003`, `run_004`, `run_005` (+ pending `run_008`, `run_009`, `run_010`, `run_011`)
- **Dependencies**: `C01`, `C02`
- **Tags**: [core-method, agso-lora, confirmatory]

## C04: Short-Anchor Length Truncation Collapse (H4 -> H4.1)
- **Statement**: Mixing 5% short (24-token, single-line) self-generated anchors into a continual stream containing Chain-of-Thought math reasoning preserves 100% held-out MCQ retention but induces Length Truncation Collapse on GSM8K; extending anchor generation horizon to 160 tokens with full CoT preservation mitigates this collapse.
- **Status**: partially-supported (collapse observed in `run_007`; causal horizon fix under test in `run_012`)
- **Falsification criteria**: `run_012` (`mid_agso_long_anchor`, 160-token CoT anchors) still suffers GSM8K collapse ($\le 35\%$), which would falsify truncation length as the primary cause.
- **Proof**: `run_005`, `run_007` (+ pending `run_012`)
- **Dependencies**: `C03`
- **Tags**: [negative-result, causal-ablation, self-anchoring]
