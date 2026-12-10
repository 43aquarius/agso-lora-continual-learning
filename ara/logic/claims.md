# ARA Level 2 Epistemic Claims Registry (`ara/logic/claims.md`)

> Calibrated in Phase 2.3 Pre-Freeze Audit (`exp/phase-2-3-freeze`): aligns claim statuses with `AGSO_CLAIM_EVIDENCE_MATRIX.md` and `PHASE_2_3_PREREGISTRATION.md`.

## C01: Shared-Adapter Penalty Drift (`O-LoRA-Shared`)
- **Statement**: In single-shared-adapter continual LoRA ($\Delta W = BA$), applying a quadratic orthogonality penalty ($\lambda \|A U_{\text{hist}}\|_F^2$) directly to the active shared $A$ matrix (`O-LoRA-Shared`, `run_002`, distinct from original multi-branch O-LoRA) causes Destructive Penalty Drift (`OP=61.04%`, `BWT=-15.97%`), actively erasing prior task features compared to post-backward gradient projection.
- **Status**: supported (scoped to single-shared-adapter penalty; fair multi-branch O-LoRA baseline scheduled in Phase 2.3 WP5)
- **Falsification criteria**: `O-LoRA-Shared` (`run_002`) achieves $\text{BWT} \ge \text{BWT}(\text{seq\_lora})$ or matches gradient-projection `T1` retention ($\ge 75\%$).
- **Proof**: `run_001`, `run_002`, `run_003`, `run_004`, `run_005`, `run_008`, `run_011`
- **Dependencies**: None
- **Tags**: [mechanistic, negative-result, shared-adapter]

## C02: Mid-Layer Localization & Factor Asymmetry (H1)
- **Statement**: Combining middle-layer LoRA-$A$ strict orthogonal gradient projection ($\tau = +\infty$ under $c_{i,j} < \tau$, layers 8--21 of 28) with output-factor $B$ L2 anchoring ($\lambda_B=0.05$) reduces backward forgetting on seed 42 (`-5.28% -> -1.53%`, 71.1% reduction) relative to unconstrained sequential LoRA.
- **Status**: partially_supported (confounded: `b_anchor_only` vs `a_proj_only` and matched-$\lambda_B$ layer-scope controls pending in Phase 2.3 WP1/WP2)
- **Falsification criteria**: Under matched $\lambda_B=0.05$ in Phase 2.3 WP2, middle-layer projection fails to outperform `All` / `Shallow` / `Deep` layer scopes or `b_anchor_only`.
- **Proof**: `run_001`, `run_003`, `run_013` (partial seed-42 evidence; cross-version confound noted)
- **Dependencies**: `C01`
- **Tags**: [layer-asymmetry, factor-asymmetry, phase23-pending]

## C03: Mid-Layer Alignment-Gated Selective Orthogonality ($\tau=-0.15$) vs. Output-Factor $B$-Anchor Dominance (H2.1)
- **Statement**: Across 3 seeds (`42, 1024, 2026`) on `Qwen2.5-1.5B-Instruct`, `mid_agso_lora` ($\tau=-0.15, \lambda_B=0.05$) yields mean $\text{OP} = 72.61\% \pm 2.71\%$ vs. `seq_lora` $70.83\% \pm 1.88\%$ (sample std; paired $\Delta\text{OP} = +1.78 \pm 1.75$ pp, two-sided paired $t=1.76, df=2, p \approx 0.22$, not yet statistically significant). On seed 42, `b_anchor_only` (`run_013`) accounts for 83.2% of the observed OP gain (`73.75%` vs `74.38%`) and 79.4% of CCS gain (`86.38` vs `87.10`), while BWT reverses on seeds 1024 and 2026 (`-8.05%` vs `-6.53%`; `-3.61%` vs `-2.50%`).
- **Status**: contested_pending_wp1 (requires same-version 3-seed $2\times 2$ factorial verification in Phase 2.3 WP1 and $R_{\text{removed}}$ telemetry)
- **Falsification criteria**: In same-version Phase 2.3 WP1, `mid_agso_lora` shows no consistent additive gain over `b_anchor_only` or fails to reach significance over `seq_lora` (triggers Outer Loop PIVOT to $B$-anchor dominance narrative).
- **Proof**: `run_001`, `run_008`, `run_009`, `run_010`, `run_011`, `run_013`, `run_014`, `run_015`, `run_016`
- **Dependencies**: `C01`, `C02`
- **Tags**: [core-method, agso-lora, multi-seed, phase23-wp1-gate]

## C04: Short-Anchor GSM8K Performance Degradation & 160-Token Recovery (H4 & H4.1)
- **Statement**: Mixing 5% short (24-token, single-line) self-generated anchors into a continual stream containing Chain-of-Thought math reasoning (`run_007`) degrades GSM8K accuracy to `30.00%` (`-17.50` pts post-T4 drop); extending math anchors to 160 tokens (`run_012`) recovers GSM8K to `47.50%` (`+17.50` pts recovery, `0.00` pts post-T4 drop). Raw generated text and strict `####` format-parse failure rates were not logged in Loops 2–3, so mechanistic format-collapse attribution is deferred to Phase 2.3 WP5.
- **Status**: supported_scoped (accuracy degradation & recovery verified; format-parse failure rate logging pending Phase 2.3 WP5)
- **Falsification criteria**: Phase 2.3 WP5 full-text logging shows no increase in `strict_hash_failure_rate` or `total_extraction_failure_rate` under 24-token anchors.
- **Proof**: `run_005`, `run_007`, `run_008`, `run_012`
- **Dependencies**: `C03`
- **Tags**: [negative-result, causal-ablation, self-anchoring, format-logging-pending]

## C05: Preliminary Cross-Architecture Transfer (`SmolLM2-1.7B-Instruct`)
- **Statement**: On the 24-layer `LlamaForCausalLM` backbone (`SmolLM2-1.7B-Instruct`, seed 42 only, mid-layers 7–18), `mid_agso_lora` (`run_018`) improves OP (`64.38% -> 65.62%`), BWT (`-3.47% -> +2.36%`), T1 Finance (`66.67% -> 79.17%`), and CCS (`81.49 -> 83.28`) over `seq_lora` (`run_017`), while T3 GSM8K decreases (`45.00% -> 37.50%`).
- **Status**: preliminary_single_seed (multi-seed and `b_anchor_only` / `a_proj_only` controls pending in Phase 2.3 WP4)
- **Falsification criteria**: Phase 2.3 WP4 3-seed SmolLM2 evaluation fails to replicate OP/CCS gains or shows systematic GSM8K degradation without `b_anchor_only` separation.
- **Proof**: `run_017`, `run_018`
- **Dependencies**: `C03`
- **Tags**: [cross-architecture, preliminary, phase23-wp4-pending]
