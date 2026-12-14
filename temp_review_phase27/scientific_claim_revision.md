# Scientific Claim Revision Summary (Phase 2.7 + Final Close-out)

1. **Title Revision**:
   - *Output-Factor Anchoring for Reducing Answer-Extraction Failure in Single-Adapter Continual Learning of Large Language Models*
2. **Task A — `B-anchor` vs. Classic `L2-SP` and `EWC`**:
   - Repositioned `B-anchor` as **prior-task snapshot anchoring on the LoRA output factor** ($B^{(l)}$ toward $B_{t-1}^{(l)}$), explicitly distinguishing its prior-task snapshot reference from classic L2-SP's pretrained-initialization reference ($W_0$) and EWC's diagonal Fisher-weighted penalty. No superiority claimed over unrun EWC, L2-SP, or O-LoRA baselines.
3. **Task B — Tightened Mechanism Causality**:
   - Replaced `"stabilizing the output readout geometry for CoT answer generation"` with `"The anchor substantially reduces the measured mid-layer squared drift of the LoRA output factor B by 12x–24x ..., alongside improved retention of parseable GSM8K answers; we do not claim direct measurement of full ΔW = BA function-space stability or establish sole causality."`
4. **Task C — Complete Dataset IDs, Splits, `MMLU-mini`, and Revision Boundary**:
   - Added exact Hugging Face dataset IDs, configs, and splits for all 6 tasks in Section 4.
   - Explicitly defined `MMLU-mini` as a study-constructed 160-example held-out subset sampled from `cais/mmlu` (`all`, `test` split) using `data_split_seed=42`.
   - Clarified that all three training seeds (`42, 1024, 2026`) share this single fixed `data_split_seed=42` split, and disclosed that `load_dataset` calls did not pin explicit Hugging Face `revision` hashes or log cache fingerprints.
5. **GSM8K Failure Mode & `A-projection` Boundaries**:
   - Maintained strict separation between `strict-format failure` (`71.2% -> 22.9%`) and `total answer-extraction failure` (`30.0% -> 0.0%`), `seed=42` exploratory screening disclosure, and single-seed `A-projection` causal downgrade.
