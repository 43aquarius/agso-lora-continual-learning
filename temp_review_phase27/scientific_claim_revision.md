# Scientific Claim Revision Summary (Phase 2.7)

1. **Title Revision**:
   - Old: *Output-Factor Parameter Anchoring Prevents Format Collapse in Single-Adapter Continual Learning of Large Language Models*
   - New: *Output-Factor Anchoring for Reducing Answer-Extraction Failure in Single-Adapter Continual Learning of Large Language Models*
2. **GSM8K Failure Mode Distinction**:
   - Explicitly separates `strict-format failure` (missing `#### <answer>`: `71.2%` -> `22.9%`) from `total answer-extraction failure` (no parseable final number: `30.0%` -> `0.0%` across 3/3 seeds at `λB=0.05`, vs `14.6%` at `λB=0.005`).
   - Removed all claims implying complete elimination of strict format errors (`prevents/eliminates format collapse`).
3. **A-Projection Causal Downgrade**:
   - Renamed Section 7 subsection to *Evidence-Based Diagnosis of A-Projection Limitations ($s=42$ Single-Seed)*.
   - Clarified that cumulative-$A_t$ collinearity is consistent with observed `1%–3%` novel retention and `<0.5%` `R_removed`, but no controlled cumulative-$A_t$ vs. incremental-$\Delta A_t$ SVD experiment was run; $\Delta A_t$ SVD is positioned strictly as future work.
4. **B-Anchor Novelty Positioning**:
   - Framed explicitly as a structured specialization of L2-SP parameter regularization restricted to the LoRA output factor $B$ under fixed single-LoRA, zero-replay constraints—not a new continual learning theory.
