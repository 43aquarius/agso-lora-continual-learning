# Adversarial Reviewer Risk Assessment (Phase 2.7)

## Novelty Assessment
- **Honest Verdict**: `B-anchor` is a targeted specialization of L2-SP parameter regularization applied asymmetrically to LoRA-$B$ rather than a novel continual learning theory. Its standalone paper value rests on the **empirical discovery** that output-factor anchoring preserves parseable CoT answer extraction (`0.0%` total failure vs `30.0%`) in a high-conflict 6-task single-LoRA stream where mild 4-task benchmarks fail to differentiate methods, paired with honest negative ablations on cumulative-$A_t$ projection.

## Key Reviewer Risks & Mitigations
1. **Risk: Overstated novelty (`L2-SP` on $B$)**: *Mitigated* — explicitly framed as an asymmetric L2-SP specialization; no superiority claimed over unrun EWC/L2-SP/O-LoRA baselines.
2. **Risk: `seed=42` selection bias**: *Mitigated* — explicitly disclosed in Abstract & Limitations item 3.
3. **Risk: Single-model (`Qwen2.5-1.5B-Instruct`) & `n=3` sample size**: *Unresolved without new GPU runs (acknowledged in Limitations items 1 & 4)* — claims strictly bounded to this model, task order, and finite `n=3` replication.
4. **Risk: Missing $\Delta A_t$ causal control**: *Mitigated* — downgraded to evidence-consistent diagnostic hypothesis; incremental $\Delta A_t$ SVD listed as future work.
