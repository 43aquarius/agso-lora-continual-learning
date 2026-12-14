# Experimental Design Wording Audit (Phase 2.7)

## 1. Three-Seed Execution Structure (`data/phase24_banchor_3seed_results/run_manifest.json`)
- **Batch 1 (`seed=42`)**: Kaggle kernel `merivirrat/agso-lora-phase-2-4-b-anchor-3-seed-s42` (`seq_lora`, `B-anchor λB=0.05`, `B-anchor λB=0.005`; 87.72 GPU-min)
- **Batch 2 (`seed=1024`)**: Kaggle kernel `merivirrat/agso-lora-phase-2-4-b-anchor-3-seed-s1024` (`seq_lora`, `B-anchor λB=0.05`, `B-anchor λB=0.005`; 88.13 GPU-min)
- **Batch 3 (`seed=2026`)**: Kaggle kernel `merivirrat/agso-lora-phase-2-4-b-anchor-3-seed-s2026` (`seq_lora`, `B-anchor λB=0.05`, `B-anchor λB=0.005`; 89.85 GPU-min)
- **Total**: 9 fresh runs across **three matched execution batches** under the identical frozen protocol (`265.70` GPU-min = `4.4283` GPU-h), NOT a single persistent container instance.

## 2. `seed=42` Exploratory Screening Bias Disclosure
- `seed=42` was previously used in exploratory screening (`data/phase24_ablation_screen/` and `data/phase24_mechanism_validation/`) to identify `B-anchor (λB=0.05)` as a candidate.
- Although all three `seed=42` conditions were retrained from scratch in the 3-seed study, candidate selection is not strictly independent of `seed=42`.
- `seed=1024` and `seed=2026` provide independent-seed replication.

## 3. Before -> After Wording Revisions
- `9-run same-container validation` -> `three-seed replication study with three matched execution batches (nine runs in total)`
- `3-Seed Confirmatory Validation` -> `Three-Seed Replication Study`
- Added explicit Limitations item 3 disclosing `seed=42` exploratory screening bias.
