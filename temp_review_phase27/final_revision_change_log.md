# Final Revision Change Log (Phase 2.7)

- **Updated Files**: `paper/agso_lora_paper.tex` (`6c24140284286e9491673224366d489d9baf6f0f159c4bb6a5d517309fe44fca`), `paper/agso_lora_paper.pdf` (`7e570a2ced6ba1c1c1a6792771f533b8a82119195903d3053fa45cb91a7508c2`), `paper/figures/fig2_task_forgetting_gsm8k.pdf` (`5c94b36b75e46d73e899314f57041d347e6cff417a4b2f5de5d438541e29fed6`)
- **Key Edits**:
  1. Revised title & `pdftitle` to *Output-Factor Anchoring for Reducing Answer-Extraction Failure in Single-Adapter Continual Learning of Large Language Models*.
  2. Replaced `same-container` and `confirmatory` wording with *three-seed replication study with three matched execution batches (nine runs in total)*.
  3. Disclosed `seed=42` exploratory screening participation in Abstract and Limitations item 3.
  4. Separated `strict-format failure` (`71.2%` -> `22.9%`) from `total answer-extraction failure` (`30.0%` -> `0.0%`) across Abstract, Sec 1, Sec 5, Sec 9, and Fig 2(b).
  5. Downgraded `Root Cause of A-Projection Failure` to *Evidence-Based Diagnosis of A-Projection Limitations ($s=42$ Single-Seed)*, explicitly noting absence of a cumulative-$A_t$ vs. incremental-$\Delta A_t$ SVD control.
  6. Repositioned `B-anchor` as an asymmetric L2-SP specialization on LoRA-$B$ and disclaimed unrun EWC/L2-SP/O-LoRA comparisons.
  7. Added explicit author/affiliation placeholders, Keywords, and Declarations section.
