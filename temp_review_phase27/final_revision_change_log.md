# Final Revision Change Log (Phase 2.7 + Final Close-out)

- **Updated Files**: `paper/agso_lora_paper.tex` (`25750a3beba1636ad8e8ccef23c4494dc7a534b4e15119dd88d8b51734268fd5`), `paper/agso_lora_paper.pdf` (`cac12396f03bd5854c6617a08c3d68bc83b9bbdf577223eef16aeb87ce46d276`), `temp_review_phase27/target_journal_requirements.md`, `temp_review_phase27/scientific_claim_revision.md`, `temp_review_phase27/final_revision_change_log.md`, `temp_review_phase27/final_submission_readiness.md`, `temp_review_phase27/SHA256SUMS.txt`.
- **Close-out Surgical Edits**:
  1. Corrected `B-anchor` vs. classic `L2-SP` ($W_0$ reference) and `EWC` (Fisher-weighted) conceptual distinction in Abstract, Sec 1, Sec 2, and Sec 9.
  2. Tightened Sec 7 mechanism sentence to report measured `lora_B` drift reduction alongside improved parseable `GSM8K` retention without claiming full $\Delta W = BA$ output-geometry proof or sole causality.
  3. Added all 6 Hugging Face dataset IDs/configs/splits, explicit `MMLU-mini` construction (`cais/mmlu`, `all/test`, `data_split_seed=42`, 160 samples), shared split clarification, and unpinned dataset `revision` disclosure in Sec 4.
  4. Corrected `target_journal_requirements.md` to separate KAIS initial submission (`article` allowed) vs. post-acceptance formatting (`sn-jnl.cls` / accepted-paper refs) with verified 2026-12-13 URLs and scope-fit risk note.
