# Paper Rewrite Change Log (`paper/agso_lora_paper.tex` & `.pdf`)

- **Previous PDF SHA-256 (stale 4-task draft)**: `916d4ff8664b95cad974aab438608725a26279a4c45522a711a241e6d175f94d`
- **New `.tex` SHA-256**: `8d74fbb614d2f0bcab958c57f46326f9af2eec45ec803ba71692c94988281318`
- **New Compiled `.pdf` SHA-256**: `04b6401c2d25ea30f4d688b8826b46e5350149f6962bf7ff8febc44a17d455ed` (6 pages, Letter, 284,011 bytes)

## Structural & Scientific Changes
1. **Narrative Shift**: Refocused title, abstract, and all 9 numbered sections onto **Output-Factor Parameter Anchoring (`B-anchor`, $\lambda_B=0.05$)** in 6-task single-LoRA continual learning, replacing the stale 4-task `mid_agso_lora` narrative.
2. **Main Results (Section 5)**: Populated strictly from the 9-run same-container 3-seed validation (`data/phase24_banchor_3seed_results/`), reporting `mean ± sample SD` and within-seed paired differences (`B-anchor 0.05` vs `seq_lora` and `B-anchor 0.005`), with explicit `n=3` finite-replication caveat.
3. **Honest Negative Ablations (Section 6)**: Documented the 4-task mild benchmark ceiling effect (`<0.5 pp` spread) and 6-task negative `A-projection` ablations (`raw` and `norm_cols` SVD) without omitting failed runs.
4. **Mechanism Analysis (Section 7)**: Separated scalar loss ratio, ratio of mean gradient norms, step-wise P50/mean ratios, near-$90^\circ$ gradient angle, and $12\times$--$24\times$ mid-layer `lora_B` drift suppression; traced `A-projection` failure to cumulative-$A_t$ collinear lock-in ($1\%$--$3\%$ novel direction retention).
5. **Bibliography Cleanup**: Removed 4 authorless 2026 preprints (`sasft2026`, `arxiv2603evolving`, `arxiv2610orthogonality`, `arxiv2610identifiable`), fixed author/DOI metadata for `iclr2025spurious` and `lu2025clora`, and added verified baselines `kirkpatrick2017ewc`, `lopezpaz2017gem`, and `li2018l2sp`.
