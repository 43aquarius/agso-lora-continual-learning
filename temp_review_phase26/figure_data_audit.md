# Figure Data Audit (Phase 2.6)

All 3 manuscript figures were generated programmatically by `temp_review_phase26/generate_figures.py` directly from frozen Phase 2.4 CSV outputs (zero synthetic or illustrative curves) and visually inspected as rendered PNGs.

| Figure | PDF Path | PDF SHA-256 | Source CSVs | Visual Inspection |
|---|---|---|---|---|
| Fig 1 | `paper/figures/fig1_three_seed_main.pdf` | `69efa738e4e413e0d38ad697245d5b195c1e32518eba4fdab5181d93fb36b8ba` | `per_seed_metrics.csv`, `paired_diffs.csv` | PASS (0 overlaps) |
| Fig 2 | `paper/figures/fig2_task_forgetting_gsm8k.pdf` | `cec2894157a4b5b3c0bc46c6c9fc7da18accaa0c3d186dac6f9c7f6da870cec2` | `per_seed_metrics.csv` | PASS (0 overlaps) |
| Fig 3 | `paper/figures/fig3_mechanism_and_ablation.pdf` | `37557b9baf89e64e437cc712e3a4280968d1c7a913bfeb8c04c035759229fa61` | `metrics_summary.csv`, `svd_mode_comparison.csv`, `anchor_strength_comparison.csv`, `gradient_diagnostics_3seed.csv` | PASS (`norm_cols` & label offsets fixed) |
