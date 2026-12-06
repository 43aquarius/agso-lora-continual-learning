# Phase 2.5.4-R1 — Kaggle T4 Minimal Real CUDA Pilot

- **Final Status**: `PASS_REAL_CUDA_MINIMAL_PILOT`
- **Kaggle Account**: `merivirrat`
- **Kaggle Kernel**: `merivirrat/agso-lora-phase-2-5-4-r1-minimal-cuda-pilot` (`enable_gpu=true`, `enable_internet=false`, `is_private=true`, `machine_shape=NvidiaTeslaT4`, `timeout=1200s`)
- **Hardware**: `2 × NVIDIA Tesla T4` (Driver `580.178.04`, CUDA `13.0`, PyTorch `2.11.0+cu130`)
- **Total Billed GPU Quota (v1 + v2)**: `168.244s` (`83.176s` v1 + `85.068s` v2, out of `21,600s` weekly allowance)

## Directory Layout

- `PHASE_2_5_4_R1_FINAL_REPORT.md` — Final audit report answering all 18 mandatory questions (Section 10) and disclosing both v1 and v2 runs transparently.
- `SHA256SUMS.txt` — Complete SHA-256 manifest covering every file in `temp_review_phase2/phase254_r1/` (including all `.log` files).
- `notebook/` — Original pushed v2 `.ipynb` and `kernel-metadata.json` (verbatim Phase 2.5.3-R1 `cpu_prototype/*.py` embedded & SHA-256 verified before import).
- `kaggle_outputs/` — Verbatim Version 2 outputs & raw Kaggle session log (`agso-lora-phase-2-5-4-r1-minimal-cuda-pilot.log`).
- `kaggle_pulled_notebook/` — Version 2 notebook & metadata pulled directly from Kaggle API (`kaggle kernels pull -m`).
- `kaggle_outputs_v1/` & `kaggle_pulled_notebook_v1/` — Preserved verbatim Version 1 raw evidence (`ERROR` due to 2 test-harness-only defects, zero candidate code changes).
- `evidence/` — Protection boundary, historical SHA-256 verification, Kaggle quota/run audit, and schema/integrity check JSONs.
- Top-level canonical v2 JSON / CSV / `.log` reports (`pilot_summary.json`, `device_report.json`, `environment_report.json`, `cpu_prototype_sha256_verification.json`, `scheme_a_validation.json`, `scheme_a_parameter_inventory.csv`, `real_cuda_train_step.json`, `real_cuda_rng_report.json`, `real_cuda_checkpoint_report.json`, `real_cuda_memory_report.json`, `real_cuda_memory.csv`, `real_cuda_fault_isolation.json`, `test_execution_manifest.csv`, `blocker_matrix.csv`, and all stage `.log` files).
