#!/usr/bin/env python3
"""
Generates corrected RFC-4180 production_training_callgraph.csv in phase251/
(NEVER modifies Phase 2.5.0 historical file!) and runs automated strict schema
validation across ALL CSV files in temp_review_phase2/phase251/.
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

P251 = Path(__file__).resolve().parents[1]
P250 = P251.parent / "phase250"

CALLGRAPH_HEADER = [
    "sequence",
    "source_file",
    "function",
    "current_behavior",
    "current_state_mutation",
    "proposed_m5_hook",
    "transaction_scope",
    "evidence",
    "risk",
]


def build_clean_callgraph_csv(out_path: Path) -> int:
    rows: List[Dict[str, str]] = [
        {
            "sequence": "1",
            "source_file": "src/run_kaggle_experiment.py",
            "function": "main (L76-120)",
            "current_behavior": "Loads model, PEFT, and SubspaceBank, then writes {run_id}_config.json; contains NO task training loop and NO optimizer.step().",
            "current_state_mutation": "Creates empty SubspaceBank and JSON config file.",
            "proposed_m5_hook": "NONE (must NOT be mistaken for the real M5 insertion site).",
            "transaction_scope": "OUTSIDE_TRANSACTION",
            "evidence": "src/run_kaggle_experiment.py:L76-120",
            "risk": "LOW (wrong insertion site would leave M5 unexecuted)",
        },
        {
            "sequence": "2",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "main (L568-605)",
            "current_behavior": "Loads 4 sequential tasks and MMLU-mini, iterates planned_runs (6 runs: run_013..run_018), saves results_loop4.json incrementally after each completed run.",
            "current_state_mutation": "Writes results_loop4.json and trajectory_loop4.csv (run-level only; no task/step weight checkpoint).",
            "proposed_m5_hook": "Catch FatalTransactionError at run boundary, record FATAL_ABORTED without swallowing exception.",
            "transaction_scope": "OUTSIDE_STEP_TRANSACTION",
            "evidence": "train_loop4.py:L568-590",
            "risk": "MEDIUM (L1-5 docstring and L602 log say '4 runs' while planned_runs has 6)",
        },
        {
            "sequence": "3",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "run_experiment (L355-370)",
            "current_behavior": "Calls set_seed(run_seed); loads tokenizer and base_model (torch.float16 on CUDA, torch.float32 on CPU); sets use_cache=False.",
            "current_state_mutation": "Initializes RNG (random, torch, cuda) and frozen base_model weights.",
            "proposed_m5_hook": "NONE (frozen base weights stay FP16 on CUDA / FP32 on CPU).",
            "transaction_scope": "OUTSIDE_STEP_TRANSACTION",
            "evidence": "train_loop4.py:L355-370",
            "risk": "LOW",
        },
        {
            "sequence": "4",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "run_experiment (L372-385)",
            "current_behavior": "Wraps base_model with get_peft_model(base_model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=[q_proj, v_proj, up_proj, down_proj], bias=none)); casts all requires_grad params to FP32.",
            "current_state_mutation": "Creates trainable FP32 LoRA A/B weights; base weights remain frozen.",
            "proposed_m5_hook": "Run discover_and_validate_peft_lora_pairs(model) to dynamically pair (mid_mods, non_mid_mods), assert all trainable params are FP32 LoRA A/B, and verify shapes against live model.config.",
            "transaction_scope": "RUN_INIT_READONLY",
            "evidence": "train_loop4.py:L372-385",
            "risk": "MEDIUM (depends on PEFT .lora_A./.lora_B. naming; real SmolLM2/Qwen dims verified at runtime)",
        },
        {
            "sequence": "5",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "run_experiment (L386-389)",
            "current_behavior": "Reads num_layers = getattr(model.config, 'num_hidden_layers', 28); initializes SubspaceBank(energy_threshold=0.95, max_basis_dim=64) and prev_b_snapshots={}.",
            "current_state_mutation": "Initializes historical subspace bank and B snapshot dict.",
            "proposed_m5_hook": "Initialize CPU-resident FactoredAnchorBank (width-2r FP64 anchors) and M5TransactionalStepManager(gamma=1.5, max_margin_shift_ratio=0.05, max_margin_iters=8, adamw_strategy='S1_KEEP_ORIGINAL').",
            "transaction_scope": "RUN_PERSISTENT_ACROSS_TASKS",
            "evidence": "train_loop4.py:L386-389",
            "risk": "HIGH (SubspaceBank stores only A bases and prev_b_snapshots overwrites each task; FactoredAnchorBank is required alongside them)",
        },
        {
            "sequence": "6",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "run_experiment (L391-400)",
            "current_behavior": "Runs zero-shot baseline evaluation across 4 tasks plus MMLU-mini before training.",
            "current_state_mutation": "Calls model.eval(); no weight updates.",
            "proposed_m5_hook": "NONE (persist zero_shot_acc, zero_shot_free, ho_init, ho_init_free in Task checkpoints).",
            "transaction_scope": "OUTSIDE_STEP_TRANSACTION",
            "evidence": "train_loop4.py:L391-400",
            "risk": "LOW",
        },
        {
            "sequence": "7",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "run_experiment (L406-411)",
            "current_behavior": "Starts task loop; collects trainable_params; constructs a fresh AdamW(trainable_params, lr=2e-4, weight_decay=0.01) for every task.",
            "current_state_mutation": "Resets all AdamW states (opt.state[p] is empty on step 0 of each task).",
            "proposed_m5_hook": "Snapshot task-start endpoint weights (task_start_B, task_start_A) for mid-layer modules (~22.09 MiB FP32 / 44.19 MiB FP64 on Qwen2.5-1.5B); keep FactoredAnchorBank and SubspaceBank intact across tasks.",
            "transaction_scope": "TASK_BOUNDARY",
            "evidence": "train_loop4.py:L406-411",
            "risk": "MEDIUM (opt.state[p] is None on first step; rollback must pop(p) cleanly)",
        },
        {
            "sequence": "8",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "run_experiment (L412-434)",
            "current_behavior": "For mid_agso_long_anchor when t_idx > 0, generates up to 20 self-anchor replay examples and appends them to train_data (400 -> 420 samples).",
            "current_state_mutation": "Temporarily toggles eval/train; extends train_data and consumes RNG.",
            "proposed_m5_hook": "NONE (note: 420 samples with batch_size=4 gives 105 micro-batches, leaving a 1-micro-batch tail window).",
            "transaction_scope": "TASK_BOUNDARY",
            "evidence": "train_loop4.py:L412-434",
            "risk": "LOW (tail micro-batch scaling handled in sequence 13/14)",
        },
        {
            "sequence": "9",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "run_experiment (L435-439)",
            "current_behavior": "Computes total_steps = ceil(len(train_data)/(4*4))*2 (50 steps for 400 samples); creates get_cosine_schedule_with_warmup(warmup=max(2, total_steps//10)); calls optimizer.zero_grad() (PyTorch default set_to_none=True).",
            "current_state_mutation": "Initializes scheduler (step 0 lr=0.0); clears parameter grads to None.",
            "proposed_m5_hook": "Use explicit optimizer.zero_grad(set_to_none=True); step 0 lr=0.0 handled by exact np.array_equal zero-update guard in M5.",
            "transaction_scope": "TASK_BOUNDARY",
            "evidence": "train_loop4.py:L435-439",
            "risk": "MEDIUM (LambdaLR.load_state_dict does not restore optimizer.param_groups lr; rollback must restore pg_lrs explicitly)",
        },
        {
            "sequence": "10",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "run_experiment (L441-460)",
            "current_behavior": "Iterates epochs with deterministic shuffle Random(run_seed + t_idx*100 + epoch); tokenizes micro-batches (BATCH_SIZE=4, MAX_LEN=384) onto device.",
            "current_state_mutation": "Consumes local shuffle RNG; allocates batch tensors.",
            "proposed_m5_hook": "Record (t_idx, epoch, b_start, opt_step_idx) telemetry for audit logging and failure localization.",
            "transaction_scope": "MICRO_BATCH_LOOP",
            "evidence": "train_loop4.py:L441-460",
            "risk": "LOW",
        },
        {
            "sequence": "11",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "run_experiment (L462-476)",
            "current_behavior": "Runs forward under torch.amp.autocast('cuda', dtype=torch.float16), casts loss = out.loss.float(); when t_idx > 0 adds lam_b * sum((p - prev_b)^2) over ALL trainable lora_B (not just mid-layer).",
            "current_state_mutation": "Builds autograd graph; consumes dropout RNG; does not mutate weights.",
            "proposed_m5_hook": "Keep b_reg configurable for 3-way interaction testing (pure M5 vs b_reg+M5 vs agso+b_reg+M5); note b_reg spans all 112/96 lora_B modules.",
            "transaction_scope": "MICRO_BATCH_LOOP",
            "evidence": "train_loop4.py:L462-476",
            "risk": "HIGH (coupling between b_reg and M5 evaluated in Phase 2.5.1 CPU prototype)",
        },
        {
            "sequence": "12",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "run_experiment (L477-480)",
            "current_behavior": "Checks torch.isnan(loss) or torch.isinf(loss); sets nan_detected=True and breaks out of the epoch batch loop WITHOUT calling optimizer.zero_grad().",
            "current_state_mutation": "BUG: leaves stale accumulated micro-batch gradients attached to parameters across epoch boundary.",
            "proposed_m5_hook": "Prototype fix: call optimizer.zero_grad(set_to_none=True) immediately before breaking on NaN/Inf loss.",
            "transaction_scope": "MICRO_BATCH_ERROR_PATH",
            "evidence": "train_loop4.py:L477-480",
            "risk": "HIGH (cross-epoch stale gradient leak if unpatched)",
        },
        {
            "sequence": "13",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "run_experiment (L482-485)",
            "current_behavior": "Calls (loss / GRAD_ACCUM).backward() with NO GradScaler; increments step_acc. Always divides by GRAD_ACCUM=4 even on shorter tail windows.",
            "current_state_mutation": "Accumulates FP32 .grad on trainable LoRA parameters.",
            "proposed_m5_hook": "Keep Scheme A (no GradScaler); prototype divides by actual_window_len (1..4) on final partial window instead of unconditional 4.",
            "transaction_scope": "MICRO_BATCH_LOOP",
            "evidence": "train_loop4.py:L482-485",
            "risk": "MEDIUM (4x tail under-scaling on 420-sample anchor runs; CUDA FP16->FP32 grad floor needs GPU Pilot)",
        },
        {
            "sequence": "14",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "run_experiment (L486-500)",
            "current_behavior": "On step_acc % GRAD_ACCUM == 0 or last micro-batch: applies bank.project_grad_agso(tau=agso_tau) to mid-layer lora_A.grad. L493 checks method=='mid_agso_salience_topk' inside incompatible outer if.",
            "current_state_mutation": "Replaces p.grad on mid-layer lora_A parameters.",
            "proposed_m5_hook": "Run as pre_step_grad_fn inside M5TransactionalStepManager.execute_step(); flag L493 dead code (keep production untouched).",
            "transaction_scope": "PRE_STEP_PREPARE",
            "evidence": "train_loop4.py:L486-500",
            "risk": "MEDIUM (L493 unreachable dead code; agso+M5 interaction tested in Phase 2.5.1)",
        },
        {
            "sequence": "15",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "run_experiment (L501)",
            "current_behavior": "Applies torch.nn.utils.clip_grad_norm_(trainable_params, 1.0) jointly across all trainable LoRA parameters.",
            "current_state_mutation": "Rescales p.grad in place for all trainable parameters.",
            "proposed_m5_hook": "Immediately after L501 and before L502: PREPARE (check healthy lock) -> SNAPSHOT all 112/96 modules (B, A, AdamW state) + scheduler state + pg_lrs (+ optional scaler state) to CPU RAM.",
            "transaction_scope": "TX_SNAPSHOT_START",
            "evidence": "train_loop4.py:L501",
            "risk": "HIGH (snapshot must precede optimizer.step())",
        },
        {
            "sequence": "16",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "run_experiment (L502)",
            "current_behavior": "Calls optimizer.step() updating all trainable LoRA A/B weights and AdamW state (step, exp_avg, exp_avg_sq).",
            "current_state_mutation": "Mutates all 112/96 LoRA weights and opt.state[p].",
            "proposed_m5_hook": "Execute inside try block; if optimizer.step() raises, perform whole-step atomic rollback and do NOT advance scheduler.",
            "transaction_scope": "TX_CRITICAL_SECTION",
            "evidence": "train_loop4.py:L502",
            "risk": "CRITICAL (sole valid M5 insertion boundary is immediately after L502)",
        },
        {
            "sequence": "17",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "run_experiment (L502.5 - proposed hook)",
            "current_behavior": "Not present in current production source.",
            "current_state_mutation": "Proposed: mutates activated mid-layer lora_A (FP32) and optionally exp_avg (S3c/S3f only; never exp_avg_sq); restores failing modules bit-exact.",
            "proposed_m5_hook": "Per mid-layer module: factored_m5_solve_certified(gamma=1.5, cap=0.05, max_iter=8) -> FP32 writeback -> authoritative readback -> unchanged postcheck_diag -> optional AdamW sync. On single-module rollback failure (TX7 fix): best-effort restore all remaining N-1 modules + scheduler + pg_lrs + scaler, then latch FATAL_CORRUPTED.",
            "transaction_scope": "TX_CRITICAL_SECTION",
            "evidence": "Phase 2.4.1-2.5.1 design",
            "risk": "CRITICAL (must never construct dense d_out x d_in matrices)",
        },
        {
            "sequence": "18",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "run_experiment (L503)",
            "current_behavior": "Calls scheduler.step() unconditionally after optimizer.step().",
            "current_state_mutation": "Advances scheduler.last_epoch and optimizer.param_groups[0]['lr'].",
            "proposed_m5_hook": "Advance scheduler.step() (and optional future scaler.update()) ONLY if at least one trainable module remains committed (even if 56/56 mid-layer rolled back while non-mid committed). On full-step rollback or all-modules-restored, do NOT advance.",
            "transaction_scope": "TX_COMMIT_BARRIER",
            "evidence": "train_loop4.py:L503",
            "risk": "HIGH (if scheduler.step() raises, roll back entire step atomically)",
        },
        {
            "sequence": "19",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "run_experiment (L504)",
            "current_behavior": "Calls optimizer.zero_grad() (note: PyTorch's current default is set_to_none=True, freeing grad tensors to None rather than filling with zeros).",
            "current_state_mutation": "Clears parameter .grad to None (under PyTorch default set_to_none=True).",
            "proposed_m5_hook": "Move into whole-step finally: block as explicit optimizer.zero_grad(set_to_none=True) so grads are cleared even on KeyboardInterrupt, SystemExit, or FATAL_CORRUPTED.",
            "transaction_scope": "TX_FINALLY_CLEANUP",
            "evidence": "train_loop4.py:L504",
            "risk": "MEDIUM (corrected Phase 2.5.0 inaccurate description of default zero_grad behavior)",
        },
        {
            "sequence": "20",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "run_experiment (L510-516)",
            "current_behavior": "At task end, updates SubspaceBank.update_from_lora_a(n, p) for mid-layer lora_A (SVD on concatenated [U_hist, A^T]) and overwrites prev_b_snapshots[n] for ALL lora_B.",
            "current_state_mutation": "Updates historical A basis (history-dependent) and single-slot prev_b_snapshots.",
            "proposed_m5_hook": "Build exact width-2r anchor H_t = [B_end, B_start][A_end; -A_start] (FP64, CPU) per mid-layer module and append to FactoredAnchorBank; atomically write Task-boundary checkpoint including SubspaceBank.bases, FactoredAnchorBank, adapter_state, metrics, metadata, and optional RNG.",
            "transaction_scope": "TASK_END_ANCHOR_COMMIT",
            "evidence": "train_loop4.py:L510-516",
            "risk": "HIGH (SubspaceBank.bases CANNOT be rebuilt from final LoRA A alone)",
        },
        {
            "sequence": "21",
            "source_file": "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py",
            "function": "run_experiment (L518-565)",
            "current_behavior": "Evaluates all 4 tasks after each task, runs final MMLU-mini probe, builds result dict, frees model/base_model via del + gc.collect() + empty_cache().",
            "current_state_mutation": "Appends to acc_matrix/free_matrix; releases GPU VRAM.",
            "proposed_m5_hook": "Append M5 telemetry summary fields (activation rate, rollbacks, FAIL_POSTCAST, cap rejections, max margin_shift, tx states) while keeping all locked metric fields unchanged.",
            "transaction_scope": "OUTSIDE_STEP_TRANSACTION",
            "evidence": "train_loop4.py:L518-565",
            "risk": "LOW",
        },
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CALLGRAPH_HEADER, quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def validate_single_csv(path: Path) -> Dict[str, Any]:
    with open(path, "r", newline="", encoding="utf-8") as f:
        raw_rows = list(csv.reader(f))
    if not raw_rows:
        return {"file": path.name, "pass": False, "error": "empty file"}
    header = raw_rows[0]
    n_cols = len(header)
    bad_len_rows = [
        {"row_idx_1based": i, "got_cols": len(r), "expected_cols": n_cols}
        for i, r in enumerate(raw_rows[1:], start=1)
        if len(r) != n_cols
    ]
    with open(path, "r", newline="", encoding="utf-8") as f:
        dr = list(csv.DictReader(f))
    extra_key_rows = [i for i, d in enumerate(dr, start=1) if None in d]
    missing_val_rows = [i for i, d in enumerate(dr, start=1) if any(v is None for v in d.values())]
    empty_header = any(not h.strip() for h in header)
    dup_header = len(set(header)) != len(header)
    passed = bool(
        not bad_len_rows
        and not extra_key_rows
        and not missing_val_rows
        and not empty_header
        and not dup_header
        and len(dr) == len(raw_rows) - 1
    )
    return {
        "file": path.name,
        "header_cols": n_cols,
        "data_rows": len(raw_rows) - 1,
        "bad_column_count_rows": len(bad_len_rows),
        "bad_row_samples": bad_len_rows[:5],
        "dictreader_extra_none_key_rows": len(extra_key_rows),
        "dictreader_missing_none_val_rows": len(missing_val_rows),
        "duplicate_headers": dup_header,
        "empty_headers": empty_header,
        "pass": passed,
    }


def validate_all_phase251_csvs(out_json: Path) -> Dict[str, Any]:
    results = []
    for p in sorted(P251.glob("*.csv")):
        results.append(validate_single_csv(p))
    p250_cg = P250 / "production_training_callgraph.csv"
    p250_audit = validate_single_csv(p250_cg) if p250_cg.exists() else None
    payload = {
        "phase251_csv_count": len(results),
        "all_phase251_csvs_pass": all(r["pass"] for r in results) and len(results) > 0,
        "phase251_results": results,
        "phase250_historical_callgraph_readonly_check": p250_audit,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return payload


if __name__ == "__main__":
    n = build_clean_callgraph_csv(P251 / "production_training_callgraph.csv")
    rep = validate_all_phase251_csvs(P251 / "csv_schema_validation.json")
    print(f"[CSV] Built production_training_callgraph.csv ({n} rows); validated {rep['phase251_csv_count']} CSVs; all_pass={rep['all_phase251_csvs_pass']}")
