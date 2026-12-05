"""
Standalone CPU Task Training Loop mirroring train_loop4.py (Phase 2.5.1-R1 remediations):
  - Fix 3: Task-start A/B endpoint snapshots saved in native FP32 (.detach().cpu().clone())
    by default (matching the 22.09375 MiB budget), promoted to FP64 per-module ONLY when
    constructing the width-2r FactoredAnchor. Optional legacy float64 mode kept strictly
    for bit-exact equivalence verification.
  - Fix 4: Fail-closed handling of normal RuntimeError CLEAN_STEP_ROLLBACK inside Trainer:
    raises RecoverableStepAbort instead of silently skipping failed batches! Does NOT
    advance opt_step, consume next batch, mutate banks, or write a Task-completion ckpt.
  - Fix 5: Real test-only loss_fault_injector & pre_step_inspect_hook inside run_single_task()
    for authentic NaN/Inf fail-closed (NonFiniteLossAbort) & 420-sample tail window tests.
  - Strict MiB unit naming (tracemalloc_peak_mib, never mixing MB and MiB).
"""

import math
import random
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
from transformers import get_cosine_schedule_with_warmup

from .adamw_sync import compute_zero_grad_predicted_drift_fp32
from .checkpoint import SYNTHETIC_OFFLINE_REVISION, save_task_checkpoint, validate_model_identity_policy
from .m5_math import (
    DEFAULT_MARGIN_GAMMA,
    DEFAULT_MAX_MARGIN_ITERS,
    DEFAULT_MAX_MARGIN_SHIFT_RATIO,
    FactoredAnchorBank,
    SubspaceBank,
)
from .model_adapter import TARGET_MODULES, is_mid_layer
from .tx_manager import M5TransactionalStepManager, is_state_all_finite


class RecoverableStepAbort(RuntimeError):
    """
    Raised by run_single_task() when a full optimizer step aborts cleanly
    (CLEAN_STEP_ROLLBACK / aborted_error) so the failed batch is NEVER silently skipped.
    Caller must reload the most recent Task-boundary checkpoint and re-run the Task.
    """

    def __init__(
        self,
        message: str,
        *,
        task_idx: int,
        epoch: int,
        opt_steps_completed: int,
        window_idx: int,
        micro_batches_processed: int,
        tx_state: str,
        aborted_error: Optional[str],
        scheduler_last_epoch: Optional[int] = None,
        scheduler_lr: Optional[float] = None,
    ):
        super().__init__(message)
        self.task_idx = int(task_idx)
        self.epoch = int(epoch)
        self.opt_steps_completed = int(opt_steps_completed)
        self.window_idx = int(window_idx)
        self.micro_batches_processed = int(micro_batches_processed)
        self.tx_state = str(tx_state)
        self.aborted_error = aborted_error
        self.scheduler_last_epoch = scheduler_last_epoch
        self.scheduler_lr = scheduler_lr


class NonFiniteLossAbort(RecoverableStepAbort):
    """Raised fail-closed when NaN or Inf loss is encountered inside run_single_task()."""


@dataclass
class PrototypeRunConfig:
    run_id: str = "proto_run"
    method: str = "agso_b_reg_m5"
    seed: int = 42
    data_seed: int = 1000
    n_tasks: int = 4
    samples_per_task: int = 400       # 400 samples, batch=4, accum=4, epochs=2 -> 50 opt steps/task
    epochs: int = 2
    batch_size: int = 4
    grad_accum: int = 4
    seq_len: int = 12
    vocab_size: int = 128
    lr: float = 2e-4
    weight_decay: float = 0.01
    clip_grad_norm: float = 1.0
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lambda_b: float = 0.05
    agso_tau: float = -0.15
    use_b_reg: bool = True
    use_agso_grad_proj: bool = True
    use_m5: bool = True
    adamw_strategy: str = "S1_KEEP_ORIGINAL"
    margin_gamma: float = DEFAULT_MARGIN_GAMMA
    max_margin_shift_ratio: Optional[float] = DEFAULT_MAX_MARGIN_SHIFT_RATIO
    max_margin_iters: int = DEFAULT_MAX_MARGIN_ITERS
    fix_tail_accum_scaling: bool = True
    fix_nan_grad_leak: bool = True
    nan_fail_closed: bool = True
    abort_on_clean_step_rollback: bool = True
    task_start_snapshot_dtype: str = "float32"   # Fix 3: native FP32 matching 22.09375 MiB budget
    rng_mode: str = "full_rng_saved"
    model_name: str = "synthetic_tiny_qwen2"
    model_revision: str = SYNTHETIC_OFFLINE_REVISION
    include_base_fingerprint: bool = False
    step_seed_deterministic: bool = True
    track_tracemalloc: bool = False


def make_synthetic_tasks(
    n_tasks: int = 4,
    samples_per_task: int = 400,
    seq_len: int = 12,
    vocab_size: int = 128,
    data_seed: int = 1000,
) -> List[Dict[str, Any]]:
    """Disjoint-band synthetic token tasks to induce genuine cross-task conflict (zero external data)."""
    g = torch.Generator().manual_seed(data_seed)
    tasks = []
    band = max(16, vocab_size // max(1, n_tasks))
    for t_idx in range(n_tasks):
        lo = min(vocab_size - 16, t_idx * (vocab_size - 24) // max(1, n_tasks - 1)) if n_tasks > 1 else 0
        hi = min(vocab_size, lo + max(24, band + 8))
        data = [torch.randint(lo, hi, (seq_len,), generator=g) for _ in range(samples_per_task)]
        eval_data = [torch.randint(lo, hi, (seq_len,), generator=g) for _ in range(8)]
        tasks.append({"name": f"T{t_idx}_Synth_{lo}_{hi}", "train": data, "eval": eval_data})
    return tasks


@torch.no_grad()
def eval_synthetic_nll(model: torch.nn.Module, eval_samples: List[torch.Tensor]) -> float:
    was_train = model.training
    model.eval()
    batch = torch.stack(eval_samples, dim=0)
    loss = float(model(input_ids=batch, labels=batch).loss.item())
    if was_train:
        model.train()
    return round(loss, 5)


def run_single_task(
    *,
    model: torch.nn.Module,
    mid_mods: List[Dict[str, Any]],
    non_mid_mods: List[Dict[str, Any]],
    all_trainable: List[torch.nn.Parameter],
    anchor_bank: FactoredAnchorBank,
    subspace_bank: SubspaceBank,
    prev_b_snapshots: Dict[str, torch.Tensor],
    task: Dict[str, Any],
    t_idx: int,
    cfg: PrototypeRunConfig,
    tx_mgr: M5TransactionalStepManager,
    max_opt_steps: Optional[int] = None,
    step_fault_injector: Optional[Callable[[int], Dict[str, Any]]] = None,
    loss_fault_injector: Optional[Callable[[int, int, int, torch.Tensor], torch.Tensor]] = None,
    pre_step_inspect_hook: Optional[Callable[[Dict[str, Any]], None]] = None,
    measure_pred_drift: bool = False,
) -> Dict[str, Any]:
    """Runs one complete Task mirroring train_loop4.py L406-516 with R1 fail-closed fixes."""
    model.train()
    num_layers = int(model.config.num_hidden_layers)

    if cfg.task_start_snapshot_dtype not in ("float32", "float64"):
        raise ValueError(f"Unsupported task_start_snapshot_dtype: {cfg.task_start_snapshot_dtype}")

    # Fresh AdamW & scheduler per Task (mirrors train_loop4.py L410 & L436)
    optimizer = torch.optim.AdamW(all_trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    train_data = list(task["train"])
    steps_per_epoch = math.ceil(len(train_data) / (cfg.batch_size * cfg.grad_accum))
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    num_warmup = max(2, total_steps // 10)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=num_warmup, num_training_steps=total_steps
    )
    optimizer.zero_grad(set_to_none=True)

    # Fix 3: Native FP32 Task-start endpoint snapshots (promoted to FP64 per-module at anchor creation)
    if cfg.task_start_snapshot_dtype == "float32":
        task_start_B: Dict[str, Any] = {m["id"]: m["B"].detach().cpu().clone() for m in mid_mods}
        task_start_A: Dict[str, Any] = {m["id"]: m["A"].detach().cpu().clone() for m in mid_mods}
        for mid in task_start_B:
            assert task_start_B[mid].dtype == torch.float32, f"Expected FP32 B start snapshot on {mid}"
            assert task_start_A[mid].dtype == torch.float32, f"Expected FP32 A start snapshot on {mid}"
        task_start_bytes = sum(
            int(a.numel() * a.element_size() + b.numel() * b.element_size())
            for a, b in zip(task_start_A.values(), task_start_B.values())
        )
    else:
        # Legacy FP64 snapshot mode (retained solely for equivalence audit tests)
        task_start_B = {m["id"]: m["B"].detach().cpu().double().numpy().copy() for m in mid_mods}
        task_start_A = {m["id"]: m["A"].detach().cpu().double().numpy().copy() for m in mid_mods}
        task_start_bytes = sum(
            int(a.nbytes + b.nbytes)
            for a, b in zip(task_start_A.values(), task_start_B.values())
        )

    b_reg_touched_names = set()
    agso_touched_names = set()
    step_metrics: List[Dict[str, Any]] = []
    window_records: List[Dict[str, Any]] = []
    losses_this_task: List[float] = []
    nan_detected = False
    opt_step_idx = 0
    window_idx = 0
    micro_batches_processed = 0
    prev_act = {m["id"]: False for m in mid_mods}
    pred_mom_viol = pred_wd_viol = pred_full_viol = pred_cnt = 0
    rebound_opp = rebound_hit = 0
    stop_early = False

    for epoch in range(cfg.epochs):
        if stop_early:
            break
        rng_shuf = random.Random(cfg.seed + t_idx * 100 + epoch)
        epoch_data = list(train_data)
        rng_shuf.shuffle(epoch_data)

        mb_starts = list(range(0, len(epoch_data), cfg.batch_size))
        n_mbs = len(mb_starts)
        win_start = 0

        while win_start < n_mbs:
            if max_opt_steps is not None and opt_step_idx >= max_opt_steps:
                stop_early = True
                break
            win_end = min(n_mbs, win_start + cfg.grad_accum)
            actual_win_len = win_end - win_start
            denom = float(actual_win_len) if cfg.fix_tail_accum_scaling else float(cfg.grad_accum)

            t_step0 = time.perf_counter()
            if cfg.track_tracemalloc:
                tracemalloc.start()
            cur_lr = float(optimizer.param_groups[0]["lr"])
            if cfg.step_seed_deterministic:
                torch.manual_seed(cfg.seed * 10000 + t_idx * 1000 + opt_step_idx)

            win_loss = 0.0
            win_nan = False
            for mb_i in range(win_start, win_end):
                bs = mb_starts[mb_i]
                inp = torch.stack(epoch_data[bs : bs + cfg.batch_size], dim=0)
                out = model(input_ids=inp, labels=inp)
                loss = out.loss.float()

                # Existing b_reg regularization on ALL lora_B (mirrors train_loop4.py L470-475)
                if cfg.use_b_reg and t_idx > 0 and prev_b_snapshots and cfg.lambda_b > 0.0:
                    b_reg = torch.tensor(0.0, dtype=torch.float32)
                    for n, p in model.named_parameters():
                        if "lora_B" in n and p.requires_grad and n in prev_b_snapshots:
                            b_reg = b_reg + torch.sum((p - prev_b_snapshots[n].to(p.device)) ** 2)
                            b_reg_touched_names.add(n)
                    loss = loss + cfg.lambda_b * b_reg

                # Test-only loss fault injector (Fix 5.1)
                if loss_fault_injector is not None:
                    loss = loss_fault_injector(epoch, mb_i, opt_step_idx, loss)

                micro_batches_processed += 1

                if torch.isnan(loss) or torch.isinf(loss):
                    nan_detected = True
                    win_nan = True
                    kind_str = "NaN" if bool(torch.isnan(loss).item()) else "Inf"
                    if cfg.fix_nan_grad_leak:
                        optimizer.zero_grad(set_to_none=True)
                    if cfg.track_tracemalloc and tracemalloc.is_tracing():
                        tracemalloc.stop()
                    if cfg.nan_fail_closed:
                        if cfg.fix_nan_grad_leak:
                            assert all(p.grad is None for p in all_trainable), (
                                "Non-finite loss abort left residual .grad tensors!"
                            )
                        raise NonFiniteLossAbort(
                            f"Non-finite loss ({kind_str}) detected at task={t_idx}, epoch={epoch}, "
                            f"mb={mb_i}, completed_opt_steps={opt_step_idx}; grads cleared, Task aborted fail-closed.",
                            task_idx=t_idx,
                            epoch=epoch,
                            opt_steps_completed=opt_step_idx,
                            window_idx=window_idx,
                            micro_batches_processed=micro_batches_processed,
                            tx_state="NONFINITE_LOSS_ABORT",
                            aborted_error=f"NonFiniteLoss({kind_str})",
                            scheduler_last_epoch=int(getattr(scheduler, "last_epoch", -1)),
                            scheduler_lr=float(optimizer.param_groups[0]["lr"]),
                        )
                    break

                (loss / denom).backward()
                lv = float(loss.item())
                losses_this_task.append(lv)
                win_loss += lv / actual_win_len

            if win_nan:
                if cfg.track_tracemalloc and tracemalloc.is_tracing():
                    tracemalloc.stop()
                break

            # Optional test-only pre-step inspection hook (Fix 5.2)
            if pre_step_inspect_hook is not None:
                pre_step_inspect_hook({
                    "task_idx": t_idx,
                    "epoch": epoch,
                    "window_idx": window_idx,
                    "opt_step_idx": opt_step_idx,
                    "win_start": win_start,
                    "win_end": win_end,
                    "actual_win_len": actual_win_len,
                    "denom": denom,
                    "epoch_data": epoch_data,
                    "mb_starts": mb_starts,
                    "optimizer": optimizer,
                    "scheduler": scheduler,
                    "all_trainable": all_trainable,
                })

            # Pre-step AGSO gradient projection on mid-layer lora_A.grad (mirrors L488-492)
            def _agso_proj_fn():
                if cfg.use_agso_grad_proj and t_idx > 0:
                    for n, p in model.named_parameters():
                        if "lora_A" in n and p.requires_grad and p.grad is not None:
                            if is_mid_layer(n, num_layers=num_layers):
                                p.grad = subspace_bank.project_grad_agso(
                                    n, p.grad, tau=cfg.agso_tau, selective_mode="agso"
                                )
                                agso_touched_names.add(n)

            fault_kw = step_fault_injector(opt_step_idx) if step_fault_injector is not None else {}
            tx_out = tx_mgr.execute_step(
                optimizer, scheduler, mid_mods, non_mid_mods, all_trainable,
                anchor_bank, clip_grad_norm=cfg.clip_grad_norm,
                pre_step_grad_fn=_agso_proj_fn, **fault_kw,
            )

            peak_mib = 0.0
            if cfg.track_tracemalloc and tracemalloc.is_tracing():
                _, pk = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                peak_mib = pk / (1024.0 ** 2)
            step_ms = (time.perf_counter() - t_step0) * 1000.0

            # Verify grads cleared regardless of commit/abort outcome
            assert all(p.grad is None for p in all_trainable), "Gradients not cleared after execute_step!"

            # Fix 4: Fail-closed on CLEAN_STEP_ROLLBACK / aborted_error (NEVER silently skip failed batch!)
            if cfg.abort_on_clean_step_rollback and (
                tx_out.get("aborted_error") is not None or tx_out["tx_state"] == "CLEAN_STEP_ROLLBACK"
            ):
                err_msg = tx_out.get("aborted_error") or "ALL_MODULES_ROLLED_BACK"
                raise RecoverableStepAbort(
                    f"Full-step rollback at task={t_idx}, epoch={epoch}, window={window_idx}, "
                    f"completed_opt_steps={opt_step_idx}: {err_msg}. "
                    "Aborting Task fail-closed; reload prior Task-boundary checkpoint to retry.",
                    task_idx=t_idx,
                    epoch=epoch,
                    opt_steps_completed=opt_step_idx,
                    window_idx=window_idx,
                    micro_batches_processed=micro_batches_processed,
                    tx_state=tx_out["tx_state"],
                    aborted_error=err_msg,
                    scheduler_last_epoch=int(getattr(scheduler, "last_epoch", -1)),
                    scheduler_lr=float(optimizer.param_groups[0]["lr"]),
                )

            next_lr = float(optimizer.param_groups[0]["lr"])

            # Aggregate step telemetry
            recs = tx_out["module_records"]
            act_cnt = sum(1 for r in recs if r.get("activated") and r["commit_status"] == "FP32_COMMIT_PASS")
            fail_pc = sum(1 for r in recs if r["commit_status"] == "FAIL_POSTCAST")
            cap_rej = sum(1 for r in recs if r.get("branch") == "MARGIN_EXCESS_PERTURBATION")
            single_rb = len(tx_out["rolled_back_ids"]) if tx_out["tx_state"] == "PARTIAL_COMMIT_CLEAN_ROLLBACK" else 0
            full_rb = 1 if tx_out["tx_state"] == "CLEAN_STEP_ROLLBACK" else 0
            m_shifts = [r["margin_shift_ratio"] for r in recs if r.get("activated") and math.isfinite(r["margin_shift_ratio"])]
            c_acts = [r["c_act_norm_min"] for r in recs if r["commit_status"] == "FP32_COMMIT_PASS" and math.isfinite(r["c_act_norm_min"])]

            # Track rebound & zero-grad FP32 readback predicted drift
            step_ro = step_rh = 0
            for m_obj, r in zip(mid_mods, recs):
                mid = m_obj["id"]
                res_obj = r.get("res")
                if t_idx > 0 and cur_lr > 0.0 and res_obj is not None and prev_act[mid]:
                    cb_list = res_obj["diag"]["c_before_norm"]
                    if cb_list and math.isfinite(min(cb_list)):
                        tol_p = res_obj["diag"]["tol_rel"] if math.isfinite(res_obj["diag"]["tol_rel"]) else 1e-12
                        step_ro += 1; rebound_opp += 1
                        if min(cb_list) < -tol_p:
                            step_rh += 1; rebound_hit += 1
                is_act_comm = bool(r.get("activated") and r["commit_status"] == "FP32_COMMIT_PASS")
                prev_act[mid] = is_act_comm
                if measure_pred_drift and is_act_comm and next_lr > 0.0 and anchor_bank[mid]:
                    pd = compute_zero_grad_predicted_drift_fp32(optimizer, m_obj, anchor_bank[mid], next_lr)
                    pred_cnt += 1
                    if pd["min_c_pred_mom"] < -1e-9:
                        pred_mom_viol += 1
                    if pd["min_c_pred_wd"] < -1e-9:
                        pred_wd_viol += 1
                    if pd["min_c_pred_full"] < -1e-9:
                        pred_full_viol += 1

            # Verify exp_avg_sq non-negativity & finiteness
            for p in all_trainable:
                st = optimizer.state.get(p)
                if st is not None and "exp_avg_sq" in st:
                    mv = float(torch.min(st["exp_avg_sq"]).item())
                    assert mv >= 0.0, f"Negative exp_avg_sq={mv}!"
                    assert is_state_all_finite(st), "Non-finite AdamW state!"

            window_records.append({
                "epoch": epoch,
                "window_idx": window_idx,
                "opt_step": opt_step_idx + 1,
                "actual_win_len": actual_win_len,
                "denom": denom,
            })
            step_metrics.append({
                "run_id": cfg.run_id,
                "method": cfg.method,
                "strategy": cfg.adamw_strategy,
                "task_idx": t_idx,
                "epoch": epoch,
                "opt_step": opt_step_idx + 1,
                "actual_win_len": actual_win_len,
                "lr_used": f"{cur_lr:.6e}",
                "loss": f"{win_loss:.5f}",
                "m5_activated": act_cnt,
                "max_margin_shift_ratio": f"{max(m_shifts):.4e}" if m_shifts else "0.0000e+00",
                "fail_postcast": fail_pc,
                "cap_rejections": cap_rej,
                "min_c_actual_norm": f"{min(c_acts):.4e}" if c_acts else "N/A",
                "single_mod_rollbacks": single_rb,
                "full_step_rollbacks": full_rb,
                "fatal_state": int(not tx_mgr.healthy),
                "rebound_opp": step_ro,
                "rebound_hit": step_rh,
                "scheduler_advanced": int(tx_out["scheduler_advanced"]),
                "step_cpu_ms": f"{step_ms:.2f}",
                "tracemalloc_peak_mib": f"{peak_mib:.3f}",
            })
            opt_step_idx += 1
            window_idx += 1
            win_start = win_end

    # Task-end anchor & SubspaceBank & prev_b_snapshots update (mirrors L510-515)
    # (Reached ONLY when Task finishes without RecoverableStepAbort / NonFiniteLossAbort / FATAL)
    anchor_bank.append_from_endpoints(task_start_B, task_start_A, mid_mods, task_id=f"T{t_idx}")
    for n, p in model.named_parameters():
        if "lora_A" in n and p.requires_grad and is_mid_layer(n, num_layers=num_layers):
            subspace_bank.update_from_lora_a(n, p)
        elif "lora_B" in n and p.requires_grad:
            prev_b_snapshots[n] = p.detach().float().cpu().clone()

    return {
        "task_idx": t_idx,
        "task_name": task["name"],
        "opt_steps_executed": opt_step_idx,
        "micro_batches_processed": micro_batches_processed,
        "window_records": window_records,
        "loss_first_last": [round(losses_this_task[0], 4), round(losses_this_task[-1], 4)] if losses_this_task else [],
        "nan_detected": nan_detected,
        "b_reg_touched_count": len(b_reg_touched_names),
        "agso_touched_count": len(agso_touched_names),
        "task_start_snapshot_dtype": cfg.task_start_snapshot_dtype,
        "task_start_snapshot_bytes": task_start_bytes,
        "rebound_opp": rebound_opp,
        "rebound_hit": rebound_hit,
        "pred_cnt": pred_cnt,
        "pred_mom_viol": pred_mom_viol,
        "pred_wd_viol": pred_wd_viol,
        "pred_full_viol": pred_full_viol,
        "step_metrics": step_metrics,
    }


def run_full_prototype_experiment(
    *,
    model: torch.nn.Module,
    mid_mods: List[Dict[str, Any]],
    non_mid_mods: List[Dict[str, Any]],
    all_trainable: List[torch.nn.Parameter],
    tasks: List[Dict[str, Any]],
    cfg: PrototypeRunConfig,
    start_task_idx: int = 0,
    anchor_bank: Optional[FactoredAnchorBank] = None,
    subspace_bank: Optional[SubspaceBank] = None,
    prev_b_snapshots: Optional[Dict[str, torch.Tensor]] = None,
    metrics_state: Optional[Dict[str, Any]] = None,
    checkpoint_dir: Optional[Path] = None,
    max_opt_steps_per_task: Optional[int] = None,
    measure_pred_drift: bool = False,
    task_step_fault_injectors: Optional[Dict[int, Callable[[int], Dict[str, Any]]]] = None,
    task_loss_fault_injectors: Optional[Dict[int, Callable[[int, int, int, torch.Tensor], torch.Tensor]]] = None,
) -> Dict[str, Any]:
    # Inherit default fail-closed immutable revision policy immediately when checkpointing is enabled
    if checkpoint_dir is not None:
        validate_model_identity_policy(cfg.model_name, cfg.model_revision)
    if anchor_bank is None:
        anchor_bank = FactoredAnchorBank([m["id"] for m in mid_mods], lora_r=cfg.lora_r)
    if subspace_bank is None:
        subspace_bank = SubspaceBank(energy_threshold=0.95, max_basis_dim=64)
    if prev_b_snapshots is None:
        prev_b_snapshots = {}
    if metrics_state is None:
        zs = [eval_synthetic_nll(model, t["eval"]) for t in tasks]
        metrics_state = {
            "zero_shot_acc": zs,
            "zero_shot_free": list(zs),
            "ho_init": zs[0],
            "ho_init_free": zs[0],
            "acc_matrix": [],
            "free_matrix": [],
            "task_losses": {},
            "nan_detected": False,
        }

    tx_mgr = M5TransactionalStepManager(
        margin_gamma=cfg.margin_gamma,
        max_margin_iters=cfg.max_margin_iters,
        max_margin_shift_ratio=cfg.max_margin_shift_ratio,
        adamw_strategy=cfg.adamw_strategy,
        use_m5=cfg.use_m5,
    )

    all_step_metrics: List[Dict[str, Any]] = []
    task_summaries: List[Dict[str, Any]] = []
    ckpt_records: List[Dict[str, Any]] = []

    for t_idx in range(start_task_idx, len(tasks)):
        s_inj = task_step_fault_injectors.get(t_idx) if task_step_fault_injectors else None
        l_inj = task_loss_fault_injectors.get(t_idx) if task_loss_fault_injectors else None
        t_res = run_single_task(
            model=model, mid_mods=mid_mods, non_mid_mods=non_mid_mods,
            all_trainable=all_trainable, anchor_bank=anchor_bank,
            subspace_bank=subspace_bank, prev_b_snapshots=prev_b_snapshots,
            task=tasks[t_idx], t_idx=t_idx, cfg=cfg, tx_mgr=tx_mgr,
            max_opt_steps=max_opt_steps_per_task, measure_pred_drift=measure_pred_drift,
            step_fault_injector=s_inj, loss_fault_injector=l_inj,
        )
        all_step_metrics.extend(t_res["step_metrics"])
        task_summaries.append({k: v for k, v in t_res.items() if k not in ("step_metrics", "window_records")})
        metrics_state["task_losses"][tasks[t_idx]["name"]] = t_res["loss_first_last"]
        metrics_state["nan_detected"] = bool(metrics_state["nan_detected"] or t_res["nan_detected"])
        eval_row = [eval_synthetic_nll(model, t["eval"]) for t in tasks]
        metrics_state["acc_matrix"].append(eval_row)
        metrics_state["free_matrix"].append(list(eval_row))

        if checkpoint_dir is not None:
            hp = {
                "lr": cfg.lr, "lora_r": cfg.lora_r, "lora_alpha": cfg.lora_alpha,
                "lora_dropout": cfg.lora_dropout, "target_modules": list(TARGET_MODULES),
                "lambda_b": cfg.lambda_b, "agso_tau": cfg.agso_tau,
                "adamw_config": {"weight_decay": cfg.weight_decay, "betas": [0.9, 0.999], "eps": 1e-8},
                "m5_config": {
                    "gamma": cfg.margin_gamma,
                    "max_margin_shift_ratio": cfg.max_margin_shift_ratio,
                    "max_margin_iters": cfg.max_margin_iters,
                    "adamw_strategy": cfg.adamw_strategy,
                },
            }
            ck_info = save_task_checkpoint(
                Path(checkpoint_dir) / f"{cfg.run_id}_after_t{t_idx}.pt",
                model=model, anchor_bank=anchor_bank, subspace_bank=subspace_bank,
                metrics=metrics_state, run_id=cfg.run_id, method=cfg.method,
                seed=cfg.seed, data_seed=cfg.data_seed, completed_task_idx=t_idx,
                model_name=cfg.model_name, model_revision=cfg.model_revision,
                hyperparams=hp, rng_mode=cfg.rng_mode,
                include_base_fingerprint=cfg.include_base_fingerprint,
            )
            ckpt_records.append(ck_info)

    return {
        "anchor_bank": anchor_bank,
        "subspace_bank": subspace_bank,
        "prev_b_snapshots": prev_b_snapshots,
        "metrics_state": metrics_state,
        "tx_mgr": tx_mgr,
        "task_summaries": task_summaries,
        "step_metrics": all_step_metrics,
        "ckpt_records": ckpt_records,
    }
