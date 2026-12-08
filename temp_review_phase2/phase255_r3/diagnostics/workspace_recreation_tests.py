"""Workspace recreation and thread-safety verification tests (C1-C5) for Phase 2.5.5-R3."""

import gc
import threading
import time
from typing import Any, Dict, List

import torch

from .workspace_clear_adapter import safe_clear_cublas_workspaces
from .workspace_snapshot_audit import (
    capture_allocator_stats,
    capture_parsed_snapshot,
)


def _time_cuda_op(dev: torch.device, fn) -> float:
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize(dev)
    return round((time.perf_counter() - t0) * 1000.0, 4)


def run_workspace_recreation_suite(
    dev: torch.device,
    hidden_size: int,
    *,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Executes C1 (cuBLAS GEMM), C2 (cuBLASLt addmm), C3 (Autograd), C4 (Worker thread), and C5 (2nd clear + idempotency)."""
    h = int(hidden_size)
    seq_rows = 256

    # -------------------------------------------------------------------------
    # C1: cuBLAS FP16 GEMM recreation (torch.mm)
    # -------------------------------------------------------------------------
    c1: Dict[str, Any] = {"executed": True, "passed": False}
    try:
        g = torch.Generator(device="cpu").manual_seed(seed)
        A = torch.randn(seq_rows, h, generator=g, dtype=torch.float16).to(dev)
        B = torch.randn(h, h, generator=g, dtype=torch.float16).to(dev)
        out_holder = {}
        first_ms = _time_cuda_op(dev, lambda: out_holder.__setitem__("y", torch.mm(A, B)))
        steady_ms: List[float] = []
        for _ in range(5):
            steady_ms.append(_time_cuda_op(dev, lambda: out_holder.__setitem__("y", torch.mm(A, B))))
        y_finite = bool(torch.all(torch.isfinite(out_holder["y"])).item())
        del A, B, out_holder
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        st_c1 = capture_allocator_stats(dev, sync=True)
        sn_c1, sn_c1_err = capture_parsed_snapshot(dev)
        recreated_cublas = bool(sn_c1 and sn_c1.get("has_cublas_workspace"))
        c1 = {
            "executed": True,
            "passed": bool(y_finite and recreated_cublas),
            "shape": [seq_rows, h, h],
            "dtype": "torch.float16",
            "first_call_ms": first_ms,
            "steady_calls_ms": steady_ms,
            "steady_median_ms": sorted(steady_ms)[len(steady_ms) // 2],
            "extra_first_call_ms": round(first_ms - sorted(steady_ms)[len(steady_ms) // 2], 4),
            "output_all_finite": y_finite,
            "post_op_allocated_bytes": st_c1["allocated_bytes"],
            "post_op_allocated_mib": st_c1["allocated_mib"],
            "post_op_reserved_mib": st_c1["reserved_mib"],
            "cublas_workspace_recreated": recreated_cublas,
            "snapshot_summary": sn_c1,
            "snapshot_error": sn_c1_err,
        }
    except BaseException as e:
        c1 = {"executed": True, "passed": False, "error": f"{type(e).__name__}: {e}"}

    # -------------------------------------------------------------------------
    # C2: cuBLASLt / addmm recreation (verify C++ stack actually hits getCUDABlasLtWorkspace!)
    # -------------------------------------------------------------------------
    c2: Dict[str, Any] = {"executed": True, "passed": False, "status": "NOT_EXERCISED_CUBLASLT"}
    try:
        attempts = [
            {"label": "addmm_seq256_h_h", "m": seq_rows, "k": h, "n": h},
            {"label": "addmm_seq512_h_h", "m": 512, "k": h, "n": h},
        ]
        attempt_recs = []
        lt_triggered = False
        chosen_first_ms = None
        chosen_steady_ms: List[float] = []
        chosen_snap = None
        chosen_stats = None
        for idx_a, cfg in enumerate(attempts):
            g = torch.Generator(device="cpu").manual_seed(seed + 10 + idx_a)
            bias = torch.randn(cfg["n"], generator=g, dtype=torch.float16).to(dev)
            A = torch.randn(cfg["m"], cfg["k"], generator=g, dtype=torch.float16).to(dev)
            B = torch.randn(cfg["k"], cfg["n"], generator=g, dtype=torch.float16).to(dev)
            oh = {}
            f_ms = _time_cuda_op(dev, lambda: oh.__setitem__("y", torch.addmm(bias, A, B)))
            s_ms = [_time_cuda_op(dev, lambda: oh.__setitem__("y", torch.addmm(bias, A, B))) for _ in range(5)]
            fin = bool(torch.all(torch.isfinite(oh["y"])).item())
            del bias, A, B, oh
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(dev)
            st_a = capture_allocator_stats(dev, sync=True)
            sn_a, sn_a_err = capture_parsed_snapshot(dev)
            has_lt = bool(sn_a and sn_a.get("has_cublaslt_workspace"))
            attempt_recs.append({
                "label": cfg["label"],
                "shape": [cfg["m"], cfg["k"], cfg["n"]],
                "first_call_ms": f_ms,
                "steady_median_ms": sorted(s_ms)[len(s_ms) // 2],
                "output_all_finite": fin,
                "has_cublaslt_workspace_in_snapshot": has_lt,
                "allocated_bytes": st_a["allocated_bytes"],
                "snapshot_error": sn_a_err,
            })
            chosen_first_ms, chosen_steady_ms, chosen_snap, chosen_stats = f_ms, s_ms, sn_a, st_a
            if fin and has_lt:
                lt_triggered = True
                break
        c2 = {
            "executed": True,
            "passed": bool(lt_triggered),
            "status": "PASS" if lt_triggered else "NOT_EXERCISED_CUBLASLT",
            "cublaslt_workspace_recreated": lt_triggered,
            "first_call_ms": chosen_first_ms,
            "steady_calls_ms": chosen_steady_ms,
            "steady_median_ms": sorted(chosen_steady_ms)[len(chosen_steady_ms) // 2] if chosen_steady_ms else None,
            "extra_first_call_ms": round(chosen_first_ms - sorted(chosen_steady_ms)[len(chosen_steady_ms) // 2], 4) if chosen_steady_ms else None,
            "post_op_allocated_bytes": chosen_stats["allocated_bytes"] if chosen_stats else None,
            "post_op_allocated_mib": chosen_stats["allocated_mib"] if chosen_stats else None,
            "attempts": attempt_recs,
            "snapshot_summary": chosen_snap,
        }
    except BaseException as e:
        c2 = {"executed": True, "passed": False, "status": "FAIL", "error": f"{type(e).__name__}: {e}"}

    # -------------------------------------------------------------------------
    # C3: Real FP16 Autograd Forward + Backward
    # -------------------------------------------------------------------------
    c3: Dict[str, Any] = {"executed": True, "passed": False}
    try:
        g = torch.Generator(device="cpu").manual_seed(seed + 100)
        lin = torch.nn.Linear(h, h, bias=True).to(device=dev, dtype=torch.float16)
        x = torch.randn(4, 64, h, generator=g, dtype=torch.float16).to(dev)
        x.requires_grad_(True)
        holder = {}
        bwd_ms = _time_cuda_op(dev, lambda: (
            holder.__setitem__("loss", lin(x).float().pow(2).mean()),
            holder["loss"].backward(),
        ))
        loss_val = float(holder["loss"].item())
        w_grad_ok = (lin.weight.grad is not None) and bool(torch.all(torch.isfinite(lin.weight.grad)).item())
        b_grad_ok = (lin.bias.grad is not None) and bool(torch.all(torch.isfinite(lin.bias.grad)).item())
        x_grad_ok = (x.grad is not None) and bool(torch.all(torch.isfinite(x.grad)).item())
        lin.zero_grad(set_to_none=True)
        x.grad = None
        del lin, x, holder
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        st_c3 = capture_allocator_stats(dev, sync=True)
        sn_c3, _ = capture_parsed_snapshot(dev)
        c3 = {
            "executed": True,
            "passed": bool(w_grad_ok and b_grad_ok and x_grad_ok and (loss_val == loss_val)),
            "fwd_bwd_ms": bwd_ms,
            "loss_fp32": round(loss_val, 6),
            "weight_grad_finite": w_grad_ok,
            "bias_grad_finite": b_grad_ok,
            "input_grad_finite": x_grad_ok,
            "post_op_allocated_bytes": st_c3["allocated_bytes"],
            "post_op_allocated_mib": st_c3["allocated_mib"],
            "active_block_count": (sn_c3 or {}).get("active_block_count"),
            "snapshot_summary": sn_c3,
        }
    except BaseException as e:
        c3 = {"executed": True, "passed": False, "error": f"{type(e).__name__}: {e}"}

    # -------------------------------------------------------------------------
    # C4: Independent Python Worker Thread (after main-thread clear, joined cleanly)
    # -------------------------------------------------------------------------
    c4: Dict[str, Any] = {"executed": True, "passed": False}
    try:
        sn_pre_thr, _ = capture_parsed_snapshot(dev)
        thr_out: Dict[str, Any] = {"ok": False, "error": None, "thread_ident": None}

        def _worker():
            thr_out["thread_ident"] = threading.get_ident()
            try:
                gt = torch.Generator(device="cpu").manual_seed(seed + 200)
                a_t = torch.randn(128, h, generator=gt, dtype=torch.float16).to(dev)
                b_t = torch.randn(h, h, generator=gt, dtype=torch.float16).to(dev)
                bias_t = torch.randn(h, generator=gt, dtype=torch.float16).to(dev)
                y1 = torch.mm(a_t, b_t)
                y2 = torch.addmm(bias_t, a_t, b_t)
                torch.cuda.synchronize(dev)
                thr_out["mm_finite"] = bool(torch.all(torch.isfinite(y1)).item())
                thr_out["addmm_finite"] = bool(torch.all(torch.isfinite(y2)).item())
                del a_t, b_t, bias_t, y1, y2
                thr_out["ok"] = bool(thr_out["mm_finite"] and thr_out["addmm_finite"])
            except BaseException as te:
                thr_out["error"] = f"{type(te).__name__}: {te}"

        t = threading.Thread(target=_worker, name="r3_cuda_workspace_worker")
        t.start()
        t.join(timeout=60.0)
        joined_ok = not t.is_alive()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        st_post_thr = capture_allocator_stats(dev, sync=True)
        sn_post_thr, _ = capture_parsed_snapshot(dev)
        c4 = {
            "executed": True,
            "passed": bool(joined_ok and thr_out["ok"] and thr_out["error"] is None),
            "worker_thread_joined": joined_ok,
            "worker_thread_ident": thr_out["thread_ident"],
            "main_thread_ident": threading.get_ident(),
            "distinct_thread": thr_out["thread_ident"] != threading.get_ident(),
            "mm_finite": thr_out.get("mm_finite"),
            "addmm_finite": thr_out.get("addmm_finite"),
            "worker_error": thr_out["error"],
            "pre_thread_active_blocks": (sn_pre_thr or {}).get("active_block_count"),
            "post_thread_active_blocks": (sn_post_thr or {}).get("active_block_count"),
            "post_thread_allocated_bytes": st_post_thr["allocated_bytes"],
            "post_thread_allocated_mib": st_post_thr["allocated_mib"],
            "snapshot_after_thread": sn_post_thr,
        }
    except BaseException as e:
        c4 = {"executed": True, "passed": False, "error": f"{type(e).__name__}: {e}"}

    # -------------------------------------------------------------------------
    # C5: Second Workspace Clear + Idempotency (3rd clear on empty workspace)
    # -------------------------------------------------------------------------
    gc.collect()
    torch.cuda.synchronize(dev)
    second_clear = safe_clear_cublas_workspaces(
        dev,
        authorized_boundary=True,
        active_transaction=False,
        active_worker_threads=0,
        cuda_context_poisoned=False,
        capture_snapshots=True,
    )
    idempotent_clear = safe_clear_cublas_workspaces(
        dev,
        authorized_boundary=True,
        active_transaction=False,
        active_worker_threads=0,
        cuda_context_poisoned=False,
        capture_snapshots=True,
    )
    c5_ok = bool(
        second_clear["succeeded"]
        and second_clear["stats_after_empty_cache"]["allocated_bytes"] == 0
        and idempotent_clear["succeeded"]
        and idempotent_clear["stats_before_clear"]["allocated_bytes"] == 0
        and idempotent_clear["stats_after_empty_cache"]["allocated_bytes"] == 0
        and idempotent_clear["deltas"]["allocated_freed_total_bytes"] == 0
    )
    c5 = {
        "executed": True,
        "passed": c5_ok,
        "second_clear": second_clear,
        "idempotent_repeat_clear": idempotent_clear,
    }

    return {
        "C1_cublas_gemm": c1,
        "C2_cublaslt_addmm": c2,
        "C3_autograd_backward": c3,
        "C4_worker_thread": c4,
        "C5_second_clear_and_idempotency": c5,
        "all_recreation_passed": bool(c1["passed"] and c2["passed"] and c3["passed"] and c4["passed"] and c5["passed"]),
    }
