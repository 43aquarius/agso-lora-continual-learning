"""Micro-benchmark comparison of no-workspace-clear vs post-workspace-clear ops (Phase 2.5.5-R3).

Explicitly reports micro-benchmark timings only; does NOT extrapolate to full training throughput.
"""

from typing import Any, Dict, List

import torch

from .workspace_recreation_tests import _time_cuda_op


def run_pre_clear_baseline_microbench(dev: torch.device, hidden_size: int, *, seed: int = 2026) -> Dict[str, Any]:
    """Measures steady-state GEMM & addmm latencies BEFORE any workspace clear (workspaces already warm)."""
    h = int(hidden_size)
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn(256, h, generator=g, dtype=torch.float16).to(dev)
    B = torch.randn(h, h, generator=g, dtype=torch.float16).to(dev)
    bias = torch.randn(h, generator=g, dtype=torch.float16).to(dev)
    oh = {}
    mm_ms: List[float] = [_time_cuda_op(dev, lambda: oh.__setitem__("y", torch.mm(A, B))) for _ in range(5)]
    addmm_ms: List[float] = [_time_cuda_op(dev, lambda: oh.__setitem__("y", torch.addmm(bias, A, B))) for _ in range(5)]
    del A, B, bias, oh
    torch.cuda.synchronize(dev)
    return {
        "scope_disclaimer": "Micro-benchmark on single (256, h) x (h, h) FP16 ops only; NOT a full training speed benchmark.",
        "hidden_size": h,
        "pre_clear_warm_mm_ms": mm_ms,
        "pre_clear_warm_mm_median_ms": sorted(mm_ms)[len(mm_ms) // 2],
        "pre_clear_warm_addmm_ms": addmm_ms,
        "pre_clear_warm_addmm_median_ms": sorted(addmm_ms)[len(addmm_ms) // 2],
    }


def summarize_performance_comparison(
    pre_clear_bench: Dict[str, Any],
    first_clear_rep: Dict[str, Any],
    recreation_rep: Dict[str, Any],
    model_train_and_orig_cleanup_sec: float,
) -> Dict[str, Any]:
    c1 = recreation_rep.get("C1_cublas_gemm", {})
    c2 = recreation_rep.get("C2_cublaslt_addmm", {})
    c3 = recreation_rep.get("C3_autograd_backward", {})
    c5 = recreation_rep.get("C5_second_clear_and_idempotency", {})
    sc = c5.get("second_clear", {})
    ic = c5.get("idempotent_repeat_clear", {})

    return {
        "scope_disclaimer": (
            "Micro-benchmark overhead comparison only (single-op latencies on Kaggle Tesla T4); "
            "cannot be extrapolated directly to full multi-hour training throughput."
        ),
        "model_train_and_orig_cleanup_sec": model_train_and_orig_cleanup_sec,
        "first_workspace_clear_call_ms": first_clear_rep.get("clear_call_ms"),
        "first_workspace_empty_cache_ms": first_clear_rep.get("empty_cache_ms"),
        "second_workspace_clear_call_ms": sc.get("clear_call_ms"),
        "idempotent_repeat_clear_call_ms": ic.get("clear_call_ms"),
        "no_clear_warm_gemm_median_ms": pre_clear_bench.get("pre_clear_warm_mm_median_ms"),
        "post_clear_first_gemm_ms": c1.get("first_call_ms"),
        "post_clear_steady_gemm_median_ms": c1.get("steady_median_ms"),
        "post_clear_gemm_first_vs_steady_extra_ms": c1.get("extra_first_call_ms"),
        "no_clear_warm_addmm_median_ms": pre_clear_bench.get("pre_clear_warm_addmm_median_ms"),
        "post_clear_first_addmm_ms": c2.get("first_call_ms"),
        "post_clear_steady_addmm_median_ms": c2.get("steady_median_ms"),
        "post_clear_addmm_first_vs_steady_extra_ms": c2.get("extra_first_call_ms"),
        "post_clear_autograd_fwd_bwd_ms": c3.get("fwd_bwd_ms"),
    }
