"""Phase 2.5.5-R3 cuBLAS/cuBLASLt workspace clear & recreation diagnostics package."""

from .workspace_clear_adapter import (
    CLEANUP_DELTA_THRESHOLD_MIB,
    evaluate_original_8mib_acceptance,
    inspect_cublas_workspace_clear_capability,
    safe_clear_cublas_workspaces,
)
from .workspace_performance_benchmark import (
    run_pre_clear_baseline_microbench,
    summarize_performance_comparison,
)
from .workspace_recreation_tests import run_workspace_recreation_suite
from .workspace_snapshot_audit import (
    capture_allocator_stats,
    capture_parsed_snapshot,
    classify_block_frames,
    collect_gpu_tensor_inventory,
    parse_workspace_snapshot,
    query_nvidia_smi_detailed,
    utc_now,
)

__all__ = [
    "CLEANUP_DELTA_THRESHOLD_MIB",
    "capture_allocator_stats",
    "capture_parsed_snapshot",
    "classify_block_frames",
    "collect_gpu_tensor_inventory",
    "evaluate_original_8mib_acceptance",
    "inspect_cublas_workspace_clear_capability",
    "parse_workspace_snapshot",
    "query_nvidia_smi_detailed",
    "run_pre_clear_baseline_microbench",
    "run_workspace_recreation_suite",
    "safe_clear_cublas_workspaces",
    "summarize_performance_comparison",
    "utc_now",
]
