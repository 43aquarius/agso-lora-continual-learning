"""Phase 2.5.5-R2 CUDA memory forensics diagnostic package."""

from .cuda_memory_forensics import (
    CudaMemoryForensicsRecorder,
    inspect_snapshot_apis,
    query_nvidia_smi_detailed,
    utc_now,
)
from .gpu_tensor_inventory import collect_gpu_tensor_inventory
from .memory_snapshot_parser import parse_cuda_memory_snapshot
from .reference_lifetime_audit import WeakrefLifetimeAuditor, audit_global_cuda_references

__all__ = [
    "CudaMemoryForensicsRecorder",
    "WeakrefLifetimeAuditor",
    "audit_global_cuda_references",
    "collect_gpu_tensor_inventory",
    "inspect_snapshot_apis",
    "parse_cuda_memory_snapshot",
    "query_nvidia_smi_detailed",
    "utc_now",
]
