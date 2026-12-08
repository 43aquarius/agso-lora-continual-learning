"""Live GPU Tensor and CUDA Storage inventory for Phase 2.5.5-R2.

Enumerates live CUDA torch.Tensor objects (and CUDA UntypedStorage objects)
via Python GC without reading tensor data values or mutating model state.
"""

import gc
import inspect
from typing import Any, Dict, List, Optional, Set

import torch

MIB = 1024.0 ** 2


def _safe_referrer_summary(obj: Any, exclude_ids: Set[int], max_refs: int = 8) -> List[str]:
    summary: List[str] = []
    try:
        refs = gc.get_referrers(obj)
    except Exception:
        return summary
    for r in refs:
        if id(r) in exclude_ids:
            continue
        if inspect.isframe(r):
            summary.append(f"frame:{r.f_code.co_filename}:{r.f_lineno}:{r.f_code.co_name}")
        elif isinstance(r, dict):
            # Find matching key names if small or identify module/class dict
            keys = []
            try:
                for k, v in r.items():
                    if v is obj:
                        keys.append(str(k))
                        if len(keys) >= 3:
                            break
            except Exception:
                pass
            if keys:
                summary.append(f"dict(keys={keys}, len={len(r)})")
            else:
                summary.append(f"dict(len={len(r)})")
        elif isinstance(r, (list, tuple, set)):
            summary.append(f"{type(r).__name__}(len={len(r)})")
        else:
            summary.append(f"{type(r).__module__}.{type(r).__name__}")
        if len(summary) >= max_refs:
            break
    return summary


def collect_gpu_tensor_inventory(
    *,
    device_index: Optional[int] = 0,
    include_referrers: bool = True,
    max_items: int = 300,
) -> Dict[str, Any]:
    """Scans gc.get_objects() for live CUDA torch.Tensor & CUDA storage objects."""
    cur_frame = inspect.currentframe()
    exclude_ids: Set[int] = {id(cur_frame)}
    tensors: List[Dict[str, Any]] = []
    seen_storage_ptrs: Dict[int, int] = {}
    raw_storages: List[Dict[str, Any]] = []
    raw_storage_ptrs: Dict[int, int] = {}

    objs = gc.get_objects()
    exclude_ids.add(id(objs))
    for obj in objs:
        try:
            if isinstance(obj, torch.Tensor):
                # Avoid triggering __torch_function__ or device sync; check is_cuda/device safely
                if not obj.is_cuda:
                    continue
                if device_index is not None and obj.device.index != device_index:
                    continue
                numel = int(obj.numel())
                elem_sz = int(obj.element_size())
                nbytes = numel * elem_sz
                st_ptr = 0
                st_nbytes = 0
                try:
                    us = obj.untyped_storage()
                    st_ptr = int(us.data_ptr())
                    st_nbytes = int(us.nbytes())
                    if st_ptr != 0:
                        seen_storage_ptrs[st_ptr] = max(seen_storage_ptrs.get(st_ptr, 0), st_nbytes)
                except Exception:
                    pass
                rec = {
                    "obj_id": hex(id(obj)),
                    "type": f"{type(obj).__module__}.{type(obj).__name__}",
                    "is_parameter": isinstance(obj, torch.nn.Parameter),
                    "shape": list(obj.shape),
                    "dtype": str(obj.dtype),
                    "device": str(obj.device),
                    "numel": numel,
                    "element_size": elem_sz,
                    "bytes": nbytes,
                    "mib": round(nbytes / MIB, 6),
                    "storage_ptr": hex(st_ptr),
                    "storage_bytes": st_nbytes,
                    "storage_mib": round(st_nbytes / MIB, 6),
                    "requires_grad": bool(obj.requires_grad),
                    "has_grad_fn": bool(obj.grad_fn is not None),
                    "has_grad": bool(getattr(obj, "grad", None) is not None),
                }
                if include_referrers:
                    rec["referrers"] = _safe_referrer_summary(obj, exclude_ids)
                tensors.append(rec)
            elif isinstance(obj, torch.UntypedStorage):
                if obj.device.type != "cuda":
                    continue
                if device_index is not None and obj.device.index != device_index:
                    continue
                ptr = int(obj.data_ptr())
                nb = int(obj.nbytes())
                if ptr != 0:
                    raw_storage_ptrs[ptr] = max(raw_storage_ptrs.get(ptr, 0), nb)
                raw_storages.append({
                    "obj_id": hex(id(obj)),
                    "device": str(obj.device),
                    "storage_ptr": hex(ptr),
                    "bytes": nb,
                    "mib": round(nb / MIB, 6),
                })
        except Exception:
            continue

    del objs
    tensors.sort(key=lambda r: r["bytes"], reverse=True)
    raw_storages.sort(key=lambda r: r["bytes"], reverse=True)

    total_tensor_bytes = sum(r["bytes"] for r in tensors)
    unique_tensor_storage_bytes = sum(seen_storage_ptrs.values())
    orphan_storage_ptrs = {k: v for k, v in raw_storage_ptrs.items() if k not in seen_storage_ptrs}
    orphan_storage_bytes = sum(orphan_storage_ptrs.values())

    return {
        "device_index": device_index,
        "live_gpu_tensor_count": len(tensors),
        "total_tensor_bytes_naive": total_tensor_bytes,
        "total_tensor_mib_naive": round(total_tensor_bytes / MIB, 6),
        "unique_tensor_storage_count": len(seen_storage_ptrs),
        "unique_tensor_storage_bytes": unique_tensor_storage_bytes,
        "unique_tensor_storage_mib": round(unique_tensor_storage_bytes / MIB, 6),
        "raw_cuda_storage_object_count": len(raw_storages),
        "orphan_cuda_storage_count": len(orphan_storage_ptrs),
        "orphan_cuda_storage_bytes": orphan_storage_bytes,
        "orphan_cuda_storage_mib": round(orphan_storage_bytes / MIB, 6),
        "tensors": tensors[:max_items],
        "tensors_truncated": len(tensors) > max_items,
        "orphan_storages": [
            {"storage_ptr": hex(k), "bytes": v, "mib": round(v / MIB, 6)}
            for k, v in sorted(orphan_storage_ptrs.items(), key=lambda kv: kv[1], reverse=True)[:50]
        ],
    }
