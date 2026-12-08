"""Snapshot parser and cuBLAS/cuBLASLt workspace classifier for Phase 2.5.5-R3."""

import gc
import inspect
import os
import shutil
import subprocess
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import torch

MIB = 1024.0 ** 2


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def query_nvidia_smi_detailed(gpu_index: int = 0, pid: Optional[int] = None) -> Dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    target_pid = int(pid if pid is not None else os.getpid())
    if not smi:
        return {"ok": False, "pid": target_pid, "error": "nvidia-smi not found"}
    out: Dict[str, Any] = {"ok": False, "pid": target_pid}
    try:
        r = subprocess.run(
            [
                smi, "-i", str(gpu_index),
                "--query-gpu=name,driver_version,utilization.gpu,memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=10,
        )
        if r.returncode == 0 and r.stdout.strip():
            ps = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            def _f(i):
                return float(ps[i]) if i < len(ps) and ps[i] not in ("", "N/A", "[N/A]") else None
            out.update({
                "ok": True,
                "gpu_name": ps[0] if len(ps) > 0 else "",
                "driver_version": ps[1] if len(ps) > 1 else "",
                "gpu_util_pct": _f(2),
                "gpu_mem_used_mib": _f(3),
                "gpu_mem_free_mib": _f(4),
                "gpu_mem_total_mib": _f(5),
            })
        rp = subprocess.run(
            [smi, "-i", str(gpu_index), "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        pid_mem = 0.0
        pid_found = False
        apps = []
        if rp.returncode == 0:
            for ln in rp.stdout.strip().splitlines():
                if not ln.strip():
                    continue
                p = [x.strip() for x in ln.split(",")]
                if len(p) >= 3:
                    try:
                        pv = int(p[0])
                        mv = float(p[2]) if p[2] not in ("", "N/A", "[N/A]") else None
                    except ValueError:
                        continue
                    apps.append({"pid": pv, "process_name": p[1], "used_memory_mib": mv})
                    if pv == target_pid and mv is not None:
                        pid_mem = mv
                        pid_found = True
        out["pid_found_in_nvidia_smi"] = pid_found
        out["pid_mem_used_mib"] = pid_mem if pid_found else 0.0
        out["active_compute_apps"] = apps
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def _fmt_frame(f: Any) -> str:
    if isinstance(f, dict):
        return f"{f.get('filename', '<unknown>')}:{f.get('line', '?')}:{f.get('name', '<unknown>')}"
    return str(f)


def classify_block_frames(frames: List[str]) -> str:
    joined = "\n".join(frames)
    has_cublas = ("setWorkspaceForHandle" in joined) or ("getCurrentCUDABlasHandle" in joined)
    has_lt = "getCUDABlasLtWorkspace" in joined
    if has_lt and not has_cublas:
        return "cublaslt_workspace"
    if has_cublas and has_lt:
        return "cublas_via_cublaslt_workspace"
    if has_cublas:
        return "cublas_workspace"
    return "other_unexplained"


def parse_workspace_snapshot(snapshot: Any, *, device_index: int = 0) -> Dict[str, Any]:
    if not isinstance(snapshot, dict):
        return {"snapshot_valid": False, "error": f"Expected dict, got {type(snapshot).__name__}"}

    active_blocks: List[Dict[str, Any]] = []
    category_bytes: Dict[str, int] = {
        "cublas_workspace": 0,
        "cublas_via_cublaslt_workspace": 0,
        "cublaslt_workspace": 0,
        "other_unexplained": 0,
    }
    category_counts: Dict[str, int] = {k: 0 for k in category_bytes}
    total_seg_bytes = 0
    total_alloc_bytes = 0

    for seg in snapshot.get("segments", []):
        if not isinstance(seg, dict) or seg.get("device", device_index) != device_index:
            continue
        total_seg_bytes += int(seg.get("total_size", 0) or 0)
        total_alloc_bytes += int(seg.get("allocated_size", 0) or 0)
        for blk in seg.get("blocks", []):
            if not isinstance(blk, dict):
                continue
            st = str(blk.get("state", "unknown"))
            if st not in ("active_allocated", "active_pending_free"):
                continue
            sz = int(blk.get("size", 0) or 0)
            req = int(blk.get("requested_size", sz) or sz)
            raw_frames = blk.get("frames", []) or []
            flist = [_fmt_frame(f) for f in raw_frames[:16]]
            cat = classify_block_frames(flist)
            category_bytes[cat] += sz
            category_counts[cat] += 1
            active_blocks.append({
                "state": st,
                "category": cat,
                "size_bytes": sz,
                "size_mib": round(sz / MIB, 6),
                "requested_size_bytes": req,
                "frame_count": len(raw_frames),
                "top_frames": flist[:12],
            })

    active_blocks.sort(key=lambda b: b["size_bytes"], reverse=True)
    ws_total_bytes = (
        category_bytes["cublas_workspace"]
        + category_bytes["cublas_via_cublaslt_workspace"]
        + category_bytes["cublaslt_workspace"]
    )
    return {
        "snapshot_valid": True,
        "device_index": device_index,
        "total_segment_bytes": total_seg_bytes,
        "total_segment_mib": round(total_seg_bytes / MIB, 6),
        "total_allocated_bytes": total_alloc_bytes,
        "total_allocated_mib": round(total_alloc_bytes / MIB, 6),
        "active_block_count": len(active_blocks),
        "active_block_bytes_sum": sum(b["size_bytes"] for b in active_blocks),
        "active_block_mib_sum": round(sum(b["size_bytes"] for b in active_blocks) / MIB, 6),
        "workspace_total_bytes": ws_total_bytes,
        "workspace_total_mib": round(ws_total_bytes / MIB, 6),
        "unexplained_bytes": category_bytes["other_unexplained"],
        "unexplained_mib": round(category_bytes["other_unexplained"] / MIB, 6),
        "has_cublas_workspace": (category_counts["cublas_workspace"] + category_counts["cublas_via_cublaslt_workspace"]) > 0,
        "has_cublaslt_workspace": (category_counts["cublaslt_workspace"] + category_counts["cublas_via_cublaslt_workspace"]) > 0,
        "category_counts": category_counts,
        "category_bytes": category_bytes,
        "active_blocks": active_blocks[:60],
    }


def capture_allocator_stats(device: torch.device, *, sync: bool = True) -> Dict[str, Any]:
    dev_idx = device.index if device.index is not None else 0
    smi = query_nvidia_smi_detailed(dev_idx, os.getpid())
    if not torch.cuda.is_available() or device.type != "cuda":
        return {
            "timestamp_utc": utc_now(),
            "pid": os.getpid(),
            "device": str(device),
            "allocated_bytes": 0, "allocated_mib": 0.0,
            "reserved_bytes": 0, "reserved_mib": 0.0,
            "device_used_bytes": 0, "device_used_mib": 0.0,
            "nvidia_smi": smi,
        }
    if sync:
        torch.cuda.synchronize(device)
    alloc = int(torch.cuda.memory_allocated(device))
    res = int(torch.cuda.memory_reserved(device))
    fb, tb = torch.cuda.mem_get_info(device)
    dev_used = int(tb - fb)
    return {
        "timestamp_utc": utc_now(),
        "pid": os.getpid(),
        "device": str(device),
        "allocated_bytes": alloc,
        "allocated_mib": round(alloc / MIB, 6),
        "reserved_bytes": res,
        "reserved_mib": round(res / MIB, 6),
        "device_used_bytes": dev_used,
        "device_used_mib": round(dev_used / MIB, 4),
        "mem_free_mib": round(fb / MIB, 4),
        "mem_total_mib": round(tb / MIB, 4),
        "nvidia_smi": smi,
    }


def capture_parsed_snapshot(device: torch.device) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not torch.cuda.is_available() or device.type != "cuda":
        return None, "CUDA unavailable"
    snap_fn = getattr(getattr(torch.cuda, "memory", None), "_snapshot", None)
    if not callable(snap_fn):
        return None, "_snapshot unavailable"
    try:
        params = set(inspect.signature(snap_fn).parameters.keys())
        raw = snap_fn(device=device) if "device" in params else snap_fn()
        parsed = parse_workspace_snapshot(raw, device_index=device.index or 0)
        del raw
        return parsed, None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def collect_gpu_tensor_inventory(device_index: int = 0) -> Dict[str, Any]:
    tensors = []
    seen_ptrs: Dict[int, int] = {}
    orphan_ptrs: Dict[int, int] = {}
    objs = gc.get_objects()
    for obj in objs:
        try:
            if isinstance(obj, torch.Tensor) and obj.is_cuda and obj.device.index == device_index:
                nb = int(obj.numel() * obj.element_size())
                us = obj.untyped_storage()
                ptr = int(us.data_ptr())
                snb = int(us.nbytes())
                if ptr:
                    seen_ptrs[ptr] = max(seen_ptrs.get(ptr, 0), snb)
                tensors.append({
                    "obj_id": hex(id(obj)), "shape": list(obj.shape), "dtype": str(obj.dtype),
                    "bytes": nb, "requires_grad": bool(obj.requires_grad), "has_grad_fn": obj.grad_fn is not None,
                })
            elif isinstance(obj, torch.UntypedStorage) and obj.device.type == "cuda" and obj.device.index == device_index:
                ptr = int(obj.data_ptr())
                nb = int(obj.nbytes())
                if ptr:
                    orphan_ptrs[ptr] = max(orphan_ptrs.get(ptr, 0), nb)
        except Exception:
            continue
    del objs
    true_orphans = {k: v for k, v in orphan_ptrs.items() if k not in seen_ptrs}
    return {
        "live_gpu_tensor_count": len(tensors),
        "unique_tensor_storage_bytes": sum(seen_ptrs.values()),
        "orphan_cuda_storage_count": len(true_orphans),
        "orphan_cuda_storage_bytes": sum(true_orphans.values()),
        "tensors": tensors[:100],
    }
