"""Comprehensive CUDA memory forensics recorder for Phase 2.5.5-R2.

Separates PyTorch allocator allocated/reserved bytes from device-level
mem_get_info and nvidia-smi (GPU-wide + per-PID) memory, inspects PyTorch
memory snapshot API signatures before calling, and records S0..S9 stage
snapshots plus post-cleanup 10-second stability timelines.
"""

import inspect
import os
import platform
import shutil
import subprocess
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import torch

from .memory_snapshot_parser import parse_cuda_memory_snapshot

MIB = 1024.0 ** 2


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def query_nvidia_smi_detailed(gpu_index: int = 0, pid: Optional[int] = None) -> Dict[str, Any]:
    """Queries GPU-wide memory/utilization and per-PID compute app memory via nvidia-smi."""
    smi = shutil.which("nvidia-smi")
    target_pid = int(pid if pid is not None else os.getpid())
    if not smi:
        return {"ok": False, "pid": target_pid, "error": "nvidia-smi not found"}
    out: Dict[str, Any] = {"ok": False, "pid": target_pid}
    try:
        r = subprocess.run(
            [
                smi, "-i", str(gpu_index),
                "--query-gpu=name,driver_version,utilization.gpu,utilization.memory,memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=10,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            def _f(i):
                return float(parts[i]) if i < len(parts) and parts[i] not in ("", "N/A", "[N/A]") else None
            out.update({
                "ok": True,
                "gpu_name": parts[0] if len(parts) > 0 else "",
                "driver_version": parts[1] if len(parts) > 1 else "",
                "gpu_util_pct": _f(2),
                "mem_util_pct": _f(3),
                "gpu_mem_used_mib": _f(4),
                "gpu_mem_free_mib": _f(5),
                "gpu_mem_total_mib": _f(6),
                "gpu_mem_used_bytes": int(_f(4) * MIB) if _f(4) is not None else None,
                "gpu_mem_free_bytes": int(_f(5) * MIB) if _f(5) is not None else None,
                "gpu_mem_total_bytes": int(_f(6) * MIB) if _f(6) is not None else None,
            })
        # Per-PID compute app memory
        rp = subprocess.run(
            [smi, "-i", str(gpu_index), "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        pid_mem_mib = 0.0
        pid_found = False
        all_apps: List[Dict[str, Any]] = []
        if rp.returncode == 0:
            for ln in rp.stdout.strip().splitlines():
                if not ln.strip():
                    continue
                ps = [x.strip() for x in ln.split(",")]
                if len(ps) >= 3:
                    try:
                        p_val = int(ps[0])
                        m_val = float(ps[2]) if ps[2] not in ("", "N/A", "[N/A]") else None
                    except ValueError:
                        continue
                    all_apps.append({"pid": p_val, "process_name": ps[1], "used_memory_mib": m_val})
                    if p_val == target_pid and m_val is not None:
                        pid_mem_mib = m_val
                        pid_found = True
        out["pid_found_in_nvidia_smi"] = pid_found
        out["pid_mem_used_mib"] = pid_mem_mib if pid_found else 0.0
        out["pid_mem_used_bytes"] = int(pid_mem_mib * MIB) if pid_found else 0
        out["active_compute_apps"] = all_apps
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def inspect_snapshot_apis() -> Dict[str, Any]:
    """Inspects runtime PyTorch CUDA memory snapshot API availability and exact signatures."""
    mem_mod = getattr(torch.cuda, "memory", None)
    info: Dict[str, Any] = {
        "torch_version": str(torch.__version__),
        "torch_cuda_version": str(getattr(torch.version, "cuda", None)),
        "cuda_available": bool(torch.cuda.is_available()),
        "python_version": platform.python_version(),
        "apis": {},
    }
    for name in ("_record_memory_history", "_snapshot", "_dump_snapshot", "memory_stats", "memory_summary"):
        fn = getattr(mem_mod, name, None) if mem_mod is not None else None
        if fn is None:
            fn = getattr(torch.cuda, name, None)
        if fn is not None and callable(fn):
            try:
                sig = str(inspect.signature(fn))
                params = list(inspect.signature(fn).parameters.keys())
            except Exception as e:
                sig = f"<signature_error:{e}>"
                params = []
            info["apis"][name] = {"available": True, "signature": sig, "params": params}
        else:
            info["apis"][name] = {"available": False, "signature": None, "params": []}
    return info


class CudaMemoryForensicsRecorder:
    """Manages CUDA allocation history recording, S0..S9 snapshots, and post-cleanup timelines."""

    def __init__(self, device_index: int = 0, max_entries: int = 50000) -> None:
        self.device_index = int(device_index)
        self.device = torch.device(f"cuda:{self.device_index}") if torch.cuda.is_available() else torch.device("cpu")
        self.max_entries = int(max_entries)
        self.pid = int(os.getpid())
        self.api_info = inspect_snapshot_apis()
        self.history_enabled = False
        self.history_enable_error: Optional[str] = None
        self.stage_records: List[Dict[str, Any]] = []

    def start_history_recording(self) -> Dict[str, Any]:
        """Safely enables PyTorch CUDA allocation history using inspected signature."""
        if not torch.cuda.is_available():
            self.history_enable_error = "CUDA not available"
            return {"enabled": False, "error": self.history_enable_error}
        rec_meta = self.api_info["apis"].get("_record_memory_history", {})
        if not rec_meta.get("available"):
            self.history_enable_error = "_record_memory_history not available"
            return {"enabled": False, "error": self.history_enable_error}
        params = set(rec_meta.get("params", []))
        fn = torch.cuda.memory._record_memory_history
        kwargs: Dict[str, Any] = {}
        if "enabled" in params:
            kwargs["enabled"] = "all"
        if "context" in params:
            kwargs["context"] = "all"
        if "stacks" in params:
            kwargs["stacks"] = "all"
        if "max_entries" in params:
            kwargs["max_entries"] = self.max_entries
        if "device" in params:
            kwargs["device"] = self.device
        try:
            fn(**kwargs)
            self.history_enabled = True
            return {"enabled": True, "kwargs_used": {k: str(v) for k, v in kwargs.items()}, "error": None}
        except Exception as e:
            self.history_enable_error = f"{type(e).__name__}: {e}"
            self.history_enabled = False
            return {"enabled": False, "kwargs_used": {k: str(v) for k, v in kwargs.items()}, "error": self.history_enable_error}

    def stop_history_recording(self) -> None:
        if not self.history_enabled or not torch.cuda.is_available():
            return
        try:
            rec_meta = self.api_info["apis"].get("_record_memory_history", {})
            params = set(rec_meta.get("params", []))
            kwargs: Dict[str, Any] = {"enabled": None} if "enabled" in params else {}
            if "device" in params:
                kwargs["device"] = self.device
            torch.cuda.memory._record_memory_history(**kwargs)
        except Exception:
            pass
        self.history_enabled = False

    def capture_basic_stats(self, *, sync: bool = True) -> Dict[str, Any]:
        """Captures PyTorch allocator + device mem_get_info + nvidia-smi (GPU + PID) stats."""
        ts = utc_now()
        smi = query_nvidia_smi_detailed(self.device_index, self.pid)
        rec: Dict[str, Any] = {
            "timestamp_utc": ts,
            "pid": self.pid,
            "device": str(self.device),
            "cuda_available": bool(torch.cuda.is_available()),
            "nvidia_smi": smi,
        }
        if torch.cuda.is_available():
            if sync:
                torch.cuda.synchronize(self.device)
            alloc = int(torch.cuda.memory_allocated(self.device))
            res = int(torch.cuda.memory_reserved(self.device))
            max_alloc = int(torch.cuda.max_memory_allocated(self.device))
            max_res = int(torch.cuda.max_memory_reserved(self.device))
            fb, tb = torch.cuda.mem_get_info(self.device)
            dev_used = int(tb - fb)
            mstats = torch.cuda.memory_stats(self.device)
            rec.update({
                "allocated_bytes": alloc,
                "allocated_mib": round(alloc / MIB, 6),
                "reserved_bytes": res,
                "reserved_mib": round(res / MIB, 6),
                "reserved_minus_allocated_bytes": res - alloc,
                "reserved_minus_allocated_mib": round((res - alloc) / MIB, 6),
                "max_allocated_bytes": max_alloc,
                "max_allocated_mib": round(max_alloc / MIB, 6),
                "max_reserved_bytes": max_res,
                "max_reserved_mib": round(max_res / MIB, 6),
                "mem_free_bytes": int(fb),
                "mem_free_mib": round(fb / MIB, 4),
                "mem_total_bytes": int(tb),
                "mem_total_mib": round(tb / MIB, 4),
                "device_used_bytes": dev_used,
                "device_used_mib": round(dev_used / MIB, 4),
                "allocator_key_stats": {
                    "allocated_bytes.all.current": int(mstats.get("allocated_bytes.all.current", 0)),
                    "active_bytes.all.current": int(mstats.get("active_bytes.all.current", 0)),
                    "reserved_bytes.all.current": int(mstats.get("reserved_bytes.all.current", 0)),
                    "inactive_split_bytes.all.current": int(mstats.get("inactive_split_bytes.all.current", 0)),
                    "allocation.all.current": int(mstats.get("allocation.all.current", 0)),
                    "active.all.current": int(mstats.get("active.all.current", 0)),
                    "segment.all.current": int(mstats.get("segment.all.current", 0)),
                    "num_alloc_retries": int(mstats.get("num_alloc_retries", 0)),
                    "num_ooms": int(mstats.get("num_ooms", 0)),
                },
            })
        else:
            rec.update({
                "allocated_bytes": 0, "allocated_mib": 0.0,
                "reserved_bytes": 0, "reserved_mib": 0.0,
                "max_allocated_bytes": 0, "max_allocated_mib": 0.0,
                "max_reserved_bytes": 0, "max_reserved_mib": 0.0,
                "mem_free_bytes": 0, "mem_free_mib": 0.0,
                "mem_total_bytes": 0, "mem_total_mib": 0.0,
                "device_used_bytes": 0, "device_used_mib": 0.0,
                "allocator_key_stats": {},
            })
        return rec

    def capture_stage(
        self,
        stage_id: str,
        notes: str = "",
        *,
        include_snapshot: bool = True,
        max_stacks: int = 30,
    ) -> Dict[str, Any]:
        """Records a named S0..S9 stage with basic stats + parsed CUDA allocator snapshot."""
        basic = self.capture_basic_stats(sync=True)
        snap_parsed: Optional[Dict[str, Any]] = None
        snap_err: Optional[str] = None
        if include_snapshot and torch.cuda.is_available():
            snap_meta = self.api_info["apis"].get("_snapshot", {})
            if snap_meta.get("available"):
                try:
                    params = set(snap_meta.get("params", []))
                    kwargs = {"device": self.device} if "device" in params else {}
                    raw_snap = torch.cuda.memory._snapshot(**kwargs)
                    snap_parsed = parse_cuda_memory_snapshot(
                        raw_snap, device_index=self.device_index, max_stacks=max_stacks,
                    )
                    del raw_snap
                except Exception as e:
                    snap_err = f"{type(e).__name__}: {e}"
            else:
                snap_err = "_snapshot API not available"

        rec = {
            "stage_id": stage_id,
            "notes": notes,
            "basic": basic,
            "snapshot_parsed": snap_parsed,
            "snapshot_error": snap_err,
        }
        self.stage_records.append(rec)
        return rec

    def capture_post_cleanup_timeline(self, duration_sec: int = 8, interval_sec: float = 1.0) -> List[Dict[str, Any]]:
        """Polls allocated, reserved, device_used, and nvidia-smi PID memory once per second."""
        rows: List[Dict[str, Any]] = []
        t0 = time.monotonic()
        for step in range(duration_sec + 1):
            st = self.capture_basic_stats(sync=True)
            smi = st.get("nvidia_smi", {})
            rows.append({
                "sec_idx": str(step),
                "elapsed_sec": f"{time.monotonic() - t0:.3f}",
                "timestamp_utc": st["timestamp_utc"],
                "pid": str(st["pid"]),
                "allocated_bytes": str(st["allocated_bytes"]),
                "allocated_mib": f"{st['allocated_mib']:.6f}",
                "reserved_bytes": str(st["reserved_bytes"]),
                "reserved_mib": f"{st['reserved_mib']:.6f}",
                "device_used_bytes": str(st["device_used_bytes"]),
                "device_used_mib": f"{st['device_used_mib']:.4f}",
                "nvidia_smi_gpu_used_mib": str(smi.get("gpu_mem_used_mib", "")),
                "nvidia_smi_pid_used_mib": str(smi.get("pid_mem_used_mib", "")),
            })
            if step < duration_sec:
                time.sleep(interval_sec)
        return rows
