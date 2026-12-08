"""PyTorch CUDA memory snapshot parser for Phase 2.5.5-R2.

Parses the dictionary returned by `torch.cuda.memory._snapshot()` without
assuming a single rigid schema across PyTorch 2.x minor versions. Groups
active allocated blocks by allocation call stack and computes exact byte/MiB
totals so both Python-originated and C++-internal allocator blocks are visible.
"""

from typing import Any, Dict, List, Optional, Tuple

MIB = 1024.0 ** 2


def _format_frame(frame: Any) -> str:
    if isinstance(frame, dict):
        fn = str(frame.get("filename", "<unknown>"))
        ln = frame.get("line", "?")
        nm = str(frame.get("name", "<unknown>"))
        return f"{fn}:{ln}:{nm}"
    return str(frame)


def _stack_key(frames: Any, max_frames: int = 12) -> Tuple[str, List[str]]:
    if not frames:
        return ("<NO_PYTHON_OR_CPP_FRAMES>", [])
    if isinstance(frames, (list, tuple)):
        fmt = [_format_frame(f) for f in frames[:max_frames]]
        return (" <- ".join(fmt), fmt)
    s = str(frames)
    return (s, [s])


def parse_cuda_memory_snapshot(
    snapshot: Any,
    *,
    device_index: int = 0,
    max_stacks: int = 40,
    max_blocks_detail: int = 80,
) -> Dict[str, Any]:
    """Extracts structured active-block and segment summaries from a PyTorch CUDA snapshot."""
    if not isinstance(snapshot, dict):
        return {
            "snapshot_valid": False,
            "error": f"Expected dict snapshot, got {type(snapshot).__name__}",
        }

    segments = snapshot.get("segments", [])
    device_traces = snapshot.get("device_traces", [])

    seg_count = 0
    total_segment_bytes = 0
    total_allocated_bytes = 0
    total_active_bytes = 0
    total_inactive_bytes = 0

    active_blocks: List[Dict[str, Any]] = []
    stack_groups: Dict[str, Dict[str, Any]] = {}
    state_counts: Dict[str, int] = {}
    state_bytes: Dict[str, int] = {}

    for seg in segments:
        if not isinstance(seg, dict):
            continue
        seg_dev = seg.get("device", device_index)
        if seg_dev != device_index:
            continue
        seg_count += 1
        seg_total = int(seg.get("total_size", 0) or 0)
        seg_alloc = int(seg.get("allocated_size", 0) or 0)
        seg_active = int(seg.get("active_size", 0) or 0)
        total_segment_bytes += seg_total
        total_allocated_bytes += seg_alloc
        total_active_bytes += seg_active

        blocks = seg.get("blocks", [])
        seg_addr = seg.get("address", 0)
        for blk in blocks:
            if not isinstance(blk, dict):
                continue
            st = str(blk.get("state", "unknown"))
            sz = int(blk.get("size", 0) or 0)
            req_sz = int(blk.get("requested_size", sz) or sz)
            state_counts[st] = state_counts.get(st, 0) + 1
            state_bytes[st] = state_bytes.get(st, 0) + sz
            if st in ("active_allocated", "active_pending_free"):
                frames = blk.get("frames", [])
                skey, flist = _stack_key(frames)
                blk_addr = blk.get("address", seg_addr)
                rec = {
                    "state": st,
                    "size_bytes": sz,
                    "size_mib": round(sz / MIB, 6),
                    "requested_size_bytes": req_sz,
                    "requested_size_mib": round(req_sz / MIB, 6),
                    "address": hex(blk_addr) if isinstance(blk_addr, int) else str(blk_addr),
                    "stream": seg.get("stream", 0),
                    "frame_count": len(frames) if isinstance(frames, (list, tuple)) else 0,
                    "top_frames": flist[:8],
                }
                active_blocks.append(rec)
                grp = stack_groups.get(skey)
                if grp is None:
                    grp = {
                        "stack_key": skey,
                        "frames": flist,
                        "block_count": 0,
                        "total_size_bytes": 0,
                        "total_requested_bytes": 0,
                        "states": {},
                        "sample_sizes_bytes": [],
                    }
                    stack_groups[skey] = grp
                grp["block_count"] += 1
                grp["total_size_bytes"] += sz
                grp["total_requested_bytes"] += req_sz
                grp["states"][st] = grp["states"].get(st, 0) + 1
                if len(grp["sample_sizes_bytes"]) < 10:
                    grp["sample_sizes_bytes"].append(sz)
            else:
                total_inactive_bytes += sz

    sorted_groups = sorted(
        stack_groups.values(),
        key=lambda g: g["total_size_bytes"],
        reverse=True,
    )
    for g in sorted_groups:
        g["total_size_mib"] = round(g["total_size_bytes"] / MIB, 6)
        g["total_requested_mib"] = round(g["total_requested_bytes"] / MIB, 6)

    active_blocks.sort(key=lambda b: b["size_bytes"], reverse=True)

    # Trace event summary (if history recording was enabled)
    trace_count = 0
    trace_action_counts: Dict[str, int] = {}
    if isinstance(device_traces, list) and device_index < len(device_traces):
        tr = device_traces[device_index]
        if isinstance(tr, list):
            trace_count = len(tr)
            for ev in tr:
                if isinstance(ev, dict):
                    act = str(ev.get("action", "unknown"))
                    trace_action_counts[act] = trace_action_counts.get(act, 0) + 1

    return {
        "snapshot_valid": True,
        "device_index": device_index,
        "segment_count": seg_count,
        "total_segment_bytes": total_segment_bytes,
        "total_segment_mib": round(total_segment_bytes / MIB, 6),
        "total_allocated_bytes": total_allocated_bytes,
        "total_allocated_mib": round(total_allocated_bytes / MIB, 6),
        "total_active_bytes": total_active_bytes,
        "total_active_mib": round(total_active_bytes / MIB, 6),
        "total_inactive_bytes": total_inactive_bytes,
        "total_inactive_mib": round(total_inactive_bytes / MIB, 6),
        "block_state_counts": state_counts,
        "block_state_bytes": state_bytes,
        "active_block_count": len(active_blocks),
        "active_block_bytes_sum": sum(b["size_bytes"] for b in active_blocks),
        "active_block_mib_sum": round(sum(b["size_bytes"] for b in active_blocks) / MIB, 6),
        "unique_active_stack_count": len(sorted_groups),
        "active_stacks_top": sorted_groups[:max_stacks],
        "active_blocks_top": active_blocks[:max_blocks_detail],
        "trace_event_count": trace_count,
        "trace_action_counts": trace_action_counts,
    }
