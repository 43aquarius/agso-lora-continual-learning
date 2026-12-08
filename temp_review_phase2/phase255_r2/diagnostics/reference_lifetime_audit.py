"""Weakref-based object lifetime and global reference auditor for Phase 2.5.5-R2.

Tracks key model, PEFT, parameter, gradient, optimizer, scheduler, bank,
transaction manager, and checkpoint objects strictly via weakref (never
holding strong references), then verifies whether any survive past function
scope exit and reports concrete referrer chains for survivors.
"""

import gc
import inspect
import sys
import weakref
from typing import Any, Dict, List, Optional, Set

import torch


def _safe_ref_chain(obj: Any, exclude_ids: Set[int], max_refs: int = 12) -> List[str]:
    out: List[str] = []
    try:
        refs = gc.get_referrers(obj)
    except Exception:
        return out
    for r in refs:
        if id(r) in exclude_ids:
            continue
        if inspect.isframe(r):
            out.append(f"frame:{r.f_code.co_filename}:{r.f_lineno}:{r.f_code.co_name}")
        elif isinstance(r, dict):
            matched = []
            try:
                for k, v in r.items():
                    if v is obj:
                        matched.append(str(k))
                        if len(matched) >= 3:
                            break
            except Exception:
                pass
            out.append(f"dict(keys={matched}, len={len(r)})" if matched else f"dict(len={len(r)})")
        elif isinstance(r, (list, tuple, set)):
            out.append(f"{type(r).__name__}(len={len(r)})")
        else:
            out.append(f"{type(r).__module__}.{type(r).__name__}")
        if len(out) >= max_refs:
            break
    return out


class WeakrefLifetimeAuditor:
    """Tracks object lifetimes using weakref.ref without creating strong references."""

    def __init__(self) -> None:
        self._entries: Dict[str, Dict[str, Any]] = {}

    def track(self, label: str, obj: Any) -> Dict[str, Any]:
        """Registers an object for weakref tracking; falls back to obj_id GC check if non-weakrefable."""
        meta = {
            "label": label,
            "type": f"{type(obj).__module__}.{type(obj).__name__}",
            "obj_id": id(obj),
            "obj_id_hex": hex(id(obj)),
            "weakref_supported": False,
            "ref": None,
        }
        try:
            meta["ref"] = weakref.ref(obj)
            meta["weakref_supported"] = True
        except TypeError:
            # Built-in dict/list/tuple cannot be directly weakref'd
            meta["weakref_supported"] = False
        self._entries[label] = meta
        return {
            "label": label,
            "type": meta["type"],
            "obj_id_hex": meta["obj_id_hex"],
            "weakref_supported": meta["weakref_supported"],
        }

    def audit(self, *, stage_label: str = "post_cleanup", include_referrers: bool = True) -> Dict[str, Any]:
        """Checks every tracked object's liveness without retaining any strong reference."""
        cur_frame = inspect.currentframe()
        exclude_ids: Set[int] = {id(cur_frame), id(self._entries)}
        live_by_id: Optional[Dict[int, Any]] = None
        if any(not e["weakref_supported"] for e in self._entries.values()):
            all_objs = gc.get_objects()
            exclude_ids.add(id(all_objs))
            live_by_id = {id(o): o for o in all_objs}
            del all_objs

        results: List[Dict[str, Any]] = []
        alive_labels: List[str] = []
        dead_labels: List[str] = []

        for label, meta in sorted(self._entries.items()):
            alive = False
            referrers: List[str] = []
            if meta["weakref_supported"]:
                obj = meta["ref"]()
                if obj is not None:
                    alive = True
                    if include_referrers:
                        referrers = _safe_ref_chain(obj, exclude_ids)
                del obj
            else:
                # Non-weakrefable container: verify by object id + exact type match in gc.get_objects()
                cand = live_by_id.get(meta["obj_id"]) if live_by_id is not None else None
                if cand is not None and f"{type(cand).__module__}.{type(cand).__name__}" == meta["type"]:
                    alive = True
                    if include_referrers:
                        referrers = _safe_ref_chain(cand, exclude_ids)
                del cand

            if alive:
                alive_labels.append(label)
            else:
                dead_labels.append(label)
            results.append({
                "label": label,
                "type": meta["type"],
                "obj_id_hex": meta["obj_id_hex"],
                "weakref_supported": meta["weakref_supported"],
                "alive": alive,
                "referrers": referrers,
            })

        if live_by_id is not None:
            live_by_id.clear()
            del live_by_id

        return {
            "stage_label": stage_label,
            "tracked_count": len(results),
            "alive_count": len(alive_labels),
            "dead_count": len(dead_labels),
            "alive_labels": alive_labels,
            "all_released": len(alive_labels) == 0,
            "entries": results,
        }


def audit_global_cuda_references(namespace: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Inspects module globals, loaded module dicts, and sys traceback state for CUDA tensor holders."""
    findings: List[Dict[str, Any]] = []
    if namespace is not None:
        for k, v in list(namespace.items()):
            if isinstance(v, torch.Tensor) and v.is_cuda:
                findings.append({"scope": "caller_globals", "name": str(k), "shape": list(v.shape), "dtype": str(v.dtype)})
            elif isinstance(v, torch.nn.Module):
                has_cuda = any(p.is_cuda for p in v.parameters())
                if has_cuda:
                    findings.append({"scope": "caller_globals", "name": str(k), "type": type(v).__name__, "has_cuda_params": True})

    # Check sys.last_traceback / exc_info
    exc_active = sys.exc_info()[2] is not None
    last_tb_active = getattr(sys, "last_traceback", None) is not None

    # Check loaded modules for top-level CUDA tensor caches (e.g. transformers/peft/torch)
    module_cuda_holders: List[Dict[str, Any]] = []
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not hasattr(mod, "__dict__"):
            continue
        if not any(mod_name.startswith(p) for p in ("transformers", "peft", "accelerate", "cpu_prototype", "__main__")):
            continue
        try:
            mdict = mod.__dict__
            for attr, val in list(mdict.items()):
                if isinstance(val, torch.Tensor) and val.is_cuda:
                    module_cuda_holders.append({
                        "module": mod_name,
                        "attr": str(attr),
                        "shape": list(val.shape),
                        "dtype": str(val.dtype),
                        "bytes": int(val.numel() * val.element_size()),
                    })
        except Exception:
            continue

    return {
        "caller_global_cuda_holders": findings,
        "module_global_cuda_holders": module_cuda_holders,
        "sys_exc_traceback_active": exc_active,
        "sys_last_traceback_active": last_tb_active,
    }
