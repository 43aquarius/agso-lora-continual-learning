"""
Exact width-2r Factored M5 mathematics, certified FP32 interior-margin solver,
unchanged Phase 2.4.2-2.4.4 postcheck tolerance, and serializable SubspaceBank.

Epistemic boundary note (Phase 2.5.1 Section 3.5):
  1. IEEE-754 FP32 cast error bound: mathematically proven via triangle inequality
     and binary32 round-to-nearest-even unit roundoff u_32 = 2^-24 (assuming no overflow).
  2. FP64 evaluation guard (fp64_eval_guard = 64 * eps_64 * sqrt(d_out*d_in) * ...):
     principled numerical engineering heuristic, NOT an end-to-end formal proof.
  3. Actual FP32 write + readback verification via postcheck_diag:
     mandatory final authoritative runtime check (tol_rel is NEVER loosened).
"""

import itertools
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

EPS_FP64 = float(np.finfo(np.float64).eps)       # 2^-52 ~= 2.220446e-16
EPS_FP32 = float(np.finfo(np.float32).eps)       # 2^-23 ~= 1.192093e-07
U_FP32 = 0.5 * EPS_FP32                          # 2^-24 ~= 5.960464e-08
SUBNORMAL_FP32 = float(np.finfo(np.float32).smallest_subnormal)
UNDERFLOW_FLOOR = 1e-300

DEFAULT_MARGIN_GAMMA = 1.5
DEFAULT_MAX_MARGIN_ITERS = 8
DEFAULT_MAX_MARGIN_SHIFT_RATIO = 0.05


@dataclass
class FactoredAnchor:
    B_tilde: np.ndarray
    A_tilde: np.ndarray
    orig_width: int
    task_id: str = ""
    _cached_norm: Optional[float] = None

    @property
    def width(self) -> int:
        return int(self.B_tilde.shape[1])

    @staticmethod
    def from_task_endpoints(
        B_prev: np.ndarray,
        A_prev: np.ndarray,
        B_end: np.ndarray,
        A_end: np.ndarray,
        task_id: str = "",
    ) -> "FactoredAnchor":
        B_prev = np.asarray(B_prev, dtype=np.float64)
        A_prev = np.asarray(A_prev, dtype=np.float64)
        B_end = np.asarray(B_end, dtype=np.float64)
        A_end = np.asarray(A_end, dtype=np.float64)
        if np.array_equal(B_prev, B_end) and np.array_equal(A_prev, A_end):
            return FactoredAnchor(
                B_tilde=np.zeros((B_end.shape[0], 0), dtype=np.float64),
                A_tilde=np.zeros((0, A_end.shape[1]), dtype=np.float64),
                orig_width=0,
                task_id=task_id,
                _cached_norm=0.0,
            )
        B_tilde = np.concatenate([B_end, B_prev], axis=1)
        A_tilde = np.concatenate([A_end, -A_prev], axis=0)
        return FactoredAnchor(B_tilde=B_tilde, A_tilde=A_tilde, orig_width=int(B_tilde.shape[1]), task_id=task_id)

    def frob_norm_qr(self) -> float:
        if self._cached_norm is not None:
            return self._cached_norm
        if self.B_tilde.shape[1] == 0:
            self._cached_norm = 0.0
            return 0.0
        _, R_b = np.linalg.qr(self.B_tilde, mode="reduced")
        _, R_a = np.linalg.qr(self.A_tilde.T, mode="reduced")
        self._cached_norm = float(np.linalg.norm(R_b @ R_a.T))
        return self._cached_norm

    def to_dense_ref_only(self) -> np.ndarray:
        if self.B_tilde.shape[1] == 0:
            return np.zeros((self.B_tilde.shape[0], self.A_tilde.shape[1]), dtype=np.float64)
        return self.B_tilde @ self.A_tilde

    def nbytes(self) -> int:
        return int(self.B_tilde.nbytes + self.A_tilde.nbytes)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "B_tilde": self.B_tilde.copy(),
            "A_tilde": self.A_tilde.copy(),
            "orig_width": int(self.orig_width),
            "task_id": str(self.task_id),
        }

    @staticmethod
    def from_dict(d: Dict[str, Any], max_allowed_width: Optional[int] = None) -> "FactoredAnchor":
        Bt = np.asarray(d["B_tilde"], dtype=np.float64).copy()
        At = np.asarray(d["A_tilde"], dtype=np.float64).copy()
        if Bt.ndim != 2 or At.ndim != 2 or Bt.shape[1] != At.shape[0]:
            raise ValueError(f"Invalid anchor shapes: B_tilde={Bt.shape}, A_tilde={At.shape}")
        if max_allowed_width is not None and Bt.shape[1] > max_allowed_width:
            raise ValueError(f"Anchor width {Bt.shape[1]} exceeds max_allowed_width {max_allowed_width}")
        if not (np.all(np.isfinite(Bt)) and np.all(np.isfinite(At))):
            raise ValueError("Anchor contains non-finite entries")
        return FactoredAnchor(B_tilde=Bt, A_tilde=At, orig_width=int(d["orig_width"]), task_id=str(d["task_id"]))


class FactoredAnchorBank:
    """CPU-resident exact width-2r FP64 historical anchor store keyed by PEFT module_id."""

    def __init__(self, module_ids: List[str], lora_r: int):
        self.lora_r = int(lora_r)
        self.anchors: Dict[str, List[FactoredAnchor]] = {mid: [] for mid in sorted(module_ids)}

    def __getitem__(self, module_id: str) -> List[FactoredAnchor]:
        return self.anchors[module_id]

    def __contains__(self, module_id: str) -> bool:
        return module_id in self.anchors

    def num_tasks_stored(self) -> int:
        if not self.anchors:
            return 0
        counts = {len(v) for v in self.anchors.values()}
        assert len(counts) == 1, f"Inconsistent anchor counts across modules: {counts}"
        return next(iter(counts))

    def append_from_endpoints(
        self,
        start_B: Dict[str, Any],
        start_A: Dict[str, Any],
        mid_mods: List[Dict[str, Any]],
        task_id: str,
    ) -> None:
        """Accepts FP32 torch.Tensor OR FP64 np.ndarray endpoints, promoting one module at a time."""
        max_w = 2 * self.lora_r
        for m in mid_mods:
            mid = m["id"]
            sb_raw, sa_raw = start_B[mid], start_A[mid]
            Bs = sb_raw.detach().cpu().double().numpy() if isinstance(sb_raw, torch.Tensor) else np.asarray(sb_raw, dtype=np.float64)
            As = sa_raw.detach().cpu().double().numpy() if isinstance(sa_raw, torch.Tensor) else np.asarray(sa_raw, dtype=np.float64)
            Be = m["B"].detach().cpu().double().numpy()
            Ae = m["A"].detach().cpu().double().numpy()
            anc = FactoredAnchor.from_task_endpoints(Bs, As, Be, Ae, task_id=task_id)
            assert anc.width <= max_w, f"Anchor width {anc.width} > 2r={max_w} on {mid}"
            self.anchors[mid].append(anc)

    def total_bytes(self) -> int:
        return sum(a.nbytes() for lst in self.anchors.values() for a in lst)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "lora_r": self.lora_r,
            "anchors": {mid: [a.to_dict() for a in lst] for mid, lst in sorted(self.anchors.items())},
        }

    @staticmethod
    def from_state_dict(sd: Dict[str, Any]) -> "FactoredAnchorBank":
        lora_r = int(sd["lora_r"])
        raw_ancs = sd["anchors"]
        if not isinstance(raw_ancs, dict):
            raise ValueError("anchors must be a dict")
        bank = FactoredAnchorBank(list(raw_ancs.keys()), lora_r=lora_r)
        max_w = 2 * lora_r
        for mid, lst in raw_ancs.items():
            bank.anchors[mid] = [FactoredAnchor.from_dict(item, max_allowed_width=max_w) for item in lst]
        return bank


class SubspaceBank:
    """Mirrors train_loop4.py L111-170 with complete lossless checkpoint serialization."""

    def __init__(self, energy_threshold: float = 0.95, max_basis_dim: int = 64):
        self.energy_threshold = float(energy_threshold)
        self.max_basis_dim = int(max_basis_dim)
        self.bases: Dict[str, torch.Tensor] = {}
        self.conflict_ratios: List[float] = []
        # Phase 2.5.3 BLK-05.4: Optional runtime device cache (CPU self.bases remains canonical!)
        self._device_cache: Dict[str, torch.Tensor] = {}
        self._cache_device: Optional[torch.device] = None
        self._cache_enabled: bool = False
        self.cache_hits: int = 0
        self.h2d_transfers: int = 0

    @torch.no_grad()
    def update_from_lora_a(self, module_name: str, lora_a_weight: torch.Tensor) -> None:
        new_vecs = lora_a_weight.detach().float().t()  # (d_in, r)
        if module_name in self.bases:
            combined = torch.cat([self.bases[module_name].to(new_vecs.device), new_vecs], dim=1)
        else:
            combined = new_vecs
        u, s, _ = torch.linalg.svd(combined, full_matrices=False)
        energy = torch.cumsum(s ** 2, dim=0) / (torch.sum(s ** 2) + 1e-12)
        k = int(torch.searchsorted(energy, torch.tensor(self.energy_threshold, device=s.device)).item()) + 1
        k = min(k, self.max_basis_dim, u.shape[1])
        self.bases[module_name] = u[:, :k].cpu().clone()
        # Invalidate any stale cached copy so CPU canonical self.bases & cache never diverge
        self._device_cache.pop(module_name, None)

    @torch.no_grad()
    def project_grad_agso(
        self,
        module_name: str,
        grad_a: torch.Tensor,
        tau: float = -0.15,
        selective_mode: str = "agso",
    ) -> torch.Tensor:
        if module_name not in self.bases or grad_a is None:
            return grad_a
        orig_dtype = grad_a.dtype
        g = grad_a.float()
        cached = self._device_cache.get(module_name) if self._cache_enabled else None
        if cached is not None and cached.device == g.device and cached.dtype == torch.float32:
            u_hist = cached
            self.cache_hits += 1
        else:
            u_hist = self.bases[module_name].to(device=g.device, dtype=torch.float32)
            if self.bases[module_name].device != g.device:
                self.h2d_transfers += 1
        if selective_mode == "strict":
            proj = torch.matmul(torch.matmul(g, u_hist), u_hist.t())
            return (g - proj).to(orig_dtype)
        coeffs = torch.matmul(g, u_hist)
        row_norms = torch.norm(g, dim=1, keepdim=True).clamp(min=1e-8)
        update_cos = -coeffs / row_norms
        conflict_mask = (update_cos < tau).float()
        self.conflict_ratios.append(float(conflict_mask.mean().item()))
        gated_coeffs = coeffs * conflict_mask
        proj_conflict = torch.matmul(gated_coeffs, u_hist.t())
        return (g - proj_conflict).to(orig_dtype)

    @torch.no_grad()
    def prepare_device_cache(self, device: torch.device, *, enabled: bool = True, force_for_test: bool = False) -> int:
        """
        Copies canonical CPU bases once to target runtime device (typically at Task start).
        No-op when enabled=False or when device is CPU (unless force_for_test=True).
        CPU self.bases stays unmodified as the canonical checkpoint state.
        """
        self.release_device_cache()
        if not enabled:
            return 0
        dev = torch.device(device)
        if dev.type == "cpu" and not force_for_test:
            return 0
        self._cache_device = dev
        self._cache_enabled = True
        copied = 0
        for k, v in self.bases.items():
            t = v.detach().to(device=dev, dtype=torch.float32)
            if force_for_test and v.device == dev:
                t = t.clone()
            self._device_cache[k] = t
            copied += 1
            if v.device != dev or force_for_test:
                self.h2d_transfers += 1
        return copied

    def release_device_cache(self) -> None:
        """Releases runtime device cache without altering canonical CPU self.bases."""
        self._device_cache.clear()
        self._cache_device = None
        self._cache_enabled = False

    def device_cache_stats(self) -> Dict[str, Any]:
        return {
            "cache_enabled": self._cache_enabled,
            "cache_device": str(self._cache_device) if self._cache_device is not None else None,
            "cached_modules": len(self._device_cache),
            "canonical_cpu_modules": len(self.bases),
            "cache_hits": int(self.cache_hits),
            "h2d_transfers": int(self.h2d_transfers),
        }

    def total_bytes(self) -> int:
        return sum(int(t.numel() * t.element_size()) for t in self.bases.values())

    def state_dict(self) -> Dict[str, Any]:
        return {
            "energy_threshold": self.energy_threshold,
            "max_basis_dim": self.max_basis_dim,
            "bases": {k: v.detach().cpu().clone() for k, v in sorted(self.bases.items())},
            "conflict_ratios": list(self.conflict_ratios),
        }

    @staticmethod
    def from_state_dict(sd: Dict[str, Any]) -> "SubspaceBank":
        if "bases" not in sd or "energy_threshold" not in sd or "max_basis_dim" not in sd:
            raise ValueError("Missing required SubspaceBank keys (bases, energy_threshold, max_basis_dim)")
        bank = SubspaceBank(
            energy_threshold=float(sd["energy_threshold"]),
            max_basis_dim=int(sd["max_basis_dim"]),
        )
        for k, v in sd["bases"].items():
            t = v.detach().cpu().float().clone() if isinstance(v, torch.Tensor) else torch.as_tensor(v, dtype=torch.float32)
            if t.ndim != 2 or not bool(torch.all(torch.isfinite(t)).item()):
                raise ValueError(f"Invalid SubspaceBank basis tensor for {k}")
            bank.bases[str(k)] = t
        bank.conflict_ratios = [float(x) for x in sd.get("conflict_ratios", [])]
        return bank


def factored_inner_product(B1: np.ndarray, A1: np.ndarray, B2: np.ndarray, A2: np.ndarray) -> float:
    if B1.shape[1] == 0 or B2.shape[1] == 0:
        return 0.0
    return float(np.sum((B1.T @ B2) * (A2 @ A1.T).T))


def factored_frob_norm_qr(B: np.ndarray, A: np.ndarray) -> float:
    if B.shape[1] == 0:
        return 0.0
    _, R_b = np.linalg.qr(B, mode="reduced")
    _, R_a = np.linalg.qr(A.T, mode="reduced")
    return float(np.linalg.norm(R_b @ R_a.T))


def factored_fp32_cast_bound_from_G(A_fp64: np.ndarray, abs_G: np.ndarray) -> float:
    """Proven IEEE-754 binary32 RN upper bound on |<B_new @ (fp32(A) - A), H_s>| (no overflow)."""
    return float(np.sum((U_FP32 * np.abs(A_fp64) + 0.5 * SUBNORMAL_FP32) * abs_G))


def solve_dual_qp_kkt_strict(K_raw: np.ndarray, b_raw: np.ndarray) -> Dict[str, Any]:
    K = np.asarray(K_raw, dtype=np.float64)
    b = np.asarray(b_raw, dtype=np.float64).reshape(-1)
    m = len(b)
    if K.shape != (m, m) or not np.all(np.isfinite(K)) or not np.all(np.isfinite(b)):
        return {"status": "FAIL_NUMERICAL", "lam": np.zeros(m), "obj": float("nan")}
    scale_K = float(np.max(np.abs(K))) if m > 0 else 0.0
    if scale_K > 0.0 and float(np.max(np.abs(K - K.T))) > 1e-8 * scale_K:
        return {"status": "FAIL_NUMERICAL", "lam": np.zeros(m), "obj": float("nan")}
    K_sym = 0.5 * (K + K.T)
    eigs = np.linalg.eigvalsh(K_sym) if m > 0 else np.array([0.0])
    if float(np.min(eigs)) < -1e-10 * max(abs(float(np.max(eigs))), UNDERFLOW_FLOOR):
        return {"status": "FAIL_NUMERICAL", "lam": np.zeros(m), "obj": float("nan")}
    scale_b = float(np.linalg.norm(b))
    if scale_K <= UNDERFLOW_FLOOR:
        return (
            {"status": "PASS_FEASIBLE", "lam": np.zeros(m), "obj": 0.0}
            if np.all(b <= 0.0)
            else {"status": "FAIL_INFEASIBLE", "lam": np.zeros(m), "obj": float("nan")}
        )
    b_eff = max(scale_b, UNDERFLOW_FLOOR)
    K_u, b_u = K_sym / scale_K, b / b_eff
    candidates = [np.zeros(m, dtype=np.float64)]
    for sz in range(1, m + 1):
        for S in itertools.combinations(range(m), sz):
            idx = list(S)
            lam_S, _, _, _ = np.linalg.lstsq(K_u[np.ix_(idx, idx)], b_u[idx], rcond=1e-12)
            if np.all(np.isfinite(lam_S)) and np.all(lam_S >= -1e-9 * max(1.0, float(np.linalg.norm(lam_S)))):
                lam_full = np.zeros(m, dtype=np.float64)
                lam_full[idx] = np.maximum(lam_S, 0.0)
                candidates.append(lam_full)
    best_lam_u, best_obj_u = None, float("inf")
    for lam_u in candidates:
        grad_u = K_u @ lam_u - b_u
        ln = float(np.linalg.norm(lam_u))
        sg = max(1.0, ln)
        if (
            float(max(0.0, np.max(-lam_u))) <= 1e-9 * sg
            and float(max(0.0, np.max(-grad_u))) <= 1e-8 * sg
            and float(np.max(np.abs(lam_u * grad_u))) <= 1e-8 * sg * sg
        ):
            obj_u = float(0.5 * lam_u @ (K_u @ lam_u) - b_u @ lam_u)
            if best_lam_u is None or obj_u < best_obj_u - 1e-13 * max(1.0, abs(best_obj_u)):
                best_obj_u, best_lam_u = obj_u, lam_u
    if best_lam_u is None:
        return {"status": "FAIL_INFEASIBLE", "lam": np.zeros(m), "obj": float("nan")}
    lam_real = best_lam_u * (b_eff / scale_K)
    return {
        "status": "PASS_FEASIBLE",
        "lam": lam_real,
        "obj": float(0.5 * lam_real @ (K_sym @ lam_real) - b @ lam_real),
    }


def postcheck_diag(
    c_abs_list: List[float],
    norm_dW: float,
    norm_W_sum: float,
    h_norms: List[float],
    d_out: int,
    d_in: int,
) -> Tuple[str, float, float, str, List[Dict[str, Any]]]:
    """
    EXACT UNCHANGED Phase 2.4.2-2.4.4 tolerance formula. NEVER LOOSENED!
    tol_rel = min(1e-9, max(1e-12, 64.0 * EPS_FP64 * sqrt(d_out * d_in) * kappa_cancel))
    """
    dim_factor = math.sqrt(float(d_out * d_in))
    if not (math.isfinite(norm_dW) and math.isfinite(norm_W_sum)):
        return "FAIL_NUMERICAL", float("inf"), float("nan"), "NONFINITE_NORM", []
    if any(not math.isfinite(c) for c in c_abs_list) or any(not math.isfinite(nh) for nh in h_norms):
        return "FAIL_NUMERICAL", float("inf"), float("nan"), "NONFINITE_CONSTRAINT", []
    if norm_dW == 0.0:
        recs = [{"anchor_idx": i, "c_abs": 0.0, "c_norm": 0.0, "status": "PASS_FEASIBLE"} for i in range(len(c_abs_list))]
        return "PASS_FEASIBLE", 1.0, 0.0, "EXACT_ZERO_UPDATE", recs
    if norm_dW <= UNDERFLOW_FLOOR:
        return "FAIL_NUMERICAL", float("inf"), float("nan"), "UNDERFLOW_DW", []
    kappa_cancel = max(1.0, norm_W_sum / norm_dW)
    if kappa_cancel * EPS_FP64 > 1e-6:
        recs = [
            {
                "anchor_idx": i,
                "c_abs": c_abs_list[i],
                "c_norm": c_abs_list[i] / max(norm_dW * h_norms[i], UNDERFLOW_FLOOR),
                "status": "FAIL_NUMERICAL",
            }
            for i in range(len(c_abs_list))
        ]
        return "FAIL_NUMERICAL", kappa_cancel, float("nan"), "CATASTROPHIC_CANCELLATION", recs
    tol_rel = min(1e-9, max(1e-12, 64.0 * EPS_FP64 * dim_factor * kappa_cancel))
    recs, overall, branch = [], "PASS_FEASIBLE", "REGULAR_POSTCHECK_PASS"
    for i, (c_abs, nh) in enumerate(zip(c_abs_list, h_norms)):
        if nh == 0.0:
            recs.append({"anchor_idx": i, "c_abs": 0.0, "c_norm": 0.0, "status": "PASS_FEASIBLE"})
            continue
        c_scale = norm_dW * nh
        if nh <= UNDERFLOW_FLOOR or c_scale <= UNDERFLOW_FLOOR:
            recs.append({"anchor_idx": i, "c_abs": c_abs, "c_norm": float("nan"), "status": "FAIL_NUMERICAL"})
            overall, branch = "FAIL_NUMERICAL", "UNDERFLOW_ANCHOR"
            continue
        c_norm = c_abs / c_scale
        st = "PASS_FEASIBLE" if c_norm >= -tol_rel else "FAIL_POSTCHECK"
        if st != "PASS_FEASIBLE" and overall == "PASS_FEASIBLE":
            overall, branch = "FAIL_POSTCHECK", "CONSTRAINT_VIOLATED"
        recs.append({"anchor_idx": i, "c_abs": c_abs, "c_norm": c_norm, "status": st})
    return overall, kappa_cancel, tol_rel, branch, recs


def factored_m5_solve_certified(
    module_id: str,
    B_old: np.ndarray,
    A_old: np.ndarray,
    B_new: np.ndarray,
    A_new: np.ndarray,
    anchors: List[FactoredAnchor],
    rank_rtol: float = 1e-12,
    margin_gamma: float = DEFAULT_MARGIN_GAMMA,
    max_margin_iters: int = DEFAULT_MAX_MARGIN_ITERS,
    max_margin_shift_ratio: Optional[float] = DEFAULT_MAX_MARGIN_SHIFT_RATIO,
    inject_solver_error: Optional[BaseException] = None,
) -> Dict[str, Any]:
    """
    Monotone fixed-point certified FP32-safe Factored M5 solver (ZERO dense d_out x d_in matrices).
    Note: reuses Z_s = (U_r^T B_tilde) A_tilde -> G_s = Vt_r.T @ (s_r[:,None] * Z_s) when full-rank
    or computes exact factored (B_new.T @ B_tilde) @ A_tilde so truncated tiny singular values are
    still rigorously accounted for in the FP32 cast bound!
    """
    if inject_solver_error is not None:
        raise inject_solver_error

    B_old = np.asarray(B_old, dtype=np.float64)
    A_old = np.asarray(A_old, dtype=np.float64)
    B_new = np.asarray(B_new, dtype=np.float64)
    A_new = np.asarray(A_new, dtype=np.float64)
    d_out, d_in = B_new.shape[0], A_new.shape[1]
    dim_factor = math.sqrt(float(d_out * d_in))
    m = len(anchors)

    if not (
        np.all(np.isfinite(B_old)) and np.all(np.isfinite(A_old))
        and np.all(np.isfinite(B_new)) and np.all(np.isfinite(A_new))
    ):
        return {
            "status": "FAIL_NUMERICAL", "activated": False, "A_final": A_old.copy(),
            "delta_A": np.zeros_like(A_old), "fp_certified": False, "fp_iters": 0,
            "diag": {"module_id": module_id, "code_branch": "NONFINITE_INPUT", "eff_rank": 0, "cond_B": "inf",
                     "norm_dW_candidate": float("nan"), "c_before": [float("nan")] * m, "c_after": [float("nan")] * m,
                     "c_before_norm": [float("nan")] * m, "c_after_norm": [float("nan")] * m,
                     "tol_rel": float("nan"), "pre_margins": [0.0] * m, "final_bounds": [0.0] * m,
                     "margin_shift_ratio": float("nan"), "delta_A_ratio": float("nan"), "dW_corr_ratio": float("nan")},
        }

    if m == 0 or (np.array_equal(B_new, B_old) and np.array_equal(A_new, A_old)):
        br = "NO_ANCHORS" if m == 0 else "EXACT_ZERO_UPDATE"
        return {
            "status": "PASS_FEASIBLE", "activated": False, "A_final": A_new.copy(),
            "delta_A": np.zeros_like(A_new), "fp_certified": True, "fp_iters": 0,
            "diag": {"module_id": module_id, "code_branch": br, "eff_rank": -1, "cond_B": 1.0,
                     "norm_dW_candidate": 0.0, "c_before": [0.0] * m, "c_after": [0.0] * m,
                     "c_before_norm": [0.0] * m, "c_after_norm": [0.0] * m,
                     "tol_rel": 0.0, "pre_margins": [0.0] * m, "final_bounds": [0.0] * m,
                     "margin_shift_ratio": 0.0, "delta_A_ratio": 0.0, "dW_corr_ratio": 0.0},
        }

    norm_W_old = factored_frob_norm_qr(B_old, A_old)
    norm_W_new = factored_frob_norm_qr(B_new, A_new)
    h_norms = [anc.frob_norm_qr() for anc in anchors]
    B_d = np.concatenate([B_new, B_old], axis=1)
    A_d = np.concatenate([A_new, -A_old], axis=0)
    cand_norm = factored_frob_norm_qr(B_d, A_d)
    c_before = [factored_inner_product(B_d, A_d, anc.B_tilde, anc.A_tilde) for anc in anchors]
    pre_st, k_can_pre, tol_pre, branch_pre, pre_recs = postcheck_diag(
        c_before, cand_norm, norm_W_old + norm_W_new, h_norms, d_out, d_in
    )
    c_before_norm = [r["c_norm"] for r in pre_recs] if pre_recs else [float("nan")] * m

    def _pack(status: str, act: bool, Af: np.ndarray, dA: np.ndarray, c_aft: List[float], c_aft_n: List[float],
              tr: float, br: str, eff_r: int, cB: float, cert: bool, iters: int,
              pre_mu: List[float], fin_bnd: List[float], m_shift: float, dA_ratio: float, dW_ratio: float,
              kc: float = 1.0, norm_dw_f: float = 0.0):
        return {
            "status": status, "activated": act, "A_final": Af, "delta_A": dA,
            "fp_certified": cert, "fp_iters": iters,
            "diag": {
                "module_id": module_id, "code_branch": br, "eff_rank": eff_r,
                "cond_B": cB if math.isfinite(cB) else "inf",
                "norm_W_old": norm_W_old, "norm_W_new": norm_W_new,
                "norm_dW_candidate": cand_norm, "norm_dW_fp64_final": norm_dw_f,
                "c_before": c_before, "c_after": c_aft,
                "c_before_norm": c_before_norm, "c_after_norm": c_aft_n,
                "kappa_cancel": kc if math.isfinite(kc) else "inf",
                "tol_rel": tr if math.isfinite(tr) else float("nan"),
                "pre_margins": pre_mu, "final_bounds": fin_bnd,
                "margin_shift_ratio": m_shift, "delta_A_ratio": dA_ratio, "dW_corr_ratio": dW_ratio,
            },
        }

    if pre_st == "PASS_FEASIBLE":
        return _pack("PASS_FEASIBLE", False, A_new.copy(), np.zeros_like(A_new), c_before, c_before_norm,
                     tol_pre, "PRECHECK_ALREADY_FEASIBLE", -1, 1.0, True, 0, [0.0] * m, [0.0] * m, 0.0, 0.0, 0.0, k_can_pre, cand_norm)
    if pre_st == "FAIL_NUMERICAL":
        return _pack("FAIL_NUMERICAL", False, A_old.copy(), np.zeros_like(A_old), c_before, c_before_norm,
                     tol_pre, f"PRECHECK_{branch_pre}", -1, float("inf"), False, 0, [0.0] * m, [0.0] * m, float("nan"), 0.0, 0.0, k_can_pre, cand_norm)

    U_b, s_b, Vt_b = np.linalg.svd(B_new, full_matrices=False)
    s_max = float(s_b[0]) if len(s_b) > 0 else 0.0
    mask = (s_b > rank_rtol * s_max) if s_max > UNDERFLOW_FLOOR else np.zeros_like(s_b, dtype=bool)
    eff_rank = int(np.sum(mask))
    cond_B = float(s_max / s_b[mask][-1]) if eff_rank > 0 else float("inf")
    if eff_rank == 0:
        return _pack("FAIL_RANK", False, A_old.copy(), np.zeros_like(A_old), c_before, c_before_norm,
                     tol_pre, "SVD_RANK_ZERO", 0, float("inf"), False, 0, [0.0] * m, [0.0] * m, float("nan"), 0.0, 0.0, k_can_pre, cand_norm)

    U_r, s_r, Vt_r = U_b[:, mask], s_b[mask], Vt_b[mask, :]
    Z_list = [(U_r.T @ anc.B_tilde) @ anc.A_tilde for anc in anchors]
    z_norms = [float(np.linalg.norm(Z)) for Z in Z_list]

    for s_idx, rec in enumerate(pre_recs):
        if rec["status"] != "PASS_FEASIBLE" and h_norms[s_idx] > UNDERFLOW_FLOOR and z_norms[s_idx] <= 1e-12 * h_norms[s_idx]:
            return _pack("FAIL_INFEASIBLE", False, A_old.copy(), np.zeros_like(A_old), c_before, c_before_norm,
                         tol_pre, "ZERO_PROJECTION_UNREPRESENTABLE", eff_rank, cond_B, False, 0, [0.0] * m, [0.0] * m, float("nan"), 0.0, 0.0, k_can_pre, cand_norm)

    active = [i for i in range(m) if h_norms[i] > UNDERFLOW_FLOOR and z_norms[i] > 1e-12 * h_norms[i]]
    if not active or cand_norm <= UNDERFLOW_FLOOR:
        return _pack("FAIL_INFEASIBLE", False, A_old.copy(), np.zeros_like(A_old), c_before, c_before_norm,
                     tol_pre, "NO_ACTIVE_REPRESENTABLE_ANCHORS", eff_rank, cond_B, False, 0, [0.0] * m, [0.0] * m, float("nan"), 0.0, 0.0, k_can_pre, cand_norm)

    Z_hat = [Z_list[i] / z_norms[i] for i in active]
    m_act = len(active)
    K_hat = np.array([[float(np.sum(Z_hat[i] * Z_hat[j])) for j in range(m_act)] for i in range(m_act)])

    def _solve_qp_rhs(margins: List[float]) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray]], str]:
        b_hat = np.array([(-c_before[orig_i] + margins[orig_i]) / (z_norms[orig_i] * cand_norm) for orig_i in active])
        qp = solve_dual_qp_kkt_strict(K_hat, b_hat)
        if qp["status"] != "PASS_FEASIBLE":
            return None, qp["status"]
        lam_hat = qp["lam"]
        Y_sum = sum((float(lam_hat[a_i]) * cand_norm) * Z_hat[a_i] for a_i in range(m_act))
        dA = Vt_r.T @ (Y_sum / s_r[:, None])
        Af = A_new + dA
        if not np.all(np.isfinite(Af)):
            return None, "FAIL_NUMERICAL"
        return (Af, dA), "PASS_FEASIBLE"

    abs_G_list = [np.abs((B_new.T @ anc.B_tilde) @ anc.A_tilde) if anc.width > 0 else np.zeros_like(A_new) for anc in anchors]
    norm_dA_cand = float(np.linalg.norm(A_new - A_old))

    sol0, st0 = _solve_qp_rhs([0.0] * m)
    if sol0 is None:
        smap = "FAIL_INFEASIBLE" if st0 == "FAIL_INFEASIBLE" else "FAIL_NUMERICAL"
        return _pack(smap, False, A_old.copy(), np.zeros_like(A_old), c_before, c_before_norm,
                     tol_pre, f"QP_ZERO_{st0}", eff_rank, cond_B, False, 0, [0.0] * m, [0.0] * m, float("nan"), 0.0, 0.0, k_can_pre, cand_norm)
    A_zero, dA_zero = sol0

    if margin_gamma <= 0.0:
        A_final, delta_A = A_zero, dA_zero
        pre_margins = [0.0] * m
        final_bounds = [factored_fp32_cast_bound_from_G(A_final, abs_G_list[i]) for i in range(m)]
        fp_iters, fp_certified, margin_shift_ratio = 1, False, 0.0
    else:
        fp64_guard0 = [64.0 * EPS_FP64 * dim_factor * (norm_W_old + norm_W_new) * h_norms[i] for i in range(m)]
        mu = [margin_gamma * (factored_fp32_cast_bound_from_G(A_zero, abs_G_list[i]) + fp64_guard0[i]) for i in range(m)]
        pre_margins = list(mu)
        A_final, delta_A = A_zero, dA_zero
        final_bounds = [0.0] * m
        fp_certified, fp_iters, margin_shift_ratio = False, 0, 0.0

        for it in range(1, max_margin_iters + 1):
            fp_iters = it
            sol_k, st_k = _solve_qp_rhs(mu)
            if sol_k is None:
                smap = "FAIL_INFEASIBLE" if st_k == "FAIL_INFEASIBLE" else "FAIL_NUMERICAL"
                return _pack(smap, False, A_old.copy(), np.zeros_like(A_old), c_before, c_before_norm,
                             tol_pre, f"MARGIN_QP_{st_k}_IT{it}", eff_rank, cond_B, False, it, pre_margins, final_bounds, float("nan"), 0.0, 0.0, k_can_pre, cand_norm)
            A_k, dA_k = sol_k
            shift_dw = factored_frob_norm_qr(B_new, A_k - A_zero)
            margin_shift_ratio = float(shift_dw / max(cand_norm, UNDERFLOW_FLOOR))
            if max_margin_shift_ratio is not None and margin_shift_ratio > max_margin_shift_ratio:
                return _pack("FAIL_INFEASIBLE", False, A_old.copy(), np.zeros_like(A_old), c_before, c_before_norm,
                             tol_pre, "MARGIN_EXCESS_PERTURBATION", eff_rank, cond_B, False, it, pre_margins, final_bounds, margin_shift_ratio, 0.0, 0.0, k_can_pre, cand_norm)

            norm_W_k = factored_frob_norm_qr(B_new, A_k)
            b_k = [factored_fp32_cast_bound_from_G(A_k, abs_G_list[i]) for i in range(m)]
            g_k = [64.0 * EPS_FP64 * dim_factor * (norm_W_old + norm_W_k) * h_norms[i] for i in range(m)]
            B_dk = np.concatenate([B_new, B_old], axis=1)
            A_dk = np.concatenate([A_k, -A_old], axis=0)
            c_k = [factored_inner_product(B_dk, A_dk, anc.B_tilde, anc.A_tilde) for anc in anchors]

            if all(c_k[i] >= b_k[i] + g_k[i] for i in active):
                A_final, delta_A = A_k, dA_k
                final_bounds = b_k
                fp_certified = True
                break
            mu = [max(mu[i], margin_gamma * (b_k[i] + g_k[i])) for i in range(m)]
            final_bounds = b_k

        if not fp_certified:
            return _pack("FAIL_INFEASIBLE", False, A_old.copy(), np.zeros_like(A_old), c_before, c_before_norm,
                         tol_pre, "MARGIN_FIXPOINT_NONCONVERGENT", eff_rank, cond_B, False, fp_iters, pre_margins, final_bounds, margin_shift_ratio, 0.0, 0.0, k_can_pre, cand_norm)

    B_df = np.concatenate([B_new, B_old], axis=1)
    A_df = np.concatenate([A_final, -A_old], axis=0)
    norm_dW_fin = factored_frob_norm_qr(B_df, A_df)
    norm_W_fin = factored_frob_norm_qr(B_new, A_final)
    c_after = [factored_inner_product(B_df, A_df, anc.B_tilde, anc.A_tilde) for anc in anchors]
    post_st, k_can_post, tol_post, branch_post, post_recs = postcheck_diag(
        c_after, norm_dW_fin, norm_W_old + norm_W_fin, h_norms, d_out, d_in
    )
    c_after_norm = [r["c_norm"] for r in post_recs] if post_recs else [float("nan")] * m
    dA_ratio = float(np.linalg.norm(delta_A) / max(norm_dA_cand, 1e-30))
    dW_corr_ratio = float(factored_frob_norm_qr(B_new, delta_A) / max(cand_norm, 1e-30))

    if post_st != "PASS_FEASIBLE":
        return _pack(post_st, False, A_old.copy(), np.zeros_like(A_old), c_after, c_after_norm,
                     tol_post, f"POSTCHECK_{branch_post}", eff_rank, cond_B, False, fp_iters,
                     pre_margins, final_bounds, margin_shift_ratio, dA_ratio, dW_corr_ratio, k_can_post, norm_dW_fin)
    return _pack("PASS_FEASIBLE", True, A_final, delta_A, c_after, c_after_norm,
                 tol_post, "M5_CORRECTED_PASS", eff_rank, cond_B, fp_certified, fp_iters,
                 pre_margins, final_bounds, margin_shift_ratio, dA_ratio, dW_corr_ratio, k_can_post, norm_dW_fin)
