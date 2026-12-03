"""Reference implementation of Phase 2.3 basis-invariant subspace metrics (NumPy).

Strictly implements PHASE_2_3_PREREGISTRATION.md Section 3.3.C and
PHASE_2_3_PREFREEZE_TESTS.md Section 2.3 without modifying any training source code.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple
import numpy as np


class SubspaceMetricError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def _default_tolerances(dtype: np.dtype) -> Tuple[float, float, float]:
    """Returns provisional (tol_orth, tol_bnd, tau_clip) for FP64 / FP32."""
    if dtype == np.float64:
        return 1e-11, 1e-12, 1e-12
    if dtype == np.float32:
        return 1e-5, 1e-5, 1e-5
    raise SubspaceMetricError("INVALID_SHAPE", f"Unsupported dtype: {dtype}")


def validate_orthonormal_matrix(
    X: np.ndarray,
    name: str,
    tol_orth: Optional[float] = None,
) -> Dict[str, Any]:
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        raise SubspaceMetricError("INVALID_SHAPE", f"{name} must be a 2D numpy ndarray.")
    if not np.isfinite(X).all():
        raise SubspaceMetricError("NON_FINITE_INPUT", f"{name} contains NaN or Inf.")
    d_in, k_cols = X.shape
    if tol_orth is None:
        tol_orth, _, _ = _default_tolerances(X.dtype)
    if k_cols == 0:
        return {"shape": [d_in, k_cols], "dtype": str(X.dtype), "frob_err": 0.0, "max_abs_err": 0.0}
    gram = X.T @ X
    eye = np.eye(k_cols, dtype=X.dtype)
    diff = gram - eye
    frob_err = float(np.linalg.norm(diff, ord="fro"))
    max_abs_err = float(np.max(np.abs(diff)))
    if frob_err > tol_orth:
        raise SubspaceMetricError(
            "INVALID_NON_ORTHONORMAL_INPUT",
            f"{name} column orthonormality failed: ||X.T@X - I||_F={frob_err:.3e} > tol_orth={tol_orth:.3e}",
        )
    return {"shape": [d_in, k_cols], "dtype": str(X.dtype), "frob_err": frob_err, "max_abs_err": max_abs_err}


def check_and_clip_energy(
    raw_value: float,
    low: float,
    high: float,
    tau_clip: float,
    metric_name: str,
) -> Tuple[float, float]:
    """Preserves raw value, clips only within tau_clip, else raises NUMERIC_BOUND_VIOLATION."""
    if not math.isfinite(raw_value):
        raise SubspaceMetricError("NUMERIC_BOUND_VIOLATION", f"{metric_name} is non-finite: {raw_value}")
    if raw_value < low - tau_clip or raw_value > high + tau_clip:
        raise SubspaceMetricError(
            "NUMERIC_BOUND_VIOLATION",
            f"{metric_name}={raw_value:.6e} outside [{low}, {high}] beyond tau_clip={tau_clip:.3e}",
        )
    clipped = min(max(raw_value, low), high)
    return float(raw_value), float(clipped)


def compute_subspace_metrics(
    Q_perp: np.ndarray,
    U_det: np.ndarray,
    tol_orth: Optional[float] = None,
    tol_bnd: Optional[float] = None,
    tau_clip: Optional[float] = None,
) -> Dict[str, Any]:
    """Computes shared-SVD subspace metrics with strict input validation and zero eye(d_in)."""
    if not isinstance(Q_perp, np.ndarray) or not isinstance(U_det, np.ndarray):
        raise SubspaceMetricError("INVALID_SHAPE", "Q_perp and U_det must be numpy ndarrays.")
    if Q_perp.ndim != 2 or U_det.ndim != 2:
        raise SubspaceMetricError("INVALID_SHAPE", f"Expected 2D matrices, got {Q_perp.ndim}D and {U_det.ndim}D.")
    if Q_perp.shape[0] != U_det.shape[0]:
        raise SubspaceMetricError(
            "INVALID_SHAPE",
            f"Row dimension mismatch: Q_perp={Q_perp.shape}, U_det={U_det.shape}",
        )
    if Q_perp.dtype != U_det.dtype:
        raise SubspaceMetricError("INVALID_SHAPE", f"dtype mismatch: {Q_perp.dtype} vs {U_det.dtype}")

    d_orth, d_bnd, d_clip = _default_tolerances(Q_perp.dtype)
    tol_orth = d_orth if tol_orth is None else tol_orth
    tol_bnd = d_bnd if tol_bnd is None else tol_bnd
    tau_clip = d_clip if tau_clip is None else tau_clip

    q_info = validate_orthonormal_matrix(Q_perp, "Q_perp", tol_orth=tol_orth)
    u_info = validate_orthonormal_matrix(U_det, "U_det", tol_orth=tol_orth)

    d_in, m_true = Q_perp.shape
    _, k_det = U_det.shape
    p = min(m_true, k_det)
    gamma = 1.0 / math.sqrt(2.0)

    svd_calls = 0
    if p > 0:
        M = Q_perp.T @ U_det  # (m_true, k_det)
        sigmas = np.linalg.svd(M, compute_uv=False)
        svd_calls = 1
        m_cov = int(np.sum(sigmas >= gamma))
        spurious_subspace_dim = int((k_det - p) + np.sum(sigmas < gamma))
        boundary_ambiguous = bool(np.any(np.abs(sigmas - gamma) <= tol_bnd))
        m_frob_sq = float(np.sum(M * M))
    else:
        M = np.zeros((m_true, k_det), dtype=Q_perp.dtype)
        sigmas = np.array([], dtype=Q_perp.dtype)
        m_cov = 0
        spurious_subspace_dim = int(k_det)
        boundary_ambiguous = False
        m_frob_sq = 0.0

    # Low-rank projection ONLY (NEVER construct eye(d_in))
    if k_det == 0:
        raw_spur_e, clipped_spur_e = 0.0, 0.0
    elif m_true == 0:
        N = U_det
        raw_spur_e, clipped_spur_e = check_and_clip_energy(
            float(np.sum(N * N)), 0.0, float(k_det), tau_clip, "spurious_subspace_energy"
        )
    else:
        N = U_det - Q_perp @ M
        raw_spur_e, clipped_spur_e = check_and_clip_energy(
            float(np.sum(N * N)), 0.0, float(k_det), tau_clip, "spurious_subspace_energy"
        )

    if m_true == 0:
        subspace_miss_fraction: Optional[float] = None
        rank_deficit_fraction: Optional[float] = None
        raw_uncov_e: Optional[float] = None
        clipped_uncov_e: Optional[float] = None
    else:
        subspace_miss_fraction = 1.0 if k_det == 0 else float(1.0 - m_cov / m_true)
        rank_deficit_fraction = float(max(0, m_true - k_det) / m_true)
        raw_u = float(1.0 - m_frob_sq / m_true)
        raw_uncov_e, clipped_uncov_e = check_and_clip_energy(
            raw_u, 0.0, 1.0, tau_clip, "uncovered_gt_energy"
        )

    return {
        "m_true": m_true,
        "k_det": k_det,
        "p": p,
        "svd_calls": svd_calls,
        "sigmas": [float(x) for x in sigmas],
        "m_cov": m_cov,
        "subspace_miss_fraction": subspace_miss_fraction,
        "spurious_subspace_dim": spurious_subspace_dim,
        "rank_deficit_fraction": rank_deficit_fraction,
        "raw_uncovered_gt_energy": raw_uncov_e,
        "uncovered_gt_energy": clipped_uncov_e,
        "raw_spurious_subspace_energy": raw_spur_e,
        "spurious_subspace_energy": clipped_spur_e,
        "boundary_ambiguous": boundary_ambiguous,
        "q_orth_info": q_info,
        "u_orth_info": u_info,
    }
