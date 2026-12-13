"""AGSO-LoRA Phase 2.3 Frozen Confirmatory Runner (F0-F6).

Implements the pre-registered Phase 2.3 confirmatory protocol:
  - F0: Dead-code removal, 5-class IEEE-754 FP32 SubspaceBank numerical reliability,
        frozen seed protocol (Python/NumPy/PyTorch CPU+CUDA + cuDNN deterministic flags),
        explicit Data_Split_Seed=42 vs Train_Seed separation, and config SHA-256 hash.
  - F1: Standalone `a_proj_only` variant (lam_b=0, no prev_b_snapshots).
  - F2: Parameterized `a_proj_layers` / `b_anchor_layers` in {none, all, shallow, mid, deep}
        and `b_norm_mode` in {raw_sum, layer_matched_sum} (defaults locked to mid / all / raw_sum).
  - F3: `svd_mode` in {raw, norm_cols} (default locked to "raw").
  - F4: `tau` pass-through supporting `tau=float("inf")` in "agso" mode (equivalent to strict
        orthogonal projection while recording gate_ratio=1.0 and R_removed).
  - F5: Full `@torch.no_grad()` diagnostics (R_removed + quantiles, peak VRAM, CUDA-synced
        projection microbenchmarks, A_t singular spectrum, shared-SVD subspace metrics with
        strict 4-class error checking, and full GSM8K 80-sample raw text + dual failure rates).
  - F6: Optional WP5 extensions (self_anchor raw text logging, multi-branch `fair_olora`, `ewc`).

Historical scripts (e.g. `train_loop4.py`) are left untouched.
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

os.environ["TOKENIZERS_PARALLELISM"] = "false"

DATA_SPLIT_SEED = 42
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
TRAIN_SAMPLES = 400
EVAL_SAMPLES = 120
GSM8K_EVAL_SAMPLES = 80
MMLU_EVAL_SAMPLES = 160
EPOCHS = 2
BATCH_SIZE = 4
GRAD_ACCUM = 4
LR = 2e-4
MAX_LEN = 384
LORA_R = 16
LORA_ALPHA = 32
TARGET_MODULES = ["q_proj", "v_proj", "up_proj", "down_proj"]

FP32_TINY = float(torch.finfo(torch.float32).tiny)  # 2^-126 ~= 1.17549435e-38
INV_SQRT2 = 1.0 / math.sqrt(2.0)

VALID_LAYER_SCOPES = ("none", "all", "shallow", "mid", "deep")
VALID_B_NORM_MODES = ("raw_sum", "layer_matched_sum")
VALID_SVD_MODES = ("raw", "norm_cols")
VALID_METHODS = (
    "seq_lora",
    "b_anchor_only",
    "a_proj_only",
    "mid_agso_lora",
    "o_lora_shared",
    "fair_olora",
    "ewc",
    "mid_agso_self_anchor",
)


# ============================================================
# Explicit 4-Class Error Hierarchy (Phase 2.3 Section 3.3.C)
# ============================================================
class SubspaceMetricError(ValueError):
    """Base class for strict subspace metric validation errors."""

    error_code: str = "SUBSPACE_METRIC_ERROR"


class InvalidShapeError(SubspaceMetricError):
    error_code = "INVALID_SHAPE"


class NonFiniteInputError(SubspaceMetricError):
    error_code = "NON_FINITE_INPUT"


class InvalidNonOrthonormalInputError(SubspaceMetricError):
    error_code = "INVALID_NON_ORTHONORMAL_INPUT"


class NumericBoundViolationError(SubspaceMetricError):
    error_code = "NUMERIC_BOUND_VIOLATION"


# ============================================================
# F0: Frozen Seed & Configuration Protocol
# ============================================================
def set_seed_frozen(seed: int) -> str:
    """Freeze Python, NumPy, PyTorch CPU/CUDA RNGs and cuDNN flags (F0)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return (
        f"Data_Split_Seed={DATA_SPLIT_SEED}; Train_Seed={seed}; "
        f"seeded=[python,numpy,torch_cpu,torch_cuda]; "
        f"epoch_shuffle=Random(seed+100*t+ep); "
        f"cudnn_deterministic=True; cudnn_benchmark=False; "
        f"full_gpu_determinism=NOT_GUARANTEED"
    )


@dataclass
class Phase23RunConfig:
    run_id: str
    method: str
    model_name: str = MODEL_NAME
    train_seed: int = 42
    data_split_seed: int = DATA_SPLIT_SEED
    lam_b: float = 0.05
    agso_tau: float = -0.15
    selective_mode: str = "agso"
    a_proj_layers: str = "mid"
    b_anchor_layers: str = "all"
    b_norm_mode: str = "raw_sum"
    svd_mode: str = "raw"
    energy_threshold: float = 0.95
    max_basis_dim: int = 64
    enable_diagnostics: bool = True
    self_anchor_max_cot_tokens: int = 160
    ewc_lambda: float = 0.4
    epochs: int = EPOCHS
    max_train_samples: int = TRAIN_SAMPLES

    def validate(self) -> None:
        if self.method not in VALID_METHODS:
            raise ValueError(f"Unsupported method: {self.method}")
        if self.a_proj_layers not in VALID_LAYER_SCOPES:
            raise ValueError(f"Unsupported a_proj_layers: {self.a_proj_layers}")
        if self.b_anchor_layers not in VALID_LAYER_SCOPES:
            raise ValueError(f"Unsupported b_anchor_layers: {self.b_anchor_layers}")
        if self.b_norm_mode not in VALID_B_NORM_MODES:
            raise ValueError(f"Unsupported b_norm_mode: {self.b_norm_mode}")
        if self.svd_mode not in VALID_SVD_MODES:
            raise ValueError(f"Unsupported svd_mode: {self.svd_mode}")

    def config_hash(self) -> str:
        payload = asdict(self)
        # Handle float('inf') cleanly in JSON serialization
        if isinstance(payload.get("agso_tau"), float) and math.isinf(payload["agso_tau"]):
            payload["agso_tau"] = "+inf" if payload["agso_tau"] > 0 else "-inf"
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


# ============================================================
# F2: Layer-Scope Selection & B-Anchor Regularization
# ============================================================
def extract_layer_index(module_name: str) -> Optional[int]:
    parts = module_name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def layer_in_scope(module_name: str, scope: str, num_layers: int = 28) -> bool:
    if scope == "none":
        return False
    if scope == "all":
        return True
    idx = extract_layer_index(module_name)
    if idx is None:
        return False
    mid_lo = int(num_layers * 0.30)
    mid_hi = int(num_layers * 0.75)
    if scope == "mid":
        return mid_lo <= idx <= mid_hi
    if scope == "shallow":
        return idx < mid_lo
    if scope == "deep":
        return idx > mid_hi
    raise ValueError(f"Unknown scope: {scope}")


def compute_b_anchor_loss(
    named_params: Sequence[Tuple[str, torch.Tensor]],
    prev_b_snapshots: Dict[str, torch.Tensor],
    b_anchor_layers: str = "all",
    b_norm_mode: str = "raw_sum",
    num_layers: int = 28,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Compute B-anchor L2 loss with optional layer_matched_sum scaling (F2)."""
    if b_anchor_layers == "none" or not prev_b_snapshots:
        return torch.tensor(0.0, device=device)

    b_reg: Optional[torch.Tensor] = None
    active_layers = set()
    for name, param in named_params:
        if "lora_B" not in name or not param.requires_grad:
            continue
        if name not in prev_b_snapshots:
            continue
        if not layer_in_scope(name, b_anchor_layers, num_layers=num_layers):
            continue
        snap = prev_b_snapshots[name].to(device=param.device, dtype=param.dtype)
        term = torch.sum((param - snap) ** 2)
        b_reg = term if b_reg is None else b_reg + term
        l_idx = extract_layer_index(name)
        if l_idx is not None:
            active_layers.add(l_idx)

    if b_reg is None:
        return torch.tensor(0.0, device=device)

    if b_norm_mode == "raw_sum":
        return b_reg
    if b_norm_mode == "layer_matched_sum":
        n_active = len(active_layers)
        if n_active > 0:
            return b_reg * (float(num_layers) / float(n_active))
        return b_reg
    raise ValueError(f"Unsupported b_norm_mode: {b_norm_mode}")


# ============================================================
# F0 + F3 + F4 + F5: SubspaceBank with 5-Class IEEE-754 Guards
# ============================================================
class SubspaceBank:
    def __init__(
        self,
        energy_threshold: float = 0.95,
        max_basis_dim: int = 64,
        svd_mode: str = "raw",
    ):
        if svd_mode not in VALID_SVD_MODES:
            raise ValueError(f"Unsupported svd_mode: {svd_mode}")
        self.energy_threshold = float(energy_threshold)
        self.max_basis_dim = int(max_basis_dim)
        self.svd_mode = svd_mode
        self.bases: Dict[str, torch.Tensor] = {}
        self.conflict_ratios: List[float] = []
        self.warnings: Dict[str, int] = {
            "non_finite_subspace_input": 0,
            "true_underflow_warning": 0,
            "subnormal_energy_skipped": 0,
            "exact_zero_skipped": 0,
        }
        self.last_update_status: Dict[str, str] = {}

    @torch.no_grad()
    def update_from_lora_a(
        self,
        module_name: str,
        lora_a_weight: torch.Tensor,
        return_diagnostics: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Five-class FP32 reliability guard + pure-signal energy normalization (F0/F3)."""
        new_vecs = lora_a_weight.detach().float().t()  # (d_in, r)
        diag: Dict[str, Any] = {"module": module_name, "svd_mode": self.svd_mode}

        # Class 1: NaN / Inf (including squared-sum overflow)
        if not torch.isfinite(new_vecs).all():
            self.warnings["non_finite_subspace_input"] += 1
            self.last_update_status[module_name] = "non_finite_subspace_input"
            diag["status"] = "non_finite_subspace_input"
            return diag if return_diagnostics else None

        sq = new_vecs * new_vecs
        new_energy_t = torch.sum(sq)
        if not torch.isfinite(new_energy_t):
            self.warnings["non_finite_subspace_input"] += 1
            self.last_update_status[module_name] = "non_finite_subspace_input"
            diag["status"] = "non_finite_subspace_input"
            return diag if return_diagnostics else None

        new_energy = float(new_energy_t.item())

        # Class 2: Exact zero
        if bool((new_vecs == 0).all().item()):
            self.warnings["exact_zero_skipped"] += 1
            self.last_update_status[module_name] = "exact_zero_skipped"
            diag["status"] = "exact_zero_skipped"
            return diag if return_diagnostics else None

        # Class 3: True underflow to zero (non-zero elements but sum(x^2) == 0.0)
        if new_energy == 0.0:
            self.warnings["true_underflow_warning"] += 1
            self.last_update_status[module_name] = "true_underflow_warning"
            diag["status"] = "true_underflow_warning"
            return diag if return_diagnostics else None

        # Class 4: Subnormal energy (0 < new_energy < FP32_TINY) -> skip for reliability
        if new_energy < FP32_TINY:
            self.warnings["subnormal_energy_skipped"] += 1
            self.last_update_status[module_name] = "subnormal_energy_skipped"
            diag["status"] = "subnormal_energy_skipped"
            return diag if return_diagnostics else None

        # Class 5: Normal finite non-zero energy
        vecs_for_svd = new_vecs
        if self.svd_mode == "norm_cols":
            col_norms = torch.linalg.norm(new_vecs, dim=0, keepdim=True)
            valid_cols = col_norms.squeeze(0) > 0
            if not bool(valid_cols.any().item()):
                self.warnings["exact_zero_skipped"] += 1
                self.last_update_status[module_name] = "exact_zero_skipped"
                diag["status"] = "exact_zero_skipped"
                return diag if return_diagnostics else None
            vecs_for_svd = new_vecs[:, valid_cols] / col_norms[:, valid_cols]

        if module_name in self.bases:
            combined = torch.cat([self.bases[module_name].to(vecs_for_svd.device), vecs_for_svd], dim=1)
        else:
            combined = vecs_for_svd

        u, s, _ = torch.linalg.svd(combined, full_matrices=False)
        s_sq = s * s
        total_energy = torch.sum(s_sq)
        if not torch.isfinite(total_energy) or float(total_energy.item()) == 0.0:
            self.warnings["non_finite_subspace_input"] += 1
            self.last_update_status[module_name] = "non_finite_subspace_input"
            diag["status"] = "non_finite_subspace_input"
            return diag if return_diagnostics else None

        # Pure-signal energy normalization (no additive 1e-12 denominator bias)
        cum_energy = torch.cumsum(s_sq, dim=0) / total_energy
        thresh_t = torch.tensor(self.energy_threshold, device=s.device, dtype=s.dtype)
        k = int(torch.searchsorted(cum_energy, thresh_t).item()) + 1
        k = min(k, self.max_basis_dim, u.shape[1])
        self.bases[module_name] = u[:, :k].detach().cpu()
        self.last_update_status[module_name] = "updated"

        if return_diagnostics:
            diag["status"] = "updated"
            diag["k_retained"] = k
            diag["singular_values_top5"] = [float(x) for x in s[:5].cpu().tolist()]
            diag["boundary_gap"] = float((s[k - 1] - s[k]).item()) if k < s.numel() else None
            return diag
        return None

    def o_lora_penalty(self, lora_a_params: Dict[str, torch.Tensor]) -> torch.Tensor:
        total_loss = None
        for name, param in lora_a_params.items():
            if name not in self.bases:
                continue
            u_hist = self.bases[name].to(device=param.device, dtype=param.dtype)
            proj = torch.matmul(param, u_hist)
            term = torch.sum(proj ** 2)
            total_loss = term if total_loss is None else total_loss + term
        if total_loss is None:
            first_p = next(iter(lora_a_params.values()))
            return torch.tensor(0.0, device=first_p.device, dtype=first_p.dtype)
        return total_loss

    @torch.no_grad()
    def project_grad_agso(
        self,
        module_name: str,
        grad_a: torch.Tensor,
        tau: float = -0.15,
        selective_mode: str = "agso",
        return_energy_stats: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[float, float]]]:
        """Project gradient in FP32. Supports tau=float('inf') in 'agso' mode (F4).

        Returns (projected_grad, (removed_sq_norm, orig_sq_norm)) if return_energy_stats else (projected_grad, None).
        """
        if module_name not in self.bases or grad_a is None:
            if return_energy_stats:
                orig_sq = float(torch.sum(grad_a.float() ** 2).item()) if grad_a is not None else 0.0
                return grad_a, (0.0, orig_sq)
            return grad_a, None

        orig_dtype = grad_a.dtype
        g = grad_a.float()
        u_hist = self.bases[module_name].to(device=g.device, dtype=torch.float32)

        if selective_mode == "strict":
            proj_conflict = torch.matmul(torch.matmul(g, u_hist), u_hist.t())
            g_proj = g - proj_conflict
        else:
            coeffs = torch.matmul(g, u_hist)  # (r, k)
            row_norms = torch.norm(g, dim=1, keepdim=True).clamp(min=1e-8)
            update_cos = -coeffs / row_norms
            conflict_mask = (update_cos < tau).float()
            self.conflict_ratios.append(float(conflict_mask.mean().item()))
            gated_coeffs = coeffs * conflict_mask
            proj_conflict = torch.matmul(gated_coeffs, u_hist.t())
            g_proj = g - proj_conflict

        energy_stats = None
        if return_energy_stats:
            orig_sq = float(torch.sum(g * g).item())
            removed_sq = float(torch.sum((g - g_proj) ** 2).item())
            energy_stats = (removed_sq, orig_sq)

        return g_proj.to(orig_dtype), energy_stats


# ============================================================
# F5: R_removed, GSM8K Parser, and Shared-SVD Subspace Metrics
# ============================================================
def compute_r_removed(
    removed_sq_sum: float,
    orig_sq_sum: float,
    eps: float = 1e-12,
) -> float:
    """Exact R_removed definition from Phase 2.3 Section 3.2."""
    if orig_sq_sum <= 0.0:
        return 0.0
    return float(removed_sq_sum / (orig_sq_sum + eps))


def summarize_r_removed(step_values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not step_values:
        return {"count": 0, "mean": None, "P50": None, "P90": None, "P99": None, "max": None}
    arr = np.asarray(step_values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "P50": float(np.percentile(arr, 50)),
        "P90": float(np.percentile(arr, 90)),
        "P99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def parse_gsm8k_prediction(pred_txt: str) -> Dict[str, Any]:
    """Aligned with train_loop4.py L333-342; reports strict #### and fallback extraction."""
    m = re.search(r"####\s*([-+]?\d[\d,\.]*)", pred_txt)
    if m:
        return {
            "pred_num": m.group(1).replace(",", "").strip(),
            "strict_hash_matched": True,
            "extracted": True,
        }
    nums = re.findall(r"[-+]?\d[\d,\.]*", pred_txt)
    if nums:
        return {
            "pred_num": nums[-1].replace(",", "").strip(),
            "strict_hash_matched": False,
            "extracted": True,
        }
    return {
        "pred_num": "",
        "strict_hash_matched": False,
        "extracted": False,
    }


def evaluate_gsm8k_predictions(
    pred_texts: Sequence[str],
    gold_nums: Sequence[str],
) -> Dict[str, Any]:
    """Compute accuracy plus strict_hash_failure_rate and total_extraction_failure_rate."""
    n = len(gold_nums)
    if len(pred_texts) != n:
        raise ValueError(f"Mismatched lengths: {len(pred_texts)} vs {n}")
    if n == 0:
        return {
            "accuracy": 0.0,
            "strict_hash_failure_rate": 0.0,
            "total_extraction_failure_rate": 0.0,
            "n_samples": 0,
            "records": [],
        }

    correct = 0
    strict_fail = 0
    total_fail = 0
    records = []
    for idx, (ptxt, gold) in enumerate(zip(pred_texts, gold_nums)):
        parsed = parse_gsm8k_prediction(ptxt)
        if not parsed["strict_hash_matched"]:
            strict_fail += 1
        if not parsed["extracted"]:
            total_fail += 1
        is_ok = parsed["pred_num"] == gold and parsed["pred_num"] != ""
        if is_ok:
            correct += 1
        records.append({
            "idx": idx,
            "gold_num": gold,
            "pred_num": parsed["pred_num"],
            "strict_hash_matched": parsed["strict_hash_matched"],
            "extracted": parsed["extracted"],
            "correct": is_ok,
            "pred_txt": ptxt,
        })

    return {
        "accuracy": 100.0 * correct / n,
        "strict_hash_failure_rate": strict_fail / n,
        "total_extraction_failure_rate": total_fail / n,
        "n_samples": n,
        "records": records,
    }


def clip_metric_checked(
    raw_value: float,
    low: float,
    high: float,
    tau_clip: float = 1e-5,
    metric_name: str = "metric",
) -> Tuple[float, float]:
    """Preserve raw_value; clip only tiny numeric overshoot <= tau_clip, else raise NUMERIC_BOUND_VIOLATION."""
    if not math.isfinite(raw_value):
        raise NonFiniteInputError(f"{metric_name} is non-finite: {raw_value}")
    if raw_value < low - tau_clip or raw_value > high + tau_clip:
        raise NumericBoundViolationError(
            f"{metric_name} raw value {raw_value} violates [{low}, {high}] beyond tau_clip={tau_clip}"
        )
    clipped = min(max(raw_value, low), high)
    return raw_value, clipped


def _validate_orthonormal_matrix(
    mat: torch.Tensor,
    name: str,
    tol_orth: Optional[float] = None,
) -> Tuple[int, int]:
    if not isinstance(mat, torch.Tensor) or mat.ndim != 2:
        raise InvalidShapeError(f"{name} must be a 2D tensor, got shape {getattr(mat, 'shape', None)}")
    if not torch.isfinite(mat).all():
        raise NonFiniteInputError(f"{name} contains NaN or Inf")
    d_in, k = mat.shape
    if k == 0:
        return d_in, k
    if tol_orth is None:
        tol_orth = 1e-11 if mat.dtype == torch.float64 else 1e-5
    gram = mat.t() @ mat
    eye_k = torch.eye(k, device=mat.device, dtype=mat.dtype)
    orth_err = float(torch.linalg.norm(gram - eye_k, ord="fro").item())
    if orth_err > tol_orth:
        raise InvalidNonOrthonormalInputError(
            f"{name} is not column-orthonormal: ||X^T X - I||_F = {orth_err:.3e} > tol_orth={tol_orth:.3e}"
        )
    return d_in, k


@torch.no_grad()
def evaluate_subspace_metrics(
    q_perp: torch.Tensor,
    u_det: torch.Tensor,
    tol_orth: Optional[float] = None,
    tol_bnd: Optional[float] = None,
    tau_clip: Optional[float] = None,
) -> Dict[str, Any]:
    """Shared-SVD subspace metrics (Phase 2.3 Section 3.3.C).

    - Enforces INVALID_SHAPE, NON_FINITE_INPUT, INVALID_NON_ORTHONORMAL_INPUT, NUMERIC_BOUND_VIOLATION.
    - Never allocates torch.eye(d_in); computes N = u_det - q_perp @ M directly.
    - Uses ONE shared SVD of M = q_perp^T @ u_det for both subspace_miss_fraction & spurious_subspace_dim.
    - Distinguishes raw_classification vs boundary_ambiguous (never alters raw_classification).
    """
    d_q, m_true = _validate_orthonormal_matrix(q_perp, "q_perp", tol_orth=tol_orth)
    d_u, k_det = _validate_orthonormal_matrix(u_det, "u_det", tol_orth=tol_orth)
    if d_q != d_u:
        raise InvalidShapeError(f"Row mismatch: q_perp has d_in={d_q}, u_det has d_in={d_u}")

    if tol_bnd is None:
        tol_bnd = 1e-12 if q_perp.dtype == torch.float64 else 1e-5
    if tau_clip is None:
        tau_clip = 1e-10 if q_perp.dtype == torch.float64 else 1e-5

    # Empty boundary cases (#8)
    if m_true == 0:
        raw_spur_e = float(k_det)
        _, clip_spur_e = clip_metric_checked(raw_spur_e, 0.0, float(k_det), tau_clip=tau_clip, metric_name="spurious_subspace_energy")
        return {
            "m_true": 0,
            "k_det": k_det,
            "m_cov": 0,
            "subspace_miss_fraction": None,
            "spurious_subspace_dim": k_det,
            "rank_deficit_fraction": None,
            "raw_uncovered_gt_energy": None,
            "uncovered_gt_energy": None,
            "raw_spurious_subspace_energy": raw_spur_e,
            "spurious_subspace_energy": clip_spur_e,
            "raw_novel_a_subspace_coverage": None,
            "novel_a_subspace_coverage": None,
            "boundary_ambiguous": False,
            "singular_values": [],
        }

    if k_det == 0:
        return {
            "m_true": m_true,
            "k_det": 0,
            "m_cov": 0,
            "subspace_miss_fraction": 1.0,
            "spurious_subspace_dim": 0,
            "rank_deficit_fraction": 1.0,
            "raw_uncovered_gt_energy": 1.0,
            "uncovered_gt_energy": 1.0,
            "raw_spurious_subspace_energy": 0.0,
            "spurious_subspace_energy": 0.0,
            "raw_novel_a_subspace_coverage": 0.0,
            "novel_a_subspace_coverage": 0.0,
            "boundary_ambiguous": False,
            "singular_values": [],
        }

    # Align compute dtype without losing precision if mixed
    compute_dtype = torch.float64 if (q_perp.dtype == torch.float64 or u_det.dtype == torch.float64) else torch.float32
    q_c = q_perp.to(dtype=compute_dtype)
    u_c = u_det.to(dtype=compute_dtype, device=q_c.device)

    # Single shared SVD on M = Q_perp^T @ U_det (m_true x k_det)
    m_mat = q_c.t() @ u_c
    svals = torch.linalg.svdvals(m_mat)  # length p = min(m_true, k_det)
    svals_list = [float(x) for x in svals.cpu().tolist()]

    # Strict raw_classification at gamma = 1/sqrt(2); boundary_ambiguous is diagnostic only
    m_cov = sum(1 for sv in svals_list if sv >= INV_SQRT2)
    boundary_ambiguous = any(abs(sv - INV_SQRT2) <= tol_bnd for sv in svals_list)
    spurious_dim = k_det - m_cov
    miss_frac = 1.0 - (m_cov / float(m_true))
    rank_deficit = max(0, m_true - k_det) / float(m_true)

    # Continuous energy metrics via low-rank N = U_det - Q_perp @ M (no torch.eye(d_in))
    m_frob_sq = float(torch.sum(m_mat * m_mat).item())
    raw_cov = m_frob_sq / float(m_true)
    raw_uncov = 1.0 - raw_cov
    n_mat = u_c - (q_c @ m_mat)
    raw_spur_e = float(torch.sum(n_mat * n_mat).item())

    _, clip_cov = clip_metric_checked(raw_cov, 0.0, 1.0, tau_clip=tau_clip, metric_name="novel_a_subspace_coverage")
    _, clip_uncov = clip_metric_checked(raw_uncov, 0.0, 1.0, tau_clip=tau_clip, metric_name="uncovered_gt_energy")
    _, clip_spur_e = clip_metric_checked(raw_spur_e, 0.0, float(k_det), tau_clip=tau_clip, metric_name="spurious_subspace_energy")

    return {
        "m_true": m_true,
        "k_det": k_det,
        "m_cov": m_cov,
        "subspace_miss_fraction": miss_frac,
        "spurious_subspace_dim": spurious_dim,
        "rank_deficit_fraction": rank_deficit,
        "raw_uncovered_gt_energy": raw_uncov,
        "uncovered_gt_energy": clip_uncov,
        "raw_spurious_subspace_energy": raw_spur_e,
        "spurious_subspace_energy": clip_spur_e,
        "raw_novel_a_subspace_coverage": raw_cov,
        "novel_a_subspace_coverage": clip_cov,
        "boundary_ambiguous": boundary_ambiguous,
        "singular_values": svals_list,
    }


# ============================================================
# Locked Continual Metrics (Identical to Loops 1-4)
# ============================================================
@dataclass
class ContinualMetrics:
    op: float
    bwt: float
    fwt: float
    held_out_retention: float
    ccs: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "OP": round(self.op, 4),
            "BWT": round(self.bwt, 4),
            "FWT": round(self.fwt, 4),
            "HeldOut_Retention": round(self.held_out_retention, 4),
            "CCS": round(self.ccs, 4),
        }


def compute_continual_metrics(
    acc_matrix: List[List[float]],
    zero_shot_acc: List[float],
    held_out_init: float,
    held_out_final: float,
) -> ContinualMetrics:
    t_cnt = len(acc_matrix)
    op = sum(acc_matrix[t_cnt - 1][i] for i in range(t_cnt)) / t_cnt
    bwt = sum(acc_matrix[t_cnt - 1][i] - acc_matrix[i][i] for i in range(t_cnt - 1)) / (t_cnt - 1)
    fwt = sum(acc_matrix[i - 1][i] - zero_shot_acc[i] for i in range(1, t_cnt)) / (t_cnt - 1)
    retention = 100.0 * min(1.0, held_out_final / held_out_init) if held_out_init > 0 else 0.0
    ccs = 0.5 * op + 0.3 * retention + 0.2 * max(0.0, 100.0 + bwt)
    return ContinualMetrics(op=op, bwt=bwt, fwt=fwt, held_out_retention=retention, ccs=ccs)


# ============================================================
# Runtime Helpers (Lazy HF/PEFT imports for Kaggle GPU runs)
# ============================================================
def ensure_runtime_packages() -> None:
    for pkg in ["peft", "datasets", "accelerate"]:
        try:
            __import__(pkg)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def build_datasets(data_split_seed: int = DATA_SPLIT_SEED) -> Tuple[List[Dict], List[Dict]]:
    """Build locked 4-task stream + MMLU-mini using explicit data_split_seed=42."""
    ensure_runtime_packages()
    from datasets import load_dataset

    rng = random.Random(data_split_seed)

    ds1 = load_dataset("zeroshot/twitter-financial-news-sentiment")
    lbl1 = {0: "A", 1: "B", 2: "C"}

    def fmt_t1(ex):
        prompt = (
            "Classify the financial sentiment of the following headline into one option.\n"
            f"Headline: {ex['text']}\n"
            "Options:\nA. Bearish\nB. Bullish\nC. Neutral\nAnswer:"
        )
        return {"prompt": prompt, "answer": lbl1[ex["label"]], "choices": ["A", "B", "C"]}

    t1_train = [fmt_t1(x) for x in ds1["train"]]
    t1_eval = [fmt_t1(x) for x in ds1["validation"]]
    rng.shuffle(t1_train)
    rng.shuffle(t1_eval)

    ds2 = load_dataset("allenai/ai2_arc", "ARC-Challenge")
    valid_letters = {"A", "B", "C", "D"}
    num_to_let = {"1": "A", "2": "B", "3": "C", "4": "D"}

    def fmt_t2(ex):
        ans = num_to_let.get(ex["answerKey"], ex["answerKey"])
        if ans not in valid_letters or len(ex["choices"]["text"]) < 4:
            return None
        opts = "\n".join(f"{l}. {t}" for l, t in zip(["A", "B", "C", "D"], ex["choices"]["text"][:4]))
        prompt = f"Answer the multiple-choice science question with A, B, C, or D.\nQuestion: {ex['question']}\n{opts}\nAnswer:"
        return {"prompt": prompt, "answer": ans, "choices": ["A", "B", "C", "D"]}

    t2_train = [y for y in (fmt_t2(x) for x in ds2["train"]) if y is not None]
    t2_eval = [y for y in (fmt_t2(x) for x in ds2["test"]) if y is not None]
    rng.shuffle(t2_train)
    rng.shuffle(t2_eval)

    ds3 = load_dataset("openai/gsm8k", "main")

    def fmt_t3(ex):
        m = re.search(r"####\s*([-+]?\d[\d,\.]*)", ex["answer"])
        gold_num = m.group(1).replace(",", "").strip() if m else ""
        prompt = f"Solve the math problem step by step and end with '#### <number>'.\nProblem: {ex['question']}\nSolution:"
        return {"prompt": prompt, "answer": ex["answer"].strip(), "gold_num": gold_num, "choices": None}

    t3_train = [fmt_t3(x) for x in ds3["train"]]
    t3_eval = [fmt_t3(x) for x in ds3["test"]]
    rng.shuffle(t3_train)
    rng.shuffle(t3_eval)

    ds4 = load_dataset("SetFit/ag_news")
    lbl4 = {0: "A", 1: "B", 2: "C", 3: "D"}

    def fmt_t4(ex):
        prompt = (
            "Classify the news article topic into one option.\n"
            f"Article: {ex['text'][:350]}\n"
            "Options:\nA. World\nB. Sports\nC. Business\nD. Sci/Tech\nAnswer:"
        )
        return {"prompt": prompt, "answer": lbl4[ex["label"]], "choices": ["A", "B", "C", "D"]}

    t4_train = [fmt_t4(x) for x in ds4["train"]]
    t4_eval = [fmt_t4(x) for x in ds4["test"]]
    rng.shuffle(t4_train)
    rng.shuffle(t4_eval)

    ds_mmlu = load_dataset("cais/mmlu", "all", split="test")
    lbl_m = {0: "A", 1: "B", 2: "C", 3: "D"}
    indices = list(range(len(ds_mmlu)))
    rng.shuffle(indices)
    mmlu_eval = []
    for idx in indices[:MMLU_EVAL_SAMPLES]:
        ex = ds_mmlu[idx]
        opts = "\n".join(f"{l}. {c}" for l, c in zip(["A", "B", "C", "D"], ex["choices"][:4]))
        prompt = f"Answer the multiple-choice question with A, B, C, or D.\nQuestion: {ex['question']}\n{opts}\nAnswer:"
        mmlu_eval.append({"prompt": prompt, "answer": lbl_m[ex["answer"]], "choices": ["A", "B", "C", "D"]})

    tasks = [
        {"name": "T1_Finance", "type": "mc", "train": t1_train[:TRAIN_SAMPLES], "eval": t1_eval[:EVAL_SAMPLES]},
        {"name": "T2_ARC_Science", "type": "mc", "train": t2_train[:TRAIN_SAMPLES], "eval": t2_eval[:EVAL_SAMPLES]},
        {"name": "T3_GSM8K_Math", "type": "gsm8k", "train": t3_train[:TRAIN_SAMPLES], "eval": t3_eval[:GSM8K_EVAL_SAMPLES]},
        {"name": "T4_AGNews", "type": "mc", "train": t4_train[:TRAIN_SAMPLES], "eval": t4_eval[:EVAL_SAMPLES]},
    ]
    return tasks, mmlu_eval


@torch.no_grad()
def eval_mc_task(model, tokenizer, samples: List[Dict], device: torch.device) -> Tuple[float, float]:
    model.eval()
    correct_c = 0
    correct_f = 0
    letter_ids = {}
    for letter in ["A", "B", "C", "D"]:
        ids = tokenizer.encode(" " + letter, add_special_tokens=False)
        letter_ids[letter] = ids[-1]

    for ex in samples:
        enc = tokenizer(ex["prompt"], return_tensors="pt", truncation=True, max_length=MAX_LEN).to(device)
        out = model(**enc)
        last_logits = out.logits[0, -1, :]
        scores = {c: last_logits[letter_ids[c]].item() for c in ex["choices"]}
        pred_c = max(scores, key=scores.get)
        if pred_c == ex["answer"]:
            correct_c += 1

        top_tok = tokenizer.decode([int(torch.argmax(last_logits).item())]).strip().upper()
        pred_f = top_tok[0] if top_tok else ""
        if pred_f == ex["answer"]:
            correct_f += 1

    n = len(samples)
    return 100.0 * correct_c / n, 100.0 * correct_f / n


@torch.no_grad()
def eval_gsm8k_task(
    model,
    tokenizer,
    samples: List[Dict],
    device: torch.device,
    batch_size: int = 16,
    return_full_diag: bool = False,
) -> Tuple[float, Optional[Dict[str, Any]]]:
    model.eval()
    tokenizer.padding_side = "left"
    pred_texts: List[str] = []
    gold_nums: List[str] = []
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        prompts = [x["prompt"] for x in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to(device)
        gen = model.generate(
            **enc,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        prompt_len = enc["input_ids"].shape[1]
        for idx, ex in enumerate(batch):
            pred_txt = tokenizer.decode(gen[idx][prompt_len:], skip_special_tokens=True)
            pred_texts.append(pred_txt)
            gold_nums.append(ex["gold_num"])
    tokenizer.padding_side = "right"
    diag = evaluate_gsm8k_predictions(pred_texts, gold_nums)
    return diag["accuracy"], (diag if return_full_diag else None)


def run_experiment(
    cfg: Phase23RunConfig,
    tasks: List[Dict],
    mmlu_eval: List[Dict],
) -> Dict[str, Any]:
    """Execute one frozen Phase 2.3 continual learning run (F0-F6)."""
    cfg.validate()
    ensure_runtime_packages()
    import peft.import_utils as _peft_iu

    _peft_iu.is_torchao_available = lambda: False
    try:
        import peft.tuners.lora.torchao as _peft_tao

        _peft_tao.is_torchao_available = lambda: False
    except Exception:
        pass
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    t0 = time.time()
    seed_impl = set_seed_frozen(cfg.train_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device)
    base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.05,
        target_modules=TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    num_layers = getattr(model.config, "num_hidden_layers", 28)
    bank = SubspaceBank(
        energy_threshold=cfg.energy_threshold,
        max_basis_dim=cfg.max_basis_dim,
        svd_mode=cfg.svd_mode,
    )
    prev_b_snapshots: Dict[str, torch.Tensor] = {}
    ewc_fisher: Dict[str, torch.Tensor] = {}
    ewc_prev_params: Dict[str, torch.Tensor] = {}

    # Effective layer scopes by method
    use_a_proj = cfg.method in ("a_proj_only", "mid_agso_lora", "mid_agso_self_anchor")
    use_b_anchor = cfg.method in ("b_anchor_only", "mid_agso_lora", "mid_agso_self_anchor") and cfg.lam_b > 0

    zero_shot_acc: List[float] = []
    zero_shot_free: List[float] = []
    for task in tasks:
        if task["type"] == "mc":
            c_acc, f_acc = eval_mc_task(model, tokenizer, task["eval"], device)
        else:
            c_acc, _ = eval_gsm8k_task(model, tokenizer, task["eval"], device, return_full_diag=False)
            f_acc = c_acc
        zero_shot_acc.append(c_acc)
        zero_shot_free.append(f_acc)
    ho_init, ho_init_free = eval_mc_task(model, tokenizer, mmlu_eval, device)

    acc_matrix: List[List[float]] = []
    free_matrix: List[List[float]] = []
    task_losses: Dict[str, List[float]] = {}
    r_removed_per_task: Dict[str, Dict[str, Optional[float]]] = {}
    proj_time_ms_per_task: Dict[str, float] = {}
    gsm8k_eval_diags: Dict[str, Any] = {}
    self_anchor_logs: Dict[str, List[Dict[str, str]]] = {}
    subspace_update_diags: Dict[str, List[Dict[str, Any]]] = {}
    nan_detected = False

    try:
        for t_idx, task in enumerate(tasks):
            model.train()
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=0.01)

            train_data = list(task["train"][: cfg.max_train_samples])

            # F6 optional self-anchor logging
            if cfg.method == "mid_agso_self_anchor" and t_idx > 0:
                model.eval()
                anchor_prompts = [
                    ("mc", "Answer the multiple-choice question with A, B, C, or D.\nQuestion: Which property stays conserved in an isolated physical system?\nA. Entropy\nB. Total energy\nC. Temperature\nD. Volume\nAnswer:"),
                    ("mc", "Classify the financial sentiment of the following headline into one option.\nHeadline: Quarterly earnings matched consensus estimates with stable operating margins.\nOptions:\nA. Bearish\nB. Bullish\nC. Neutral\nAnswer:"),
                    ("cot", "Solve the math problem step by step and end with '#### <number>'.\nProblem: A notebook costs $4 and a pen costs $2. How much do 3 notebooks and 2 pens cost?\nSolution:"),
                    ("cot", "Solve the math problem step by step and end with '#### <number>'.\nProblem: A train travels 60 miles per hour for 2.5 hours. How many miles does it travel?\nSolution:"),
                ]
                anchors = []
                logs = []
                with torch.no_grad():
                    for idx_a in range(20):
                        kind, p_txt = anchor_prompts[idx_a % len(anchor_prompts)]
                        enc_a = tokenizer(p_txt, return_tensors="pt", truncation=True, max_length=MAX_LEN).to(device)
                        max_tok = cfg.self_anchor_max_cot_tokens if kind == "cot" else 16
                        gen_a = model.generate(**enc_a, max_new_tokens=max_tok, do_sample=False, pad_token_id=tokenizer.pad_token_id)
                        ans_a = tokenizer.decode(gen_a[0][enc_a["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                        if ans_a:
                            cleaned = ans_a if kind == "cot" else ans_a.split("\n")[0][:16]
                            anchors.append({"prompt": p_txt, "answer": cleaned, "choices": None})
                            logs.append({"kind": kind, "raw_generation": ans_a, "cleaned": cleaned})
                self_anchor_logs[task["name"]] = logs
                train_data.extend(anchors)
                model.train()

            total_steps = max(1, math.ceil(len(train_data) / (BATCH_SIZE * GRAD_ACCUM)) * cfg.epochs)
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=max(2, total_steps // 10),
                num_training_steps=total_steps,
            )

            losses_this_task: List[float] = []
            r_removed_steps: List[float] = []
            proj_ms_total = 0.0
            optimizer.zero_grad()

            for epoch in range(cfg.epochs):
                random.Random(cfg.train_seed + t_idx * 100 + epoch).shuffle(train_data)
                step_acc = 0
                for b_start in range(0, len(train_data), BATCH_SIZE):
                    batch = train_data[b_start : b_start + BATCH_SIZE]
                    input_ids_list, labels_list = [], []
                    for ex in batch:
                        p_ids = tokenizer.encode(ex["prompt"], add_special_tokens=True)
                        a_ids = tokenizer.encode(" " + ex["answer"] + tokenizer.eos_token, add_special_tokens=False)
                        full = (p_ids + a_ids)[:MAX_LEN]
                        lbl = ([-100] * len(p_ids) + a_ids)[:MAX_LEN]
                        input_ids_list.append(full)
                        labels_list.append(lbl)

                    max_b = max(len(x) for x in input_ids_list)
                    pad_id = tokenizer.pad_token_id
                    inp = torch.tensor([x + [pad_id] * (max_b - len(x)) for x in input_ids_list], dtype=torch.long, device=device)
                    attn = torch.tensor([[1] * len(x) + [0] * (max_b - len(x)) for x in input_ids_list], dtype=torch.long, device=device)
                    lbl_t = torch.tensor([x + [-100] * (max_b - len(x)) for x in labels_list], dtype=torch.long, device=device)

                    with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.float16):
                        out = model(input_ids=inp, attention_mask=attn, labels=lbl_t)
                        loss = out.loss.float()

                    if cfg.method == "o_lora_shared" and t_idx > 0:
                        lora_a = {n: p for n, p in model.named_parameters() if "lora_A" in n and p.requires_grad}
                        loss = loss + 0.5 * bank.o_lora_penalty(lora_a)
                    elif cfg.method == "ewc" and t_idx > 0 and ewc_fisher:
                        ewc_reg = torch.tensor(0.0, device=device)
                        for n, p in model.named_parameters():
                            if p.requires_grad and n in ewc_fisher:
                                ewc_reg = ewc_reg + torch.sum(ewc_fisher[n].to(device) * (p - ewc_prev_params[n].to(device)) ** 2)
                        loss = loss + 0.5 * cfg.ewc_lambda * ewc_reg
                    elif use_b_anchor and t_idx > 0 and prev_b_snapshots:
                        b_reg = compute_b_anchor_loss(
                            list(model.named_parameters()),
                            prev_b_snapshots,
                            b_anchor_layers=cfg.b_anchor_layers,
                            b_norm_mode=cfg.b_norm_mode,
                            num_layers=num_layers,
                            device=device,
                        )
                        loss = loss + cfg.lam_b * b_reg

                    if torch.isnan(loss) or torch.isinf(loss):
                        nan_detected = True
                        break

                    (loss / GRAD_ACCUM).backward()
                    losses_this_task.append(float(loss.item()))
                    step_acc += 1

                    if step_acc % GRAD_ACCUM == 0 or (b_start + BATCH_SIZE) >= len(train_data):
                        if use_a_proj and t_idx > 0:
                            _sync_if_cuda(device)
                            t_p0 = time.perf_counter()
                            step_removed_sq = 0.0
                            step_orig_sq = 0.0
                            for n, p in model.named_parameters():
                                if "lora_A" in n and p.requires_grad and p.grad is not None:
                                    if layer_in_scope(n, cfg.a_proj_layers, num_layers=num_layers):
                                        p.grad, estats = bank.project_grad_agso(
                                            n,
                                            p.grad,
                                            tau=cfg.agso_tau,
                                            selective_mode=cfg.selective_mode,
                                            return_energy_stats=cfg.enable_diagnostics,
                                        )
                                        if estats is not None:
                                            step_removed_sq += estats[0]
                                            step_orig_sq += estats[1]
                            _sync_if_cuda(device)
                            proj_ms_total += (time.perf_counter() - t_p0) * 1000.0
                            if cfg.enable_diagnostics:
                                r_removed_steps.append(compute_r_removed(step_removed_sq, step_orig_sq))

                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad()

            task_losses[task["name"]] = [round(losses_this_task[0], 4), round(losses_this_task[-1], 4)] if losses_this_task else []
            r_removed_per_task[task["name"]] = summarize_r_removed(r_removed_steps)
            proj_time_ms_per_task[task["name"]] = round(proj_ms_total, 4)

            # Update subspace bank / B snapshots / EWC Fisher
            t_sub_diags: List[Dict[str, Any]] = []
            if use_a_proj or cfg.method == "o_lora_shared":
                for n, p in model.named_parameters():
                    if "lora_A" in n and p.requires_grad:
                        scope = "all" if cfg.method == "o_lora_shared" else cfg.a_proj_layers
                        if layer_in_scope(n, scope, num_layers=num_layers):
                            d_upd = bank.update_from_lora_a(n, p, return_diagnostics=cfg.enable_diagnostics)
                            if d_upd is not None:
                                t_sub_diags.append(d_upd)
            if use_b_anchor:
                for n, p in model.named_parameters():
                    if "lora_B" in n and p.requires_grad and layer_in_scope(n, cfg.b_anchor_layers, num_layers=num_layers):
                        prev_b_snapshots[n] = p.detach().float().cpu().clone()
            if cfg.method == "ewc":
                for n, p in model.named_parameters():
                    if p.requires_grad:
                        ewc_prev_params[n] = p.detach().float().cpu().clone()
                        g_sq = (p.grad.detach().float().cpu() ** 2) if p.grad is not None else torch.zeros_like(p.detach().float().cpu())
                        ewc_fisher[n] = ewc_fisher.get(n, torch.zeros_like(g_sq)) + g_sq
            if cfg.enable_diagnostics and t_sub_diags:
                subspace_update_diags[task["name"]] = t_sub_diags

            row_c, row_f = [], []
            for eval_t in tasks:
                if eval_t["type"] == "mc":
                    c_acc, f_acc = eval_mc_task(model, tokenizer, eval_t["eval"], device)
                else:
                    c_acc, g_diag = eval_gsm8k_task(
                        model, tokenizer, eval_t["eval"], device, return_full_diag=cfg.enable_diagnostics
                    )
                    f_acc = c_acc
                    if g_diag is not None:
                        gsm8k_eval_diags[f"after_{task['name']}"] = g_diag
                row_c.append(round(c_acc, 2))
                row_f.append(round(f_acc, 2))
            acc_matrix.append(row_c)
            free_matrix.append(row_f)

        ho_final, ho_final_free = eval_mc_task(model, tokenizer, mmlu_eval, device)
        metrics = compute_continual_metrics(acc_matrix, zero_shot_acc, ho_init, ho_final)
        metrics_free = compute_continual_metrics(free_matrix, zero_shot_free, ho_init_free, ho_final_free)
        peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0
        avg_conflict_ratio = round(sum(bank.conflict_ratios) / len(bank.conflict_ratios), 6) if bank.conflict_ratios else None

        return {
            "run_id": cfg.run_id,
            "config_hash": cfg.config_hash(),
            "seed_implementation": seed_impl,
            "config": {
                **asdict(cfg),
                "agso_tau": "+inf" if math.isinf(cfg.agso_tau) and cfg.agso_tau > 0 else cfg.agso_tau,
            },
            "wall_time_min": round((time.time() - t0) / 60.0, 2),
            "peak_vram_mb": peak_vram_mb,
            "nan_detected": nan_detected,
            "zero_shot_acc": [round(x, 2) for x in zero_shot_acc],
            "acc_matrix": acc_matrix,
            "free_matrix": free_matrix,
            "held_out_init": round(ho_init, 2),
            "held_out_final": round(ho_final, 2),
            "metrics": metrics.to_dict(),
            "metrics_free": metrics_free.to_dict(),
            "spurious_gap_final": round(metrics.op - metrics_free.op, 4),
            "avg_agso_conflict_gate_ratio": avg_conflict_ratio,
            "subspace_warnings": dict(bank.warnings),
            "r_removed_per_task": r_removed_per_task,
            "proj_time_ms_per_task": proj_time_ms_per_task,
            "gsm8k_eval_diags": gsm8k_eval_diags,
            "self_anchor_logs": self_anchor_logs,
            "subspace_update_diags": subspace_update_diags,
            "task_losses": task_losses,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    finally:
        for _var_name in (
            "optimizer",
            "scheduler",
            "trainable_params",
            "prev_b_snapshots",
            "ewc_fisher",
            "ewc_prev_params",
            "bank",
            "model",
            "base_model",
        ):
            if _var_name in locals():
                del locals()[_var_name]
        # Explicitly drop strong references on local variables
        optimizer = None
        scheduler = None
        trainable_params = None
        prev_b_snapshots = None
        ewc_fisher = None
        ewc_prev_params = None
        bank = None
        model = None
        base_model = None
        gc.collect()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

# ============================================================
# Phase 2.4 High-Forgetting 6-Task Stress Benchmark Calibration Pilot
# ============================================================
STRESS_TRAIN_SAMPLES = 800
STRESS_EPOCHS = 3
STRESS_LR = 5e-4


@torch.no_grad()
def eval_mc_task_general(model, tokenizer, samples: List[Dict], device: torch.device) -> Tuple[float, float]:
    """Generalized MC evaluator supporting A-E and Yes/No choices."""
    model.eval()
    correct_c = 0
    correct_f = 0
    choice_token_ids: Dict[str, int] = {}
    for ex in samples:
        for c in ex["choices"]:
            if c not in choice_token_ids:
                ids = tokenizer.encode(" " + c, add_special_tokens=False)
                choice_token_ids[c] = ids[-1]

    for ex in samples:
        enc = tokenizer(ex["prompt"], return_tensors="pt", truncation=True, max_length=MAX_LEN).to(device)
        out = model(**enc)
        last_logits = out.logits[0, -1, :]
        scores = {c: last_logits[choice_token_ids[c]].item() for c in ex["choices"]}
        pred_c = max(scores, key=scores.get)
        if pred_c == ex["answer"]:
            correct_c += 1

        top_tok = tokenizer.decode([int(torch.argmax(last_logits).item())]).strip().upper()
        ans_upper = ex["answer"].strip().upper()
        if top_tok.startswith(ans_upper[0]) and (len(ans_upper) == 1 or top_tok.startswith(ans_upper)):
            correct_f += 1

    n = len(samples)
    return 100.0 * correct_c / n, 100.0 * correct_f / n


def build_stress_datasets(data_split_seed: int = DATA_SPLIT_SEED) -> Tuple[List[Dict], List[Dict]]:
    """6-task high-interference continual stream + MMLU-mini (Parquet-native HF datasets)."""
    ensure_runtime_packages()
    from datasets import load_dataset

    rng = random.Random(data_split_seed)

    # T1: Financial Sentiment (3-way A/B/C)
    ds1 = load_dataset("zeroshot/twitter-financial-news-sentiment")
    lbl1 = {0: "A", 1: "B", 2: "C"}
    def fmt_t1(ex):
        prompt = (
            "Classify the financial sentiment of the following headline into one option.\n"
            f"Headline: {ex['text']}\n"
            "Options:\nA. Bearish\nB. Bullish\nC. Neutral\nAnswer:"
        )
        return {"prompt": prompt, "answer": lbl1[ex["label"]], "choices": ["A", "B", "C"]}
    t1_tr = [fmt_t1(x) for x in ds1["train"]]
    t1_ev = [fmt_t1(x) for x in ds1["validation"]]
    rng.shuffle(t1_tr); rng.shuffle(t1_ev)

    # T2: ARC-Challenge (4-way A-D)
    ds2 = load_dataset("allenai/ai2_arc", "ARC-Challenge")
    valid_let = {"A", "B", "C", "D"}
    n2l = {"1": "A", "2": "B", "3": "C", "4": "D"}
    def fmt_t2(ex):
        ans = n2l.get(ex["answerKey"], ex["answerKey"])
        if ans not in valid_let or len(ex["choices"]["text"]) < 4:
            return None
        opts = "\n".join(f"{l}. {t}" for l, t in zip(["A", "B", "C", "D"], ex["choices"]["text"][:4]))
        prompt = f"Answer the multiple-choice science question with A, B, C, or D.\nQuestion: {ex['question']}\n{opts}\nAnswer:"
        return {"prompt": prompt, "answer": ans, "choices": ["A", "B", "C", "D"]}
    t2_tr = [y for y in (fmt_t2(x) for x in ds2["train"]) if y is not None]
    t2_ev = [y for y in (fmt_t2(x) for x in ds2["test"]) if y is not None]
    rng.shuffle(t2_tr); rng.shuffle(t2_ev)

    # T3: GSM8K CoT Math (free-form CoT ending with #### <num>)
    ds3 = load_dataset("openai/gsm8k", "main")
    def fmt_t3(ex):
        m = re.search(r"####\s*([-+]?\d[\d,\.]*)", ex["answer"])
        gold_num = m.group(1).replace(",", "").strip() if m else ""
        prompt = f"Solve the math problem step by step and end with '#### <number>'.\nProblem: {ex['question']}\nSolution:"
        return {"prompt": prompt, "answer": ex["answer"].strip(), "gold_num": gold_num, "choices": None}
    t3_tr = [fmt_t3(x) for x in ds3["train"]]
    t3_ev = [fmt_t3(x) for x in ds3["test"]]
    rng.shuffle(t3_tr); rng.shuffle(t3_ev)

    # T4: BoolQ Reading Comprehension (Yes / No format shift!)
    ds4 = load_dataset("google/boolq")
    def fmt_t4(ex):
        ans = "Yes" if ex["answer"] else "No"
        prompt = (
            "Read the passage and answer the question with Yes or No.\n"
            f"Passage: {ex['passage'][:450]}\n"
            f"Question: {ex['question']}?\nAnswer:"
        )
        return {"prompt": prompt, "answer": ans, "choices": ["Yes", "No"]}
    t4_tr = [fmt_t4(x) for x in ds4["train"]]
    t4_ev = [fmt_t4(x) for x in ds4["validation"]]
    rng.shuffle(t4_tr); rng.shuffle(t4_ev)

    # T5: CommonsenseQA (5-way A-E format shift!)
    ds5 = load_dataset("tau/commonsense_qa")
    valid_5 = {"A", "B", "C", "D", "E"}
    def fmt_t5(ex):
        ans = ex["answerKey"]
        if ans not in valid_5 or len(ex["choices"]["text"]) < 5:
            return None
        opts = "\n".join(f"{l}. {t}" for l, t in zip(["A", "B", "C", "D", "E"], ex["choices"]["text"][:5]))
        prompt = f"Choose the best commonsense answer (A, B, C, D, or E).\nQuestion: {ex['question']}\n{opts}\nAnswer:"
        return {"prompt": prompt, "answer": ans, "choices": ["A", "B", "C", "D", "E"]}
    t5_tr = [y for y in (fmt_t5(x) for x in ds5["train"]) if y is not None]
    t5_ev = [y for y in (fmt_t5(x) for x in ds5["validation"]) if y is not None]
    rng.shuffle(t5_tr); rng.shuffle(t5_ev)

    # T6: AG News (4-way A-D)
    ds6 = load_dataset("SetFit/ag_news")
    lbl6 = {0: "A", 1: "B", 2: "C", 3: "D"}
    def fmt_t6(ex):
        prompt = (
            "Classify the news article topic into one option.\n"
            f"Article: {ex['text'][:350]}\n"
            "Options:\nA. World\nB. Sports\nC. Business\nD. Sci/Tech\nAnswer:"
        )
        return {"prompt": prompt, "answer": lbl6[ex["label"]], "choices": ["A", "B", "C", "D"]}
    t6_tr = [fmt_t6(x) for x in ds6["train"]]
    t6_ev = [fmt_t6(x) for x in ds6["test"]]
    rng.shuffle(t6_tr); rng.shuffle(t6_ev)

    # Held-Out: MMLU-mini (160)
    ds_mmlu = load_dataset("cais/mmlu", "all", split="test")
    lbl_m = {0: "A", 1: "B", 2: "C", 3: "D"}
    indices = list(range(len(ds_mmlu)))
    rng.shuffle(indices)
    mmlu_ev = []
    for idx in indices[:MMLU_EVAL_SAMPLES]:
        ex = ds_mmlu[idx]
        opts = "\n".join(f"{l}. {c}" for l, c in zip(["A", "B", "C", "D"], ex["choices"][:4]))
        prompt = f"Answer the multiple-choice question with A, B, C, or D.\nQuestion: {ex['question']}\n{opts}\nAnswer:"
        mmlu_ev.append({"prompt": prompt, "answer": lbl_m[ex["answer"]], "choices": ["A", "B", "C", "D"]})

    tasks = [
        {"name": "T1_Finance", "type": "mc", "train": t1_tr[:STRESS_TRAIN_SAMPLES], "eval": t1_ev[:EVAL_SAMPLES]},
        {"name": "T2_ARC_Science", "type": "mc", "train": t2_tr[:STRESS_TRAIN_SAMPLES], "eval": t2_ev[:EVAL_SAMPLES]},
        {"name": "T3_GSM8K_Math", "type": "gsm8k", "train": t3_tr[:STRESS_TRAIN_SAMPLES], "eval": t3_ev[:GSM8K_EVAL_SAMPLES]},
        {"name": "T4_BoolQ", "type": "mc", "train": t4_tr[:STRESS_TRAIN_SAMPLES], "eval": t4_ev[:EVAL_SAMPLES]},
        {"name": "T5_CommonsenseQA", "type": "mc", "train": t5_tr[:STRESS_TRAIN_SAMPLES], "eval": t5_ev[:EVAL_SAMPLES]},
        {"name": "T6_AGNews", "type": "mc", "train": t6_tr[:STRESS_TRAIN_SAMPLES], "eval": t6_ev[:EVAL_SAMPLES]},
    ]
    return tasks, mmlu_ev




# ============================================================
# Phase 2.4 Four-Group Single-Seed Ablation Screen (Full Telemetry)
# ============================================================
@torch.no_grad()
def _compute_novel_retention_after_update(
    u_old: Optional[torch.Tensor],
    lora_a_weight: torch.Tensor,
    u_new: torch.Tensor,
    tol_svd: float = 1e-6,
) -> Optional[float]:
    """Measure novel_a_subspace_coverage = ||Q_perp^T U_new||_F^2 / m_true in FP32."""
    new_vecs = lora_a_weight.detach().float().t().cpu()  # (d_in, r)
    if u_old is None or u_old.shape[1] == 0:
        residual = new_vecs
    else:
        u_o = u_old.float().cpu()
        residual = new_vecs - u_o @ (u_o.t() @ new_vecs)
    u_res, s_res, _ = torch.linalg.svd(residual, full_matrices=False)
    if s_res.numel() == 0 or float(s_res[0].item()) <= tol_svd:
        return None
    keep = s_res > (tol_svd * float(s_res[0].item()))
    m_true = int(keep.sum().item())
    if m_true == 0:
        return None
    q_perp = u_res[:, keep]
    m_mat = q_perp.t() @ u_new.float().cpu()
    cov = float(torch.sum(m_mat * m_mat).item()) / float(m_true)
    return min(max(cov, 0.0), 1.0)



def _exact_b_anchor_grad_stats(
    named_params: Sequence[Tuple[str, torch.Tensor]],
    prev_b_snapshots: Dict[str, torch.Tensor],
    lam_b: float,
    b_anchor_layers: str,
    b_norm_mode: str,
    num_layers: int,
    accum_microbatches: int,
    grad_accum: int,
) -> Optional[Dict[str, float]]:
    """Compute exact analytical ||g_anchor||, ||g_ce||, and angle(g_anchor, g_ce) with zero extra backward."""
    if lam_b <= 0.0 or b_anchor_layers == "none" or not prev_b_snapshots:
        return None
    active_layers = set()
    active_items = []
    for name, param in named_params:
        if "lora_B" not in name or not param.requires_grad or param.grad is None:
            continue
        if name not in prev_b_snapshots:
            continue
        if not layer_in_scope(name, b_anchor_layers, num_layers=num_layers):
            continue
        active_items.append((name, param))
        l_idx = extract_layer_index(name)
        if l_idx is not None:
            active_layers.add(l_idx)
    if not active_items:
        return None

    layer_scale = 1.0
    if b_norm_mode == "layer_matched_sum" and len(active_layers) > 0:
        layer_scale = float(num_layers) / float(len(active_layers))
    # Each microbatch added (lam_b * layer_scale * sum ||B - B_prev||^2) / grad_accum
    # -> exact gradient contribution over accum_microbatches is:
    coeff = 2.0 * float(lam_b) * layer_scale * (float(accum_microbatches) / float(grad_accum))

    anc_sq = 0.0
    ce_sq = 0.0
    tot_sq = 0.0
    dot_ac = 0.0
    with torch.no_grad():
        for name, param in active_items:
            g_tot = param.grad.detach().float()
            snap = prev_b_snapshots[name].to(device=param.device, dtype=torch.float32)
            g_anc = coeff * (param.detach().float() - snap)
            g_ce = g_tot - g_anc
            anc_sq += float(torch.sum(g_anc * g_anc).item())
            ce_sq += float(torch.sum(g_ce * g_ce).item())
            tot_sq += float(torch.sum(g_tot * g_tot).item())
            dot_ac += float(torch.sum(g_anc * g_ce).item())

    anc_norm = math.sqrt(max(anc_sq, 0.0))
    ce_norm = math.sqrt(max(ce_sq, 0.0))
    tot_norm = math.sqrt(max(tot_sq, 0.0))
    denom = anc_norm * ce_norm
    if denom > 1e-12:
        cos_val = max(-1.0, min(1.0, dot_ac / denom))
        angle_deg = math.degrees(math.acos(cos_val))
    else:
        cos_val = 0.0
        angle_deg = 90.0
    ratio = anc_norm / (ce_norm + 1e-12)
    return {
        "anchor_grad_norm": anc_norm,
        "ce_grad_norm": ce_norm,
        "total_grad_norm": tot_norm,
        "anchor_to_ce_grad_ratio": ratio,
        "cos_anchor_ce": cos_val,
        "angle_anchor_ce_deg": angle_deg,
    }


def _summarize_scalar_series(vals: Sequence[float]) -> Dict[str, Optional[float]]:
    if not vals:
        return {"count": 0, "mean": None, "P50": None, "P90": None, "max": None, "min": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "P50": float(np.percentile(arr, 50)),
        "P90": float(np.percentile(arr, 90)),
        "max": float(np.max(arr)),
        "min": float(np.min(arr)),
    }


def run_experiment_with_mechanism_telemetry(
    cfg: Phase23RunConfig,
    tasks: List[Dict],
    mmlu_eval: List[Dict],
) -> Dict[str, Any]:
    """Exact same training/eval logic as Phase 2.4 ablation screen + Exp A & Exp B mechanism telemetry."""
    cfg.validate()
    ensure_runtime_packages()
    import peft.import_utils as _peft_iu
    _peft_iu.is_torchao_available = lambda: False
    try:
        import peft.tuners.lora.torchao as _peft_tao
        _peft_tao.is_torchao_available = lambda: False
    except Exception:
        pass
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    t0 = time.time()
    seed_impl = set_seed_frozen(cfg.train_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device)
    base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.05,
        target_modules=TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    num_layers = getattr(model.config, "num_hidden_layers", 28)
    bank = SubspaceBank(
        energy_threshold=cfg.energy_threshold,
        max_basis_dim=cfg.max_basis_dim,
        svd_mode=cfg.svd_mode,
    )
    prev_b_snapshots: Dict[str, torch.Tensor] = {}

    use_a_proj = cfg.method in ("a_proj_only", "mid_agso_lora")
    use_b_anchor = cfg.method in ("b_anchor_only", "mid_agso_lora") and cfg.lam_b > 0

    zero_shot_acc: List[float] = []
    zero_shot_free: List[float] = []
    for task in tasks:
        if task["type"] == "mc":
            c_acc, f_acc = eval_mc_task_general(model, tokenizer, task["eval"], device)
        else:
            c_acc, _ = eval_gsm8k_task(model, tokenizer, task["eval"], device, return_full_diag=False)
            f_acc = c_acc
        zero_shot_acc.append(c_acc)
        zero_shot_free.append(f_acc)
    ho_init, ho_init_free = eval_mc_task_general(model, tokenizer, mmlu_eval, device)

    acc_matrix: List[List[float]] = []
    free_matrix: List[List[float]] = []
    task_losses: Dict[str, List[float]] = {}
    r_removed_per_task: Dict[str, Dict[str, Optional[float]]] = {}
    proj_time_ms_per_task: Dict[str, float] = {}
    gsm8k_eval_diags: Dict[str, Any] = {}

    # Mechanism A telemetry
    grad_intervention_per_task: Dict[str, Dict[str, Any]] = {}
    subspace_svd_telemetry_per_task: Dict[str, Dict[str, Any]] = {}
    global_trigger_count = 0
    global_total_elements = 0
    global_removed_sq = 0.0
    global_orig_sq = 0.0
    novel_retention_per_task: Dict[str, Optional[float]] = {}

    # Mechanism B telemetry
    b_anchor_telemetry_per_task: Dict[str, Dict[str, Any]] = {}

    nan_detected = False

    try:
        for t_idx, task in enumerate(tasks):
            model.train()
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable_params, lr=STRESS_LR, weight_decay=0.01)

            train_data = list(task["train"][: cfg.max_train_samples])
            total_steps = max(1, math.ceil(len(train_data) / (BATCH_SIZE * GRAD_ACCUM)) * cfg.epochs)
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=max(2, total_steps // 10),
                num_training_steps=total_steps,
            )

            losses_this_task: List[float] = []
            ce_losses_this_task: List[float] = []
            b_anchor_scaled_losses: List[float] = []
            b_anchor_ratios: List[float] = []
            b_grad_anchor_norms: List[float] = []
            b_grad_ce_norms: List[float] = []
            b_grad_ratios: List[float] = []
            b_grad_cos: List[float] = []
            b_grad_angles: List[float] = []

            r_removed_steps: List[float] = []
            pre_proj_grad_norms: List[float] = []
            post_proj_grad_norms: List[float] = []
            proj_grad_cos_list: List[float] = []
            proj_grad_angle_list: List[float] = []
            t_trigger_count = 0
            t_total_elements = 0
            t_removed_sq = 0.0
            t_orig_sq = 0.0
            proj_ms_total = 0.0
            optimizer.zero_grad()

            for epoch in range(cfg.epochs):
                random.Random(cfg.train_seed + t_idx * 100 + epoch).shuffle(train_data)
                step_acc = 0
                micro_in_window = 0
                for b_start in range(0, len(train_data), BATCH_SIZE):
                    batch = train_data[b_start : b_start + BATCH_SIZE]
                    input_ids_list, labels_list = [], []
                    for ex in batch:
                        p_ids = tokenizer.encode(ex["prompt"], add_special_tokens=True)
                        a_ids = tokenizer.encode(" " + ex["answer"] + tokenizer.eos_token, add_special_tokens=False)
                        full = (p_ids + a_ids)[:MAX_LEN]
                        lbl = ([-100] * len(p_ids) + a_ids)[:MAX_LEN]
                        input_ids_list.append(full)
                        labels_list.append(lbl)

                    max_b = max(len(x) for x in input_ids_list)
                    pad_id = tokenizer.pad_token_id
                    inp = torch.tensor([x + [pad_id] * (max_b - len(x)) for x in input_ids_list], dtype=torch.long, device=device)
                    attn = torch.tensor([[1] * len(x) + [0] * (max_b - len(x)) for x in input_ids_list], dtype=torch.long, device=device)
                    lbl_t = torch.tensor([x + [-100] * (max_b - len(x)) for x in labels_list], dtype=torch.long, device=device)

                    with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.float16):
                        out = model(input_ids=inp, attention_mask=attn, labels=lbl_t)
                        ce_loss = out.loss.float()
                        loss = ce_loss

                    scaled_b_val = 0.0
                    if use_b_anchor and t_idx > 0 and prev_b_snapshots:
                        b_reg = compute_b_anchor_loss(
                            list(model.named_parameters()),
                            prev_b_snapshots,
                            b_anchor_layers=cfg.b_anchor_layers,
                            b_norm_mode=cfg.b_norm_mode,
                            num_layers=num_layers,
                            device=device,
                        )
                        scaled_b = cfg.lam_b * b_reg
                        scaled_b_val = float(scaled_b.item())
                        loss = loss + scaled_b

                    if torch.isnan(loss) or torch.isinf(loss):
                        nan_detected = True
                        break

                    total_l_val = float(loss.item())
                    losses_this_task.append(total_l_val)
                    ce_losses_this_task.append(float(ce_loss.item()))
                    if use_b_anchor and t_idx > 0:
                        b_anchor_scaled_losses.append(scaled_b_val)
                        b_anchor_ratios.append(scaled_b_val / (total_l_val + 1e-12))

                    (loss / GRAD_ACCUM).backward()
                    step_acc += 1
                    micro_in_window += 1

                    if step_acc % GRAD_ACCUM == 0 or (b_start + BATCH_SIZE) >= len(train_data):
                        # Exp B exact analytical gradient telemetry (zero overhead, read-only)
                        if use_b_anchor and t_idx > 0 and prev_b_snapshots:
                            gstats = _exact_b_anchor_grad_stats(
                                list(model.named_parameters()),
                                prev_b_snapshots,
                                lam_b=cfg.lam_b,
                                b_anchor_layers=cfg.b_anchor_layers,
                                b_norm_mode=cfg.b_norm_mode,
                                num_layers=num_layers,
                                accum_microbatches=micro_in_window,
                                grad_accum=GRAD_ACCUM,
                            )
                            if gstats is not None:
                                b_grad_anchor_norms.append(gstats["anchor_grad_norm"])
                                b_grad_ce_norms.append(gstats["ce_grad_norm"])
                                b_grad_ratios.append(gstats["anchor_to_ce_grad_ratio"])
                                b_grad_cos.append(gstats["cos_anchor_ce"])
                                b_grad_angles.append(gstats["angle_anchor_ce_deg"])

                        # Exp A gradient projection + pre/post norm & angle telemetry
                        if use_a_proj and t_idx > 0:
                            _sync_if_cuda(device)
                            t_p0 = time.perf_counter()
                            step_removed_sq = 0.0
                            step_orig_sq = 0.0
                            step_post_sq = 0.0
                            step_dot_pre_post = 0.0
                            for n, p in model.named_parameters():
                                if "lora_A" in n and p.requires_grad and p.grad is not None:
                                    if layer_in_scope(n, cfg.a_proj_layers, num_layers=num_layers) and n in bank.bases:
                                        with torch.no_grad():
                                            g_f = p.grad.float()
                                            u_h = bank.bases[n].to(device=g_f.device, dtype=torch.float32)
                                            coeffs = torch.matmul(g_f, u_h)
                                            row_norms = torch.norm(g_f, dim=1, keepdim=True).clamp(min=1e-8)
                                            update_cos = -coeffs / row_norms
                                            mask = (update_cos < cfg.agso_tau)
                                            t_trigger_count += int(mask.sum().item())
                                            t_total_elements += int(mask.numel())

                                        g_pre_f = p.grad.detach().float()
                                        p.grad, estats = bank.project_grad_agso(
                                            n,
                                            p.grad,
                                            tau=cfg.agso_tau,
                                            selective_mode=cfg.selective_mode,
                                            return_energy_stats=True,
                                        )
                                        if estats is not None:
                                            step_removed_sq += estats[0]
                                            step_orig_sq += estats[1]
                                        with torch.no_grad():
                                            g_post_f = p.grad.detach().float()
                                            step_post_sq += float(torch.sum(g_post_f * g_post_f).item())
                                            step_dot_pre_post += float(torch.sum(g_pre_f * g_post_f).item())
                            _sync_if_cuda(device)
                            proj_ms_total += (time.perf_counter() - t_p0) * 1000.0
                            t_removed_sq += step_removed_sq
                            t_orig_sq += step_orig_sq
                            r_removed_steps.append(compute_r_removed(step_removed_sq, step_orig_sq))
                            pre_n = math.sqrt(max(step_orig_sq, 0.0))
                            post_n = math.sqrt(max(step_post_sq, 0.0))
                            pre_proj_grad_norms.append(pre_n)
                            post_proj_grad_norms.append(post_n)
                            if pre_n * post_n > 1e-12:
                                c_pp = max(-1.0, min(1.0, step_dot_pre_post / (pre_n * post_n)))
                                a_pp = math.degrees(math.acos(c_pp))
                            else:
                                c_pp = 1.0
                                a_pp = 0.0
                            proj_grad_cos_list.append(c_pp)
                            proj_grad_angle_list.append(a_pp)

                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad()
                        micro_in_window = 0

                if nan_detected:
                    break

            if nan_detected:
                break

            task_losses[task["name"]] = [round(losses_this_task[0], 4), round(losses_this_task[-1], 4)] if losses_this_task else []
            r_removed_per_task[task["name"]] = summarize_r_removed(r_removed_steps)
            proj_time_ms_per_task[task["name"]] = round(proj_ms_total, 4)

            global_trigger_count += t_trigger_count
            global_total_elements += t_total_elements
            global_removed_sq += t_removed_sq
            global_orig_sq += t_orig_sq

            grad_intervention_per_task[task["name"]] = {
                "trigger_count": t_trigger_count,
                "total_elements": t_total_elements,
                "trigger_ratio": (t_trigger_count / t_total_elements) if t_total_elements > 0 else 0.0,
                "task_r_removed_energy_ratio": compute_r_removed(t_removed_sq, t_orig_sq),
                "task_r_removed_step_mean": r_removed_per_task[task["name"]]["mean"],
                "task_r_removed_step_max": r_removed_per_task[task["name"]]["max"],
                "pre_proj_grad_norm": _summarize_scalar_series(pre_proj_grad_norms),
                "post_proj_grad_norm": _summarize_scalar_series(post_proj_grad_norms),
                "pre_post_grad_cos": _summarize_scalar_series(proj_grad_cos_list),
                "pre_post_grad_angle_deg": _summarize_scalar_series(proj_grad_angle_list),
            }

            # B-anchor layer-group & module-type drift + full loss/grad telemetry
            if use_b_anchor and t_idx > 0 and prev_b_snapshots:
                layer_drift_sq = {"shallow": 0.0, "mid": 0.0, "deep": 0.0}
                mod_drift_sq = {m: 0.0 for m in TARGET_MODULES}
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if "lora_B" in n and p.requires_grad and n in prev_b_snapshots:
                            d_sq = float(torch.sum((p.detach().float().cpu() - prev_b_snapshots[n]) ** 2).item())
                            for grp in ("shallow", "mid", "deep"):
                                if layer_in_scope(n, grp, num_layers=num_layers):
                                    layer_drift_sq[grp] += d_sq
                                    break
                            for m in TARGET_MODULES:
                                if f".{m}." in n:
                                    mod_drift_sq[m] += d_sq
                                    break
                b_anchor_telemetry_per_task[task["name"]] = {
                    "scaled_anchor_loss_mean": float(np.mean(b_anchor_scaled_losses)) if b_anchor_scaled_losses else 0.0,
                    "scaled_anchor_loss_max": float(np.max(b_anchor_scaled_losses)) if b_anchor_scaled_losses else 0.0,
                    "scaled_anchor_loss_first": float(b_anchor_scaled_losses[0]) if b_anchor_scaled_losses else 0.0,
                    "scaled_anchor_loss_last": float(b_anchor_scaled_losses[-1]) if b_anchor_scaled_losses else 0.0,
                    "anchor_loss_ratio_mean": float(np.mean(b_anchor_ratios)) if b_anchor_ratios else 0.0,
                    "anchor_loss_ratio_max": float(np.max(b_anchor_ratios)) if b_anchor_ratios else 0.0,
                    "anchor_loss_ratio_last": float(b_anchor_ratios[-1]) if b_anchor_ratios else 0.0,
                    "ce_loss_mean": float(np.mean(ce_losses_this_task)) if ce_losses_this_task else 0.0,
                    "total_loss_mean": float(np.mean(losses_this_task)) if losses_this_task else 0.0,
                    "anchor_grad_norm": _summarize_scalar_series(b_grad_anchor_norms),
                    "ce_grad_norm": _summarize_scalar_series(b_grad_ce_norms),
                    "anchor_to_ce_grad_ratio": _summarize_scalar_series(b_grad_ratios),
                    "cos_anchor_ce": _summarize_scalar_series(b_grad_cos),
                    "angle_anchor_ce_deg": _summarize_scalar_series(b_grad_angles),
                    "end_b_drift_sq_by_layer_group": {k: round(v, 6) for k, v in layer_drift_sq.items()},
                    "end_b_drift_l2_by_layer_group": {k: round(math.sqrt(max(v, 0.0)), 6) for k, v in layer_drift_sq.items()},
                    "end_b_drift_sq_by_module": {k: round(v, 6) for k, v in mod_drift_sq.items()},
                }

            # Update SubspaceBank + full SVD & novel_direction_retention diagnostics
            if use_a_proj:
                covs: List[float] = []
                k_list: List[int] = []
                s1_list: List[float] = []
                s5_list: List[float] = []
                gaps: List[float] = []
                top5_acc = []
                for n, p in model.named_parameters():
                    if "lora_A" in n and p.requires_grad and layer_in_scope(n, cfg.a_proj_layers, num_layers=num_layers):
                        u_old = bank.bases.get(n, None)
                        u_old_copy = u_old.clone() if u_old is not None else None
                        sdiag = bank.update_from_lora_a(n, p, return_diagnostics=True)
                        if sdiag and sdiag.get("status") == "updated":
                            k_list.append(int(sdiag["k_retained"]))
                            svs = sdiag.get("singular_values_top5", [])
                            if svs:
                                s1_list.append(float(svs[0]))
                                s5_list.append(float(svs[-1]))
                                if len(svs) == 5:
                                    top5_acc.append(svs)
                            if sdiag.get("boundary_gap") is not None:
                                gaps.append(float(sdiag["boundary_gap"]))
                        if n in bank.bases:
                            cov = _compute_novel_retention_after_update(u_old_copy, p, bank.bases[n])
                            if cov is not None:
                                covs.append(cov)
                novel_retention_per_task[task["name"]] = float(np.mean(covs)) if covs else None
                grad_intervention_per_task[task["name"]]["novel_direction_retention"] = novel_retention_per_task[task["name"]]
                subspace_svd_telemetry_per_task[task["name"]] = {
                    "n_modules": len(k_list),
                    "k_retained_mean": float(np.mean(k_list)) if k_list else None,
                    "k_retained_min": int(np.min(k_list)) if k_list else None,
                    "k_retained_max": int(np.max(k_list)) if k_list else None,
                    "k_retained_p50": float(np.percentile(k_list, 50)) if k_list else None,
                    "singular_val_s1_mean": float(np.mean(s1_list)) if s1_list else None,
                    "singular_val_s5_mean": float(np.mean(s5_list)) if s5_list else None,
                    "singular_values_top5_mean": [round(float(x), 6) for x in np.mean(top5_acc, axis=0).tolist()] if top5_acc else [],
                    "boundary_gap_mean": float(np.mean(gaps)) if gaps else None,
                    "novel_direction_retention_mean": novel_retention_per_task[task["name"]],
                    "novel_direction_retention_min": float(np.min(covs)) if covs else None,
                    "novel_direction_retention_max": float(np.max(covs)) if covs else None,
                }

            if use_b_anchor:
                for n, p in model.named_parameters():
                    if "lora_B" in n and p.requires_grad and layer_in_scope(n, cfg.b_anchor_layers, num_layers=num_layers):
                        prev_b_snapshots[n] = p.detach().float().cpu().clone()

            # Evaluate across all 6 tasks
            row_c, row_f = [], []
            for eval_t in tasks:
                if eval_t["type"] == "mc":
                    c_acc, f_acc = eval_mc_task_general(model, tokenizer, eval_t["eval"], device)
                else:
                    c_acc, g_diag = eval_gsm8k_task(model, tokenizer, eval_t["eval"], device, return_full_diag=True)
                    f_acc = c_acc
                    if g_diag is not None:
                        gsm8k_eval_diags[f"after_{task['name']}"] = g_diag
                row_c.append(round(c_acc, 2))
                row_f.append(round(f_acc, 2))
            acc_matrix.append(row_c)
            free_matrix.append(row_f)
            print(f"[{cfg.run_id}] After {task['name']}: {row_c}")

        if nan_detected:
            return {
                "run_id": cfg.run_id,
                "status": "FAILED_NAN",
                "nan_detected": True,
                "wall_time_min": round((time.time() - t0) / 60.0, 2),
                "acc_matrix": acc_matrix,
            }

        ho_final, ho_final_free = eval_mc_task_general(model, tokenizer, mmlu_eval, device)
        metrics = compute_continual_metrics(acc_matrix, zero_shot_acc, ho_init, ho_final)
        metrics_free = compute_continual_metrics(free_matrix, zero_shot_free, ho_init_free, ho_final_free)
        peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0
        avg_conflict_ratio = round(sum(bank.conflict_ratios) / len(bank.conflict_ratios), 6) if bank.conflict_ratios else None

        return {
            "run_id": cfg.run_id,
            "status": "COMPLETE",
            "config_hash": cfg.config_hash(),
            "seed_implementation": seed_impl,
            "config": {
                **asdict(cfg),
                "lr": STRESS_LR,
                "agso_tau": "+inf" if math.isinf(cfg.agso_tau) and cfg.agso_tau > 0 else cfg.agso_tau,
            },
            "wall_time_min": round((time.time() - t0) / 60.0, 2),
            "peak_vram_mb": peak_vram_mb,
            "nan_detected": False,
            "zero_shot_acc": [round(x, 2) for x in zero_shot_acc],
            "acc_matrix": acc_matrix,
            "free_matrix": free_matrix,
            "held_out_init": round(ho_init, 2),
            "held_out_final": round(ho_final, 2),
            "metrics": metrics.to_dict(),
            "metrics_free": metrics_free.to_dict(),
            "spurious_gap_final": round(metrics.op - metrics_free.op, 4),
            "avg_agso_conflict_gate_ratio": avg_conflict_ratio,
            "global_gradient_intervention": {
                "trigger_count": global_trigger_count,
                "total_elements": global_total_elements,
                "trigger_ratio": (global_trigger_count / global_total_elements) if global_total_elements > 0 else None,
                "global_r_removed": compute_r_removed(global_removed_sq, global_orig_sq) if use_a_proj else None,
                "mean_novel_direction_retention": (
                    float(np.mean([v for v in novel_retention_per_task.values() if v is not None]))
                    if any(v is not None for v in novel_retention_per_task.values()) else None
                ),
            },
            "grad_intervention_per_task": grad_intervention_per_task,
            "subspace_svd_telemetry_per_task": subspace_svd_telemetry_per_task,
            "b_anchor_telemetry_per_task": b_anchor_telemetry_per_task,
            "subspace_warnings": dict(bank.warnings),
            "r_removed_per_task": r_removed_per_task,
            "proj_time_ms_per_task": proj_time_ms_per_task,
            "gsm8k_eval_diags": gsm8k_eval_diags,
            "task_losses": task_losses,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    finally:
        optimizer = None
        scheduler = None
        trainable_params = None
        prev_b_snapshots = None
        bank = None
        model = None
        base_model = None
        gc.collect()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()


def main_mechanism_validation():
    t_session_start = time.time()
    HARD_BUDGET_MIN = 90.0  # 1.5 GPU hours hard cap
    MIN_HEADROOM_MIN = 26.0  # Require at least 26 min remaining before starting a new ~29 min run

    print(f"[Phase24MechVal] PyTorch={torch.__version__} CUDA={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[Phase24MechVal] GPU={torch.cuda.get_device_name(0)}")

    tasks, mmlu_eval = build_stress_datasets(data_split_seed=DATA_SPLIT_SEED)

    # Strict priority order: Exp A first, then Exp B (0.01, then 0.005)
    planned = [
        Phase23RunConfig(
            run_id="p24_aonly_tau0_normcols_s42",
            method="a_proj_only",
            model_name=MODEL_NAME,
            train_seed=42,
            lam_b=0.0,
            agso_tau=0.0,
            a_proj_layers="mid",
            b_anchor_layers="none",
            b_norm_mode="raw_sum",
            svd_mode="norm_cols",
            epochs=STRESS_EPOCHS,
            max_train_samples=STRESS_TRAIN_SAMPLES,
        ),
        Phase23RunConfig(
            run_id="p24_bonly_lam001_s42",
            method="b_anchor_only",
            model_name=MODEL_NAME,
            train_seed=42,
            lam_b=0.01,
            agso_tau=0.0,
            a_proj_layers="none",
            b_anchor_layers="all",
            b_norm_mode="raw_sum",
            svd_mode="raw",
            epochs=STRESS_EPOCHS,
            max_train_samples=STRESS_TRAIN_SAMPLES,
        ),
        Phase23RunConfig(
            run_id="p24_bonly_lam0005_s42",
            method="b_anchor_only",
            model_name=MODEL_NAME,
            train_seed=42,
            lam_b=0.005,
            agso_tau=0.0,
            a_proj_layers="none",
            b_anchor_layers="all",
            b_norm_mode="raw_sum",
            svd_mode="raw",
            epochs=STRESS_EPOCHS,
            max_train_samples=STRESS_TRAIN_SAMPLES,
        ),
    ]

    results = []
    out_file = Path("results_phase24_mechanism_validation.json")
    cum_gpu_min = 0.0

    for idx, cfg in enumerate(planned, 1):
        elapsed_total_min = (time.time() - t_session_start) / 60.0
        remaining_min = HARD_BUDGET_MIN - cum_gpu_min
        if idx > 1 and remaining_min < MIN_HEADROOM_MIN:
            print(
                f"[Phase24MechVal] BUDGET GUARD: skipping {cfg.run_id} "
                f"(cum_gpu_min={cum_gpu_min:.2f}, remaining={remaining_min:.2f} < {MIN_HEADROOM_MIN})"
            )
            results.append({
                "run_id": cfg.run_id,
                "status": "SKIPPED_BUDGET_CAP",
                "config": asdict(cfg),
                "reason": f"Remaining GPU budget {remaining_min:.2f}m < {MIN_HEADROOM_MIN}m headroom under 90m cap",
            })
        else:
            print(
                f"\n[Phase24MechVal] ({idx}/{len(planned)}) Starting {cfg.run_id} "
                f"(elapsed={elapsed_total_min:.2f}m, cum_gpu={cum_gpu_min:.2f}m)..."
            )
            try:
                res = run_experiment_with_mechanism_telemetry(cfg, tasks, mmlu_eval)
                cum_gpu_min += float(res.get("wall_time_min", 0.0))
            except Exception as e:
                res = {"run_id": cfg.run_id, "status": "FAILED_EXCEPTION", "error": repr(e)}
                print(f"[Phase24MechVal] ERROR in {cfg.run_id}: {e!r}")
            results.append(res)

        out_file.write_text(
            json.dumps({
                "phase": "phase24_mechanism_validation",
                "benchmark": "phase24_6task_stress",
                "seed": 42,
                "hard_budget_cap_min": HARD_BUDGET_MIN,
                "cumulative_gpu_min": round(cum_gpu_min, 2),
                "completed": sum(1 for r in results if r.get("status") == "COMPLETE"),
                "total": len(planned),
                "runs": results,
            }, indent=2),
            encoding="utf-8",
        )
        print(
            f"[Phase24MechVal] ({idx}/{len(planned)}) Saved {cfg.run_id} | "
            f"status={results[-1].get('status')} | cum_gpu={cum_gpu_min:.2f}m | metrics={results[-1].get('metrics')}"
        )


if __name__ == "__main__":
    main_mechanism_validation()
