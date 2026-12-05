"""
Complete Task-boundary checkpoint serialization, strict model identity/revision/config
verification, atomic replacement, and corruption rejection (Phase 2.5.1-R1).

Key Phase 2.5.1-R1 remediation (Fix 2):
  Before writing ANY adapter parameter into `model`, load_task_checkpoint() now enforces:
    1. Envelope schema version + SHA-256 integrity + required payload/metric/hyperparam keys.
    2. model_name == expected_model_name (required caller argument).
    3. model_revision == expected_model_revision (required caller argument; mutable branch
       aliases such as 'main', 'master', 'latest' are rejected; real HF models enforce
       immutable 40-hex commit SHA when require_immutable_hf_revision=True).
    4. Canonicalized model_config equality (catches config mismatches even when LoRA A/B
       shapes are identical, e.g. vocab_size, rms_norm_eps, hidden_act, rope_theta).
    5. LoRA configuration equality (r, lora_alpha, lora_dropout, sorted target_modules).
    6. Optional streaming SHA-256 frozen base-weight fingerprint verification (explicitly
       distinguished from immutable HF commit revision verification).
    7. Valid FactoredAnchorBank (width <= 2r, finite) & SubspaceBank (bases, finite).
    8. Exact adapter parameter key set, dtype (float32), shape, and finiteness.
  If ANY check fails, ZERO adapter parameters are modified in `model`.
"""

import hashlib
import io
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from .m5_math import FactoredAnchorBank, SubspaceBank

CHECKPOINT_SCHEMA_VERSION = "1.1.0"

SYNTHETIC_OFFLINE_REVISION = "synthetic_random_init_no_download"
MUTABLE_REVISION_NAMES = frozenset({
    "", "main", "master", "head", "latest", "default", "dev", "develop", "nightly", "trunk",
})
_HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")

# Canonical architecture & numerical-behavior keys compared across model.config.to_dict()
CANONICAL_CONFIG_KEYS = (
    "model_type",
    "architectures",
    "num_hidden_layers",
    "hidden_size",
    "intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
    "hidden_act",
    "rms_norm_eps",
    "rope_theta",
    "rope_parameters",
    "rope_scaling",
    "max_position_embeddings",
    "tie_word_embeddings",
    "attention_bias",
    "mlp_bias",
    "sliding_window",
    "use_sliding_window",
    "max_window_layers",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
)

REQUIRED_TOP_LEVEL_KEYS = (
    "schema_version",
    "payload_sha256",
    "payload_bytes",
)

REQUIRED_PAYLOAD_KEYS = (
    "run_id",
    "method",
    "seed",
    "data_seed",
    "completed_task_idx",
    "model_name",
    "model_revision",
    "model_config",
    "canonical_model_config",
    "hyperparams",
    "adapter_state",
    "factored_anchor_bank",
    "subspace_bank",
    "metrics",
    "rng_mode",
    "rng_state",
    "optimizer_reset_note",
)

REQUIRED_METRIC_KEYS = (
    "zero_shot_acc",
    "zero_shot_free",
    "ho_init",
    "ho_init_free",
    "acc_matrix",
    "free_matrix",
    "task_losses",
    "nan_detected",
)

REQUIRED_HYPERPARAM_KEYS = (
    "lr",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "target_modules",
    "lambda_b",
    "agso_tau",
    "adamw_config",
    "m5_config",
)


class CheckpointCorruptionError(RuntimeError):
    """Raised whenever a checkpoint is truncated, tampered, missing keys, or inconsistent."""


class CheckpointIdentityError(CheckpointCorruptionError):
    """Raised when checkpoint model_name, model_revision, model_config, LoRA config, or base fingerprint mismatches."""


def is_immutable_hf_revision(revision: str) -> bool:
    """Returns True iff revision is a 40-character hexadecimal Git commit SHA."""
    return isinstance(revision, str) and bool(_HEX40_RE.match(revision.strip()))


def validate_revision_string(revision: str, *, require_immutable_hf_revision: bool = False) -> str:
    if not isinstance(revision, str):
        raise CheckpointIdentityError(f"model_revision must be a string, got {type(revision).__name__}")
    rev = revision.strip()
    if rev.lower() in MUTABLE_REVISION_NAMES:
        raise CheckpointIdentityError(
            f"Mutable or empty model_revision {revision!r} is forbidden; "
            f"use an immutable 40-hex commit SHA (or '{SYNTHETIC_OFFLINE_REVISION}' for offline synthetic runs)."
        )
    if require_immutable_hf_revision and not is_immutable_hf_revision(rev):
        raise CheckpointIdentityError(
            f"model_revision {rev!r} is not an immutable 40-hex HF commit SHA "
            "(aliases, tags, branches, and synthetic tokens are rejected in HF mode)."
        )
    return rev


def _normalize_json_val(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _normalize_json_val(val) for k, val in sorted(v.items())}
    if isinstance(v, (list, tuple)):
        return [_normalize_json_val(x) for x in v]
    if isinstance(v, set):
        return sorted(_normalize_json_val(x) for x in v)
    if isinstance(v, bool) or v is None or isinstance(v, (int, str)):
        return v
    if isinstance(v, float):
        return float(v)
    return str(v)


def canonicalize_model_config(cfg_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Produces a deterministic canonical subset of model.config.to_dict() covering all
    architecture-defining and numerical-behavior parameters (including fields that do NOT
    change LoRA A/B shapes, such as vocab_size, rms_norm_eps, hidden_act, rope_theta).
    """
    if not isinstance(cfg_dict, dict):
        raise CheckpointIdentityError("model_config must be a dict")
    out: Dict[str, Any] = {}
    for k in CANONICAL_CONFIG_KEYS:
        if k in cfg_dict:
            out[k] = _normalize_json_val(cfg_dict[k])
    return out


def extract_live_lora_config(model: torch.nn.Module) -> Optional[Dict[str, Any]]:
    """Extracts normalized LoRA config from a live PEFT model (returns None if unavailable)."""
    peft_cfg_map = getattr(model, "peft_config", None)
    if not isinstance(peft_cfg_map, dict) or not peft_cfg_map:
        return None
    active_name = getattr(model, "active_adapter", "default")
    if isinstance(active_name, list):
        active_name = active_name[0]
    lc = peft_cfg_map.get(active_name) or next(iter(peft_cfg_map.values()))
    tm = getattr(lc, "target_modules", [])
    if isinstance(tm, (set, list, tuple)):
        tm_norm = sorted(str(x) for x in tm)
    else:
        tm_norm = [str(tm)]
    return {
        "lora_r": int(getattr(lc, "r")),
        "lora_alpha": float(getattr(lc, "lora_alpha")),
        "lora_dropout": float(getattr(lc, "lora_dropout")),
        "target_modules": tm_norm,
    }


def compute_base_weight_fingerprint(model: torch.nn.Module) -> Dict[str, Any]:
    """
    Optional streaming SHA-256 fingerprint over all frozen non-LoRA base model parameters.
    Distinct from model_revision:
      - model_revision verifies provenance / immutable HF commit identifier (O(1) cost).
      - base_weight_fingerprint verifies actual in-memory frozen tensor bytes (O(model_bytes) cost,
        e.g. ~3 GiB read for a 1.5B FP16 model).
    """
    t0 = time.perf_counter()
    h = hashlib.sha256()
    tensor_count = 0
    total_bytes = 0
    for name, p in sorted(model.named_parameters()):
        if ".lora_A." in name or ".lora_B." in name:
            continue
        arr = p.detach().cpu().contiguous()
        header = f"{name}|{tuple(arr.shape)}|{arr.dtype}\n".encode("utf-8")
        h.update(header)
        raw = arr.numpy().tobytes()
        h.update(raw)
        tensor_count += 1
        total_bytes += len(raw)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "algorithm": "sha256_streaming_frozen_base_params",
        "coverage": "all sorted named_parameters() excluding .lora_A. and .lora_B.",
        "tensor_count": tensor_count,
        "total_bytes": total_bytes,
        "elapsed_ms": round(elapsed_ms, 3),
        "digest": h.hexdigest(),
    }


def get_checkpoint_schema() -> Dict[str, Any]:
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "format": "torch.save envelope with SHA-256 payload digest, written via temp file + fsync + os.replace",
        "envelope_keys": list(REQUIRED_TOP_LEVEL_KEYS),
        "required_payload_keys": list(REQUIRED_PAYLOAD_KEYS),
        "optional_payload_keys": ["base_weight_fingerprint"],
        "required_metric_keys": list(REQUIRED_METRIC_KEYS),
        "required_hyperparam_keys": list(REQUIRED_HYPERPARAM_KEYS),
        "canonical_model_config_keys": list(CANONICAL_CONFIG_KEYS),
        "subspace_bank_keys": ["energy_threshold", "max_basis_dim", "bases", "conflict_ratios"],
        "factored_anchor_bank_keys": ["lora_r", "anchors (module_id -> list of {B_tilde, A_tilde, orig_width, task_id})"],
        "load_identity_contract": [
            "1. Verify envelope schema_version & payload SHA-256",
            "2. Verify model_name == expected_model_name (required arg)",
            "3. Verify model_revision == expected_model_revision (required arg; reject mutable aliases)",
            "4. Verify canonicalized model_config equality (even if LoRA shapes match)",
            "5. Verify LoRA config (r, lora_alpha, lora_dropout, sorted target_modules)",
            "6. Optionally verify streaming SHA-256 frozen base-weight fingerprint",
            "7. Verify FactoredAnchorBank (width <= 2r) & SubspaceBank (bases, finite)",
            "8. Verify exact adapter keys, float32 dtype, shapes, and finiteness BEFORE any write",
        ],
        "prev_b_snapshots_policy": "Reconstructed from restored FP32 lora_B weights and bit-exact verified against pre-save snapshots when available.",
        "optimizer_scheduler_policy": "Not persisted across Task boundaries because train_loop4.py L410 & L436 construct fresh AdamW and cosine warmup scheduler at the start of every Task.",
        "rng_modes": {
            "full_rng_saved": "Saves Python random.getstate() + torch.get_rng_state(). Guarantees bit-exact CPU recovery.",
            "deterministic_task_reseed": "Omits live RNG; relies on explicit task-level reseed. Guarantees state-exact & statistically consistent recovery, NOT bit-exact continuation of un-reseeded streams.",
        },
        "model_revision_policy": (
            f"Offline synthetic prototype records '{SYNTHETIC_OFFLINE_REVISION}'; "
            "real HF models MUST use an immutable 40-hex commit SHA (require_immutable_hf_revision=True). "
            "Mutable names (main/master/latest/head/default/dev/nightly) are ALWAYS rejected."
        ),
        "base_weight_fingerprint_note": (
            "Optional streaming SHA-256 over sorted frozen base tensors; distinct from model_revision "
            "(verifies exact in-memory bytes at O(model_bytes) cost rather than provenance SHA at O(1) cost)."
        ),
    }


def _extract_adapter_state(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {
        name: p.detach().cpu().float().clone()
        for name, p in sorted(model.named_parameters())
        if p.requires_grad and (".lora_A." in name or ".lora_B." in name)
    }


def rebuild_and_verify_prev_b_snapshots(
    model: torch.nn.Module,
    reference_prev_b: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[Dict[str, torch.Tensor], bool]:
    """Rebuilds prev_b_snapshots from restored FP32 lora_B weights (matches train_loop4.py L514-515)."""
    rebuilt = {
        n: p.detach().float().cpu().clone()
        for n, p in sorted(model.named_parameters())
        if "lora_B" in n and p.requires_grad
    }
    if reference_prev_b is None:
        return rebuilt, True
    if set(rebuilt.keys()) != set(reference_prev_b.keys()):
        return rebuilt, False
    bit_exact = all(torch.equal(rebuilt[k], reference_prev_b[k].detach().float().cpu()) for k in rebuilt)
    return rebuilt, bool(bit_exact)


def save_task_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    anchor_bank: FactoredAnchorBank,
    subspace_bank: SubspaceBank,
    metrics: Dict[str, Any],
    run_id: str,
    method: str,
    seed: int,
    data_seed: int,
    completed_task_idx: int,
    model_name: str,
    model_revision: str,
    hyperparams: Dict[str, Any],
    rng_mode: str = "full_rng_saved",
    require_immutable_hf_revision: bool = False,
    include_base_fingerprint: bool = False,
) -> Dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(model_name, str) or not model_name.strip():
        raise CheckpointIdentityError("model_name must be a non-empty string")
    clean_rev = validate_revision_string(
        model_revision, require_immutable_hf_revision=require_immutable_hf_revision
    )
    if rng_mode not in ("full_rng_saved", "deterministic_task_reseed"):
        raise ValueError(f"Unsupported rng_mode: {rng_mode}")
    for k in REQUIRED_METRIC_KEYS:
        if k not in metrics:
            raise ValueError(f"Missing required metric key: {k}")
    for k in REQUIRED_HYPERPARAM_KEYS:
        if k not in hyperparams:
            raise ValueError(f"Missing required hyperparam key: {k}")

    raw_cfg = model.config.to_dict()
    canon_cfg = canonicalize_model_config(raw_cfg)
    base_fp = compute_base_weight_fingerprint(model) if include_base_fingerprint else None

    rng_state = (
        {"python_random": random.getstate(), "torch_cpu": torch.get_rng_state().clone()}
        if rng_mode == "full_rng_saved"
        else None
    )
    payload = {
        "run_id": str(run_id),
        "method": str(method),
        "seed": int(seed),
        "data_seed": int(data_seed),
        "completed_task_idx": int(completed_task_idx),
        "model_name": str(model_name).strip(),
        "model_revision": clean_rev,
        "model_config": raw_cfg,
        "canonical_model_config": canon_cfg,
        "base_weight_fingerprint": base_fp,
        "hyperparams": dict(hyperparams),
        "adapter_state": _extract_adapter_state(model),
        "factored_anchor_bank": anchor_bank.state_dict(),
        "subspace_bank": subspace_bank.state_dict(),
        "metrics": dict(metrics),
        "rng_mode": rng_mode,
        "rng_state": rng_state,
        "optimizer_reset_note": "Fresh AdamW and scheduler constructed per Task (mirrors train_loop4.py L410 & L436).",
    }

    buf = io.BytesIO()
    torch.save(payload, buf)
    payload_bytes = buf.getvalue()
    digest = hashlib.sha256(payload_bytes).hexdigest()

    envelope = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "payload_sha256": digest,
        "payload_bytes": payload_bytes,
    }

    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "wb") as f:
            torch.save(envelope, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    return {
        "path": str(path),
        "file_bytes": int(path.stat().st_size),
        "payload_bytes": len(payload_bytes),
        "payload_sha256": digest,
        "completed_task_idx": int(completed_task_idx),
        "rng_mode": rng_mode,
        "model_name": str(model_name).strip(),
        "model_revision": clean_rev,
        "base_weight_fingerprint": base_fp,
    }


def load_task_checkpoint(
    path: Path,
    model: torch.nn.Module,
    *,
    expected_model_name: str,
    expected_model_revision: str,
    expected_lora_config: Optional[Dict[str, Any]] = None,
    require_immutable_hf_revision: bool = False,
    verify_base_fingerprint: bool = False,
    restore_rng: bool = True,
) -> Dict[str, Any]:
    """
    Strictly verifies integrity AND model identity (name, revision, canonical model_config,
    LoRA config, optional base weight fingerprint, bank integrity, adapter keys/dtypes/shapes/finiteness)
    BEFORE mutating a single adapter parameter in `model`.
    """
    # Validate caller-supplied identity first (zero side effects)
    if not isinstance(expected_model_name, str) or not expected_model_name.strip():
        raise CheckpointIdentityError("expected_model_name must be a non-empty string")
    exp_name = expected_model_name.strip()
    exp_rev = validate_revision_string(
        expected_model_revision, require_immutable_hf_revision=require_immutable_hf_revision
    )

    path = Path(path)
    if not path.exists():
        raise CheckpointCorruptionError(f"Checkpoint file not found: {path}")
    try:
        envelope = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise CheckpointCorruptionError(f"Failed to deserialize checkpoint envelope: {exc}") from exc

    if not isinstance(envelope, dict):
        raise CheckpointCorruptionError("Checkpoint envelope is not a dict")
    for k in REQUIRED_TOP_LEVEL_KEYS:
        if k not in envelope:
            raise CheckpointCorruptionError(f"Missing envelope key: {k}")
    if envelope["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise CheckpointCorruptionError(f"Unsupported schema_version: {envelope['schema_version']}")
    raw_bytes = envelope["payload_bytes"]
    if not isinstance(raw_bytes, (bytes, bytearray)):
        raise CheckpointCorruptionError("payload_bytes is not bytes")
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != envelope["payload_sha256"]:
        raise CheckpointCorruptionError(
            f"SHA-256 checksum mismatch: expected {envelope['payload_sha256']}, got {actual_sha}"
        )

    try:
        payload = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
    except Exception as exc:
        raise CheckpointCorruptionError(f"Failed to deserialize payload: {exc}") from exc

    if not isinstance(payload, dict):
        raise CheckpointCorruptionError("Checkpoint payload is not a dict")
    for k in REQUIRED_PAYLOAD_KEYS:
        if k not in payload:
            raise CheckpointCorruptionError(f"Missing required payload key: {k}")
    for k in REQUIRED_METRIC_KEYS:
        if k not in payload["metrics"]:
            raise CheckpointCorruptionError(f"Missing required metric key: {k}")
    for k in REQUIRED_HYPERPARAM_KEYS:
        if k not in payload["hyperparams"]:
            raise CheckpointCorruptionError(f"Missing required hyperparam key: {k}")

    # 1. Model name check
    ckpt_name = str(payload["model_name"]).strip()
    if ckpt_name != exp_name:
        raise CheckpointIdentityError(
            f"model_name mismatch: checkpoint has {ckpt_name!r}, expected {exp_name!r}"
        )

    # 2. Model revision check (and immutability rule)
    ckpt_rev = validate_revision_string(
        payload["model_revision"], require_immutable_hf_revision=require_immutable_hf_revision
    )
    if ckpt_rev != exp_rev:
        raise CheckpointIdentityError(
            f"model_revision mismatch: checkpoint has {ckpt_rev!r}, expected {exp_rev!r}"
        )

    # 3. Canonicalized model_config check (catches config differences even with identical LoRA shapes!)
    ckpt_canon_from_raw = canonicalize_model_config(payload["model_config"])
    ckpt_canon_stored = payload["canonical_model_config"]
    if ckpt_canon_from_raw != ckpt_canon_stored:
        raise CheckpointIdentityError(
            "Checkpoint internal canonical_model_config disagrees with payload['model_config']"
        )
    live_canon = canonicalize_model_config(model.config.to_dict())
    if ckpt_canon_from_raw != live_canon:
        all_keys = sorted(set(ckpt_canon_from_raw.keys()) | set(live_canon.keys()))
        diffs = {
            k: {"ckpt": ckpt_canon_from_raw.get(k, "<MISSING>"), "live": live_canon.get(k, "<MISSING>")}
            for k in all_keys
            if ckpt_canon_from_raw.get(k, "<MISSING>") != live_canon.get(k, "<MISSING>")
        }
        raise CheckpointIdentityError(f"Normalized model_config mismatch: {diffs}")

    # 4. LoRA config check (r, lora_alpha, lora_dropout, target_modules)
    hp = payload["hyperparams"]
    ckpt_lora = {
        "lora_r": int(hp["lora_r"]),
        "lora_alpha": float(hp["lora_alpha"]),
        "lora_dropout": float(hp["lora_dropout"]),
        "target_modules": sorted(str(x) for x in hp["target_modules"]),
    }
    live_lora = extract_live_lora_config(model)
    if live_lora is not None and ckpt_lora != live_lora:
        raise CheckpointIdentityError(
            f"Live PEFT LoRA config mismatch: ckpt={ckpt_lora}, live={live_lora}"
        )
    if expected_lora_config is not None:
        exp_lora_norm = {
            "lora_r": int(expected_lora_config["lora_r"]),
            "lora_alpha": float(expected_lora_config["lora_alpha"]),
            "lora_dropout": float(expected_lora_config["lora_dropout"]),
            "target_modules": sorted(str(x) for x in expected_lora_config["target_modules"]),
        }
        if ckpt_lora != exp_lora_norm:
            raise CheckpointIdentityError(
                f"Expected LoRA config mismatch: ckpt={ckpt_lora}, expected={exp_lora_norm}"
            )

    # 5. Optional base-weight fingerprint check
    fp_verified = False
    if verify_base_fingerprint:
        ckpt_fp = payload.get("base_weight_fingerprint")
        if not isinstance(ckpt_fp, dict) or "digest" not in ckpt_fp:
            raise CheckpointIdentityError(
                "verify_base_fingerprint=True requested, but checkpoint has no base_weight_fingerprint"
            )
        live_fp = compute_base_weight_fingerprint(model)
        if live_fp["digest"] != ckpt_fp["digest"]:
            raise CheckpointIdentityError(
                f"Frozen base-weight fingerprint mismatch: ckpt={ckpt_fp['digest'][:16]}..., "
                f"live={live_fp['digest'][:16]}..."
            )
        fp_verified = True

    # 6. Validate & reconstruct AnchorBank + SubspaceBank BEFORE mutating model weights
    try:
        anchor_bank = FactoredAnchorBank.from_state_dict(payload["factored_anchor_bank"])
        subspace_bank = SubspaceBank.from_state_dict(payload["subspace_bank"])
    except Exception as exc:
        raise CheckpointCorruptionError(f"Invalid bank state in checkpoint: {exc}") from exc

    if anchor_bank.lora_r != ckpt_lora["lora_r"]:
        raise CheckpointIdentityError(
            f"AnchorBank lora_r={anchor_bank.lora_r} disagrees with hyperparams lora_r={ckpt_lora['lora_r']}"
        )

    # 7. Validate exact adapter parameter key set, dtype, shape, and finiteness BEFORE any write
    adapter_state = payload["adapter_state"]
    if not isinstance(adapter_state, dict):
        raise CheckpointCorruptionError("adapter_state is not a dict")
    target_params = {
        n: p for n, p in sorted(model.named_parameters())
        if p.requires_grad and (".lora_A." in n or ".lora_B." in n)
    }
    if set(adapter_state.keys()) != set(target_params.keys()):
        raise CheckpointCorruptionError(
            f"Adapter key mismatch: ckpt={len(adapter_state)}, model={len(target_params)}"
        )
    for n, p in target_params.items():
        t = adapter_state[n]
        if not isinstance(t, torch.Tensor):
            raise CheckpointCorruptionError(f"adapter_state[{n}] is not a torch.Tensor")
        if t.dtype != torch.float32:
            raise CheckpointCorruptionError(f"adapter_state[{n}] dtype={t.dtype}, expected torch.float32")
        if p.dtype != torch.float32:
            raise CheckpointCorruptionError(f"Target param {n} dtype={p.dtype}, expected torch.float32")
        if tuple(t.shape) != tuple(p.shape):
            raise CheckpointCorruptionError(f"Shape mismatch on {n}: {tuple(t.shape)} vs {tuple(p.shape)}")
        if not bool(torch.all(torch.isfinite(t)).item()):
            raise CheckpointCorruptionError(f"Non-finite tensor in checkpoint adapter_state[{n}]")

    # 8. All checks passed! Backup pre-write adapters so even a mid-copy fault leaves zero partial write.
    backup_adapters = {n: p.detach().cpu().clone() for n, p in target_params.items()}
    try:
        with torch.no_grad():
            for n, p in target_params.items():
                p.copy_(adapter_state[n].to(device=p.device, dtype=p.dtype))
    except BaseException:
        with torch.no_grad():
            for n, p in target_params.items():
                p.copy_(backup_adapters[n].to(device=p.device, dtype=p.dtype))
        raise

    prev_b_rebuilt, _ = rebuild_and_verify_prev_b_snapshots(model)

    rng_restored_bit_exact = False
    if restore_rng and payload["rng_mode"] == "full_rng_saved" and payload["rng_state"] is not None:
        random.setstate(payload["rng_state"]["python_random"])
        torch.set_rng_state(payload["rng_state"]["torch_cpu"].clone())
        rng_restored_bit_exact = True

    return {
        "anchor_bank": anchor_bank,
        "subspace_bank": subspace_bank,
        "prev_b_snapshots": prev_b_rebuilt,
        "metrics": payload["metrics"],
        "hyperparams": payload["hyperparams"],
        "run_id": payload["run_id"],
        "method": payload["method"],
        "seed": payload["seed"],
        "data_seed": payload["data_seed"],
        "completed_task_idx": payload["completed_task_idx"],
        "model_name": ckpt_name,
        "model_revision": ckpt_rev,
        "model_config": payload["model_config"],
        "canonical_model_config": ckpt_canon_from_raw,
        "base_weight_fingerprint_verified": fp_verified,
        "rng_mode": payload["rng_mode"],
        "rng_restored_bit_exact": rng_restored_bit_exact,
        "payload_sha256": actual_sha,
    }
