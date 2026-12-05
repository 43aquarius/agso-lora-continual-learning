"""
Complete Task-boundary checkpoint serialization, integrity verification, atomic replacement,
and corruption rejection (Phase 2.5.1 Section 3.1).

Resolves Phase 2.5.0 gap: explicitly persists SubspaceBank.bases (cannot be reconstructed
from final LoRA A alone because SubspaceBank.update_from_lora_a concatenates historical
basis with new A^T and runs SVD!).

RNG policy:
  - rng_mode == "full_rng_saved": saves Python random.getstate() and PyTorch CPU
    torch.get_rng_state() -> guarantees BIT-EXACT deterministic continuation across Task
    boundary on identical CPU hardware/software.
  - rng_mode == "deterministic_task_reseed": omits live RNG streams and reseeds deterministically
    at Task start -> guarantees identical learning state & statistical consistency, NOT bit-exact
    match to an un-reseeded uninterrupted RNG stream.
"""

import hashlib
import io
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from .m5_math import FactoredAnchorBank, SubspaceBank

CHECKPOINT_SCHEMA_VERSION = "1.0.0"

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


def get_checkpoint_schema() -> Dict[str, Any]:
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "format": "torch.save envelope with SHA-256 payload digest, written via temp file + fsync + os.replace",
        "envelope_keys": list(REQUIRED_TOP_LEVEL_KEYS),
        "required_payload_keys": list(REQUIRED_PAYLOAD_KEYS),
        "required_metric_keys": list(REQUIRED_METRIC_KEYS),
        "required_hyperparam_keys": list(REQUIRED_HYPERPARAM_KEYS),
        "subspace_bank_keys": ["energy_threshold", "max_basis_dim", "bases", "conflict_ratios"],
        "factored_anchor_bank_keys": ["lora_r", "anchors (module_id -> list of {B_tilde, A_tilde, orig_width, task_id})"],
        "prev_b_snapshots_policy": "Reconstructed from restored FP32 lora_B weights and bit-exact verified against pre-save snapshots when available.",
        "optimizer_scheduler_policy": "Not persisted across Task boundaries because train_loop4.py L410 & L436 construct fresh AdamW and cosine warmup scheduler at the start of every Task.",
        "rng_modes": {
            "full_rng_saved": "Saves Python random.getstate() + torch.get_rng_state(). Guarantees bit-exact CPU recovery.",
            "deterministic_task_reseed": "Omits live RNG; relies on explicit task-level reseed. Guarantees state-exact & statistically consistent recovery, NOT bit-exact continuation of un-reseeded streams.",
        },
        "model_revision_policy": "Offline synthetic prototype records 'synthetic_random_init_no_download'; real HF model checkpoints MUST record an immutable commit SHA revision.",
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
) -> Dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if rng_mode not in ("full_rng_saved", "deterministic_task_reseed"):
        raise ValueError(f"Unsupported rng_mode: {rng_mode}")
    for k in REQUIRED_METRIC_KEYS:
        if k not in metrics:
            raise ValueError(f"Missing required metric key: {k}")
    for k in REQUIRED_HYPERPARAM_KEYS:
        if k not in hyperparams:
            raise ValueError(f"Missing required hyperparam key: {k}")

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
        "model_name": str(model_name),
        "model_revision": str(model_revision),
        "model_config": model.config.to_dict(),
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
    }


def load_task_checkpoint(
    path: Path,
    model: torch.nn.Module,
    *,
    restore_rng: bool = True,
) -> Dict[str, Any]:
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

    # Validate & reconstruct AnchorBank + SubspaceBank BEFORE mutating model weights!
    try:
        anchor_bank = FactoredAnchorBank.from_state_dict(payload["factored_anchor_bank"])
        subspace_bank = SubspaceBank.from_state_dict(payload["subspace_bank"])
    except Exception as exc:
        raise CheckpointCorruptionError(f"Invalid bank state in checkpoint: {exc}") from exc

    adapter_state = payload["adapter_state"]
    target_params = {
        n: p for n, p in model.named_parameters()
        if p.requires_grad and (".lora_A." in n or ".lora_B." in n)
    }
    if set(adapter_state.keys()) != set(target_params.keys()):
        raise CheckpointCorruptionError(
            f"Adapter key mismatch: ckpt={len(adapter_state)}, model={len(target_params)}"
        )
    for n, t in adapter_state.items():
        if tuple(t.shape) != tuple(target_params[n].shape):
            raise CheckpointCorruptionError(f"Shape mismatch on {n}: {tuple(t.shape)} vs {tuple(target_params[n].shape)}")
        if not bool(torch.all(torch.isfinite(t)).item()):
            raise CheckpointCorruptionError(f"Non-finite tensor in checkpoint adapter_state[{n}]")

    with torch.no_grad():
        for n, p in target_params.items():
            p.copy_(adapter_state[n].to(device=p.device, dtype=p.dtype))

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
        "model_name": payload["model_name"],
        "model_revision": payload["model_revision"],
        "model_config": payload["model_config"],
        "rng_mode": payload["rng_mode"],
        "rng_restored_bit_exact": rng_restored_bit_exact,
        "payload_sha256": actual_sha,
    }
