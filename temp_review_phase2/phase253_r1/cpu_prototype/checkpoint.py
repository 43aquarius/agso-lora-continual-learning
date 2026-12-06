"""
Hardened Task-boundary checkpoint serialization, default fail-closed immutable revision
enforcement, full canonical model_config diffing, isolated pre-write RNG validation,
and atomic Adapter + process-RNG transaction commit/rollback (Phase 2.5.1-R2).

Key Phase 2.5.1-R2 hardenings over Phase 2.5.1-R1:
  1. DEFAULT FAIL-CLOSED IMMUTABLE HF REVISION (Fix 1):
     - Unified `validate_model_identity_policy(model_name, model_revision)` used on BOTH
       `save_task_checkpoint()` and `load_task_checkpoint()` unconditionally (no
       `require_immutable_hf_revision=False` loophole!).
     - Real Hugging Face / non-synthetic model names MUST provide a 40-char hexadecimal
       commit SHA (`^[0-9a-fA-F]{40}$`). Branches, tags, `main`, `master`, `latest`,
       `v1.0.0`, 39/41-char strings, and non-hex strings are ALL rejected.
     - Offline synthetic token `synthetic_random_init_no_download` is ONLY accepted when
       `is_synthetic_model_identity(model_name)` is True (explicit `synthetic/` or
       `synthetic_` prefix). Real HF models CANNOT borrow the synthetic token.
  2. PRE-WRITE ISOLATED RNG VALIDATION & ATOMIC ADAPTER+RNG COMMIT (Fix 2):
     - Strict `rng_mode` enum (`full_rng_saved` | `deterministic_task_reseed`).
     - Fixed explicit schema for `deterministic_task_reseed` (`bit_exact_stream_guaranteed=False`).
     - Isolated `random.Random()` and `torch.Generator(device="cpu")` validate the full
       RNG payload BEFORE touching any adapter weight or global process RNG.
     - Backs up live adapter tensors AND live process Python + PyTorch CPU RNG before
       commit; ANY failure during adapter copy OR RNG application rolls back BOTH adapters
       AND process RNG bit-exact. If rollback itself fails, raises
       `FatalCheckpointLoadError` (`status = "FATAL_CHECKPOINT_LOAD"`).
  3. COMPLETE TYPED CANONICAL MODEL CONFIG (Fix 3):
     - Canonicalizes full `config.to_dict()` while explicitly excluding non-behavioral
       runtime/environment metadata keys (`NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS`).
     - Automatically covers `attention_dropout`, `layer_types`, `rope_parameters`,
       `rope_theta`, `sliding_window`, `use_sliding_window`, `max_window_layers`,
       `num_key_value_heads`, `num_attention_heads`, `head_dim`, `hidden_act`, etc.
     - Strict recursive type-preserving comparison (`bool != int != float`; NO `str()`).
  4. MISSING LIVE PEFT CONFIG FAIL-CLOSED (Section 6.1):
     - If checkpoint contains PEFT LoRA adapter tensors and live `extract_live_lora_config(model)`
       returns `None`, loading is REJECTED unless caller supplies a complete
       `expected_lora_config` (all 4 keys: `lora_r`, `lora_alpha`, `lora_dropout`, `target_modules`).

Scope & Trust Boundary Notices (Sections 6.2 & 6.3):
  - RNG scope: CPU Python `random` + PyTorch CPU RNG ONLY. Does NOT claim CUDA RNG
    bit-exact recovery or real CUDA `torch.amp.GradScaler` overflow testing.
  - Security / Trust boundary: SHA-256 payload digest detects accidental corruption and
    truncation ONLY; it is NOT a cryptographic origin authentication or digital signature
    mechanism. Because `torch.load(..., weights_only=False)` uses Python pickle, SHA-256
    cannot prevent malicious code execution from untrusted checkpoint files.
"""

import hashlib
import io
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from .m5_math import FactoredAnchorBank, SubspaceBank
from .model_adapter import check_runtime_env_compatibility, get_runtime_env_versions
from .tx_manager import (
    DEFAULT_CUDA_ADAPTER,
    CudaRuntimeAdapter,
    classify_cuda_exception,
)

CHECKPOINT_SCHEMA_VERSION = "1.3.0"

SYNTHETIC_OFFLINE_REVISION = "synthetic_random_init_no_download"
SYNTHETIC_MODEL_PREFIXES = ("synthetic/", "synthetic_")

MUTABLE_REVISION_NAMES = frozenset({
    "", "main", "master", "head", "latest", "default", "dev", "develop", "nightly", "trunk",
})
_HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")

VALID_RNG_MODES = ("full_rng_saved", "deterministic_task_reseed")
DETERMINISTIC_RESEED_SCHEMA = "deterministic_task_reseed_v1"
DETERMINISTIC_RESEED_POLICY = "explicit_task_level_seed"
DETERMINISTIC_RESEED_REQUIRED_KEYS = (
    "schema",
    "reseed_policy",
    "seed",
    "data_seed",
    "completed_task_idx",
    "bit_exact_stream_guaranteed",
)

REQUIRED_LORA_CONFIG_KEYS = ("lora_r", "lora_alpha", "lora_dropout", "target_modules")

# Explicit allow-to-exclude list of NON-BEHAVIORAL runtime/environment metadata keys in HF config.to_dict().
# Every other key in config.to_dict() (including attention_dropout, layer_types, rope_parameters,
# rope_theta, sliding_window, num_key_value_heads, hidden_act, etc.) IS preserved & strictly type-checked!
NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS = frozenset({
    "_name_or_path",
    "_commit_hash",
    "_attn_implementation",
    "_attn_implementation_internal",
    "_attn_implementation_autoset",
    "transformers_version",
    "dtype",
    "torch_dtype",
    "use_cache",
    "return_dict",
    "output_attentions",
    "output_hidden_states",
    "id2label",
    "label2id",
    "problem_type",
    "auto_map",
    "task_specific_params",
    "finetuning_task",
    "tokenizer_class",
    "prefix",
    "sep_token_id",
    "bad_words_ids",
    "begin_suppress_tokens",
    "suppress_tokens",
    "forced_bos_token_id",
    "forced_eos_token_id",
    "tf_legacy_loss",
    "use_bfloat16",
    "torchscript",
})

# Key behavioral fields documented for audit traceability (all retained automatically by full canonicalizer)
DOCUMENTED_KEY_BEHAVIORAL_CONFIG_FIELDS = (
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
    "attention_dropout",
    "layer_types",
    "pruned_heads",
    "rope_parameters",
    "rope_theta",
    "rope_scaling",
    "sliding_window",
    "use_sliding_window",
    "max_window_layers",
    "max_position_embeddings",
    "tie_word_embeddings",
    "attention_bias",
    "mlp_bias",
    "pretraining_tp",
    "chunk_size_feed_forward",
    "initializer_range",
    "is_encoder_decoder",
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
    "is_synthetic_model",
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
    """Raised when model_name, model_revision, canonical model_config, LoRA config, or base fingerprint fails."""


class CheckpointVersionError(CheckpointIdentityError):
    """Raised when checkpoint runtime major library versions (transformers/torch/peft) conflict with live env."""


class CheckpointRNGError(CheckpointCorruptionError):
    """Raised when rng_mode or rng_state fails strict schema or isolated RNG validation."""


class FatalCheckpointLoadError(CheckpointCorruptionError):
    """Raised ONLY if post-fault rollback of adapters or global RNG itself fails."""

    def __init__(self, message: str, *, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.status = "FATAL_CHECKPOINT_LOAD"
        self.details = dict(details or {})


def is_immutable_hf_revision(revision: str) -> bool:
    """Returns True iff revision is an exact 40-character hexadecimal Git commit SHA."""
    return isinstance(revision, str) and bool(_HEX40_RE.match(revision))


def is_synthetic_model_identity(model_name: str) -> bool:
    """
    Returns True ONLY for explicit offline synthetic model names prefixed with
    'synthetic/' or 'synthetic_' (and no whitespace/empty suffix).
    Real Hugging Face IDs (e.g. 'Qwen/Qwen2.5-1.5B-Instruct', 'myorg/synthetic-model')
    return False and CANNOT borrow `synthetic_random_init_no_download`.
    """
    if not isinstance(model_name, str):
        return False
    name = model_name.strip()
    if not name or any(ch.isspace() for ch in name):
        return False
    for pref in SYNTHETIC_MODEL_PREFIXES:
        if name.startswith(pref) and len(name) > len(pref):
            return True
    return False


def validate_model_identity_policy(model_name: str, model_revision: str) -> Tuple[str, str, bool]:
    """
    Unified fail-closed identity & revision policy shared by BOTH save_task_checkpoint()
    and load_task_checkpoint() (default unconditionally enforced!).

    Rules:
      - `model_name` must be a non-empty string without leading/trailing garbage.
      - `model_revision` must be a non-empty string with NO mutable alias
        (main/master/head/latest/default/dev/develop/nightly/trunk).
      - If `model_revision == 'synthetic_random_init_no_download'`:
          ONLY allowed when `is_synthetic_model_identity(model_name)` is True!
          Rejected for ALL real / non-synthetic model names.
      - Otherwise:
          MUST be an exact 40-character hexadecimal commit SHA (`^[0-9a-fA-F]{40}$`).
          Tags (`v1.0.0`, `release-1`), 39/41-char strings, and non-hex 40-char strings
          are ALWAYS rejected.

    Returns: `(clean_model_name, clean_model_revision, is_synthetic)`
    """
    if not isinstance(model_name, str) or not model_name.strip():
        raise CheckpointIdentityError("model_name must be a non-empty string")
    if not isinstance(model_revision, str):
        raise CheckpointIdentityError(f"model_revision must be a string, got {type(model_revision).__name__}")
    clean_name = model_name.strip()
    clean_rev = model_revision.strip()
    if clean_rev != model_revision:
        raise CheckpointIdentityError(
            f"model_revision {model_revision!r} contains leading/trailing whitespace"
        )
    if clean_rev.lower() in MUTABLE_REVISION_NAMES:
        raise CheckpointIdentityError(
            f"Mutable or empty model_revision {model_revision!r} is forbidden; "
            "real Hugging Face models require an immutable 40-hex commit SHA."
        )

    is_synth = is_synthetic_model_identity(clean_name)
    if clean_rev == SYNTHETIC_OFFLINE_REVISION:
        if not is_synth:
            raise CheckpointIdentityError(
                f"Non-synthetic model {clean_name!r} is forbidden from using synthetic offline "
                f"revision token {SYNTHETIC_OFFLINE_REVISION!r}; provide a 40-hex commit SHA."
            )
        return clean_name, clean_rev, True

    if not is_immutable_hf_revision(clean_rev):
        raise CheckpointIdentityError(
            f"model_revision {clean_rev!r} for model {clean_name!r} is NOT an immutable "
            "40-character hexadecimal commit SHA (branches, tags, vX.Y.Z, 39/41-char, and "
            "non-hex strings are rejected by default fail-closed policy)."
        )
    return clean_name, clean_rev, is_synth


def _normalize_typed_value(v: Any, path: str = "config") -> Any:
    """
    Preserves exact Python types (None, bool, int, float, str, list, dict) WITHOUT
    flattening arbitrary objects via str(). Rejects unexpected non-serializable values.
    """
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, int):  # note: bool already handled above!
        return int(v)
    if isinstance(v, float):
        return float(v)
    if isinstance(v, dict):
        return {str(k): _normalize_typed_value(val, f"{path}[{k!r}]") for k, val in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, (list, tuple)):
        return [_normalize_typed_value(x, f"{path}[{i}]") for i, x in enumerate(v)]
    if isinstance(v, set):
        items = [_normalize_typed_value(x, f"{path}{{}}") for x in v]
        return sorted(items, key=lambda x: (type(x).__name__, repr(x)))
    raise CheckpointIdentityError(
        f"Unsupported value type in model_config at {path}: {type(v).__name__}"
    )


def strict_typed_equal(a: Any, b: Any, path: str = "config") -> Tuple[bool, str]:
    """
    Strict recursive equality preserving exact Python type distinctions:
      - `bool` vs `int` (`True != 1`, `False != 0`)
      - `int` vs `float` (`1 != 1.0`, `0 != 0.0`)
      - `list` element order & exact element types
      - `dict` exact key set & exact value types
      - `float` NaN equality handled safely; -0.0/0.0 sign respected via exact equality
    """
    if type(a) is not type(b):
        return False, f"{path}: type mismatch ({type(a).__name__}={a!r} vs {type(b).__name__}={b!r})"
    if isinstance(a, float):
        if math.isnan(a) and math.isnan(b):
            return True, "OK"
        if a != b:
            return False, f"{path}: float mismatch ({a!r} vs {b!r})"
        return True, "OK"
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            only_a = sorted(set(a.keys()) - set(b.keys()))
            only_b = sorted(set(b.keys()) - set(a.keys()))
            return False, f"{path}: dict keys differ (only_ckpt={only_a}, only_live={only_b})"
        for k in sorted(a.keys()):
            ok, msg = strict_typed_equal(a[k], b[k], f"{path}.{k}")
            if not ok:
                return False, msg
        return True, "OK"
    if isinstance(a, list):
        if len(a) != len(b):
            return False, f"{path}: list length mismatch ({len(a)} vs {len(b)})"
        for i, (xa, xb) in enumerate(zip(a, b)):
            ok, msg = strict_typed_equal(xa, xb, f"{path}[{i}]")
            if not ok:
                return False, msg
        return True, "OK"
    if a != b:
        return False, f"{path}: value mismatch ({a!r} vs {b!r})"
    return True, "OK"


def diff_canonical_configs(ckpt_cfg: Dict[str, Any], live_cfg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Returns per-key structured diff (including type differences) between two canonical configs."""
    diffs: Dict[str, Dict[str, Any]] = {}
    for k in sorted(set(ckpt_cfg.keys()) | set(live_cfg.keys())):
        if k not in ckpt_cfg:
            diffs[k] = {"ckpt": "<MISSING>", "live": live_cfg[k], "reason": "missing_in_ckpt"}
        elif k not in live_cfg:
            diffs[k] = {"ckpt": ckpt_cfg[k], "live": "<MISSING>", "reason": "missing_in_live"}
        else:
            ok, msg = strict_typed_equal(ckpt_cfg[k], live_cfg[k], k)
            if not ok:
                diffs[k] = {
                    "ckpt": ckpt_cfg[k],
                    "ckpt_type": type(ckpt_cfg[k]).__name__,
                    "live": live_cfg[k],
                    "live_type": type(live_cfg[k]).__name__,
                    "reason": msg,
                }
    return diffs


def canonicalize_model_config(cfg_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Canonicalizes full `model.config.to_dict()`, explicitly excluding only
    `NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS` (runtime/env/return-format metadata).
    Preserves ALL behavioral & architectural fields — including `attention_dropout`,
    `layer_types`, `rope_parameters`, `rope_theta`, `sliding_window`, `num_key_value_heads`,
    `hidden_act`, `rms_norm_eps`, etc. — with exact Python types (no `str()` flattening).
    """
    if not isinstance(cfg_dict, dict):
        raise CheckpointIdentityError("model_config must be a dict")
    out: Dict[str, Any] = {}
    for k in sorted(cfg_dict.keys()):
        ks = str(k)
        if ks in NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS:
            continue
        out[ks] = _normalize_typed_value(cfg_dict[k], f"config.{ks}")
    return out


def _normalize_lora_config(raw: Dict[str, Any], label: str) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise CheckpointIdentityError(f"{label} must be a dict")
    missing = [k for k in REQUIRED_LORA_CONFIG_KEYS if k not in raw]
    if missing:
        raise CheckpointIdentityError(f"{label} missing required LoRA config keys: {missing}")
    r_val = raw["lora_r"]
    if isinstance(r_val, bool) or not isinstance(r_val, int) or r_val <= 0:
        raise CheckpointIdentityError(f"{label}.lora_r must be a positive int, got {r_val!r}")
    alpha_val = raw["lora_alpha"]
    if isinstance(alpha_val, bool) or not isinstance(alpha_val, (int, float)) or not math.isfinite(float(alpha_val)):
        raise CheckpointIdentityError(f"{label}.lora_alpha must be finite number, got {alpha_val!r}")
    drop_val = raw["lora_dropout"]
    if isinstance(drop_val, bool) or not isinstance(drop_val, (int, float)) or not math.isfinite(float(drop_val)):
        raise CheckpointIdentityError(f"{label}.lora_dropout must be finite number, got {drop_val!r}")
    tm = raw["target_modules"]
    if isinstance(tm, (set, list, tuple)):
        tm_norm = sorted(str(x) for x in tm)
    elif isinstance(tm, str) and tm.strip():
        tm_norm = [tm.strip()]
    else:
        raise CheckpointIdentityError(f"{label}.target_modules invalid: {tm!r}")
    if not tm_norm:
        raise CheckpointIdentityError(f"{label}.target_modules cannot be empty")
    return {
        "lora_r": int(r_val),
        "lora_alpha": float(alpha_val),
        "lora_dropout": float(drop_val),
        "target_modules": tm_norm,
    }


def extract_live_lora_config(model: torch.nn.Module) -> Optional[Dict[str, Any]]:
    """Extracts normalized LoRA config from a live PEFT model (returns None if unavailable)."""
    peft_cfg_map = getattr(model, "peft_config", None)
    if not isinstance(peft_cfg_map, dict) or not peft_cfg_map:
        return None
    active_name = getattr(model, "active_adapter", "default")
    if isinstance(active_name, list):
        if not active_name:
            return None
        active_name = active_name[0]
    lc = peft_cfg_map.get(active_name) or next(iter(peft_cfg_map.values()))
    if lc is None:
        return None
    raw = {
        "lora_r": getattr(lc, "r", None),
        "lora_alpha": getattr(lc, "lora_alpha", None),
        "lora_dropout": getattr(lc, "lora_dropout", None),
        "target_modules": getattr(lc, "target_modules", None),
    }
    if any(v is None for v in raw.values()):
        return None
    return _normalize_lora_config(raw, "live_peft_config")


def build_deterministic_reseed_payload(
    *, seed: int, data_seed: int, completed_task_idx: int
) -> Dict[str, Any]:
    return {
        "schema": DETERMINISTIC_RESEED_SCHEMA,
        "reseed_policy": DETERMINISTIC_RESEED_POLICY,
        "seed": int(seed),
        "data_seed": int(data_seed),
        "completed_task_idx": int(completed_task_idx),
        "bit_exact_stream_guaranteed": False,
    }


def validate_rng_payload_isolated(
    rng_mode: Any,
    rng_state: Any,
    *,
    payload_seed: int,
    payload_data_seed: int,
    payload_completed_task_idx: int,
    cuda_adapter: Optional[CudaRuntimeAdapter] = None,
    require_cuda_match: bool = False,
    allow_cross_device_rng_drop: bool = False,
    allow_cpu_ckpt_without_cuda_rng: bool = False,
) -> Dict[str, Any]:
    """
    Validates `rng_mode` and `rng_state` strictly using ISOLATED temporary RNG objects
    (`random.Random()` and `torch.Generator(device='cpu')`) without EVER touching
    process-global RNG state or any model adapter weights.
    """
    if not isinstance(rng_mode, str) or rng_mode not in VALID_RNG_MODES:
        raise CheckpointRNGError(
            f"Unsupported rng_mode {rng_mode!r}; allowed modes are {list(VALID_RNG_MODES)}"
        )

    if rng_mode == "full_rng_saved":
        if not isinstance(rng_state, dict):
            raise CheckpointRNGError(
                f"rng_mode='full_rng_saved' requires dict rng_state, got {type(rng_state).__name__}"
            )
        req = {"python_random", "torch_cpu"}
        cuda_pair = {"torch_cuda_all", "cuda_device_count"}
        keys_set = set(rng_state.keys())
        missing = sorted(req - keys_set)
        extra = sorted(keys_set - (req | cuda_pair))
        has_any_cuda_key = bool(keys_set & cuda_pair)
        has_both_cuda_keys = cuda_pair.issubset(keys_set)
        if missing or extra or (has_any_cuda_key and not has_both_cuda_keys):
            raise CheckpointRNGError(
                f"full_rng_saved rng_state keys invalid: missing={missing}, extra={extra}, "
                f"partial_cuda_pair={has_any_cuda_key and not has_both_cuda_keys}"
            )
        py_state = rng_state["python_random"]
        if not isinstance(py_state, tuple) or len(py_state) != 3:
            raise CheckpointRNGError(
                "python_random state must be a 3-tuple (version, internalstate, gauss_next)"
            )
        ver, internal, gauss_next = py_state
        if isinstance(ver, bool) or not isinstance(ver, int):
            raise CheckpointRNGError(f"python_random version must be int, got {type(ver).__name__}")
        if not isinstance(internal, tuple) or len(internal) != 625:
            raise CheckpointRNGError(
                f"python_random internalstate must be a 625-tuple, got {type(internal).__name__}"
                + (f" of len {len(internal)}" if isinstance(internal, (tuple, list)) else "")
            )
        if not all((not isinstance(x, bool) and isinstance(x, int)) for x in internal):
            raise CheckpointRNGError("python_random internalstate entries must all be ints")
        if gauss_next is not None and (isinstance(gauss_next, bool) or not isinstance(gauss_next, float)):
            raise CheckpointRNGError(
                f"python_random gauss_next must be float or None, got {type(gauss_next).__name__}"
            )
        # Validate on isolated temporary random.Random() (NEVER touch global random!)
        try:
            tmp_py = random.Random()
            tmp_py.setstate(py_state)
            roundtrip_py = tmp_py.getstate()
            if roundtrip_py != py_state:
                raise CheckpointRNGError("python_random state failed round-trip equality on temporary Random()")
            _ = tmp_py.random()
        except CheckpointRNGError:
            raise
        except Exception as exc:
            raise CheckpointRNGError(f"Invalid python_random state rejected by Random.setstate: {exc}") from exc

        tc_state = rng_state["torch_cpu"]
        if not isinstance(tc_state, torch.Tensor):
            raise CheckpointRNGError(
                f"torch_cpu RNG state must be a torch.Tensor, got {type(tc_state).__name__}"
            )
        if tc_state.device.type != "cpu":
            raise CheckpointRNGError(
                f"torch_cpu RNG state must reside on CPU, got device={tc_state.device}"
            )
        if tc_state.dtype != torch.uint8:
            raise CheckpointRNGError(
                f"torch_cpu RNG state must have dtype=torch.uint8, got {tc_state.dtype}"
            )
        expected_shape = tuple(torch.Generator(device="cpu").get_state().shape)
        if tc_state.ndim != 1 or tuple(tc_state.shape) != expected_shape:
            raise CheckpointRNGError(
                f"torch_cpu RNG state must have shape {expected_shape}, got {tuple(tc_state.shape)}"
            )
        tc_clone = tc_state.detach().cpu().contiguous().clone()
        # Validate on isolated temporary torch.Generator(device='cpu') (NEVER touch global torch RNG!)
        try:
            tmp_gen = torch.Generator(device="cpu")
            tmp_gen.set_state(tc_clone)
            if not torch.equal(tmp_gen.get_state(), tc_clone):
                raise CheckpointRNGError("torch_cpu RNG state failed round-trip equality on temporary Generator")
            probe = torch.rand(1, generator=tmp_gen)
            if not bool(torch.isfinite(probe).all().item()):
                raise CheckpointRNGError("torch_cpu RNG probe generated non-finite value")
        except CheckpointRNGError:
            raise
        except Exception as exc:
            raise CheckpointRNGError(f"Invalid torch_cpu RNG state rejected by Generator.set_state: {exc}") from exc

        adapter = cuda_adapter if cuda_adapter is not None else DEFAULT_CUDA_ADAPTER
        live_cuda_avail = bool(adapter.is_available())
        live_cuda_cnt = int(adapter.device_count()) if live_cuda_avail else 0
        cuda_clones: Optional[List[torch.Tensor]] = None
        saved_cuda_cnt = 0

        if has_both_cuda_keys:
            raw_cnt = rng_state["cuda_device_count"]
            if isinstance(raw_cnt, bool) or not isinstance(raw_cnt, int) or raw_cnt <= 0:
                raise CheckpointRNGError(
                    f"cuda_device_count must be a positive int when CUDA RNG is saved, got {raw_cnt!r}"
                )
            raw_states = rng_state["torch_cuda_all"]
            if not isinstance(raw_states, list) or len(raw_states) != raw_cnt:
                raise CheckpointRNGError(
                    f"torch_cuda_all must be a list of length {raw_cnt}, "
                    f"got {type(raw_states).__name__}"
                    + (f" len={len(raw_states)}" if isinstance(raw_states, (list, tuple)) else "")
                )
            cuda_clones = []
            for dev_i, st_i in enumerate(raw_states):
                if not isinstance(st_i, torch.Tensor):
                    raise CheckpointRNGError(
                        f"torch_cuda_all[{dev_i}] must be a torch.Tensor, got {type(st_i).__name__}"
                    )
                if st_i.device.type != "cpu":
                    raise CheckpointRNGError(
                        f"torch_cuda_all[{dev_i}] must reside on CPU, got device={st_i.device}"
                    )
                if st_i.dtype != torch.uint8:
                    raise CheckpointRNGError(
                        f"torch_cuda_all[{dev_i}] must have dtype=torch.uint8, got {st_i.dtype}"
                    )
                if st_i.ndim != 1 or st_i.numel() <= 0:
                    raise CheckpointRNGError(
                        f"torch_cuda_all[{dev_i}] must be a non-empty 1D uint8 tensor, got shape={tuple(st_i.shape)}"
                    )
                st_c = st_i.detach().cpu().contiguous().clone()
                if live_cuda_avail:
                    if live_cuda_cnt != raw_cnt:
                        raise CheckpointRNGError(
                            f"CUDA device count mismatch: ckpt={raw_cnt} vs live={live_cuda_cnt}"
                        )
                    try:
                        adapter.validate_cuda_rng_state_isolated(dev_i, st_c)
                    except CheckpointRNGError:
                        raise
                    except Exception as exc:
                        raise CheckpointRNGError(
                            f"Isolated CUDA RNG validation failed on device {dev_i}: {exc}"
                        ) from exc
                cuda_clones.append(st_c)
            saved_cuda_cnt = raw_cnt
            if require_cuda_match and (not live_cuda_avail) and (not allow_cross_device_rng_drop):
                raise CheckpointRNGError(
                    f"Checkpoint carries CUDA RNG for {raw_cnt} device(s), but live host has CUDA unavailable. "
                    "Pass allow_cross_device_rng_drop=True only if dropping CUDA RNG is explicitly intended."
                )
        elif require_cuda_match and live_cuda_avail and (not allow_cpu_ckpt_without_cuda_rng):
            raise CheckpointRNGError(
                "CPU-only checkpoint has no torch_cuda_all RNG state; cannot claim deterministic CUDA restore "
                f"on {live_cuda_cnt} live CUDA device(s) unless allow_cpu_ckpt_without_cuda_rng=True."
            )

        return {
            "rng_mode": "full_rng_saved",
            "python_random": py_state,
            "torch_cpu": tc_clone,
            "torch_cpu_shape": list(tc_clone.shape),
            "has_cuda_rng": has_both_cuda_keys,
            "cuda_device_count": saved_cuda_cnt,
            "torch_cuda_all": cuda_clones,
            "bit_exact_stream_guaranteed": bool(
                (not live_cuda_avail and not has_both_cuda_keys)
                or (live_cuda_avail and has_both_cuda_keys and live_cuda_cnt == saved_cuda_cnt)
            ),
        }

    # deterministic_task_reseed strict fixed schema
    if not isinstance(rng_state, dict):
        raise CheckpointRNGError(
            "rng_mode='deterministic_task_reseed' requires structured dict rng_state "
            f"with keys {list(DETERMINISTIC_RESEED_REQUIRED_KEYS)}, got {type(rng_state).__name__}"
        )
    req_d = set(DETERMINISTIC_RESEED_REQUIRED_KEYS)
    missing = sorted(req_d - set(rng_state.keys()))
    extra = sorted(set(rng_state.keys()) - req_d)
    if missing or extra:
        raise CheckpointRNGError(
            f"deterministic_task_reseed rng_state schema mismatch: missing={missing}, extra={extra}"
        )
    if rng_state["schema"] != DETERMINISTIC_RESEED_SCHEMA:
        raise CheckpointRNGError(
            f"deterministic_task_reseed schema must be {DETERMINISTIC_RESEED_SCHEMA!r}, "
            f"got {rng_state['schema']!r}"
        )
    if rng_state["reseed_policy"] != DETERMINISTIC_RESEED_POLICY:
        raise CheckpointRNGError(
            f"deterministic_task_reseed reseed_policy must be {DETERMINISTIC_RESEED_POLICY!r}, "
            f"got {rng_state['reseed_policy']!r}"
        )
    if rng_state["bit_exact_stream_guaranteed"] is not False:
        raise CheckpointRNGError(
            "deterministic_task_reseed must explicitly set bit_exact_stream_guaranteed=False "
            f"(got {rng_state['bit_exact_stream_guaranteed']!r})"
        )
    for k, exp_v in (
        ("seed", payload_seed),
        ("data_seed", payload_data_seed),
        ("completed_task_idx", payload_completed_task_idx),
    ):
        val = rng_state[k]
        if isinstance(val, bool) or not isinstance(val, int) or val != int(exp_v):
            raise CheckpointRNGError(
                f"deterministic_task_reseed[{k!r}]={val!r} disagrees with payload {exp_v!r}"
            )
    return {
        "rng_mode": "deterministic_task_reseed",
        "python_random": None,
        "torch_cpu": None,
        "has_cuda_rng": False,
        "cuda_device_count": 0,
        "torch_cuda_all": None,
        "bit_exact_stream_guaranteed": False,
    }


def tensor_raw_bytes(t: torch.Tensor) -> bytes:
    """
    Phase 2.5.3 BLK-05.3: Lossless raw-byte view for ANY tensor dtype including
    torch.bfloat16, torch.float16, torch.float32, torch.float64, ints, bools,
    non-contiguous views, 0-D scalars, and empty tensors — ZERO float conversion.
    """
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(t).__name__}")
    if t.numel() == 0:
        return b""
    arr = t.detach().cpu().contiguous()
    return arr.reshape(-1).view(torch.uint8).numpy().tobytes()


def compute_base_weight_fingerprint(model: torch.nn.Module) -> Dict[str, Any]:
    """
    Optional streaming SHA-256 fingerprint over all frozen non-LoRA base model parameters.
    Distinct from model_revision:
      - model_revision verifies provenance / immutable HF 40-hex commit SHA (O(1) cost).
      - base_weight_fingerprint verifies in-memory frozen tensor bytes (O(model_bytes) cost).
    """
    t0 = time.perf_counter()
    h = hashlib.sha256()
    tensor_count = 0
    total_bytes = 0
    for name, p in sorted(model.named_parameters()):
        if ".lora_A." in name or ".lora_B." in name:
            continue
        header = f"{name}|{tuple(p.shape)}|{p.dtype}\n".encode("utf-8")
        h.update(header)
        raw = tensor_raw_bytes(p)
        h.update(raw)
        tensor_count += 1
        total_bytes += len(raw)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "algorithm": "sha256_streaming_frozen_base_params_raw_uint8_bytes",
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
        "security_trust_boundary": (
            "SHA-256 detects accidental corruption and truncation ONLY; it is NOT a cryptographic "
            "origin authentication or digital signature mechanism. Because torch.load(..., weights_only=False) "
            "uses Python pickle deserialization, SHA-256 cannot stop malicious code execution from untrusted files."
        ),
        "envelope_keys": list(REQUIRED_TOP_LEVEL_KEYS),
        "required_payload_keys": list(REQUIRED_PAYLOAD_KEYS),
        "optional_payload_keys": ["base_weight_fingerprint", "runtime_env"],
        "required_metric_keys": list(REQUIRED_METRIC_KEYS),
        "required_hyperparam_keys": list(REQUIRED_HYPERPARAM_KEYS),
        "canonical_config_strategy": "full config.to_dict() minus explicit NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS, strict typed comparison (bool != int != float, no str() flattening)",
        "excluded_non_behavioral_config_keys": sorted(NON_BEHAVIORAL_CONFIG_EXCLUDE_KEYS),
        "documented_key_behavioral_config_fields": list(DOCUMENTED_KEY_BEHAVIORAL_CONFIG_FIELDS),
        "model_revision_policy": (
            "Default fail-closed unconditionally enforced on save & load: real/non-synthetic models MUST "
            "provide a 40-hex commit SHA (^[0-9a-fA-F]{40}$). Synthetic token "
            f"'{SYNTHETIC_OFFLINE_REVISION}' is ONLY allowed when model_name starts with "
            f"{list(SYNTHETIC_MODEL_PREFIXES)}."
        ),
        "missing_peft_config_policy": (
            "If checkpoint contains LoRA adapters and live model has no extractable peft_config, "
            "load is REJECTED unless caller supplies complete expected_lora_config."
        ),
        "rng_modes": {
            "full_rng_saved": (
                "Saves Python random.getstate() + PyTorch CPU torch.get_rng_state(). "
                "Validated on isolated temp Random() & torch.Generator(device='cpu') BEFORE adapter write. "
                "CPU-only guarantee; does NOT cover CUDA RNG or real GradScaler."
            ),
            "deterministic_task_reseed": (
                f"Fixed structured dict ({list(DETERMINISTIC_RESEED_REQUIRED_KEYS)}) with "
                "bit_exact_stream_guaranteed=False. Does NOT claim bit-exact continuation of un-reseeded streams."
            ),
        },
        "transactional_load_order": [
            "1. Read envelope + check schema_version + verify SHA-256",
            "2. Deserialize payload + verify required payload/metric/hyperparam keys",
            "3. Enforce unified model identity & immutable revision policy (caller & ckpt)",
            "4. Verify strict typed canonical model_config equality (incl. attention_dropout & layer_types)",
            "5. Verify LoRA config (reject missing live peft_config unless expected_lora_config supplied)",
            "6. Optionally verify frozen base-weight SHA-256 fingerprint",
            "7. Validate & reconstruct FactoredAnchorBank (width <= 2r) & SubspaceBank",
            "8. Validate adapter keys, float32 dtype, shapes, and finiteness",
            "9. Validate rng_mode & rng_state via isolated temp Random() & torch.Generator('cpu')",
            "10. Backup current live adapters + live global Python & PyTorch CPU RNG",
            "11. Apply adapter copy_ -> apply target RNG -> post-commit readback -> rebuild & validate prev_b_snapshots (keys/shape/dtype/finite/bit-exact)",
            "12. On ANY failure: rollback BOTH adapters AND global RNG bit-exact (or raise FATAL_CHECKPOINT_LOAD)",
        ],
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
    include_base_fingerprint: bool = False,
    cuda_adapter: Optional[CudaRuntimeAdapter] = None,
    runtime_env_override: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Saves a complete Task-boundary checkpoint via temp file + fsync + os.replace.
    Enforces default fail-closed immutable HF revision policy unconditionally.
    """
    path = Path(path)
    clean_name, clean_rev, is_synth = validate_model_identity_policy(model_name, model_revision)

    if rng_mode not in VALID_RNG_MODES:
        raise CheckpointRNGError(f"Unsupported rng_mode {rng_mode!r}; allowed={list(VALID_RNG_MODES)}")
    for k in REQUIRED_METRIC_KEYS:
        if k not in metrics:
            raise ValueError(f"Missing required metric key: {k}")
    for k in REQUIRED_HYPERPARAM_KEYS:
        if k not in hyperparams:
            raise ValueError(f"Missing required hyperparam key: {k}")
    _normalize_lora_config(hyperparams, "hyperparams")

    raw_cfg = model.config.to_dict()
    canon_cfg = canonicalize_model_config(raw_cfg)
    base_fp = compute_base_weight_fingerprint(model) if include_base_fingerprint else None

    adapter = cuda_adapter if cuda_adapter is not None else DEFAULT_CUDA_ADAPTER
    cuda_rng_saved = False
    cuda_dev_cnt = 0
    if rng_mode == "full_rng_saved":
        rng_state: Dict[str, Any] = {
            "python_random": random.getstate(),
            "torch_cpu": torch.get_rng_state().clone(),
        }
        # BLK-03.1: Save real CUDA RNG ONLY when CUDA is available; NEVER fabricate on CPU!
        if adapter.is_available():
            cuda_states = [t.detach().cpu().contiguous().clone() for t in adapter.get_rng_state_all()]
            exp_cnt = int(adapter.device_count())
            if exp_cnt <= 0 or len(cuda_states) != exp_cnt:
                raise CheckpointRNGError(
                    f"get_rng_state_all returned {len(cuda_states)} states, expected device_count={exp_cnt}"
                )
            rng_state["torch_cuda_all"] = cuda_states
            rng_state["cuda_device_count"] = exp_cnt
            cuda_rng_saved = True
            cuda_dev_cnt = exp_cnt
    else:
        rng_state = build_deterministic_reseed_payload(
            seed=int(seed), data_seed=int(data_seed), completed_task_idx=int(completed_task_idx)
        )

    validate_rng_payload_isolated(
        rng_mode,
        rng_state,
        payload_seed=int(seed),
        payload_data_seed=int(data_seed),
        payload_completed_task_idx=int(completed_task_idx),
        cuda_adapter=adapter,
        require_cuda_match=True,
    )

    payload = {
        "run_id": str(run_id),
        "method": str(method),
        "seed": int(seed),
        "data_seed": int(data_seed),
        "completed_task_idx": int(completed_task_idx),
        "model_name": clean_name,
        "model_revision": clean_rev,
        "is_synthetic_model": bool(is_synth),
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
        "runtime_env": dict(runtime_env_override) if runtime_env_override is not None else get_runtime_env_versions(),
        "optimizer_reset_note": "Fresh AdamW and scheduler constructed per Task (mirrors train_loop4.py L410 & L436).",
    }

    path.parent.mkdir(parents=True, exist_ok=True)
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
        "model_name": clean_name,
        "model_revision": clean_rev,
        "is_synthetic_model": bool(is_synth),
        "base_weight_fingerprint": base_fp,
        "cuda_rng_saved": cuda_rng_saved,
        "cuda_device_count": cuda_dev_cnt,
    }


def load_task_checkpoint(
    path: Path,
    model: torch.nn.Module,
    *,
    expected_model_name: str,
    expected_model_revision: str,
    expected_lora_config: Optional[Dict[str, Any]] = None,
    verify_base_fingerprint: bool = False,
    restore_rng: bool = True,
    cuda_adapter: Optional[CudaRuntimeAdapter] = None,
    allow_cross_major_version: bool = False,
    allow_cross_device_rng_drop: bool = False,
    allow_cpu_ckpt_without_cuda_rng: bool = False,
    _live_env_override: Optional[Dict[str, str]] = None,
    # Test-only fault injection hooks for verifying atomic rollback & FATAL_CHECKPOINT_LOAD
    _inject_adapter_copy_fault: Optional[Tuple[int, BaseException]] = None,
    _inject_rng_apply_fault: Optional[Tuple[str, BaseException]] = None,
    _inject_prev_b_rebuild_fault: Optional[BaseException] = None,
    _inject_rollback_fault: Optional[BaseException] = None,
    _inject_rollback_adapter_fault: Optional[Tuple[int, BaseException]] = None,
) -> Dict[str, Any]:
    """
    Atomically validates and loads a Task-boundary checkpoint.
    Default fail-closed immutable HF revision policy is unconditionally enforced.
    ZERO adapter weights and ZERO global RNG states are modified unless ALL validation
    steps (including isolated temp RNG checks) pass. Any failure during the commit phase
    rolls back BOTH adapter weights AND process Python/PyTorch CPU RNG bit-exact (or
    raises FatalCheckpointLoadError with status='FATAL_CHECKPOINT_LOAD').
    """
    # Step 0: Enforce unified identity & immutable revision policy on caller args first
    exp_name, exp_rev, exp_is_synth = validate_model_identity_policy(
        expected_model_name, expected_model_revision
    )

    # Step 1: Read envelope + schema version + SHA-256 integrity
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
        raise CheckpointCorruptionError(
            f"Unsupported schema_version: {envelope['schema_version']!r} (expected {CHECKPOINT_SCHEMA_VERSION!r})"
        )
    raw_bytes = envelope["payload_bytes"]
    if not isinstance(raw_bytes, (bytes, bytearray)):
        raise CheckpointCorruptionError("payload_bytes is not bytes")
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != envelope["payload_sha256"]:
        raise CheckpointCorruptionError(
            f"SHA-256 checksum mismatch: expected {envelope['payload_sha256']}, got {actual_sha}"
        )

    # Step 2: Deserialize payload & check required keys
    try:
        payload = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
    except Exception as exc:
        raise CheckpointCorruptionError(f"Failed to deserialize payload: {exc}") from exc

    if not isinstance(payload, dict):
        raise CheckpointCorruptionError("Checkpoint payload is not a dict")
    for k in REQUIRED_PAYLOAD_KEYS:
        if k not in payload:
            raise CheckpointCorruptionError(f"Missing required payload key: {k}")
    if not isinstance(payload["metrics"], dict):
        raise CheckpointCorruptionError("payload['metrics'] must be a dict")
    for k in REQUIRED_METRIC_KEYS:
        if k not in payload["metrics"]:
            raise CheckpointCorruptionError(f"Missing required metric key: {k}")
    if not isinstance(payload["hyperparams"], dict):
        raise CheckpointCorruptionError("payload['hyperparams'] must be a dict")
    for k in REQUIRED_HYPERPARAM_KEYS:
        if k not in payload["hyperparams"]:
            raise CheckpointCorruptionError(f"Missing required hyperparam key: {k}")

    # Step 2b (Phase 2.5.3 Section 9): Runtime major library version compatibility gate
    saved_runtime_env = payload.get("runtime_env", None)
    if saved_runtime_env is not None and not allow_cross_major_version:
        env_ok, env_diffs = check_runtime_env_compatibility(
            saved_runtime_env, live_env=_live_env_override
        )
        if not env_ok:
            raise CheckpointVersionError(
                "Cross-major runtime environment mismatch (pass allow_cross_major_version=True to override): "
                + "; ".join(env_diffs)
            )

    # Step 3: Enforce unified model identity & immutable revision policy on checkpoint + match caller
    ckpt_name, ckpt_rev, ckpt_is_synth = validate_model_identity_policy(
        payload["model_name"], payload["model_revision"]
    )
    if not isinstance(payload["is_synthetic_model"], bool) or payload["is_synthetic_model"] != ckpt_is_synth:
        raise CheckpointIdentityError(
            f"Checkpoint is_synthetic_model flag ({payload['is_synthetic_model']!r}) disagrees "
            f"with policy classification ({ckpt_is_synth!r}) for {ckpt_name!r}"
        )
    if ckpt_name != exp_name:
        raise CheckpointIdentityError(
            f"model_name mismatch: checkpoint has {ckpt_name!r}, expected {exp_name!r}"
        )
    if ckpt_rev != exp_rev:
        raise CheckpointIdentityError(
            f"model_revision mismatch: checkpoint has {ckpt_rev!r}, expected {exp_rev!r}"
        )
    if ckpt_is_synth != exp_is_synth:
        raise CheckpointIdentityError("Synthetic model classification mismatch")

    # Step 4: Strict typed canonical model_config verification (incl. attention_dropout & layer_types)
    ckpt_canon_from_raw = canonicalize_model_config(payload["model_config"])
    ckpt_canon_stored = payload["canonical_model_config"]
    if not isinstance(ckpt_canon_stored, dict):
        raise CheckpointIdentityError("Checkpoint canonical_model_config must be a dict")
    ok_internal, msg_internal = strict_typed_equal(ckpt_canon_from_raw, ckpt_canon_stored, "canonical_internal")
    if not ok_internal:
        raise CheckpointIdentityError(
            f"Checkpoint internal canonical_model_config disagrees with model_config: {msg_internal}"
        )
    live_canon = canonicalize_model_config(model.config.to_dict())
    cfg_diffs = diff_canonical_configs(ckpt_canon_from_raw, live_canon)
    if cfg_diffs:
        raise CheckpointIdentityError(f"Canonical model_config mismatch: {cfg_diffs}")

    # Step 5: LoRA config verification — NEVER silently skip when live peft_config is missing!
    ckpt_lora = _normalize_lora_config(payload["hyperparams"], "checkpoint.hyperparams")
    adapter_state = payload["adapter_state"]
    if not isinstance(adapter_state, dict):
        raise CheckpointCorruptionError("adapter_state is not a dict")
    has_lora_adapters = any((".lora_A." in k or ".lora_B." in k) for k in adapter_state.keys())
    live_lora = extract_live_lora_config(model)

    if live_lora is None:
        if has_lora_adapters and expected_lora_config is None:
            raise CheckpointIdentityError(
                "Live model exposes no extractable PEFT peft_config, while checkpoint contains "
                "LoRA adapters; refusing to silently skip LoRA config validation. "
                "Provide complete expected_lora_config or attach a valid PEFT model."
            )
    else:
        ok_lora, msg_lora = strict_typed_equal(ckpt_lora, live_lora, "lora_config")
        if not ok_lora:
            raise CheckpointIdentityError(
                f"Live PEFT LoRA config mismatch ({msg_lora}): ckpt={ckpt_lora}, live={live_lora}"
            )

    if expected_lora_config is not None:
        exp_lora_norm = _normalize_lora_config(expected_lora_config, "expected_lora_config")
        ok_el, msg_el = strict_typed_equal(ckpt_lora, exp_lora_norm, "expected_lora_config")
        if not ok_el:
            raise CheckpointIdentityError(
                f"Expected LoRA config mismatch ({msg_el}): ckpt={ckpt_lora}, expected={exp_lora_norm}"
            )

    # Step 6: Optional frozen base-weight fingerprint verification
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

    # Step 7: Validate & reconstruct AnchorBank + SubspaceBank BEFORE any write
    try:
        anchor_bank = FactoredAnchorBank.from_state_dict(payload["factored_anchor_bank"])
        subspace_bank = SubspaceBank.from_state_dict(payload["subspace_bank"])
    except Exception as exc:
        raise CheckpointCorruptionError(f"Invalid bank state in checkpoint: {exc}") from exc

    if anchor_bank.lora_r != ckpt_lora["lora_r"]:
        raise CheckpointIdentityError(
            f"AnchorBank lora_r={anchor_bank.lora_r} disagrees with hyperparams lora_r={ckpt_lora['lora_r']}"
        )

    # Step 8: Validate exact adapter parameter keys, dtype (float32), shapes, and finiteness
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
            raise CheckpointCorruptionError(
                f"Shape mismatch on {n}: {tuple(t.shape)} vs {tuple(p.shape)}"
            )
        if not bool(torch.all(torch.isfinite(t)).item()):
            raise CheckpointCorruptionError(f"Non-finite tensor in checkpoint adapter_state[{n}]")

    # Step 9: Validate rng_mode & rng_state via ISOLATED temporary RNG objects BEFORE ANY WRITE!
    if isinstance(payload["seed"], bool) or not isinstance(payload["seed"], int):
        raise CheckpointCorruptionError("payload['seed'] must be int")
    if isinstance(payload["data_seed"], bool) or not isinstance(payload["data_seed"], int):
        raise CheckpointCorruptionError("payload['data_seed'] must be int")
    if isinstance(payload["completed_task_idx"], bool) or not isinstance(payload["completed_task_idx"], int):
        raise CheckpointCorruptionError("payload['completed_task_idx'] must be int")

    adapter = cuda_adapter if cuda_adapter is not None else DEFAULT_CUDA_ADAPTER
    live_cuda_avail = bool(adapter.is_available())
    validated_rng = validate_rng_payload_isolated(
        payload["rng_mode"],
        payload["rng_state"],
        payload_seed=payload["seed"],
        payload_data_seed=payload["data_seed"],
        payload_completed_task_idx=payload["completed_task_idx"],
        cuda_adapter=adapter,
        require_cuda_match=bool(restore_rng),
        allow_cross_device_rng_drop=allow_cross_device_rng_drop,
        allow_cpu_ckpt_without_cuda_rng=allow_cpu_ckpt_without_cuda_rng,
    )

    # Step 10: Backup live adapters AND live global process RNG (incl. CUDA if active) BEFORE commit!
    backup_adapters = {n: p.detach().cpu().clone() for n, p in target_params.items()}
    backup_py_rng = random.getstate()
    backup_torch_rng = torch.get_rng_state().clone()
    backup_cuda_rng: Optional[List[torch.Tensor]] = (
        [t.detach().cpu().contiguous().clone() for t in adapter.get_rng_state_all()]
        if live_cuda_avail else None
    )

    # Step 11: Transactional commit (Adapters + Process RNG + CUDA RNG + Post-commit verification)
    rng_restored_bit_exact = False
    cuda_rng_restored_bit_exact = False
    rng_scope_note = "CPU Python random + PyTorch CPU RNG saved/restored (CUDA unavailable; NOT fabricated)."
    prev_b_rebuilt: Dict[str, torch.Tensor] = {}
    try:
        with torch.no_grad():
            for idx, (n, p) in enumerate(target_params.items()):
                p.copy_(adapter_state[n])
                if _inject_adapter_copy_fault is not None and idx == _inject_adapter_copy_fault[0]:
                    raise _inject_adapter_copy_fault[1]

        if restore_rng and validated_rng["rng_mode"] == "full_rng_saved":
            random.setstate(validated_rng["python_random"])
            if _inject_rng_apply_fault is not None and _inject_rng_apply_fault[0] == "after_py":
                raise _inject_rng_apply_fault[1]
            torch.set_rng_state(validated_rng["torch_cpu"].clone())
            if _inject_rng_apply_fault is not None and _inject_rng_apply_fault[0] == "after_torch":
                raise _inject_rng_apply_fault[1]
            if live_cuda_avail and validated_rng["has_cuda_rng"] and validated_rng["torch_cuda_all"] is not None:
                adapter.set_rng_state_all([t.clone() for t in validated_rng["torch_cuda_all"]])
                if _inject_rng_apply_fault is not None and _inject_rng_apply_fault[0] == "after_cuda":
                    raise _inject_rng_apply_fault[1]
                cuda_rng_restored_bit_exact = True
                rng_scope_note = (
                    f"CPU Python random + PyTorch CPU RNG + PyTorch CUDA RNG "
                    f"({validated_rng['cuda_device_count']} device(s)) restored."
                )
            elif live_cuda_avail and not validated_rng["has_cuda_rng"]:
                rng_scope_note = (
                    "CPU Python random + PyTorch CPU RNG restored; CUDA RNG absent in CPU checkpoint "
                    "(explicitly allowed via allow_cpu_ckpt_without_cuda_rng=True)."
                )
            elif (not live_cuda_avail) and validated_rng["has_cuda_rng"]:
                rng_scope_note = (
                    "CPU Python random + PyTorch CPU RNG restored; checkpoint CUDA RNG dropped on CPU host "
                    "(explicitly allowed via allow_cross_device_rng_drop=True)."
                )
            rng_restored_bit_exact = bool(validated_rng["bit_exact_stream_guaranteed"])
        elif validated_rng["rng_mode"] == "deterministic_task_reseed":
            rng_scope_note = "deterministic_task_reseed mode (bit_exact_stream_guaranteed=False)."

        # Post-commit verification
        for n, p in target_params.items():
            if not torch.equal(p.detach().cpu(), adapter_state[n].detach().cpu()):
                raise CheckpointCorruptionError(f"Post-commit adapter readback mismatch on {n}")
        if restore_rng and validated_rng["rng_mode"] == "full_rng_saved":
            if random.getstate() != validated_rng["python_random"]:
                raise CheckpointRNGError("Post-commit Python RNG readback mismatch")
            if not torch.equal(torch.get_rng_state(), validated_rng["torch_cpu"]):
                raise CheckpointRNGError("Post-commit PyTorch CPU RNG readback mismatch")
            if cuda_rng_restored_bit_exact and validated_rng["torch_cuda_all"] is not None:
                cur_cuda_states = adapter.get_rng_state_all()
                exp_cuda_states = validated_rng["torch_cuda_all"]
                if len(cur_cuda_states) != len(exp_cuda_states):
                    raise CheckpointRNGError(
                        f"Post-commit CUDA RNG device count mismatch: {len(cur_cuda_states)} vs {len(exp_cuda_states)}"
                    )
                for di, (cs, es) in enumerate(zip(cur_cuda_states, exp_cuda_states)):
                    if not torch.equal(cs.detach().cpu(), es.detach().cpu()):
                        raise CheckpointRNGError(f"Post-commit CUDA RNG readback mismatch on device {di}")

        # Phase 2.5.1-R2.1 Fix A: Rebuild & strictly validate prev_b_snapshots INSIDE the atomic transaction!
        if _inject_prev_b_rebuild_fault is not None:
            raise _inject_prev_b_rebuild_fault
        prev_b_rebuilt, _ = rebuild_and_verify_prev_b_snapshots(model)
        if not isinstance(prev_b_rebuilt, dict):
            raise CheckpointCorruptionError("prev_b_snapshots rebuild did not return a dict")
        expected_b_keys = {n for n in target_params if "lora_B" in n}
        if set(prev_b_rebuilt.keys()) != expected_b_keys:
            raise CheckpointCorruptionError(
                f"prev_b_snapshots key mismatch: got {len(prev_b_rebuilt)}, expected {len(expected_b_keys)}"
            )
        for bn in sorted(expected_b_keys):
            bt = prev_b_rebuilt[bn]
            bp = target_params[bn]
            if not isinstance(bt, torch.Tensor):
                raise CheckpointCorruptionError(f"prev_b_snapshots[{bn}] is not a torch.Tensor")
            if bt.dtype != torch.float32:
                raise CheckpointCorruptionError(
                    f"prev_b_snapshots[{bn}] dtype={bt.dtype}, expected torch.float32"
                )
            if tuple(bt.shape) != tuple(bp.shape):
                raise CheckpointCorruptionError(
                    f"prev_b_snapshots[{bn}] shape={tuple(bt.shape)}, expected {tuple(bp.shape)}"
                )
            if not bool(torch.all(torch.isfinite(bt)).item()):
                raise CheckpointCorruptionError(f"prev_b_snapshots[{bn}] contains non-finite values")
            if not torch.equal(bt.detach().cpu(), bp.detach().cpu()):
                raise CheckpointCorruptionError(
                    f"prev_b_snapshots[{bn}] is not bit-exact with committed lora_B weight"
                )

    except BaseException as commit_exc:
        # Step 12 (Phase 2.5.3-R1 P1): NEVER touch poisoned CUDA context during rollback —
        # abort IMMEDIATELY whether sticky CUDA error occurred at commit OR mid-rollback!
        if classify_cuda_exception(commit_exc) == "FATAL_CUDA_STICKY":
            fat = FatalCheckpointLoadError(
                f"FATAL_CHECKPOINT_LOAD (sticky CUDA error, rollback skipped): {type(commit_exc).__name__}: {commit_exc}",
                details={
                    "status": "FATAL_CHECKPOINT_LOAD",
                    "cuda_context_poisoned": True,
                    "cuda_rollback_skipped": True,
                    "cuda_rollback_aborted_immediately": True,
                    "stage": "commit",
                    "original_error": f"{type(commit_exc).__name__}: {commit_exc}",
                    "rollback_sticky_error": None,
                },
            )
            fat.original_commit_exception = commit_exc
            fat.rollback_sticky_exception = None
            raise fat from commit_exc

        def _raise_rollback_sticky(sticky_exc: BaseException, *, stage: str, adapter_name: Optional[str], attempted: int) -> None:
            if sticky_exc.__context__ is None and sticky_exc is not commit_exc:
                sticky_exc.__context__ = commit_exc
            fat = FatalCheckpointLoadError(
                f"FATAL_CHECKPOINT_LOAD (sticky CUDA error during rollback at {stage}"
                + (f" adapter={adapter_name}" if adapter_name is not None else "")
                + f", remaining CUDA rollback aborted immediately): "
                f"commit={type(commit_exc).__name__}: {commit_exc} | "
                f"rollback_sticky={type(sticky_exc).__name__}: {sticky_exc}",
                details={
                    "status": "FATAL_CHECKPOINT_LOAD",
                    "cuda_context_poisoned": True,
                    "cuda_rollback_aborted_immediately": True,
                    "stage": stage,
                    "failed_at_adapter": adapter_name,
                    "adapters_attempted_before_abort": attempted,
                    "total_adapters": len(target_params),
                    "original_error": f"{type(commit_exc).__name__}: {commit_exc}",
                    "rollback_sticky_error": f"{type(sticky_exc).__name__}: {sticky_exc}",
                    "failed_adapters": list(failed_adapters),
                    "rollback_errors": list(rb_errors),
                },
            )
            fat.original_commit_exception = commit_exc
            fat.rollback_sticky_exception = sticky_exc
            raise fat from sticky_exc

        rb_errors: List[str] = []
        failed_adapters: List[str] = []
        adapters_attempted = 0
        try:
            if _inject_rollback_fault is not None:
                raise _inject_rollback_fault
            with torch.no_grad():
                for rb_idx, (n, p) in enumerate(target_params.items()):
                    adapters_attempted += 1
                    try:
                        if _inject_rollback_adapter_fault is not None and rb_idx == _inject_rollback_adapter_fault[0]:
                            raise _inject_rollback_adapter_fault[1]
                        p.copy_(backup_adapters[n])
                        if not torch.equal(p.detach().cpu(), backup_adapters[n]):
                            failed_adapters.append(n)
                    except FatalCheckpointLoadError:
                        raise
                    except BaseException as ae:
                        failed_adapters.append(n)
                        rb_errors.append(f"adapter[{n}]: {ae!r}")
                        if classify_cuda_exception(ae) == "FATAL_CUDA_STICKY":
                            _raise_rollback_sticky(
                                ae, stage="adapter_rollback_copy", adapter_name=n, attempted=adapters_attempted
                            )
        except FatalCheckpointLoadError:
            raise
        except BaseException as outer_ae:
            rb_errors.append(f"adapter_rollback_fault: {outer_ae!r}")
            if classify_cuda_exception(outer_ae) == "FATAL_CUDA_STICKY":
                _raise_rollback_sticky(
                    outer_ae, stage="adapter_rollback_outer", adapter_name=None, attempted=adapters_attempted
                )

        py_rb_ok = False
        try:
            random.setstate(backup_py_rng)
            py_rb_ok = (random.getstate() == backup_py_rng)
        except BaseException as pe:
            rb_errors.append(f"python_rng: {pe!r}")

        tc_rb_ok = False
        try:
            torch.set_rng_state(backup_torch_rng.clone())
            tc_rb_ok = bool(torch.equal(torch.get_rng_state(), backup_torch_rng))
        except BaseException as te:
            rb_errors.append(f"torch_cpu_rng: {te!r}")

        cu_rb_ok = True
        if backup_cuda_rng is not None:
            try:
                adapter.set_rng_state_all([t.clone() for t in backup_cuda_rng])
                post_cu = adapter.get_rng_state_all()
                cu_rb_ok = (len(post_cu) == len(backup_cuda_rng)) and all(
                    bool(torch.equal(c.detach().cpu(), b.detach().cpu()))
                    for c, b in zip(post_cu, backup_cuda_rng)
                )
                if not cu_rb_ok:
                    rb_errors.append("torch_cuda_rng:readback_mismatch")
            except FatalCheckpointLoadError:
                raise
            except BaseException as ce:
                cu_rb_ok = False
                rb_errors.append(f"torch_cuda_rng: {ce!r}")
                if classify_cuda_exception(ce) == "FATAL_CUDA_STICKY":
                    _raise_rollback_sticky(
                        ce, stage="cuda_rng_rollback", adapter_name=None, attempted=adapters_attempted
                    )

        # Re-verify every adapter tensor only while CUDA context remains healthy
        all_adapters_restored = True
        for n, p in target_params.items():
            try:
                if not torch.equal(p.detach().cpu(), backup_adapters[n]):
                    all_adapters_restored = False
                    if n not in failed_adapters:
                        failed_adapters.append(n)
            except BaseException as re_exc:
                all_adapters_restored = False
                if n not in failed_adapters:
                    failed_adapters.append(n)
                rb_errors.append(f"adapter_readback[{n}]: {re_exc!r}")
                if classify_cuda_exception(re_exc) == "FATAL_CUDA_STICKY":
                    _raise_rollback_sticky(
                        re_exc, stage="adapter_rollback_readback", adapter_name=n, attempted=adapters_attempted
                    )

        if not (all_adapters_restored and py_rb_ok and tc_rb_ok and cu_rb_ok) or rb_errors or failed_adapters:
            raise FatalCheckpointLoadError(
                f"FATAL_CHECKPOINT_LOAD: rollback failed during {type(commit_exc).__name__}: {commit_exc}",
                details={
                    "status": "FATAL_CHECKPOINT_LOAD",
                    "cuda_context_poisoned": False,
                    "original_error": f"{type(commit_exc).__name__}: {commit_exc}",
                    "all_adapters_restored": all_adapters_restored,
                    "failed_adapters": failed_adapters,
                    "python_rng_restored": py_rb_ok,
                    "torch_cpu_rng_restored": tc_rb_ok,
                    "torch_cuda_rng_restored": cu_rb_ok,
                    "rollback_errors": rb_errors,
                },
            ) from commit_exc
        raise

    return {
        "load_status": "LOAD_COMMITTED",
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
        "is_synthetic_model": ckpt_is_synth,
        "model_config": payload["model_config"],
        "canonical_model_config": ckpt_canon_from_raw,
        "base_weight_fingerprint_verified": fp_verified,
        "rng_mode": validated_rng["rng_mode"],
        "rng_restored_bit_exact": rng_restored_bit_exact,
        "cuda_rng_restored_bit_exact": cuda_rng_restored_bit_exact,
        "cuda_device_count": validated_rng["cuda_device_count"],
        "rng_scope_note": rng_scope_note,
        "runtime_env": saved_runtime_env,
        "payload_sha256": actual_sha,
    }
