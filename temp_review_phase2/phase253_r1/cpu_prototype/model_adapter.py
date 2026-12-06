"""
Real random-init PEFT model builders (Qwen2 28-layer & Llama 24-layer, ZERO weight downloads)
and dynamic runtime LoRA A/B parameter discovery + strict structural assertions.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import peft.import_utils as _peft_iu
_peft_iu.is_torchao_available = lambda: False
try:
    import peft.tuners.lora.torchao as _peft_tao
    _peft_tao.is_torchao_available = lambda: False
except Exception:
    pass
from peft import LoraConfig, get_peft_model
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

TARGET_MODULES = ["q_proj", "v_proj", "up_proj", "down_proj"]


class SchemeAPrecisionError(ValueError):
    """Raised fail-closed when a model violates Scheme A (frozen FP16 base + trainable FP32 LoRA A/B)."""


def _is_lora_param_name(name: str) -> bool:
    return (".lora_A." in name) or (".lora_B." in name)


def is_mid_layer(module_name: str, num_layers: int) -> bool:
    """Exact match to train_loop4.py L173-179: int(L*0.30) <= idx <= int(L*0.75)."""
    parts = module_name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            idx = int(parts[i + 1])
            return int(num_layers * 0.30) <= idx <= int(num_layers * 0.75)
    return False


def _expected_proj_dims(cfg: Any, proj_name: str) -> Tuple[int, int]:
    """Derives exact expected (d_out, d_in) directly from live HF model.config (no hardcoding)."""
    h = int(cfg.hidden_size)
    inter = int(cfg.intermediate_size)
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_heads))
    raw_hd = getattr(cfg, "head_dim", None)
    if raw_hd is None:
        assert h % n_heads == 0, f"hidden_size={h} not divisible by num_attention_heads={n_heads}"
        head_dim = h // n_heads
    else:
        head_dim = int(raw_hd)
    assert head_dim > 0, f"Invalid head_dim={head_dim}"
    if proj_name == "q_proj":
        return (n_heads * head_dim, h)
    if proj_name == "v_proj":
        return (n_kv * head_dim, h)
    if proj_name == "up_proj":
        return (inter, h)
    if proj_name == "down_proj":
        return (h, inter)
    raise AssertionError(f"Unrecognized target projection name: {proj_name}")


def discover_and_validate_peft_lora_pairs(
    model: torch.nn.Module,
    expected_rank: int = 16,
    expected_targets: Tuple[str, ...] = tuple(TARGET_MODULES),
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Dynamically discovers LoRA A/B pairs from model.named_parameters() and strictly asserts:
      1. Every trainable parameter is a LoRA A or LoRA B weight.
      2. Every trainable parameter has dtype == torch.float32.
      3. Every module prefix has exactly ONE lora_A and ONE lora_B.
      4. A.shape[0] == B.shape[1] == expected_rank.
      5. (B.shape[0], A.shape[1]) == (d_out, d_in) from live model.config.
      6. Total module count == num_hidden_layers * len(expected_targets).
    """
    cfg = model.config
    num_layers = int(cfg.num_hidden_layers)
    by_prefix: Dict[str, Dict[str, Any]] = {}
    trainable_count = 0

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        trainable_count += 1
        assert p.dtype == torch.float32, f"Trainable param {name} is {p.dtype}, expected torch.float32"
        if ".lora_A." in name:
            pref = name.split(".lora_A.")[0]
            entry = by_prefix.setdefault(pref, {})
            assert "A" not in entry, f"Duplicate lora_A detected for {pref}"
            entry["A"] = p
            entry["A_name"] = name
        elif ".lora_B." in name:
            pref = name.split(".lora_B.")[0]
            entry = by_prefix.setdefault(pref, {})
            assert "B" not in entry, f"Duplicate lora_B detected for {pref}"
            entry["B"] = p
            entry["B_name"] = name
        else:
            raise AssertionError(f"Unexpected non-LoRA trainable parameter: {name}")

    mid_mods: List[Dict[str, Any]] = []
    non_mid_mods: List[Dict[str, Any]] = []
    mid_layer_indices = set()
    all_layer_indices = set()
    total_lora_params = 0
    mid_lora_params = 0

    for pref in sorted(by_prefix.keys()):
        e = by_prefix[pref]
        assert "A" in e and "B" in e, f"Incomplete LoRA pair for {pref}"
        A_p, B_p = e["A"], e["B"]
        proj_leaf = pref.split(".")[-1]
        assert proj_leaf in expected_targets, f"Unrecognized projection module {proj_leaf} in {pref}"
        exp_out, exp_in = _expected_proj_dims(cfg, proj_leaf)
        assert A_p.ndim == 2 and B_p.ndim == 2
        assert A_p.shape[0] == B_p.shape[1] == expected_rank, (
            f"Rank mismatch on {pref}: A={tuple(A_p.shape)}, B={tuple(B_p.shape)}, exp_r={expected_rank}"
        )
        assert (B_p.shape[0], A_p.shape[1]) == (exp_out, exp_in), (
            f"Config shape mismatch on {pref}: got {(B_p.shape[0], A_p.shape[1])}, config says {(exp_out, exp_in)}"
        )
        parts = pref.split(".")
        l_idx = int(parts[parts.index("layers") + 1])
        all_layer_indices.add(l_idx)
        rec = {
            "id": pref,
            "layer_idx": l_idx,
            "proj": proj_leaf,
            "A": A_p,
            "B": B_p,
            "A_name": e["A_name"],
            "B_name": e["B_name"],
            "d_out": exp_out,
            "d_in": exp_in,
            "rank": expected_rank,
        }
        p_cnt = int(A_p.numel() + B_p.numel())
        total_lora_params += p_cnt
        if is_mid_layer(pref, num_layers):
            mid_mods.append(rec)
            mid_layer_indices.add(l_idx)
            mid_lora_params += p_cnt
        else:
            non_mid_mods.append(rec)

    expected_total_mods = num_layers * len(expected_targets)
    assert len(by_prefix) == expected_total_mods, f"Expected {expected_total_mods} modules, got {len(by_prefix)}"
    assert trainable_count == 2 * expected_total_mods
    assert all_layer_indices == set(range(num_layers))

    mid_lo, mid_hi = int(num_layers * 0.30), int(num_layers * 0.75)
    assert mid_layer_indices == set(range(mid_lo, mid_hi + 1)), (
        f"Mid-layer indices mismatch: got {sorted(mid_layer_indices)}, expected {mid_lo}..{mid_hi}"
    )

    report = {
        "model_type": str(cfg.model_type),
        "num_layers": num_layers,
        "hidden_size": int(cfg.hidden_size),
        "intermediate_size": int(cfg.intermediate_size),
        "num_attention_heads": int(cfg.num_attention_heads),
        "num_key_value_heads": int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)),
        "lora_r": expected_rank,
        "total_lora_modules": len(by_prefix),
        "mid_layer_range": f"{mid_lo}..{mid_hi}",
        "mid_layer_count": len(mid_layer_indices),
        "mid_lora_modules": len(mid_mods),
        "non_mid_lora_modules": len(non_mid_mods),
        "total_trainable_tensors": trainable_count,
        "total_lora_params": total_lora_params,
        "mid_lora_params": mid_lora_params,
        "all_fp32": True,
        "all_shapes_match_config": True,
    }
    return mid_mods, non_mid_mods, report


def _wrap_peft_fp32(
    base_model: torch.nn.Module,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    *,
    enforce_scheme_a_fp16_base: bool = False,
    device: Optional[torch.device] = None,
):
    base_model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=list(TARGET_MODULES),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    if enforce_scheme_a_fp16_base:
        model, _ = prepare_model_for_scheme_a(
            model,
            device=device,
            expected_rank=lora_r,
            expected_targets=tuple(TARGET_MODULES),
        )
        return model
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    if device is not None:
        model = model.to(device=torch.device(device))
    return model


def build_tiny_qwen2_peft(
    seed: int = 42,
    num_layers: int = 28,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    vocab_size: int = 128,
    max_position_embeddings: int = 64,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    enforce_scheme_a_fp16_base: bool = False,
    device: Optional[torch.device] = None,
):
    """Random-init Qwen2ForCausalLM + real PEFT LoRA (28 layers -> 112 mods, mid 8..21 = 56)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        max_position_embeddings=max_position_embeddings,
    )
    base = Qwen2ForCausalLM(cfg)
    model = _wrap_peft_fp32(
        base, lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        enforce_scheme_a_fp16_base=enforce_scheme_a_fp16_base, device=device,
    )
    mid, non_mid, rep = discover_and_validate_peft_lora_pairs(model, expected_rank=lora_r)
    all_tr = [p for p in model.parameters() if p.requires_grad]
    return model, mid, non_mid, all_tr, rep


def build_tiny_llama_peft(
    seed: int = 42,
    num_layers: int = 24,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 4,
    vocab_size: int = 128,
    max_position_embeddings: int = 64,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    enforce_scheme_a_fp16_base: bool = False,
    device: Optional[torch.device] = None,
):
    """Random-init LlamaForCausalLM (SmolLM2 arch) + real PEFT LoRA (24 layers -> 96 mods, mid 7..18 = 48)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        max_position_embeddings=max_position_embeddings,
    )
    base = LlamaForCausalLM(cfg)
    model = _wrap_peft_fp32(
        base, lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        enforce_scheme_a_fp16_base=enforce_scheme_a_fp16_base, device=device,
    )
    mid, non_mid, rep = discover_and_validate_peft_lora_pairs(model, expected_rank=lora_r)
    all_tr = [p for p in model.parameters() if p.requires_grad]
    return model, mid, non_mid, all_tr, rep


def get_model_device(model: torch.nn.Module) -> torch.device:
    """Returns canonical device of model parameters (or buffers if parameterless)."""
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    raise ValueError("Cannot infer device from a model with zero parameters and zero buffers.")


_VER_RE = re.compile(r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?")


def parse_version_tuple(version_str: str) -> Tuple[int, int, int]:
    """Parses leading numeric major.minor.patch from a PEP 440 / torch version string."""
    if not isinstance(version_str, str):
        raise ValueError(f"Version must be str, got {type(version_str).__name__}")
    m = _VER_RE.match(version_str.strip())
    if not m:
        raise ValueError(f"Unparseable version string: {version_str!r}")
    return (
        int(m.group(1)),
        int(m.group(2)) if m.group(2) is not None else 0,
        int(m.group(3)) if m.group(3) is not None else 0,
    )


def get_runtime_env_versions() -> Dict[str, str]:
    """Captures active runtime library versions for checkpoint cross-major compatibility checks."""
    import peft as _peft
    import scipy as _scipy
    import transformers as _transformers

    return {
        "torch": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda) if torch.version.cuda is not None else "none",
        "transformers": str(_transformers.__version__),
        "peft": str(_peft.__version__),
        "numpy": str(np.__version__),
        "scipy": str(_scipy.__version__),
    }


def check_runtime_env_compatibility(
    saved_env: Optional[Dict[str, Any]],
    live_env: Optional[Dict[str, Any]] = None,
    *,
    strict_major_libs: Tuple[str, ...] = ("transformers", "torch", "peft"),
) -> Tuple[bool, List[str]]:
    """
    Compares saved vs live major versions for critical libraries.
    Returns (compatible, list_of_mismatch_messages).
    Prevents silent cross-major loading (e.g., transformers 4.x vs 5.x rope_theta/layer_types drift).
    """
    if saved_env is None:
        return True, []
    if not isinstance(saved_env, dict):
        return False, [f"saved runtime_env must be a dict, got {type(saved_env).__name__}"]
    live = live_env if live_env is not None else get_runtime_env_versions()
    diffs: List[str] = []
    for lib in strict_major_libs:
        sv = saved_env.get(lib)
        lv = live.get(lib)
        if sv is None or lv is None:
            diffs.append(f"{lib}: missing version metadata (saved={sv!r}, live={lv!r})")
            continue
        try:
            s_maj = parse_version_tuple(str(sv))[0]
            l_maj = parse_version_tuple(str(lv))[0]
        except ValueError as exc:
            diffs.append(f"{lib}: unparseable version ({exc})")
            continue
        if s_maj != l_maj:
            diffs.append(
                f"{lib}: major version mismatch (saved={sv!r} [v{s_maj}.x] vs live={lv!r} [v{l_maj}.x])"
            )
    return (len(diffs) == 0), diffs


def summarize_model_dtypes(model: torch.nn.Module) -> Dict[str, Any]:
    """
    Phase 2.5.3-R1 P0: Returns exact named_parameters() dtype, device, and byte breakdown
    separated by frozen base vs LoRA A/B vs unexpected trainable parameters.
    Required pre-flight telemetry before assuming `01_base_model_fp16` in T4 VRAM budget.
    """
    mib = 1024.0 ** 2
    base_dtypes: Dict[str, int] = {}
    lora_dtypes: Dict[str, int] = {}
    devices: Dict[str, int] = {}
    base_tensors = lora_tensors = unexpected_trainable = 0
    base_numel = lora_numel = 0
    base_bytes = lora_bytes = 0

    for name, p in model.named_parameters():
        dt = str(p.dtype)
        dv = str(p.device)
        devices[dv] = devices.get(dv, 0) + 1
        n_el = int(p.numel())
        n_by = int(n_el * p.element_size())
        if _is_lora_param_name(name):
            lora_tensors += 1
            lora_numel += n_el
            lora_bytes += n_by
            lora_dtypes[dt] = lora_dtypes.get(dt, 0) + 1
        else:
            base_tensors += 1
            base_numel += n_el
            base_bytes += n_by
            base_dtypes[dt] = base_dtypes.get(dt, 0) + 1
            if p.requires_grad:
                unexpected_trainable += 1

    fp16_base_expected_bytes = base_numel * 2
    fp32_base_extra_bytes = base_numel * 2
    return {
        "total_tensors": base_tensors + lora_tensors,
        "total_numel": base_numel + lora_numel,
        "base_tensors": base_tensors,
        "base_numel": base_numel,
        "base_bytes": base_bytes,
        "base_mib": round(base_bytes / mib, 4),
        "base_fp16_budget_mib": round(fp16_base_expected_bytes / mib, 4),
        "extra_mib_if_base_fp32_vs_fp16": round(fp32_base_extra_bytes / mib, 4),
        "base_excess_over_fp16_mib": round((base_bytes - fp16_base_expected_bytes) / mib, 4),
        "base_dtypes": base_dtypes,
        "lora_tensors": lora_tensors,
        "lora_numel": lora_numel,
        "lora_bytes": lora_bytes,
        "lora_mib": round(lora_bytes / mib, 4),
        "lora_dtypes": lora_dtypes,
        "unexpected_trainable_non_lora": unexpected_trainable,
        "devices": devices,
    }


def validate_scheme_a_model(
    model: torch.nn.Module,
    expected_device: Optional[Any] = None,
    *,
    require_fp16_base: bool = True,
    expected_rank: Optional[int] = None,
    expected_targets: Optional[Tuple[str, ...]] = tuple(TARGET_MODULES),
) -> Dict[str, Any]:
    """
    Phase 2.5.3-R1 P0 strict Scheme A precision & device invariant validator:
      1. All parameters reside on a single device (matching expected_device if provided).
      2. Every frozen base parameter has requires_grad=False (no accidentally unfrozen base params).
      3. Every frozen base parameter has dtype==torch.float16 when require_fp16_base=True
         (unconditionally required whenever model/expected_device is CUDA!).
         Rejects ANY torch.float64 or torch.bfloat16 base parameter unconditionally.
      4. Every LoRA A/B parameter has requires_grad=True and dtype==torch.float32.
      5. Complete 1-to-1 LoRA A/B naming and pairing (no orphan or duplicate A/B, consistent rank,
         and live config shape verification when model.config defines num_hidden_layers).
      6. Zero unexpected trainable non-LoRA parameters.
    """
    params = list(model.named_parameters())
    if not params:
        raise SchemeAPrecisionError("Model has zero parameters; cannot validate Scheme A invariants.")

    exp_dev = torch.device(expected_device) if expected_device is not None else None
    seen_devices = {p.device for _, p in params}
    if len(seen_devices) != 1:
        dev_list = sorted(str(d) for d in seen_devices)
        raise SchemeAPrecisionError(
            f"Mixed parameter devices detected: {dev_list}. All parameters must reside on one device."
        )
    actual_dev = next(iter(seen_devices))
    if exp_dev is not None and actual_dev != exp_dev:
        raise SchemeAPrecisionError(
            f"Model device mismatch: actual={actual_dev}, expected={exp_dev}."
        )

    # Hard rule: CUDA execution MUST ALWAYS enforce frozen FP16 base (autocast does NOT change stored dtype!)
    if (actual_dev.type == "cuda" or (exp_dev is not None and exp_dev.type == "cuda")) and not require_fp16_base:
        raise SchemeAPrecisionError(
            "require_fp16_base=False is FORBIDDEN on CUDA devices under Scheme A; "
            "frozen base weights MUST be stored in torch.float16 to satisfy the T4 VRAM budget."
        )

    violations: List[str] = []
    by_prefix: Dict[str, Dict[str, Any]] = {}

    for name, p in params:
        if _is_lora_param_name(name):
            if not p.requires_grad:
                violations.append(f"frozen_lora:{name}")
            if p.dtype != torch.float32:
                violations.append(f"lora_wrong_dtype:{name}={p.dtype}(expected float32)")
            if ".lora_A." in name:
                pref = name.split(".lora_A.")[0]
                ent = by_prefix.setdefault(pref, {})
                if "A" in ent:
                    violations.append(f"duplicate_lora_A:{pref}")
                ent["A"] = p
            elif ".lora_B." in name:
                pref = name.split(".lora_B.")[0]
                ent = by_prefix.setdefault(pref, {})
                if "B" in ent:
                    violations.append(f"duplicate_lora_B:{pref}")
                ent["B"] = p
        else:
            if p.requires_grad:
                violations.append(f"unfrozen_base:{name}")
            if p.dtype in (torch.float64, torch.bfloat16):
                violations.append(f"forbidden_base_dtype:{name}={p.dtype}")
            elif require_fp16_base:
                if p.dtype != torch.float16:
                    violations.append(f"base_not_fp16:{name}={p.dtype}(expected float16)")
            else:
                if p.dtype not in (torch.float16, torch.float32):
                    violations.append(f"base_unsupported_cpu_dtype:{name}={p.dtype}")

    if not by_prefix:
        violations.append("no_lora_parameters_found")

    cfg = getattr(model, "config", None)
    has_cfg_dims = (
        cfg is not None
        and hasattr(cfg, "num_hidden_layers")
        and hasattr(cfg, "hidden_size")
        and hasattr(cfg, "intermediate_size")
        and hasattr(cfg, "num_attention_heads")
    )

    for pref, ent in sorted(by_prefix.items()):
        if "A" not in ent or "B" not in ent:
            violations.append(f"incomplete_lora_pair:{pref}(keys={sorted(ent.keys())})")
            continue
        A, B = ent["A"], ent["B"]
        if A.ndim != 2 or B.ndim != 2 or A.shape[0] != B.shape[1]:
            violations.append(f"lora_rank_mismatch:{pref}(A={tuple(A.shape)},B={tuple(B.shape)})")
        elif expected_rank is not None and int(A.shape[0]) != int(expected_rank):
            violations.append(f"lora_unexpected_rank:{pref}(got {A.shape[0]},expected {expected_rank})")
        proj_name = pref.split(".")[-1]
        if expected_targets is not None and proj_name not in expected_targets:
            violations.append(f"unexpected_lora_target:{pref}(proj={proj_name})")
        elif has_cfg_dims and expected_targets is not None and proj_name in TARGET_MODULES:
            exp_out, exp_in = _expected_proj_dims(cfg, proj_name)
            if (int(B.shape[0]), int(A.shape[1])) != (exp_out, exp_in):
                violations.append(
                    f"lora_proj_shape_mismatch:{pref}(got {(B.shape[0], A.shape[1])},expected {(exp_out, exp_in)})"
                )

    if has_cfg_dims and expected_targets is not None:
        exp_total = int(cfg.num_hidden_layers) * len(expected_targets)
        if len(by_prefix) != exp_total:
            violations.append(f"lora_module_count_mismatch:got={len(by_prefix)},expected={exp_total}")

    if violations:
        preview = "; ".join(violations[:12])
        more = f" (+{len(violations) - 12} more)" if len(violations) > 12 else ""
        raise SchemeAPrecisionError(
            f"Scheme A model validation FAILED ({len(violations)} violation(s)): {preview}{more}"
        )

    summary = summarize_model_dtypes(model)
    summary.update({
        "valid": True,
        "device": str(actual_dev),
        "lora_pairs": len(by_prefix),
        "require_fp16_base": bool(require_fp16_base),
        "fp16_base_verified": bool(
            summary["base_tensors"] > 0 and set(summary["base_dtypes"].keys()) == {"torch.float16"}
        ),
        "lora_fp32_verified": bool(
            summary["lora_tensors"] > 0 and set(summary["lora_dtypes"].keys()) == {"torch.float32"}
        ),
        "fp16_budget_assumption_satisfied": bool(
            summary["base_tensors"] > 0 and set(summary["base_dtypes"].keys()) == {"torch.float16"}
        ),
    })
    return summary


def prepare_model_for_scheme_a(
    model: torch.nn.Module,
    device: Optional[Any] = None,
    *,
    expected_rank: Optional[int] = None,
    expected_targets: Optional[Tuple[str, ...]] = tuple(TARGET_MODULES),
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """
    Phase 2.5.3-R1 P0 deterministic 7-step Scheme A preparation (NEVER calls whole-model .half()!):
      1. Inspect original parameters & LoRA identifiers (reject empty/no-LoRA/unexpected trainable).
      2. Cast frozen base parameters to torch.float16 (preserving requires_grad=False).
      3. Cast LoRA A/B parameters to torch.float32 (preserving requires_grad=True).
      4. Migrate parameters and buffers to target device (preserving each tensor's exact dtype).
      5. Re-scan ALL named_parameters() and confirm tensor count & total numel unchanged.
      6. Validate device, dtype, requires_grad, LoRA pairing & counts via validate_scheme_a_model().
      7. Fail-closed with SchemeAPrecisionError if any invariant does not hold.
    """
    # Step 1: Inspect original parameters & LoRA identifiers
    orig_params = list(model.named_parameters())
    if not orig_params:
        raise SchemeAPrecisionError("Cannot prepare an empty model for Scheme A.")
    orig_tensor_count = len(orig_params)
    orig_total_numel = sum(int(p.numel()) for _, p in orig_params)
    lora_names: List[str] = []
    base_names: List[str] = []
    for name, p in orig_params:
        if _is_lora_param_name(name):
            if not p.requires_grad:
                raise SchemeAPrecisionError(f"LoRA parameter is unexpectedly frozen before preparation: {name}")
            lora_names.append(name)
        else:
            if p.requires_grad:
                raise SchemeAPrecisionError(f"Unexpected trainable non-LoRA base parameter: {name}")
            base_names.append(name)
    if not lora_names:
        raise SchemeAPrecisionError("No LoRA A/B parameters found; inject PEFT LoRA before prepare_model_for_scheme_a.")
    if not base_names:
        raise SchemeAPrecisionError("No frozen base parameters found; cannot prepare Scheme A model.")

    target_dev = torch.device(device) if device is not None else orig_params[0][1].device

    with torch.no_grad():
        # Step 2: Convert frozen base parameters ONLY to torch.float16
        for name, p in orig_params:
            if not _is_lora_param_name(name):
                if p.dtype != torch.float16:
                    p.data = p.data.to(dtype=torch.float16)
                p.requires_grad_(False)

        # Step 3: Convert LoRA A/B parameters ONLY to torch.float32
        for name, p in orig_params:
            if _is_lora_param_name(name):
                if p.dtype != torch.float32:
                    p.data = p.data.to(dtype=torch.float32)
                p.requires_grad_(True)

        # Step 4: Migrate parameters & buffers to target device WITHOUT altering dtypes!
        # Passing only device= (never dtype=) preserves FP16 base + FP32 LoRA & supports cpu/cuda/meta cleanly.
        if any(p.device != target_dev for _, p in orig_params) or any(b.device != target_dev for _, b in model.named_buffers()):
            model = model.to(device=target_dev)

    # Step 5: Re-scan ALL named_parameters() and confirm exact count & total numel preserved
    post_params = list(model.named_parameters())
    post_tensor_count = len(post_params)
    post_total_numel = sum(int(p.numel()) for _, p in post_params)
    if post_tensor_count != orig_tensor_count or post_total_numel != orig_total_numel:
        raise SchemeAPrecisionError(
            f"Parameter count drifted during Scheme A preparation: "
            f"tensors {orig_tensor_count}->{post_tensor_count}, numel {orig_total_numel}->{post_total_numel}"
        )

    # Step 6 & 7: Strict post-migration validation (fail-closed)
    summary = validate_scheme_a_model(
        model,
        expected_device=target_dev,
        require_fp16_base=True,
        expected_rank=expected_rank,
        expected_targets=expected_targets,
    )
    return model, summary
