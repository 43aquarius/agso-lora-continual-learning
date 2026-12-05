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


def _wrap_peft_fp32(base_model: torch.nn.Module, lora_r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05):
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
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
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
    model = _wrap_peft_fp32(base, lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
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
    model = _wrap_peft_fp32(base, lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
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
