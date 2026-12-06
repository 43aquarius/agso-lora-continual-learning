#!/usr/bin/env python3
"""
Phase 2.5.2 — Reproducible CPU-only T4 VRAM, CPU RAM & PCIe Traffic Calculator.
Zero GPU access, zero weight downloads. Grounded strictly in:
  - kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py (locked hyperparameters)
  - temp_review_phase2/phase251_r2_1/cpu_prototype/*.py (actual tensor placement & dtypes)
  - Official public HuggingFace config.json metadata (citations embedded)
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

MIB = 1024.0 ** 2
T4_USABLE_MIB = 15360.0   # NVIDIA Tesla T4 physical GDDR6 = 15 GiB = 15,360 MiB (marketed as "16GB")
T4_NOMINAL_MIB = 16384.0  # 16 GiB nominal reference

MODELS: List[Dict[str, Any]] = [
    {
        "key": "qwen25_15b",
        "name": "Qwen/Qwen2.5-1.5B-Instruct",
        "arch": "Qwen2ForCausalLM",
        "source_url": "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json",
        "evidence_grade": "PUBLIC_HF_CONFIG_METADATA (weights NOT downloaded; verify against live commit SHA at Pilot)",
        "num_hidden_layers": 28,
        "mid_layer_range": "8..21",
        "mid_layer_count": 14,
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_attention_heads": 12,
        "num_key_value_heads": 2,
        "vocab_size": 151936,
        "tie_word_embeddings": True,
        "has_qkv_bias": True,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "hidden_act": "silu",
        "attention_dropout": 0.0,
        "max_position_embeddings": 32768,
        "sliding_window": 32768,
        "max_window_layers": 21,
        "use_sliding_window": False,
        "published_torch_dtype": "bfloat16",
        "published_transformers_version": "4.43.1",
        "solver_single_mod_fp64_ws_mib": 12.03125,
    },
    {
        "key": "smollm2_17b",
        "name": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "arch": "LlamaForCausalLM",
        "source_url": "https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/blob/main/config.json",
        "evidence_grade": "PUBLIC_HF_CONFIG_METADATA (weights NOT downloaded; verify against live commit SHA at Pilot)",
        "num_hidden_layers": 24,
        "mid_layer_range": "7..18",
        "mid_layer_count": 12,
        "hidden_size": 2048,
        "intermediate_size": 8192,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "vocab_size": 49152,
        "tie_word_embeddings": True,
        "has_qkv_bias": False,
        "rms_norm_eps": 1e-5,
        "rope_theta": 130000.0,
        "hidden_act": "silu",
        "attention_dropout": 0.0,
        "max_position_embeddings": 8192,
        "sliding_window": None,
        "max_window_layers": None,
        "use_sliding_window": False,
        "published_torch_dtype": "bfloat16",
        "published_transformers_version": "4.x (see HF main)",
        "solver_single_mod_fp64_ws_mib": 11.0,
    },
]


def compute_budget(spec: Dict[str, Any], *, B: int = 4, S: int = 384, r: int = 16, grad_accum: int = 4) -> Dict[str, Any]:
    L = spec["num_hidden_layers"]
    L_mid = spec["mid_layer_count"]
    h = spec["hidden_size"]
    inter = spec["intermediate_size"]
    nh = spec["num_attention_heads"]
    nkv = spec["num_key_value_heads"]
    hd = h // nh
    dkv = nkv * hd
    V = spec["vocab_size"]
    tied = spec["tie_word_embeddings"]
    has_qkv_bias = spec["has_qkv_bias"]

    # Base model exact parameter count
    emb = V * h
    lm_head = 0 if tied else V * h
    per_layer_attn = h * h + h * dkv + h * dkv + h * h + ((h + 2 * dkv) if has_qkv_bias else 0)
    per_layer_mlp = 3 * h * inter  # SwiGLU: gate, up, down
    per_layer_norm = 2 * h
    final_norm = h
    base_params = emb + lm_head + L * (per_layer_attn + per_layer_mlp + per_layer_norm) + final_norm

    # LoRA A/B exact params (target_modules = q_proj, v_proj, up_proj, down_proj)
    lora_a_pl = r * (h + h + h + inter)
    lora_b_pl = r * (h + dkv + inter + h)
    lora_pl = lora_a_pl + lora_b_pl
    lora_all = L * lora_pl
    lora_mid = L_mid * lora_pl
    lora_all_b = L * lora_b_pl
    lora_mid_a = L_mid * lora_a_pl
    din_sum_mid = L_mid * (h + h + h + inter)

    # 1-6. Static GPU VRAM (Scheme A: FP16 frozen base, FP32 trainable LoRA)
    base_fp16 = base_params * 2 / MIB
    lora_fp32 = lora_all * 4 / MIB
    lora_grad_fp32 = lora_all * 4 / MIB
    adamw_m_fp32 = lora_all * 4 / MIB
    adamw_v_fp32 = lora_all * 4 / MIB
    fp32_master_extra = 0.0  # Scheme A keeps LoRA natively in FP32; if FP16 LoRA+master were used, +lora_all*2/MIB
    static_gpu = base_fp16 + lora_fp32 + lora_grad_fp32 + adamw_m_fp32 + adamw_v_fp32

    # 7-8. Activations & Attention intermediates (FP16 autocast)
    # Phase 2.5.3 CORRECTION: comment terms sum to 1+1+1+1+2 = 6*h (Phase 2.5.2 code mistakenly used 5*h!):
    #   attn_in(1*h) + q(1*h) + k,v(2*dkv) + attn_out(1*h) + mlp_in(1*h)
    #   + gate,up,silu(3*inter) + 2*norm(2*h) + 4*LoRA_r
    #   = 6*h + 2*dkv + 3*inter + 4*r
    act_pl_old_5h_mib = (2 * B * S * (5 * h + 2 * dkv + 3 * inter + 4 * r)) / MIB
    act_pl_mib = (2 * B * S * (6 * h + 2 * dkv + 3 * inter + 4 * r)) / MIB
    act_no_gc_old_5h = L * act_pl_old_5h_mib
    act_no_gc_sdpa = L * act_pl_mib
    act_with_gc_old_5h = act_pl_old_5h_mib + L * (B * S * h * 2) / MIB
    act_with_gc = act_pl_mib + L * (B * S * h * 2) / MIB
    act_delta_no_gc_mib = act_no_gc_sdpa - act_no_gc_old_5h
    act_delta_with_gc_mib = act_with_gc - act_with_gc_old_5h
    # Attention score matrix SxS (only materialized if eager/math SDPA fallback occurs; T4 sm_75 has no FlashAttn-2)
    attn_mat_fp16 = (L * B * nh * S * S * 2) / MIB
    attn_mat_fp32 = (L * B * nh * S * S * 4) / MIB

    # Output logits & cross-entropy upcast to FP32
    logits_fp16 = (B * S * V * 2) / MIB
    logits_fp32 = (B * S * V * 4) / MIB

    # 9-12. CPU-resident M5/AGSO/Checkpoint structures (actual R2.1 placement = CPU RAM!)
    anc_3t_fp64 = (lora_mid * 2 * 3 * 8) / MIB
    anc_5t_fp64 = (lora_mid * 2 * 5 * 8) / MIB
    step_snap_all_fp32 = (lora_all * 3 * 4) / MIB
    task_start_fp32 = (lora_mid * 4) / MIB
    sb_k48_fp32 = (din_sum_mid * 48 * 4) / MIB
    sb_k64_fp32 = (din_sum_mid * 64 * 4) / MIB
    prev_b_fp32 = (lora_all_b * 4) / MIB
    ckpt_payload_k48 = lora_fp32 + anc_3t_fp64 + sb_k48_fp32
    ckpt_payload_k64 = lora_fp32 + anc_3t_fp64 + sb_k64_fp32

    # 13-14. GPU transients & rollback peak
    largest_mod_fp32 = (r * (inter + h) * 4) / MIB
    # Note _clone_to_device double-allocation bug in tx_manager.py:181 (.to(device).clone())
    rb_single_mod_gpu = largest_mod_fp32 * 2 * 3
    # Whole-step rollback replaces opt.state[p] entries (m+v) before old tensor GC + 2x single-mod clone buffer
    rb_whole_step_gpu = (lora_all * 2 * 4) / MIB + largest_mod_fp32 * 2 * 2
    b_reg_saved_gpu = prev_b_fp32
    subspace_svd_gpu = (inter * (64 + r) * 4 * 4) / MIB
    # Note base_weight_fingerprint single largest frozen tensor (embed_tokens FP16) moved transiently to CPU
    embed_fp16_mib = (V * h * 2) / MIB

    # Eval GSM8K peak (B_eval=16, S_prompt=384, S_gen=160 -> S_tot=544, no_grad)
    eval_logits_fp16 = (16 * 384 * V * 2) / MIB
    eval_kv_cache_fp16 = (16 * 544 * L * 2 * dkv * 2) / MIB

    # Totals (GPU VRAM)
    theo_min_gc = static_gpu + act_with_gc + logits_fp16 + logits_fp32
    code_est_no_gc_sdpa = static_gpu + act_no_gc_sdpa + logits_fp16 + logits_fp32 + b_reg_saved_gpu + 1024.0
    code_est_with_gc = static_gpu + act_with_gc + logits_fp16 + logits_fp32 + b_reg_saved_gpu + 1024.0
    cons_upper_no_gc = (
        static_gpu + act_no_gc_sdpa + attn_mat_fp16 + attn_mat_fp32
        + logits_fp16 + 2 * logits_fp32 + b_reg_saved_gpu + rb_whole_step_gpu + 2048.0
    )
    cons_upper_with_gc = (
        static_gpu + act_with_gc + logits_fp16 + 2 * logits_fp32
        + b_reg_saved_gpu + rb_whole_step_gpu + 1536.0
    )
    # Explicit activation uncertainty bounds (+25% and +40%) folded directly into conservative upper bounds!
    cons_upper_no_gc_act_p25 = cons_upper_no_gc + 0.25 * act_no_gc_sdpa
    cons_upper_no_gc_act_p40 = cons_upper_no_gc + 0.40 * act_no_gc_sdpa
    cons_upper_with_gc_act_p25 = cons_upper_with_gc + 0.25 * act_with_gc
    cons_upper_with_gc_act_p40 = cons_upper_with_gc + 0.40 * act_with_gc
    # Phase 2.5.3 BLK-05.1/5.4: in-place rollback saves double clone; optional GPU cache adds prev_b + subspace_k48
    gpu_runtime_cache_k48_mib = prev_b_fp32 + sb_k48_fp32
    rb_whole_step_inplace_p253_gpu = 0.0  # existing opt.state tensors restored via dst.copy_(src) in-place!

    # PCIe traffic per constrained optimizer step (Task >= 1)
    d2h_snapshot = step_snap_all_fp32
    d2h_m5_input = task_start_fp32
    h2d_m5_writeback_max = (lora_mid_a * 4) / MIB
    d2h_m5_readback = task_start_fp32
    h2d_breg_window = grad_accum * prev_b_fp32
    h2d_agso_k48 = sb_k48_fp32
    s1_step_mib = d2h_snapshot + d2h_m5_input + h2d_m5_writeback_max + d2h_m5_readback + h2d_breg_window + h2d_agso_k48
    s3c_extra_mib = (lora_mid * 4 * 2) / MIB  # m(D2H) + m(H2D)
    s3f_extra_mib = (lora_mid * 4 * 3) / MIB  # m(D2H) + v(D2H) + m(H2D)

    return {
        "model": spec["name"],
        "arch": spec["arch"],
        "source_url": spec["source_url"],
        "evidence_grade": spec["evidence_grade"],
        "dims": {
            "L": L, "L_mid": L_mid, "mid_range": spec["mid_layer_range"],
            "h": h, "inter": inter, "nh": nh, "nkv": nkv, "head_dim": hd, "dkv": dkv,
            "V": V, "tied_emb": tied, "qkv_bias": has_qkv_bias,
            "r": r, "B": B, "S": S, "grad_accum": grad_accum,
        },
        "param_counts": {
            "base_params": base_params,
            "base_params_B": round(base_params / 1e9, 4),
            "lora_all_params": lora_all,
            "lora_mid_params": lora_mid,
            "lora_all_b_params": lora_all_b,
            "lora_mid_a_params": lora_mid_a,
            "total_lora_modules": L * 4,
            "mid_lora_modules": L_mid * 4,
        },
        "gpu_vram_mib": {
            "01_base_model_fp16": round(base_fp16, 4),
            "02_lora_ab_fp32": round(lora_fp32, 4),
            "03_lora_grad_fp32": round(lora_grad_fp32, 4),
            "04_adamw_m_fp32": round(adamw_m_fp32, 4),
            "05_adamw_v_fp32": round(adamw_v_fp32, 4),
            "06_fp32_master_extra_scheme_a": fp32_master_extra,
            "static_subtotal": round(static_gpu, 4),
            "07_act_no_gc_mem_eff_sdpa": round(act_no_gc_sdpa, 4),
            "07b_act_with_grad_ckpt": round(act_with_gc, 4),
            "08a_attn_scores_fp16_if_math_sdpa": round(attn_mat_fp16, 4),
            "08b_attn_scores_fp32_if_math_sdpa": round(attn_mat_fp32, 4),
            "08c_logits_fp16": round(logits_fp16, 4),
            "08d_logits_fp32_ce_loss": round(logits_fp32, 4),
            "09_anchor_bank_gpu_resident": 0.0,
            "10_subspace_bank_gpu_svd_transient": round(subspace_svd_gpu, 4),
            "11_task_start_snapshot_gpu_resident": 0.0,
            "12_checkpoint_tmp_gpu_resident": 0.0,
            "12b_b_reg_autograd_saved_gpu": round(b_reg_saved_gpu, 4),
            "13_cuda_ctx_allocator_est_low": 1024.0,
            "13b_cuda_ctx_allocator_frag_upper": 2048.0,
            "14a_rollback_single_mod_tmp_gpu": round(rb_single_mod_gpu, 4),
            "14b_rollback_whole_step_opt_replace_gpu": round(rb_whole_step_gpu, 4),
            "eval_gsm8k_b16_prefill_logits_fp16": round(eval_logits_fp16, 4),
            "eval_gsm8k_b16_kv_cache_fp16": round(eval_kv_cache_fp16, 4),
            "total_theoretical_min_gc_no_ctx": round(theo_min_gc, 2),
            "total_code_est_no_gc_sdpa": round(code_est_no_gc_sdpa, 2),
            "total_code_est_with_gc": round(code_est_with_gc, 2),
            "total_conservative_upper_no_gc": round(cons_upper_no_gc, 2),
            "total_conservative_upper_with_gc": round(cons_upper_with_gc, 2),
            "margin_vs_t4_15360_code_est_no_gc": round(T4_USABLE_MIB - code_est_no_gc_sdpa, 2),
            "margin_vs_t4_15360_cons_upper_no_gc": round(T4_USABLE_MIB - cons_upper_no_gc, 2),
            "margin_vs_t4_15360_cons_upper_with_gc": round(T4_USABLE_MIB - cons_upper_with_gc, 2),
            "phase252_old_5h_act_no_gc": round(act_no_gc_old_5h, 4),
            "phase253_delta_6h_minus_5h_act_no_gc": round(act_delta_no_gc_mib, 4),
            "phase252_old_5h_act_with_gc": round(act_with_gc_old_5h, 4),
            "phase253_delta_6h_minus_5h_act_with_gc": round(act_delta_with_gc_mib, 4),
            "total_conservative_upper_no_gc_act_plus25pct": round(cons_upper_no_gc_act_p25, 2),
            "margin_vs_t4_15360_cons_upper_no_gc_act_plus25pct": round(T4_USABLE_MIB - cons_upper_no_gc_act_p25, 2),
            "total_conservative_upper_no_gc_act_plus40pct": round(cons_upper_no_gc_act_p40, 2),
            "margin_vs_t4_15360_cons_upper_no_gc_act_plus40pct": round(T4_USABLE_MIB - cons_upper_no_gc_act_p40, 2),
            "total_conservative_upper_with_gc_act_plus25pct": round(cons_upper_with_gc_act_p25, 2),
            "margin_vs_t4_15360_cons_upper_with_gc_act_plus25pct": round(T4_USABLE_MIB - cons_upper_with_gc_act_p25, 2),
            "total_conservative_upper_with_gc_act_plus40pct": round(cons_upper_with_gc_act_p40, 2),
            "margin_vs_t4_15360_cons_upper_with_gc_act_plus40pct": round(T4_USABLE_MIB - cons_upper_with_gc_act_p40, 2),
            "phase253_optional_gpu_cache_prevb_plus_sb_k48": round(gpu_runtime_cache_k48_mib, 4),
            "phase253_rollback_inplace_extra_gpu": rb_whole_step_inplace_p253_gpu,
        },
        "cpu_ram_mib": {
            "anchors_3tasks_2r_fp64": round(anc_3t_fp64, 5),
            "anchors_5tasks_2r_fp64": round(anc_5t_fp64, 5),
            "step_snap_all_mods_fp32": round(step_snap_all_fp32, 5),
            "task_start_mid_fp32": round(task_start_fp32, 5),
            "subspace_bank_k48_fp32": round(sb_k48_fp32, 5),
            "subspace_bank_k64_fp32": round(sb_k64_fp32, 5),
            "prev_b_all_fp32": round(prev_b_fp32, 5),
            "solver_single_mod_fp64_ws": spec["solver_single_mod_fp64_ws_mib"],
            "full_resident_k64_3t": round(anc_3t_fp64 + step_snap_all_fp32 + task_start_fp32 + sb_k64_fp32 + prev_b_fp32, 5),
            "ckpt_payload_k48": round(ckpt_payload_k48, 5),
            "ckpt_payload_k64": round(ckpt_payload_k64, 5),
            "steady_plus_ckpt_2x_k64": round(anc_3t_fp64 + step_snap_all_fp32 + task_start_fp32 + sb_k64_fp32 + prev_b_fp32 + 2 * ckpt_payload_k64, 5),
            "steady_plus_ckpt_3x_k64": round(anc_3t_fp64 + step_snap_all_fp32 + task_start_fp32 + sb_k64_fp32 + prev_b_fp32 + 3 * ckpt_payload_k64, 5),
            "base_fp_largest_single_tensor_embed_fp16": round(embed_fp16_mib, 2),
        },
        "pcie_traffic_mib_per_step": {
            "d2h_snapshot_all_mods": round(d2h_snapshot, 4),
            "d2h_m5_post_opt_mid": round(d2h_m5_input, 4),
            "h2d_m5_writeback_mid_a_max": round(h2d_m5_writeback_max, 4),
            "d2h_m5_readback_mid": round(d2h_m5_readback, 4),
            "h2d_breg_4_microbatches": round(h2d_breg_window, 4),
            "h2d_agso_subspace_k48": round(h2d_agso_k48, 4),
            "s1_total_per_step": round(s1_step_mib, 2),
            "s3c_total_per_step": round(s1_step_mib + s3c_extra_mib, 2),
            "s3f_total_per_step": round(s1_step_mib + s3f_extra_mib, 2),
            "s1_150steps_gib": round(s1_step_mib * 150 / 1024.0, 2),
            "s3c_150steps_gib": round((s1_step_mib + s3c_extra_mib) * 150 / 1024.0, 2),
            "s3f_150steps_gib": round((s1_step_mib + s3f_extra_mib) * 150 / 1024.0, 2),
            "breg_only_150steps_gib": round(h2d_breg_window * 150 / 1024.0, 2),
            "s1_with_gpu_cache_per_step": round(s1_step_mib - h2d_breg_window - h2d_agso_k48, 2),
            "s1_with_gpu_cache_150steps_gib": round((s1_step_mib - h2d_breg_window - h2d_agso_k48) * 150 / 1024.0, 2),
        },
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    budgets = {m["key"]: compute_budget(m, B=4, S=384, r=16, grad_accum=4) for m in MODELS}
    (out_dir / "t4_memory_and_pcie_budget.json").write_text(
        json.dumps({"t4_usable_mib": T4_USABLE_MIB, "t4_nominal_mib": T4_NOMINAL_MIB, "models": budgets}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    sens_rows = []
    for m in MODELS:
        for B in (1, 2, 4, 8):
            for S in (128, 256, 384, 512, 1024):
                b = compute_budget(m, B=B, S=S, r=16, grad_accum=4)["gpu_vram_mib"]
                sens_rows.append({
                    "model": m["key"],
                    "batch_size": B,
                    "seq_len": S,
                    "est_no_gc_sdpa_mib": b["total_code_est_no_gc_sdpa"],
                    "cons_upper_no_gc_mib": b["total_conservative_upper_no_gc"],
                    "margin_no_gc_cons_mib": b["margin_vs_t4_15360_cons_upper_no_gc"],
                    "fits_t4_no_gc_cons": b["total_conservative_upper_no_gc"] <= T4_USABLE_MIB,
                    "cons_upper_with_gc_mib": b["total_conservative_upper_with_gc"],
                    "margin_with_gc_cons_mib": b["margin_vs_t4_15360_cons_upper_with_gc"],
                    "fits_t4_with_gc_cons": b["total_conservative_upper_with_gc"] <= T4_USABLE_MIB,
                    "cons_upper_no_gc_act_p25_mib": b["total_conservative_upper_no_gc_act_plus25pct"],
                    "cons_upper_no_gc_act_p40_mib": b["total_conservative_upper_no_gc_act_plus40pct"],
                    "margin_no_gc_act_p40_mib": b["margin_vs_t4_15360_cons_upper_no_gc_act_plus40pct"],
                    "fits_t4_no_gc_act_p40": b["total_conservative_upper_no_gc_act_plus40pct"] <= T4_USABLE_MIB,
                    "cons_upper_with_gc_act_p40_mib": b["total_conservative_upper_with_gc_act_plus40pct"],
                    "fits_t4_with_gc_act_p40": b["total_conservative_upper_with_gc_act_plus40pct"] <= T4_USABLE_MIB,
                })
    with (out_dir / "t4_sensitivity_matrix.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sens_rows[0].keys()), quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(sens_rows)

    # Full multi-factor uncertainty matrix at B=4, S=384 & S=512 (activation delta x SDPA x frag x GC)
    unc_rows = []
    for m in MODELS:
        for S in (384, 512):
            b = compute_budget(m, B=4, S=S, r=16, grad_accum=4)["gpu_vram_mib"]
            static = b["static_subtotal"]
            l16, l32 = b["08c_logits_fp16"], b["08d_logits_fp32_ce_loss"]
            breg = b["12b_b_reg_autograd_saved_gpu"]
            rb = b["14b_rollback_whole_step_opt_replace_gpu"]
            for gc_on in (False, True):
                base_act = b["07b_act_with_grad_ckpt"] if gc_on else b["07_act_no_gc_mem_eff_sdpa"]
                for sdpa_name, attn_extra, logit_mult in (
                    ("mem_efficient", 0.0, 1),
                    ("math_fp16", 0.0 if gc_on else b["08a_attn_scores_fp16_if_math_sdpa"], 1),
                    ("math_fp32_worst", 0.0 if gc_on else (b["08a_attn_scores_fp16_if_math_sdpa"] + b["08b_attn_scores_fp32_if_math_sdpa"]), 2),
                ):
                    for frag_mib in (1024.0, 1536.0, 2048.0):
                        for act_pct in (-40, -25, 0, 25, 40):
                            act_scaled = base_act * (1.0 + act_pct / 100.0)
                            tot = static + act_scaled + attn_extra + l16 + logit_mult * l32 + breg + (rb if frag_mib >= 1536.0 else 0.0) + frag_mib
                            unc_rows.append({
                                "model": m["key"],
                                "batch_size": 4,
                                "seq_len": S,
                                "grad_ckpt": gc_on,
                                "sdpa_backend": sdpa_name,
                                "allocator_ctx_mib": int(frag_mib),
                                "act_uncertainty_pct": act_pct,
                                "act_mib": round(act_scaled, 2),
                                "total_vram_mib": round(tot, 2),
                                "margin_vs_15360_mib": round(T4_USABLE_MIB - tot, 2),
                                "margin_vs_14900_ecc_mib": round(14900.0 - tot, 2),
                                "fits_15360": tot <= T4_USABLE_MIB,
                                "fits_14900_ecc": tot <= 14900.0,
                            })
    with (out_dir / "t4_uncertainty_sensitivity.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(unc_rows[0].keys()), quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(unc_rows)

    (out_dir / "hf_public_config_metadata.json").write_text(
        json.dumps({"retrieved_date": "2026-12-05", "weights_downloaded": False, "models": MODELS}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote corrected t4_memory_and_pcie_budget.json, t4_sensitivity_matrix.csv ({len(sens_rows)} rows), t4_uncertainty_sensitivity.csv ({len(unc_rows)} rows)")


if __name__ == "__main__":
    main()
