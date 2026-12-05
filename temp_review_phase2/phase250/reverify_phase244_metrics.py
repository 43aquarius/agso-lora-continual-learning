#!/usr/bin/env python3
"""
Phase 2.5.0 Reproducible Machine Re-Verification & Artifact Builder (Read-Only on Repo).
Reads Phase 2.4.4 raw CSV/JSON/code files directly, checks for any summary discrepancies
(including the 2,812 vs 2,810 positive-gamma count and TX7 non_corrupted_ok check),
and generates:
  - temp_review_phase2/phase250/reverified_phase244_audit.json
  - temp_review_phase2/phase250/adamw_integration_decision_matrix.csv
  - temp_review_phase2/phase250/m5_parameter_module_mapping.csv
ZERO model downloads, ZERO GPU runs, ZERO edits to production code or historical artifacts.
"""

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P244 = ROOT / "temp_review_phase2" / "phase244"
P244_OUT = P244 / "output"
OUT = ROOT / "temp_review_phase2" / "phase250"
OUT.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def pop_std(vals):
    m = sum(vals) / len(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))


def audit_phase244() -> dict:
    # 1. fp32_margin_gamma_sweep.csv
    with open(P244_OUT / "fp32_margin_gamma_sweep.csv", encoding="utf-8") as f:
        sweep = list(csv.DictReader(f))

    pos_rows = [r for r in sweep if float(r["gamma"]) > 0.0]
    unc_pos = [r for r in pos_rows if r["cap_mode"] == "uncapped"]
    cap_pos = [r for r in pos_rows if r["cap_mode"] == "capped_5pct"]

    sum_unc_act = sum(int(r["fp64_active"]) for r in unc_pos)
    sum_cap_act = sum(int(r["fp64_active"]) for r in cap_pos)
    sum_pos_act = sum_unc_act + sum_cap_act
    sum_pos_pass = sum(int(r["fp32_commit_pass_active"]) for r in pos_rows)
    sum_pos_fail_pc = sum(int(r["fail_postcast"]) for r in pos_rows)
    sum_all_cases = sum(int(r["total_cases"]) for r in sweep)
    sum_cap_rejected = sum(int(r["fail_excess_margin_cap"]) for r in cap_pos)

    p244_report_text = (P244 / "PHASE_2_4_4_MARGIN_ADAMW_TX_AUDIT_REPORT.md").read_text(encoding="utf-8")
    report_mentions_2812 = ("2,812" in p244_report_text or "2812" in p244_report_text)

    # 2. fp32_margin_10seed_regimes_g15.csv
    with open(P244_OUT / "fp32_margin_10seed_regimes_g15.csv", encoding="utf-8") as f:
        reg15 = list(csv.DictReader(f))
    reg15_sum_total = sum(int(r["total"]) for r in reg15)
    reg15_sum_pre = sum(int(r["pre_feasible"]) for r in reg15)
    reg15_sum_act = sum(int(r["fp64_active"]) for r in reg15)
    reg15_sum_cap = sum(int(r["fail_excess_cap"]) for r in reg15)
    reg15_sum_pc = sum(int(r["fail_postcast"]) for r in reg15)
    assert reg15_sum_pre + reg15_sum_act + reg15_sum_cap == reg15_sum_total == 260

    # 3. adamw_strategy_per_seed.csv vs adamw_strategy_comparison_10seed.csv
    with open(P244_OUT / "adamw_strategy_per_seed.csv", encoding="utf-8") as f:
        per_seed = list(csv.DictReader(f))
    with open(P244_OUT / "adamw_strategy_comparison_10seed.csv", encoding="utf-8") as f:
        comp_csv = list(csv.DictReader(f))

    # 4. multistep_constraint_drift_10seed.csv
    with open(P244_OUT / "multistep_constraint_drift_10seed.csv", encoding="utf-8") as f:
        drift = list(csv.DictReader(f))

    # 5. phase244_summary.json
    with open(P244_OUT / "phase244_summary.json", encoding="utf-8") as f:
        summary_json = json.load(f)

    # Recompute strategy stats directly from raw per_seed
    recomp_strats = {}
    csv_mismatches = []
    for crow in comp_csv:
        st = crow["strategy"]
        sub = [r for r in per_seed if r["strategy"] == st]
        assert len(sub) == 10
        act_vals = [float(r["fp64_act"]) for r in sub]
        reb_vals = [float(r["reb_rate"]) for r in sub]
        pm_vals = [float(r["pred_mom_viol_rate"]) for r in sub]
        pw_vals = [float(r["pred_wd_viol_rate"]) for r in sub]
        pf_vals = [float(r["pred_full_viol_rate"]) for r in sub]
        nc_vals = [float(r["mean_next_c"]) for r in sub]
        dwa_vals = [float(r["mean_dW_act"]) for r in sub]
        dwc_vals = [float(r["mean_dW_corr_ratio"]) for r in sub]
        t2l_vals = [float(r["t2_loss"]) for r in sub]
        t3l_vals = [float(r["t3_loss"]) for r in sub]
        tot_ms_vals = [float(r["tot_ms_step"]) for r in sub]
        st_ms_vals = [float(r["st_ms_step"]) for r in sub]
        sol_ms_vals = [float(r["solve_ms_step"]) for r in sub]
        chk_ms_vals = [float(r["chk_ms_step"]) for r in sub]
        stk_vals = [float(r["max_streak"]) for r in sub]
        mge5_vals = [float(r["mods_stk_ge5"]) for r in sub]

        sum_reb_hit = sum(int(r["reb_hit"]) for r in sub)
        sum_reb_opp = sum(int(r["reb_opp"]) for r in sub)
        micro_reb = sum_reb_hit / sum_reb_opp

        rec = {
            "strategy": st,
            "n_seeds": len(sub),
            "fp64_act_sum": sum(int(r["fp64_act"]) for r in sub),
            "fp64_act_mean": round(sum(act_vals) / 10.0, 2),
            "fp64_act_std_ddof0": round(pop_std(act_vals), 2),
            "fp64_act_std_ddof1": round(statistics.stdev(act_vals), 2),
            "fp32_pass_sum": sum(int(r["fp32_pass_act"]) for r in sub),
            "fail_postcast_sum": sum(int(r["fail_postcast"]) for r in sub),
            "rollbacks_sum": sum(int(r["rollbacks"]) for r in sub),
            "reb_hit_sum": sum_reb_hit,
            "reb_opp_sum": sum_reb_opp,
            "reb_rate_macro_mean": round(sum(reb_vals) / 10.0, 6),
            "reb_rate_macro_std_ddof0": round(pop_std(reb_vals), 6),
            "reb_rate_macro_std_ddof1": round(statistics.stdev(reb_vals), 6),
            "reb_rate_min": round(min(reb_vals), 6),
            "reb_rate_max": round(max(reb_vals), 6),
            "reb_rate_micro_pooled": round(micro_reb, 6),
            "pred_mom_viol_mean": round(sum(pm_vals) / 10.0, 6),
            "pred_mom_viol_std_ddof0": round(pop_std(pm_vals), 6),
            "pred_mom_viol_max": round(max(pm_vals), 6),
            "pred_wd_viol_mean": round(sum(pw_vals) / 10.0, 6),
            "pred_wd_viol_std_ddof0": round(pop_std(pw_vals), 6),
            "pred_wd_viol_max": round(max(pw_vals), 6),
            "pred_full_bilinear_viol_mean": round(sum(pf_vals) / 10.0, 6),
            "pred_full_bilinear_viol_std_ddof0": round(pop_std(pf_vals), 6),
            "pred_full_bilinear_viol_max": round(max(pf_vals), 6),
            "mean_next_c": sum(nc_vals) / 10.0,
            "mean_dW_act": sum(dwa_vals) / 10.0,
            "mean_dW_corr_ratio": round(sum(dwc_vals) / 10.0, 6),
            "max_streak_mean": round(sum(stk_vals) / 10.0, 2),
            "mods_stk_ge5_mean": round(sum(mge5_vals) / 10.0, 2),
            "t2_loss_mean": round(sum(t2l_vals) / 10.0, 5),
            "t3_loss_mean": round(sum(t3l_vals) / 10.0, 5),
            "solve_ms_step": round(sum(sol_ms_vals) / 10.0, 2),
            "chk_ms_step": round(sum(chk_ms_vals) / 10.0, 2),
            "st_ms_step": round(sum(st_ms_vals) / 10.0, 2),
            "tot_ms_step": round(sum(tot_ms_vals) / 10.0, 2),
            "worst_c_fp32_comm": min(float(r["min_c_fp32_comm"]) for r in sub),
            "worst_cum_drift_all": min(
                min(float(r["min_cum_H1_T2"]), float(r["min_cum_H1_T3"]), float(r["min_cum_H2_T3"]))
                for r in sub
            ),
            "min_exp_avg_sq": min(float(r["min_v_entry"]) for r in sub),
            "all_finite": all(r["all_finite"] == "True" for r in sub),
        }
        recomp_strats[st] = rec

        # Compare against adamw_strategy_comparison_10seed.csv rounding
        csv_reb = float(crow["actual_next_step_rebound_rate"].split()[0])
        if abs(csv_reb - round(rec["reb_rate_macro_mean"], 4)) > 1e-4:
            csv_mismatches.append((st, "reb_rate", csv_reb, rec["reb_rate_macro_mean"]))
        csv_pf = float(crow["fp32_pred_full_bilinear_viol_rate"].split()[0])
        if abs(csv_pf - round(rec["pred_full_bilinear_viol_mean"], 4)) > 1e-4:
            csv_mismatches.append((st, "pred_full", csv_pf, rec["pred_full_bilinear_viol_mean"]))

    # 6. Audit TX7 inside verify_phase244.py source text
    v244_lines = (P244 / "verify_phase244.py").read_text(encoding="utf-8").splitlines()
    tx7_snippet_lines = [f"L{i+1}: {v244_lines[i]}" for i in range(2031, 2050)]
    tx7_checks_fatal_single = any("fatal_single" in line for line in v244_lines[2031:2050])
    with open(P244_OUT / "base_exception_fault_injection_manifest.csv", encoding="utf-8") as f:
        tx_rows = list(csv.DictReader(f))
    tx7_row = [r for r in tx_rows if r["scenario"] == "TX7_SINGLE_ROLLBACK_EXCEPTION_FATAL"][0]

    # 7. Check drift CSV exact match with per_seed totals
    drift_act_sum = sum(int(r["m5_act"]) for r in drift)
    per_seed_act_sum = sum(int(r["fp64_act"]) for r in per_seed)

    # 8. Check key read-only source SHA-256
    key_hashes = {
        "train_loop4.py": sha256_file(ROOT / "kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py"),
        "run_kaggle_experiment.py": sha256_file(ROOT / "src/run_kaggle_experiment.py"),
        "protocol.md": sha256_file(ROOT / "experiments/h6-ablation-and-cross-model/protocol.md"),
        "verify_phase244.py": sha256_file(P244 / "verify_phase244.py"),
    }

    audit = {
        "key_file_sha256": key_hashes,
        "task_a_sweep_reverification": {
            "total_sweep_rows": len(sweep),
            "total_evaluations_all_rows": sum_all_cases,
            "gamma0_fp64_active": int(sweep[0]["fp64_active"]),
            "gamma0_fp32_pass": int(sweep[0]["fp32_commit_pass_active"]),
            "gamma0_fail_postcast": int(sweep[0]["fail_postcast"]),
            "gamma0_fail_other_fp64": int(sweep[0]["fail_other_fp64"]),
            "uncapped_pos_gamma_counts": [int(r["fp64_active"]) for r in unc_pos],
            "uncapped_pos_gamma_sum": sum_unc_act,
            "capped_pos_gamma_counts": [int(r["fp64_active"]) for r in cap_pos],
            "capped_pos_gamma_sum": sum_cap_act,
            "capped_pos_gamma_excess_rejected_sum": sum_cap_rejected,
            "true_pos_gamma_fp64_active_sum": sum_pos_act,
            "true_pos_gamma_fp32_pass_sum": sum_pos_pass,
            "true_pos_gamma_fail_postcast_sum": sum_pos_fail_pc,
            "phase244_report_claimed_2812": report_mentions_2812,
            "discrepancy_claimed_minus_true": 2812 - sum_pos_act,
            "explanation": (
                "6 uncapped positive-gamma rows (6 * 239 = 1,434) + 6 capped_5pct rows "
                "(231 + 5 * 229 = 1,376) = 2,810 exact. Phase 2.4.4 prose report contained a +2 "
                "manual arithmetic slip ('2,812/2,812'). Actual pass rate remains 2,810/2,810 (100%, 0 FAIL_POSTCAST)."
            ),
        },
        "task_a_regimes_g15": {
            "rows": len(reg15),
            "sum_total": reg15_sum_total,
            "sum_pre_feasible": reg15_sum_pre,
            "sum_fp64_active": reg15_sum_act,
            "sum_fail_excess_cap": reg15_sum_cap,
            "sum_fail_postcast": reg15_sum_pc,
        },
        "task_bc_reverification": {
            "per_seed_rows": len(per_seed),
            "drift_rows": len(drift),
            "per_seed_fp64_act_sum": per_seed_act_sum,
            "drift_m5_act_sum": drift_act_sum,
            "summary_json_total_active_fp64": summary_json["task_bc"]["total_active_fp64"],
            "all_three_sources_match": bool(
                per_seed_act_sum == drift_act_sum == summary_json["task_bc"]["total_active_fp64"] == 25970
            ),
            "comparison_csv_mismatches": csv_mismatches,
            "std_convention_note": "adamw_strategy_comparison_10seed.csv uses np.std (ddof=0, population std); ddof=1 sample std and micro-pooled rates are also recorded here.",
            "strategies": recomp_strats,
        },
        "tx7_code_audit": {
            "tx7_manifest_row": tx7_row,
            "non_corrupted_ok_checks_fatal_single": tx7_checks_fatal_single,
            "finding": (
                "CONFIRMED GAP: verify_phase244.py L2033-2049 initializes non_corrupted_ok=True and has "
                "if-branches only for whole_step_base_exc, whole_step_runtime, fatal_multi_partial, "
                "fatal_base_exc_rb, and single_recoverable. sc_kind=='fatal_single' (TX7) matches NONE of them, "
                "making non_corrupted_bit_exact=True vacuously asserted without inspecting the 23 other modules. "
                "Moreover, L1153 'except FatalTransactionError: raise' skips _restore_all_best_effort(), leaving "
                "restored_of_24=0 (module 0 M5-committed, module 1 half-restored, modules 2..23 post-opt.step, "
                "scaler incremented, scheduler unincremented). FATAL_CORRUPTED latch and Step N+1 block DID work."
            ),
            "inspected_lines": tx7_snippet_lines,
        },
        "other_consistency_findings": [
            "Phase 2.4.0 cost_and_structure_estimates.json reported factored_3tasks_anchors_fp64_mb=132.56 MB assuming naive rank-r (width 16) anchors; Phase 2.4.1 proved exact endpoint difference requires width-2r (width 32), doubling 3-anchor FP64 storage to 265.12 MB (Qwen2.5-1.5B) and 252.00 MB (SmolLM2-1.7B). Phase 2.4.3/2.4.4 reported 441.88 MB for 5 anchors (6-task worst case).",
            "train_loop4.py L493 'if method == \"mid_agso_salience_topk\":' is unreachable dead code nested inside L488 'if method in (\"mid_agso_lora\", \"mid_agso_long_anchor\") and t_idx > 0:'.",
            "train_loop4.py L477-480 NaN/Inf early break exits batch loop without calling optimizer.zero_grad(), risking stale accumulated gradients across epochs.",
            "train_loop4.py L1-5 docstring and L602 log say '4 confirmatory experiments' / 'ALL 4 INNER-LOOP RUNS COMPLETE', while planned_runs (L574-581) contains 6 runs (run_013..run_018).",
            "train_loop4.py L486 divides tail partial accumulation window by GRAD_ACCUM=4 even when fewer than 4 micro-batches accumulated (relevant for mid_agso_long_anchor appending up to 20 anchors -> 420 samples = 105 micro-batches, tail of 1).",
            "verify_phase244.py used MockStatefulGradScaler (not torch.amp.GradScaler); real AMP scaler rollback remains NOT_TESTED.",
        ],
    }
    return audit


def write_adamw_decision_matrix(audit: dict) -> None:
    meta = {
        "S1_KEEP_ORIGINAL": (
            "无状态修改（仅依赖步后 M5 硬保证）", "低", "低（无额外状态写入）", "完全兼容",
            "DEFAULT_CANDIDATE_FOR_PROTOTYPE",
            "最简零额外状态耦合基线；无理论误导风险；全部冲突由步后认证 M5 + FP32 回读强制兜底。",
            "若真实 1.5B GPU 上 M5 激活率 >80% 且导致显著步耗时或修正幅度过大，可切换至对照策略。",
        ),
        "S2b_RESET_A_MOM_ONLY": (
            "无（仅清零 m_A；忽略占 98.9% 冲突的 B 更新）", "低", "低", "兼容",
            "REJECTED",
            "与 S1 几乎完全相同（反弹率 94.17% vs 94.05%，激活 477.1 vs 476.2），无任何收益。",
            "已淘汰：未解决 B 侧主导反弹。",
        ),
        "S2d_RESET_AB_MOM_ONLY": (
            "零梯度下动量项=0，但解耦 WD 仍 100% 违约", "低", "低", "兼容（每步清零动量阻尼有效步长）",
            "REJECTED",
            "虽将反弹降至 79.85%，但平均有效更新 ||dW|| 萎缩 36.4%（1.05e-3 -> 6.69e-4）且 T2/T3 Loss 最差（5.56275 / 5.55297）。",
            "已淘汰：破坏 AdamW 动量连续性与收敛速度。",
        ),
        "S3c_PROJ_M_AB_EUCLID": (
            "经验策略（非理论保证！忽略 D_A/D_B 与 WD）", "中（双因子化 QP）", "中（需快照并回滚 m_A, m_B）", "兼容（须配完整 AdamW 快照）",
            "BENCHMARK_EMPIRICAL_CANDIDATE",
            "真实随机反弹率最低（43.61%）、M5 激活减半（231.8 vs 476.2）、修正幅度最小（0.0299 vs 0.1263）、CPU 最快（54.73 ms/step）；但零梯度下仍有 18.81%（最差 33.51%）违约，不能宣称理论保证。",
            "若在真实 GPU Pilot 中因度量失配导致训练 Loss 显著恶化或发散，则淘汰。",
        ),
        "S3d_PROJ_M_AB_PRECOND": (
            "启发式（A/B 分离预条件投影，无 FP32 动量保护与 WD）", "中高", "中", "兼容",
            "REJECTED",
            "被 S3e/S3f 严格支配：零梯度动量违约 7.64%、含 WD 违约 63.36%、耗时最慢（68.46 ms/step）。",
            "已淘汰：无必要分离投影。",
        ),
        "S3e_JOINT_AB_PRECOND": (
            "数学证明：零梯度一阶动量项 0.00% 违约（不含 WD）", "中高", "中", "兼容",
            "REJECTED",
            "被 S3f 严格支配：因未含解耦 WD，零梯度含 WD 违约 100.00%，其余指标与 S3f 相同。",
            "已淘汰：由 S3f 替代。",
        ),
        "S3f_JOINT_AB_PRECOND_WD": (
            "数学证明：零梯度一阶动量+解耦 WD 0.00% 违约（不含 dB*dA 与 g_{t+1}）", "高（联合预条件 QP + WD + FP32 动量保护）", "中（需快照并回滚 m_A, m_B）", "兼容（须配完整 AdamW 快照）",
            "BENCHMARK_THEORETICAL_CANDIDATE",
            "唯一在真实存储 FP32 exp_avg 回读上实现零梯度一阶含 WD 0.0000% 违约（10 种子 max=0.0000）的策略，且将 M5 修正幅度降 3.3x（0.0379 vs 0.1263）；但全双线性违约仍 34.35%、随机反弹仍 78.28%，绝非完整下一步安全保证。",
            "若相对 S1/S3c 无精度或遗忘优势且增加额外复杂度/开销（67.82 vs 64.18 ms/step），则不作为默认策略。",
        ),
    }
    strats = audit["task_bc_reverification"]["strategies"]
    rows = []
    for st, rec in strats.items():
        theory, impl_c, rb_c, compat, role, rationale, elim = meta[st]
        rows.append({
            "strategy": st,
            "epistemic_guarantee_scope": theory,
            "m5_act_mean_per_seed": f"{rec['fp64_act_mean']:.1f} +/- {rec['fp64_act_std_ddof0']:.1f} (s={rec['fp64_act_std_ddof1']:.1f})",
            "m5_act_sum_10seeds": rec["fp64_act_sum"],
            "fp32_postcast_fail_sum": rec["fail_postcast_sum"],
            "zero_grad_fp32_mom_viol_mean": f"{rec['pred_mom_viol_mean']*100:.2f}%",
            "zero_grad_fp32_wd_viol_mean": f"{rec['pred_wd_viol_mean']*100:.2f}%",
            "zero_grad_fp32_full_bilinear_viol_mean": f"{rec['pred_full_bilinear_viol_mean']*100:.2f}%",
            "actual_rebound_rate_macro": f"{rec['reb_rate_macro_mean']*100:.2f}% +/- {rec['reb_rate_macro_std_ddof0']*100:.2f}% (ddof1={rec['reb_rate_macro_std_ddof1']*100:.2f}%)",
            "actual_rebound_rate_range": f"[{rec['reb_rate_min']*100:.2f}%, {rec['reb_rate_max']*100:.2f}%]",
            "actual_rebound_rate_micro_pooled": f"{rec['reb_rate_micro_pooled']*100:.2f}% ({rec['reb_hit_sum']}/{rec['reb_opp_sum']})",
            "unresolved_rebound_pct": f"{rec['reb_rate_macro_mean']*100:.2f}%",
            "mean_dW_act": f"{rec['mean_dW_act']:.4e}",
            "mean_dW_corr_ratio": f"{rec['mean_dW_corr_ratio']:.4f}",
            "t2_loss_mean": f"{rec['t2_loss_mean']:.5f}",
            "t3_loss_mean": f"{rec['t3_loss_mean']:.5f}",
            "cpu_total_ms_per_step": f"{rec['tot_ms_step']:.2f}",
            "cpu_state_upd_ms_per_step": f"{rec['st_ms_step']:.2f}",
            "impl_complexity": impl_c,
            "state_rollback_complexity": rb_c,
            "prod_loop_compatibility": compat,
            "decision_role": role,
            "decision_rationale": rationale,
            "elimination_criteria": elim,
        })

    out_path = OUT / "adamw_integration_decision_matrix.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_parameter_module_mapping() -> None:
    """
    Complete per-module parameter mapping for BOTH locked Loop-4 backbones:
      - Qwen/Qwen2.5-1.5B-Instruct (28 layers, mid=8..21 -> 56/112 modules)
      - HuggingFaceTB/SmolLM2-1.7B-Instruct (24 layers, mid=7..18 -> 48/96 modules)
    Clearly marks runtime config verification status as NOT_AVAILABLE_OFFLINE (no weight download).
    """
    r = 16
    w_anc = 2 * r  # 32 (exact width-2r anchor per historical task)
    specs = [
        (
            "Qwen/Qwen2.5-1.5B-Instruct", "Qwen2ForCausalLM", 28,
            [
                ("self_attn.q_proj", 1536, 1536, "paper/phase240_arch_spec; runtime_config=NOT_AVAILABLE"),
                ("self_attn.v_proj", 256, 1536, "phase240_arch_spec(GQA_2kvx128); runtime_config=NOT_AVAILABLE"),
                ("mlp.up_proj", 8960, 1536, "paper/phase240_arch_spec; runtime_config=NOT_AVAILABLE"),
                ("mlp.down_proj", 1536, 8960, "paper/phase240_arch_spec; runtime_config=NOT_AVAILABLE"),
            ],
        ),
        (
            "HuggingFaceTB/SmolLM2-1.7B-Instruct", "LlamaForCausalLM", 24,
            [
                ("self_attn.q_proj", 2048, 2048, "phase240_arch_spec; runtime_config=NOT_AVAILABLE"),
                ("self_attn.v_proj", 2048, 2048, "phase240_arch_spec(MHA_assumed); runtime_config=NOT_AVAILABLE"),
                ("mlp.up_proj", 8192, 2048, "phase240_arch_spec; runtime_config=NOT_AVAILABLE"),
                ("mlp.down_proj", 2048, 8192, "phase240_arch_spec; runtime_config=NOT_AVAILABLE"),
            ],
        ),
    ]
    rows = []
    for model_name, arch, n_layers, projs in specs:
        mid_lo = int(n_layers * 0.30)
        mid_hi = int(n_layers * 0.75)
        for l_idx in range(n_layers):
            is_mid = (mid_lo <= l_idx <= mid_hi)
            for proj_sub, d_out, d_in, dim_src in projs:
                full_mod = f"base_model.model.model.layers.{l_idx}.{proj_sub}"
                p_cnt = r * d_in + d_out * r
                rows.append({
                    "model_name": model_name,
                    "architecture": arch,
                    "layer_idx": l_idx,
                    "module_full_name": full_mod,
                    "lora_A_param_name": f"{full_mod}.lora_A.default.weight",
                    "lora_B_param_name": f"{full_mod}.lora_B.default.weight",
                    "lora_A_shape": f"({r}, {d_in})",
                    "lora_B_shape": f"({d_out}, {r})",
                    "lora_rank": r,
                    "d_in": d_in,
                    "d_out": d_out,
                    "lora_param_count": p_cnt,
                    "param_dtype_prod": "float32",
                    "base_weight_dtype_cuda": "float16",
                    "in_current_agso_grad_proj": is_mid,
                    "in_current_subspace_bank": is_mid,
                    "in_current_b_reg_l2": True,  # train_loop4.py L473 & L514 apply to ALL lora_B!
                    "in_m5_candidate_scope": is_mid,
                    "in_whole_step_tx_snapshot": True,
                    "historical_anchor_key": f"anchor_bank[{full_mod}][0..t-1]" if is_mid else "NONE",
                    "anchor_B_tilde_shape_per_task": f"({d_out}, {w_anc})" if is_mid else "N/A",
                    "anchor_A_tilde_shape_per_task": f"({w_anc}, {d_in})" if is_mid else "N/A",
                    "constraint_Z_s_shape": f"({r}_eff, {d_in})" if is_mid else "N/A",
                    "constraint_G_A_shape": f"({r}, {d_in})" if is_mid else "N/A",
                    "constraint_G_B_shape": f"({d_out}, {r})" if is_mid else "N/A",
                    "dim_verification_source": dim_src,
                })
    out_path = OUT / "m5_parameter_module_mapping.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    audit = audit_phase244()
    with open(OUT / "reverified_phase244_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    write_adamw_decision_matrix(audit)
    write_parameter_module_mapping()
    print("[OK] Generated reverified_phase244_audit.json, adamw_integration_decision_matrix.csv, m5_parameter_module_mapping.csv")
    print(f"  True pos-gamma fp64_active sum = {audit['task_a_sweep_reverification']['true_pos_gamma_fp64_active_sum']} (report claimed 2812)")
    print(f"  Task C total active sum = {audit['task_bc_reverification']['per_seed_fp64_act_sum']} (all 3 match={audit['task_bc_reverification']['all_three_sources_match']})")
    print(f"  TX7 checks fatal_single = {audit['tx7_code_audit']['non_corrupted_ok_checks_fatal_single']}")


if __name__ == "__main__":
    main()
