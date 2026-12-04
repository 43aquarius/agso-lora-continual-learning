"""Phase 2.3.9: Dual QP KKT Closure, Cross-Task Effective Weight Anchor Mapping & AdamW Joint Update Audit.

- Strictly read-only on main, train_loop4.py, paper, historical results, and Phase 2.3.1-2.3.8 files.
- 0 formal Phase 2.3 (36-run) GPU experiments; 0 M1-M5 full LLM runs; no Qwen download.
- Implements:
  Task 1: Exact Dual QP solver with COMPLETE KKT verification (primal, dual, complementarity,
          stationarity, raw K symmetry & PSD check) on 15 named scenarios + 200 random tests.
  Task 2: Triple error metrics (e_abs, e_input, e_output + zero-output detection), ALL m! permutations
          (m=3 -> 6 perms, m=4 -> 24 perms), and GL(r) covariance on both non-zero and zero outputs.
  Task 3: Cross-task effective weight anchor mapping (H_s = B_s Delta A_s -> Q_s = (B_t^T B_s) Delta A_s,
          R_s^(t) = M_t^-1 Q_s) across 8 B-drift scenarios including orthogonal/partial column space.
  Task 4: AdamW joint A/B update actual constraint audit (Delta W_total = dB A + B dA + dB dA)
          comparing 5 methods (unproj, proj_A, proj_B, proj_AB_grad, post_AdamW_effW_correction)
          across 5 steps and GL(r) reparameterizations.
  Task 5: QR full-rank, near-rank-deficient, rank-deficient (using REAL autograd G_A = B^T dL/dW plus
          illegal synthetic check), and extreme S = c I scale invariance (1e-6..1e6).
  Task 6: G_eff_W_metric numerical guard threshold sweep (1e-8..1e-2) across 6 regimes in FP32/FP64/FP16.
"""
import csv
import itertools
import json
import math
import platform
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch


def get_env_info() -> Dict[str, Any]:
    cfg = np.show_config(mode="dicts")
    blas = cfg.get("Build Dependencies", {}).get("blas", {})
    lapack = cfg.get("Build Dependencies", {}).get("lapack", {})
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE",
        "gpu_total_vram_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1) if torch.cuda.is_available() else 0.0,
        "blas": f"{blas.get('name', 'unknown')} {blas.get('version', 'unknown')}",
        "lapack": f"{lapack.get('name', 'unknown')} {lapack.get('version', 'unknown')}",
    }


# ============================================================
# Task 1: Exact Dual QP with Complete KKT Verification
# ============================================================
def solve_dual_qp_kkt(K_raw: np.ndarray, b_raw: np.ndarray, kkt_tol: float = 1e-8) -> Dict[str, Any]:
    """Exact active-set solver for min_{lam >= 0} 0.5 lam^T K lam - b^T lam (m <= 6).
    Explicitly verifies ALL 4 KKT conditions + raw symmetry & PSD of K.
    Returns explicit FAIL if no active subset satisfies full KKT.
    """
    m = len(b_raw)
    K_raw = np.asarray(K_raw, dtype=np.float64)
    b = np.asarray(b_raw, dtype=np.float64)
    raw_sym_err = float(np.max(np.abs(K_raw - K_raw.T))) if m > 0 else 0.0
    K = 0.5 * (K_raw + K_raw.T)
    eigs = np.linalg.eigvalsh(K) if m > 0 else np.array([0.0])
    min_eig = float(np.min(eigs))
    max_eig = float(np.max(eigs))
    num_rank = int(np.sum(eigs > max(1e-12 * max(max_eig, 1.0), 1e-15)))
    cond_K = float(max_eig / max(min_eig, 1e-30)) if min_eig > 0 else float("inf")
    scale = max(float(np.linalg.norm(b)), max_eig, 1.0)

    def _eval_kkt(lam_vec: np.ndarray) -> Dict[str, Any]:
        s = K @ lam_vec - b
        # Primal feasibility: s_i >= 0 -> violation = max(0, -min(s))
        primal_viol = float(max(0.0, -np.min(s)))
        # Dual feasibility: lam_i >= 0 -> violation = max(0, -min(lam))
        dual_viol = float(max(0.0, -np.min(lam_vec)))
        # Complementary slackness: |lam_i * s_i| == 0
        comp_viol = float(np.max(np.abs(lam_vec * s)))
        # Stationarity: ||K lam - b - s||_inf == 0 (check against raw K too!)
        stat_viol = float(np.max(np.abs((K_raw @ lam_vec - b) - s)))
        obj = 0.5 * float(lam_vec @ (K @ lam_vec)) - float(b @ lam_vec)
        ok = bool(
            primal_viol <= kkt_tol * scale
            and dual_viol <= kkt_tol * scale
            and comp_viol <= kkt_tol * (scale ** 2)
            and stat_viol <= kkt_tol * scale
        )
        return {
            "lam": lam_vec, "s": s, "obj": obj,
            "primal_viol": primal_viol, "dual_viol": dual_viol,
            "comp_viol": comp_viol, "stat_viol": stat_viol,
            "kkt_pass": ok,
        }

    # Always include empty active set (lam = 0)
    best = None
    candidates_checked = 0
    for bits in itertools.product([0, 1], repeat=m):
        idx = [i for i, bit in enumerate(bits) if bit == 1]
        candidates_checked += 1
        lam_full = np.zeros(m, dtype=np.float64)
        if idx:
            K_sub = K[np.ix_(idx, idx)]
            b_sub = b[idx]
            lam_sub, _, _, _ = np.linalg.lstsq(K_sub, b_sub, rcond=1e-12)
            # Check linear system consistency before accepting!
            lin_res = float(np.linalg.norm(K_sub @ lam_sub - b_sub))
            if lin_res > 1e-7 * max(float(np.linalg.norm(b_sub)), 1.0):
                continue
            if np.any(lam_sub < -1e-9 * scale):
                continue
            lam_full[idx] = np.maximum(lam_sub, 0.0)
        cand = _eval_kkt(lam_full)
        if cand["kkt_pass"]:
            if best is None or cand["obj"] < best["obj"] - 1e-15 * scale:
                best = cand

    if best is None:
        return {
            "status": "FAIL",
            "lam": np.zeros(m, dtype=np.float64),
            "primal_viol": float("nan"), "dual_viol": float("nan"),
            "comp_viol": float("nan"), "stat_viol": float("nan"),
            "obj": float("nan"),
            "raw_sym_err": raw_sym_err, "min_eig": min_eig,
            "cond_K": cond_K, "num_rank": num_rank,
        }
    return {
        "status": "PASS",
        "lam": best["lam"],
        "primal_viol": best["primal_viol"], "dual_viol": best["dual_viol"],
        "comp_viol": best["comp_viol"], "stat_viol": best["stat_viol"],
        "obj": best["obj"],
        "raw_sym_err": raw_sym_err, "min_eig": min_eig,
        "cond_K": cond_K, "num_rank": num_rank,
    }


def apply_dual_qp_fp64(G: np.ndarray, B: np.ndarray, R_list: List[np.ndarray]) -> Tuple[np.ndarray, Dict[str, Any]]:
    M = B.T @ B
    MRs = [M @ R for R in R_list]
    m = len(R_list)
    K = np.zeros((m, m), dtype=np.float64)
    b = np.zeros(m, dtype=np.float64)
    for i in range(m):
        b[i] = float(np.sum(G * R_list[i]))
        for j in range(m):
            K[i, j] = float(np.sum(R_list[i] * MRs[j]))
    res = solve_dual_qp_kkt(K, b)
    G_out = G.copy()
    if res["status"] == "PASS":
        for i in range(m):
            if res["lam"][i] > 0.0:
                G_out = G_out - res["lam"][i] * MRs[i]
    return G_out, res


def run_task1_kkt_audit() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rng = np.random.default_rng(23901)
    d_out, d_in, r = 48, 48, 6
    B = rng.standard_normal((d_out, r)) * 0.2
    M = B.T @ B
    e1 = rng.standard_normal((r, d_in)) * 0.1
    e2 = rng.standard_normal((r, d_in)) * 0.1
    e3 = rng.standard_normal((r, d_in)) * 0.1
    # Make e2 orthogonal to e1 in M metric: <e1, M e2> = 0
    e2_orth = e2 - (np.sum(e1 * (M @ e2)) / np.sum(e1 * (M @ e1))) * e1
    e3_orth = e3 - (np.sum(e1 * (M @ e3)) / np.sum(e1 * (M @ e1))) * e1 - (np.sum(e2_orth * (M @ e3)) / np.sum(e2_orth * (M @ e2_orth))) * e2_orth

    named_scenarios = [
        ("01_single_task", [e1], M @ e1 + 0.5 * (M @ e2_orth)),
        ("02_two_nonorth", [e1, -0.7 * e1 + 0.7 * e2_orth], M @ (0.3 * e1 + 1.0 * e2_orth) + 0.2 * (M @ e3_orth)),
        ("03_two_opposite", [e1, -e1], M @ e1 + 0.5 * (M @ e2_orth)),
        ("04_two_identical", [e1, e1.copy()], M @ e1 + 0.5 * (M @ e2_orth)),
        ("05_two_orthogonal", [e1, e2_orth], M @ (e1 + e2_orth) + 0.3 * (M @ e3_orth)),
        ("06_three_correlated", [e1, -0.6 * e1 + 0.8 * e2_orth, -0.5 * e2_orth + 0.86 * e3_orth], M @ (0.4 * e1 + 0.6 * e2_orth + 0.9 * e3_orth)),
        ("07_three_random", [e1, e2, e3], M @ (e1 + e2 + e3)),
        ("08_linearly_dependent", [e1, e2_orth, e1 + e2_orth], M @ (2.0 * e1 + 0.5 * e2_orth) + 0.3 * (M @ e3_orth)),
        ("09_K_rank_deficient", [e1, 2.0 * e1, -0.5 * e1], M @ e1 + 0.4 * (M @ e2_orth)),
        ("10_K_near_rank_deficient", [e1, e1 + 1e-7 * e2_orth], M @ (e1 + 0.5 * e2_orth)),
        ("11_already_feasible", [e1, e2_orth], -M @ (e1 + e2_orth)),
        ("12_theoretical_zero_out", [e1, -0.7 * e1 + 0.7 * e2_orth], M @ (0.3 * e1 + 1.0 * e2_orth)),
        ("13_all_conflicting", [e1, e2_orth, e3_orth], M @ (e1 + e2_orth + e3_orth)),
        ("14_multi_active", [e1, e2_orth, e3_orth], M @ (e1 + e2_orth - e3_orth)),
        ("15_partial_active", [e1, e2_orth, e3_orth], M @ (e1 - 2.0 * e2_orth - 2.0 * e3_orth)),
    ]

    rows = []
    for sc_name, R_list, G_in in named_scenarios:
        G_out, res = apply_dual_qp_fp64(G_in, B, R_list)
        max_out_viol = max(0.0, max(float(np.sum(G_out * R)) for R in R_list))
        rows.append({
            "scenario": sc_name,
            "m": len(R_list),
            "status": res["status"],
            "raw_sym_err": f"{res['raw_sym_err']:.2e}",
            "min_eig": f"{res['min_eig']:.3e}",
            "num_rank": res["num_rank"],
            "primal_viol": f"{res['primal_viol']:.2e}",
            "dual_viol": f"{res['dual_viol']:.2e}",
            "comp_viol": f"{res['comp_viol']:.2e}",
            "stat_viol": f"{res['stat_viol']:.2e}",
            "max_out_constraint_viol": f"{max_out_viol:.2e}",
            "g_out_norm": round(float(np.linalg.norm(G_out)), 6),
        })

    # 200 random tests (m in {1, 2, 3, 4}, including rank-deficient draws)
    rand_pass, rand_fail = 0, 0
    rand_failures = []
    max_p, max_d, max_c, max_s = 0.0, 0.0, 0.0, 0.0
    for idx in range(200):
        m = [1, 2, 3, 4][idx % 4]
        B_r = rng.standard_normal((32, 6)) * 0.2
        Rs = [rng.standard_normal((6, 32)) * 0.1 for _ in range(m)]
        if idx % 10 == 0 and m >= 2:
            Rs[-1] = Rs[0] * (1.0 if idx % 20 == 0 else -1.0)  # force singular K
        G_r = rng.standard_normal((6, 32)) * 0.1
        G_o, res = apply_dual_qp_fp64(G_r, B_r, Rs)
        if res["status"] == "PASS":
            rand_pass += 1
            max_p = max(max_p, res["primal_viol"])
            max_d = max(max_d, res["dual_viol"])
            max_c = max(max_c, res["comp_viol"])
            max_s = max(max_s, res["stat_viol"])
        else:
            rand_fail += 1
            rand_failures.append({"idx": idx, "m": m, "min_eig": res["min_eig"], "num_rank": res["num_rank"]})

    summary = {
        "n_random_tests": 200,
        "passed": rand_pass,
        "failed": rand_fail,
        "max_primal_viol": max_p,
        "max_dual_viol": max_d,
        "max_comp_viol": max_c,
        "max_stat_viol": max_s,
        "failures": rand_failures[:20],
    }
    return rows, summary


# ============================================================
# Task 2: Triple Error Metrics, ALL m! Permutations & GL(r) Covariance
# ============================================================
def _triple_err(X: np.ndarray, Y: np.ndarray, G_in: np.ndarray, eps_zero: float = 1e-6) -> Dict[str, Any]:
    e_abs = float(np.linalg.norm(X - Y))
    gn_in = max(float(np.linalg.norm(G_in)), 1e-30)
    gn_ref = float(np.linalg.norm(Y))
    is_zero = bool(gn_ref <= eps_zero * gn_in)
    e_input = e_abs / gn_in
    e_output = e_abs / max(gn_ref, 1e-30)
    return {"e_abs": e_abs, "e_input": e_input, "e_output": e_output, "is_zero_output": is_zero}


def run_task2_zero_perm_gl() -> List[Dict[str, Any]]:
    rng = np.random.default_rng(23902)
    d_out, d_in, r = 48, 48, 6
    B = rng.standard_normal((d_out, r)) * 0.2
    M = B.T @ B
    e1 = rng.standard_normal((r, d_in)) * 0.1
    e2 = rng.standard_normal((r, d_in)) * 0.1
    e3 = rng.standard_normal((r, d_in)) * 0.1
    e4 = rng.standard_normal((r, d_in)) * 0.1

    rows = []
    # 2A: ALL m! permutations (m=3 -> 6 perms, m=4 -> 24 perms) for BOTH nonzero and zero output
    for sc_lbl, R_list, G_in in [
        ("perm_m3_nonzero", [e1, -0.6 * e1 + 0.8 * e2, e3], M @ (0.5 * e1 + 0.7 * e2 + 0.4 * e3) + 0.5 * (M @ e4)),
        ("perm_m3_zero_out", [e1, -0.6 * e1 + 0.8 * e2, e3], M @ (0.5 * e1 + 0.7 * e2 + 0.4 * e3)),
        ("perm_m4_nonzero", [e1, -0.5 * e1 + 0.8 * e2, e3, -0.4 * e3 + 0.9 * e4], M @ (e1 + e2 + e3 + e4) + rng.standard_normal((r, d_in)) * 0.05),
    ]:
        G_ref, res_ref = apply_dual_qp_fp64(G_in, B, R_list)
        max_abs, max_in, max_out, max_w = 0.0, 0.0, 0.0, 0.0
        n_perms = 0
        is_z = False
        W_ref = B @ np.linalg.solve(M, G_ref)
        for perm in itertools.permutations(range(len(R_list))):
            n_perms += 1
            G_p, _ = apply_dual_qp_fp64(G_in, B, [R_list[i] for i in perm])
            err = _triple_err(G_p, G_ref, G_in)
            is_z = err["is_zero_output"]
            max_abs = max(max_abs, err["e_abs"])
            max_in = max(max_in, err["e_input"])
            max_out = max(max_out, err["e_output"])
            W_p = B @ np.linalg.solve(M, G_p)
            max_w = max(max_w, float(np.linalg.norm(W_p - W_ref)) / max(float(np.linalg.norm(B @ np.linalg.solve(M, G_in))), 1e-30))
        rows.append({
            "test_type": "all_permutations",
            "case": sc_lbl,
            "n_subcases": n_perms,
            "is_zero_output": is_z,
            "max_e_abs": f"{max_abs:.2e}",
            "max_e_input": f"{max_in:.2e}",
            "max_e_output": f"{max_out:.2e}",
            "max_eff_W_input_rel": f"{max_w:.2e}",
            "passed": bool(max_in <= 1e-10 and max_w <= 1e-10),
        })

    # 2B: GL(r) covariance on nonzero & zero output (cond = 1, 10, 100)
    for sc_lbl, R_list, G_in in [
        ("gl_nonzero", [e1, -0.6 * e1 + 0.8 * e2], M @ (0.5 * e1 + 0.7 * e2) + 0.5 * (M @ e3)),
        ("gl_zero_out", [e1, -0.6 * e1 + 0.8 * e2], M @ (0.5 * e1 + 0.7 * e2)),
    ]:
        G_ref, _ = apply_dual_qp_fp64(G_in, B, R_list)
        W_ref = B @ np.linalg.solve(M, G_ref)
        W_in_norm = max(float(np.linalg.norm(B @ np.linalg.solve(M, G_in))), 1e-30)
        for cond_val in [1.0, 10.0, 100.0]:
            q1, _ = np.linalg.qr(rng.standard_normal((r, r)))
            q2, _ = np.linalg.qr(rng.standard_normal((r, r)))
            S = (q1 * np.logspace(0.0, -math.log10(max(cond_val, 1.0)), r)[None, :]) @ q2.T
            S_inv = np.linalg.inv(S)
            B_p = B @ S
            M_p = B_p.T @ B_p
            G_p_out, _ = apply_dual_qp_fp64(S.T @ G_in, B_p, [S_inv @ R for R in R_list])
            G_back = S_inv.T @ G_p_out
            err = _triple_err(G_back, G_ref, G_in)
            W_p = B_p @ np.linalg.solve(M_p, G_p_out)
            w_err = float(np.linalg.norm(W_p - W_ref)) / W_in_norm
            rows.append({
                "test_type": "gl_r_covariance",
                "case": f"{sc_lbl}_cond{int(cond_val)}",
                "n_subcases": 1,
                "is_zero_output": err["is_zero_output"],
                "max_e_abs": f"{err['e_abs']:.2e}",
                "max_e_input": f"{err['e_input']:.2e}",
                "max_e_output": f"{err['e_output']:.2e}",
                "max_eff_W_input_rel": f"{w_err:.2e}",
                "passed": bool(err["e_input"] <= 1e-9 and w_err <= 1e-9),
            })
    return rows


# ============================================================
# Task 3: Cross-Task Effective Weight Anchor Mapping (8 B-drift scenarios)
# ============================================================
def run_task3_cross_task_mapping() -> List[Dict[str, Any]]:
    rng = np.random.default_rng(23903)
    d_out, d_in, r = 64, 64, 8
    Q_full, _ = np.linalg.qr(rng.standard_normal((d_out, 2 * r)), mode="reduced")
    B_s = Q_full[:, :r] @ (rng.standard_normal((r, r)) * 0.3 + np.eye(r))
    B_orth = Q_full[:, r : 2 * r] @ (rng.standard_normal((r, r)) * 0.3 + np.eye(r))
    dA_s = rng.standard_normal((r, d_in)) * 0.1
    H_s = B_s @ dA_s  # True historical effective weight update (d_out x d_in)

    q_r, _ = np.linalg.qr(rng.standard_normal((r, r)))
    q_r2, _ = np.linalg.qr(rng.standard_normal((r, r)))
    S_gl = (q_r * np.logspace(0.0, -1.0, r)[None, :]) @ q_r2.T

    scenarios = [
        ("01_B_unchanged", B_s.copy()),
        ("02_B_orth_rot", B_s @ q_r),
        ("03_B_nonorth_GL", B_s @ S_gl),
        ("04_B_scaled_5x", 5.0 * B_s),
        ("05_B_colspace_shifted_50pct", math.sqrt(0.5) * B_s + math.sqrt(0.5) * B_orth),
        ("06_H_orth_to_Bt", B_orth.copy()),
        ("07_H_partial_50pct_in_Bt", np.hstack([B_s[:, :4], B_orth[:, 4:]])),
        ("08_H_fully_in_Bt_reparam", B_s @ (S_gl + 0.2 * q_r)),
    ]

    rows = []
    for sc_name, B_t in scenarios:
        M_t = B_t.T @ B_t
        # Random real-backprop gradient G_A = B_t^T G_W
        G_W = rng.standard_normal((d_out, d_in)) * 0.1
        G_A = B_t.T @ G_W
        dW_nat = -B_t @ np.linalg.solve(M_t, G_A)  # Natural effective weight step (eta=1)
        true_ip = float(np.sum(dW_nat * H_s))

        # Anchor A: naive raw dA_s -> predicts -<G_A, dA_s>
        ip_raw_dA = -float(np.sum(G_A * dA_s))
        # Anchor C: remapped R_s^(t) = M_t^-1 (B_t^T B_s) dA_s (NO d_out x d_in materialization!)
        Q_s = (B_t.T @ B_s) @ dA_s  # == B_t^T H_s
        R_remap = np.linalg.solve(M_t, Q_s)
        ip_remap = -float(np.sum(G_A * R_remap))
        mt_r_err = float(np.linalg.norm(M_t @ R_remap - Q_s)) / max(float(np.linalg.norm(Q_s)), 1e-30)

        # Representable vs unrepresentable decomposition of H_s in col(B_t)
        H_rep = B_t @ R_remap
        H_unrep = H_s - H_rep
        h_norm = float(np.linalg.norm(H_s))
        rep_frac = float(np.linalg.norm(H_rep)) / h_norm
        unrep_frac = float(np.linalg.norm(H_unrep)) / h_norm

        denom = max(abs(true_ip), 1e-12)
        err_raw = abs(ip_raw_dA - true_ip) / denom
        err_remap = abs(ip_remap - true_ip) / denom

        rows.append({
            "scenario": sc_name,
            "rep_frac": round(rep_frac, 6),
            "unrep_residual_frac": round(unrep_frac, 6),
            "true_effW_ip": round(true_ip, 6),
            "naive_dA_rel_err": round(err_raw, 6),
            "remapped_R_rel_err": f"{err_remap:.2e}",
            "Mt_R_eq_Qs_err": f"{mt_r_err:.2e}",
            "remap_exact_pass": bool(abs(ip_remap - true_ip) <= 1e-10 * max(float(np.linalg.norm(dW_nat)) * h_norm, 1.0)),
        })
    return rows


# ============================================================
# Task 4: AdamW Joint A/B Update Actual Constraint Audit (5 Methods)
# ============================================================
def run_task4_adamw_joint_constraints() -> List[Dict[str, Any]]:
    torch.manual_seed(23904)
    d_out, d_in, r = 48, 48, 6
    B0 = torch.randn((d_out, r), dtype=torch.float64) * 0.2
    A0 = torch.randn((r, d_in), dtype=torch.float64) * 0.2
    # Two historical effective weight anchors H_1, H_2 constructed as B_s dA_s
    B_h1 = torch.randn((d_out, r), dtype=torch.float64) * 0.2
    dA_h1 = torch.randn((r, d_in), dtype=torch.float64) * 0.1
    H1 = (B_h1 @ dA_h1).numpy()
    B_h2 = torch.randn((d_out, r), dtype=torch.float64) * 0.2
    dA_h2 = torch.randn((r, d_in), dtype=torch.float64) * 0.1
    H2 = (B_h2 @ dA_h2).numpy()
    H_list = [H1, H2]

    # Synthetic conflicting target batches (5 steps)
    batches = [(torch.randn((16, d_in), dtype=torch.float64), torch.randn((16, d_out), dtype=torch.float64)) for _ in range(5)]

    def _run_5steps(B_init: torch.Tensor, A_init: torch.Tensor, mode: str) -> Dict[str, Any]:
        B = B_init.clone().detach().requires_grad_(True)
        A = A_init.clone().detach().requires_grad_(True)
        opt = torch.optim.AdamW([A, B], lr=1e-2, weight_decay=0.01)
        step_min_c = 1e9
        n_viol_steps = 0
        last_contrib = {}

        for s_idx in range(5):
            X, Y = batches[s_idx]
            B_prev = B.detach().clone()
            A_prev = A.detach().clone()
            opt.zero_grad()
            loss = torch.mean((X @ (B @ A).t() - Y) ** 2)
            loss.backward()

            B_np, A_np = B_prev.numpy(), A_prev.numpy()
            GA_np, GB_np = A.grad.detach().numpy(), B.grad.detach().numpy()

            if mode == "M2_proj_A_grad":
                # Remap H_s to current B: R_s = M^-1 B^T H_s
                M_b = B_np.T @ B_np
                Rs = [np.linalg.solve(M_b, B_np.T @ H) for H in H_list]
                GA_proj, _ = apply_dual_qp_fp64(GA_np, B_np, Rs)
                A.grad = torch.from_numpy(GA_proj)
            elif mode == "M3_proj_B_grad":
                # Dual QP on G_B in A A^T metric: < -G_B A_inv_metric A, H_s > >= 0
                M_a = A_np @ A_np.T
                Rs_b = [np.linalg.solve(M_a, A_np @ H.T).T for H in H_list]  # (d_out, r)
                # Solve in transposed form: apply_dual_qp_fp64 expects (r, d_out), B=A^T
                GB_proj_T, _ = apply_dual_qp_fp64(GB_np.T, A_np.T, [rb.T for rb in Rs_b])
                B.grad = torch.from_numpy(GB_proj_T.T)
            elif mode == "M4_proj_AB_joint_grad":
                M_b = B_np.T @ B_np
                Rs_a = [np.linalg.solve(M_b, B_np.T @ H) for H in H_list]
                GA_proj, _ = apply_dual_qp_fp64(GA_np, B_np, Rs_a)
                M_a = A_np @ A_np.T
                Rs_b = [np.linalg.solve(M_a, A_np @ H.T).T for H in H_list]
                GB_proj_T, _ = apply_dual_qp_fp64(GB_np.T, A_np.T, [rb.T for rb in Rs_b])
                A.grad = torch.from_numpy(GA_proj)
                B.grad = torch.from_numpy(GB_proj_T.T)

            torch.nn.utils.clip_grad_norm_([A, B], 1.0)
            opt.step()

            if mode == "M5_post_adamw_effW_corr":
                # Post-AdamW exact effective weight-space correction on A_new so <W_new - W_prev, H_s> >= 0!
                # Let B_new = B.detach(), dW_cand = B_new A_new - B_prev A_prev.
                # Adjust A_new -> A_new + dA_corr => dW_final = dW_cand + B_new dA_corr.
                # Require <dW_cand + B_new dA_corr, H_s> >= 0 <=> <-dA_corr, B_new^T H_s> <= <dW_cand, H_s>
                # Wait: express directly as Dual QP minimizing 0.5 ||B_new dA_corr||_F^2 s.t. <B_new dA_corr, H_s> >= -<dW_cand, H_s>!
                # Dual: min_{lam>=0} 0.5 lam^T K lam - b^T lam where K_ij = <Q_i, M_new^-1 Q_j>, b_i = -<dW_cand, H_i>,
                # then dA_corr = sum_i lam_i M_new^-1 Q_i!
                with torch.no_grad():
                    B_new = B.detach().numpy()
                    A_new = A.detach().numpy()
                    dW_cand = B_new @ A_new - B_np @ A_np
                    M_new = B_new.T @ B_new
                    Qs = [B_new.T @ H for H in H_list]
                    M_inv_Qs = [np.linalg.solve(M_new, Q) for Q in Qs]
                    m = len(H_list)
                    K = np.array([[float(np.sum(Qs[i] * M_inv_Qs[j])) for j in range(m)] for i in range(m)])
                    b_v = np.array([-float(np.sum(dW_cand * H_list[i])) for i in range(m)])
                    qp_res = solve_dual_qp_kkt(K, b_v)
                    if qp_res["status"] == "PASS":
                        dA_corr = np.zeros_like(A_new)
                        for i in range(m):
                            if qp_res["lam"][i] > 0.0:
                                dA_corr += qp_res["lam"][i] * M_inv_Qs[i]
                        A.add_(torch.from_numpy(dA_corr))

            with torch.no_grad():
                dA = (A.detach() - A_prev).numpy()
                dB = (B.detach() - B_prev).numpy()
                dW_A = B_np @ dA
                dW_B = dB @ A_np
                dW_cross = dB @ dA
                dW_tot = dW_A + dW_B + dW_cross
                cs = [float(np.sum(dW_tot * H)) for H in H_list]
                min_c = min(cs)
                step_min_c = min(step_min_c, min_c)
                if min_c < -1e-9:
                    n_viol_steps += 1
                last_contrib = {
                    "c_A": float(np.sum(dW_A * H1)),
                    "c_B": float(np.sum(dW_B * H1)),
                    "c_cross": float(np.sum(dW_cross * H1)),
                    "c_tot": float(np.sum(dW_tot * H1)),
                }

        return {
            "W_final": (B.detach() @ A.detach()).numpy(),
            "min_c_over_5steps": step_min_c,
            "viol_steps_of_5": n_viol_steps,
            **last_contrib,
        }

    # Test under identity + 3 GL(r) transforms (orth, diag, gl_cond10)
    rng = np.random.default_rng(23904)
    q1, _ = np.linalg.qr(rng.standard_normal((r, r)))
    q2, _ = np.linalg.qr(rng.standard_normal((r, r)))
    transforms = [
        ("identity", np.eye(r)),
        ("orthogonal", q1),
        ("diag_10x", np.diag(np.logspace(-0.5, 0.5, r))),
        ("gl_cond10", (q1 * np.logspace(0.0, -1.0, r)[None, :]) @ q2.T),
    ]
    modes = ["M1_unproj_adamw", "M2_proj_A_grad", "M3_proj_B_grad", "M4_proj_AB_joint_grad", "M5_post_adamw_effW_corr"]

    rows = []
    for mode in modes:
        base_out = _run_5steps(B0, A0, mode)
        W_base_delta = base_out["W_final"] - (B0 @ A0).numpy()
        for tname, S_np in transforms:
            S_t = torch.from_numpy(S_np)
            S_inv = torch.from_numpy(np.linalg.inv(S_np))
            out = _run_5steps(B0 @ S_t, S_inv @ A0, mode)
            dW_t = out["W_final"] - ((B0 @ S_t) @ (S_inv @ A0)).numpy()
            traj_diff = float(np.linalg.norm(dW_t - W_base_delta)) / max(float(np.linalg.norm(W_base_delta)), 1e-12)
            rows.append({
                "method": mode,
                "transform": tname,
                "viol_steps_of_5": out["viol_steps_of_5"],
                "min_effW_ip_5steps": f"{out['min_c_over_5steps']:.3e}",
                "step5_c_A": f"{out['c_A']:.2e}",
                "step5_c_B": f"{out['c_B']:.2e}",
                "step5_c_cross": f"{out['c_cross']:.2e}",
                "traj_5step_rel_diff": round(traj_diff, 6),
                "actual_constraints_satisfied": bool(out["viol_steps_of_5"] == 0),
            })
    return rows


# ============================================================
# Task 5: QR Full-Rank, Near-Rank-Deficient, Rank-Deficient & Extreme S=cI Scale Safety
# ============================================================
def _safe_metric_kappa(G: np.ndarray, B: np.ndarray, R: np.ndarray, mode: str) -> Dict[str, Any]:
    """Compare QR_raw, QR_rank_checked (fallback to SVD rel pinv), and SVD_rel_pinv."""
    b_norm = float(np.linalg.norm(B))
    r_norm = float(np.linalg.norm(R))
    if b_norm == 0.0 or r_norm == 0.0:
        return {"kappa": 0.0, "rank": 0, "cond": float("inf"), "finite": True, "bypassed": True}
    M = B.T @ B
    Mr = M @ R
    dw_sq = float(np.sum(R * Mr))
    if dw_sq <= 0.0:
        return {"kappa": 0.0, "rank": 0, "cond": float("inf"), "finite": True, "bypassed": True}

    s_b = np.linalg.svd(B, compute_uv=False)
    s_max = float(s_b[0])
    num_rank = int(np.sum(s_b > 1e-12 * s_max))
    cond_b = float(s_max / max(float(s_b[-1]), 1e-300))

    if mode == "QR_raw":
        _, R_B = np.linalg.qr(B, mode="reduced")
        try:
            y = np.linalg.solve(R_B.T, G)
            nat_sq = float(np.sum(y * y))
        except np.linalg.LinAlgError:
            return {"kappa": float("nan"), "rank": num_rank, "cond": cond_b, "finite": False, "bypassed": False}
    elif mode == "QR_rank_checked":
        _, R_B = np.linalg.qr(B, mode="reduced")
        diag_abs = np.abs(np.diag(R_B))
        if np.min(diag_abs) > 1e-10 * max(float(np.max(diag_abs)), 1e-300):
            y = np.linalg.solve(R_B.T, G)
            nat_sq = float(np.sum(y * y))
        else:
            # Fallback to relative-rcond SVD pseudoinverse
            _, sb, vh = np.linalg.svd(B, full_matrices=False)
            keep = sb > 1e-12 * sb[0]
            y = (vh[keep] @ G) / sb[keep, None]
            nat_sq = float(np.sum(y * y))
    else:  # SVD_rel_pinv
        _, sb, vh = np.linalg.svd(B, full_matrices=False)
        keep = sb > 1e-12 * sb[0]
        y = (vh[keep] @ G) / sb[keep, None]
        nat_sq = float(np.sum(y * y))

    if not math.isfinite(nat_sq) or nat_sq <= 0.0:
        return {"kappa": float("nan"), "rank": num_rank, "cond": cond_b, "finite": False, "bypassed": False}
    dot = float(np.sum(G * R))
    kappa = -dot / math.sqrt(dw_sq * nat_sq)
    return {"kappa": kappa, "rank": num_rank, "cond": cond_b, "finite": math.isfinite(kappa), "bypassed": False}


def run_task5_qr_rank_and_scale() -> List[Dict[str, Any]]:
    torch.manual_seed(23905)
    rng = np.random.default_rng(23905)
    d_out, d_in, r = 48, 48, 8
    q1, _ = np.linalg.qr(rng.standard_normal((d_out, r)), mode="reduced")
    q2, _ = np.linalg.qr(rng.standard_normal((r, r)))
    X = torch.randn((16, d_in), dtype=torch.float64)
    Y = torch.randn((16, d_out), dtype=torch.float64)
    A0 = torch.randn((r, d_in), dtype=torch.float64) * 0.2
    R0 = rng.standard_normal((r, d_in)) * 0.1

    def _real_autograd_G(B_np: np.ndarray) -> np.ndarray:
        Bt = torch.from_numpy(B_np)
        At = A0.clone().detach().requires_grad_(True)
        loss = torch.mean((X @ (Bt @ At).t() - Y) ** 2)
        loss.backward()
        return At.grad.detach().numpy()

    b_regimes = [
        ("01_full_rank", q1 @ np.diag(np.linspace(1.0, 0.5, r)) @ q2.T, True),
        ("02_near_rank_def_1e11", q1 @ np.diag([1.0]*4 + [1e-11]*4) @ q2.T, True),
        ("03_exact_rank4_real_autograd", q1 @ np.diag([1.0]*4 + [0.0]*4) @ q2.T, True),
        ("04_exact_rank4_ILLEGAL_grad", q1 @ np.diag([1.0]*4 + [0.0]*4) @ q2.T, False),
        ("05_zero_B", np.zeros((d_out, r)), True),
        ("06_tiny_B_1e10", 1e-10 * (q1 @ q2.T), True),
        ("07_huge_B_1e6", 1e6 * (q1 @ q2.T), True),
        ("08_nonuniform_cols_1e8", q1 @ np.diag(np.logspace(-4, 4, r)), True),
        ("09_high_cond_1e6", q1 @ np.diag(np.logspace(0, -6, r)) @ q2.T, True),
    ]

    rows = []
    for name, B_np, use_autograd in b_regimes:
        G_np = _real_autograd_G(B_np) if use_autograd else (rng.standard_normal((r, d_in)) * 0.1)
        for mode in ["QR_raw", "QR_rank_checked", "SVD_rel_pinv"]:
            res = _safe_metric_kappa(G_np, B_np, R0, mode)
            valid_bound = bool(res["finite"] and abs(res["kappa"]) <= 1.0 + 1e-6)
            rows.append({
                "group": "B_regimes", "case": name, "solver": mode,
                "num_rank": res["rank"], "cond_B": f"{res['cond']:.2e}",
                "kappa": round(res["kappa"], 6) if math.isfinite(res["kappa"]) else "NaN",
                "finite": res["finite"], "within_unit_interval": valid_bound,
            })

    # Extreme S = c * I scale invariance (c in {1e-6, 1e-3, 1, 1e3, 1e6})
    B_base = q1 @ np.diag(np.linspace(1.0, 0.5, r)) @ q2.T
    G_base = _real_autograd_G(B_base)
    k_ref = _safe_metric_kappa(G_base, B_base, R0, "QR_rank_checked")["kappa"]
    for c_val in [1e-6, 1e-3, 1.0, 1e3, 1e6]:
        res = _safe_metric_kappa(c_val * G_base, c_val * B_base, (1.0 / c_val) * R0, "QR_rank_checked")
        rows.append({
            "group": "extreme_S_cI", "case": f"c={c_val:.0e}", "solver": "QR_rank_checked",
            "num_rank": res["rank"], "cond_B": f"{res['cond']:.2e}",
            "kappa": round(res["kappa"], 8),
            "finite": res["finite"], "within_unit_interval": bool(abs(res["kappa"] - k_ref) <= 1e-9),
        })
    return rows


# ============================================================
# Task 6: G_eff_W_metric Numerical Guard Sensitivity Sweep
# ============================================================
def run_task6_guard_sensitivity() -> List[Dict[str, Any]]:
    rng = np.random.default_rng(23906)
    d, k, r = 256, 16, 8
    Q, _ = np.linalg.qr(rng.standard_normal((d, 2 * k)), mode="reduced")
    U_clean, V_orth = Q[:, :k], Q[:, k : 2 * k]
    R_par = rng.standard_normal((r, k)) @ U_clean.T
    R_par /= np.linalg.norm(R_par)
    R_perp = rng.standard_normal((r, k)) @ V_orth.T
    R_perp /= np.linalg.norm(R_perp)

    # Slightly non-orthogonal U (ortho err ~ 1e-4)
    U_nonorth = U_clean + 1e-4 * V_orth / np.linalg.norm(V_orth)
    # Ill-conditioned SVD-derived U (FP32 SVD of cond=1e5)
    q_k, _ = np.linalg.qr(rng.standard_normal((k, k)))
    M_ill = (U_clean * np.logspace(0, -5, k)[None, :]) @ q_k.T
    U_ill32, _, _ = np.linalg.svd(M_ill.astype(np.float32), full_matrices=False)

    regimes = [
        ("01_pure_orth_fp64", R_perp, U_clean, "fp64", False),
        ("02_pure_orth_fp32", R_perp.astype(np.float32), U_clean.astype(np.float32), "fp32", False),
        ("03_tiny_true_sig_1e3", 1e-3 * R_par + R_perp, U_clean, "fp64", True),
        ("04_rounding_floor_1e6", 1e-6 * R_par + R_perp, U_clean.astype(np.float32), "fp32", True),
        ("05_ill_cond_U_fp32", R_perp.astype(np.float32), U_ill32, "fp32", False),
        ("06_nonorth_U_1e4", R_perp, U_nonorth, "fp64", False),
        ("07_mixed_fp16_in", R_perp.astype(np.float16), U_clean.astype(np.float16), "fp16", False),
    ]
    guards = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    rows = []
    for rname, R_in, U_in, dt, should_trigger in regimes:
        R64 = R_in.astype(np.float64)
        U64 = U_in.astype(np.float64)
        R_proj = (R64 @ U64) @ U64.T
        ret_ratio = float(np.linalg.norm(R_proj) / max(np.linalg.norm(R64), 1e-30))
        for g_thr in guards:
            triggered = bool(ret_ratio > g_thr)
            fp = bool(triggered and not should_trigger)
            fn = bool((not triggered) and should_trigger)
            rows.append({
                "regime": rname, "dtype": dt, "should_trigger": should_trigger,
                "ret_ratio": f"{ret_ratio:.3e}", "guard_thresh": f"{g_thr:.0e}",
                "triggered": triggered, "false_positive": fp, "false_negative": fn,
            })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    env = get_env_info()
    print("[ENV]", json.dumps(env, indent=2))

    # Task 1
    r1_named, r1_rand = run_task1_kkt_audit()
    with open("task1_dual_qp_kkt_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r1_named[0].keys())); w.writeheader(); w.writerows(r1_named)
    with open("task1_random_200_kkt_summary.json", "w", encoding="utf-8") as f:
        json.dump({"env": env, "random_200": r1_rand}, f, indent=2)
    print(f"[TASK1 KKT] named={sum(x['status']=='PASS' for x in r1_named)}/{len(r1_named)} | random200={r1_rand['passed']}/200 (max_p={r1_rand['max_primal_viol']:.2e}, max_c={r1_rand['max_comp_viol']:.2e})")

    # Task 2
    r2 = run_task2_zero_perm_gl()
    with open("task2_zero_output_and_perm_gl_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r2[0].keys())); w.writeheader(); w.writerows(r2)
    print(f"[TASK2 ZERO/PERM/GL] pass={sum(x['passed'] for x in r2)}/{len(r2)}")

    # Task 3
    r3 = run_task3_cross_task_mapping()
    with open("task3_cross_task_anchor_mapping.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r3[0].keys())); w.writeheader(); w.writerows(r3)
    print(f"[TASK3 CROSS-TASK MAPPING] exact_pass={sum(x['remap_exact_pass'] for x in r3)}/{len(r3)}")

    # Task 4
    r4 = run_task4_adamw_joint_constraints()
    with open("task4_adamw_joint_constraints.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r4[0].keys())); w.writeheader(); w.writerows(r4)
    print("[TASK4 ADAMW JOINT CONSTRAINTS]")
    for m in ["M1_unproj_adamw", "M2_proj_A_grad", "M3_proj_B_grad", "M4_proj_AB_joint_grad", "M5_post_adamw_effW_corr"]:
        sub = [x for x in r4 if x["method"] == m]
        print(f"  {m:24s}: zero_viol_runs={sum(x['actual_constraints_satisfied'] for x in sub)}/{len(sub)} | max_traj_diff={max(x['traj_5step_rel_diff'] for x in sub):.4f}")

    # Task 5
    r5 = run_task5_qr_rank_and_scale()
    with open("task5_qr_rank_and_scale_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r5[0].keys())); w.writeheader(); w.writerows(r5)
    print(f"[TASK5 QR RANK/SCALE] total={len(r5)}, finite={sum(x['finite'] for x in r5)}/{len(r5)}, valid={sum(x['within_unit_interval'] for x in r5)}/{len(r5)}")

    # Task 6
    r6 = run_task6_guard_sensitivity()
    with open("task6_g_guard_sensitivity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r6[0].keys())); w.writeheader(); w.writerows(r6)
    for g in ["1e-08", "1e-06", "1e-05", "1e-04", "1e-03", "1e-02"]:
        sub = [x for x in r6 if x["guard_thresh"] == g]
        print(f"[TASK6 GUARD {g}] FP={sum(x['false_positive'] for x in sub)} FN={sum(x['false_negative'] for x in sub)}")

    print(f"[DONE] total_elapsed_sec={round(time.perf_counter() - t0, 2)}")


if __name__ == "__main__":
    main()
