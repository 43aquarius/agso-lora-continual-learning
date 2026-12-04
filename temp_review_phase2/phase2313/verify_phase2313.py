#!/usr/bin/env python3
"""
Phase 2.3.13 — Final Gate Reconciliation and AdamW State Audit (CPU-only).
Covers:
  - Task 1: Deep-dive on the exact 2 L-BFGS-B reference-fail cases from Phase 2.3.12's
            200 random PSD QP problems (full K, b, lambdas, objectives, raw+normalized KKT,
            SLSQP, L-BFGS-B, independent Lawson-Hanson NNLS / exact active-set verification).
  - Task 2: Complete recursive AdamW state rollback verification across 6 failure scenarios
            (both amsgrad=False and amsgrad=True so step, exp_avg, exp_avg_sq, max_exp_avg_sq
            and every key on BOTH A and B of failing AND committed modules are bit-exact verified).
  - Task 3: Per-module A/B scale drift diagnosis on seed=2026 / shifting_data / std_cond_mixed_angles
            (individual A_norm, B_norm, AB_ratio, W_eff_norm, cand_norm, corr_norm, corr_ratio,
            per-module fixed_eval_loss across all 4 LoRA modules & 200 steps).
"""

import copy
import csv
import itertools
import json
import math
import platform
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy
import scipy.optimize as sp_opt
import torch

EPS_FP64 = float(np.finfo(np.float64).eps)
UNDERFLOW_FLOOR = 1e-300


def get_env_info() -> Dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": "NONE (CPU)",
        "eps_fp64": EPS_FP64,
    }


# ============================================================
# Core Dual QP Solver (Unchanged from Phase 2.3.12)
# ============================================================
def solve_dual_qp_kkt_strict(
    K_raw: np.ndarray,
    b_raw: np.ndarray,
    sym_tol: float = 1e-8,
    psd_tol: float = 1e-10,
    kkt_tol: float = 1e-8,
) -> Dict[str, Any]:
    K = np.asarray(K_raw, dtype=np.float64)
    b = np.asarray(b_raw, dtype=np.float64).reshape(-1)
    m = len(b)

    if K.shape != (m, m) or not np.all(np.isfinite(K)) or not np.all(np.isfinite(b)):
        return {"status": "FAIL_NUMERICAL", "lam": np.zeros(m), "min_eig": float("nan"), "obj": float("nan")}

    scale_K = float(np.max(np.abs(K))) if m > 0 else 0.0
    raw_sym_err = float(np.max(np.abs(K - K.T))) if m > 0 else 0.0
    if scale_K > 0.0 and raw_sym_err > sym_tol * scale_K:
        return {"status": "FAIL_NUMERICAL", "lam": np.zeros(m), "min_eig": float("nan"), "obj": float("nan")}

    K_sym = 0.5 * (K + K.T)
    eigs = np.linalg.eigvalsh(K_sym) if m > 0 else np.array([0.0])
    min_eig = float(np.min(eigs))
    max_eig = float(np.max(eigs))
    if min_eig < -psd_tol * max(abs(max_eig), UNDERFLOW_FLOOR):
        return {"status": "FAIL_NON_PSD", "lam": np.zeros(m), "min_eig": min_eig, "max_eig": max_eig, "obj": float("nan")}

    scale_b = float(np.linalg.norm(b))
    if scale_K <= UNDERFLOW_FLOOR:
        if np.all(b <= 0.0):
            return {"status": "PASS_FEASIBLE", "lam": np.zeros(m), "min_eig": min_eig, "max_eig": max_eig, "obj": 0.0}
        return {"status": "FAIL_INFEASIBLE", "lam": np.zeros(m), "min_eig": min_eig, "max_eig": max_eig, "obj": float("nan")}

    b_scale_eff = max(scale_b, UNDERFLOW_FLOOR)
    K_u = K_sym / scale_K
    b_u = b / b_scale_eff

    candidates: List[np.ndarray] = [np.zeros(m, dtype=np.float64)]
    for sz in range(1, m + 1):
        for S in itertools.combinations(range(m), sz):
            idx = list(S)
            try:
                lam_S, _, _, _ = np.linalg.lstsq(K_u[np.ix_(idx, idx)], b_u[idx], rcond=1e-12)
            except np.linalg.LinAlgError:
                continue
            if np.all(np.isfinite(lam_S)) and np.all(lam_S >= -1e-9 * max(1.0, float(np.linalg.norm(lam_S)))):
                lam_full = np.zeros(m, dtype=np.float64)
                lam_full[idx] = np.maximum(lam_S, 0.0)
                candidates.append(lam_full)

    best_lam_u = None
    best_obj_u = float("inf")
    for lam_u in candidates:
        grad_u = K_u @ lam_u - b_u
        lam_norm_u = float(np.linalg.norm(lam_u))
        scale_g_u = max(1.0, lam_norm_u)
        if (
            float(max(0.0, np.max(-lam_u))) <= 1e-9 * scale_g_u
            and float(max(0.0, np.max(-grad_u))) <= kkt_tol * scale_g_u
            and float(np.max(np.abs(lam_u * grad_u))) <= kkt_tol * scale_g_u * max(1.0, lam_norm_u)
        ):
            obj_u = float(0.5 * lam_u @ (K_u @ lam_u) - b_u @ lam_u)
            if best_lam_u is None or obj_u < best_obj_u - 1e-13 * max(1.0, abs(best_obj_u)):
                best_obj_u = obj_u
                best_lam_u = lam_u

    if best_lam_u is None:
        return {"status": "FAIL_INFEASIBLE", "lam": np.zeros(m), "min_eig": min_eig, "max_eig": max_eig, "obj": float("nan")}

    lam_real = best_lam_u * (b_scale_eff / scale_K)
    obj_real = float(0.5 * lam_real @ (K_sym @ lam_real) - b @ lam_real)
    return {"status": "PASS_FEASIBLE", "lam": lam_real, "min_eig": min_eig, "max_eig": max_eig, "obj": obj_real}


def _kkt_detailed(K_sym: np.ndarray, b: np.ndarray, lam: np.ndarray, tol: float = 1e-6) -> Dict[str, Any]:
    if not np.all(np.isfinite(lam)):
        return {
            "kkt_ok": False, "obj": float("nan"),
            "dual_viol_raw": float("inf"), "primal_viol_raw": float("inf"), "comp_viol_raw": float("inf"),
            "dual_viol_norm": float("inf"), "primal_viol_norm": float("inf"), "comp_viol_norm": float("inf"),
        }
    grad = K_sym @ lam - b
    scale_K = float(np.max(np.abs(K_sym)))
    scale_b = float(np.linalg.norm(b))
    lam_norm = float(np.linalg.norm(lam))
    scale_grad = max(scale_b, scale_K * lam_norm, UNDERFLOW_FLOOR)
    scale_lam = max(lam_norm, scale_b / max(scale_K, UNDERFLOW_FLOOR), UNDERFLOW_FLOOR)

    dual_raw = float(max(0.0, np.max(-lam)))
    primal_raw = float(max(0.0, np.max(-grad)))
    comp_raw = float(np.max(np.abs(lam * grad)))

    dual_norm = dual_raw / scale_lam
    primal_norm = primal_raw / scale_grad
    comp_norm = comp_raw / (scale_grad * scale_lam)
    obj = float(0.5 * lam @ (K_sym @ lam) - b @ lam)
    kkt_ok = bool(dual_norm <= 1e-7 and primal_norm <= tol and comp_norm <= tol)
    return {
        "kkt_ok": kkt_ok,
        "obj": obj,
        "dual_viol_raw": dual_raw,
        "primal_viol_raw": primal_raw,
        "comp_viol_raw": comp_raw,
        "dual_viol_norm": dual_norm,
        "primal_viol_norm": primal_norm,
        "comp_viol_norm": comp_norm,
    }


def _scipy_ref(K_sym: np.ndarray, b: np.ndarray, method: str) -> Dict[str, Any]:
    m = len(b)
    scale_K = float(np.max(np.abs(K_sym)))
    scale_b = float(np.linalg.norm(b))
    if scale_K > UNDERFLOW_FLOOR and scale_b > UNDERFLOW_FLOOR:
        K_in, b_in, lam_factor = K_sym / scale_K, b / scale_b, scale_b / scale_K
    else:
        K_in, b_in, lam_factor = K_sym, b, 1.0

    opts = {"ftol": 1e-14, "maxiter": 1000} if method == "SLSQP" else {"ftol": 1e-15, "gtol": 1e-13, "maxiter": 2000}
    res = sp_opt.minimize(
        lambda x: float(0.5 * x @ (K_in @ x) - b_in @ x),
        np.zeros(m),
        jac=lambda x: K_in @ x - b_in,
        method=method,
        bounds=[(0.0, None)] * m,
        options=opts,
    )
    lam_orig = np.asarray(res.x, dtype=np.float64) * lam_factor
    kkt = _kkt_detailed(K_sym, b, lam_orig)
    ok = bool(res.success and np.all(np.isfinite(lam_orig)) and kkt["kkt_ok"])
    return {
        "solver": method,
        "success": bool(res.success),
        "message": str(res.message),
        "lam": lam_orig.tolist(),
        "status": "REFERENCE_PASS" if ok else "REFERENCE_SOLVER_FAIL",
        **kkt,
    }


def _indep_nnls_and_exact_active_set(K_sym: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    """
    Independent third reference solver:
      1) Lawson-Hanson finite-step NNLS via eigendecomposition K = Q diag(d) Q^T:
         min_{lam >= 0} 0.5 ||D^{1/2} Q^T lam - D^{-1/2} Q^T b||_2^2
      2) Independent scipy.linalg.solve exact active-set enumeration over all 2^m subsets.
    """
    m = len(b)
    eigs, Q = np.linalg.eigh(K_sym)
    max_eig = float(np.max(eigs))
    pos = eigs > 1e-13 * max(max_eig, UNDERFLOW_FLOOR)
    A_nnls = np.sqrt(eigs[pos])[:, None] * Q[:, pos].T
    y_nnls = (Q[:, pos].T @ b) / np.sqrt(eigs[pos])
    lam_nnls, _ = sp_opt.nnls(A_nnls, y_nnls)
    kkt_nnls = _kkt_detailed(K_sym, b, lam_nnls)

    # Independent exact subset solve using scipy.linalg.lstsq (gelsd)
    best_lam_as = None
    best_obj_as = float("inf")
    for sz in range(0, m + 1):
        for S in itertools.combinations(range(m), sz):
            lam_c = np.zeros(m, dtype=np.float64)
            if sz > 0:
                idx = list(S)
                lam_S, _, _, _ = scipy.linalg.lstsq(K_sym[np.ix_(idx, idx)], b[idx], lapack_driver="gelsd")
                if not np.all(np.isfinite(lam_S)) or np.any(lam_S < -1e-9 * max(1.0, float(np.linalg.norm(lam_S)))):
                    continue
                lam_c[idx] = np.maximum(lam_S, 0.0)
            kkt_c = _kkt_detailed(K_sym, b, lam_c, tol=1e-7)
            if kkt_c["kkt_ok"] and (best_lam_as is None or kkt_c["obj"] < best_obj_as):
                best_obj_as = kkt_c["obj"]
                best_lam_as = lam_c

    kkt_as = _kkt_detailed(K_sym, b, best_lam_as) if best_lam_as is not None else {"kkt_ok": False, "obj": float("nan")}
    return {
        "nnls_lam": lam_nnls.tolist(),
        "nnls_kkt": kkt_nnls,
        "exact_active_set_lam": best_lam_as.tolist() if best_lam_as is not None else None,
        "exact_active_set_kkt": kkt_as,
    }


# ============================================================
# Task 1: Replay Phase 2.3.12's 200 Random PSD Problems & Isolate the 2 L-BFGS-B Failures
# ============================================================
def run_task1_qp_two_cases() -> Dict[str, Any]:
    rng = np.random.default_rng(23122)
    failed_cases = []
    summary = {"n_total": 200, "ours_pass": 0, "slsqp_pass": 0, "lbfgsb_pass": 0, "strict_and_pass": 0}

    for idx in range(200):
        m = [1, 2, 3, 4][idx % 4]
        B_r = rng.standard_normal((24, 6)) * 0.2
        M_r = B_r.T @ B_r
        Rs = [rng.standard_normal((6, 24)) * 0.1 for _ in range(m)]
        is_deg = False
        deg_type = "regular"
        if idx % 5 == 0 and m >= 2:
            is_deg = True
            if idx % 10 == 0:
                deg_type = "exact_singular"
                Rs[-1] = Rs[0] * (1.0 if idx % 20 == 0 else -1.0)
            else:
                deg_type = "near_singular_1e8"
                Rs[-1] = Rs[0] + 1e-8 * rng.standard_normal((6, 24)) * 0.1
        G_r = rng.standard_normal((6, 24)) * 0.1
        K = 0.5 * np.array([[float(np.sum(Rs[i] * (M_r @ Rs[j]))) for j in range(m)] for i in range(m)])
        K = K + K.T
        b = np.array([float(np.sum(G_r * Rs[i])) for i in range(m)])

        ours = solve_dual_qp_kkt_strict(K, b)
        ours_kkt = _kkt_detailed(K, b, ours["lam"])
        ref_s = _scipy_ref(K, b, "SLSQP")
        ref_l = _scipy_ref(K, b, "L-BFGS-B")

        if ours["status"] == "PASS_FEASIBLE":
            summary["ours_pass"] += 1
        if ref_s["status"] == "REFERENCE_PASS":
            summary["slsqp_pass"] += 1
        if ref_l["status"] == "REFERENCE_PASS":
            summary["lbfgsb_pass"] += 1

        if ref_s["status"] == "REFERENCE_PASS" and ref_l["status"] == "REFERENCE_PASS":
            summary["strict_and_pass"] += 1
        else:
            eigs = np.linalg.eigvalsh(K)
            indep_psd = bool(float(np.min(eigs)) >= -1e-10 * max(abs(float(np.max(eigs))), UNDERFLOW_FLOOR))
            third = _indep_nnls_and_exact_active_set(K, b)
            # Compare ours vs SLSQP vs NNLS vs Exact Active Set
            obj_scale = max(abs(ours["obj"]), abs(ref_s["obj"]), UNDERFLOW_FLOOR)
            diff_os = abs(ours["obj"] - ref_s["obj"]) / obj_scale
            diff_on = abs(ours["obj"] - third["nnls_kkt"]["obj"]) / obj_scale
            diff_oa = abs(ours["obj"] - third["exact_active_set_kkt"]["obj"]) / obj_scale
            confirmed = bool(
                indep_psd
                and ours["status"] == "PASS_FEASIBLE"
                and ours_kkt["kkt_ok"]
                and ref_s["status"] == "REFERENCE_PASS"
                and third["nnls_kkt"]["kkt_ok"]
                and third["exact_active_set_kkt"]["kkt_ok"]
                and diff_os <= 1e-6
                and diff_on <= 1e-6
                and diff_oa <= 1e-6
            )
            classification = "REFERENCE_SOLVER_LIMITATION" if confirmed else "UNRESOLVED"
            failed_cases.append({
                "idx": idx,
                "m": m,
                "deg_type": deg_type,
                "K": K.tolist(),
                "b": b.tolist(),
                "eigs_K": eigs.tolist(),
                "indep_psd": indep_psd,
                "ours": {"status": ours["status"], "lam": ours["lam"].tolist(), **ours_kkt},
                "slsqp": ref_s,
                "lbfgsb": ref_l,
                "third_ref_nnls_and_exact_as": third,
                "rel_obj_diff_ours_vs_slsqp": diff_os,
                "rel_obj_diff_ours_vs_nnls": diff_on,
                "rel_obj_diff_ours_vs_exact_as": diff_oa,
                "classification": classification,
            })

    return {"summary": summary, "lbfgsb_failed_cases": failed_cases}


# ============================================================
# Task 2: Complete Recursive AdamW State Rollback Audit
# ============================================================
def recursive_state_equal(a: Any, b: Any, path: str = "root") -> Tuple[bool, str]:
    if type(a) is not type(b):
        return False, f"{path}: type mismatch ({type(a).__name__} vs {type(b).__name__})"
    if isinstance(a, torch.Tensor):
        if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
            return False, f"{path}: tensor meta mismatch"
        if not torch.equal(a, b):
            max_diff = float(torch.max(torch.abs(a - b)).item()) if a.numel() > 0 else 0.0
            return False, f"{path}: tensor values differ (max_diff={max_diff:.3e})"
        return True, "OK"
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False, f"{path}: dict keys mismatch ({set(a.keys())} vs {set(b.keys())})"
        for k in a:
            ok, msg = recursive_state_equal(a[k], b[k], f"{path}[{k!r}]")
            if not ok:
                return False, msg
        return True, "OK"
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return False, f"{path}: seq len mismatch ({len(a)} vs {len(b)})"
        for i, (x, y) in enumerate(zip(a, b)):
            ok, msg = recursive_state_equal(x, y, f"{path}[{i}]")
            if not ok:
                return False, msg
        return True, "OK"
    if a != b:
        return False, f"{path}: scalar mismatch ({a!r} vs {b!r})"
    return True, "OK"


def run_task2_full_adamw_rollback() -> List[Dict[str, Any]]:
    d_out, d_in, r = 20, 20, 4
    n_mod = 4
    scenarios = [
        ("01_first_module_fails", {0: "FAIL_INFEASIBLE"}),
        ("02_middle_module_fails", {1: "FAIL_INFEASIBLE"}),
        ("03_last_module_fails", {3: "FAIL_INFEASIBLE"}),
        ("04_multi_consecutive_fail", {1: "FAIL_INFEASIBLE", 2: "FAIL_INFEASIBLE"}),
        ("05_m5_qp_fail", {2: "FAIL_NON_PSD"}),
        ("06_postcheck_fail", {2: "FAIL_POSTCHECK"}),
    ]

    rows = []
    for amsgrad in [False, True]:
        for sc_name, fail_specs in scenarios:
            torch.manual_seed(23132)
            mods = [
                {
                    "id": f"layer_{8+i}.q_proj",
                    "B": torch.nn.Parameter(torch.randn(d_out, r, dtype=torch.float64) * 0.2),
                    "A": torch.nn.Parameter(torch.randn(r, d_in, dtype=torch.float64) * 0.2),
                }
                for i in range(n_mod)
            ]
            opt = torch.optim.AdamW([p for m in mods for p in (m["B"], m["A"])], lr=1e-2, amsgrad=amsgrad)
            X = torch.randn(8, d_in, dtype=torch.float64)
            Ys = [torch.randn(8, d_out, dtype=torch.float64) for _ in range(n_mod)]

            # Warm-up step 1 so step, exp_avg, exp_avg_sq, (and max_exp_avg_sq if amsgrad=True) exist
            for i, m in enumerate(mods):
                torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Ys[i]).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

            # Pre-step full snapshot of BOTH A and B parameters AND ALL optimizer state keys
            pre_B = [m["B"].detach().clone() for m in mods]
            pre_A = [m["A"].detach().clone() for m in mods]
            pre_state_B = [copy.deepcopy(opt.state[m["B"]]) for m in mods]
            pre_state_A = [copy.deepcopy(opt.state[m["A"]]) for m in mods]
            state_keys_verified = sorted(list(pre_state_A[0].keys()))

            # Step 2 candidate update
            for i, m in enumerate(mods):
                torch.nn.functional.mse_loss(X @ (m["B"] @ m["A"]).T, Ys[i]).backward()
            opt.step()

            # Capture exact post-step snapshot BEFORE any rollback to verify committed modules remain untouched!
            post_B = [m["B"].detach().clone() for m in mods]
            post_A = [m["A"].detach().clone() for m in mods]
            post_state_B = [copy.deepcopy(opt.state[m["B"]]) for m in mods]
            post_state_A = [copy.deepcopy(opt.state[m["A"]]) for m in mods]

            # Selective per-module rollback ONLY for failing modules
            for idx_fail in fail_specs:
                with torch.no_grad():
                    mods[idx_fail]["B"].copy_(pre_B[idx_fail])
                    mods[idx_fail]["A"].copy_(pre_A[idx_fail])
                opt.state[mods[idx_fail]["B"]] = copy.deepcopy(pre_state_B[idx_fail])
                opt.state[mods[idx_fail]["A"]] = copy.deepcopy(pre_state_A[idx_fail])

            opt.zero_grad(set_to_none=True)

            # Exhaustive recursive verification for ALL 4 modules (BOTH A and B, ALL state keys)
            fail_params_exact = True
            fail_state_exact = True
            commit_params_retained = True
            commit_state_retained = True
            first_error = "NONE"

            for i, m in enumerate(mods):
                if i in fail_specs:
                    for tag, cur, exp in [
                        (f"m{i}.B", m["B"].detach(), pre_B[i]),
                        (f"m{i}.A", m["A"].detach(), pre_A[i]),
                    ]:
                        ok, msg = recursive_state_equal(cur, exp, tag)
                        if not ok:
                            fail_params_exact = False
                            first_error = msg
                    for tag, cur, exp in [
                        (f"m{i}.opt_B", opt.state[m["B"]], pre_state_B[i]),
                        (f"m{i}.opt_A", opt.state[m["A"]], pre_state_A[i]),
                    ]:
                        ok, msg = recursive_state_equal(cur, exp, tag)
                        if not ok:
                            fail_state_exact = False
                            first_error = msg
                else:
                    # Committed module MUST match post_B / post_A and differ from pre_B / pre_A
                    if torch.equal(m["B"].detach(), pre_B[i]) or torch.equal(m["A"].detach(), pre_A[i]):
                        commit_params_retained = False
                        first_error = f"m{i}: committed params reverted to pre"
                    for tag, cur, exp in [
                        (f"m{i}.B", m["B"].detach(), post_B[i]),
                        (f"m{i}.A", m["A"].detach(), post_A[i]),
                    ]:
                        ok, msg = recursive_state_equal(cur, exp, tag)
                        if not ok:
                            commit_params_retained = False
                            first_error = msg
                    for tag, cur, exp in [
                        (f"m{i}.opt_B", opt.state[m["B"]], post_state_B[i]),
                        (f"m{i}.opt_A", opt.state[m["A"]], post_state_A[i]),
                    ]:
                        ok, msg = recursive_state_equal(cur, exp, tag)
                        if not ok:
                            commit_state_retained = False
                            first_error = msg
                    # Also assert step & moments did NOT revert to pre
                    ok_same_B, _ = recursive_state_equal(opt.state[m["B"]], pre_state_B[i])
                    ok_same_A, _ = recursive_state_equal(opt.state[m["A"]], pre_state_A[i])
                    if ok_same_B or ok_same_A:
                        commit_state_retained = False
                        first_error = f"m{i}: committed opt state reverted to pre"

            grads_all_none = all(m["A"].grad is None and m["B"].grad is None for m in mods)
            passed = bool(
                fail_params_exact and fail_state_exact and commit_params_retained and commit_state_retained and grads_all_none
            )
            rows.append({
                "amsgrad": amsgrad,
                "scenario": sc_name,
                "state_keys": ",".join(state_keys_verified),
                "n_failed": len(fail_specs),
                "n_committed": n_mod - len(fail_specs),
                "fail_A_B_exact": fail_params_exact,
                "fail_opt_A_B_all_keys_exact": fail_state_exact,
                "commit_A_B_retained": commit_params_retained,
                "commit_opt_A_B_all_keys_retained": commit_state_retained,
                "grads_cleared": grads_all_none,
                "error": first_error,
                "passed": passed,
            })

    return rows


# ============================================================
# Task 3: Per-Module A/B Scale Drift Diagnosis (seed=2026 / shifting_data / std_cond_mixed_angles)
# ============================================================
def _m5_step_np(B_old: np.ndarray, A_old: np.ndarray, B_new: np.ndarray, A_new: np.ndarray, H_list: List[np.ndarray]) -> Dict[str, Any]:
    dW_cand = (B_new @ A_new) - (B_old @ A_old)
    cand_norm = float(np.linalg.norm(dW_cand))
    U_b, s_b, Vt_b = np.linalg.svd(B_new, full_matrices=False)
    mask = s_b > 1e-12 * s_b[0]
    U_r, s_r, Vt_r = U_b[:, mask], s_b[mask], Vt_b[mask, :]
    Z_list = [U_r.T @ H for H in H_list]
    z_norms = [float(np.linalg.norm(Z)) for Z in Z_list]
    c_before = [float(np.sum(dW_cand * H)) for H in H_list]
    if all(c >= -1e-11 * cand_norm * float(np.linalg.norm(H)) for c, H in zip(c_before, H_list)):
        return {"A_final": A_new.copy(), "cand_norm": cand_norm, "corr_norm": 0.0, "corr_ratio": 0.0}
    m = len(H_list)
    Z_hat = [Z_list[i] / z_norms[i] for i in range(m)]
    K_hat = np.array([[float(np.sum(Z_hat[i] * Z_hat[j])) for j in range(m)] for i in range(m)])
    b_hat = np.array([-c_before[i] / (z_norms[i] * cand_norm) for i in range(m)])
    qp = solve_dual_qp_kkt_strict(K_hat, b_hat)
    lam_hat = qp["lam"]
    Y_sum = sum((lam_hat[i] * cand_norm) * Z_hat[i] for i in range(m))
    delta_A = Vt_r.T @ (Y_sum / s_r[:, None])
    corr_norm = float(np.linalg.norm(B_new @ delta_A))
    return {"A_final": A_new + delta_A, "cand_norm": cand_norm, "corr_norm": corr_norm, "corr_ratio": corr_norm / max(cand_norm, 1e-30)}


def run_task3_per_module_drift() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    seed = 2026
    d_out, d_in, r = 20, 20, 4
    n_mod = 4
    n_steps = 200
    angles_deg = [30.0, 120.0, 150.0]

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 100)  # Exact shifting_data seed from Phase 2.3.12

    mods, opts = [], []
    for m_i in range(n_mod):
        U_m, _, Vt_m = np.linalg.svd(rng.standard_normal((d_out, r)), full_matrices=False)
        s_m = np.geomspace(1.0, 1.0, r) * 0.25
        B_init = torch.nn.Parameter(torch.from_numpy(U_m @ np.diag(s_m) @ Vt_m))
        A_init = torch.nn.Parameter(torch.from_numpy(rng.standard_normal((r, d_in)) * 0.2))
        mods.append({"id": f"layer_{8+m_i}.q_proj", "B": B_init, "A": A_init})
        opts.append(torch.optim.AdamW([B_init, A_init], lr=5e-3, weight_decay=1e-2))

    # Consume same random draws as Phase 2.3.12 for X_fixed and W_stars
    _ = torch.from_numpy(rng.standard_normal((16, d_in)) * 0.5)
    W_stars = [torch.from_numpy(rng.standard_normal((d_out, d_in)) * 0.3) for _ in range(n_mod)]

    rng_eval = np.random.default_rng(999000 + seed)
    X_eval = torch.from_numpy(rng_eval.standard_normal((64, d_in)) * 0.5)
    Y_eval = [X_eval @ W_stars[m_i].T for m_i in range(n_mod)]

    H_all = []
    for m_i in range(n_mod):
        W0 = (mods[m_i]["B"] @ mods[m_i]["A"]).detach().numpy()
        d_dir = W_stars[m_i].numpy() - W0
        d_dir /= max(1e-12, float(np.linalg.norm(d_dir)))
        U_b, _, _ = np.linalg.svd(mods[m_i]["B"].detach().numpy(), full_matrices=False)
        P_b = U_b @ U_b.T
        d_rep = P_b @ d_dir
        d_rep /= max(1e-12, float(np.linalg.norm(d_rep)))
        Hs = []
        for ang in angles_deg:
            rad = math.radians(ang)
            orth = P_b @ rng.standard_normal((d_out, d_in))
            orth -= float(np.sum(orth * d_rep)) * d_rep
            orth /= max(1e-12, float(np.linalg.norm(orth)))
            Hs.append(math.cos(rad) * d_rep + math.sin(rad) * orth)
        H_all.append(Hs)

    def _mod_eval(m_i: int) -> float:
        with torch.no_grad():
            return float(torch.nn.functional.mse_loss(X_eval @ (mods[m_i]["B"] @ mods[m_i]["A"]).T, Y_eval[m_i]).item())

    init_eval = [_mod_eval(i) for i in range(n_mod)]
    init_W_norm = [float(torch.linalg.norm(mods[i]["B"] @ mods[i]["A"]).item()) for i in range(n_mod)]
    init_A = [float(torch.linalg.norm(mods[i]["A"]).item()) for i in range(n_mod)]
    init_B = [float(torch.linalg.norm(mods[i]["B"]).item()) for i in range(n_mod)]

    per_mod_corr_hist = [[] for _ in range(n_mod)]
    per_mod_eval_hist = [[] for _ in range(n_mod)]
    per_mod_ratio_hist = [[] for _ in range(n_mod)]
    traj_rows = []

    for step in range(1, n_steps + 1):
        X_cur = torch.from_numpy(rng.standard_normal((16, d_in)) * 0.5)
        Y_cur = [X_cur @ W_stars[m_i].T for m_i in range(n_mod)]
        snap_B = [m["B"].detach().clone() for m in mods]
        snap_A = [m["A"].detach().clone() for m in mods]

        for m_i in range(n_mod):
            opts[m_i].zero_grad()
            torch.nn.functional.mse_loss(X_cur @ (mods[m_i]["B"] @ mods[m_i]["A"]).T, Y_cur[m_i]).backward()
            opts[m_i].step()

        for m_i in range(n_mod):
            res = _m5_step_np(
                snap_B[m_i].numpy(), snap_A[m_i].numpy(),
                mods[m_i]["B"].detach().numpy(), mods[m_i]["A"].detach().numpy(),
                H_all[m_i],
            )
            with torch.no_grad():
                mods[m_i]["A"].copy_(torch.from_numpy(res["A_final"]))

            a_n = float(torch.linalg.norm(mods[m_i]["A"]).item())
            b_n = float(torch.linalg.norm(mods[m_i]["B"]).item())
            w_n = float(torch.linalg.norm(mods[m_i]["B"] @ mods[m_i]["A"]).item())
            ab_r = a_n / max(b_n, 1e-12)
            ev = _mod_eval(m_i)

            per_mod_corr_hist[m_i].append(res["corr_ratio"])
            per_mod_eval_hist[m_i].append(ev)
            per_mod_ratio_hist[m_i].append(ab_r)

            if step in (1, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200):
                traj_rows.append({
                    "step": step,
                    "module_id": mods[m_i]["id"],
                    "A_norm": round(a_n, 4),
                    "B_norm": round(b_n, 4),
                    "AB_ratio": round(ab_r, 4),
                    "W_eff_norm": round(w_n, 4),
                    "cand_update_norm": round(res["cand_norm"], 5),
                    "m5_corr_norm": round(res["corr_norm"], 5),
                    "corr_to_cand_ratio": round(res["corr_ratio"], 4),
                    "fixed_eval_loss": round(ev, 5),
                })

    summary_rows = []
    corrs_eval_vs_ratio = []
    corrs_eval_vs_corr = []
    for m_i in range(n_mod):
        a_f = float(torch.linalg.norm(mods[m_i]["A"]).item())
        b_f = float(torch.linalg.norm(mods[m_i]["B"]).item())
        w_f = float(torch.linalg.norm(mods[m_i]["B"] @ mods[m_i]["A"]).item())
        ev_f = per_mod_eval_hist[m_i][-1]
        c_er = float(np.corrcoef(per_mod_eval_hist[m_i], per_mod_ratio_hist[m_i])[0, 1])
        c_ec = float(np.corrcoef(per_mod_eval_hist[m_i], per_mod_corr_hist[m_i])[0, 1])
        corrs_eval_vs_ratio.append(c_er)
        corrs_eval_vs_corr.append(c_ec)
        summary_rows.append({
            "module_id": mods[m_i]["id"],
            "init_A_norm": round(init_A[m_i], 4),
            "final_A_norm": round(a_f, 4),
            "A_growth_x": round(a_f / init_A[m_i], 2),
            "init_B_norm": round(init_B[m_i], 4),
            "final_B_norm": round(b_f, 4),
            "final_AB_ratio": round(a_f / max(b_f, 1e-12), 3),
            "max_AB_ratio": round(max(per_mod_ratio_hist[m_i]), 3),
            "init_W_eff_norm": round(init_W_norm[m_i], 4),
            "final_W_eff_norm": round(w_f, 4),
            "W_growth_x": round(w_f / init_W_norm[m_i], 2),
            "mean_corr_ratio": round(float(np.mean(per_mod_corr_hist[m_i])), 4),
            "max_corr_ratio": round(float(np.max(per_mod_corr_hist[m_i])), 4),
            "pct_steps_corr_ge_0p9": round(100.0 * sum(x >= 0.9 for x in per_mod_corr_hist[m_i]) / n_steps, 1),
            "init_eval_loss": round(init_eval[m_i], 5),
            "final_eval_loss": round(ev_f, 5),
            "eval_delta": round(ev_f - init_eval[m_i], 5),
            "pearson_eval_vs_AB_ratio": round(c_er, 4),
            "pearson_eval_vs_corr_ratio": round(c_ec, 4),
        })

    diag = {
        "mean_final_A_norm": round(float(np.mean([r["final_A_norm"] for r in summary_rows])), 4),
        "max_final_A_norm": round(float(np.max([r["final_A_norm"] for r in summary_rows])), 4),
        "min_final_A_norm": round(float(np.min([r["final_A_norm"] for r in summary_rows])), 4),
        "outlier_dominated": bool(max(r["final_A_norm"] for r in summary_rows) > 3.0 * np.median([r["final_A_norm"] for r in summary_rows])),
        "mean_pearson_eval_vs_AB_ratio": round(float(np.mean(corrs_eval_vs_ratio)), 4),
        "mean_pearson_eval_vs_corr_ratio": round(float(np.mean(corrs_eval_vs_corr)), 4),
    }
    return summary_rows, traj_rows, diag


def main() -> None:
    t0 = time.perf_counter()
    print("[ENV]", json.dumps(get_env_info(), indent=2))

    # Task 1
    t1 = run_task1_qp_two_cases()
    with open("task1_qp_two_cases_deep_dive.json", "w", encoding="utf-8") as f:
        json.dump(t1, f, indent=2)
    print(
        f"[TASK1 QP 2-CASES] summary={json.dumps(t1['summary'])} "
        f"| n_failed={len(t1['lbfgsb_failed_cases'])} "
        f"| classifications={[c['classification'] for c in t1['lbfgsb_failed_cases']]}"
    )

    # Task 2
    t2_rows = run_task2_full_adamw_rollback()
    with open("task2_adamw_full_state_rollback.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t2_rows[0].keys()))
        w.writeheader()
        w.writerows(t2_rows)
    print(f"[TASK2 FULL ADAMW ROLLBACK] pass={sum(x['passed'] for x in t2_rows)}/{len(t2_rows)}")

    # Task 3
    t3_sum, t3_traj, t3_diag = run_task3_per_module_drift()
    with open("task3_per_module_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t3_sum[0].keys()))
        w.writeheader()
        w.writerows(t3_sum)
    with open("task3_per_module_trajectory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t3_traj[0].keys()))
        w.writeheader()
        w.writerows(t3_traj)
    with open("task3_drift_diagnosis.json", "w", encoding="utf-8") as f:
        json.dump(t3_diag, f, indent=2)
    print(f"[TASK3 PER-MODULE DRIFT] {json.dumps(t3_diag)}")

    print(f"[DONE] total_elapsed_sec={time.perf_counter() - t0:.2f}")


if __name__ == "__main__":
    main()
