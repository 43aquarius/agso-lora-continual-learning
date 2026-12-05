"""
AdamW first-moment state consistency strategies (S1 / S3c / S3f).

STRICT RULES:
  - exp_avg_sq (second moment) is NEVER linearly projected or modified; asserted >= 0.
  - S1_KEEP_ORIGINAL: default conservative baseline (no state mutation).
  - S3c_PROJ_M_AB_EUCLID: EMPIRICAL heuristic only (NOT a theoretical guarantee; ignores D_A/D_B & WD).
  - S3f_JOINT_AB_PRECOND_WD: guarantees first-order zero-gradient (g_{t+1}=0) momentum + decoupled WD
    feasibility only; does NOT cover bilinear dB@dA or unobserved future gradients g_{t+1}.
  - Modifying exp_avg ONLY affects subsequent steps and NEVER certifies the current parameter commit.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .m5_math import (
    U_FP32,
    UNDERFLOW_FLOOR,
    FactoredAnchor,
    factored_frob_norm_qr,
    factored_inner_product,
    solve_dual_qp_kkt_strict,
)

VALID_STRATEGIES = (
    "S1_KEEP_ORIGINAL",
    "S3c_PROJ_M_AB_EUCLID",
    "S3f_JOINT_AB_PRECOND_WD",
)


def _project_vec_qp(
    u_list: List[np.ndarray],
    basis_list: List[List[np.ndarray]],
    rhs_shift: Optional[List[float]] = None,
) -> Tuple[Optional[List[np.ndarray]], str]:
    m = len(basis_list)
    u_norm = math.sqrt(sum(float(np.sum(x * x)) for x in u_list))
    if rhs_shift is None:
        rhs_shift = [0.0] * m
    b_norms = [math.sqrt(sum(float(np.sum(F * F)) for F in basis_list[s])) for s in range(m)]
    dots = [sum(float(np.sum(u * F)) for u, F in zip(u_list, basis_list[s])) for s in range(m)]
    viol = [dots[s] - rhs_shift[s] for s in range(m)]
    scale_ref = max(
        u_norm,
        max((abs(r) / max(bn, 1e-30) for r, bn in zip(rhs_shift, b_norms) if bn > UNDERFLOW_FLOOR), default=0.0),
    )
    if scale_ref <= UNDERFLOW_FLOOR:
        return None, "ZERO_SCALE"
    if all(viol[s] <= 1e-12 * scale_ref * max(b_norms[s], UNDERFLOW_FLOOR) for s in range(m)):
        return None, "ALREADY_ALIGNED"
    act = [s for s in range(m) if b_norms[s] > UNDERFLOW_FLOOR]
    if not act:
        return None, "ZERO_BASIS"
    F_hat = [[F / b_norms[s] for F in basis_list[s]] for s in act]
    k = len(act)
    K = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(i, k):
            val = sum(float(np.sum(a * b)) for a, b in zip(F_hat[i], F_hat[j]))
            K[i, j] = K[j, i] = val
    rhs = np.array([viol[orig_s] / (b_norms[orig_s] * scale_ref) for orig_s in act], dtype=np.float64)
    qp = solve_dual_qp_kkt_strict(K, rhs)
    if qp["status"] != "PASS_FEASIBLE":
        return None, f"QP_{qp['status']}"
    lam = qp["lam"]
    out = [u.copy() for u in u_list]
    for j in range(k):
        coeff = float(lam[j]) * scale_ref
        for p_idx in range(len(out)):
            out[p_idx] -= coeff * F_hat[j][p_idx]
    if not all(np.all(np.isfinite(x)) for x in out):
        return None, "NONFINITE_OUT"
    return out, "PROJ_PASS"


def compute_zero_grad_predicted_drift_fp32(
    opt: torch.optim.Optimizer,
    m: Dict[str, Any],
    anchors: List[FactoredAnchor],
    lr_next: float,
) -> Dict[str, float]:
    """Reads ACTUAL stored FP32 tensors from model & AdamW to evaluate g_{t+1}=0 drift."""
    if not anchors or lr_next <= 0.0:
        return {"min_c_pred_mom": 0.0, "min_c_pred_wd": 0.0, "min_c_pred_full": 0.0}
    pg = opt.param_groups[0]
    b1, b2 = float(pg["betas"][0]), float(pg["betas"][1])
    eps_a, wd_a = float(pg["eps"]), float(pg["weight_decay"])
    A_t = m["A"].detach().cpu().double().numpy()
    B_t = m["B"].detach().cpu().double().numpy()
    stA, stB = opt.state.get(m["A"], None), opt.state.get(m["B"], None)
    if stA is None or stB is None or "exp_avg" not in stA or "exp_avg" not in stB:
        return {"min_c_pred_mom": 0.0, "min_c_pred_wd": 0.0, "min_c_pred_full": 0.0}

    tA_next = int(stA["step"].item()) + 1
    tB_next = int(stB["step"].item()) + 1
    mA = stA["exp_avg"].detach().cpu().double().numpy()
    vA = stA["exp_avg_sq"].detach().cpu().double().numpy()
    mB = stB["exp_avg"].detach().cpu().double().numpy()
    vB = stB["exp_avg_sq"].detach().cpu().double().numpy()

    DA = 1.0 / (np.sqrt(np.maximum((b2 * vA) / (1.0 - b2 ** tA_next), 0.0)) + eps_a)
    DB = 1.0 / (np.sqrt(np.maximum((b2 * vB) / (1.0 - b2 ** tB_next), 0.0)) + eps_a)
    dA_mom = -lr_next * (b1 / (1.0 - b1 ** tA_next)) * (DA * mA)
    dB_mom = -lr_next * (b1 / (1.0 - b1 ** tB_next)) * (DB * mB)
    dA_0 = dA_mom - lr_next * wd_a * A_t
    dB_0 = dB_mom - lr_next * wd_a * B_t

    B_mom_cat = np.concatenate([dB_mom, B_t], axis=1)
    A_mom_cat = np.concatenate([A_t, dA_mom], axis=0)
    n_mom = factored_frob_norm_qr(B_mom_cat, A_mom_cat)

    B_full_cat = np.concatenate([B_t + dB_0, B_t], axis=1)
    A_full_cat = np.concatenate([A_t + dA_0, -A_t], axis=0)
    n_full = factored_frob_norm_qr(B_full_cat, A_full_cat)

    c_moms, c_wds, c_fulls = [], [], []
    for anc in anchors:
        nh = anc.frob_norm_qr()
        if nh <= UNDERFLOW_FLOOR:
            continue
        cm = factored_inner_product(B_mom_cat, A_mom_cat, anc.B_tilde, anc.A_tilde)
        cw = -2.0 * lr_next * wd_a * factored_inner_product(B_t, A_t, anc.B_tilde, anc.A_tilde)
        cf = factored_inner_product(B_full_cat, A_full_cat, anc.B_tilde, anc.A_tilde)
        c_moms.append(cm / max(n_mom * nh, 1e-30) if n_mom > 1e-30 else 0.0)
        c_wds.append((cm + cw) / max(n_full * nh, 1e-30) if n_full > 1e-30 else 0.0)
        c_fulls.append(cf / max(n_full * nh, 1e-30) if n_full > 1e-30 else 0.0)
    return {
        "min_c_pred_mom": min(c_moms) if c_moms else 0.0,
        "min_c_pred_wd": min(c_wds) if c_wds else 0.0,
        "min_c_pred_full": min(c_fulls) if c_fulls else 0.0,
    }


def apply_adamw_state_strategy(
    opt: torch.optim.Optimizer,
    m: Dict[str, Any],
    strategy: str,
    anchors: List[FactoredAnchor],
    inject_state_error: Optional[BaseException] = None,
) -> Dict[str, Any]:
    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"Unsupported AdamW strategy: {strategy}; allowed={VALID_STRATEGIES}")
    if strategy == "S1_KEEP_ORIGINAL" or not anchors:
        if inject_state_error is not None:
            stA = opt.state.get(m["A"], None)
            if stA is not None and "exp_avg" in stA:
                stA["exp_avg"].fill_(999.0)
            raise inject_state_error
        return {"strategy": strategy, "status": "NOOP", "modified": False, "exp_avg_sq_untouched": True}

    stA = opt.state.get(m["A"], None)
    stB = opt.state.get(m["B"], None)
    if stA is None or stB is None or "exp_avg" not in stA or "exp_avg" not in stB:
        return {"strategy": strategy, "status": "EMPTY_STATE", "modified": False, "exp_avg_sq_untouched": True}

    if inject_state_error is not None:
        stA["exp_avg"].fill_(999.0)  # poison sentinel to prove rollback wipes partial mutation
        raise inject_state_error

    valid_ancs = [a for a in anchors if a.width > 0]
    if not valid_ancs:
        return {"strategy": strategy, "status": "ZERO_ANCHORS", "modified": False, "exp_avg_sq_untouched": True}

    # Preserve strict non-modification invariant on exp_avg_sq
    vA_ptr_before = stA["exp_avg_sq"].data_ptr()
    vB_ptr_before = stB["exp_avg_sq"].data_ptr()

    B_act = m["B"].detach().cpu().double().numpy()
    A_act = m["A"].detach().cpu().double().numpy()
    G_A = [(B_act.T @ a.B_tilde) @ a.A_tilde for a in valid_ancs]
    G_B = [a.B_tilde @ (a.A_tilde @ A_act.T) for a in valid_ancs]
    mA = stA["exp_avg"].detach().cpu().double().numpy()
    mB = stB["exp_avg"].detach().cpu().double().numpy()

    def _write_m(dst: torch.Tensor, arr_fp64: np.ndarray) -> None:
        t_new = torch.from_numpy(arr_fp64).to(dtype=dst.dtype, device=dst.device)
        if not bool(torch.all(torch.isfinite(t_new)).item()):
            raise RuntimeError("Non-finite FP32 projected exp_avg")
        with torch.no_grad():
            dst.copy_(t_new)

    if strategy == "S3c_PROJ_M_AB_EUCLID":
        outA, sA = _project_vec_qp([mA], [[g] for g in G_A])
        outB, sB = _project_vec_qp([mB], [[g] for g in G_B])
        mod = False
        if outA is not None:
            _write_m(stA["exp_avg"], outA[0]); mod = True
        elif sA.startswith("QP_"):
            stA["exp_avg"].zero_(); mod = True
        if outB is not None:
            _write_m(stB["exp_avg"], outB[0]); mod = True
        elif sB.startswith("QP_"):
            stB["exp_avg"].zero_(); mod = True
        assert stA["exp_avg_sq"].data_ptr() == vA_ptr_before and stB["exp_avg_sq"].data_ptr() == vB_ptr_before
        return {"strategy": strategy, "status": f"A:{sA}|B:{sB}", "modified": mod, "exp_avg_sq_untouched": True}

    # S3f_JOINT_AB_PRECOND_WD
    pg = opt.param_groups[0]
    b1, b2 = float(pg["betas"][0]), float(pg["betas"][1])
    eps_a, wd_a = float(pg["eps"]), float(pg["weight_decay"])
    tA_next = int(stA["step"].item()) + 1
    tB_next = int(stB["step"].item()) + 1
    vA = stA["exp_avg_sq"].detach().cpu().double().numpy()
    vB = stB["exp_avg_sq"].detach().cpu().double().numpy()
    assert float(np.min(vA)) >= 0.0 and float(np.min(vB)) >= 0.0, "Negative exp_avg_sq detected!"
    DA = 1.0 / (np.sqrt(np.maximum((b2 * vA) / (1.0 - b2 ** tA_next), 0.0)) + eps_a)
    DB = 1.0 / (np.sqrt(np.maximum((b2 * vB) / (1.0 - b2 ** tB_next), 0.0)) + eps_a)
    sDA, sDB = np.sqrt(DA), np.sqrt(DB)
    alpha_A = b1 / (1.0 - b1 ** tA_next)
    alpha_B = b1 / (1.0 - b1 ** tB_next)

    u_joint = [sDA * mA, sDB * mB]
    basis_joint = [[alpha_A * sDA * gA, alpha_B * sDB * gB] for gA, gB in zip(G_A, G_B)]
    rhs_shift = []
    for a, gA, gB in zip(valid_ancs, G_A, G_B):
        w_dot_h = factored_inner_product(B_act, A_act, a.B_tilde, a.A_tilde)
        m_cast_guard = 2.0 * U_FP32 * (
            alpha_A * float(np.sum(np.abs(mA) * DA * np.abs(gA)))
            + alpha_B * float(np.sum(np.abs(mB) * DB * np.abs(gB)))
        )
        rhs_shift.append(-2.0 * wd_a * w_dot_h - m_cast_guard)

    outJ, sJ = _project_vec_qp(u_joint, basis_joint, rhs_shift=rhs_shift)
    if outJ is not None:
        _write_m(stA["exp_avg"], outJ[0] / sDA)
        _write_m(stB["exp_avg"], outJ[1] / sDB)
        status, mod = sJ, True
    elif sJ.startswith("QP_"):
        outJ2, sJ2 = _project_vec_qp(u_joint, basis_joint, rhs_shift=[0.0] * len(valid_ancs))
        if outJ2 is not None:
            _write_m(stA["exp_avg"], outJ2[0] / sDA)
            _write_m(stB["exp_avg"], outJ2[1] / sDB)
            status, mod = f"WD_FALLBACK_{sJ2}", True
        else:
            stA["exp_avg"].zero_(); stB["exp_avg"].zero_()
            status, mod = f"WD_FALLBACK_ZERO_{sJ2}", True
    else:
        status, mod = sJ, False

    assert stA["exp_avg_sq"].data_ptr() == vA_ptr_before and stB["exp_avg_sq"].data_ptr() == vB_ptr_before
    return {"strategy": strategy, "status": status, "modified": mod, "exp_avg_sq_untouched": True}
