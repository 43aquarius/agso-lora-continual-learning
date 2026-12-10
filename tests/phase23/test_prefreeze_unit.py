"""Phase 2.3 Tier-1 Pre-Freeze CPU Unit Tests (Tests 1, 2, 3, 4A, 4C, 5, F1-F3, #1-#11c)."""

from __future__ import annotations

import math
import random
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "kaggle_kernels" / "phase23_confirmatory"))

import train_phase23 as p23


def _legacy_loop4_update_and_project(
    bank_bases: dict,
    module_name: str,
    lora_a: torch.Tensor,
    grad_a: torch.Tensor,
    tau: float = -0.15,
    energy_threshold: float = 0.95,
    max_basis_dim: int = 64,
):
    """Exact reference copy of train_loop4.py SubspaceBank math (L119-170) for Test 1."""
    # Project first if basis exists
    if module_name in bank_bases:
        g = grad_a.float()
        u_hist = bank_bases[module_name].float()
        coeffs = torch.matmul(g, u_hist)
        row_norms = torch.norm(g, dim=1, keepdim=True).clamp(min=1e-8)
        update_cos = -coeffs / row_norms
        conflict_mask = (update_cos < tau).float()
        gated_coeffs = coeffs * conflict_mask
        g_post = (g - torch.matmul(gated_coeffs, u_hist.t())).to(grad_a.dtype)
    else:
        g_post = grad_a

    # Update basis
    new_vecs = lora_a.detach().float().t()
    if module_name in bank_bases:
        combined = torch.cat([bank_bases[module_name], new_vecs], dim=1)
    else:
        combined = new_vecs
    u, s, _ = torch.linalg.svd(combined, full_matrices=False)
    energy = torch.cumsum(s ** 2, dim=0) / (torch.sum(s ** 2) + 1e-12)
    k = int(torch.searchsorted(energy, torch.tensor(energy_threshold)).item()) + 1
    k = min(k, max_basis_dim, u.shape[1])
    bank_bases[module_name] = u[:, :k].cpu()
    return g_post


class TestPhase23PreFreezeUnit(unittest.TestCase):
    # --------------------------------------------------------
    # Test 1: Default AGSO Regression vs train_loop4.py
    # --------------------------------------------------------
    def test_01_default_agso_regression(self):
        torch.manual_seed(123)
        d_in, d_out, r = 64, 32, 8
        name_a = "base_model.model.model.layers.10.self_attn.q_proj.lora_A.default.weight"
        name_b = "base_model.model.model.layers.10.self_attn.q_proj.lora_B.default.weight"

        a_init = torch.randn(r, d_in)
        b_init = torch.randn(d_out, r)
        b_prev = torch.randn(d_out, r)
        x_in = torch.randn(4, d_in)
        y_tgt = torch.randn(4, d_out)

        # Initialize identical prior basis from task 0
        a_task0 = torch.randn(r, d_in)
        legacy_bases = {}
        _legacy_loop4_update_and_project(legacy_bases, name_a, a_task0, torch.zeros_like(a_task0))

        new_bank = p23.SubspaceBank(energy_threshold=0.95, max_basis_dim=64, svd_mode="raw")
        new_bank.update_from_lora_a(name_a, a_task0)

        # 6-object comparison across 2 AdamW steps
        p_a_old = torch.nn.Parameter(a_init.clone())
        p_b_old = torch.nn.Parameter(b_init.clone())
        opt_old = torch.optim.AdamW([p_a_old, p_b_old], lr=2e-4, weight_decay=0.01)

        p_a_new = torch.nn.Parameter(a_init.clone())
        p_b_new = torch.nn.Parameter(b_init.clone())
        opt_new = torch.optim.AdamW([p_a_new, p_b_new], lr=2e-4, weight_decay=0.01)

        for _ in range(2):
            opt_old.zero_grad()
            out_old = (x_in @ p_a_old.t()) @ p_b_old.t()
            b_reg_old = torch.sum((p_b_old - b_prev) ** 2)
            loss_old = torch.mean((out_old - y_tgt) ** 2) + 0.05 * b_reg_old
            loss_old.backward()
            g_pre_old = p_a_old.grad.clone()
            p_a_old.grad = _legacy_loop4_update_and_project(
                dict(legacy_bases), name_a, p_a_old, p_a_old.grad, tau=-0.15
            )
            g_post_old = p_a_old.grad.clone()
            torch.nn.utils.clip_grad_norm_([p_a_old, p_b_old], 1.0)
            g_clip_old = p_a_old.grad.clone()
            opt_old.step()

            opt_new.zero_grad()
            out_new = (x_in @ p_a_new.t()) @ p_b_new.t()
            b_reg_new = p23.compute_b_anchor_loss(
                [(name_b, p_b_new)], {name_b: b_prev}, b_anchor_layers="all", b_norm_mode="raw_sum"
            )
            loss_new = torch.mean((out_new - y_tgt) ** 2) + 0.05 * b_reg_new
            loss_new.backward()
            g_pre_new = p_a_new.grad.clone()
            p_a_new.grad, _ = new_bank.project_grad_agso(name_a, p_a_new.grad, tau=-0.15, selective_mode="agso")
            g_post_new = p_a_new.grad.clone()
            torch.nn.utils.clip_grad_norm_([p_a_new, p_b_new], 1.0)
            g_clip_new = p_a_new.grad.clone()
            opt_new.step()

            # Objects 1-4: b_reg, G_pre, G_post, G_clip
            self.assertAlmostEqual(float(b_reg_old.item()), float(b_reg_new.item()), places=6)
            for t_old, t_new in [(g_pre_old, g_pre_new), (g_post_old, g_post_new), (g_clip_old, g_clip_new)]:
                diff = float(torch.linalg.norm(t_old - t_new, ord="fro").item())
                scale = max(float(torch.linalg.norm(t_old, ord="fro").item()), float(torch.linalg.norm(t_new, ord="fro").item()))
                self.assertLessEqual(diff, 1e-7 + 1e-6 * scale)

        # Object 5: 2-step AdamW params, exp_avg, exp_avg_sq, exact step == 2
        for p_o, p_n in [(p_a_old, p_a_new), (p_b_old, p_b_new)]:
            diff = float(torch.linalg.norm(p_o.data - p_n.data, ord="fro").item())
            scale = max(float(torch.linalg.norm(p_o.data, ord="fro").item()), float(torch.linalg.norm(p_n.data, ord="fro").item()))
            self.assertLessEqual(diff, 1e-6 + 1e-5 * scale)
            st_o, st_n = opt_old.state[p_o], opt_new.state[p_n]
            self.assertEqual(int(st_o["step"].item()), 2)
            self.assertEqual(int(st_n["step"].item()), 2)
            for key in ("exp_avg", "exp_avg_sq"):
                d_st = float(torch.linalg.norm(st_o[key] - st_n[key], ord="fro").item())
                s_st = max(float(torch.linalg.norm(st_o[key], ord="fro").item()), float(torch.linalg.norm(st_n[key], ord="fro").item()))
                self.assertLessEqual(d_st, 1e-6 + 1e-5 * s_st)

        # Object 6: SubspaceBank projection matrix P_old vs P_new and k_old == k_new
        _legacy_loop4_update_and_project(legacy_bases, name_a, p_a_old, torch.zeros_like(p_a_old))
        new_bank.update_from_lora_a(name_a, p_a_new)
        u_old = legacy_bases[name_a]
        u_new = new_bank.bases[name_a]
        self.assertEqual(u_old.shape[1], u_new.shape[1])
        proj_diff = float(torch.linalg.norm(u_old @ u_old.t() - u_new @ u_new.t(), ord="fro").item())
        self.assertLessEqual(proj_diff, 1e-6 + 1e-6 * float(torch.linalg.norm(u_old @ u_old.t(), ord="fro").item()))

    # --------------------------------------------------------
    # Test 2: SubspaceBank 5-Class IEEE-754 Numerical Boundaries (Z1-Z9)
    # --------------------------------------------------------
    def test_02_subspace_bank_numerical_boundaries_z1_to_z9(self):
        d_in, r = 64, 4
        # Z1: empty history + exact zero
        b1 = p23.SubspaceBank()
        b1.update_from_lora_a("m", torch.zeros(r, d_in))
        self.assertNotIn("m", b1.bases)
        self.assertEqual(b1.warnings["exact_zero_skipped"], 1)
        g = torch.randn(r, d_in)
        g_proj, (rem, orig) = b1.project_grad_agso("m", g, tau=float("inf"), return_energy_stats=True)
        self.assertEqual(p23.compute_r_removed(rem, orig), 0.0)
        self.assertTrue(torch.equal(g_proj, g))

        # Z2 & Z4: non-empty history (k=20) + exact zero retains U_old untouched
        q, _ = torch.linalg.qr(torch.randn(d_in, 20, dtype=torch.float64))
        u_old = q.float()
        b2 = p23.SubspaceBank()
        b2.bases["m"] = u_old.clone()
        b2.update_from_lora_a("m", torch.zeros(r, d_in))
        self.assertEqual(b2.bases["m"].shape[1], 20)
        self.assertTrue(torch.equal(b2.bases["m"], u_old))

        # Z3: normal small rank-1 signal (norm 1e-7 -> energy 1e-14 >= tiny)
        b3 = p23.SubspaceBank()
        v = torch.zeros(r, d_in, dtype=torch.float32)
        v[0, 0] = 1e-7
        b3.update_from_lora_a("m", v)
        self.assertIn("m", b3.bases)
        self.assertEqual(b3.bases["m"].shape[1], 1)
        e0 = torch.zeros(d_in, 1, dtype=torch.float32)
        e0[0, 0] = 1.0
        res_z3 = p23.evaluate_subspace_metrics(e0, b3.bases["m"])
        self.assertAlmostEqual(res_z3["novel_a_subspace_coverage"], 1.0, places=5)

        # Z5: strong history k=20 + weak orthogonal signal 1e-7 -> legally dropped under raw 95%
        b5 = p23.SubspaceBank()
        q21, _ = torch.linalg.qr(torch.randn(d_in, 21, dtype=torch.float64))
        b5.bases["m"] = q21[:, :20].float()
        weak_orth = torch.zeros(r, d_in, dtype=torch.float32)
        weak_orth[0] = q21[:, 20].float() * 1e-7
        b5.update_from_lora_a("m", weak_orth)
        res_z5 = p23.evaluate_subspace_metrics(q21[:, 20:21].float(), b5.bases["m"])
        self.assertAlmostEqual(res_z5["novel_a_subspace_coverage"], 0.0, places=5)

        # Z6: subnormal energy (single element 1e-20 -> energy 1e-40 < FP32_TINY)
        b6 = p23.SubspaceBank()
        sub = torch.zeros(r, d_in, dtype=torch.float32)
        sub[0, 0] = 1e-20
        b6.update_from_lora_a("m", sub)
        self.assertNotIn("m", b6.bases)
        self.assertEqual(b6.warnings["subnormal_energy_skipped"], 1)

        # Z7: true underflow to zero (1e-25 -> sq == 0.0)
        b7 = p23.SubspaceBank()
        uf = torch.zeros(r, d_in, dtype=torch.float32)
        uf[0, 0] = 1e-25
        b7.update_from_lora_a("m", uf)
        self.assertNotIn("m", b7.bases)
        self.assertEqual(b7.warnings["true_underflow_warning"], 1)

        # Z8: NaN, Inf, and squared-sum overflow (1e25) reject update & preserve U_old
        b8 = p23.SubspaceBank()
        b8.bases["m"] = u_old.clone()
        for bad_val in [float("nan"), float("inf"), 1e25]:
            bad = torch.zeros(r, d_in, dtype=torch.float32)
            bad[0, 0] = bad_val
            b8.update_from_lora_a("m", bad)
            self.assertTrue(torch.equal(b8.bases["m"], u_old))
        self.assertEqual(b8.warnings["non_finite_subspace_input"], 3)

    # --------------------------------------------------------
    # Test 3: Seed Reproducibility & Isolation
    # --------------------------------------------------------
    def test_03_seed_reproducibility_and_isolation(self):
        s1 = p23.set_seed_frozen(1024)
        self.assertTrue(torch.backends.cudnn.deterministic)
        self.assertFalse(torch.backends.cudnn.benchmark)
        self.assertIn("Data_Split_Seed=42", s1)
        self.assertIn("Train_Seed=1024", s1)
        r1 = (random.random(), float(np.random.rand()), float(torch.randn(1).item()))

        p23.set_seed_frozen(1024)
        r2 = (random.random(), float(np.random.rand()), float(torch.randn(1).item()))
        self.assertEqual(r1, r2)

    # --------------------------------------------------------
    # Test 4A: R_removed & tau=+inf equivalence to strict
    # --------------------------------------------------------
    def test_04a_r_removed_and_tau_inf(self):
        self.assertEqual(p23.compute_r_removed(0.0, 10.0), 0.0)
        self.assertAlmostEqual(p23.compute_r_removed(10.0, 10.0), 1.0, places=9)
        self.assertAlmostEqual(p23.compute_r_removed(1.8, 10.0), 0.18, places=9)
        self.assertEqual(p23.compute_r_removed(0.0, 0.0), 0.0)
        # Multi-layer global aggregation: (0.18 + 0.0) / (2.0 + 2.0) = 0.045
        self.assertAlmostEqual(p23.compute_r_removed(0.18 + 0.0, 2.0 + 2.0), 0.045, places=9)

        # tau=+inf in agso mode equals strict mode AND records gate_ratio == 1.0
        torch.manual_seed(7)
        q, _ = torch.linalg.qr(torch.randn(32, 6, dtype=torch.float64))
        bank_inf = p23.SubspaceBank()
        bank_inf.bases["m"] = q.float()
        bank_strict = p23.SubspaceBank()
        bank_strict.bases["m"] = q.float()

        g = torch.randn(4, 32)
        g_inf, (rem_inf, orig_inf) = bank_inf.project_grad_agso("m", g, tau=float("inf"), selective_mode="agso", return_energy_stats=True)
        g_str, (rem_str, orig_str) = bank_strict.project_grad_agso("m", g, selective_mode="strict", return_energy_stats=True)
        self.assertLessEqual(float(torch.linalg.norm(g_inf - g_str).item()), 1e-6)
        self.assertEqual(bank_inf.conflict_ratios[-1], 1.0)
        self.assertAlmostEqual(p23.compute_r_removed(rem_inf, orig_inf), p23.compute_r_removed(rem_str, orig_str), places=6)

    # --------------------------------------------------------
    # Test 4C: GSM8K Parser & Dual Failure Rates
    # --------------------------------------------------------
    def test_04c_gsm8k_parser_and_dual_failure_rates(self):
        preds = [
            "Step 1: 2+2=4.\n#### 4",
            "The answer is 1,250 dollars.",
            "No numbers here at all.",
            "Compute 3*5=15.\n#### 15",
        ]
        golds = ["4", "1250", "99", "16"]
        res = p23.evaluate_gsm8k_predictions(preds, golds)
        self.assertAlmostEqual(res["accuracy"], 50.0, places=6)
        self.assertAlmostEqual(res["strict_hash_failure_rate"], 0.5, places=6)
        self.assertAlmostEqual(res["total_extraction_failure_rate"], 0.25, places=6)
        self.assertEqual(len(res["records"]), 4)
        self.assertEqual(res["records"][2]["pred_txt"], "No numbers here at all.")

    # --------------------------------------------------------
    # Test 5: Diagnostics Non-Interference (Loss, Params, RNG)
    # --------------------------------------------------------
    def test_05_diagnostics_non_interference(self):
        def _run_two_steps(enable_diag: bool):
            p23.set_seed_frozen(99)
            a = torch.nn.Parameter(torch.randn(4, 32))
            x = torch.randn(2, 32)
            opt = torch.optim.AdamW([a], lr=1e-3)
            bank = p23.SubspaceBank()
            bank.update_from_lora_a("m", torch.randn(4, 32), return_diagnostics=enable_diag)
            losses = []
            for _ in range(2):
                opt.zero_grad()
                loss = torch.sum((x @ a.t()) ** 2)
                loss.backward()
                a.grad, _ = bank.project_grad_agso("m", a.grad, tau=-0.15, return_energy_stats=enable_diag)
                opt.step()
                losses.append(float(loss.item()))
            rng_probe = (random.random(), float(np.random.rand()), float(torch.randn(1).item()))
            return losses, a.detach().clone(), rng_probe

        l_off, p_off, rng_off = _run_two_steps(False)
        l_on, p_on, rng_on = _run_two_steps(True)
        self.assertEqual(l_off, l_on)
        self.assertTrue(torch.equal(p_off, p_on))
        self.assertEqual(rng_off, rng_on)

    # --------------------------------------------------------
    # Tests F1, F2, F3: Layer Scopes, b_norm_mode, svd_mode
    # --------------------------------------------------------
    def test_06_f1_f2_f3_controls(self):
        # 28-layer Qwen mid = [8..21] (14 layers); 24-layer SmolLM2 mid = [7..18] (12 layers)
        qwen_mid = [i for i in range(28) if p23.layer_in_scope(f"model.layers.{i}.q_proj", "mid", 28)]
        smol_mid = [i for i in range(24) if p23.layer_in_scope(f"model.layers.{i}.q_proj", "mid", 24)]
        self.assertEqual(qwen_mid, list(range(8, 22)))
        self.assertEqual(smol_mid, list(range(7, 19)))

        # layer_matched_sum scales 14 mid layers by 28/14 = 2.0x vs raw_sum
        named_params = []
        snaps = {}
        for i in range(28):
            nm = f"model.layers.{i}.self_attn.q_proj.lora_B.default.weight"
            p = torch.nn.Parameter(torch.ones(2, 2))
            named_params.append((nm, p))
            snaps[nm] = torch.zeros(2, 2)
        raw_mid = p23.compute_b_anchor_loss(named_params, snaps, b_anchor_layers="mid", b_norm_mode="raw_sum", num_layers=28)
        matched_mid = p23.compute_b_anchor_loss(named_params, snaps, b_anchor_layers="mid", b_norm_mode="layer_matched_sum", num_layers=28)
        self.assertAlmostEqual(float(matched_mid.item()) / float(raw_mid.item()), 2.0, places=6)

        # svd_mode="norm_cols" retains weak orthogonal column even alongside strong basis
        q21, _ = torch.linalg.qr(torch.randn(64, 21, dtype=torch.float64))
        b_norm = p23.SubspaceBank(svd_mode="norm_cols")
        b_norm.bases["m"] = q21[:, :4].float()
        weak_orth = torch.zeros(1, 64, dtype=torch.float32)
        weak_orth[0] = q21[:, 4].float() * 1e-7
        b_norm.update_from_lora_a("m", weak_orth)
        res = p23.evaluate_subspace_metrics(q21[:, 4:5].float(), b_norm.bases["m"])
        self.assertAlmostEqual(res["novel_a_subspace_coverage"], 1.0, places=5)

    # --------------------------------------------------------
    # Analytical & Boundary Subspace Metric Tests (#1 to #11c)
    # --------------------------------------------------------
    def test_07_analytical_and_boundary_subspace_metrics_1_to_11c(self):
        eye = torch.eye(8, dtype=torch.float64)
        e1, e2, e3, e4, e5 = [eye[:, i : i + 1] for i in range(5)]

        # #1: 1 detected covers 2 true via (e1+e2)/sqrt(2)
        q1 = torch.cat([e1, e2], dim=1)
        u1 = (e1 + e2) / math.sqrt(2.0)
        r1 = p23.evaluate_subspace_metrics(q1, u1)
        self.assertAlmostEqual(r1["subspace_miss_fraction"], 0.5, places=12)
        self.assertAlmostEqual(r1["uncovered_gt_energy"], 0.5, places=12)
        self.assertEqual(r1["spurious_subspace_dim"], 0)
        self.assertAlmostEqual(r1["spurious_subspace_energy"], 0.0, places=12)
        self.assertAlmostEqual(r1["rank_deficit_fraction"], 0.5, places=12)

        # #2: 1 true + 1 spurious
        u2 = torch.cat([e1, e5], dim=1)
        r2 = p23.evaluate_subspace_metrics(e1, u2)
        self.assertAlmostEqual(r2["subspace_miss_fraction"], 0.0, places=12)
        self.assertEqual(r2["spurious_subspace_dim"], 1)
        self.assertAlmostEqual(r2["spurious_subspace_energy"], 1.0, places=12)

        # #3 & #4: Orthogonal rotation invariance on U_det and Q_perp
        rot45 = torch.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=torch.float64) / math.sqrt(2.0)
        r3 = p23.evaluate_subspace_metrics(e1, u2 @ rot45)
        self.assertEqual(r3["spurious_subspace_dim"], 1)
        self.assertAlmostEqual(r3["spurious_subspace_energy"], 1.0, places=12)
        r4 = p23.evaluate_subspace_metrics(q1 @ rot45, u1)
        self.assertAlmostEqual(r4["subspace_miss_fraction"], 0.5, places=12)
        self.assertEqual(r4["spurious_subspace_dim"], 0)

        # #5, #6, #7
        q5 = torch.cat([e1, e2, e3, e4], dim=1)
        r5 = p23.evaluate_subspace_metrics(q5, q5)
        self.assertAlmostEqual(r5["subspace_miss_fraction"], 0.0, places=12)
        self.assertEqual(r5["spurious_subspace_dim"], 0)

        r6 = p23.evaluate_subspace_metrics(torch.cat([e1, e2], dim=1), torch.cat([e3, e4], dim=1))
        self.assertAlmostEqual(r6["subspace_miss_fraction"], 1.0, places=12)
        self.assertEqual(r6["spurious_subspace_dim"], 2)
        self.assertAlmostEqual(r6["spurious_subspace_energy"], 2.0, places=12)

        r7 = p23.evaluate_subspace_metrics(torch.cat([e1, e2], dim=1), q5)
        self.assertAlmostEqual(r7["subspace_miss_fraction"], 0.0, places=12)
        self.assertEqual(r7["spurious_subspace_dim"], 2)
        self.assertAlmostEqual(r7["spurious_subspace_energy"], 2.0, places=12)

        # #8: Empty boundaries
        empty = torch.zeros(8, 0, dtype=torch.float64)
        r8a = p23.evaluate_subspace_metrics(q5, empty)
        self.assertEqual((r8a["subspace_miss_fraction"], r8a["spurious_subspace_dim"], r8a["rank_deficit_fraction"]), (1.0, 0, 1.0))
        r8b_empty = p23.evaluate_subspace_metrics(empty, torch.cat([e1, e2], dim=1))
        self.assertIsNone(r8b_empty["subspace_miss_fraction"])
        self.assertEqual(r8b_empty["spurious_subspace_dim"], 2)
        r8c = p23.evaluate_subspace_metrics(empty, empty)
        self.assertIsNone(r8c["subspace_miss_fraction"])
        self.assertEqual(r8c["spurious_subspace_dim"], 0)

        # #8b: 60-degree 1D simultaneous non-zero counterexample
        u60 = math.cos(math.radians(60.0)) * e1 + math.sin(math.radians(60.0)) * e5
        r60 = p23.evaluate_subspace_metrics(e1, u60)
        self.assertAlmostEqual(r60["subspace_miss_fraction"], 1.0, places=12)
        self.assertAlmostEqual(r60["uncovered_gt_energy"], 0.75, places=12)
        self.assertEqual(r60["spurious_subspace_dim"], 1)
        self.assertAlmostEqual(r60["spurious_subspace_energy"], 0.75, places=12)
        self.assertAlmostEqual(r60["rank_deficit_fraction"], 0.0, places=12)

        # #9A/#9B/#9C: 45-degree boundary + 44.99 vs 45.01
        u45 = (e1 + e5) / math.sqrt(2.0)
        r9_fp64 = p23.evaluate_subspace_metrics(e1, u45)
        self.assertTrue(r9_fp64["boundary_ambiguous"])
        self.assertEqual(r9_fp64["m_cov"] + r9_fp64["spurious_subspace_dim"], 1)
        r9_fp32 = p23.evaluate_subspace_metrics(e1.float(), u45.float())
        self.assertTrue(r9_fp32["boundary_ambiguous"])
        self.assertEqual(r9_fp32["m_cov"] + r9_fp32["spurious_subspace_dim"], 1)

        u4499 = math.cos(math.radians(44.99)) * e1 + math.sin(math.radians(44.99)) * e5
        u4501 = math.cos(math.radians(45.01)) * e1 + math.sin(math.radians(45.01)) * e5
        r_lo = p23.evaluate_subspace_metrics(e1, u4499)
        r_hi = p23.evaluate_subspace_metrics(e1, u4501)
        self.assertEqual((r_lo["subspace_miss_fraction"], r_lo["spurious_subspace_dim"], r_lo["boundary_ambiguous"]), (0.0, 0, False))
        self.assertEqual((r_hi["subspace_miss_fraction"], r_hi["spurious_subspace_dim"], r_hi["boundary_ambiguous"]), (1.0, 1, False))

        # #10a/#10b/#10c: Strict 3 input validation error classes
        with self.assertRaises(p23.InvalidShapeError):
            p23.evaluate_subspace_metrics(torch.ones(8), e1)
        with self.assertRaises(p23.InvalidShapeError):
            p23.evaluate_subspace_metrics(torch.eye(6, 1, dtype=torch.float64), e1)
        bad_nan = e1.clone()
        bad_nan[0, 0] = float("nan")
        with self.assertRaises(p23.NonFiniteInputError):
            p23.evaluate_subspace_metrics(bad_nan, e1)
        with self.assertRaises(p23.InvalidNonOrthonormalInputError):
            p23.evaluate_subspace_metrics(2.0 * e1, e1)

        # #11b/#11c: Mild numeric clip vs NUMERIC_BOUND_VIOLATION
        raw_m, clip_m = p23.clip_metric_checked(-1e-7, 0.0, 1.0, tau_clip=1e-5)
        self.assertEqual(raw_m, -1e-7)
        self.assertEqual(clip_m, 0.0)
        with self.assertRaises(p23.NumericBoundViolationError):
            p23.clip_metric_checked(-0.05, 0.0, 1.0, tau_clip=1e-5)
        with self.assertRaises(p23.NumericBoundViolationError):
            p23.clip_metric_checked(2.05, 0.0, 2.0, tau_clip=1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
