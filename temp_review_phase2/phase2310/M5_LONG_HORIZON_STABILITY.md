# Phase 2.3.10 — 100-Step × 3-Seed Long-Horizon M5 Stability Audit

**Execution Kernel**: `merivirrat/agso-lora-phase2310-m5-closure` (CPU-only)  
**Evidence Artifact**: `temp_review_phase2/phase2310/output/task7_m5_long_horizon_100steps.csv`

## 1. Experimental Setup
To verify that M5 post-AdamW correction does not destabilize AdamW momentum, explode LoRA parameter norms, or induce loss oscillation over long horizons, we ran **100 consecutive AdamW + M5 steps** across **3 independent seeds** (`42`, `123`, `456`) and **2 historical conflict regimes**:
- `angle_30deg`: Mildly aligned / low-conflict historical anchor.
- `angle_150deg`: Strongly conflicting historical anchor forcing sustained M5 activation.

Total evaluated steps: **6 runs × 100 steps = 600 steps**.

## 2. Full 100-Step Trajectory Results (6/6 PASS)

| Seed | Regime | Satisfied Steps | Activated Steps | Rollbacks | Mean Corr Ratio | Loss Start | Loss End | Loss Increase Steps | Final `‖A‖_F` | Final `‖B‖_F` | Mean AdamW Mom Div | Zero Silent Viol |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `42` | `angle_30deg` | `100/100` | `0` | `0` | `0.0000` | `1.2086` | `0.8144` | `0` | `2.2738` | `2.2220` | `0.0000` | **True** |
| `42` | `angle_150deg` | `100/100` | `100` | `0` | `0.1649` | `1.2086` | `0.8157` | `0` | `2.3571` | `2.1958` | `0.2783` | **True** |
| `123` | `angle_30deg` | `100/100` | `0` | `0` | `0.0000` | `0.9989` | `0.7236` | `0` | `2.1422` | `2.2172` | `0.0000` | **True** |
| `123` | `angle_150deg` | `100/100` | `100` | `0` | `0.2236` | `0.9989` | `0.7265` | `0` | `2.0994` | `2.2342` | `0.2445` | **True** |
| `456` | `angle_30deg` | `100/100` | `45` | `0` | `0.0500` | `1.1598` | `0.7751` | `0` | `2.0979` | `1.9017` | `0.2693` | **True** |
| `456` | `angle_150deg` | `100/100` | `73` | `0` | `0.0358` | `1.1598` | `0.7751` | `0` | `2.0980` | `1.9016` | `0.2542` | **True** |

## 3. Key Stability Observations
1. **100% Constraint Satisfaction Over 600 Steps**: Every single step across all 6 runs satisfied the effective weight constraint with **0 silent violations** and **0 rollbacks**.
2. **Monotonic Loss Convergence Without Oscillation**: `loss_increase_steps = 0` in all 6 runs, and final loss under strong conflict (`angle_150deg`: `0.8157`, `0.7265`, `0.7751`) remained within `0.0000–0.0029` of the low-conflict baseline (`0.8144`, `0.7236`, `0.7751`).
3. **Bounded Parameter Norms & Controlled Momentum Divergence**: `‖A‖_F` (`2.10–2.36`) and `‖B‖_F` (`1.90–2.23`) remained tightly bounded; mean AdamW first-moment divergence (`0.24–0.28` when active) remained stable without runaway drift.
4. **Scope Caveat**: This is a synthetic quadratic-loss multi-step audit on CPU; real transformer non-convex optimization with stochastic mini-batches and gradient clipping remains to be observed in the controlled M1–M5 GPU pilot.

## 4. Verdict
**PASS** — M5 demonstrates monotonic convergence, 600/600 constraint satisfaction, bounded norms, and zero oscillation across 100-step × 3-seed synthetic trajectories.
