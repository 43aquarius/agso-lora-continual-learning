import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("paper/figures", exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

COLORS = {
    "A_seq_lora": "#64748b",      # slate
    "C_b_anchor_0005": "#0f766e", # teal
    "B_b_anchor_005": "#1d4ed8",  # primary blue
}
LABELS = {
    "A_seq_lora": "Seq LoRA",
    "C_b_anchor_0005": r"B-anchor ($\lambda_B=0.005$)",
    "B_b_anchor_005": r"B-anchor ($\lambda_B=0.05$)",
}
SEED_MARKERS = {42: "o", 1024: "s", 2026: "^"}

df = pd.read_csv("data/phase24_banchor_3seed_results/per_seed_metrics.csv")
pdiff = pd.read_csv("data/phase24_banchor_3seed_results/paired_diffs.csv")
gd = pd.read_csv("data/phase24_banchor_3seed_results/gradient_diagnostics_3seed.csv")
abl = pd.read_csv("data/phase24_ablation_screen/metrics_summary.csv")
svd = pd.read_csv("data/phase24_mechanism_validation/svd_mode_comparison.csv")
anc = pd.read_csv("data/phase24_mechanism_validation/anchor_strength_comparison.csv")

# ==============================================================================
# Figure 1: 3-Seed Main Results & Paired Gains
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

groups = ["A_seq_lora", "C_b_anchor_0005", "B_b_anchor_005"]
metrics = [
    ("OP", "OP (%)"),
    ("CCS", "CCS"),
    ("HeldOut_Final", "MMLU-mini (%)"),
    ("T3_GSM8K_Final", "GSM8K Final (%)"),
]

x = np.arange(len(metrics))
width = 0.25

for i, g in enumerate(groups):
    sub = df[df["group_id"] == g]
    means = [sub[m[0]].mean() for m in metrics]
    stds = [sub[m[0]].std(ddof=1) for m in metrics]
    pos = x + (i - 1) * width
    bars = ax1.bar(
        pos, means, width, yerr=stds, capsize=3,
        color=COLORS[g], alpha=0.85, edgecolor="black", linewidth=0.5,
        label=LABELS[g], error_kw={"elinewidth": 1.0, "ecolor": "#1e293b"}
    )
    # Overlay individual seeds
    for j, m in enumerate(metrics):
        for _, row in sub.iterrows():
            s = int(row["seed"])
            jitter = {42: -0.04, 1024: 0.0, 2026: 0.04}[s]
            ax1.scatter(
                pos[j] + jitter, row[m[0]],
                marker=SEED_MARKERS[s], s=18, color="white",
                edgecolor="#0f172a", linewidth=0.7, zorder=5
            )
    for j, val in enumerate(means):
        ax1.text(pos[j], val + stds[j] + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7)

ax1.set_xticks(x)
ax1.set_xticklabels([m[1] for m in metrics])
ax1.set_ylim(0, 102)
ax1.set_ylabel("Score / Accuracy (%)")
ax1.set_title("(a) 3-Seed Main Performance (Mean $\\pm$ SD, $n=3$)")
ax1.grid(axis="y", linestyle="--", alpha=0.3)
ax1.legend(loc="upper right", frameon=True, framealpha=0.9)

# Panel (b): BWT comparison + Paired gains of B_005 - A_seq
bwt_means = [df[df["group_id"] == g]["BWT"].mean() for g in groups]
bwt_stds = [df[df["group_id"] == g]["BWT"].std(ddof=1) for g in groups]

sub_pair = pdiff[(pdiff["comparison"] == "B_005_minus_A_seq") & (pdiff["seed"].isin(["42", "1024", "2026"]))]
pair_metrics = ["dOP", "dBWT", "dCCS"]
pair_labels = [r"$\Delta$OP", r"$\Delta$BWT", r"$\Delta$CCS"]

x2_left = np.arange(3)
ax2_pos = np.arange(6)
# Left 3 bars: BWT (negative); Right 3 bars: Paired Gains (0.05 - Seq)
for i, g in enumerate(groups):
    sub = df[df["group_id"] == g]
    m, s = sub["BWT"].mean(), sub["BWT"].std(ddof=1)
    ax2.bar(i, m, 0.58, yerr=s, capsize=3, color=COLORS[g], alpha=0.85, edgecolor="black", linewidth=0.5)
    for _, row in sub.iterrows():
        sd = int(row["seed"])
        jitter = {42: -0.1, 1024: 0.0, 2026: 0.1}[sd]
        ax2.scatter(i + jitter, row["BWT"], marker=SEED_MARKERS[sd], s=18, color="white", edgecolor="#0f172a", linewidth=0.7, zorder=5)
    ax2.text(i, m - s - 1.0, f"{m:.2f}", ha="center", va="top", fontsize=7)

for k, pm in enumerate(pair_metrics):
    vals = sub_pair[pm].astype(float)
    m, s = vals.mean(), vals.std(ddof=1)
    idx = 3.4 + k
    ax2.bar(idx, m, 0.58, yerr=s, capsize=3, color="#2563eb", alpha=0.65, edgecolor="black", linewidth=0.5, hatch="//")
    for _, row in sub_pair.iterrows():
        sd = int(row["seed"])
        jitter = {42: -0.1, 1024: 0.0, 2026: 0.1}[sd]
        ax2.scatter(idx + jitter, float(row[pm]), marker=SEED_MARKERS[sd], s=18, color="white", edgecolor="#0f172a", linewidth=0.7, zorder=5)
    ax2.text(idx, m + s + 0.8, f"+{m:.2f}", ha="center", va="bottom", fontsize=7)

ax2.axhline(0, color="black", linewidth=0.8)
ax2.axvline(2.7, color="#94a3b8", linestyle=":", linewidth=1.0)
ax2.set_xticks([0, 1, 2, 3.4, 4.4, 5.4])
ax2.set_xticklabels(["Seq\nLoRA", r"$\lambda_B$="+"\n0.005", r"$\lambda_B$="+"\n0.05", r"$\Delta$OP", r"$\Delta$BWT", r"$\Delta$CCS"])
ax2.set_ylim(-14.5, 14.5)
ax2.set_ylabel("Percentage Points (pp)")
ax2.set_title(r"(b) BWT & Paired Gains ($\lambda_B=0.05$ vs Seq)")
ax2.grid(axis="y", linestyle="--", alpha=0.3)

plt.tight_layout()
plt.savefig("paper/figures/fig1_three_seed_main.pdf", bbox_inches="tight")
plt.savefig("paper/figures/fig1_three_seed_main.png", bbox_inches="tight", dpi=200)
plt.close()

# ==============================================================================
# Figure 2: Task-Level Forgetting & GSM8K Format Collapse
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.7), gridspec_kw={"width_ratios": [1.3, 1.0]})

fgt_cols = [
    ("T1_Fin_Fgt", "T1\nFinance"),
    ("T2_ARC_Fgt", "T2\nARC"),
    ("T3_GSM8K_Fgt", "T3\nGSM8K"),
    ("T4_BoolQ_Fgt", "T4\nBoolQ"),
    ("T5_CSQA_Fgt", "T5\nCSQA"),
]
x = np.arange(len(fgt_cols))
width = 0.25

for i, g in enumerate(groups):
    sub = df[df["group_id"] == g]
    means = [sub[c[0]].mean() for c in fgt_cols]
    stds = [sub[c[0]].std(ddof=1) for c in fgt_cols]
    pos = x + (i - 1) * width
    ax1.bar(
        pos, means, width, yerr=stds, capsize=2.5,
        color=COLORS[g], alpha=0.85, edgecolor="black", linewidth=0.5,
        label=LABELS[g], error_kw={"elinewidth": 0.9, "ecolor": "#1e293b"}
    )

ax1.axhline(0, color="black", linewidth=0.8)
ax1.set_xticks(x)
ax1.set_xticklabels([c[1] for c in fgt_cols])
ax1.set_ylabel("Forgetting: Final $-$ Learn (pp)")
ax1.set_ylim(-40, 15)
ax1.set_title("(a) Per-Task Forgetting Breakdown ($n=3$, Mean $\\pm$ SD)")
ax1.grid(axis="y", linestyle="--", alpha=0.3)
ax1.legend(loc="lower right", frameon=True, framealpha=0.9)

# Panel (b): GSM8K Strict vs Total Extraction Failure (T3 vs T6)
stages = ["T3 Strict", "T6 Strict", "T3 Total", "T6 Total"]
fail_cols = ["GSM8K_T3_StrictFail", "GSM8K_T6_StrictFail", "GSM8K_T3_TotalFail", "GSM8K_T6_TotalFail"]
x2 = np.arange(len(stages))
for i, g in enumerate(groups):
    sub = df[df["group_id"] == g]
    means = [sub[c].mean() * 100.0 for c in fail_cols]
    stds = [sub[c].std(ddof=1) * 100.0 for c in fail_cols]
    pos = x2 + (i - 1) * width
    ax2.bar(
        pos, means, width, yerr=stds, capsize=2.5,
        color=COLORS[g], alpha=0.85, edgecolor="black", linewidth=0.5,
        label=LABELS[g], error_kw={"elinewidth": 0.9, "ecolor": "#1e293b"}
    )
    for j, val in enumerate(means):
        if val == 0.0:
            ax2.text(pos[j], 1.5, "0%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=COLORS[g])
        elif j in (1, 3):
            ax2.text(pos[j], val + stds[j] + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.5)

ax2.axvline(1.5, color="#94a3b8", linestyle=":", linewidth=1.0)
ax2.set_xticks(x2)
ax2.set_xticklabels(["After T3\nStrict Fail", "After T6\nStrict Fail", "After T3\nTotal Fail", "After T6\nTotal Fail"])
ax2.set_ylim(0, 122)
ax2.set_ylabel("Failure Rate (%)")
ax2.set_title("(b) GSM8K Strict-Format vs. Extraction Failure")
ax2.grid(axis="y", linestyle="--", alpha=0.3)

plt.tight_layout()
plt.savefig("paper/figures/fig2_task_forgetting_gsm8k.pdf", bbox_inches="tight")
plt.savefig("paper/figures/fig2_task_forgetting_gsm8k.png", bbox_inches="tight", dpi=200)
plt.close()

# ==============================================================================
# Figure 3: Negative A-Projection Ablations & B-Anchor Drift Diagnostics
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

# Panel (a): Single-seed (s=42) OP vs BWT scatter across all ablations
pts = [
    ("Seq LoRA", 69.72, -5.752, "#64748b", "o", (-46, -2)),
    (r"B-anchor ($\lambda_B=0.05$)", 70.9033, -3.666, "#1d4ed8", "D", (-95, 10)),
    (r"B-anchor ($\lambda_B=0.01$)", 68.055, -4.918, "#3b82f6", "s", (-50, -14)),
    (r"B-anchor ($\lambda_B=0.005$)", 71.0417, -3.500, "#0f766e", "^", (-102, -4)),
    (r"mid-agso ($\tau=0, \lambda_B=0.05$)", 71.39, -2.666, "#7c3aed", "P", (-85, 16)),
    (r"A-proj ($\tau=+\infty$, raw)", 70.14, -2.830, "#d97706", "v", (-32, -16)),
    (r"A-proj ($\tau=0$, raw)", 65.9033, -8.250, "#dc2626", "X", (8, -3)),
    (r"A-proj ($\tau=0$, norm_cols)", 61.18, -16.584, "#991b1b", "*", (8, 2)),
]

for lbl, op, bwt, col, mk, offset in pts:
    ax1.scatter(bwt, op, color=col, marker=mk, s=55, edgecolor="black", linewidth=0.6, zorder=4)
    ax1.annotate(
        lbl, (bwt, op), xytext=offset, textcoords="offset points", fontsize=6.8,
        arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6, shrinkA=0, shrinkB=3)
    )

ax1.set_xlabel("Backward Transfer: BWT (%)")
ax1.set_ylabel("Overall Performance: OP (%)")
ax1.set_xlim(-18.5, 0.5)
ax1.set_ylim(59.5, 73.5)
ax1.set_title("(a) Phase 2.4 Negative A-Proj Ablations ($s=42$)")
ax1.grid(True, linestyle="--", alpha=0.3)

# Panel (b): 3-Seed Mid-Layer Drift^2 (log scale) & Step-wise Ratio P50
tasks = ["T2_ARC_Science", "T3_GSM8K_Math", "T4_BoolQ", "T5_CommonsenseQA", "T6_AGNews"]
t_short = ["T2\nARC", "T3\nGSM8K", "T4\nBoolQ", "T5\nCSQA", "T6\nAGNews"]
x3 = np.arange(len(tasks))
w3 = 0.34

drift_005 = [gd[(gd["group_id"]=="B_b_anchor_005") & (gd["task"]==t)]["drift_sq_mid"].mean() for t in tasks]
drift_0005 = [gd[(gd["group_id"]=="C_b_anchor_0005") & (gd["task"]==t)]["drift_sq_mid"].mean() for t in tasks]

ax2.bar(x3 - w3/2, drift_0005, w3, color="#0f766e", alpha=0.82, edgecolor="black", linewidth=0.5, label=r"$\lambda_B=0.005$ Mid Drift$^2$")
ax2.bar(x3 + w3/2, drift_005, w3, color="#1d4ed8", alpha=0.88, edgecolor="black", linewidth=0.5, label=r"$\lambda_B=0.05$ Mid Drift$^2$")
ax2.set_yscale("log")
ax2.set_ylim(0.1, 40)
ax2.set_xticks(x3)
ax2.set_xticklabels(t_short)
ax2.set_ylabel(r"Mid-Layer $\Delta B$ Drift$^2$ (log scale)")
ax2.set_title(r"(b) Mid-Layer $B$ Drift Suppression & Step Grad Ratio ($n=3$)")
ax2.grid(axis="y", linestyle="--", alpha=0.3)

ax2_r = ax2.twinx()
ax2_r.spines["top"].set_visible(False)
p50_005 = [gd[(gd["group_id"]=="B_b_anchor_005") & (gd["task"]==t)]["step_ratio_P50"].mean() for t in tasks]
p50_0005 = [gd[(gd["group_id"]=="C_b_anchor_0005") & (gd["task"]==t)]["step_ratio_P50"].mean() for t in tasks]
ax2_r.plot(x3, p50_005, "o-", color="#1e3a8a", linewidth=1.4, markersize=4.5, label=r"$\lambda_B=0.05$ Grad Ratio P50")
ax2_r.plot(x3, p50_0005, "s--", color="#115e59", linewidth=1.4, markersize=4.5, label=r"$\lambda_B=0.005$ Grad Ratio P50")
ax2_r.set_ylim(0, 0.24)
ax2_r.set_ylabel(r"Step-wise $\|\nabla \mathcal{L}_{\mathrm{anc}}\| / \|\nabla \mathcal{L}_{\mathrm{CE}}\|$ (P50)")

h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2_r.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=6.6)

plt.tight_layout()
plt.savefig("paper/figures/fig3_mechanism_and_ablation.pdf", bbox_inches="tight")
plt.savefig("paper/figures/fig3_mechanism_and_ablation.png", bbox_inches="tight", dpi=200)
plt.close()
print("Figures generated successfully.")
