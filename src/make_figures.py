"""Generate 4 publication-grade (300 DPI PNG + SVG) figures from results/."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# Publication styling
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

# Colorblind-safe Okabe-Ito palette
FAMILY_COLORS = {
    "Qwen2.5-7B": "#0072B2",     # Blue
    "OLMo2-7B": "#D55E00",       # Vermilion
    "Qwen2.5-3B": "#009E73",     # Bluish green
    "SmolLM2-1.7B": "#CC79A7",   # Reddish purple
    "Qwen2.5-1.5B": "#E69F00",   # Orange
}

STAGE_MARKERS = {
    "base": "o",
    "sft": "s",
    "sft_rl": "s",
    "rlvr": "^",
    "reasoning_rl": "D",
}

STAGE_LABELS = {
    "base": "Base",
    "sft": "SFT",
    "sft_rl": "Instruct (SFT+RL)",
    "rlvr": "Instruct (RLVR)",
    "reasoning_rl": "Reasoning Distill",
}


def save_fig(fig, out_dir: Path, name: str):
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.png and {name}.svg")


def fig1_main_disentanglement(df: pd.DataFrame, pred_df: pd.DataFrame, summary: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # --- Panel A: True Base BPB vs Served BPB & Black-Box 2-Factor LOFO Pred ---
    ax = axes[0]
    lo, hi = 0.70, 0.86
    ax.plot([lo, hi], [lo, hi], color="#444444", linestyle="--", linewidth=1.3, label="Perfect Base BPB (y = x)", zorder=1)

    # Plot Served BPB clipped/inset? Better: show full y up to 1.28 with shaded Base-BPB band
    # Actually let's plot Served BPB and E4 Pred on the same axes so the visual shock of R1-Distill at 1.24 is unmistakable!
    for _, r in pred_df.iterrows():
        fam = r["family"]
        col = FAMILY_COLORS[fam]
        mk = STAGE_MARKERS[r["stage"]]
        # Served BPB (faded hollow/light marker)
        ax.scatter(
            r["base_bpb"], r["served_bpb"],
            marker=mk, s=55, facecolor="none", edgecolor="#999999", linewidth=1.3, alpha=0.85, zorder=2
        )
        # Vertical connector showing collapse of RL tax
        if abs(r["served_bpb"] - r["pred_base_E4_two_factor_disentangle"]) > 0.03:
            ax.plot(
                [r["base_bpb"], r["base_bpb"]],
                [r["served_bpb"], r["pred_base_E4_two_factor_disentangle"]],
                color="#CCCCCC", linewidth=1.0, linestyle=":", zorder=1
            )
        # E4 LOFO prediction (solid colored marker)
        ax.scatter(
            r["base_bpb"], r["pred_base_E4_two_factor_disentangle"],
            marker=mk, s=78, facecolor=col, edgecolor="white", linewidth=0.9, zorder=4
        )

    # Annotate the two dramatic R1-Distill served BPB outliers & OLMo2-RLVR
    r1_7b = pred_df[pred_df["short_name"] == "R1-Distill-Qwen-7B"].iloc[0]
    r1_15b = pred_df[pred_df["short_name"] == "R1-Distill-Qwen-1.5B"].iloc[0]
    olmo_rl = pred_df[pred_df["short_name"] == "OLMo2-7B-Instruct-RLVR"].iloc[0]

    ax.annotate(
        "R1-Distill-7B\n(Served BPB = 1.110)",
        xy=(r1_7b["base_bpb"], r1_7b["served_bpb"]),
        xytext=(0.742, 1.145),
        fontsize=8.5, color="#555555",
        arrowprops=dict(arrowstyle="->", color="#888888", lw=0.9),
    )
    ax.annotate(
        "R1-Distill-1.5B\n(Served BPB = 1.243)",
        xy=(r1_15b["base_bpb"], r1_15b["served_bpb"]),
        xytext=(0.776, 1.170),
        fontsize=8.5, color="#555555",
        arrowprops=dict(arrowstyle="->", color="#888888", lw=0.9),
    )
    ax.annotate(
        "OLMo2-7B-RLVR\n(Served = 0.887)",
        xy=(olmo_rl["base_bpb"], olmo_rl["served_bpb"]),
        xytext=(0.766, 0.925),
        fontsize=8.5, color="#555555",
        arrowprops=dict(arrowstyle="->", color="#888888", lw=0.9),
    )

    ax.set_xlim(0.715, 0.840)
    ax.set_ylim(0.70, 1.29)
    ax.set_xlabel("Ground-Truth Base Pretraining BPB (White-Box)")
    ax.set_ylabel("Estimated / Served BPB")
    ax.set_title("A. Served BPB Fails Under RL; 2-Factor Black-Box Recovers Base BPB")

    # Compact legend inside panel A
    legend_handles = [
        plt.Line2D([0], [0], color="#444444", linestyle="--", lw=1.3, label="Identity (y = x)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#888888", markersize=7, label="White-Box Served BPB (r = +0.23)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#0072B2", markersize=8, label="Black-Box E4 LOFO (R² = +0.51, ρ = +0.77)"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", frameon=True, framealpha=0.92, fontsize=8.4)

    # --- Panel B: Estimator Comparison (LOFO Spearman rho & R^2) ---
    ax2 = axes[1]
    est_keys = [
        "E1_naive_cloze",
        "E2_multiT_collision",
        "E3_rank_tail_survival",
        "E4_two_factor_disentangle",
    ]
    short_labels = [
        "(a) Naive Cloze\n(T = 0.4)",
        "(b) Multi-T\nCollision H₂",
        "(c) Tail-Diversity\n& Heated Recall",
        "(d) 2-Factor\nDisentanglement",
    ]
    x = np.arange(len(est_keys))
    width = 0.34

    r2_base = [summary["estimators_vs_base_bpb"][k]["r2"] for k in est_keys]
    rho_base = [summary["estimators_vs_base_bpb"][k]["spearman_rho"] for k in est_keys]
    rho_srv = [summary["estimators_vs_served_bpb"][k]["spearman_rho"] for k in est_keys]
    perm_p = [summary["permutation_null_control"][k]["perm_p_r2"] for k in est_keys]

    bars1 = ax2.bar(x - width / 2, r2_base, width, color="#0072B2", edgecolor="white", label="LOFO R² → True Base BPB")
    bars2 = ax2.bar(x + width / 2, rho_base, width, color="#009E73", edgecolor="white", label="LOFO Spearman ρ → True Base BPB")
    ax2.plot(x + width / 2, rho_srv, color="#D55E00", marker="X", markersize=8, linewidth=1.6, linestyle=":", label="LOFO Spearman ρ → Served BPB")

    ax2.axhline(0, color="#333333", linewidth=0.9)
    for b, p in zip(bars1, perm_p):
        h = b.get_height()
        star = "***" if p <= 0.001 else ("*" if p <= 0.05 else "n.s.")
        va = "bottom" if h >= 0 else "top"
        offset = 0.025 if h >= 0 else -0.03
        ax2.text(b.get_x() + b.get_width() / 2, h + offset, f"{h:+.2f}\n({star})", ha="center", va=va, fontsize=8.2, fontweight="bold", color="#005282")

    for b in bars2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.025, f"{h:+.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#006E4E")

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=9.2)
    ax2.set_ylim(-0.55, 1.02)
    ax2.set_ylabel("Out-of-Family Metric (LOFO Cross-Validation)")
    ax2.set_title("B. Strictly Black-Box Estimators: Base BPB vs. Served BPB")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.4)

    fig.tight_layout(w_pad=2.5)
    save_fig(fig, out_dir, "fig1_main_disentanglement")


def fig2_collision_sharpening(df: pd.DataFrame, summary: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # --- Panel A: Multi-T Collision Entropy Curves for the 3 Full Triplets ---
    ax = axes[0]
    temps = [0.4, 0.8, 1.2, 1.6]
    linestyles = {0: "-", 1: "--", 2: ":"}
    triplet_fams = ["OLMo2-7B", "Qwen2.5-7B", "Qwen2.5-1.5B"]

    for fam in triplet_fams:
        sub = df[df["family"] == fam].sort_values("stage_order")
        col = FAMILY_COLORS[fam]
        for _, r in sub.iterrows():
            ys = [r["h2_04"], r["h2_08"], r["h2_12"], r["h2_16"]]
            st_lbl = "Base" if r["stage_order"] == 0 else ("SFT/Inst" if r["stage_order"] == 1 else ("RLVR" if r["stage"] == "rlvr" else "R1-Distill"))
            ax.plot(
                temps, ys,
                color=col,
                linestyle=linestyles[r["stage_order"]],
                marker=STAGE_MARKERS[r["stage"]],
                linewidth=2.0 if r["stage_order"] in (0, 2) else 1.5,
                markersize=6.5,
                alpha=0.92,
                label=f"{fam} ({st_lbl})",
            )

    ax.axhline(2.5, color="#444444", linestyle="-.", linewidth=1.1, alpha=0.8)
    ax.text(0.42, 2.63, "Iso-entropy threshold H₂ = 2.5 bits → reads out T*", fontsize=8.6, color="#333333", style="italic")

    # Highlight horizontal shift on OLMo2-7B Base -> RLVR
    ax.annotate(
        "OLMo2-RLVR horizontal shift\n(T* = 0.88 → 1.15)",
        xy=(1.15, 2.5), xytext=(1.02, 1.25),
        fontsize=8.5, color="#D55E00", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.2),
    )

    ax.set_xticks(temps)
    ax.set_xlabel("API Sampling Temperature T")
    ax.set_ylabel("Rényi-2 Collision Entropy H₂(T) [bits]")
    ax.set_title("A. Multi-Temperature Collision Curves Across Paired Triplets")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.8)

    # --- Panel B: Unsupervised beta_hat_bb vs White-Box Token Entropy ---
    ax2 = axes[1]
    x_val = df["beta_hat_bb"].values
    y_val = df["wb_entropy_tok"].values

    # Fit regression line + 95% confidence band
    slope, intercept = np.polyfit(x_val, y_val, 1)
    xs_line = np.linspace(x_val.min() - 0.04, x_val.max() + 0.04, 100)
    ys_line = slope * xs_line + intercept
    ax2.plot(xs_line, ys_line, color="#333333", linestyle="--", linewidth=1.4, zorder=1)

    for _, r in df.iterrows():
        col = FAMILY_COLORS[r["family"]]
        mk = STAGE_MARKERS[r["stage"]]
        ax2.scatter(
            r["beta_hat_bb"], r["wb_entropy_tok"],
            marker=mk, s=88, facecolor=col, edgecolor="white", linewidth=0.9, zorder=3
        )

    # Label key points without overlap
    offsets = {
        "OLMo2-7B-Instruct-RLVR": (-115, 8),
        "OLMo2-7B-Base": (8, 5),
        "Qwen2.5-7B-Instruct": (-98, -15),
        "R1-Distill-Qwen-7B": (-92, -16),
        "R1-Distill-Qwen-1.5B": (8, -2),
        "Qwen2.5-1.5B-Base": (8, 5),
        "SmolLM2-1.7B-Base": (-18, -28),
    }
    for name, (dx, dy) in offsets.items():
        r = df[df["short_name"] == name].iloc[0]
        ax2.annotate(
            f"{name.replace('-Instruct', '-Inst')}\n(τ*={r['oracle_best_tau']:.2f})",
            xy=(r["beta_hat_bb"], r["wb_entropy_tok"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=7.8, color="#222222",
            arrowprops=dict(arrowstyle="-", color="#AAAAAA", lw=0.7),
        )

    sv = summary["sharpening_validation"]
    stats_box = (
        f"Zero-Label Black-Box Sharpening:\n"
        f"• vs. WB Entropy: r = {sv['beta_hat_vs_wb_entropy_r']:+.3f} (p = {sv['beta_hat_vs_wb_entropy_p']:.4f})\n"
        f"• vs. Oracle τ*:   r = {sv['beta_hat_vs_oracle_tau_r']:+.3f} (p = {sv['beta_hat_vs_oracle_tau_p']:.4f})\n"
        f"• vs. Top-1 Prob:  r = {sv['beta_hat_vs_top1_prob_r']:+.3f} (p = {sv['beta_hat_vs_top1_prob_p']:.4f})"
    )
    ax2.text(
        0.03, 0.04, stats_box, transform=ax2.transAxes,
        fontsize=8.4, verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F7F9FC", edgecolor="#CBD5E1"),
    )

    ax2.set_xlabel("Unsupervised Black-Box Sharpening Factor β̂ (from Collision Shift)")
    ax2.set_ylabel("White-Box Mean Next-Token Entropy [bits/token]")
    ax2.set_title("B. Zero-Label Black-Box β̂ Recovers White-Box Entropy Collapse")

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, out_dir, "fig2_collision_sharpening")


def fig3_thermal_decomposition(df: pd.DataFrame, summary: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.1), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # --- Panel A: Stacked Bar of Thermal vs Non-Thermal Alignment Tax ---
    ax = axes[0]
    td = pd.DataFrame(summary["thermal_decomposition"]["per_model"]).sort_values("delta_bpb", ascending=True)
    y = np.arange(len(td))

    ax.barh(y, td["thermal_bpb_tax"], color="#0072B2", edgecolor="white", height=0.62, label="Thermal Sharpening Tax (recoverable via τ*)")
    ax.barh(y, td["nonthermal_bpb_shift"], left=td["thermal_bpb_tax"], color="#D55E00", edgecolor="white", height=0.62, label="Non-Thermal KL Shift (irrecoverable by T-scaling)")

    for i, (_, r) in enumerate(td.iterrows()):
        ax.text(
            r["delta_bpb"] + 0.008, i,
            f"+{r['delta_bpb']:.3f} ({r['thermal_pct']:.0f}% thermal, τ*={r['oracle_best_tau']:.2f})",
            va="center", ha="left", fontsize=8.3, color="#222222",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(td["short_name"], fontsize=9.2)
    ax.set_xlim(0, 0.72)
    ax.set_xlabel("Post-Training BPB Increase ΔBPB = Served BPB − Base BPB")
    ax.set_title("A. 69%–93% of RL/Reasoning BPB Tax Is Non-Thermal Shift")
    ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.10), frameon=True, framealpha=0.96, fontsize=8.0)

    # --- Panel B: Per-Domain Alignment Tax Heatmap ---
    ax2 = axes[1]
    base_map = {}
    for dom in ["news", "wikipedia", "literature", "code"]:
        base_map[dom] = df[df["stage"] == "base"].set_index("family")[f"bpb_{dom}"].to_dict()

    nb = df[df["stage"] != "base"].copy()
    nb = nb.set_index("short_name").loc[td["short_name"].values[::-1]].reset_index()

    domains = ["news", "wikipedia", "literature", "code"]
    dom_labels = ["News\n(2025–26)", "Wikipedia\n(2025–26)", "Literature\n(Fiction)", "Code\n(Python)"]
    mat = np.zeros((len(nb), len(domains)))
    for i, (_, r) in enumerate(nb.iterrows()):
        for j, dom in enumerate(domains):
            mat[i, j] = r[f"bpb_{dom}"] - base_map[dom][r["family"]]

    im = ax2.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=0.48)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if val > 0.25 else "#111111"
            ax2.text(j, i, f"+{val:.3f}", ha="center", va="center", color=txt_col, fontsize=8.6, fontweight="bold")

    ax2.set_xticks(range(len(domains)))
    ax2.set_xticklabels(dom_labels, fontsize=9.2)
    ax2.set_yticks(range(len(nb)))
    ax2.set_yticklabels(nb["short_name"], fontsize=8.8)
    ax2.grid(False)
    ax2.set_title("B. Post-Training ΔBPB Tax Across All 4 Evaluation Domains")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("ΔBPB (Served − Base)", fontsize=9.2)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, out_dir, "fig3_thermal_decomposition")


def fig4_temperature_ablation_tradeoff(df: pd.DataFrame, summary: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # --- Panel A: Temperature-Sweep Ablation ---
    ax = axes[0]
    abl_order = [
        "T=0.4 only",
        "T=0.8 only",
        "T=1.2 only",
        "T=1.6 only",
        "2-Temp (0.4, 1.2)",
        "Full 4-Temp 2-Factor",
    ]
    r2s = [summary["temperature_ablation"][k]["r2"] for k in abl_order]
    rhos = [summary["temperature_ablation"][k]["spearman_rho"] for k in abl_order]
    x = np.arange(len(abl_order))
    w = 0.36

    b1 = ax.bar(x - w / 2, r2s, w, color="#0072B2", edgecolor="white", label="LOFO R² → Base BPB")
    b2 = ax.bar(x + w / 2, rhos, w, color="#E69F00", edgecolor="white", label="LOFO Spearman ρ → Base BPB")
    ax.axhline(0, color="#333333", linewidth=0.9)

    for b in b1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + (0.025 if h >= 0 else -0.065), f"{h:+.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#005282")
    for b in b2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + (0.025 if h >= 0 else -0.065), f"{h:+.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#9E6B00")

    ax.set_xticks(x)
    ax.set_xticklabels(["T=0.4", "T=0.8", "T=1.2\n(De-sharp)", "T=1.6\n(Noise)", "2-Temp\n(0.4, 1.2)", "4-Temp\n2-Factor"], fontsize=8.8)
    ax.set_ylim(-0.60, 0.96)
    ax.set_ylabel("Out-of-Family Score (LOFO)")
    ax.set_title("A. Temperature-Sweep Ablation: T = 1.2 Undoes RL Sharpening")
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=8.5)

    # --- Panel B: Pareto Tradeoff (MAE vs Within-Family Invariance) ---
    ax2 = axes[1]
    points = [
        ("White-Box Served BPB", float(np.mean(np.abs(df["served_bpb"] - df["base_bpb"]))),
         float(df.groupby("family")["served_bpb"].std(ddof=0).mean()), "#999999", "X"),
        ("(a) Naive Cloze", summary["estimators_vs_base_bpb"]["E1_naive_cloze"]["mae"],
         summary["estimators_vs_base_bpb"]["E1_naive_cloze"]["within_family_std"], "#CC79A7", "s"),
        ("(b) Multi-T Collision", summary["estimators_vs_base_bpb"]["E2_multiT_collision"]["mae"],
         summary["estimators_vs_base_bpb"]["E2_multiT_collision"]["within_family_std"], "#E69F00", "^"),
        ("(c) Tail Survival", summary["estimators_vs_base_bpb"]["E3_rank_tail_survival"]["mae"],
         summary["estimators_vs_base_bpb"]["E3_rank_tail_survival"]["within_family_std"], "#009E73", "D"),
        ("(d) 2-Factor Disentangle", summary["estimators_vs_base_bpb"]["E4_two_factor_disentangle"]["mae"],
         summary["estimators_vs_base_bpb"]["E4_two_factor_disentangle"]["within_family_std"], "#0072B2", "o"),
    ]

    for lbl, mae, wstd, col, mk in points:
        ax2.scatter(wstd, mae, s=140, color=col, marker=mk, edgecolor="white", linewidth=1.2, zorder=4)
        dx, dy = 8, 4
        if "Served" in lbl:
            dx, dy = -125, -14
        elif "2-Factor" in lbl:
            dx, dy = 18, -16
        elif "Multi-T" in lbl:
            dx, dy = 38, 22
        elif "Tail" in lbl:
            dx, dy = 34, -2
        elif "Naive" in lbl:
            dx, dy = 18, 42
        ax2.annotate(
            f"{lbl}\n(MAE={mae:.4f}, σ={wstd:.4f})",
            xy=(wstd, mae), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.2, fontweight="bold" if "2-Factor" in lbl or "Multi-T" in lbl else "normal",
            color="#111111",
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.8) if "Served" not in lbl else None,
        )

    # Highlight Pareto frontier connecting E2 and E4
    ax2.plot(
        [points[2][2], points[4][2]],
        [points[2][1], points[4][1]],
        color="#0072B2", linestyle="--", linewidth=1.3, alpha=0.65, label="Pareto Frontier (Black-Box)"
    )

    ax2.set_xlabel("Within-Family Spread σ_within [BPB] (Lower = More RL-Invariant)")
    ax2.set_ylabel("Out-of-Family Base-BPB MAE [BPB] (Lower = More Accurate)")
    ax2.set_xlim(0.002, 0.115)
    ax2.set_ylim(0.012, 0.105)
    ax2.set_title("B. Accuracy vs. RL-Invariance Pareto Frontier")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=8.5)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, out_dir, "fig4_temperature_ablation_tradeoff")


def main():
    repo_root = Path(__file__).parent.parent
    df = pd.read_csv(repo_root / "results" / "model_metrics.csv")
    pred_df = pd.read_csv(repo_root / "results" / "model_predictions.csv")
    summary = json.loads((repo_root / "results" / "summary.json").read_text(encoding="utf-8"))

    out_dir = repo_root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig1_main_disentanglement(df, pred_df, summary, out_dir)
    fig2_collision_sharpening(df, summary, out_dir)
    fig3_thermal_decomposition(df, summary, out_dir)
    fig4_temperature_ablation_tradeoff(df, summary, out_dir)


if __name__ == "__main__":
    main()
