import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_test(path):
    return json.load(open(path))["test"]


def main():
    os.makedirs("results/figures", exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 160,
    })

    # Choose best GDELT by validation MRR between default and tuned (if present)
    gdelt_path = "results/gdelt_main.json"
    if os.path.exists("results/gdelt_tuned.json"):
        g_main = json.load(open("results/gdelt_main.json"))
        g_tuned = json.load(open("results/gdelt_tuned.json"))
        if g_tuned["valid"]["mrr"] > g_main["valid"]["mrr"]:
            gdelt_path = "results/gdelt_tuned.json"

    ours = {
        "YAGO": load_test("results/yago_main.json"),
        "ICEWS14": load_test("results/icews14_main.json"),
        "WIKI": load_test("results/wiki_main.json"),
        "GDELT": load_test(gdelt_path),
    }

    paper_rme = {
        "YAGO": {"mrr": 0.952, "hits1": 0.944, "hits3": 0.961, "hits10": 0.999},
        "ICEWS14": {"mrr": 0.431, "hits1": 0.301, "hits3": 0.449, "hits10": 0.723},
        "WIKI": {"mrr": 0.983, "hits1": 0.981, "hits3": 0.995, "hits10": 0.998},
        "GDELT": {"mrr": 0.223, "hits1": 0.144, "hits3": 0.236, "hits10": 0.591},
    }
    paper_best_base = {
        "YAGO": {"mrr": 0.945, "hits1": 0.912, "hits3": 0.984, "hits10": 0.999},
        "ICEWS14": {"mrr": 0.426, "hits1": 0.293, "hits3": 0.538, "hits10": 0.710},
        "WIKI": {"mrr": 0.981, "hits1": 0.974, "hits3": 0.995, "hits10": 0.999},
        "GDELT": {"mrr": 0.213, "hits1": 0.112, "hits3": 0.253, "hits10": 0.438},
    }

    # --- Figure 1: Main Benchmark Comparison across all 4 datasets ---
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    metrics = ["mrr", "hits1", "hits3", "hits10"]
    labels = ["MRR", "Hits@1", "Hits@3", "Hits@10"]
    x = np.arange(len(metrics))
    w = 0.26
    for ax, ds in zip(axes, ["YAGO", "ICEWS14", "WIKI", "GDELT"]):
        b_vals = [paper_best_base[ds][m] for m in metrics]
        p_vals = [paper_rme[ds][m] for m in metrics]
        o_vals = [ours[ds][m] for m in metrics]
        ax.bar(x - w, b_vals, w, label="Best Baseline (Paper)", color="#94a3b8")
        ax.bar(x, p_vals, w, label="RME (Paper)", color="#2563eb")
        ax.bar(x + w, o_vals, w, label="RME (Ours)", color="#10b981")
        ax.set_title(ds, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 1.08 if ds in ("YAGO", "WIKI") else 0.85)
        for i in range(len(metrics)):
            ax.text(x[i] + w, o_vals[i] + 0.015, f"{o_vals[i]:.3f}", ha="center", va="bottom", fontsize=7, color="#065f46")
    axes[0].set_ylabel("Score (Raw Setting)")
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig("results/figures/fig_main_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Reproduced Figure 5 (Decay Factor on WIKI) ---
    lams = [0.7, 0.8, 0.9, 1.0, 1.1]
    lam_paths = [
        "results/params/wiki_decay_0p7.json",
        "results/params/wiki_decay_0p8.json",
        "results/wiki_main.json",
        "results/params/wiki_decay_1p0.json",
        "results/params/wiki_decay_1p1.json",
    ]
    lam_mrr = [load_test(p)["mrr"] for p in lam_paths]
    lam_h1 = [load_test(p)["hits1"] for p in lam_paths]

    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.plot(lams, lam_mrr, marker="o", linewidth=2, color="#2563eb", label="MRR (Ours)")
    ax.plot(lams, lam_h1, marker="s", linewidth=2, color="#f97316", label="Hits@1 (Ours)")
    for lx, ym, yh in zip(lams, lam_mrr, lam_h1):
        ax.annotate(f"{ym:.4f}", (lx, ym), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color="#1e40af")
        ax.annotate(f"{yh:.4f}", (lx, yh), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, color="#c2410c")
    ax.set_xticks(lams)
    ax.set_xlabel("Decay Factor (λ)")
    ax.set_ylabel("Metric Value")
    ax.set_title("Reproduced Fig. 5: Impact of Decay Factor on WIKI", fontweight="bold")
    ax.set_ylim(0.974, 0.992)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig("results/figures/fig5_decay_factor.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Reproduced Figure 6 (History Length on WIKI) ---
    Ls = [1, 2, 3, 4, 5]
    L_paths = [
        "results/params/wiki_hist_L1.json",
        "results/params/wiki_hist_L2.json",
        "results/wiki_main.json",
        "results/params/wiki_hist_L4.json",
        "results/params/wiki_hist_L5.json",
    ]
    L_mrr = [json.load(open(p))["test"]["mrr"] for p in L_paths]
    L_time = [json.load(open(p))["timing"]["total_with_extract_sec"] for p in L_paths]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))
    ax1.plot(Ls, L_time, marker="o", linewidth=2.2, color="#dc2626")
    for lx, yt in zip(Ls, L_time):
        ax1.annotate(f"{yt:.0f}s", (lx, yt), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax1.set_xticks(Ls)
    ax1.set_xlabel("History Length (L)")
    ax1.set_ylabel("Time Cost (s)")
    ax1.set_title("(a) Time Cost vs History Length (WIKI)", fontweight="bold")
    ax1.set_ylim(0, max(L_time) * 1.18)

    ax2.plot(Ls, L_mrr, marker="s", linewidth=2.2, color="#2563eb")
    for lx, ym in zip(Ls, L_mrr):
        ax2.annotate(f"{ym:.4f}", (lx, ym), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax2.set_xticks(Ls)
    ax2.set_xlabel("History Length (L)")
    ax2.set_ylabel("MRR")
    ax2.set_title("(b) MRR vs History Length (WIKI)", fontweight="bold")
    ax2.set_ylim(min(L_mrr) - 0.0015, max(L_mrr) + 0.0015)

    fig.suptitle("Reproduced Fig. 6: Effect of History Length on WIKI", fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig("results/figures/fig6_history_length.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: Fusion Ablation (Table 4) on YAGO and ICEWS14 ---
    fusions = ["main", "mean", "concat", "gate"]
    yago_f = [
        load_test("results/ablations/yago_table4_main.json")["mrr"],
        load_test("results/ablations/yago_table4_mean.json")["mrr"],
        load_test("results/ablations/yago_table4_concat.json")["mrr"],
        load_test("results/yago_main.json")["mrr"],
    ]
    icews_f = [
        load_test("results/ablations/icews14_fusion_main.json")["mrr"],
        load_test("results/ablations/icews14_fusion_mean.json")["mrr"],
        load_test("results/ablations/icews14_fusion_concat.json")["mrr"],
        load_test("results/icews14_main.json")["mrr"],
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))
    colors = ["#94a3b8", "#60a5fa", "#f59e0b", "#10b981"]
    ax1.bar(fusions, yago_f, color=colors, width=0.55)
    ax1.set_ylim(0.91, 1.005)
    ax1.set_ylabel("MRR")
    ax1.set_title("Table 4 Ablation on YAGO (MRR)", fontweight="bold")
    for i, v in enumerate(yago_f):
        ax1.text(i, v + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=9)

    ax2.bar(fusions, icews_f, color=colors, width=0.55)
    ax2.set_ylim(0.38, 0.475)
    ax2.set_ylabel("MRR")
    ax2.set_title("Supplementary Fusion Ablation on ICEWS14 (MRR)", fontweight="bold")
    for i, v in enumerate(icews_f):
        ax2.text(i, v + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig("results/figures/fig_ablations.png", bbox_inches="tight")
    plt.close(fig)

    print("Saved all 4 figures to results/figures/")
    print(f"Selected GDELT result: {gdelt_path} -> {ours['GDELT']}")


if __name__ == "__main__":
    main()
