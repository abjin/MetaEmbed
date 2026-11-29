"""Plot average doc tokens vs nDCG@5 from eval_adaptive.py results (small multiples: model x ViDoRe group).

Usage: python scripts/budget/plot_adaptive.py <adaptive_results.json> <out.png>
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# reference categorical slots 1-3 (validated all-pairs, light surface); text in neutral inks
C_PRED, C_MATCHED, C_FIXED = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BUDGETS = (1, 4, 8, 16, 64)


def macro(results, group, get):
    vals = [get(r) for r in results.values() if r["group"] == group]
    return float(np.mean(vals))


def main(path, out):
    blob = json.load(open(path))
    taus, all_res = blob["taus"], blob["results"]
    models = list(all_res)
    fig, axes = plt.subplots(len(models), 2, figsize=(11, 3.6 * len(models)), squeeze=False)
    for i, tag in enumerate(models):
        res = all_res[tag]
        for j, group in enumerate(("v1", "v2")):
            ax = axes[i][j]
            fx = [b for b in BUDGETS]
            fy = [macro(res, group, lambda r: r["fixed"][str(b)]["ndcg_at_5"]) for b in BUDGETS]
            px = [macro(res, group, lambda r: r["predictor"][k]["avg_tokens"]) for k in range(len(taus))]
            py = [macro(res, group, lambda r: r["predictor"][k]["ndcg_at_5"]) for k in range(len(taus))]
            my = [macro(res, group, lambda r: r["matched"][k]["ndcg_at_5"]) for k in range(len(taus))]
            order = np.argsort(px)
            px, py, my = np.array(px)[order], np.array(py)[order], np.array(my)[order]
            ax.plot(fx, fy, color=C_FIXED, lw=2, marker="s", ms=6, label="fixed budget", zorder=3)
            ax.plot(px, my, color=C_MATCHED, lw=2, marker="^", ms=5, label="random, same budget mix", zorder=3)
            ax.plot(px, py, color=C_PRED, lw=2, marker="o", ms=5, label="predictor", zorder=4)
            ux = macro(res, group, lambda r: r["uniform"]["avg_tokens"])
            uy = macro(res, group, lambda r: r["uniform"]["ndcg_at_5"])
            ox = macro(res, group, lambda r: r["oracle"]["avg_tokens"])
            oy = macro(res, group, lambda r: r["oracle"]["ndcg_at_5"])
            # single reference points: identified by marker shape in the legend (no in-plot text to collide)
            ax.plot([ux], [uy], marker="X", ms=8, color=INK2, ls="none", zorder=5, label="uniform random budget per doc")
            ax.plot([ox], [oy], marker="D", ms=7, color=INK, ls="none", zorder=5, label="oracle (uses test labels)")
            ax.set_xscale("log", base=2)
            ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
            ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
            ax.set_xlim(0.85, 90)
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(INK2)
            ax.tick_params(colors=INK2, labelsize=8)
            ax.set_title(f"{tag} model · ViDoRe {group} (mean nDCG@5)", fontsize=10, color=INK, loc="left")
            if i == len(models) - 1:
                ax.set_xlabel("average tokens kept per document", fontsize=9, color=INK2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=8.5, labelcolor=INK,
               handlelength=2.2, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=200, facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
