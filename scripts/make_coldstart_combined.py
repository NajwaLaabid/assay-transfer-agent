"""Cold-start molecule selection, both datasets side by side, same style.

  left  — OpenADMET, 9 regression targets, mean test Spearman rho
  right — TDC, 9 regression targets, mean test Spearman rho

Merges make_headline_plots.coldstart (OpenADMET, was a separate single panel)
with the regression half of make_tdc_acquisition_plot, so the two live in one
figure with a shared visual language. Violet = the LLM agent; gold = the winning
label-free heuristic on each dataset.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figstyle

ROOT = figstyle.ROOT
NS = [5, 10, 25, 50]

# One style per method, shared by both panels, so a single legend reads across the figure.
# Colors are the blog chart's palette (assets/js/expdisc-charts.js CAT.light), not figstyle.P:
# this PNG is the <noscript> fallback for the interactive figure, so the two must agree per method.
# key -> label, color, linewidth, markersize, linestyle
# Keys are the method strings as written in the result CSVs; "voptimal" is the historical
# name for what module/acquire.py now calls doptimal (greedy D-optimal), hence the mismatch.
STYLE = {
    "random": ("Random", "#828282", 1.8, 6, "-"),
    "farthest_first": ("Farthest-first", "#eb6834", 1.8, 6, "-"),
    "kmedoids": ("k-medoids", "#eda100", 2.8, 8, "-"),
    "voptimal": ("D-optimal design", "#008300", 2.8, 8, "-"),
    "agent_sandbox": ("Sandbox agent", "#4a3aa7", 2.6, 8, "-"),
    "agent_sandbox_even": ("Sandbox agent", "#4a3aa7", 2.6, 8, "-"),
}
OPENADMET = ["random", "farthest_first", "voptimal", "kmedoids", "agent_sandbox_even"]
TDC = ["random", "farthest_first", "kmedoids", "agent_sandbox", "voptimal"]
# One agent entry: both panels run the same sandbox loop, only the prompt differs
# (OpenADMET even-handed, TDC k-medoids-anchored), which the post covers in a footnote.
LEGEND = ["random", "farthest_first", "kmedoids", "voptimal", "agent_sandbox"]


def _sem(g):
    g = g.copy()
    g["sem"] = g["std"] / np.sqrt(g["count"])
    return g


def _openadmet_stats():
    # All four label-free methods from one consistent run so ff/voptimal share k-medoids' footing.
    # The even-handed sandbox agent (LUMI 19911669) ran on the same openadmet_pf trunks, so it
    # shares that footing too and can be plotted with them -- unlike the older agent draws, which
    # were nondeterministic reruns and stay out of this panel.
    d = pd.read_csv(ROOT / "results/coldstart_acq_baselines_pf/summary.csv")
    ev = pd.read_csv(ROOT / "results/coldstart_sandbox_even/summary.csv")
    d = pd.concat([d, ev[d.columns]], ignore_index=True)
    return _sem(d.groupby(["method", "n_shot"]).test_spearman.agg(["mean", "std", "count"]))


def _tdc_reg_stats():
    d = pd.read_csv(ROOT / "results/coldstart_acq_tdc/summary.csv")
    d = d[d.type == "regression"]
    return _sem(d.groupby(["method", "n_shot"]).score_hb.agg(["mean", "std", "count"]))


def _panel(ax, g, keys, subtitle):
    x = np.arange(len(NS))
    for i, key in enumerate(keys):
        label, color, lw, ms, dash = STYLE[key]
        means = [g.loc[(key, n), "mean"] for n in NS]
        sems = [g.loc[(key, n), "sem"] for n in NS]
        xj = x + (i - (len(keys) - 1) / 2) * 0.045
        z = 6 if key == "agent_sandbox_even" else \
            5 if key in ("kmedoids", "agent_sandbox", "voptimal") else 2
        ax.errorbar(xj, means, yerr=sems, fmt="o", ls=dash, color=color, lw=lw, ms=ms,
                    capsize=3, elinewidth=1.1, label=label,
                    markeredgecolor="white", markeredgewidth=0.8, zorder=z)
    ax.set_xticks(x)
    ax.set_xticklabels([f"n={n}" for n in NS])
    ax.set_xlabel("Molecules measured (cold start — zero target labels)")
    ax.set_ylabel("Test Spearman ρ")
    ax.set_title(subtitle, fontsize=12.5, fontweight="bold", pad=8)


def draw(out):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.6))
    _panel(axes[0], _openadmet_stats(), OPENADMET, "OpenADMET · 9 regression targets")
    _panel(axes[1], _tdc_reg_stats(), TDC, "TDC · 9 regression targets")
    fig.suptitle("Cold start: representative sampling wins — k-medoids leads on OpenADMET, D-optimal on TDC;\n"
                 "the tool-armed agent reselects whichever heuristic its prompt frames as canonical, adding nothing of its own",
                 fontsize=13, fontweight="bold", y=1.02)
    handles = [plt.Line2D([], [], color=STYLE[k][1], lw=STYLE[k][2], marker="o",
                          ms=STYLE[k][3], ls=STYLE[k][4], markeredgecolor="white",
                          markeredgewidth=0.8, label=STYLE[k][0]) for k in LEGEND]
    fig.legend(handles=handles, frameon=False, fontsize=9.5, ncol=len(LEGEND),
               loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    figstyle.strip_titles(fig)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"coldstart_combined.{ext}", bbox_inches="tight")
    print("wrote", out / "coldstart_combined.png")


def main():
    for mode in figstyle.MODES:
        figstyle.apply(mode)
        draw(figstyle.outdir(mode))


if __name__ == "__main__":
    main()
