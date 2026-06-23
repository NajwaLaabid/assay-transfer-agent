"""TDC scaling slide: what the 22-task ADMET Group covers.

Left:  per-task dataset size (log scale), grouped by ADMET stage, colored by
       task type (cls vs reg). The shaded band marks the few-shot regime we
       actually train on (n = 10/25/50) -- two orders of magnitude below full.
Right: stage x task-type tile -- the benchmark spans the whole PK cascade
       (Absorption -> Tox), with a near-even cls/reg split.

Same brand palette / two-mode render as the other figure scripts.
"""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figstyle
from figstyle import P, INK

ROOT = figstyle.ROOT
STAGES = ["Physchem", "Absorption", "Distribution", "Metabolism", "Excretion", "Toxicity"]
STAGE_COL = {"Physchem": "teal", "Absorption": "periwinkle", "Distribution": "violet",
             "Metabolism": "gold", "Excretion": "coral", "Toxicity": "mauvegrey"}
SHOTS = [10, 25, 50]


def load():
    tasks = pd.read_csv(ROOT / "data/tdc/tasks.csv")
    desc = json.load(open(ROOT / "data/tdc/descriptions.json"))
    tasks["stage"] = tasks["task"].map(lambda t: desc[t]["stage"])
    tasks["unit"] = tasks["task"].map(lambda t: desc[t]["unit"])
    return tasks


def main():
    tasks = load()
    for mode in figstyle.MODES:
        figstyle.apply(mode)
        out = figstyle.outdir(mode)
        draw(tasks, out)
        draw_regression(tasks, out)


def draw(tasks, out):
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.5, 6.2),
                                   gridspec_kw={"width_ratios": [1.7, 1]})

    # --- left: dataset sizes, grouped by stage, colored by type ---
    t = tasks.copy()
    t["stage_rank"] = t["stage"].map({s: i for i, s in enumerate(STAGES)})
    t = t.sort_values(["stage_rank", "n_total"]).reset_index(drop=True)
    y = np.arange(len(t))
    col = {"regression": P["violet"], "classification": P["periwinkle"]}
    colors = [col[ty] for ty in t["type"]]

    axL.axvspan(min(SHOTS), max(SHOTS), color=P["coral"], alpha=0.18, zorder=0)
    axL.barh(y, t["n_total"], color=colors, edgecolor="white", linewidth=0.6, zorder=3)
    for yi, nt in zip(y, t["n_total"]):
        axL.text(nt * 1.12, yi, f"{nt:,}", va="center", fontsize=8.5, color=INK)
    axL.set_yticks(y)
    axL.set_yticklabels(t["task"], fontsize=8.5)
    axL.set_xscale("log")
    axL.set_xlim(6, 30000)
    axL.set_xlabel("Total labelled molecules (log scale)")
    axL.text(np.sqrt(min(SHOTS) * max(SHOTS)), len(t) - 0.2, "few-shot\nregime\n(n=10/25/50)",
             ha="center", va="top", fontsize=9, color=P["coral"], fontweight="bold")

    # stage separators + labels
    for s in STAGES:
        idx = y[t["stage"].values == s]
        if len(idx):
            axL.text(7, idx.mean(), s, rotation=90, va="center", ha="right",
                     fontsize=9, color=INK, alpha=0.8, fontweight="bold")
            if idx.max() + 1 < len(t):
                axL.axhline(idx.max() + 0.5, color=INK, alpha=0.12, lw=0.8)
    axL.set_title("22 assays, sizes spanning 475 → 13,130", fontsize=13,
                  fontweight="bold", pad=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=col["regression"]),
               plt.Rectangle((0, 0), 1, 1, color=col["classification"])]
    axL.legend(handles, ["Regression (9)", "Classification (13)"],
               frameon=False, fontsize=10.5, loc="lower right")

    # --- right: stage x type counts ---
    piv = (tasks.groupby(["stage", "type"]).size().unstack(fill_value=0)
           .reindex(STAGES).fillna(0))
    yy = np.arange(len(STAGES))[::-1]
    axR.barh(yy, piv["regression"], color=col["regression"], edgecolor="white",
             label="Regression")
    axR.barh(yy, piv["classification"], left=piv["regression"], color=col["classification"],
             edgecolor="white", label="Classification")
    for j, s in enumerate(STAGES):
        tot = int(piv.loc[s].sum())
        axR.text(tot + 0.1, yy[j], f"{tot}", va="center", fontsize=10, color=INK)
    axR.set_yticks(yy)
    axR.set_yticklabels(STAGES, fontsize=10.5)
    axR.set_xlabel("Tasks")
    axR.set_xlim(0, 7)
    axR.set_title("Full ADMET cascade, even cls/reg split", fontsize=13,
                  fontweight="bold", pad=8)
    axR.legend(frameon=False, fontsize=10, loc="lower right")

    fig.suptitle("TDC ADMET Group: a public, standardized 22-task benchmark spanning the "
                 "PK cascade — we transfer in the few-shot regime",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    figstyle.strip_titles(fig)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"tdc_coverage.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / "tdc_coverage.png")


def draw_regression(tasks, out):
    """The 9 regression endpoints — the few-shot, weak-correlation regime where the
    agent leans on metadata. Bar = dataset size; the unit string next to each is the
    machine-readable metadata the agent actually reads."""
    metric_lab = {"spearman": "ρ", "mae": "MAE"}
    r = tasks[tasks.type == "regression"].copy()
    r["stage_rank"] = r["stage"].map({s: i for i, s in enumerate(STAGES)})
    r = r.sort_values(["stage_rank", "n_total"], ascending=[False, True]).reset_index(drop=True)
    y = np.arange(len(r))
    colors = [P[STAGE_COL[s]] for s in r["stage"]]

    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    ax.axvspan(min(SHOTS), max(SHOTS), color=P["coral"], alpha=0.18, zorder=0)
    ax.barh(y, r["n_total"], color=colors, edgecolor="white", linewidth=0.6, zorder=3)
    for yi, row in zip(y, r.itertuples()):
        ax.text(row.n_total * 1.18, yi, f"n={row.n_total:,}  ·  {row.unit}",
                va="center", fontsize=9.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{t}  [{metric_lab.get(m, m)}]" for t, m in zip(r["task"], r["metric"])],
                       fontsize=9.5)
    ax.set_xscale("log")
    ax.set_xlim(6, 200000)
    ax.set_xlabel("Total labelled molecules (log scale)")
    ax.text(np.sqrt(min(SHOTS) * max(SHOTS)), len(r) - 0.4, "few-shot\nregime",
            ha="center", va="top", fontsize=9.5, color=P["coral"], fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=P[STAGE_COL[s]])
               for s in STAGES if (r["stage"] == s).any()]
    labels = [s for s in STAGES if (r["stage"] == s).any()]
    ax.legend(handles, labels, frameon=False, fontsize=10, loc="upper left",
              bbox_to_anchor=(1.02, 1), title="ADMET stage", title_fontsize=10)
    ax.set_title("9 TDC regression endpoints — size + the metadata the agent reasons over",
                 fontsize=13, fontweight="bold", pad=8)
    fig.suptitle("Regression: continuous, noisy, small-sample — correlation between assays is "
                 "unreliable, so source choice rides on the metadata (stage + unit)",
                 fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    figstyle.strip_titles(fig)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"tdc_regression_meta.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / "tdc_regression_meta.png")


if __name__ == "__main__":
    main()
