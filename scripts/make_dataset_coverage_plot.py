"""OpenADMET data-distribution slide: endpoint coverage + label sparsity.

Left:  per-endpoint train coverage (the sparsity gradient that defines data-rich
       sources vs. few-shot targets), colored by role.
Right: how many of the 9 endpoints each molecule actually carries (avg 4.7/9) ---
       the sparse label matrix transfer is meant to exploit.

Same Canva brand palette as the other figure scripts.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figstyle
from figstyle import P, INK

ROOT = figstyle.ROOT

ENDPOINTS = ["KSOL", "LogD", "MLM CLint", "HLM CLint",
             "Caco-2 Permeability Papp A>B", "Caco-2 Permeability Efflux",
             "MPPB", "MBPB", "MGMB"]
SHORT = {"Caco-2 Permeability Papp A>B": "Caco-2 Papp",
         "Caco-2 Permeability Efflux": "Caco-2 efflux"}
TARGETS = {"MPPB", "MBPB", "MGMB"}  # few-shot targets (paper roles)


def main():
    df = pd.read_csv(ROOT / "data/openadmet/expansion_data_train.csv")
    n = len(df)
    cov = {e: df[e].notna().mean() * 100 for e in ENDPOINTS}
    cnt = {e: int(df[e].notna().sum()) for e in ENDPOINTS}
    per_mol = df[ENDPOINTS].notna().sum(axis=1)
    avg = per_mol.mean()
    for mode in figstyle.MODES:
        figstyle.apply(mode)
        draw(n, cov, cnt, per_mol, avg, figstyle.outdir(mode))


def draw(n, cov, cnt, per_mol, avg, out):
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.5, 5.8),
                                   gridspec_kw={"width_ratios": [1.5, 1]})

    # --- left: coverage gradient (top = rich source, bottom = sparse target) ---
    order = ENDPOINTS[::-1]  # KSOL at top
    y = np.arange(len(order))
    colors = [P["violet"] if e in TARGETS else P["periwinkle"] for e in order]
    axL.barh(y, [cov[e] for e in order], color=colors, edgecolor="white", linewidth=0.6)
    for yi, e in zip(y, order):
        axL.text(cov[e] + 1.5, yi, f"{cov[e]:.0f}%  (n={cnt[e]})", va="center",
                 fontsize=10, color=INK)
    axL.set_yticks(y); axL.set_yticklabels([SHORT.get(e, e) for e in order])
    axL.set_xlim(0, 112)
    axL.set_xlabel("% of train molecules with a measured label")
    axL.set_title("Endpoint coverage spans 96% → 4%", fontsize=13, fontweight="bold", pad=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=P["periwinkle"]),
               plt.Rectangle((0, 0), 1, 1, color=P["violet"])]
    axL.legend(handles, ["Data-rich source", "Few-shot target"],
               frameon=False, fontsize=10.5, loc="lower right")

    # --- right: labels per molecule (sparse matrix) ---
    bins = np.arange(0.5, 10.5, 1)
    axR.hist(per_mol, bins=bins, color=P["coral"], edgecolor="white", linewidth=0.8)
    axR.axvline(avg, color=INK, ls="--", lw=1.6)
    axR.text(avg + 0.15, axR.get_ylim()[1] * 0.92, f"mean {avg:.1f} / 9",
             color=INK, fontsize=11, fontweight="bold")
    axR.set_xticks(range(1, 10))
    axR.set_xlabel("Endpoints measured per molecule")
    axR.set_ylabel("Molecules")
    axR.set_title("Each molecule carries only ~half the assays",
                  fontsize=13, fontweight="bold", pad=8)

    fig.suptitle(f"OpenADMET-ExpansionRx ({n} train molecules): a steep sparsity gradient "
                 "defines sources vs. few-shot targets",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    figstyle.strip_titles(fig)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"data_endpoint_coverage.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / "data_endpoint_coverage.png")


if __name__ == "__main__":
    main()
