"""Sample presentation plot + palette swatch for the few-shot transfer story.

Swap PALETTE below with your Canva hex codes; everything else is wired to it.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---- palette ---------------------------------------------------------------
# Brand colors sampled from the Canva slide (palette.png) + additions tuned to
# harmonize with the navy->violet-on-cream scheme. Violet is reserved for "ours".
BRAND = {
    "cream":    "#F3EDE3",  # slide background
    "navy":     "#32386D",  # title / sidebar / all text  -> use as ink
    "violet":   "#8242F6",  # accent line -> reserve for the hero method
    "lavender": "#D0BDEE",  # soft violet tint -> light fills / muted baseline
}
# additions (categorical) chosen to sit cleanly against navy + violet:
ADD = {
    "teal":       "#3FA796",
    "coral":      "#E98E4D",
    "gold":       "#E3B23C",
    "periwinkle": "#5C63B8",  # bridges navy<->violet; extra categorical
    "mauvegrey":  "#B9B3BF",  # neutral / dull baseline
}
PALETTE = {**BRAND, **ADD}
BG = BRAND["cream"]
INK = BRAND["navy"]

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "figure.dpi": 150,
})


def load_logd():
    df = pd.read_csv(ROOT / "results/oracle_pf/summary.csv")
    df = df[df.split == "test"].copy()
    df["fam"] = df.method.map(lambda m: "random" if m.startswith("random") else m)
    df = df[df.target == "LogD"]
    return df


def main():
    df = load_logd()
    n_shots = [5, 10, 25, 50]
    methods = [
        ("floor",  "No transfer",   PALETTE["mauvegrey"]),
        ("random", "Random source", PALETTE["teal"]),
        ("all",    "All sources",   PALETTE["coral"]),
        ("greedy", "Agent (ours)",  PALETTE["violet"]),
    ]
    ceiling = df[df.fam == "ceiling"].spearman.mean()

    fig, ax = plt.subplots(figsize=(8.5, 5))
    x = np.arange(len(n_shots))
    w = 0.2
    for i, (fam, label, color) in enumerate(methods):
        means, errs = [], []
        for n in n_shots:
            s = df[(df.fam == fam) & (df.n_shot == n)].spearman
            means.append(s.mean())
            errs.append(s.std())
        ax.bar(x + (i - 1.5) * w, means, w, yerr=errs, capsize=3,
               label=label, color=color, edgecolor="white", linewidth=0.6,
               error_kw=dict(ecolor=INK, lw=1, alpha=0.5))

    ax.axhline(ceiling, ls="--", lw=1.6, color=INK, alpha=0.7)
    ax.text(x[-1] + 0.5, ceiling, f"  full-data ceiling ({ceiling:.2f})",
            va="center", ha="left", fontsize=11, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels([f"n={n}" for n in n_shots])
    ax.set_ylabel("Test Spearman ρ")
    ax.set_xlabel("Few-shot support size")
    ax.set_title("Agent source selection matches all-source transfer on LogD",
                 fontsize=14, fontweight="bold", pad=12)
    ax.set_ylim(-0.1, 0.8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=11)
    ax.margins(x=0.02)
    fig.tight_layout()
    fig.savefig(OUT / "sample_logd_transfer.png", bbox_inches="tight")
    print("wrote", OUT / "sample_logd_transfer.png")

    # ---- swatch sheet ------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(8.5, 1.8))
    items = list(PALETTE.items())
    for i, (name, hexc) in enumerate(items):
        ax2.add_patch(plt.Rectangle((i, 0), 0.92, 1, color=hexc))
        txt_color = "white" if name in ("navy", "violet", "periwinkle", "teal") else INK
        ax2.text(i + 0.46, 0.5, f"{name}\n{hexc}", ha="center", va="center",
                 fontsize=9, color=txt_color)
    ax2.set_xlim(0, len(items)); ax2.set_ylim(0, 1)
    ax2.axis("off")
    fig2.tight_layout()
    fig2.savefig(OUT / "proposed_palette.png", bbox_inches="tight")
    print("wrote", OUT / "proposed_palette.png")


if __name__ == "__main__":
    main()
