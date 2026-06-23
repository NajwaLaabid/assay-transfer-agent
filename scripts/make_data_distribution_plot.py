"""Molecular-property distribution panel across the three ADMET datasets.

Computes six drug-likeness descriptors with RDKit from each dataset's SMILES and
overlays their densities: OpenADMET (the few-shot target chemistry) vs Biogen and
ASAP (external transfer sources). Highlights the chemical space the data spans and
the source/target distribution shift that motivates source selection.

Same Canva brand palette as the other figure scripts.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from scipy.stats import gaussian_kde

import figstyle
from figstyle import P, INK

RDLogger.DisableLog("rdApp.*")

ROOT = figstyle.ROOT

# dataset -> (csv, smiles column, color, label)
DATASETS = [
    ("openadmet/expansion_data_train.csv", "SMILES", P["violet"], "OpenADMET (target)"),
    ("biogen/ADME_public_set_3521.csv", "SMILES", P["teal"], "Biogen (source)"),
    ("asap/antiviral_admet_2025_unblinded.csv", "CXSMILES", P["coral"], "ASAP (source)"),
]

# descriptor -> (fn, label, Lipinski/oral reference line or None, xclip pct, is_count)
DESCS = [
    (Descriptors.MolWt, "Molecular weight (Da)", 500, 99, False),
    (Descriptors.MolLogP, "cLogP", 5, 99, False),
    (Descriptors.TPSA, "TPSA (Å²)", 140, 99, False),
    (Descriptors.NumHDonors, "H-bond donors", 5, 99.5, True),
    (Descriptors.NumHAcceptors, "H-bond acceptors", 10, 99.5, True),
    (Descriptors.NumRotatableBonds, "Rotatable bonds", 10, 99.5, True),
]


def descriptors():
    out = {}
    for csv, col, color, label in DATASETS:
        smis = pd.read_csv(ROOT / "data" / csv)[col].dropna().astype(str)
        mols = [Chem.MolFromSmiles(s) for s in smis]
        mols = [m for m in mols if m is not None]
        vals = {d[1]: np.array([d[0](m) for m in mols], float) for d in DESCS}
        out[label] = (color, len(mols), vals)
        print(f"{label}: {len(mols)} valid molecules")
    return out


def main():
    data = descriptors()
    for mode in figstyle.MODES:
        figstyle.apply(mode)
        draw(data, figstyle.outdir(mode))


def draw(data, out):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.4))
    for ax, (fn, name, ref, pct, is_count) in zip(axes.ravel(), DESCS):
        # shared x-range, clipped to the union upper percentile to tame tails
        hi = max(np.percentile(v[2][name], pct) for v in data.values())
        lo = min(v[2][name].min() for v in data.values())
        xs = np.linspace(lo, hi, 256)
        bins = np.arange(np.floor(lo) - 0.5, np.ceil(hi) + 1.5, 1) if is_count else None
        for label, (color, n, vals) in data.items():
            x = vals[name]
            x = x[(x >= lo) & (x <= hi)]
            if np.ptp(x) == 0:
                continue
            if is_count:
                ax.hist(x, bins=bins, density=True, color=color, alpha=0.30,
                        histtype="stepfilled", zorder=2)
                ax.hist(x, bins=bins, density=True, color=color, lw=2.0,
                        histtype="step", label=label, zorder=3)
            else:
                kde = gaussian_kde(x)
                ax.fill_between(xs, kde(xs), color=color, alpha=0.22, zorder=2)
                ax.plot(xs, kde(xs), color=color, lw=2.2, label=label, zorder=3)
        if ref is not None and lo <= ref <= hi:
            ax.axvline(ref, color=INK, ls=":", lw=1.3, alpha=0.6, zorder=1)
            ax.text(ref, ax.get_ylim()[1] * 0.96, f" ≤{ref:g}", color=INK,
                    fontsize=9, va="top", ha="left", alpha=0.7)
        ax.set_xlabel(name)
        ax.set_yticks([])
        ax.set_ylabel("")
    axes[0, 0].set_ylabel("Density")
    axes[1, 0].set_ylabel("Density")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=12, ncol=3,
               loc="upper center", bbox_to_anchor=(0.5, 0.045))
    fig.suptitle("Molecular-property distributions: OpenADMET target chemistry vs.\n"
                 "Biogen & ASAP transfer sources (dotted = drug-likeness limits)",
                 fontsize=14.5, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0.06, 1, 0.98))
    figstyle.strip_titles(fig)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"data_property_distributions.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / "data_property_distributions.png")


if __name__ == "__main__":
    main()
