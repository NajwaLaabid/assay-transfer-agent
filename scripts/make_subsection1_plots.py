"""Subsection-1 figures: OpenADMET source-selection (agent vs baselines).

Reads the paper-final runs in results/{oracle_pf,agent_pf}/. Same Canva brand
palette as make_headline_plots.py: violet = agent (ours), mauvegrey = no-transfer
floor, navy/periwinkle = oracle/ceiling reference, coral = all-sources,
gold = correlation heuristic, teal = random.

Three figures:
  s1_method_lines.png   test Spearman vs n, every selector (the selection ladder)
  s1_pertarget_n5.png   per-endpoint bars at n=5 (floor/all/agent/oracle/ceiling)
  s1_dilution.png       best-of-size-k from the leak-free oracle (peak-then-decline)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figstyle
from figstyle import P, INK

ROOT = figstyle.ROOT
OUT = figstyle.outdir("slide")  # reassigned per-mode in main()

NS = [5, 10, 25, 50]
SHORT = {
    "Caco-2 Permeability Efflux": "Caco-2 efflux",
    "Caco-2 Permeability Papp A>B": "Caco-2 Papp",
    "HLM CLint": "HLM CLint", "MLM CLint": "MLM CLint",
    "KSOL": "KSOL", "LogD": "LogD", "MBPB": "MBPB", "MGMB": "MGMB", "MPPB": "MPPB",
}
ORDER = ["KSOL", "LogD", "MLM CLint", "HLM CLint", "Caco-2 Permeability Papp A>B",
         "Caco-2 Permeability Efflux", "MPPB", "MBPB", "MGMB"]


def load():
    orc = pd.read_csv(ROOT / "results/oracle_pf/summary.csv")
    ag = pd.read_csv(ROOT / "results/agent_pf/summary.csv")
    ref = pd.read_csv(ROOT / "results/refined_agent_pf/summary.csv")
    sets = pd.read_csv(ROOT / "results/oracle_pf/source_sets.csv")[["source_set_id", "size"]]
    orc = orc[orc.n_shot.isin(NS)]
    return orc, ag, ref, sets


def baseline_tn(orc, method):
    """mean test spearman per (target, n_shot)."""
    d = orc[(orc.method == method) & (orc.split == "test")]
    return d.groupby(["target", "n_shot"]).spearman.mean()


def ceiling_by_target():
    """Full-label ceiling per target. Read fresh because it lives at full-label
    n_shot counts that the few-shot NS filter strips out."""
    o = pd.read_csv(ROOT / "results/oracle_pf/summary.csv")
    c = o[o.method == "ceiling"]
    if "split" in c:
        c = c[c.split == "test"]
    return c.groupby("target").spearman.mean()


def oracle_leakfree(orc):
    """argmax on the select split, reported on test; per (target, n_shot)."""
    o = orc[orc.method == "oracle"]
    sel, tst = o[o.split == "select"], o[o.split == "test"]
    best = sel.loc[sel.groupby(["target", "n_shot", "seed"]).spearman.idxmax()]
    best = best[["target", "n_shot", "seed", "source_set_id"]]
    m = best.merge(tst, on=["target", "n_shot", "seed", "source_set_id"])
    return m.groupby(["target", "n_shot"]).spearman.mean()


def agent_tn(df, cond):
    return df[df.method == cond].groupby(["target", "n_shot"]).test_spearman.mean()


def method_lines(orc, ag, ref, refined=False, suffix=""):
    floor = baseline_tn(orc, "floor")
    rnd = baseline_tn(orc, "random2")
    allm = baseline_tn(orc, "all")
    greedy = baseline_tn(orc, "greedy")
    agent = agent_tn(ag, "agent_corr_only")
    oracle = oracle_leakfree(orc)
    ceiling = ceiling_by_target().mean()

    series = [
        (floor, "No transfer (floor)", P["mauvegrey"], 1.8, 6, "-"),
        (rnd, "Random sources", P["teal"], 1.8, 6, "-"),
        (allm, "All sources", P["coral"], 1.8, 6, "-"),
        (greedy, "Correlation heuristic", P["gold"], 1.8, 6, "-"),
        (agent, "Agent — flat loop (ours)", P["violet"], 3.2, 9, "-"),
        (oracle, "Oracle", P["periwinkle"], 1.8, 6, "--"),
    ]
    if refined:
        refined_s = agent_tn(ref, "refined_corr_only")
        series.insert(5, (refined_s, "Agent — refined loop (ours)", P["lavender"], 3.0, 8, "-"))

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    x = np.arange(len(NS))
    for s, label, color, lw, ms, ls in series:
        ys = [s.xs(n, level="n_shot").mean() for n in NS]
        z = 6 if "Agent" in label else 2
        ax.plot(x, ys, ls, color=color, lw=lw, marker="o", ms=ms, label=label,
                zorder=z, markeredgecolor="white", markeredgewidth=0.8)
    ax.axhline(ceiling, color=INK, ls=":", lw=1.6, zorder=1)
    ax.text(x[-1], ceiling + 0.008, "Ceiling (full labels)", ha="right", va="bottom",
            fontsize=10.5, color=INK, style="italic")
    ax.set_xticks(x); ax.set_xticklabels([f"n={n}" for n in NS])
    ax.set_xlabel("Few-shot support size")
    ax.set_ylabel("Test Spearman ρ (mean over 9 targets)")
    ax.set_ylim(0, 0.66)
    ax.set_title("OpenADMET: the agent matches the oracle and heuristic,\n"
                 "and decisively beats naive all-source pooling",
                 fontsize=13.5, fontweight="bold", pad=10)
    ncol = 3 if refined else 3
    ax.legend(frameon=False, fontsize=10.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.16), ncol=ncol)
    fig.tight_layout()
    figstyle.strip_titles(fig)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"s1_method_lines{suffix}.{ext}", bbox_inches="tight")
    print("wrote", OUT / f"s1_method_lines{suffix}.png")


def pertarget_n5(orc, ag, ref, refined=False, suffix=""):
    n = 5
    floor = baseline_tn(orc, "floor").xs(n, level="n_shot")
    allm = baseline_tn(orc, "all").xs(n, level="n_shot")
    agent = agent_tn(ag, "agent_corr_only").xs(n, level="n_shot")
    oracle = oracle_leakfree(orc).xs(n, level="n_shot")
    ceiling = ceiling_by_target()

    bars = [(floor, "No transfer", P["mauvegrey"]),
            (allm, "All sources", P["coral"]),
            (agent, "Agent — flat loop (ours)", P["violet"]),
            (oracle, "Oracle", P["periwinkle"]),
            (ceiling, "Ceiling (full labels)", P["navy"])]
    if refined:
        refined_s = agent_tn(ref, "refined_corr_only").xs(n, level="n_shot")
        bars.insert(3, (refined_s, "Agent — refined loop (ours)", P["lavender"]))

    fig, ax = plt.subplots(figsize=(13.5, 5.8))
    x = np.arange(len(ORDER)); w = 0.8 / len(bars)
    off = (len(bars) - 1) / 2
    for i, (s, label, color) in enumerate(bars):
        ys = [s.get(t, np.nan) for t in ORDER]
        ax.bar(x + (i - off) * w, ys, w, color=color, label=label,
               edgecolor="white", linewidth=0.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([SHORT[t] for t in ORDER], rotation=30, ha="right")
    ax.set_ylabel("Test Spearman ρ")
    ax.set_ylim(-0.1, 0.85)
    ax.set_title("Per-endpoint (n=5): from a ~0 floor, the agent reaches the oracle on the\n"
                 "permeability & binding targets (Caco-2, MBPB, MGMB); clearance/solubility leave headroom",
                 fontsize=12, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=10.5, loc="upper left", ncol=3)
    fig.tight_layout()
    figstyle.strip_titles(fig)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"s1_pertarget_n5{suffix}.{ext}", bbox_inches="tight")
    print("wrote", OUT / f"s1_pertarget_n5{suffix}.png")


def dilution(orc, sets):
    """For each (target, n, seed, size k): pick the size-k subset best on select,
    report its test score. Average over targets & seeds -> peak-then-decline vs k."""
    o = orc[orc.method == "oracle"].merge(sets, on="source_set_id")
    sel, tst = o[o.split == "select"], o[o.split == "test"]
    best = sel.loc[sel.groupby(["target", "n_shot", "seed", "size"]).spearman.idxmax()]
    best = best[["target", "n_shot", "seed", "size", "source_set_id"]]
    m = best.merge(tst, on=["target", "n_shot", "seed", "size", "source_set_id"])
    curve = m.groupby(["n_shot", "size"]).spearman.mean()
    sizes = sorted(o["size"].unique())

    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    cmap = [P["lavender"], P["periwinkle"], P["violet"], P["navy"]]
    for n, color in zip(NS, cmap):
        ys = [curve.get((n, k), np.nan) for k in sizes]
        kbest = sizes[int(np.nanargmax(ys))]
        ax.plot(sizes, ys, "-o", color=color, lw=2.4, ms=7, label=f"n={n}",
                markeredgecolor="white", markeredgewidth=0.8)
        ax.scatter([kbest], [np.nanmax(ys)], s=150, facecolors="none",
                   edgecolors=color, linewidths=2.2, zorder=5)
    ax.set_xticks(sizes)
    ax.set_xlabel("Number of source assays in the subset (k)")
    ax.set_ylabel("Best-of-size-k test Spearman ρ")
    ax.set_title("Why selection: best subset peaks at k≈2–3, then dilutes\n"
                 "(leak-free best-of-size-k, mean over 9 targets)",
                 fontsize=13, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=11, loc="lower left", title="Support size")
    fig.tight_layout()
    figstyle.strip_titles(fig)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"s1_dilution.{ext}", bbox_inches="tight")
    print("wrote", OUT / "s1_dilution.png")


def main():
    global OUT
    orc, ag, ref, sets = load()
    for mode in figstyle.MODES:
        figstyle.apply(mode)
        OUT = figstyle.outdir(mode)
        method_lines(orc, ag, ref, refined=False, suffix="")
        method_lines(orc, ag, ref, refined=True, suffix="_refined")
        pertarget_n5(orc, ag, ref, refined=False, suffix="")
        pertarget_n5(orc, ag, ref, refined=True, suffix="_refined")
        dilution(orc, sets)


if __name__ == "__main__":
    main()
