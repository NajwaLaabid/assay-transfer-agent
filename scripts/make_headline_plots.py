"""Headline figures for the three latest experiments (TDC scale, autoresearch, acquisition).

Reuses the Canva brand palette from make_sample_plot.py. Violet is reserved for the
agent ("ours"); mauvegrey = no-transfer floor; navy ink = oracle/ceiling reference.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figstyle
from figstyle import P, INK

ROOT = figstyle.ROOT
OUT = figstyle.outdir("slide")  # reassigned per-mode in main()

NSHOTS = [10, 25, 50]


def tdc_scaling():
    """Regression-only: full agent vs its two ablations (corr-only / meta-only)
    against the no-transfer floor and the no-LLM correlation heuristic."""
    grid = pd.read_csv(ROOT / "results/grid_mlp_tdc_summary.csv")
    gm = grid[grid.type == "regression"].groupby(["method", "n_shot"]).score_hb_mean.mean()
    agents = {f: pd.read_csv(ROOT / f"results/{f}.csv") for f in
              ("agent_mlp_tdc", "agent_mlp_tdc_corr_only", "agent_mlp_tdc_meta_only")}
    am = {k: v[v.type == "regression"].groupby("n_shot").score_hb.mean()
          for k, v in agents.items()}

    # (source, key, label, color, linestyle, lw, ms, zorder)
    series = [
        ("grid", "floor", "No transfer", P["mauvegrey"], "-", 1.8, 6, 2),
        ("grid", "heuristic3", "Correlation heuristic (no LLM)", P["gold"], "-", 1.8, 6, 2),
        ("agent_mlp_tdc_corr_only", None, "Agent — corr-only (no metadata)", P["coral"], "--", 2.0, 7, 3),
        ("agent_mlp_tdc_meta_only", None, "Agent — metadata-only (no corr)", P["teal"], "--", 2.0, 7, 3),
        ("agent_mlp_tdc", None, "Agent — full (metadata + corr, ours)", P["violet"], "-", 3.2, 9, 5),
    ]

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    x = np.arange(len(NSHOTS))
    for src, key, label, color, ls, lw, ms, z in series:
        ys = ([gm[(key, n)] for n in NSHOTS] if src == "grid"
              else [am[src][n] for n in NSHOTS])
        ax.plot(x, ys, ls, color=color, lw=lw, marker="o", ms=ms, label=label,
                zorder=z, markeredgecolor="white", markeredgewidth=0.8)

    # callout: ablating metadata collapses the agent at the largest support
    yc = am["agent_mlp_tdc_corr_only"][50]
    ax.annotate("metadata ablated →\ncollapses at n=50", xy=(2, yc),
                xytext=(1.35, yc - 0.045), fontsize=9.5, color=P["coral"],
                fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color=P["coral"], lw=1.4))

    ax.set_xticks(x); ax.set_xticklabels([f"n={n}" for n in NSHOTS])
    ax.set_xlabel("Few-shot support size")
    ax.set_ylabel("Test Spearman ρ (higher = better)")
    ax.set_ylim(0.10, 0.32)
    ax.legend(frameon=False, fontsize=10, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.suptitle("TDC regression (9 ADMET tasks): metadata reasoning drives the agent's gains —\n"
                 "ablate it and the agent collapses to the correlation heuristic",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    figstyle.strip_titles(fig)
    for _ext in ("png", "pdf"):
        fig.savefig(OUT / f"tdc_scaling.{_ext}", bbox_inches="tight")
    print("wrote", OUT / "tdc_scaling.png")


def autoresearch_bars():
    a = pd.read_csv(ROOT / "results/autoresearch_rare/summary.csv")
    order = ["MGMB", "MBPB", "MPPB"]  # sparsest endpoints (222 / 975 / 1302 labels)
    n_lab = {"MGMB": 222, "MBPB": 975, "MPPB": 1302}
    g = a.groupby("target").agg(
        agent=("test_spearman", "mean"), agent_sd=("test_spearman", "std"),
        oracle=("oracle_best_test", "mean"), greedy=("greedy_test", "mean"),
        floor=("floor_raw_test", "mean")).reindex(order)

    bars = [("floor", "No transfer", P["mauvegrey"]),
            ("greedy", "Greedy (manual)", P["coral"]),
            ("agent", "Autoresearch agent (ours)", P["violet"]),
            ("oracle", "Oracle (brute force)", P["periwinkle"])]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    x = np.arange(len(g)); w = 0.2
    for i, (key, label, color) in enumerate(bars):
        yerr = g["agent_sd"].values if key == "agent" else None
        ax.bar(x + (i - 1.5) * w, g[key].values, w, color=color, label=label,
               edgecolor="white", linewidth=0.6, yerr=yerr, capsize=3,
               error_kw=dict(ecolor=INK, lw=1, alpha=0.5))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}\n({n_lab[t]} labels)" for t in g.index])
    ax.set_ylabel("Test Spearman ρ")
    ax.set_xlabel("Sparse target endpoint")
    ax.set_ylim(0, 0.85)
    ax.set_title("Autoresearch on the sparsest endpoints: an autonomous agent reaches 96% of oracle,\n"
                 "+56% over no-transfer", fontsize=12.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, ncol=2, fontsize=10.5, loc="upper left")
    fig.tight_layout()
    figstyle.strip_titles(fig)
    for _ext in ("png", "pdf"):
        fig.savefig(OUT / f"autoresearch_vs_oracle.{_ext}", bbox_inches="tight")
    print("wrote", OUT / "autoresearch_vs_oracle.png")


def acquisition_phaseB():
    aa = pd.read_csv(ROOT / "results/acq_agent_agent/summary_agent.csv")
    b = pd.read_csv(ROOT / "results/acquisition/summary.csv")
    ns = [5, 10, 25, 50]
    agent = aa[aa.method == "acq_agent_trunk_oracle"].groupby("n_shot").test_spearman.mean()
    bo = b[b.source_cond == "oracle"]
    rnd = bo[bo.acq == "random"].groupby("n_shot").test_spearman.mean()
    bestfix = bo.groupby(["acq", "n_shot"]).test_spearman.mean().unstack().max()

    fig, ax = plt.subplots(figsize=(9, 5.2))
    x = np.arange(len(ns))
    ax.plot(x, [rnd[n] for n in ns], "-o", color=P["teal"], lw=1.8, ms=6,
            label="Random acquisition", markeredgecolor="white")
    ax.plot(x, [bestfix[n] for n in ns], "-o", color=P["gold"], lw=1.8, ms=6,
            label="Best fixed heuristic", markeredgecolor="white")
    ax.plot(x, [agent[n] for n in ns], "-o", color=P["violet"], lw=3.2, ms=9,
            label="Agent budget allocation (ours)", zorder=5,
            markeredgecolor="white", markeredgewidth=0.8)
    ax.fill_between(x, [bestfix[n] for n in ns], [agent[n] for n in ns],
                    color=P["violet"], alpha=0.10)
    ax.set_xticks(x); ax.set_xticklabels([f"n={n}" for n in ns])
    ax.set_xlabel("Labeling budget (molecules)")
    ax.set_ylabel("Test Spearman ρ")
    ax.set_ylim(0.15, 0.56)
    ax.set_title("Acquisition (oracle sources): the agent's edge is largest in the low-data regime",
                 fontsize=13, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=10.5, loc="lower right")
    fig.tight_layout()
    figstyle.strip_titles(fig)
    for _ext in ("png", "pdf"):
        fig.savefig(OUT / f"acquisition_phaseB.{_ext}", bbox_inches="tight")
    print("wrote", OUT / "acquisition_phaseB.png")


def acquisition_coupled():
    cp = pd.read_csv(ROOT / "results/acq_agent_coupled/summary_coupled.csv")
    aa = pd.read_csv(ROOT / "results/acq_agent_agent/summary_agent.csv")
    b = pd.read_csv(ROOT / "results/acquisition/summary.csv")
    ns = [5, 10, 25, 50]
    ag = cp[cp.method == "coupled_agent"].groupby("n_shot").test_spearman.mean()
    rm = cp[cp.method == "coupled_randmol"].groupby("n_shot").test_spearman.mean()
    orc = aa[aa.method == "acq_agent_trunk_oracle"].groupby("n_shot").test_spearman.mean()
    bf = b[b.source_cond == "floor"]
    floor = bf[bf.acq == "random"].groupby("n_shot").test_spearman.mean()

    fig, ax = plt.subplots(figsize=(9, 5.2))
    x = np.arange(len(ns))
    ax.plot(x, [orc[n] for n in ns], "--o", color=P["gold"], lw=1.8, ms=6,
            label="Oracle sources (unrealistic ceiling)", markeredgecolor="white")
    ax.plot(x, [floor[n] for n in ns], "-o", color=P["mauvegrey"], lw=1.6, ms=5,
            label="No transfer (floor)", markeredgecolor="white")
    ax.plot(x, [rm[n] for n in ns], "-o", color=P["teal"], lw=1.8, ms=6,
            label="Agent sources, random molecules", markeredgecolor="white")
    ax.plot(x, [ag[n] for n in ns], "-o", color=P["violet"], lw=3.2, ms=9,
            label="Agent picks sources + molecules (ours)", zorder=5,
            markeredgecolor="white", markeredgewidth=0.8)
    ax.fill_between(x, [rm[n] for n in ns], [ag[n] for n in ns],
                    where=[ag[n] >= rm[n] for n in ns], color=P["violet"], alpha=0.10)
    ax.set_xticks(x); ax.set_xticklabels([f"n={n}" for n in ns])
    ax.set_xlabel("Labeling budget (molecules)")
    ax.set_ylabel("Test Spearman ρ")
    ax.set_ylim(0.0, 0.58)
    ax.set_title("Coupled (Phase C): the agent's self-picked sources reach the oracle ceiling;\n"
                 "molecule selection adds in the low-data regime",
                 fontsize=12.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    fig.tight_layout()
    figstyle.strip_titles(fig)
    for _ext in ("png", "pdf"):
        fig.savefig(OUT / f"acquisition_coupled.{_ext}", bbox_inches="tight")
    print("wrote", OUT / "acquisition_coupled.png")


def coldstart():
    d = pd.concat([pd.read_csv(ROOT / "results/coldstart_acq/summary.csv"),
                   pd.read_csv(ROOT / "results/coldstart_sandbox/summary.csv")],
                  ignore_index=True)
    ns = [5, 10, 25, 50]
    series = [
        ("random", "Random", P["mauvegrey"], 1.8, 6),
        ("agent", "Agent — cluster budget", P["periwinkle"], 1.8, 6),
        ("agent_permol", "Agent — named molecules", P["teal"], 1.8, 6),
        ("agent_sandbox", "Agent — full embedding + tools (ours)", P["violet"], 2.6, 8),
        ("kmedoids", "k-medoids (label-free heuristic)", P["gold"], 2.8, 8),
    ]
    m = d.groupby(["method", "n_shot"]).test_spearman.mean()
    fig, ax = plt.subplots(figsize=(9, 5.2))
    x = np.arange(len(ns))
    for key, label, color, lw, ms in series:
        ax.plot(x, [m[(key, n)] for n in ns], "-o", color=color, lw=lw, ms=ms,
                label=label, markeredgecolor="white", markeredgewidth=0.8,
                zorder=5 if key in ("kmedoids", "agent_sandbox") else 2)
    ax.set_xticks(x); ax.set_xticklabels([f"n={n}" for n in ns])
    ax.set_xlabel("Molecules measured (cold start — zero target labels)")
    ax.set_ylabel("Test Spearman ρ")
    ax.set_ylim(0.28, 0.56)
    ax.set_title("Cold start: given k-medoids' own embedding and tools, the agent reproduces it\n"
                 "(81% exact ties) but never beats representative sampling",
                 fontsize=12.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.tight_layout()
    figstyle.strip_titles(fig)
    for _ext in ("png", "pdf"):
        fig.savefig(OUT / f"coldstart_acquisition.{_ext}", bbox_inches="tight")
    print("wrote", OUT / "coldstart_acquisition.png")


def main():
    global OUT
    for mode in figstyle.MODES:
        figstyle.apply(mode)
        OUT = figstyle.outdir(mode)
        tdc_scaling()
        autoresearch_bars()
        acquisition_phaseB()
        acquisition_coupled()
        coldstart()


if __name__ == "__main__":
    main()
