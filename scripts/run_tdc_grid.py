"""TDC ADMET few-shot transfer grid under the shared-trunk MLP mechanism.

All 22 TDC tasks are targets in turn (leave-one-out); the other 21 are the
candidate source pool. Per (target, n_shot, seed) we compare source-selection
methods:
  - floor      : no sources (trunk+head fine-tuned from scratch on n_shot labels)
  - all        : every candidate source task
  - random-k   : k randomly chosen sources
  - heuristic-k: top-k sources by predictive |corr| to the target

Mixed metric: classification targets report ROC-AUC / PR-AUC, regression targets
Spearman / MAE. `score` is the official TDC metric; `score_hb` is a uniform
higher-is-better axis (Spearman for reg, ROC-AUC for clf). The agent row is
produced by scripts/run_tdc_agent_grid.py.

    python scripts/run_tdc_grid.py            # -> results/grid_mlp_tdc.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module.transfer_tdc import TDCMLPTransferBench


def heuristic_topk(stats: dict, k: int) -> list[str]:
    key = "pred_abs_corr_to_target"
    ranked = sorted(
        (s for s in stats if not np.isnan(stats[s][key])),
        key=lambda s: stats[s][key],
        reverse=True,
    )
    return ranked[:k]


def run(bench, targets, n_shots, seeds, k, cold_start=False) -> pd.DataFrame:
    rows = []
    for target in targets:
        full_stats = bench.candidate_stats(target)
        candidates = list(full_stats)
        full_heur = heuristic_topk(full_stats, k)
        for n in n_shots:
            for seed in seeds:
                if cold_start:  # heuristic ranks by a proxy-corr from only the n_shot support
                    sidx = bench.support_indices(target, n, seed)
                    heur = heuristic_topk(bench.candidate_stats(target, sidx), k)
                else:
                    heur = full_heur
                rng = np.random.default_rng(1000 + seed)
                rand = list(rng.choice(candidates, size=k, replace=False))
                methods = {
                    "floor": [],
                    "all": candidates,
                    f"random{k}": rand,
                    f"heuristic{k}": heur,
                }
                for method, sources in methods.items():
                    res = bench.evaluate_transfer(target, sources, n, seed)
                    rows.append({
                        "target": target, "type": res["type"], "n_shot": res["n_shot"],
                        "method": method, "seed": seed,
                        "k": 0 if method == "floor" else len(res["sources"]),
                        "metric": res["metric"], "score": res["score"],
                        "score_hb": res["score_hb"], "spearman": res["spearman"],
                        "mae": res["mae"], "roc_auc": res["roc_auc"], "pr_auc": res["pr_auc"],
                        "sources": "|".join(res["sources"]),
                    })
        print(f"[done] {target}", flush=True)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["target", "type", "n_shot", "method"])
        .agg(score_hb_mean=("score_hb", "mean"), score_hb_std=("score_hb", "std"),
             score_mean=("score", "mean"))
        .reset_index()
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--targets", nargs="+", default=None, help="default: all 22")
    p.add_argument("--n-shots", nargs="+", type=int, default=[10, 25, 50])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--pretrain-epochs", type=int, default=200)
    p.add_argument("--ft-epochs", type=int, default=150)
    p.add_argument("--cold-start", action="store_true",
                   help="heuristic ranks by a proxy-corr from only the n_shot support labels")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    args.out = args.out or Path(f"results/grid_mlp_tdc{'_coldstart' if args.cold_start else ''}.csv")

    bench = TDCMLPTransferBench(pretrain_epochs=args.pretrain_epochs, ft_epochs=args.ft_epochs)
    targets = args.targets or bench.all_sources
    df = run(bench, targets, args.n_shots, args.seeds, args.k, cold_start=args.cold_start)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    summ = summarize(df)
    summ.to_csv(args.out.with_name(args.out.stem + "_summary.csv"), index=False)
    print(f"\ndevice={bench.device}; wrote {args.out} (+ _summary.csv)")
    with pd.option_context("display.float_format", lambda v: f"{v:.3f}", "display.max_rows", None):
        print(summ.groupby(["method"]).score_hb_mean.mean().to_string())


if __name__ == "__main__":
    main()
