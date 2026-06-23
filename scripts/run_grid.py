"""Few-shot transfer grid: fill the n=10–50 column of the baseline grid.

Per (target, n_shot, seed), compare source-selection methods under the
prediction-stacking mechanism (module/transfer.py):
  - floor     : no sources (single-task XGB on the n_shot target labels)
  - all       : every candidate source endpoint
  - random-k  : k randomly chosen sources
  - heuristic : top-k sources by |Pearson r| to the target

The agent row is produced separately (scripts/run_agent.py). Ceiling (full target
labels, no transfer) lives in results/baselines_openadmet.csv.

    python scripts/run_grid.py --mechanism mlp   # -> results/grid_mlp8_openadmet.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module.data import ENDPOINTS

SPARSE_TARGETS = ["MGMB", "MBPB", "MPPB"]

# mechanism flag conflates transfer-mechanism x pool-size; map to {mech}{pool} file tag
MECH_TAG = {"stack": "stack8", "mlp": "mlp8", "pool": "stack19", "poolmlp": "mlp19"}


def make_bench(mechanism: str):
    if mechanism == "stack":
        from module.transfer import TransferBench
        return TransferBench()
    if mechanism == "mlp":
        from module.transfer_mlp import MLPTransferBench
        return MLPTransferBench()
    if mechanism == "pool":
        from module.transfer_pool import PoolTransferBench
        return PoolTransferBench()
    if mechanism == "poolmlp":
        from module.transfer_pool_mlp import PoolMLPTransferBench
        return PoolMLPTransferBench()
    raise ValueError(mechanism)


def _corr_key(stats: dict) -> str:
    any_v = next(iter(stats.values()))
    return "pred_abs_corr_to_target" if "pred_abs_corr_to_target" in any_v else "abs_corr_to_target"


def rank_topk(stats: dict, k: int, key: str) -> list[str]:
    ranked = sorted(
        (e for e in stats if not np.isnan(stats[e].get(key, float("nan")))),
        key=lambda e: stats[e][key],
        reverse=True,
    )
    return ranked[:k]


def heuristic_topk(stats: dict, k: int) -> list[str]:
    return rank_topk(stats, k, _corr_key(stats))


def run(targets: list[str], n_shots: list[int], seeds: list[int], k: int, mechanism: str) -> pd.DataFrame:
    bench = make_bench(mechanism)
    rows = []
    for target in targets:
        stats = bench.candidate_stats(target)
        candidates = [e for e in stats]
        heur = heuristic_topk(stats, k)
        # combined-score selector only where the richer stats exist (8-pool, shared
        # molecule space); pool benches with external sources don't define it.
        has_combined = any("combined_score" in v for v in stats.values())
        comb = rank_topk(stats, k, "combined_score") if has_combined else None
        for n in n_shots:
            for seed in seeds:
                rng = np.random.default_rng(1000 + seed)
                rand = list(rng.choice(candidates, size=k, replace=False))
                methods = {
                    "floor": [],
                    "all": candidates,
                    f"random{k}": rand,
                    f"heuristic{k}": heur,
                }
                if comb is not None:
                    methods[f"combined{k}"] = comb
                for method, sources in methods.items():
                    res = bench.evaluate_transfer(target, sources, n, seed)
                    rows.append(
                        {
                            "target": target,
                            "n_shot": res["n_shot"],
                            "method": method,
                            "seed": seed,
                            "k": 0 if method == "floor" else len(res["sources"]),
                            "spearman": res["spearman"],
                            "mae": res["mae"],
                            "r2": res["r2"],
                            "sources": "|".join(res["sources"]),
                        }
                    )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["target", "n_shot", "method"])
    return g.agg(
        spearman_mean=("spearman", "mean"),
        spearman_std=("spearman", "std"),
        mae_mean=("mae", "mean"),
        r2_mean=("r2", "mean"),
    ).reset_index()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--targets", nargs="+", default=SPARSE_TARGETS)
    p.add_argument("--n-shots", nargs="+", type=int, default=[10, 25, 50])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--mechanism", choices=["stack", "mlp", "pool", "poolmlp"], default="stack")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    out = args.out or Path(f"results/grid_{MECH_TAG[args.mechanism]}_openadmet.csv")
    df = run(args.targets, args.n_shots, args.seeds, args.k, args.mechanism)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    summ = summarize(df)
    summ.to_csv(out.with_name(out.stem + "_summary.csv"), index=False)
    with pd.option_context("display.float_format", lambda v: f"{v:.3f}", "display.max_rows", None):
        print(summ.to_string(index=False))
    print(f"\nwrote {out} (+ _summary.csv)")


if __name__ == "__main__":
    main()
