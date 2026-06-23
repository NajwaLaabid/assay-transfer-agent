"""Oracle ceiling: exhaustively evaluate every source subset (up to size K) and
keep the best by mean test Spearman. This is the analysis upper bound -- it peeks
at test performance to pick, so it is NOT a fair method, only a ceiling.

If oracle ~= heuristic ~= agent, the selection problem has no headroom and a
smarter agent loop cannot help (at this pool size). If oracle >> heuristic, there
is room for a better selector.

    python scripts/run_oracle.py --mechanism stack --max-k 3
"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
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


def run(targets, n_shots, seeds, max_k, mechanism) -> pd.DataFrame:
    bench = make_bench(mechanism)
    rows = []
    for target in targets:
        candidates = [e for e in ENDPOINTS if e != target]
        subsets = [list(c) for k in range(1, max_k + 1) for c in combinations(candidates, k)]
        for n in n_shots:
            best = None
            for sources in subsets:
                rhos = [bench.evaluate_transfer(target, sources, n, s)["spearman"] for s in seeds]
                mean = float(np.mean(rhos))
                if best is None or mean > best["spearman_mean"]:
                    best = {
                        "target": target, "n_shot": n, "method": "oracle",
                        "spearman_mean": mean, "spearman_std": float(np.std(rhos)),
                        "sources": "|".join(sources), "k": len(sources),
                    }
            rows.append(best)
            print(f"[{target} n={n}] oracle {best['spearman_mean']:.3f} -> {best['sources']}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--targets", nargs="+", default=SPARSE_TARGETS)
    p.add_argument("--n-shots", nargs="+", type=int, default=[10, 25, 50])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--max-k", type=int, default=3)
    p.add_argument("--mechanism", choices=["stack", "mlp", "pool", "poolmlp"], default="stack")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    out = args.out or Path(f"results/oracle_{MECH_TAG[args.mechanism]}_openadmet.csv")
    df = run(args.targets, args.n_shots, args.seeds, args.max_k, args.mechanism)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    with pd.option_context("display.float_format", lambda v: f"{v:.3f}"):
        print(df.to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
