"""Agent row of the few-shot grid, apples-to-apples with scripts/run_grid.py.

Protocol: run the agent ONCE per (target, n_shot) to get its source selection
(seed 0, shared warm bench), then evaluate that selection across the SAME seeds
as the non-agent grid via the no-LLM evaluate_transfer. This isolates the agent's
decision and measures its robustness across support samples, at 9 LLM runs
instead of targets*n*seeds.

    python scripts/run_agent_grid.py --mechanism mlp   # -> results/agent_mlp8_openadmet.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module.agent import select_sources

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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--targets", nargs="+", default=SPARSE_TARGETS)
    p.add_argument("--n-shots", nargs="+", type=int, default=[10, 25, 50])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--model", default="meta-llama/Llama-3.3-70B-Instruct")
    p.add_argument("--max-steps", type=int, default=5)
    p.add_argument("--decide-seed", type=int, default=0)
    p.add_argument("--mechanism", choices=["stack", "mlp", "pool", "poolmlp"], default="stack")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    out_path = args.out or Path(f"results/agent_{MECH_TAG[args.mechanism]}_openadmet.csv")
    bench = make_bench(args.mechanism)
    rows = []
    for target in args.targets:
        for n in args.n_shots:
            out = select_sources(
                target, n_shot=n, model_name=args.model,
                max_steps=args.max_steps, seed=args.decide_seed,
                bench=bench, verbose=False,
            )
            selected = out["selected"]
            print(f"[{target} n={n}] agent selected: {selected}", flush=True)
            for seed in args.seeds:
                res = bench.evaluate_transfer(target, selected, n, seed)
                rows.append(
                    {
                        "target": target,
                        "n_shot": res["n_shot"],
                        "method": "agent",
                        "seed": seed,
                        "k": len(res["sources"]),
                        "spearman": res["spearman"],
                        "mae": res["mae"],
                        "r2": res["r2"],
                        "sources": "|".join(res["sources"]),
                    }
                )

    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    summ = (
        df.groupby(["target", "n_shot", "method"])
        .agg(
            spearman_mean=("spearman", "mean"),
            spearman_std=("spearman", "std"),
            mae_mean=("mae", "mean"),
            r2_mean=("r2", "mean"),
        )
        .reset_index()
    )
    summ.to_csv(out_path.with_name(out_path.stem + "_summary.csv"), index=False)
    with pd.option_context("display.float_format", lambda v: f"{v:.3f}"):
        print(summ.to_string(index=False))
    print(f"\nwrote {out_path} (+ _summary.csv)")


if __name__ == "__main__":
    main()
