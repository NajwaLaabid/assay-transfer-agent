"""Cold-start molecule acquisition: pick which molecules to MEASURE for a target the model
has ZERO labels on, using only the other endpoints + chemistry.

Setup (per target): the trunk is pretrained on ALL OTHER endpoints (a label-free choice -- no
target labels needed to pick "all sources"). The candidate pool is the target-train molecules;
we choose n_shot of them to label WITHOUT seeing any target value, then reveal those labels once
to train the probe and score on test. Methods compared:

  random      -- label-free, representation-blind baseline
  kmedoids    -- label-free heuristic (representative molecules in the all-source trunk space)
  farthest_first -- label-free, greedy max-min spread in the trunk space
  doptimal    -- label-free greedy optimal-design (max-leverage) heuristic
  agent       -- LLM allocates the budget across chemical-space clusters (cluster-level)
  agent_permol-- LLM NAMES the exact molecules + a chemical reason each (demo gold)

No target labels touch the selection for any method. Reuses cached oracle/all checkpoints.

    python scripts/run_coldstart_acquisition.py --ckpt-dir <shared> --out-dir results/coldstart_acq
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module.acquire import acquire
from module.agent_acquire import acquire_agent, acquire_agent_permol
from module.bench_pf import PretrainFinetuneBench
from module.data import ENDPOINTS


def run(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bench = PretrainFinetuneBench(
        features=args.features, select_split=args.select_split,
        pretrain_epochs=args.pretrain_epochs, seed=args.seed, ckpt_dir=args.ckpt_dir,
        feat_cache_dir=args.feat_cache_dir)
    targets = args.targets or ENDPOINTS
    summary = []
    sel_f = open(out / "selections.jsonl", "a")

    def score(target, srcs, n, sd, support_idx):
        res = bench.evaluate_transfer(target, srcs, n, sd, support_idx=support_idx)
        return res["test"]["spearman"], res["test"]["mae"]

    for target in targets:
        srcs = [e for e in ENDPOINTS if e != target]  # all other endpoints (label-free)
        for n in args.n_shots:
            for sd in args.seeds:
                pool, rep = bench.pool_representation(target, srcs, kind="trunk")

                # label-free baselines
                for m in ("random", "kmedoids", "farthest_first", "doptimal"):
                    idx = pool[acquire(rep, n, m, sd)]
                    rho, mae = score(target, srcs, n, sd, idx)
                    summary.append({"method": m, "target": target, "n_shot": n, "seed": sd,
                                    "test_spearman": rho, "test_mae": mae})

                if not args.baselines_only:
                    # agent: cluster-budget allocation
                    ag = acquire_agent(bench, target, srcs, n, sd, model_name=args.model,
                                       n_clusters=args.n_clusters)
                    rho, mae = score(target, srcs, n, sd, ag["support_idx"])
                    summary.append({"method": "agent", "target": target, "n_shot": n, "seed": sd,
                                    "test_spearman": rho, "test_mae": mae})
                    sel_f.write(json.dumps({"method": "agent", "target": target, "n_shot": n,
                                            "seed": sd, "allocation": ag["allocation"],
                                            "rationale": ag["rationale"]}) + "\n")

                    # agent: per-molecule named picks
                    ap = acquire_agent_permol(bench, target, srcs, n, sd, model_name=args.model)
                    rho, mae = score(target, srcs, n, sd, ap["support_idx"])
                    summary.append({"method": "agent_permol", "target": target, "n_shot": n, "seed": sd,
                                    "test_spearman": rho, "test_mae": mae})
                    sel_f.write(json.dumps({"method": "agent_permol", "target": target, "n_shot": n,
                                            "seed": sd, "picks": ap["picks"]}) + "\n")
                    sel_f.flush()
                print(f"[{target} n={n} s={sd}] done", flush=True)

    sel_f.close()
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    print(f"done -> {out}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results/coldstart_acq")
    p.add_argument("--targets", nargs="*", default=None)
    p.add_argument("--n-shots", nargs="*", type=int, default=[5, 10, 25, 50])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--n-clusters", type=int, default=8)
    p.add_argument("--model", default="meta-llama/Llama-3.3-70B-Instruct")
    p.add_argument("--features", default="combined")
    p.add_argument("--select-split", default="val", choices=["val", "cv"])
    p.add_argument("--pretrain-epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--feat-cache-dir", default=None)
    p.add_argument("--baselines-only", action="store_true",
                   help="run only the label-free baselines (no Aitta/LLM calls)")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.targets = ["MBPB"]
        args.n_shots = [10]
        args.seeds = [0]
        args.out_dir = "results/_smoke_coldstart_acq"
    run(args)


if __name__ == "__main__":
    main()
