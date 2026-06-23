"""Cold-start sandbox-agent acquisition: the agent gets the SAME input as kmedoids (the full pool
embedding) + chemistry + the baseline acquisition fns in a python REPL, and selects molecules to
measure with ZERO target labels. Directly comparable to results/coldstart_acq (same targets / n /
seeds / all-other-endpoints trunk). Method label: agent_sandbox.

    python scripts/run_coldstart_sandbox.py --ckpt-dir <shared> --out-dir results/coldstart_sandbox
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module.agent_acquire_sandbox import acquire_agent_sandbox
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

    for target in targets:
        srcs = [e for e in ENDPOINTS if e != target]  # all other endpoints (label-free)
        for n in args.n_shots:
            for sd in args.seeds:
                t0 = time.time()
                ag = acquire_agent_sandbox(bench, target, srcs, n, sd, model_name=args.model,
                                           max_steps=args.max_steps)
                dt = time.time() - t0
                res = bench.evaluate_transfer(target, srcs, n, sd, support_idx=ag["support_idx"])
                summary.append({"method": "agent_sandbox", "target": target, "n_shot": n, "seed": sd,
                                "test_spearman": res["test"]["spearman"], "test_mae": res["test"]["mae"],
                                "n_steps": len(ag["trace"])})
                sel_f.write(json.dumps({"method": "agent_sandbox", "target": target, "n_shot": n,
                                        "seed": sd, "indices": ag["indices"],
                                        "rationale": ag["rationale"], "n_steps": len(ag["trace"])}) + "\n")
                sel_f.flush()
                print(f"[{target} n={n} s={sd}] steps={len(ag['trace'])} {dt:.0f}s done", flush=True)

    sel_f.close()
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    print(f"done -> {out}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results/coldstart_sandbox")
    p.add_argument("--targets", nargs="*", default=None)
    p.add_argument("--n-shots", nargs="*", type=int, default=[5, 10, 25, 50])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--model", default="meta-llama/Llama-3.3-70B-Instruct")
    p.add_argument("--max-steps", type=int, default=5)
    p.add_argument("--features", default="combined")
    p.add_argument("--select-split", default="val", choices=["val", "cv"])
    p.add_argument("--pretrain-epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--feat-cache-dir", default=None)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.targets = ["MBPB"]
        args.n_shots = [10]
        args.seeds = [0]
        args.out_dir = "results/_smoke_coldstart_sandbox"
    run(args)


if __name__ == "__main__":
    main()
