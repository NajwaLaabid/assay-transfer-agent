"""Autoresearch capstone runner (PoC). For each target x LLM-seed: let the agent drive the
full pipeline (module.autoresearch), then score its FINALIZED config on the held-out test set
ONCE (the agent never saw test), and compare to our manual oracle/agent best. Saves the full
annotated transcript + report (the primary artifacts).

    python scripts/run_autoresearch.py --targets MBPB LogD --ckpt-dir <shared> --out-dir results/autoresearch
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module.acquire import acquire as _acq
from module.autoresearch import run_autoresearch
from module.bench_pf import PretrainFinetuneBench
from module.data import ENDPOINTS


def _test_eval(bench, target, cfg):
    """One-shot honest test score of the agent's finalized config."""
    srcs = [s for s in cfg.get("sources", []) if s in ENDPOINTS]
    n = int(cfg.get("n_shot", 25))
    acq = cfg.get("acquire", "random")
    seed = 0
    if acq == "random" or not acq:
        support_idx = None
    else:
        pool, rep = bench.pool_representation(target, srcs, "trunk")
        support_idx = pool[_acq(rep, n, acq, seed)]
    res = bench.evaluate_transfer(target, srcs, n, seed, support_idx=support_idx)
    return res["test"]["spearman"], res["test"]["mae"], n


def manual_best(target, n_shot, oracle_summary):
    """Best test Spearman we achieved manually at this (target, n_shot): oracle-best + greedy."""
    sm = pd.read_csv(oracle_summary)
    t = sm[(sm.target == target) & (sm.n_shot == n_shot) & (sm.split == "test")]
    orc = t[t.method == "oracle"].groupby("source_set_id").spearman.mean()
    greedy = t[t.method == "greedy"].spearman.mean()
    floor = t[t.method == "floor_raw"].spearman.mean()
    return {"oracle_best_test": round(float(orc.max()), 3) if len(orc) else float("nan"),
            "greedy_test": round(float(greedy), 3), "floor_raw_test": round(float(floor), 3)}


def run(args):
    out = Path(args.out_dir)
    (out / "transcripts").mkdir(parents=True, exist_ok=True)
    bench = PretrainFinetuneBench(
        features=args.features, select_split=args.select_split,
        pretrain_epochs=args.pretrain_epochs, seed=args.seed, ckpt_dir=args.ckpt_dir,
        feat_cache_dir=args.feat_cache_dir)
    targets = args.targets or ENDPOINTS
    summary = []

    for target in targets:
        for sd in args.seeds:
            r = run_autoresearch(target, bench, model_name=args.model,
                                 max_steps=args.max_steps, seed=sd, verbose=args.verbose)
            final = r["final"] or {"report": "(no finalize)", "best_config": {}}
            cfg = final["best_config"]
            try:
                test_rho, test_mae, n = _test_eval(bench, target, cfg) if cfg else (float("nan"), float("nan"), None)
            except Exception as e:
                test_rho, test_mae, n = float("nan"), float("nan"), None
                final["report"] += f"\n[runner: test eval of best_config failed: {e}]"
            mb = manual_best(target, n, args.oracle_summary) if n else {}
            json.dump({"target": target, "seed": sd, "report": final["report"],
                       "best_config": cfg, "test_spearman": test_rho, "manual_best": mb,
                       "trace": r["trace"]},
                      open(out / "transcripts" / f"{target.replace('/', '_')}_s{sd}.json", "w"), indent=2)
            summary.append({"target": target, "seed": sd, "n_steps": len(r["trace"]),
                            "best_config": json.dumps(cfg), "n_shot": n, "floor_val": round(r["floor_val"], 3),
                            "test_spearman": test_rho, "test_mae": test_mae, **mb,
                            "report": final["report"][:300]})
            print(f"[{target} s{sd}] steps={len(r['trace'])} cfg={cfg} test_rho={test_rho} "
                  f"vs oracle={mb.get('oracle_best_test')}", flush=True)

    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    print(f"done -> {out}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results/autoresearch")
    p.add_argument("--oracle-summary", default="results/oracle_pf/summary_clipped.csv")
    p.add_argument("--targets", nargs="*", default=None)
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--model", default="meta-llama/Llama-3.3-70B-Instruct")
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--features", default="combined")
    p.add_argument("--select-split", default="val", choices=["val", "cv"])
    p.add_argument("--pretrain-epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--feat-cache-dir", default=None)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.targets = ["MBPB"]
        args.seeds = [0]
        args.max_steps = 10
        args.out_dir = "results/_smoke_autoresearch"
    run(args)


if __name__ == "__main__":
    main()
