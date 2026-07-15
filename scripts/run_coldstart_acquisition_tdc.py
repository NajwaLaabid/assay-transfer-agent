"""Cold-start molecule acquisition on TDC: pick which molecules to MEASURE for a target
task the model has ZERO labels on, using only the other tasks + chemistry. TDC mirror of
scripts/run_coldstart_acquisition.py.

Per target: the trunk is pretrained on ALL OTHER tasks (label-free). The candidate pool is
the target-train molecules; we choose n_shot of them WITHOUT seeing any target label, then
reveal those labels once to fit the probe and score on test. Methods:

  random / kmedoids / farthest_first / doptimal  -- label-free, structure-only baselines
  agent_sandbox  -- LLM gets kmedoids' exact input (pool embedding) + RDKit descriptors + a
                    REPL with the baselines as tools; picks molecules with a chemical rationale

No target labels touch the selection. score = score_hb (Spearman for regression targets,
ROC-AUC for classification targets); higher is better.

    python scripts/run_coldstart_acquisition_tdc.py --out-dir results/coldstart_acq_tdc
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module.acquire import acquire
from module.agent_acquire_tdc import acquire_agent_sandbox_tdc
from module.transfer_tdc import TDCMLPTransferBench

BASELINES = ("random", "kmedoids", "farthest_first", "doptimal")


def run(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bench = TDCMLPTransferBench(seed=args.seed, pretrain_epochs=args.pretrain_epochs)
    targets = args.targets or bench.tasks
    summary = []
    sel_f = open(out / "selections.jsonl", "a")

    def score(target, srcs, support_idx):
        res = bench.evaluate_transfer(target, srcs, len(support_idx), 0, support_idx=support_idx)
        return res["score_hb"], res["type"], res["metric"]

    for target in targets:
        srcs = [t for t in bench.tasks if t != target]  # all other tasks (label-free)
        for n in args.n_shots:
            for sd in args.seeds:
                t0 = time.time()
                pool, rep = bench.pool_representation(target, srcs, kind="trunk")

                for m in BASELINES:
                    idx = pool[acquire(rep, n, m, sd)]
                    s, typ, met = score(target, srcs, idx)
                    summary.append({"method": m, "target": target, "type": typ, "metric": met,
                                    "n_shot": n, "seed": sd, "score_hb": s})

                label = "agent_sandbox_even" if args.even else "agent_sandbox"
                ag = acquire_agent_sandbox_tdc(bench, target, srcs, n, sd, model_name=args.model,
                                               max_steps=args.max_steps, even=args.even)
                s, typ, met = score(target, srcs, ag["support_idx"])
                summary.append({"method": label, "target": target, "type": typ,
                                "metric": met, "n_shot": n, "seed": sd, "score_hb": s})
                # decision logging: which heuristic (if any) the final pick reproduces, and which
                # baseline functions the agent actually called in its REPL trace
                picks = set(int(i) for i in ag["indices"])
                matched = next((m for m in ("kmedoids", "farthest_first", "doptimal")
                                if picks == set(int(i) for i in acquire(rep, n, m, sd))), "custom")
                tools = sorted({m for tr in ag["trace"] if isinstance(tr.get("parsed"), dict)
                                for m in ("kmedoids", "farthest_first", "doptimal")
                                if m in str(tr["parsed"].get("code", ""))})
                sel_f.write(json.dumps({"method": label, "target": target, "n_shot": n,
                                        "seed": sd, "indices": ag["indices"],
                                        "matched_method": matched, "self_reported": ag.get("chosen_method", ""),
                                        "tools_called": tools, "rationale": ag["rationale"],
                                        "n_steps": len(ag["trace"])}) + "\n")
                sel_f.flush()
                print(f"[{target} n={n} s={sd}] {time.time()-t0:.0f}s done", flush=True)

    sel_f.close()
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    print(f"done -> {out}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results/coldstart_acq_tdc")
    p.add_argument("--targets", nargs="*", default=None)
    p.add_argument("--n-shots", nargs="*", type=int, default=[5, 10, 25, 50])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--model", default="meta-llama/Llama-3.3-70B-Instruct")
    p.add_argument("--max-steps", type=int, default=5)
    p.add_argument("--pretrain-epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--even", action="store_true",
                   help="even-handed sandbox prompt (kmedoids/farthest_first/doptimal presented equally)")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.even and args.out_dir == "results/coldstart_acq_tdc":
        args.out_dir = "results/coldstart_acq_tdc_even"
    if args.smoke:
        args.targets = ["half_life_obach"]
        args.n_shots = [10]
        args.seeds = [0]
        args.out_dir = "results/_smoke_coldstart_acq_tdc_even" if args.even else "results/_smoke_coldstart_acq_tdc"
    run(args)


if __name__ == "__main__":
    main()
