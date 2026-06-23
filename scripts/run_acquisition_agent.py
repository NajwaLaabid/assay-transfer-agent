"""Agent acquisition runs.

--mode agent (Phase B): fixed source set (floor / tier-1 oracle-best), the agent allocates
  the n_shot labeling budget across pool clusters. Compare to Phase-A heuristics + random.
--mode coupled (Phase C): the agent FIRST picks source assays (flat loop), THEN picks
  molecules in that source-conditioned representation -- both axes chosen by reasoning.
  Reference rows: agent-sources + random molecules (isolates the molecule contribution).

Reuses oracle checkpoints. Emits raw predictions (decoupled metrics) + summary + a
selections log with the agent's cluster allocation + rationale (demo gold).

    python scripts/run_acquisition_agent.py --mode agent --ckpt-dir <shared> --out-dir results/acq_agent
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
from module.agent_acquire import acquire_agent
from module.agent_openadmet import select_sources_openadmet
from module.bench_pf import PretrainFinetuneBench
from module.data import ENDPOINTS

PRED_COLS = ["method", "source_set_id", "target", "n_shot", "seed", "split",
             "mol_idx", "y_true", "y_pred"]


def add_rows(cols, method, set_id, res):
    for split in ("select", "test"):
        d = res.get(split)
        if not d:
            continue
        n = len(d["idx"])
        for c, v in [("method", np.full(n, method)), ("source_set_id", np.full(n, set_id)),
                     ("target", np.full(n, res["target"])), ("n_shot", np.full(n, res["n_shot"])),
                     ("seed", np.full(n, res["seed"])), ("split", np.full(n, split)),
                     ("mol_idx", np.asarray(d["idx"], dtype=np.int64)),
                     ("y_true", np.asarray(d["y_true"], dtype=np.float64)),
                     ("y_pred", np.asarray(d["y_pred"], dtype=np.float64))]:
            cols[c].append(v)


def oracle_best_sets(oracle_summary, source_sets):
    sm = pd.read_csv(oracle_summary)
    sm = sm[(sm.method == "oracle") & (sm.split == "select")]
    id2eps = {r.source_set_id: (r.endpoints.split("|") if isinstance(r.endpoints, str) else [])
              for r in pd.read_csv(source_sets).itertuples()}
    return {(t, int(n), int(s)): id2eps.get(g.loc[g.spearman.idxmax()].source_set_id, [])
            for (t, n, s), g in sm.groupby(["target", "n_shot", "seed"])}


def run(args):
    out = Path(args.out_dir)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    bench = PretrainFinetuneBench(
        features=args.features, select_split=args.select_split,
        pretrain_epochs=args.pretrain_epochs, seed=args.seed, ckpt_dir=args.ckpt_dir,
        feat_cache_dir=args.feat_cache_dir)
    best = oracle_best_sets(args.oracle_summary, args.source_sets) if args.mode == "agent" else {}
    targets = args.targets or ENDPOINTS
    summary, sel_f = [], open(out / "selections.jsonl", "a")

    def record(cols, tag, srcs, res, extra):
        sid = bench._set_hash(sorted(s for s in srcs if s in ENDPOINTS)) if srcs else "__floor__"
        add_rows(cols, tag, sid, res)
        summary.append({"method": tag, "mode": args.mode, "target": res["target"], "n_shot": res["n_shot"],
                        "seed": res["seed"], "sources": "|".join(srcs), "source_set_id": sid,
                        "test_spearman": res["test"]["spearman"], "test_mae": res["test"]["mae"],
                        "select_spearman": res["select"]["spearman"], **extra})

    for target in targets:
        cols = {c: [] for c in PRED_COLS}
        for n in args.n_shots:
            for sd in args.seeds:
                if args.mode == "agent":
                    conds = {"floor": [], "oracle": [e for e in best.get((target, n, sd), []) if e in ENDPOINTS]}
                    for cond, srcs in conds.items():
                        ag = acquire_agent(bench, target, srcs, n, sd, model_name=args.model,
                                           n_clusters=args.n_clusters)
                        res = bench.evaluate_transfer(target, srcs, n, sd, support_idx=ag["support_idx"])
                        record(cols, f"acq_agent_trunk_{cond}", srcs, res, {"allocation": json.dumps(ag["allocation"])})
                        sel_f.write(json.dumps({"mode": "agent", "cond": cond, "target": target, "n_shot": n,
                                                "seed": sd, "sources": srcs, "allocation": ag["allocation"],
                                                "rationale": ag["rationale"]}) + "\n")
                else:  # coupled: agent picks sources, then molecules
                    g = select_sources_openadmet(target, bench, n_shot=n, model_name=args.model,
                                                 max_steps=args.max_steps, seed=sd, info="full")
                    srcs = [s for s in g["selected"] if s in ENDPOINTS]
                    ag = acquire_agent(bench, target, srcs, n, sd, model_name=args.model, n_clusters=args.n_clusters)
                    res = bench.evaluate_transfer(target, srcs, n, sd, support_idx=ag["support_idx"])
                    record(cols, "coupled_agent", srcs, res, {"allocation": json.dumps(ag["allocation"])})
                    # reference: same agent sources, RANDOM molecules
                    rpos = acquire(bench.pool_representation(target, srcs, "trunk")[1], n, "random", sd)
                    rsup = bench.pool_representation(target, srcs, "trunk")[0][rpos]
                    rres = bench.evaluate_transfer(target, srcs, n, sd, support_idx=rsup)
                    record(cols, "coupled_randmol", srcs, rres, {"allocation": ""})
                    sel_f.write(json.dumps({"mode": "coupled", "target": target, "n_shot": n, "seed": sd,
                                            "sources": srcs, "source_rationale": g["rationale"],
                                            "allocation": ag["allocation"], "mol_rationale": ag["rationale"]}) + "\n")
                sel_f.flush()
                print(f"[{args.mode} {target} n={n} s={sd}] done", flush=True)
        df = pd.DataFrame({c: np.concatenate(v) if v else [] for c, v in cols.items()})
        df.to_parquet(out / "predictions" / f"{target.replace('/', '_')}.parquet", index=False)

    sel_f.close()
    pd.DataFrame(summary).to_csv(out / f"summary_{args.mode}.csv", index=False)
    print(f"done -> {out}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="agent", choices=["agent", "coupled"])
    p.add_argument("--out-dir", default="results/acq_agent")
    p.add_argument("--oracle-summary", default="results/oracle_pf/summary_clipped.csv")
    p.add_argument("--source-sets", default="results/oracle_pf/source_sets.csv")
    p.add_argument("--targets", nargs="*", default=None)
    p.add_argument("--n-shots", nargs="*", type=int, default=[5, 10, 25, 50])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--n-clusters", type=int, default=8)
    p.add_argument("--model", default="meta-llama/Llama-3.3-70B-Instruct")
    p.add_argument("--max-steps", type=int, default=6)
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
        args.out_dir = f"results/_smoke_acq_agent_{args.mode}"
    run(args)


if __name__ == "__main__":
    main()
