"""Targeted cross-dataset ablation: does adding a same-/related-assay from ANOTHER lab
(ASAP/Biogen) to a good internal source set help or confuse transfer?

For each OpenADMET target x n_shot x seed: take the tier-1 internal-best set (the oracle
subset with the highest leak-free validation Spearman), then evaluate -- via the pooled
masked-multitask bench -- (a) internal-best alone, (b) internal-best + each external
source, (c) internal-best + ALL externals. Marginal test delta vs (a) = help (+) or
confuse (-). Internal-only sets reuse the oracle checkpoints; only external-containing
sets pretrain anew.

    python scripts/run_pool_targeted.py --oracle-summary results/oracle_pf/summary_clipped.csv \
        --source-sets results/oracle_pf/source_sets.csv --ckpt-dir <shared> --out-dir results/pool_targeted
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module.bench_pf_pool import EXTERNAL_SOURCES, PooledPretrainFinetuneBench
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


def internal_best_sets(oracle_summary: str, source_sets: str) -> dict:
    """(target,n_shot,seed) -> internal-best endpoint list (max validation Spearman)."""
    sm = pd.read_csv(oracle_summary)
    sm = sm[(sm.method == "oracle") & (sm.split == "select")]
    id2eps = {r.source_set_id: (r.endpoints.split("|") if isinstance(r.endpoints, str) else [])
              for r in pd.read_csv(source_sets).itertuples()}
    best = {}
    for (t, n, s), g in sm.groupby(["target", "n_shot", "seed"]):
        row = g.loc[g.spearman.idxmax()]
        best[(t, n, int(s))] = id2eps.get(row.source_set_id, [])
    return best


def run(args):
    out = Path(args.out_dir)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    ext_all = list(EXTERNAL_SOURCES)
    bench = PooledPretrainFinetuneBench(
        external_sources=ext_all, external_stat=args.external_stat,
        features=args.features, select_split=args.select_split,
        pretrain_epochs=args.pretrain_epochs, seed=args.seed, ckpt_dir=args.ckpt_dir,
        feat_cache_dir=args.feat_cache_dir,
    )
    best = internal_best_sets(args.oracle_summary, args.source_sets)
    targets = args.targets or ENDPOINTS
    summary = []
    sel_f = open(out / "selections.jsonl", "a")

    for target in targets:
        cols = {c: [] for c in PRED_COLS}
        for n in args.n_shots:
            for sd in args.seeds:
                base = best.get((target, n, sd))
                if base is None:
                    continue
                base = [e for e in base if e in ENDPOINTS]
                # (a) internal-best, (b) + each external, (c) + all externals
                trials = {"internal_best": base, "plus_all_external": base + ext_all}
                for ek in ext_all:
                    trials[f"plus:{ek}"] = base + [ek]

                base_res = bench.evaluate_transfer(target, base, n, sd)
                base_test = base_res["test"]["spearman"]
                for name, srcs in trials.items():
                    res = base_res if name == "internal_best" else bench.evaluate_transfer(target, srcs, n, sd)
                    sid = bench._set_hash(sorted(s for s in srcs if s in bench.valid_sources))
                    add_rows(cols, name, sid, res)
                    summary.append({
                        "external_stat": args.external_stat, "method": name, "target": target,
                        "n_shot": n, "seed": sd, "internal_best": "|".join(base),
                        "added": "" if name == "internal_best" else name.replace("plus:", "").replace("plus_all_external", "ALL"),
                        "source_set_id": sid, "test_spearman": res["test"]["spearman"],
                        "select_spearman": res["select"]["spearman"] if res.get("select") else float("nan"),
                        "delta_test_vs_internal": res["test"]["spearman"] - base_test,
                    })
                sel_f.write(json.dumps({"target": target, "n_shot": n, "seed": sd,
                                        "internal_best": base, "base_test": base_test}) + "\n")
                sel_f.flush()
                print(f"[{target} n={n} s={sd}] base={base} base_test={base_test:.3f}", flush=True)
        df = pd.DataFrame({c: np.concatenate(v) if v else [] for c, v in cols.items()})
        df.to_parquet(out / "predictions" / f"{target.replace('/', '_')}_{args.external_stat}.parquet", index=False)

    sel_f.close()
    sp = out / f"summary_{args.external_stat}.csv"
    pd.DataFrame(summary).to_csv(sp, index=False)
    print(f"done -> {sp}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results/pool_targeted")
    p.add_argument("--oracle-summary", default="results/oracle_pf/summary_clipped.csv")
    p.add_argument("--source-sets", default="results/oracle_pf/source_sets.csv")
    p.add_argument("--external-stat", default="predictive", choices=["predictive", "coldstart"])
    p.add_argument("--targets", nargs="*", default=None)
    p.add_argument("--n-shots", nargs="*", type=int, default=[5, 10, 25, 50])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--features", default="combined")
    p.add_argument("--select-split", default="val", choices=["val", "cv"])
    p.add_argument("--pretrain-epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--feat-cache-dir", default=None)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.targets = ["HLM CLint"]
        args.n_shots = [10]
        args.seeds = [0]
        args.out_dir = "results/_smoke_pool_targeted"
    run(args)


if __name__ == "__main__":
    main()
