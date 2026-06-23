"""Active transfer learning (Phase A): which n_shot molecules to label?

For each target x n_shot x seed x source-condition x acquisition-space x method, pick the
support set with module.acquire (label-free), finetune the probe, score on the untouched
test set. Random = the floor. Source set is held fixed per config (floor=no-transfer, or
the tier-1 oracle-best internal set) so this isolates the molecule-selection axis. Trunks
are reused from the oracle checkpoints -- no new pretraining.

Emits raw predictions (decoupled metrics) + a summary with test Spearman/MAE per config.

    python scripts/run_acquisition.py --oracle-summary results/oracle_pf/summary_clipped.csv \
        --source-sets results/oracle_pf/source_sets.csv --ckpt-dir <shared> --out-dir results/acquisition
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module.acquire import METHODS, METHODS_ITER, acquire
from module.bench_pf import PretrainFinetuneBench, _maybe_log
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


def oracle_best_sets(oracle_summary: str, source_sets: str) -> dict:
    sm = pd.read_csv(oracle_summary)
    sm = sm[(sm.method == "oracle") & (sm.split == "select")]
    id2eps = {r.source_set_id: (r.endpoints.split("|") if isinstance(r.endpoints, str) else [])
              for r in pd.read_csv(source_sets).itertuples()}
    best = {}
    for (t, n, s), g in sm.groupby(["target", "n_shot", "seed"]):
        best[(t, int(n), int(s))] = id2eps.get(g.loc[g.spearman.idxmax()].source_set_id, [])
    return best


def run(args):
    out = Path(args.out_dir)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    bench = PretrainFinetuneBench(
        features=args.features, select_split=args.select_split,
        pretrain_epochs=args.pretrain_epochs, seed=args.seed, ckpt_dir=args.ckpt_dir,
        feat_cache_dir=args.feat_cache_dir,
    )
    best = oracle_best_sets(args.oracle_summary, args.source_sets)
    targets = args.targets or ENDPOINTS
    summary = []

    for target in targets:
        cols = {c: [] for c in PRED_COLS}
        for cond in args.source_conditions:
            for n in args.n_shots:
                for sd in args.seeds:
                    if cond == "oracle" and (target, n, sd) not in best:
                        continue  # no oracle-best for this seed (e.g. oracle ran fewer seeds) -> skip, don't silently floor
                    sources = [] if cond == "floor" else [e for e in best.get((target, n, sd), []) if e in ENDPOINTS]
                    sid = bench._set_hash(sorted(sources)) if sources else "__floor__"
                    for rep_kind in args.rep_kinds:
                        pool, rep = bench.pool_representation(target, sources, kind=rep_kind)
                        y_pool = _maybe_log(bench.train.loc[pool, target].values.astype(float), target)
                        for method in args.methods:
                            pos = acquire(rep, n, method, sd, y=y_pool if method in METHODS_ITER else None)
                            support_idx = pool[pos]
                            res = bench.evaluate_transfer(target, sources, n, sd, support_idx=support_idx)
                            tag = f"acq_{method}_{rep_kind}_{cond}"
                            add_rows(cols, tag, sid, res)
                            summary.append({
                                "method": tag, "acq": method, "rep": rep_kind, "source_cond": cond,
                                "target": target, "n_shot": n, "seed": sd, "n_selected": len(sources),
                                "source_set_id": sid, "test_spearman": res["test"]["spearman"],
                                "test_mae": res["test"]["mae"], "select_spearman": res["select"]["spearman"],
                            })
                    print(f"[{target} cond={cond} n={n} s={sd}] done", flush=True)
        df = pd.DataFrame({c: np.concatenate(v) if v else [] for c, v in cols.items()})
        df.to_parquet(out / "predictions" / f"{target.replace('/', '_')}.parquet", index=False)

    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    print(f"done -> {out}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results/acquisition")
    p.add_argument("--oracle-summary", default="results/oracle_pf/summary_clipped.csv")
    p.add_argument("--source-sets", default="results/oracle_pf/source_sets.csv")
    p.add_argument("--targets", nargs="*", default=None)
    p.add_argument("--n-shots", nargs="*", type=int, default=[5, 10, 25, 50])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--source-conditions", nargs="*", default=["floor", "oracle"])
    p.add_argument("--rep-kinds", nargs="*", default=["trunk", "raw"])
    p.add_argument("--methods", nargs="*", default=list(METHODS))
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
        args.n_shots = [10, 25]
        args.seeds = [0]
        args.source_conditions = ["floor", "oracle"]
        args.out_dir = "results/_smoke_acquisition"
    run(args)


if __name__ == "__main__":
    main()
