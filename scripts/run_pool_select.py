"""Expanded-pool selection baselines (non-agent): does letting a selector reach the
ASAP/Biogen assays help or confuse vs the OpenADMET-only pool?

Methods (pooled masked-multitask bench, predictive-corr stats):
  all_expanded    -- pretrain on ALL 8 internal + 11 external sources (the "dump
                     everything" confuse test at the selection level).
  greedy_expanded -- greedy |corr| forward-stop over the 19-source pool (predictive corr
                     for externals). Compare to tier-1 greedy_internal / all_internal in
                     results/oracle_pf (same checkpoints, identical config).

Internal-only sets reuse oracle checkpoints; external sets pretrain anew (cached).

    python scripts/run_pool_select.py --ckpt-dir <shared> --out-dir results/pool_select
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
from module.select import greedy_forward_stop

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


def run(args):
    out = Path(args.out_dir)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    ext_all = list(EXTERNAL_SOURCES)
    bench = PooledPretrainFinetuneBench(
        external_sources=ext_all, external_stat="predictive",
        features=args.features, select_split=args.select_split,
        pretrain_epochs=args.pretrain_epochs, seed=args.seed, ckpt_dir=args.ckpt_dir,
        feat_cache_dir=args.feat_cache_dir,
    )
    targets = args.targets or ENDPOINTS
    summary = []
    sel_f = open(out / "selections.jsonl", "a")

    for target in targets:
        cols = {c: [] for c in PRED_COLS}
        expanded = [s for s in ENDPOINTS + ext_all if s != target]
        for n in args.n_shots:
            for sd in args.seeds:
                # all_expanded
                res = bench.evaluate_transfer(target, expanded, n, sd)
                sid = bench._set_hash(sorted(expanded))
                add_rows(cols, "all_expanded", sid, res)
                summary.append({"method": "all_expanded", "target": target, "n_shot": n, "seed": sd,
                                "n_selected": len(expanded), "n_external": len(ext_all),
                                "source_set_id": sid, "test_spearman": res["test"]["spearman"],
                                "select_spearman": res["select"]["spearman"]})
                # greedy over expanded pool
                g = greedy_forward_stop(bench, target, n, sd, min_cooccur=args.min_cooccur)
                gsel = g["selected"]
                gres = bench.evaluate_transfer(target, gsel, n, sd)
                gsid = bench._set_hash(sorted(gsel)) if gsel else "__random__"
                add_rows(cols, "greedy_expanded", gsid, gres)
                n_ext_sel = sum(s in ext_all for s in gsel)
                summary.append({"method": "greedy_expanded", "target": target, "n_shot": n, "seed": sd,
                                "n_selected": len(gsel), "n_external": n_ext_sel,
                                "source_set_id": gsid, "test_spearman": gres["test"]["spearman"],
                                "select_spearman": gres["select"]["spearman"]})
                sel_f.write(json.dumps({"method": "greedy_expanded", "target": target, "n_shot": n,
                                        "seed": sd, "selected": gsel, "n_external": n_ext_sel,
                                        "ranked": g.get("ranked"), "floor_score": g.get("floor_score")}) + "\n")
                sel_f.flush()
                print(f"[{target} n={n} s={sd}] greedy={gsel} ({n_ext_sel} ext) "
                      f"test={gres['test']['spearman']:.3f} | all_exp_test={res['test']['spearman']:.3f}",
                      flush=True)
        df = pd.DataFrame({c: np.concatenate(v) if v else [] for c, v in cols.items()})
        df.to_parquet(out / "predictions" / f"{target.replace('/', '_')}.parquet", index=False)

    sel_f.close()
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    print(f"done -> {out}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results/pool_select")
    p.add_argument("--targets", nargs="*", default=None)
    p.add_argument("--n-shots", nargs="*", type=int, default=[5, 10, 25, 50])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--features", default="combined")
    p.add_argument("--select-split", default="val", choices=["val", "cv"])
    p.add_argument("--pretrain-epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-cooccur", type=int, default=20)
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--feat-cache-dir", default=None)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.targets = ["HLM CLint"]
        args.n_shots = [10]
        args.seeds = [0]
        args.out_dir = "results/_smoke_pool_select"
    run(args)


if __name__ == "__main__":
    main()
