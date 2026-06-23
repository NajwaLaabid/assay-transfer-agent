"""Heavy OpenADMET run: full powerset oracle + floor/ceiling/all/random/greedy under
the pretrain->finetune bench. Emits RAW PREDICTIONS (never just metrics) so any metric
can be recomputed downstream -- see notes/final_plan.md (execution architecture).

Outputs under --out-dir (default results/oracle_pf/):
  config.json        bench + run config
  source_sets.csv    source_set_id -> endpoints (|-joined), size, is_full
  splits.json        per (target,n_shot,seed): support+select idx; per target: test idx
  predictions/<target>.parquet   method, source_set_id, target, n_shot, seed, split,
                                  mol_idx, y_true, y_pred   (mol_idx = train/test row)
  summary.csv        derived per-config metrics (convenience; recomputable from preds)
  selections.jsonl   greedy selections + history per (target,n_shot,seed)

The powerset is feasible ONLY for the 8 internal OpenADMET sources (2^8). Trunks are
cached on disk by source set, so the agent/greedy reuse them later.

    python scripts/run_oracle_pf.py --out-dir results/oracle_pf
    python scripts/run_oracle_pf.py --smoke   # 2 targets, 1 n_shot, no powerset
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module.bench_pf import PretrainFinetuneBench
from module.data import ENDPOINTS
from module.select import greedy_forward_stop

PRED_COLS = ["method", "source_set_id", "target", "n_shot", "seed", "split",
             "mol_idx", "y_true", "y_pred"]


class PredBuffer:
    """Per-target column buffers; flushed to one parquet per target."""

    def __init__(self):
        self.cols = {c: [] for c in PRED_COLS}
        self.summary = []

    def add(self, method: str, set_id: str, res: dict):
        for split in ("select", "test"):
            d = res.get(split)
            if not d:
                continue
            n = len(d["idx"])
            self.cols["method"].append(np.full(n, method))
            self.cols["source_set_id"].append(np.full(n, set_id))
            self.cols["target"].append(np.full(n, res["target"]))
            self.cols["n_shot"].append(np.full(n, res["n_shot"]))
            self.cols["seed"].append(np.full(n, res["seed"]))
            self.cols["split"].append(np.full(n, split))
            self.cols["mol_idx"].append(np.asarray(d["idx"], dtype=np.int64))
            self.cols["y_true"].append(np.asarray(d["y_true"], dtype=np.float64))
            self.cols["y_pred"].append(np.asarray(d["y_pred"], dtype=np.float64))
            self.summary.append({
                "method": method, "source_set_id": set_id, "target": res["target"],
                "n_shot": res["n_shot"], "seed": res["seed"], "split": split,
                "spearman": d["spearman"], "mae": d["mae"], "r2": d["r2"],
            })

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({c: np.concatenate(v) if v else [] for c, v in self.cols.items()})


def set_id_of(bench, sources, sentinel=None) -> str:
    if sentinel:
        return sentinel
    return bench._set_hash(sorted(sources))


def run(args):
    out = Path(args.out_dir)
    (out / "predictions").mkdir(parents=True, exist_ok=True)

    bench = PretrainFinetuneBench(
        features=args.features, select_split=args.select_split,
        pretrain_epochs=args.pretrain_epochs, seed=args.seed,
        ckpt_dir=args.ckpt_dir, feat_cache_dir=args.feat_cache_dir,
    )

    targets = args.targets or ENDPOINTS
    n_shots = args.n_shots
    seeds = args.seeds
    oracle_seeds = args.oracle_seeds or seeds[: min(3, len(seeds))]

    json.dump({
        "features": args.features, "select_split": args.select_split,
        "pretrain_epochs": args.pretrain_epochs, "bench_seed": args.seed,
        "targets": targets, "n_shots": n_shots, "seeds": seeds,
        "oracle_seeds": oracle_seeds, "do_oracle": args.oracle,
        "ridge_alpha": bench.ridge_alpha, "trunk": list(bench.trunk),
        "n_val_max": bench.n_val_max, "cv_folds": bench.cv_folds,
    }, open(out / "config.json", "w"), indent=2)

    set_manifest = {}   # set_id -> sorted endpoints
    splits = {"test": {}, "support_select": {}}
    sel_f = open(out / "selections.jsonl", "w")
    summary_all = []

    for target in targets:
        buf = PredBuffer()
        others = [e for e in ENDPOINTS if e != target]
        splits["test"][target] = [int(i) for i in np.where(bench.test[target].notna().values & bench.vte)[0]]

        for n in n_shots:
            for sd in seeds:
                sup, sel = bench.support_val_indices(target, n, sd)
                splits["support_select"][f"{target}|{n}|{sd}"] = {
                    "support": [int(i) for i in sup], "select": [int(i) for i in sel]}

                # matched floor (random trunk) + raw-Ridge floor + ceiling
                buf.add("floor", "__random__", bench.evaluate_transfer(target, [], n, sd))
                buf.add("floor_raw", "__floor_raw__", bench.evaluate_floor_raw(target, n, sd))
                buf.add("ceiling", "__ceiling__", bench.evaluate_ceiling(target, sd))

                # all sources
                rid = set_id_of(bench, others)
                set_manifest[rid] = others
                buf.add("all", rid, bench.evaluate_transfer(target, others, n, sd))

                # random-k (k = greedy's pick size is unknown; use a few fixed k)
                rng = np.random.default_rng(1000 + sd)
                for k in args.random_k:
                    if k <= len(others):
                        rs = sorted(rng.choice(others, size=k, replace=False).tolist())
                        sid = set_id_of(bench, rs)
                        set_manifest[sid] = rs
                        buf.add(f"random{k}", sid, bench.evaluate_transfer(target, rs, n, sd))

                # greedy heuristic (adaptive k)
                g = greedy_forward_stop(bench, target, n, sd, min_cooccur=args.min_cooccur)
                gid = set_id_of(bench, g["selected"]) if g["selected"] else "__random__"
                set_manifest[gid] = sorted(g["selected"])
                buf.add("greedy", gid, bench.evaluate_transfer(target, g["selected"], n, sd))
                sel_f.write(json.dumps({"method": "greedy", **g}) + "\n")

            # powerset oracle (only oracle_seeds)
            if args.oracle:
                subsets = []
                for r in range(1, len(others) + 1):
                    subsets += [list(c) for c in itertools.combinations(others, r)]
                if args.max_oracle_sets:
                    subsets = subsets[: args.max_oracle_sets]
                for sd in oracle_seeds:
                    for ss in subsets:
                        sid = set_id_of(bench, ss)
                        set_manifest[sid] = sorted(ss)
                        buf.add("oracle", sid, bench.evaluate_transfer(target, ss, n, sd))

        df = buf.to_frame()
        df.to_parquet(out / "predictions" / f"{target.replace('/', '_')}.parquet", index=False)
        summary_all.extend(buf.summary)
        print(f"[{target}] {len(df):,} pred rows, {len(buf.summary)} configs", flush=True)

    sel_f.close()
    pd.DataFrame(summary_all).to_csv(out / "summary.csv", index=False)
    rows = [{"source_set_id": k, "endpoints": "|".join(v), "size": len(v),
             "is_full": len(v) == len(ENDPOINTS) - 1} for k, v in set_manifest.items()]
    pd.DataFrame(rows).to_csv(out / "source_sets.csv", index=False)
    json.dump(splits, open(out / "splits.json", "w"))
    print(f"done -> {out}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results/oracle_pf")
    p.add_argument("--features", default="combined")
    p.add_argument("--select-split", default="val", choices=["val", "cv"])
    p.add_argument("--pretrain-epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0, help="bench/pretrain seed")
    p.add_argument("--targets", nargs="*", default=None)
    p.add_argument("--n-shots", nargs="*", type=int, default=[5, 10, 25, 50])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--oracle-seeds", nargs="*", type=int, default=None,
                   help="seeds for the powerset (default first 3 of --seeds)")
    p.add_argument("--random-k", nargs="*", type=int, default=[2, 3])
    p.add_argument("--min-cooccur", type=int, default=20)
    p.add_argument("--oracle", action="store_true", help="run the full powerset")
    p.add_argument("--max-oracle-sets", type=int, default=None, help="cap subsets (smoke)")
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--feat-cache-dir", default=None)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.targets = args.targets or ["MBPB", "MGMB"]
        args.n_shots = [10]
        args.seeds = [0]
        args.out_dir = args.out_dir if args.out_dir != "results/oracle_pf" else "results/_smoke_pf"
    run(args)


if __name__ == "__main__":
    main()
