"""Heuristic robustness: sweep the greedy cooccur gate (min_cooccur) to confirm the
|corr| heuristic isn't sensitive to the gate threshold. Reuses oracle checkpoints (no new
pretraining); only the greedy selection + cheap finetune change.

    python scripts/run_gate_sweep.py --gates 10 20 30 --ckpt-dir <shared> --out-dir results/gate_sweep
"""

from __future__ import annotations

import argparse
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
    bench = PretrainFinetuneBench(
        features=args.features, select_split=args.select_split,
        pretrain_epochs=args.pretrain_epochs, seed=args.seed, ckpt_dir=args.ckpt_dir,
        feat_cache_dir=args.feat_cache_dir)
    targets = args.targets or ENDPOINTS
    summary, sel_f = [], open(out / "selections.jsonl", "a")

    for target in targets:
        cols = {c: [] for c in PRED_COLS}
        for g in args.gates:
            for n in args.n_shots:
                for sd in args.seeds:
                    sel = greedy_forward_stop(bench, target, n, sd, min_cooccur=g)
                    res = bench.evaluate_transfer(target, sel["selected"], n, sd)
                    sid = bench._set_hash(sorted(sel["selected"])) if sel["selected"] else "__random__"
                    add_rows(cols, f"greedy_gate{g}", sid, res)
                    summary.append({"method": f"greedy_gate{g}", "gate": g, "target": target,
                                    "n_shot": n, "seed": sd, "n_selected": len(sel["selected"]),
                                    "selected": "|".join(sel["selected"]), "source_set_id": sid,
                                    "test_spearman": res["test"]["spearman"],
                                    "select_spearman": res["select"]["spearman"]})
                    sel_f.write(json.dumps({"gate": g, "target": target, "n_shot": n, "seed": sd,
                                            "selected": sel["selected"]}) + "\n")
                    sel_f.flush()
            print(f"[{target} gate={g}] done", flush=True)
        df = pd.DataFrame({c: np.concatenate(v) if v else [] for c, v in cols.items()})
        df.to_parquet(out / "predictions" / f"{target.replace('/', '_')}.parquet", index=False)

    sel_f.close()
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    print(f"done -> {out}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results/gate_sweep")
    p.add_argument("--gates", nargs="*", type=int, default=[10, 20, 30])
    p.add_argument("--targets", nargs="*", default=None)
    p.add_argument("--n-shots", nargs="*", type=int, default=[5, 10, 25, 50])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--features", default="combined")
    p.add_argument("--select-split", default="val", choices=["val", "cv"])
    p.add_argument("--pretrain-epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--feat-cache-dir", default=None)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.targets = ["MBPB", "MGMB"]
        args.n_shots = [10]
        args.seeds = [0]
        args.out_dir = "results/_smoke_gate_sweep"
    run(args)


if __name__ == "__main__":
    main()
