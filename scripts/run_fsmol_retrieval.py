"""FS-Mol #2: does protein-family RETRIEVAL unlock transfer where a random pool does not?

For each test target, build two same-size candidate pools of train tasks:
  - family : tasks sharing the target's L2 protein family (the retrieved pool)
  - random : a random sample (the irrelevant control)
and evaluate floor / all / heuristic-k under the shared-trunk MLP in each. The
claim: family-pool transfer beats both the no-transfer floor and random-pool
transfer; selection/retrieval is what makes FS-Mol transfer work at scale.

  python scripts/run_fsmol_retrieval.py --n-targets 12 --n-pool 40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module.transfer_fsmol import FSMOL_DIR, FSMolMLPTransferBench


def heuristic_topk(stats: dict, k: int) -> list[str]:
    ranked = sorted((s for s in stats if not np.isnan(stats[s]["pred_abs_corr_to_target"])),
                    key=lambda s: stats[s]["pred_abs_corr_to_target"], reverse=True)
    return ranked[:k]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-targets", type=int, default=12)
    p.add_argument("--n-pool", type=int, default=40)
    p.add_argument("--family-level", default="l2", choices=["l2", "l3"])
    p.add_argument("--n-shots", nargs="+", type=int, default=[16, 32, 64])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--pretrain-epochs", type=int, default=150)
    p.add_argument("--ft-epochs", type=int, default=150)
    p.add_argument("--out", type=Path, default=Path("results/fsmol_retrieval.csv"))
    args = p.parse_args()

    meta = pd.read_csv(FSMOL_DIR / "tasks.csv")
    lvl = args.family_level
    train = meta[meta.split == "train"]
    fam_sizes = train[lvl].value_counts()
    test = meta[(meta.split == "test") & (meta[lvl] != "")].copy()
    test["fam_pool"] = test[lvl].map(lambda f: fam_sizes.get(f, 0))
    # targets with a real same-family pool, largest assays first
    test = test[test.fam_pool >= 10].sort_values("n_mols", ascending=False)
    targets = test.head(args.n_targets)["task"].tolist()
    print(f"{len(targets)} targets with a >=10-task same-{lvl} pool")

    rng = np.random.default_rng(0)
    rows = []
    for tgt in targets:
        fam = meta.loc[meta.task == tgt, lvl].iloc[0]
        fam_pool = train[(train[lvl] == fam)]["task"].tolist()
        fam_pool = list(rng.choice(fam_pool, min(args.n_pool, len(fam_pool)), replace=False))
        rand_pool = list(rng.choice(train["task"].tolist(), args.n_pool, replace=False))
        for mode, pool in [("family", fam_pool), ("random", rand_pool)]:
            try:
                bench = FSMolMLPTransferBench([tgt], pool, pretrain_epochs=args.pretrain_epochs,
                                             ft_epochs=args.ft_epochs)
            except ValueError as e:
                print(f"[skip] {tgt} ({mode}): {e}", flush=True)
                continue
            if not bench.pool:
                print(f"[skip] {tgt} ({mode}): empty pool after filtering", flush=True)
                continue
            stats = bench.candidate_stats(tgt)
            heur = heuristic_topk(stats, args.k)
            for n in args.n_shots:
                for seed in args.seeds:
                    methods = {"all": list(stats), f"heuristic{args.k}": heur}
                    # floor: pool-independent, finetune only, record once (under family)
                    if mode == "family":
                        res = bench.evaluate_transfer(tgt, [], n, seed, readout="finetune")
                        rows.append({"target": tgt, "family": fam, "mode": "family", "readout": "finetune",
                                     "n_shot": res["n_shot"], "method": "floor", "seed": seed, "k": 0,
                                     "score_hb": res["score_hb"], "roc_auc": res["roc_auc"],
                                     "base_rate": res["base_rate"]})
                    for readout in ("finetune", "probe"):
                        for method, src in methods.items():
                            res = bench.evaluate_transfer(tgt, src, n, seed, readout=readout)
                            rows.append({"target": tgt, "family": fam, "mode": mode, "readout": readout,
                                         "n_shot": res["n_shot"], "method": method, "seed": seed,
                                         "k": len(res["sources"]), "score_hb": res["score_hb"],
                                         "roc_auc": res["roc_auc"], "base_rate": res["base_rate"]})
        print(f"[done] {tgt} ({fam})", flush=True)

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print("\n=== mean dAUPRC by readout x mode x method ===")
    piv = df.groupby(["readout", "mode", "method"]).score_hb.mean()
    print(piv.round(3).to_string())
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
