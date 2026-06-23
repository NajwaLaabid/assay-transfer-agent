"""FS-Mol few-shot transfer grid (#1: validate the binary shared-trunk mechanism
on a small controlled pool).

Targets = a sample of the 157 test tasks; source pool = a fixed sample of the 4938
train tasks (the full pool is too large to pretrain on, hence --n-pool). Per
(target, n_shot, seed) compare floor / all / random-k / heuristic-k under the
shared-trunk MLP. Metric: dAUPRC (FS-Mol) via module/transfer_fsmol.py.

    python scripts/run_fsmol_grid.py --n-targets 12 --n-pool 40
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


def pick_tasks(n_targets: int, n_pool: int, pool_seed: int) -> tuple[list[str], list[str]]:
    meta = pd.read_csv(FSMOL_DIR / "tasks.csv")
    test = meta[meta.split == "test"].sort_values("n_mols", ascending=False)["task"].tolist()
    train = meta[meta.split == "train"]["task"].tolist()
    rng = np.random.default_rng(pool_seed)
    targets = test[:n_targets]
    pool = list(rng.choice(train, size=min(n_pool, len(train)), replace=False))
    return targets, pool


def run(bench, n_shots, seeds, k) -> pd.DataFrame:
    rows = []
    for target in bench.targets:
        stats = bench.candidate_stats(target)
        cands = list(stats)
        heur = heuristic_topk(stats, k)
        for n in n_shots:
            for seed in seeds:
                rand = list(np.random.default_rng(1000 + seed).choice(cands, size=k, replace=False))
                methods = {"floor": [], "all": cands, f"random{k}": rand, f"heuristic{k}": heur}
                for method, src in methods.items():
                    res = bench.evaluate_transfer(target, src, n, seed)
                    rows.append({"target": target, "n_shot": res["n_shot"], "method": method,
                                 "seed": seed, "k": 0 if method == "floor" else len(res["sources"]),
                                 "score_hb": res["score_hb"], "roc_auc": res["roc_auc"],
                                 "auprc": res["auprc"], "base_rate": res["base_rate"],
                                 "sources": "|".join(res["sources"])})
        print(f"[done] {target}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-targets", type=int, default=12)
    p.add_argument("--n-pool", type=int, default=40)
    p.add_argument("--pool-seed", type=int, default=0)
    p.add_argument("--n-shots", nargs="+", type=int, default=[16, 32, 64])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--pretrain-epochs", type=int, default=150)
    p.add_argument("--ft-epochs", type=int, default=150)
    p.add_argument("--out", type=Path, default=Path("results/grid_mlp_fsmol.csv"))
    args = p.parse_args()

    targets, pool = pick_tasks(args.n_targets, args.n_pool, args.pool_seed)
    bench = FSMolMLPTransferBench(targets, pool, pretrain_epochs=args.pretrain_epochs,
                                  ft_epochs=args.ft_epochs)
    print(f"targets={len(bench.targets)} pool={len(bench.pool)} device={bench.device}")
    df = run(bench, args.n_shots, args.seeds, args.k)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.groupby("method").score_hb.mean().round(3).to_string())
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
