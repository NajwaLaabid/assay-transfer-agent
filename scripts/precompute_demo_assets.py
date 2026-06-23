"""Precompute torch-heavy assets for the demo app so the deployed image needs no torch.

Outputs (under app/assets/):
  - latent_coords.parquet: 2D PCA of the source-conditioned trunk representation over
    each target's molecule pool, for three conditions (no-transfer / agent pick /
    all-sources), subsampled. Columns: target, condition, sources_label, x, y, value.

Run offline in the `orion` env (needs torch + the cached trunks in checkpoints/).
Subset *scores* are not precomputed here -- the app reads them straight from
results/oracle_pf (every 2^8 subset is already evaluated there).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from module.bench_pf import PretrainFinetuneBench
from module.data import ENDPOINTS

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "app" / "assets"
N_SUB = 1000  # points per (target, condition) scatter
CANON = dict(info="full", n_shot=25, seed=0)  # which saved run defines "agent pick"


def agent_pick(target: str) -> list[str]:
    path = REPO / "results" / "agent_pf" / "selections.jsonl"
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            if (r["target"] == target and r["info"] == CANON["info"]
                    and r["n_shot"] == CANON["n_shot"] and r["seed"] == CANON["seed"]):
                return r["selected"]
    return []


def main() -> None:
    bench = PretrainFinetuneBench(features="combined", seed=0)
    rng = np.random.default_rng(0)
    rows = []
    for target in ENDPOINTS:
        others = [e for e in ENDPOINTS if e != target]
        picked = agent_pick(target)
        k = max(1, len(picked))  # size-match the random baseline to the agent's pick
        rand = sorted(rng.choice(others, size=min(k, len(others)), replace=False).tolist())
        conditions = {
            "No transfer": [],
            "Random pick": rand,
            "Agent's pick": picked,
            "All sources": others,
        }
        for cond, sources in conditions.items():
            pool, rep = bench.pool_representation(target, sources, kind="trunk")
            xy = PCA(n_components=2, random_state=0).fit_transform(rep)
            val = bench.train.loc[pool, target].values.astype(float)
            n = len(pool)
            sel = rng.permutation(n)[: min(N_SUB, n)]
            label = ", ".join(sources) if sources else "(none)"
            for i in sel:
                rows.append({"target": target, "condition": cond, "sources_label": label,
                             "x": float(xy[i, 0]), "y": float(xy[i, 1]), "value": float(val[i])})
            print(f"{target:32s} | {cond:13s} | {len(sel)} pts | sources={label}")
    df = pd.DataFrame(rows)
    out = ASSETS / "latent_coords.parquet"
    df.to_parquet(out, index=False)
    print(f"\nwrote {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
