"""Recompute per-config metrics from SAVED raw predictions (decoupled-metrics design):
no re-training. Clamps each prediction to its target assay's observed (train) range
-- monotone, so Spearman is unchanged, but MAE/R2 stop being wrecked by a few wild
linear-probe extrapolations. Writes summary_clipped.csv next to the predictions.

    python scripts/recompute_metrics.py --pred-dir results/oracle_pf/predictions \
        --out results/oracle_pf/summary_clipped.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module.data import ENDPOINTS, LOG_ENDPOINTS, load_openadmet

GROUP = ["method", "source_set_id", "target", "n_shot", "seed", "split"]


def _maybe_log(y, ep):
    return np.log10(np.clip(y, 1e-6, None)) if ep in LOG_ENDPOINTS else y


def _ranges() -> dict[str, tuple[float, float]]:
    tr = load_openadmet("train")
    out = {}
    for ep in ENDPOINTS:
        y = _maybe_log(tr[ep].dropna().values.astype(float), ep)
        out[ep] = (float(y.min()), float(y.max()))
    return out


def _metrics(g, ranges):
    lo, hi = ranges[g.name[2]]  # target is 3rd group key
    yt, yp = g.y_true.values, g.y_pred.values
    yp_scale = np.clip(yp, lo, hi)  # MAE/R2 on clipped; Spearman on raw (rank-preserving)
    rho = spearmanr(yt, yp).statistic if len(np.unique(yp)) > 1 else 0.0
    rho = 0.0 if rho != rho else float(rho)
    return pd.Series({
        "spearman": rho,
        "mae": float(mean_absolute_error(yt, yp_scale)),
        "r2": float(r2_score(yt, yp_scale)) if len(yt) > 1 else float("nan"),
    })


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred-dir", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    ranges = _ranges()
    frames = [pd.read_parquet(f) for f in sorted(Path(args.pred_dir).glob("*.parquet"))]
    df = pd.concat(frames, ignore_index=True)
    summ = df.groupby(GROUP, sort=False).apply(_metrics, ranges).reset_index()
    summ.to_csv(args.out, index=False)
    print(f"{len(summ)} rows -> {args.out}", flush=True)
    print("test MAE by method (median):")
    print(summ[summ.split == "test"].groupby("method").mae.median().round(3).to_string())


if __name__ == "__main__":
    main()
