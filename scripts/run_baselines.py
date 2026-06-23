"""No-pretraining baselines on OpenADMET-ExpansionRx.

Per endpoint, train a model from scratch on the train-split molecules that have
a label, evaluate on the test-split molecules that have a label. This is the
no-transfer lower bound the source-selection method is compared against.

    python scripts/run_baselines.py --model both --out results/baselines_openadmet.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module.data import ENDPOINTS, LOG_ENDPOINTS, SMILES_COL, load_openadmet
from module.features import smiles_to_ecfp, smiles_to_rdkit_descriptors, smiles_to_combined_features


def make_model(name: str, seed: int):
    if name == "xgboost":
        return XGBRegressor(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=seed,
        )
    if name == "mlp":
        return MLPRegressor(
            hidden_layer_sizes=(256, 128),
            max_iter=300,
            early_stopping=True,
            random_state=seed,
        )
    raise ValueError(name)


def evaluate(model_name: str, feature_type: str, seed: int) -> pd.DataFrame:
    train, test = load_openadmet("train"), load_openadmet("test")

    # Select feature extraction function based on feature_type
    if feature_type == "ecfp":
        feature_fn = smiles_to_ecfp
    elif feature_type == "rdkit":
        feature_fn = smiles_to_rdkit_descriptors
    elif feature_type == "combined":
        feature_fn = smiles_to_combined_features
    else:
        raise ValueError(f"Unknown feature_type: {feature_type}")

    Xtr_all, vtr = feature_fn(train[SMILES_COL].tolist())
    Xte_all, vte = feature_fn(test[SMILES_COL].tolist())

    rows = []
    for ep in ENDPOINTS:
        log = ep in LOG_ENDPOINTS
        tr_mask = train[ep].notna().values & vtr
        te_mask = test[ep].notna().values & vte
        Xtr, ytr = Xtr_all[tr_mask], train.loc[tr_mask, ep].values.astype(float)
        Xte, yte = Xte_all[te_mask], test.loc[te_mask, ep].values.astype(float)
        if log:
            ytr, yte = np.log10(np.clip(ytr, 1e-6, None)), np.log10(np.clip(yte, 1e-6, None))
        model = make_model(model_name, seed)
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        rows.append(
            {
                "endpoint": ep,
                "model": model_name,
                "features": feature_type,
                "scale": "log10" if log else "raw",
                "n_train": int(tr_mask.sum()),
                "n_test": int(te_mask.sum()),
                "mae": mean_absolute_error(yte, pred),
                "r2": r2_score(yte, pred),
                "spearman": spearmanr(yte, pred).statistic,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["xgboost", "mlp", "both"], default="both")
    p.add_argument("--features", choices=["ecfp", "rdkit", "combined"], default="ecfp",
                   help="Feature type: ecfp (2048-D fingerprints), rdkit (~200-D descriptors), or combined (~2248-D)")
    p.add_argument("--out", type=Path, default=Path("results/baselines_openadmet.csv"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    names = ["xgboost", "mlp"] if args.model == "both" else [args.model]
    df = pd.concat([evaluate(n, args.features, args.seed) for n in names], ignore_index=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    with pd.option_context("display.float_format", lambda v: f"{v:.3f}"):
        print(df.to_string(index=False))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
