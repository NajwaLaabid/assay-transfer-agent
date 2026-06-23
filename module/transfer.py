"""Prediction-stacking transfer bench for the agent demo.

Each candidate source endpoint is modeled single-task on its full train labels.
For a sparse target, we fit a Ridge model on the *selected sources' predictions*
using only n_shot target labels, then score on the target test split. The source
selection IS the feature set, so the agent's choice directly drives few-shot
performance. (Simplified mechanism for the demo; full transfer setup TBD --
see notes/evaluation.md.)
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from module.data import ENDPOINTS, LOG_ENDPOINTS, SMILES_COL, load_openadmet
from module.features import smiles_to_ecfp
from module.stats import combined_score, pair_extra_stats


def _maybe_log(y: np.ndarray, ep: str) -> np.ndarray:
    return np.log10(np.clip(y, 1e-6, None)) if ep in LOG_ENDPOINTS else y


class TransferBench:
    def __init__(self) -> None:
        self.train = load_openadmet("train")
        self.test = load_openadmet("test")
        self.Xtr, self.vtr = smiles_to_ecfp(self.train[SMILES_COL].tolist())
        self.Xte, self.vte = smiles_to_ecfp(self.test[SMILES_COL].tolist())
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _source_preds(self, ep: str) -> tuple[np.ndarray, np.ndarray]:
        """Single-task model for ep (full train labels) -> predictions for every
        train and test molecule, used as transfer features."""
        if ep not in self._cache:
            m = self.train[ep].notna().values & self.vtr
            model = XGBRegressor(
                n_estimators=300, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=0,
            )
            model.fit(self.Xtr[m], _maybe_log(self.train.loc[m, ep].values.astype(float), ep))
            self._cache[ep] = (model.predict(self.Xtr), model.predict(self.Xte))
        return self._cache[ep]

    def candidate_stats(self, target: str) -> dict[str, dict[str, float]]:
        """Per candidate source: train coverage, |Pearson r| to the target value,
        and molecule co-occurrence count with the target."""
        out = {}
        for ep in ENDPOINTS:
            if ep == target:
                continue
            both = self.train[[ep, target]].dropna()
            r = float(both[ep].corr(both[target])) if len(both) > 5 else float("nan")
            ex = pair_extra_stats(self.train, ep, target)
            out[ep] = {
                "coverage": float(self.train[ep].notna().mean()),
                "abs_corr_to_target": abs(r),
                "cooccur_with_target": int(len(both)),
                "mi_to_target": ex["mi_to_target"],
                "jaccard_with_target": ex["jaccard_with_target"],
                "std": float(np.nanstd(self.train[ep].values.astype(float))),
                "combined_score": combined_score(abs(r), ex["mi_to_target"], ex["jaccard_with_target"]),
            }
        return out

    def evaluate_transfer(
        self, target: str, sources: list[str], n_shot: int = 30, seed: int = 0
    ) -> dict:
        sources = [s for s in sources if s != target and s in ENDPOINTS]
        mtr = self.train[target].notna().values & self.vtr
        mte = self.test[target].notna().values & self.vte
        ytr = _maybe_log(self.train.loc[mtr, target].values.astype(float), target)
        yte = _maybe_log(self.test.loc[mte, target].values.astype(float), target)

        rng = np.random.default_rng(seed)
        n = min(n_shot, len(ytr))
        sup = rng.choice(len(ytr), size=n, replace=False)

        if sources:
            Ftr = np.column_stack([self._source_preds(s)[0][mtr] for s in sources])
            Fte = np.column_stack([self._source_preds(s)[1][mte] for s in sources])
            scaler = StandardScaler().fit(Ftr[sup])
            model = Ridge(alpha=1.0).fit(scaler.transform(Ftr[sup]), ytr[sup])
            pred = model.predict(scaler.transform(Fte))
        else:
            # real no-transfer few-shot floor: single-task XGB on the n_shot
            # target labels using fingerprints (same learner/features as the
            # full-data ceiling, just fewer labels). NOT predict-the-mean.
            Xsup = self.Xtr[mtr][sup]
            model = XGBRegressor(
                n_estimators=300, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=0,
            )
            model.fit(Xsup, ytr[sup])
            pred = model.predict(self.Xte[mte])

        rho = spearmanr(yte, pred).statistic if len(np.unique(pred)) > 1 else 0.0
        return {
            "target": target,
            "sources": sources,
            "n_shot": int(n),
            "n_test": int(mte.sum()),
            "spearman": float(0.0 if rho != rho else rho),
            "mae": float(mean_absolute_error(yte, pred)),
            "r2": float(r2_score(yte, pred)),
        }
