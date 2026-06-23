"""Expanded-pool prediction-stacking bench: OpenADMET targets, candidate sources
drawn from OpenADMET + ASAP + Biogen.

Extends the idea in module/transfer.py to a larger, cross-dataset candidate pool.
External sources share NO molecules with the target, so the transfer happens purely
through the fingerprint space: a single-task model trained on the source dataset's
(fingerprint, label) is applied to the OpenADMET molecules to produce a prediction
column, exactly like an internal source. The agent's selection is still the feature
set fed to a Ridge fit on n_shot target labels.

Stats are reported uniformly via PREDICTIVE correlation (source model's prediction on
OpenADMET train mols that have the target label, correlated against the target) so
internal and external sources are comparable -- raw-value correlation is undefined
across datasets with disjoint molecules. See notes/type_of_transfer.md, notes/data.md.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from module.data import ENDPOINTS, LOG_ENDPOINTS, SMILES_COL, load_openadmet
from module.features import smiles_to_ecfp

# external source registry: id -> (dataset, smiles_col, label_col, already_log)
ASAP_CSV = "data/asap/antiviral_admet_2025_unblinded.csv"
BIOGEN_CSV = "data/biogen/ADME_public_set_3521.csv"

EXTERNAL_SOURCES = {
    "asap:HLM": ("asap", "CXSMILES", "HLM", False),
    "asap:MLM": ("asap", "CXSMILES", "MLM", False),
    "asap:KSOL": ("asap", "CXSMILES", "KSOL", False),
    "asap:LogD": ("asap", "CXSMILES", "LogD", True),
    "asap:MDR1": ("asap", "CXSMILES", "MDR1-MDCKII", False),
    "biogen:HLM": ("biogen", "SMILES", "LOG HLM_CLint (mL/min/kg)", True),
    "biogen:RLM": ("biogen", "SMILES", "LOG RLM_CLint (mL/min/kg)", True),
    "biogen:KSOL": ("biogen", "SMILES", "LOG SOLUBILITY PH 6.8 (ug/mL)", True),
    "biogen:MDR1": ("biogen", "SMILES", "LOG MDR1-MDCK ER (B-A/A-B)", True),
    "biogen:PPB_human": ("biogen", "SMILES", "LOG PLASMA PROTEIN BINDING (HUMAN) (% unbound)", True),
    "biogen:PPB_rat": ("biogen", "SMILES", "LOG PLASMA PROTEIN BINDING (RAT) (% unbound)", True),
}


def _maybe_log(y: np.ndarray, log: bool) -> np.ndarray:
    return np.log10(np.clip(y, 1e-6, None)) if log else y


def _xgb() -> XGBRegressor:
    return XGBRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=0,
    )


class PoolTransferBench:
    def __init__(self) -> None:
        import pandas as pd

        self.train = load_openadmet("train")
        self.test = load_openadmet("test")
        self.Xtr, self.vtr = smiles_to_ecfp(self.train[SMILES_COL].tolist())
        self.Xte, self.vte = smiles_to_ecfp(self.test[SMILES_COL].tolist())

        self._ext = {}
        for ds, path in [("asap", ASAP_CSV), ("biogen", BIOGEN_CSV)]:
            self._ext[ds] = pd.read_csv(path)
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._oof_cache: dict[str, np.ndarray] = {}

    @property
    def all_sources(self) -> list[str]:
        return list(ENDPOINTS) + list(EXTERNAL_SOURCES)

    def _source_preds(self, src: str) -> tuple[np.ndarray, np.ndarray]:
        """Predictions for every OpenADMET train/test molecule from a single-task
        model fit on the source (internal endpoint or external dataset assay)."""
        if src in self._cache:
            return self._cache[src]
        if src in ENDPOINTS:
            m = self.train[src].notna().values & self.vtr
            y = _maybe_log(self.train.loc[m, src].values.astype(float), src in LOG_ENDPOINTS)
            Xfit = self.Xtr[m]
        else:
            ds, smi_col, lab_col, log = EXTERNAL_SOURCES[src]
            df = self._ext[ds]
            smi = df[smi_col].astype(str).str.split().str[0].tolist()  # drop CXSMILES extensions
            Xext, vext = smiles_to_ecfp(smi)
            m = df[lab_col].notna().values & vext
            y = _maybe_log(df.loc[m, lab_col].values.astype(float), log)
            Xfit = Xext[m]
        model = _xgb().fit(Xfit, y)
        self._cache[src] = (model.predict(self.Xtr), model.predict(self.Xte))
        return self._cache[src]

    def _oof_train_pred(self, src: str) -> np.ndarray:
        """Out-of-fold source predictions for every OpenADMET train molecule, used
        ONLY for the candidate stat so internal sources aren't scored in-sample.
        Internal: 5-fold CV over the source-labeled train mols (+ a full model for
        the rest, which are out-of-sample anyway). External: already out-of-sample."""
        if src in self._oof_cache:
            return self._oof_cache[src]
        if src not in ENDPOINTS:
            pred = self._source_preds(src)[0]
        else:
            m = self.train[src].notna().values & self.vtr
            y = _maybe_log(self.train.loc[m, src].values.astype(float), src in LOG_ENDPOINTS)
            idx = np.where(m)[0]
            pred = _xgb().fit(self.Xtr[m], y).predict(self.Xtr)  # OOS for unlabeled mols
            oof = np.empty(len(idx))
            for tr, va in KFold(5, shuffle=True, random_state=0).split(idx):
                oof[va] = _xgb().fit(self.Xtr[idx[tr]], y[tr]).predict(self.Xtr[idx[va]])
            pred[idx] = oof
        self._oof_cache[src] = pred
        return pred

    def candidate_stats(self, target: str) -> dict[str, dict[str, float]]:
        """Uniform stats for internal + external sources: n_labels, and PREDICTIVE
        |corr| (out-of-fold source prediction vs target on OpenADMET train mols)."""
        mtr = self.train[target].notna().values & self.vtr
        ytr = _maybe_log(self.train.loc[mtr, target].values.astype(float), target in LOG_ENDPOINTS)
        out = {}
        for src in self.all_sources:
            if src == target:
                continue
            ptr = self._oof_train_pred(src)[mtr]
            r = float(pearsonr(ptr, ytr)[0]) if np.std(ptr) > 0 else float("nan")
            if src in ENDPOINTS:
                n_lab = int((self.train[src].notna().values & self.vtr).sum())
            else:
                n_lab = int(self._ext[EXTERNAL_SOURCES[src][0]][EXTERNAL_SOURCES[src][2]].notna().sum())
            out[src] = {
                "dataset": "openadmet" if src in ENDPOINTS else EXTERNAL_SOURCES[src][0],
                "n_labels": n_lab,
                "pred_abs_corr_to_target": abs(r),
            }
        return out

    def evaluate_transfer(self, target: str, sources: list[str], n_shot: int = 30, seed: int = 0) -> dict:
        sources = [s for s in sources if s != target and s in set(self.all_sources)]
        mtr = self.train[target].notna().values & self.vtr
        mte = self.test[target].notna().values & self.vte
        ytr = _maybe_log(self.train.loc[mtr, target].values.astype(float), target in LOG_ENDPOINTS)
        yte = _maybe_log(self.test.loc[mte, target].values.astype(float), target in LOG_ENDPOINTS)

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
            model = _xgb().fit(self.Xtr[mtr][sup], ytr[sup])
            pred = model.predict(self.Xte[mte])

        rho = spearmanr(yte, pred).statistic if len(np.unique(pred)) > 1 else 0.0
        return {
            "target": target, "sources": sources, "n_shot": int(n),
            "n_test": int(mte.sum()),
            "spearman": float(0.0 if rho != rho else rho),
            "mae": float(mean_absolute_error(yte, pred)),
            "r2": float(r2_score(yte, pred)),
        }
