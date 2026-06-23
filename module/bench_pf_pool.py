"""Expanded-pool pretrain->finetune bench: OpenADMET targets, candidate sources drawn
from OpenADMET (internal) PLUS ASAP + Biogen assays (external). Same masked-multitask
union as the plan (notes/final_plan.md): pool all molecules, every assay is a head, a
sparse label matrix, masked per-head loss. External molecules are DISJOINT from
OpenADMET, so they only shape the shared trunk; probing/finetuning still happens on
OpenADMET molecules (inherited from PretrainFinetuneBench).

External-source stat modes (external_stat):
  - "predictive": train a quick source model, predict on OpenADMET target-labeled train
    mols, correlate -> a corr comparable to internal raw |corr| (raw-value corr is
    undefined across disjoint molecules). Externals compete with internals on equal feet.
  - "coldstart": externals expose NO correlation, only metadata -> the agent must reason
    from assay biology (the tier-2 reasoning test for cross-lab transfer).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from module.bench_pf import PretrainFinetuneBench, _MultiTaskMLP
from module.data import ENDPOINTS

ASAP_CSV = "data/asap/antiviral_admet_2025_unblinded.csv"
BIOGEN_CSV = "data/biogen/ADME_public_set_3521.csv"

# id -> (dataset, smiles_col, label_col, already_log)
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


def _ext_transform(y: np.ndarray, already_log: bool) -> np.ndarray:
    return y if already_log else np.log10(np.clip(y, 1e-6, None))


class PooledPretrainFinetuneBench(PretrainFinetuneBench):
    def __init__(self, external_sources: list[str] | None = None,
                 external_stat: str = "predictive", **kwargs) -> None:
        super().__init__(**kwargs)
        self.external_stat = external_stat
        self.ext_keys = list(external_sources) if external_sources is not None else list(EXTERNAL_SOURCES)
        self.valid_sources |= set(self.ext_keys)
        # NB: cfg_tag deliberately unchanged -> internal-only sets hash identically to the
        # oracle bench and reuse its checkpoints; external sets hash uniquely via their names.
        self._ext_X: dict[str, np.ndarray] = {}   # scaled features per external source
        self._ext_y: dict[str, np.ndarray] = {}   # transformed (pre-standardize) labels
        self._pred_corr: dict[str, dict[str, float]] = {}
        self._load_external()

    # ---- external data ----
    def _load_external(self) -> None:
        from module.features import smiles_to_combined_features, smiles_to_ecfp
        feat = smiles_to_combined_features if self.features == "combined" else smiles_to_ecfp
        raw = {"asap": pd.read_csv(ASAP_CSV), "biogen": pd.read_csv(BIOGEN_CSV)}
        for key in self.ext_keys:
            ds, scol, lcol, alog = EXTERNAL_SOURCES[key]
            df = raw[ds][[scol, lcol]].dropna()
            X, valid = feat(df[scol].tolist())
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            X = self._scaler.transform(X).astype(np.float32)[valid]
            y = _ext_transform(df[lcol].values.astype(float)[valid], alog)
            self._ext_X[key] = X
            self._ext_y[key] = y

    # ---- stats: internal raw-corr (super) + external predictive-corr / cold-start ----
    def candidate_stats(self, target: str) -> dict[str, dict[str, float]]:
        out = super().candidate_stats(target)
        n_ref = int(len(self._target_train_idx(target)))  # mols the predictive corr is estimated from
        for key in self.ext_keys:
            d = {"coverage": float("nan"), "cooccur_with_target": 0, "external": True}
            if self.external_stat == "predictive":
                d["abs_corr_to_target"] = self._predictive_corr(target, key)
                d["cooccur_with_target"] = n_ref  # passes the heuristic's cooccur gate
            out[key] = d
        return out

    def _predictive_corr(self, target: str, key: str) -> float:
        """Train Ridge on the external (feature,label), predict OpenADMET train mols that
        carry the target label, correlate prediction vs target. Cached per (target,key)."""
        ck = self._pred_corr.setdefault(target, {})
        if key in ck:
            return ck[key]
        head = Ridge(alpha=self.ridge_alpha).fit(self._ext_X[key], self._ext_y[key])
        idx = self._target_train_idx(target)
        pred = head.predict(self.Xtr[idx])
        yt = self.train[target].values[idx].astype(float)
        rho = spearmanr(yt, pred).statistic if len(np.unique(pred)) > 1 else 0.0
        rho = 0.0 if rho != rho else abs(float(rho))
        ck[key] = round(rho, 4)
        return ck[key]

    # ---- masked-multitask union pretraining over internal + external heads ----
    def _train_trunk(self, sources: list[str]) -> _MultiTaskMLP:
        internal = [s for s in sources if s in ENDPOINTS]
        external = [s for s in sources if s in self.ext_keys]
        col = {s: j for j, s in enumerate(sources)}
        n_tasks = len(sources)
        X_blocks, Y_blocks = [], []

        # internal block: OpenADMET train rows, columns filled for internal sources
        Xi = self.Xtr[self.vtr]
        sub = self.train.loc[self.vtr]
        Yi = np.full((Xi.shape[0], n_tasks), np.nan, dtype=np.float32)
        for ep in internal:
            c = sub[ep].values.astype(float)
            m = ~np.isnan(c)
            yz = StandardScaler().fit_transform(c[m].reshape(-1, 1)).ravel()
            Yi[m, col[ep]] = yz
        X_blocks.append(Xi); Y_blocks.append(Yi)

        # one block per external source (disjoint molecules; only its own column filled)
        for ek in external:
            Xe = self._ext_X[ek]
            Ye = np.full((Xe.shape[0], n_tasks), np.nan, dtype=np.float32)
            yz = StandardScaler().fit_transform(self._ext_y[ek].reshape(-1, 1)).ravel()
            Ye[:, col[ek]] = yz
            X_blocks.append(Xe); Y_blocks.append(Ye)

        X = torch.tensor(np.vstack(X_blocks), device=self.device)
        Y = np.vstack(Y_blocks)
        Yt = torch.tensor(Y, device=self.device)
        mask = ~torch.isnan(Yt)
        Yt = torch.nan_to_num(Yt)
        return self._fit_masked(X, Yt, mask, n_tasks)
