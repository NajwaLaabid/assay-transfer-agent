"""Expanded-pool shared-trunk MLP bench: 19-source pool (OpenADMET+ASAP+Biogen)
under the richer representation-transfer mechanism. Combines transfer_pool.py
(cross-dataset candidate pool) with transfer_mlp.py (shared-trunk multi-task
pretrain -> linear-probe readout).

The trunk is pretrained on the UNION of molecules across the selected sources,
with one head per selected source and a masked MSE (each molecule contributes only
to the heads it has labels for). Cross-dataset molecules never coincide, so the
union is a vertical stack of per-dataset blocks in the shared ECFP space. Readout
is always on the OpenADMET target (linear probe on the frozen trunk). GPU-aware.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from module.data import ENDPOINTS, LOG_ENDPOINTS, SMILES_COL, load_openadmet
from module.features import smiles_to_ecfp
from module.transfer_mlp import _MultiTaskMLP
from module.transfer_pool import ASAP_CSV, BIOGEN_CSV, EXTERNAL_SOURCES, _maybe_log


def _xgb() -> XGBRegressor:
    return XGBRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=0,
    )


class PoolMLPTransferBench:
    def __init__(self, device: str | None = None, seed: int = 0) -> None:
        import pandas as pd

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed
        self.train = load_openadmet("train")
        self.test = load_openadmet("test")
        Xtr, self.vtr = smiles_to_ecfp(self.train[SMILES_COL].tolist())
        Xte, self.vte = smiles_to_ecfp(self.test[SMILES_COL].tolist())
        self._x_scaler = StandardScaler().fit(Xtr[self.vtr])
        self.Xtr = self._scale(Xtr)
        self.Xte = self._scale(Xte)

        # per external source: (scaled fingerprints, log-scaled labels) over labeled mols
        self._ext_raw = {ds: pd.read_csv(p) for ds, p in [("asap", ASAP_CSV), ("biogen", BIOGEN_CSV)]}
        self._ext_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for s, (ds, smi_col, lab_col, log) in EXTERNAL_SOURCES.items():
            df = self._ext_raw[ds]
            smi = df[smi_col].astype(str).str.split().str[0].tolist()
            Xe, ve = smiles_to_ecfp(smi)
            m = df[lab_col].notna().values & ve
            y = _maybe_log(df.loc[m, lab_col].values.astype(float), log)
            self._ext_arrays[s] = (self._scale(Xe[m]), y)

        self._trunk_cache: dict[frozenset, _MultiTaskMLP] = {}
        self._oof_cache: dict[str, np.ndarray] = {}

    def _scale(self, X: np.ndarray) -> torch.Tensor:
        return torch.tensor(self._x_scaler.transform(X), dtype=torch.float32)

    @property
    def all_sources(self) -> list[str]:
        return list(ENDPOINTS) + list(EXTERNAL_SOURCES)

    # --- stats: OOF predictive |corr|, identical contract to PoolTransferBench ----
    def _oof_train_pred(self, src: str) -> np.ndarray:
        if src in self._oof_cache:
            return self._oof_cache[src]
        Xtr = self.Xtr.numpy()
        if src not in ENDPOINTS:
            Xs, ys = self._ext_arrays[src]
            pred = _xgb().fit(Xs.numpy(), ys).predict(Xtr)  # external -> out-of-sample
        else:
            m = self.train[src].notna().values & self.vtr
            y = _maybe_log(self.train.loc[m, src].values.astype(float), src in LOG_ENDPOINTS)
            idx = np.where(m)[0]
            pred = _xgb().fit(Xtr[m], y).predict(Xtr)
            oof = np.empty(len(idx))
            for tr, va in KFold(5, shuffle=True, random_state=0).split(idx):
                oof[va] = _xgb().fit(Xtr[idx[tr]], y[tr]).predict(Xtr[idx[va]])
            pred[idx] = oof
        self._oof_cache[src] = pred
        return pred

    def candidate_stats(self, target: str) -> dict[str, dict[str, float]]:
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
                ds = "openadmet"
            else:
                n_lab = int(len(self._ext_arrays[src][1]))
                ds = EXTERNAL_SOURCES[src][0]
            out[src] = {"dataset": ds, "n_labels": n_lab, "pred_abs_corr_to_target": abs(r)}
        return out

    # --- mechanism: trunk pretrained on the union of selected sources -------------
    def _pretrain_trunk(self, sources, epochs=200, lr=1e-3, wd=1e-4) -> _MultiTaskMLP:
        key = frozenset(sources)
        if key in self._trunk_cache:
            return self._trunk_cache[key]
        cols = list(sources)
        ci = {s: j for j, s in enumerate(cols)}
        Xparts, Yparts = [], []

        internal = [s for s in cols if s in ENDPOINTS]
        if internal:
            Xo = self.Xtr[self.vtr]
            Yo = np.full((Xo.shape[0], len(cols)), np.nan, dtype=np.float32)
            sub = self.train.loc[self.vtr]
            for s in internal:
                col = sub[s].values.astype(float)
                mm = ~np.isnan(col)
                ys = _maybe_log(col[mm], s in LOG_ENDPOINTS)
                Yo[mm, ci[s]] = StandardScaler().fit_transform(ys.reshape(-1, 1)).ravel()
            Xparts.append(Xo)
            Yparts.append(torch.tensor(Yo))
        for s in cols:
            if s in ENDPOINTS:
                continue
            Xs, ys = self._ext_arrays[s]
            Ye = np.full((Xs.shape[0], len(cols)), np.nan, dtype=np.float32)
            Ye[:, ci[s]] = StandardScaler().fit_transform(ys.reshape(-1, 1)).ravel()
            Xparts.append(Xs)
            Yparts.append(torch.tensor(Ye))

        X = torch.cat(Xparts).to(self.device)
        Y = torch.cat(Yparts).to(self.device)
        mask = ~torch.isnan(Y)
        Y = torch.nan_to_num(Y)

        torch.manual_seed(self.seed)
        net = _MultiTaskMLP(X.shape[1], len(cols)).to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
        net.train()
        for _ in range(epochs):
            opt.zero_grad()
            se = (net(X) - Y) ** 2 * mask
            (se.sum() / mask.sum().clamp(min=1)).backward()
            opt.step()
        net.eval()
        self._trunk_cache[key] = net
        return net

    def evaluate_transfer(self, target, sources, n_shot=30, seed=0) -> dict:
        sources = [s for s in sources if s != target and s in set(self.all_sources)]
        mtr = self.train[target].notna().values & self.vtr
        mte = self.test[target].notna().values & self.vte
        ytr = _maybe_log(self.train.loc[mtr, target].values.astype(float), target in LOG_ENDPOINTS)
        yte = _maybe_log(self.test.loc[mte, target].values.astype(float), target in LOG_ENDPOINTS)

        rng = np.random.default_rng(seed)
        n = min(n_shot, len(ytr))
        sup = rng.choice(len(ytr), size=n, replace=False)
        Xtr_t = self.Xtr[mtr].to(self.device)
        Xte_t = self.Xte[mte].to(self.device)

        net = _MultiTaskMLP(Xtr_t.shape[1], 1).to(self.device) if not sources else self._pretrain_trunk(sources)
        pred = self._readout(net, Xtr_t[sup], ytr[sup], Xte_t, scratch=not sources)

        rho = spearmanr(yte, pred).statistic if len(np.unique(pred)) > 1 else 0.0
        return {
            "target": target, "sources": sources, "n_shot": int(n),
            "n_test": int(mte.sum()),
            "spearman": float(0.0 if rho != rho else rho),
            "mae": float(mean_absolute_error(yte, pred)),
            "r2": float(r2_score(yte, pred)),
        }

    def _readout(self, net, Xsup, ysup, Xte, scratch, epochs=100, lr=1e-3) -> np.ndarray:
        from sklearn.linear_model import Ridge

        ys = StandardScaler().fit(ysup.reshape(-1, 1))
        yz = ys.transform(ysup.reshape(-1, 1)).ravel()
        if scratch:
            # no-transfer floor: train trunk+head from scratch on the n_shot labels
            import torch.nn as nn
            head = nn.Linear(net.rep_dim, 1).to(self.device)
            opt = torch.optim.Adam(list(net.parameters()) + list(head.parameters()), lr=lr, weight_decay=1e-4)
            yt = torch.tensor(yz, dtype=torch.float32).view(-1, 1).to(self.device)
            net.train()
            for _ in range(epochs):
                opt.zero_grad()
                ((head(net.represent(Xsup)) - yt) ** 2).mean().backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                pz = head(net.represent(Xte)).cpu().numpy().ravel()
        else:
            with torch.no_grad():
                Rtr = net.represent(Xsup).cpu().numpy()
                Rte = net.represent(Xte).cpu().numpy()
            pz = Ridge(alpha=1.0).fit(Rtr, yz).predict(Rte)
        return ys.inverse_transform(pz.reshape(-1, 1)).ravel()
