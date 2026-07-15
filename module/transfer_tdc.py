"""TDC ADMET Group shared-trunk MLP transfer bench (all-22 LOO, mixed reg/clf).

Each TDC task is a separate assay on its OWN molecule collection. To few-shot a
target task we multi-task-pretrain a shared MLP trunk on the SELECTED source
tasks (one head per source; masked loss: MSE for regression heads, BCE for binary
heads), then read the frozen trunk out on the target's n_shot labels (linear
probe -- Ridge for regression targets, logistic regression for classification;
the no-transfer floor fine-tunes trunk+head from scratch).

Unlike the OpenADMET benches, candidate_stats exposes each task's curated
metadata (stage, unit, type, official TDC description) -- the signal the agent
reasons over. A predictive proxy correlation is also provided (source model's
predictions vs target labels, in the shared ECFP space), so the correlation
heuristic still has something to rank by; the agent's job is to match/beat it
using the metadata, especially across data-provenance boundaries.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from module.features import smiles_to_ecfp
from module.transfer_mlp import _MultiTaskMLP

TDC_DIR = Path(__file__).resolve().parents[1] / "data" / "tdc"
SMILES_COL = "Drug"
LABEL_COL = "Y"


def _xgb() -> XGBRegressor:
    return XGBRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=0,
    )


class TDCMLPTransferBench:
    def __init__(self, device: str | None = None, seed: int = 0,
                 pretrain_epochs: int = 200, ft_epochs: int = 150) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed
        self.pretrain_epochs = pretrain_epochs
        self.ft_epochs = ft_epochs

        meta = pd.read_csv(TDC_DIR / "tasks.csv").set_index("task")
        self.desc = json.load(open(TDC_DIR / "descriptions.json"))
        self.tasks = [t for t in meta.index if t in self.desc]
        self.is_clf = {t: meta.loc[t, "type"] == "classification" for t in self.tasks}
        self.metric = {t: str(meta.loc[t, "metric"]) for t in self.tasks}

        self._load_arrays()
        self._trunk_cache: dict[frozenset, _MultiTaskMLP] = {}
        self._src_model: dict[str, XGBRegressor] = {}

    # --- data: every task in one shared, globally-scaled ECFP space ---------------
    def _load_arrays(self) -> None:
        raw = {}
        union_tr = []
        self.smiles = {}  # target-train SMILES, aligned to Xtr rows (for acquisition agents)
        for t in self.tasks:
            tr = pd.concat(
                [pd.read_csv(TDC_DIR / t / "train.csv"), pd.read_csv(TDC_DIR / t / "valid.csv")],
                ignore_index=True,
            )
            te = pd.read_csv(TDC_DIR / t / "test.csv")
            Xtr, vtr = smiles_to_ecfp(tr[SMILES_COL].astype(str).tolist())
            Xte, vte = smiles_to_ecfp(te[SMILES_COL].astype(str).tolist())
            ytr = tr[LABEL_COL].values.astype(float)[vtr]
            yte = te[LABEL_COL].values.astype(float)[vte]
            raw[t] = (Xtr[vtr], ytr, Xte[vte], yte)
            self.smiles[t] = list(np.asarray(tr[SMILES_COL].astype(str))[vtr])
            union_tr.append(Xtr[vtr])

        self._scaler = StandardScaler().fit(np.vstack(union_tr))
        self.data = {}
        for t in self.tasks:
            Xtr, ytr, Xte, yte = raw[t]
            self.data[t] = {
                "Xtr": torch.tensor(self._scaler.transform(Xtr), dtype=torch.float32),
                "ytr": ytr,
                "Xte": torch.tensor(self._scaler.transform(Xte), dtype=torch.float32),
                "yte": yte,
            }

    @property
    def all_sources(self) -> list[str]:
        return list(self.tasks)

    def pool_representation(self, target: str, sources, kind: str = "trunk"):
        """Candidate-pool rows (target-train molecules) + their representation, for the
        acquisition step. kind='trunk' = frozen source-pretrained-trunk embedding,
        'raw' = scaled ECFP. No target labels touched."""
        Xtr = self.data[target]["Xtr"].to(self.device)
        pool = np.arange(Xtr.shape[0])
        if kind == "raw":
            return pool, Xtr.cpu().numpy()
        sources = [s for s in sources if s != target and s in set(self.tasks)]
        net = self._pretrain_trunk(sources) if sources else _MultiTaskMLP(Xtr.shape[1], 1).to(self.device)
        with torch.no_grad():
            rep = net.represent(Xtr).cpu().numpy()
        return pool, rep

    # --- stats: metadata + predictive proxy correlation ---------------------------
    def _src_pred_on(self, src: str, target: str) -> np.ndarray:
        """Source model (regressor on src's labels) predicting on target's train mols.
        The fitted source model is cached and reused across all targets."""
        if src not in self._src_model:
            ds = self.data[src]
            self._src_model[src] = _xgb().fit(ds["Xtr"].numpy(), ds["ytr"])
        return self._src_model[src].predict(self.data[target]["Xtr"].numpy())

    def support_indices(self, target: str, n_shot: int, seed: int) -> np.ndarray:
        """The exact n_shot support rows evaluate_transfer will train on for this
        (target, n_shot, seed) -- so a cold-start stat uses the same labels the model sees."""
        return self._draw_support(self.data[target]["ytr"], n_shot,
                                  np.random.default_rng(seed), self.is_clf[target])

    def candidate_stats(self, target: str, support_idx: np.ndarray | None = None) -> dict[str, dict]:
        """proxy correlation to the target. support_idx=None uses the FULL target train
        labels (strong, leaky); passing the n_shot support set => the COLD-START stat,
        an honest few-shot estimate that is noise at small n."""
        ytr = self.data[target]["ytr"]
        sel = slice(None) if support_idx is None else support_idx
        yt = ytr[sel]
        out = {}
        for s in self.tasks:
            if s == target:
                continue
            ptr = self._src_pred_on(s, target)[sel]
            r = float(pearsonr(ptr, yt)[0]) if np.std(ptr) > 0 and np.std(yt) > 0 else float("nan")
            d = self.desc[s]
            out[s] = {
                "stage": d["stage"],
                "unit": d["unit"],
                "type": "classification" if self.is_clf[s] else "regression",
                "description": d["text"],
                "n_labels": int(len(self.data[s]["ytr"])),
                "pred_abs_corr_to_target": abs(r),
            }
        return out

    # --- mechanism: masked multi-task trunk over the union of selected sources -----
    def _pretrain_trunk(self, sources) -> _MultiTaskMLP:
        key = frozenset(sources)
        if key in self._trunk_cache:
            return self._trunk_cache[key]
        cols = list(sources)
        ci = {s: j for j, s in enumerate(cols)}
        clf_col = torch.tensor([self.is_clf[s] for s in cols])

        Xparts, Yparts = [], []
        for s in cols:
            d = self.data[s]
            n_s = d["Xtr"].shape[0]
            Y = np.full((n_s, len(cols)), np.nan, dtype=np.float32)
            if self.is_clf[s]:
                Y[:, ci[s]] = d["ytr"]
            else:
                Y[:, ci[s]] = StandardScaler().fit_transform(d["ytr"].reshape(-1, 1)).ravel()
            Xparts.append(d["Xtr"])
            Yparts.append(torch.tensor(Y))

        X = torch.cat(Xparts).to(self.device)
        Y = torch.cat(Yparts).to(self.device)
        mask = ~torch.isnan(Y)
        Y = torch.nan_to_num(Y)
        clf_col = clf_col.to(self.device).unsqueeze(0)

        torch.manual_seed(self.seed)
        net = _MultiTaskMLP(X.shape[1], len(cols)).to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        bce = nn.BCEWithLogitsLoss(reduction="none")
        net.train()
        for _ in range(self.pretrain_epochs):
            opt.zero_grad()
            out = net(X)
            loss_elt = torch.where(clf_col.expand_as(out), bce(out, Y), (out - Y) ** 2)
            (loss_elt * mask).sum().div(mask.sum().clamp(min=1)).backward()
            opt.step()
        net.eval()
        self._trunk_cache[key] = net
        return net

    def _draw_support(self, y: np.ndarray, n_shot: int, rng, clf: bool) -> np.ndarray:
        n = min(n_shot, len(y))
        if not clf:
            return rng.choice(len(y), size=n, replace=False)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        if len(pos) == 0 or len(neg) == 0:
            return rng.choice(len(y), size=n, replace=False)
        n_pos = max(1, min(len(pos), round(n * len(pos) / len(y))))
        n_pos = min(n_pos, n - 1)  # leave room for >=1 negative
        sup = np.concatenate([
            rng.choice(pos, size=n_pos, replace=False),
            rng.choice(neg, size=n - n_pos, replace=False),
        ])
        return sup

    def evaluate_transfer(self, target: str, sources, n_shot: int = 30, seed: int = 0,
                          support_idx=None) -> dict:
        sources = [s for s in sources if s != target and s in set(self.tasks)]
        d = self.data[target]
        ytr, yte = d["ytr"], d["yte"]
        Xtr, Xte = d["Xtr"].to(self.device), d["Xte"].to(self.device)
        clf = self.is_clf[target]

        rng = np.random.default_rng(seed)
        if support_idx is None:
            sup = self._draw_support(ytr, n_shot, rng, clf)
        else:
            sup = np.asarray(support_idx, dtype=np.int64)

        net = (_MultiTaskMLP(Xtr.shape[1], 1).to(self.device)
               if not sources else self._pretrain_trunk(sources))
        rep_tr, rep_te = self._represent(net, Xtr[sup], ytr[sup], Xte, scratch=not sources, clf=clf)

        if clf:
            metrics = self._score_clf(rep_tr, ytr[sup], rep_te, yte, self.metric[target])
        else:
            metrics = self._score_reg(rep_tr, ytr[sup], rep_te, yte, self.metric[target])

        return {
            "target": target, "type": "classification" if clf else "regression",
            "sources": sources, "n_shot": int(len(sup)), "n_test": int(len(yte)),
            "metric": self.metric[target], **metrics,
        }

    def _represent(self, net, Xsup, ysup, Xte, scratch: bool, clf: bool):
        """Return (rep_support, rep_test). scratch=True => fine-tune trunk on the
        n_shot labels first (no-transfer floor); else use the frozen trunk."""
        if scratch:
            head = nn.Linear(net.rep_dim, 1).to(self.device)
            opt = torch.optim.Adam(
                list(net.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-4
            )
            if clf:
                yt = torch.tensor(ysup, dtype=torch.float32).view(-1, 1).to(self.device)
                lossf = nn.BCEWithLogitsLoss()
            else:
                sc = StandardScaler().fit(ysup.reshape(-1, 1))
                yt = torch.tensor(sc.transform(ysup.reshape(-1, 1)), dtype=torch.float32).to(self.device)
                lossf = nn.MSELoss()
            net.train()
            for _ in range(self.ft_epochs):
                opt.zero_grad()
                lossf(head(net.represent(Xsup)), yt).backward()
                opt.step()
            net.eval()
        with torch.no_grad():
            return net.represent(Xsup).cpu().numpy(), net.represent(Xte).cpu().numpy()

    def _score_reg(self, rep_tr, ysup, rep_te, yte, metric) -> dict:
        sc = StandardScaler().fit(ysup.reshape(-1, 1))
        yz = sc.transform(ysup.reshape(-1, 1)).ravel()
        pz = Ridge(alpha=1.0).fit(rep_tr, yz).predict(rep_te)
        pred = sc.inverse_transform(pz.reshape(-1, 1)).ravel()
        rho = spearmanr(yte, pred).statistic if len(np.unique(pred)) > 1 else 0.0
        rho = float(0.0 if rho != rho else rho)
        mae = float(mean_absolute_error(yte, pred))
        return {"spearman": rho, "mae": mae, "roc_auc": float("nan"), "pr_auc": float("nan"),
                "score": mae if metric == "mae" else rho, "score_hb": rho}

    def _score_clf(self, rep_tr, ysup, rep_te, yte, metric) -> dict:
        if len(np.unique(ysup)) < 2 or len(np.unique(yte)) < 2:
            auc = pr = 0.5
        else:
            clf = LogisticRegression(max_iter=1000, C=1.0).fit(rep_tr, ysup)
            score = clf.predict_proba(rep_te)[:, 1]
            auc = float(roc_auc_score(yte, score))
            pr = float(average_precision_score(yte, score))
        return {"spearman": float("nan"), "mae": float("nan"), "roc_auc": auc, "pr_auc": pr,
                "score": pr if metric == "pr-auc" else auc, "score_hb": auc}
