"""FS-Mol shared-trunk MLP transfer bench (binary few-shot, ChEMBL-metadata pool).

FS-Mol task = one ChEMBL assay (mostly protein-target binding), binary
active/inactive. Each task file is the WHOLE assay; few-shot = a support/query
split WITHIN the target task (official FS-Mol protocol). To few-shot a target we
multi-task pretrain a shared MLP trunk on the SELECTED source tasks (one BCE head
each), then read the frozen trunk out on the target's n_shot support and score on
its query set.

Metric: dAUPRC = AUPRC(query) - active_rate(query)  (FS-Mol's metric; >0 beats
random), plus ROC-AUC. candidate_stats exposes each source's ChEMBL metadata
(target protein, organism, assay description) + a predictive proxy correlation --
the signal the agent reasons over. Unlike TDC the selection axis is target /
protein-family homology, not ADMET process.

Targets + source pool are passed in explicitly (the pool is huge: 4938 train
tasks), so the caller controls scale. Data lives on LUMI: data/fsmol/fs-mol/.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from module.features import smiles_to_ecfp
from module.transfer_mlp import _MultiTaskMLP

FSMOL_DIR = Path(__file__).resolve().parents[1] / "data" / "fsmol"
ROOT = FSMOL_DIR / "fs-mol"


def _xgb() -> XGBRegressor:
    return XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=0)


class FSMolMLPTransferBench:
    def __init__(self, targets: list[str], pool: list[str], device: str | None = None,
                 seed: int = 0, pretrain_epochs: int = 150, ft_epochs: int = 150) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed
        self.pretrain_epochs = pretrain_epochs
        self.ft_epochs = ft_epochs

        meta = pd.read_csv(FSMOL_DIR / "tasks.csv").set_index("task")
        self.desc = json.loads((FSMOL_DIR / "descriptions.json").read_text())
        self.targets = list(targets)
        self.pool = [p for p in pool if p not in set(targets)]
        self._split = {t: meta.loc[t, "split"] for t in self.targets + self.pool}
        self._meta = meta

        self._load_arrays()
        self._trunk_cache: dict[frozenset, _MultiTaskMLP] = {}
        self._src_model: dict[str, XGBRegressor] = {}

    def _load_task(self, task: str) -> tuple[np.ndarray, np.ndarray]:
        path = ROOT / self._split[task] / f"{task}.jsonl.gz"
        smi, y = [], []
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                smi.append(r["SMILES"])
                y.append(float(r["Property"]))
        X, v = smiles_to_ecfp(smi)
        return X[v], np.asarray(y)[v]

    def _load_arrays(self, min_mols: int = 8) -> None:
        raw = {}
        for t in self.targets + self.pool:
            X, y = self._load_task(t)
            if len(y) >= min_mols and len(np.unique(y)) == 2:
                raw[t] = (X, y)
        # drop tasks that failed the filter (too few valid mols / single-class)
        self.targets = [t for t in self.targets if t in raw]
        self.pool = [t for t in self.pool if t in raw]
        if not self.targets:
            raise ValueError("no usable targets after filtering")
        self._scaler = StandardScaler().fit(np.vstack([X for X, _ in raw.values()]))
        self.data = {t: {"X": torch.tensor(self._scaler.transform(X), dtype=torch.float32), "y": y}
                     for t, (X, y) in raw.items()}

    # --- stats: ChEMBL metadata + predictive proxy correlation --------------------
    def _src_pred_on(self, src: str, Xt: np.ndarray) -> np.ndarray:
        if src not in self._src_model:
            d = self.data[src]
            self._src_model[src] = _xgb().fit(d["X"].numpy(), d["y"])
        return self._src_model[src].predict(Xt)

    def candidate_stats(self, target: str, support_idx: np.ndarray | None = None) -> dict[str, dict]:
        d = self.data[target]
        Xt, yt = d["X"].numpy(), d["y"]
        if support_idx is not None:
            Xt, yt = Xt[support_idx], yt[support_idx]
        out = {}
        for s in self.pool:
            ptr = self._src_pred_on(s, Xt)
            r = float(pearsonr(ptr, yt)[0]) if np.std(ptr) > 0 and np.std(yt) > 0 else float("nan")
            m = self.desc.get(s, {})
            out[s] = {
                "target_protein": m.get("target", ""),
                "target_organism": m.get("target_organism", ""),
                "description": (m.get("description", "") or "")[:200],
                "n_labels": int(len(self.data[s]["y"])),
                "pred_abs_corr_to_target": abs(r),
            }
        return out

    # --- mechanism: masked multi-task BCE trunk over selected sources -------------
    def _pretrain_trunk(self, sources) -> _MultiTaskMLP:
        key = frozenset(sources)
        if key in self._trunk_cache:
            return self._trunk_cache[key]
        cols = list(sources)
        ci = {s: j for j, s in enumerate(cols)}
        Xparts, Yparts = [], []
        for s in cols:
            d = self.data[s]
            Y = np.full((d["X"].shape[0], len(cols)), np.nan, dtype=np.float32)
            Y[:, ci[s]] = d["y"]
            Xparts.append(d["X"])
            Yparts.append(torch.tensor(Y))
        X = torch.cat(Xparts).to(self.device)
        Y = torch.cat(Yparts).to(self.device)
        mask = ~torch.isnan(Y)
        Y = torch.nan_to_num(Y)

        torch.manual_seed(self.seed)
        net = _MultiTaskMLP(X.shape[1], len(cols)).to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        bce = nn.BCEWithLogitsLoss(reduction="none")
        net.train()
        for _ in range(self.pretrain_epochs):
            opt.zero_grad()
            (bce(net(X), Y) * mask).sum().div(mask.sum().clamp(min=1)).backward()
            opt.step()
        net.eval()
        self._trunk_cache[key] = net
        return net

    def support_indices(self, target: str, n_shot: int, seed: int) -> np.ndarray:
        return self._draw_support(self.data[target]["y"], n_shot, np.random.default_rng(seed))

    def _draw_support(self, y: np.ndarray, n_shot: int, rng) -> np.ndarray:
        n = min(n_shot, len(y) - 1)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        if len(pos) == 0 or len(neg) == 0:
            return rng.choice(len(y), size=n, replace=False)
        n_pos = max(1, min(len(pos), round(n * len(pos) / len(y))))
        n_pos = min(n_pos, n - 1)
        return np.concatenate([rng.choice(pos, n_pos, replace=False),
                               rng.choice(neg, n - n_pos, replace=False)])

    def evaluate_transfer(self, target: str, sources, n_shot: int = 32, seed: int = 0,
                          readout: str = "finetune") -> dict:
        """readout='finetune': floor and transfer both fine-tune trunk+head on the support;
        they differ ONLY by trunk INIT (random vs family-pretrained) -> isolates whether the
        pretrained init helps. readout='probe': transfer is a logistic probe on the FROZEN
        pretrained trunk -> isolates whether the family representation itself is useful
        (floor still fine-tunes from scratch, as the no-transfer reference)."""
        import copy

        sources = [s for s in sources if s in set(self.pool)]
        d = self.data[target]
        y = d["y"]
        X = d["X"].to(self.device)
        rng = np.random.default_rng(seed)
        sup = self._draw_support(y, n_shot, rng)
        qry = np.setdiff1d(np.arange(len(y)), sup)
        yq = y[qry]
        base = float(yq.mean())

        if len(np.unique(y[sup])) < 2 or len(np.unique(yq)) < 2:
            auc = auprc = float("nan")
        elif sources and readout == "probe":
            net = self._pretrain_trunk(sources)  # frozen; logistic probe on its representation
            with torch.no_grad():
                Rs = net.represent(X[sup]).cpu().numpy()
                Rq = net.represent(X[qry]).cpu().numpy()
            score = LogisticRegression(max_iter=1000).fit(Rs, y[sup]).predict_proba(Rq)[:, 1]
            auc = float(roc_auc_score(yq, score))
            auprc = float(average_precision_score(yq, score))
        else:
            if not sources:
                torch.manual_seed(self.seed)
                net = _MultiTaskMLP(X.shape[1], 1).to(self.device)
            else:
                net = copy.deepcopy(self._pretrain_trunk(sources))  # copy: don't mutate cache
            score = self._finetune_predict(net, X[sup], y[sup], X[qry])
            auc = float(roc_auc_score(yq, score))
            auprc = float(average_precision_score(yq, score))
        d_auprc = float(auprc - base) if auprc == auprc else float("nan")
        return {"target": target, "sources": sources, "n_shot": int(len(sup)),
                "n_query": int(len(qry)), "roc_auc": auc, "auprc": auprc,
                "base_rate": round(base, 3), "score": d_auprc, "score_hb": d_auprc}

    def _finetune_predict(self, net, Xsup, ysup, Xq) -> np.ndarray:
        head = nn.Linear(net.rep_dim, 1).to(self.device)
        opt = torch.optim.Adam(list(net.trunk.parameters()) + list(head.parameters()),
                               lr=1e-3, weight_decay=1e-4)
        yt = torch.tensor(ysup, dtype=torch.float32).view(-1, 1).to(self.device)
        lossf = nn.BCEWithLogitsLoss()
        net.train()
        for _ in range(self.ft_epochs):
            opt.zero_grad()
            lossf(head(net.represent(Xsup)), yt).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            return torch.sigmoid(head(net.represent(Xq))).cpu().numpy().ravel()
