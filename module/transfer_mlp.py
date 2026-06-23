"""Shared-trunk MLP transfer bench (richer mechanism than prediction-stacking).

Mechanism (contrast with module/transfer.py):
  1. pretrain ONE MLP on the SELECTED source endpoints: a shared trunk feeding
     per-source linear heads, trained multi-task on the full source labels with a
     masked MSE (each molecule contributes only to the heads it has labels for).
  2. transfer to the target by reading out the frozen trunk representation with a
     fresh target head fit on the n_shot target labels (linear probe by default;
     optional full fine-tune of trunk+head).
  3. score on the target test split.

The transferred signal is the trunk's LEARNED REPRESENTATION (a hidden vector),
not k scalar predictions -- see notes/type_of_transfer.md. Same agent interface:
the SELECTION is which endpoints go into the multi-task pretraining.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

from module.data import ENDPOINTS, LOG_ENDPOINTS, SMILES_COL, load_openadmet
from module.features import smiles_to_ecfp
from module.stats import combined_score, pair_extra_stats


def _maybe_log(y: np.ndarray, ep: str) -> np.ndarray:
    return np.log10(np.clip(y, 1e-6, None)) if ep in LOG_ENDPOINTS else y


class _MultiTaskMLP(nn.Module):
    def __init__(self, in_dim: int, n_tasks: int, trunk=(512, 128), p_drop=0.1):
        super().__init__()
        layers, d = [], in_dim
        for h in trunk:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(p_drop)]
            d = h
        self.trunk = nn.Sequential(*layers)
        self.heads = nn.Linear(d, n_tasks)
        self.rep_dim = d

    def forward(self, x):
        return self.heads(self.trunk(x))

    def represent(self, x):
        return self.trunk(x)


class MLPTransferBench:
    """Drop-in analog of TransferBench with a shared-trunk MLP mechanism.

    Pretraining depends on the selected source set, so (unlike stacking) it cannot
    be fully precached; we cache by the frozenset of sources within a process.
    """

    def __init__(self, device: str | None = None, seed: int = 0) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed
        self.train = load_openadmet("train")
        self.test = load_openadmet("test")
        Xtr, self.vtr = smiles_to_ecfp(self.train[SMILES_COL].tolist())
        Xte, self.vte = smiles_to_ecfp(self.test[SMILES_COL].tolist())
        self.Xtr = torch.tensor(Xtr)
        self.Xte = torch.tensor(Xte)
        self._x_scaler = StandardScaler().fit(Xtr[self.vtr])
        self._trunk_cache: dict[frozenset, _MultiTaskMLP] = {}

    # --- stats identical to the stacking bench, so the agent sees the same view ---
    def candidate_stats(self, target: str) -> dict[str, dict[str, float]]:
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

    def _scale_x(self, X: torch.Tensor) -> torch.Tensor:
        return torch.tensor(self._x_scaler.transform(X.numpy()), dtype=torch.float32)

    def _pretrain_trunk(self, sources: list[str], epochs=200, lr=1e-3, wd=1e-4) -> _MultiTaskMLP:
        key = frozenset(sources)
        if key in self._trunk_cache:
            return self._trunk_cache[key]
        torch.manual_seed(self.seed)
        Xs = self._scale_x(self.Xtr[self.vtr]).to(self.device)

        # per-source standardized targets + observation mask
        Y = np.full((Xs.shape[0], len(sources)), np.nan, dtype=np.float32)
        sub = self.train[self.vtr.tolist()] if False else self.train.loc[self.vtr]
        scalers = []
        for j, ep in enumerate(sources):
            col = sub[ep].values.astype(float)
            m = ~np.isnan(col)
            y = _maybe_log(col[m], ep)
            sc = StandardScaler().fit(y.reshape(-1, 1))
            Y[m, j] = sc.transform(y.reshape(-1, 1)).ravel()
            scalers.append(sc)
        Yt = torch.tensor(Y).to(self.device)
        mask = ~torch.isnan(Yt)
        Yt = torch.nan_to_num(Yt)

        net = _MultiTaskMLP(Xs.shape[1], len(sources)).to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
        net.train()
        for _ in range(epochs):
            opt.zero_grad()
            pred = net(Xs)
            se = (pred - Yt) ** 2 * mask
            loss = se.sum() / mask.sum().clamp(min=1)
            loss.backward()
            opt.step()
        net.eval()
        self._trunk_cache[key] = net
        return net

    def evaluate_transfer(
        self,
        target: str,
        sources: list[str],
        n_shot: int = 30,
        seed: int = 0,
        finetune: bool = False,
        ft_epochs: int = 100,
        ft_lr: float = 1e-3,
    ) -> dict:
        sources = [s for s in sources if s != target and s in ENDPOINTS]
        mtr = self.train[target].notna().values & self.vtr
        mte = self.test[target].notna().values & self.vte
        ytr = _maybe_log(self.train.loc[mtr, target].values.astype(float), target)
        yte = _maybe_log(self.test.loc[mte, target].values.astype(float), target)

        rng = np.random.default_rng(seed)
        n = min(n_shot, len(ytr))
        sup = rng.choice(len(ytr), size=n, replace=False)

        Xtr_t = self._scale_x(self.Xtr[mtr]).to(self.device)
        Xte_t = self._scale_x(self.Xte[mte]).to(self.device)

        if not sources:
            # no-transfer floor: MLP trained from scratch on the n_shot labels
            net = _MultiTaskMLP(Xtr_t.shape[1], 1).to(self.device)
            pred = self._fit_head(net, Xtr_t[sup], ytr[sup], Xte_t,
                                  finetune=True, epochs=ft_epochs, lr=ft_lr)
        else:
            net = self._pretrain_trunk(sources)
            pred = self._fit_head(net, Xtr_t[sup], ytr[sup], Xte_t,
                                  finetune=finetune, epochs=ft_epochs, lr=ft_lr)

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

    def _fit_head(self, net, Xsup, ysup, Xte, finetune, epochs, lr) -> np.ndarray:
        ys = StandardScaler().fit(ysup.reshape(-1, 1))
        yz = ys.transform(ysup.reshape(-1, 1)).ravel()
        if not finetune:
            # linear probe on the frozen trunk representation
            with torch.no_grad():
                Rtr = net.represent(Xsup).cpu().numpy()
                Rte = net.represent(Xte).cpu().numpy()
            head = Ridge(alpha=1.0).fit(Rtr, yz)
            pz = head.predict(Rte)
        else:
            net = net  # full fine-tune trunk + fresh single head
            head = nn.Linear(net.rep_dim, 1).to(self.device)
            params = list(net.trunk.parameters()) + list(head.parameters())
            opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)
            yt = torch.tensor(yz, dtype=torch.float32).view(-1, 1).to(self.device)
            net.train()
            for _ in range(epochs):
                opt.zero_grad()
                out = head(net.represent(Xsup))
                loss = ((out - yt) ** 2).mean()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                pz = head(net.represent(Xte)).cpu().numpy().ravel()
        return ys.inverse_transform(pz.reshape(-1, 1)).ravel()
