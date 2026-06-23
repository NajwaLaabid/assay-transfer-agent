"""Production pretrain->finetune transfer bench for OpenADMET (final experiments).

Mechanism (shared-trunk MLP, linear-probe transfer):
  - pretrain ONE MLP (shared trunk + per-source linear heads) multi-task on the
    SELECTED source endpoints, full source labels, masked MSE. Trunk depends only on
    the source SET (+ seed + feature/arch config) -> cached to disk by a stable hash
    so every method (oracle, greedy, agent) reuses the same checkpoints.
  - transfer = Ridge linear-probe on the frozen trunk representation, fit on the
    n_shot target labels.
  - floor / ceiling = the SAME Ridge probe on the RAW scaled features (no trunk):
    floor uses n_shot labels, ceiling uses the FULL target labels. So the triad is
    matched -- only the representation (raw vs trunk) and the label budget vary.

Selection signal (which sources) is scored on a leak-free split, NEVER test:
  - select_split="val": held-out target-labeled train molecules (not in support).
  - select_split="cv" : k-fold out-of-fold predictions on the n_shot support itself.
Final numbers are always on the untouched official test split.

evaluate_transfer returns per-molecule (idx, y_true, y_pred) for BOTH the selection
split and test, so any metric can be recomputed downstream without re-training.
See notes/final_plan.md (execution architecture) and notes/metric_audit.md.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from module.data import ENDPOINTS, LOG_ENDPOINTS, SMILES_COL, load_openadmet
from module.features import smiles_to_combined_features, smiles_to_ecfp
from module.stats import combined_score, pair_extra_stats

REPO = Path(__file__).resolve().parents[1]


def _maybe_log(y: np.ndarray, ep: str) -> np.ndarray:
    return np.log10(np.clip(y, 1e-6, None)) if ep in LOG_ENDPOINTS else y


def _features(smiles: list[str], kind: str) -> tuple[np.ndarray, np.ndarray]:
    if kind == "combined":
        return smiles_to_combined_features(smiles)
    if kind == "ecfp":
        return smiles_to_ecfp(smiles)
    raise ValueError(kind)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, clip: tuple[float, float] | None = None) -> dict:
    # Spearman on RAW preds (true ranking); MAE/R2 on clipped (a linear probe can
    # extrapolate far outside the assay range on a few points, wrecking scale metrics
    # while rank is immune). Clipping is monotone, so it would only perturb Spearman
    # via ties at the boundary -- so we deliberately keep Spearman on raw preds.
    yp_scale = np.clip(y_pred, clip[0], clip[1]) if clip is not None else y_pred
    rho = spearmanr(y_true, y_pred).statistic if len(np.unique(y_pred)) > 1 else 0.0
    rho = 0.0 if rho != rho else float(rho)
    return {
        "spearman": rho,
        "mae": float(mean_absolute_error(y_true, yp_scale)),
        "r2": float(r2_score(y_true, yp_scale)) if len(y_true) > 1 else float("nan"),
    }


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


class PretrainFinetuneBench:
    def __init__(
        self,
        features: str = "combined",
        select_split: str = "val",
        n_val_max: int = 300,
        cv_folds: int = 5,
        trunk=(512, 128),
        pretrain_epochs: int = 200,
        pretrain_lr: float = 1e-3,
        pretrain_wd: float = 1e-4,
        ridge_alpha: float = 1.0,
        seed: int = 0,
        device: str | None = None,
        ckpt_dir: str | None = None,
        feat_cache_dir: str | None = None,
    ) -> None:
        self.features = features
        self.select_split = select_split
        self.n_val_max = n_val_max
        self.cv_folds = cv_folds
        self.trunk = tuple(trunk)
        self.pretrain_epochs = pretrain_epochs
        self.pretrain_lr = pretrain_lr
        self.pretrain_wd = pretrain_wd
        self.ridge_alpha = ridge_alpha
        self.seed = seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir else (REPO / "checkpoints" / "openadmet_pf")
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.train = load_openadmet("train")
        self.test = load_openadmet("test")
        Xtr, self.vtr = self._load_features("train", feat_cache_dir)
        Xte, self.vte = self._load_features("test", feat_cache_dir)
        # one scaler fit on valid train rows; raw features sanitized (RDKit can emit inf/nan)
        Xtr = np.nan_to_num(Xtr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        Xte = np.nan_to_num(Xte, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        self._scaler = StandardScaler().fit(Xtr[self.vtr])
        self.Xtr = self._scaler.transform(Xtr).astype(np.float32)
        self.Xte = self._scaler.transform(Xte).astype(np.float32)
        self.in_dim = self.Xtr.shape[1]
        self._trunk_cache: dict[str, _MultiTaskMLP] = {}

        # config string folded into the checkpoint hash so stale caches never collide
        self._cfg_tag = (
            f"feat={features};trunk={self.trunk};ep={pretrain_epochs};"
            f"lr={pretrain_lr};wd={pretrain_wd};seed={seed}"
        )
        # selectable source names (extended by the pooled bench with external assays)
        self.valid_sources = set(ENDPOINTS)

    def _load_features(self, split: str, cache_dir: str | None):
        cache_dir = Path(cache_dir) if cache_dir else (REPO / "data" / "_feat_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        fp = cache_dir / f"openadmet_{split}_{self.features}.npz"
        if fp.exists():
            d = np.load(fp)
            return d["X"], d["valid"]
        df = self.train if split == "train" else self.test
        X, valid = _features(df[SMILES_COL].tolist(), self.features)
        np.savez_compressed(fp, X=X.astype(np.float32), valid=valid)
        return X.astype(np.float32), valid

    # ---- candidate stats (same view the audit/heuristic/agent use) ----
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

    # ---- splits (deterministic, leak-free) ----
    def _target_train_idx(self, target: str) -> np.ndarray:
        """Row indices into self.train with a target label and valid features."""
        return np.where(self.train[target].notna().values & self.vtr)[0]

    def support_val_indices(self, target: str, n_shot: int, seed: int):
        """support = n_shot sampled target-labeled train rows; val = the rest (capped)."""
        idx = self._target_train_idx(target)
        rng = np.random.default_rng(seed)
        n = min(n_shot, len(idx))
        perm = rng.permutation(len(idx))
        sup = idx[perm[:n]]
        rest = idx[perm[n:]]
        if len(rest) > self.n_val_max:
            rest = rest[rng.permutation(len(rest))[: self.n_val_max]]
        return sup, rest

    def _val_from_support(self, target: str, support_idx: np.ndarray, seed: int):
        """For a CHOSEN support set (active acquisition): val = the rest of the target
        pool, capped. Keeps the test split untouched."""
        pool = self._target_train_idx(target)
        sup = np.asarray(support_idx, dtype=np.int64)
        rest = np.array([i for i in pool if i not in set(sup.tolist())], dtype=np.int64)
        if len(rest) > self.n_val_max:
            rng = np.random.default_rng(seed)
            rest = rest[rng.permutation(len(rest))[: self.n_val_max]]
        return sup, rest

    def pool_representation(self, target: str, sources: list[str], kind: str = "trunk"):
        """Candidate-pool rows (target-labeled train) and their representation, for the
        acquisition step. kind='trunk' = pretrained-trunk features (source-conditioned),
        'raw' = scaled ECFP+RDKit. Reuses the cached trunk; no labels touched."""
        pool = self._target_train_idx(target)
        if kind == "raw":
            return pool, self.Xtr[pool]
        sources = [s for s in sources if s != target and s in self.valid_sources]
        net = self.pretrain_trunk(sources) if sources else self.random_trunk()
        return pool, self._represent(net, pool, "tr")

    # ---- pretraining (cached on disk by source set) ----
    def _set_hash(self, sources: list[str]) -> str:
        key = json.dumps(sorted(sources)) + "|" + self._cfg_tag
        return hashlib.sha1(key.encode()).hexdigest()[:16]

    def random_trunk(self) -> _MultiTaskMLP:
        """Untrained trunk (fixed seed). The matched no-pretraining floor: same
        architecture, probed identically to a pretrained trunk -- only pretraining
        differs, so floor->transfer isolates the value of pretraining."""
        if "__random__" not in self._trunk_cache:
            torch.manual_seed(self.seed)
            net = _MultiTaskMLP(self.in_dim, 1, trunk=self.trunk).to(self.device)
            net.eval()
            self._trunk_cache["__random__"] = net
        return self._trunk_cache["__random__"]

    def pretrain_trunk(self, sources: list[str]) -> _MultiTaskMLP:
        sources = sorted(s for s in sources if s in self.valid_sources)
        h = self._set_hash(sources)
        if h in self._trunk_cache:
            return self._trunk_cache[h]
        fp = self.ckpt_dir / f"trunk_{h}.pt"
        if fp.exists():
            ck = torch.load(fp, map_location=self.device)
            net = _MultiTaskMLP(ck["in_dim"], ck["n_tasks"], trunk=self.trunk).to(self.device)
            net.load_state_dict(ck["state_dict"])
            net.eval()
            self._trunk_cache[h] = net
            return net
        net = self._train_trunk(sources)
        torch.save(
            {"state_dict": net.state_dict(), "in_dim": self.in_dim,
             "n_tasks": len(sources), "sources": sources, "cfg": self._cfg_tag},
            fp,
        )
        self._trunk_cache[h] = net
        return net

    def _train_trunk(self, sources: list[str]) -> _MultiTaskMLP:
        torch.manual_seed(self.seed)
        X = torch.tensor(self.Xtr[self.vtr], device=self.device)
        sub = self.train.loc[self.vtr]
        Y = np.full((X.shape[0], len(sources)), np.nan, dtype=np.float32)
        for j, ep in enumerate(sources):
            col = sub[ep].values.astype(float)
            m = ~np.isnan(col)
            y = _maybe_log(col[m], ep)
            sc = StandardScaler().fit(y.reshape(-1, 1))
            Y[m, j] = sc.transform(y.reshape(-1, 1)).ravel()
        Yt = torch.tensor(Y, device=self.device)
        mask = ~torch.isnan(Yt)
        Yt = torch.nan_to_num(Yt)
        return self._fit_masked(X, Yt, mask, len(sources))

    def _fit_masked(self, X, Yt, mask, n_tasks: int) -> _MultiTaskMLP:
        torch.manual_seed(self.seed)
        net = _MultiTaskMLP(X.shape[1], n_tasks, trunk=self.trunk).to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=self.pretrain_lr, weight_decay=self.pretrain_wd)
        net.train()
        for _ in range(self.pretrain_epochs):
            opt.zero_grad()
            se = (net(X) - Yt) ** 2 * mask
            loss = se.sum() / mask.sum().clamp(min=1)
            loss.backward()
            opt.step()
        net.eval()
        return net

    def _represent(self, net: _MultiTaskMLP | None, rows: np.ndarray, source: str = "tr") -> np.ndarray:
        X = self.Xtr[rows] if source == "tr" else self.Xte[rows]
        if net is None:  # raw-feature probe (floor/ceiling)
            return X
        with torch.no_grad():
            R = net.represent(torch.tensor(X, device=self.device)).cpu().numpy()
        return R

    def _fit_probe(self, Rsup, ysup):
        ys = StandardScaler().fit(ysup.reshape(-1, 1))
        yz = ys.transform(ysup.reshape(-1, 1)).ravel()
        head = Ridge(alpha=self.ridge_alpha).fit(Rsup, yz)
        return lambda R: ys.inverse_transform(head.predict(R).reshape(-1, 1)).ravel()

    def _clip_range(self, target: str) -> tuple[float, float]:
        """Observed (transformed) range of the target assay. A linear probe on the
        neural trunk can extrapolate far outside it on a few test molecules, which
        wrecks MAE/R2 (rank-based Spearman is immune). Clamping predictions to the
        range a real assay can produce is monotone -> Spearman/selection unchanged,
        MAE/R2 made meaningful."""
        if not hasattr(self, "_clip_cache"):
            self._clip_cache = {}
        if target not in self._clip_cache:
            y = _maybe_log(self.train[target].dropna().values.astype(float), target)
            self._clip_cache[target] = (float(y.min()), float(y.max()))
        return self._clip_cache[target]

    # ---- the call the agent/heuristic/oracle share ----
    def evaluate_transfer(self, target: str, sources: list[str], n_shot: int, seed: int,
                          support_idx=None) -> dict:
        sources = [s for s in sources if s != target and s in self.valid_sources]
        if support_idx is None:
            sup, val = self.support_val_indices(target, n_shot, seed)
        else:
            sup, val = self._val_from_support(target, support_idx, seed)
        mte = np.where(self.test[target].notna().values & self.vte)[0]
        ysup = _maybe_log(self.train.loc[sup, target].values.astype(float), target)
        yval = _maybe_log(self.train.loc[val, target].values.astype(float), target)
        yte = _maybe_log(self.test.loc[mte, target].values.astype(float), target)

        net = self.pretrain_trunk(sources) if sources else self.random_trunk()
        Rsup = self._represent(net, sup, "tr")
        Rte = self._represent(net, mte, "te")
        predict = self._fit_probe(Rsup, ysup)
        clip = self._clip_range(target)
        tepred = predict(Rte)

        if self.select_split == "cv":
            sel_idx, sel_true, sel_pred = self._cv_oof(Rsup, ysup, sup, seed)
        else:
            sel_idx, sel_true, sel_pred = val, yval, predict(self._represent(net, val, "tr"))
        out = {
            "target": target, "sources": sources, "n_shot": int(len(sup)), "seed": seed,
            "select": {"idx": np.asarray(sel_idx), "y_true": np.asarray(sel_true),
                       "y_pred": np.asarray(sel_pred), **_metrics(sel_true, sel_pred, clip)},
            "test": {"idx": mte, "y_true": yte, "y_pred": tepred, **_metrics(yte, tepred, clip)},
        }
        out["score"] = out["select"]["spearman"]  # selection signal (leak-free)
        return out

    def _cv_oof(self, Rsup, ysup, sup_idx, seed):
        n = len(ysup)
        k = min(self.cv_folds, n)
        oof = np.zeros(n)
        if k < 2:  # too few to CV: leave-one-out trivial -> predict mean
            oof[:] = ysup.mean()
            return sup_idx, ysup, oof
        kf = KFold(n_splits=k, shuffle=True, random_state=seed)
        for tr, te in kf.split(Rsup):
            oof[te] = self._fit_probe(Rsup[tr], ysup[tr])(Rsup[te])
        return sup_idx, ysup, oof

    def evaluate_ceiling(self, target: str, seed: int, epochs: int = 300) -> dict:
        """Abundant-labels ceiling: an MLP (trunk+head) trained end-to-end on ALL
        target train labels, single-task, no transfer. A genuine nonlinear upper
        bound (the matched-MLP ceiling from notes/final_plan.md)."""
        idx = self._target_train_idx(target)
        mte = np.where(self.test[target].notna().values & self.vte)[0]
        y = _maybe_log(self.train.loc[idx, target].values.astype(float), target)
        yte = _maybe_log(self.test.loc[mte, target].values.astype(float), target)
        ys = StandardScaler().fit(y.reshape(-1, 1))
        torch.manual_seed(self.seed + seed)
        X = torch.tensor(self.Xtr[idx], device=self.device)
        yt = torch.tensor(ys.transform(y.reshape(-1, 1)).ravel(), dtype=torch.float32, device=self.device).view(-1, 1)
        net = _MultiTaskMLP(self.in_dim, 1, trunk=self.trunk).to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        net.train()
        for _ in range(epochs):
            opt.zero_grad()
            loss = ((net(X) - yt) ** 2).mean()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pz = net(torch.tensor(self.Xte[mte], device=self.device)).cpu().numpy().ravel()
        tepred = ys.inverse_transform(pz.reshape(-1, 1)).ravel()
        return {"target": target, "sources": ["__CEILING__"], "n_shot": int(len(idx)), "seed": seed,
                "test": {"idx": mte, "y_true": yte, "y_pred": tepred, **_metrics(yte, tepred, self._clip_range(target))},
                "select": None, "score": float("nan")}

    def evaluate_floor_raw(self, target: str, n_shot: int, seed: int) -> dict:
        """Alternate no-transfer floor: raw-feature Ridge on n_shot labels (a strong
        regularized linear baseline). Saved alongside the matched random-trunk floor
        so the headline floor can be chosen downstream."""
        sup, _ = self.support_val_indices(target, n_shot, seed)
        mte = np.where(self.test[target].notna().values & self.vte)[0]
        ysup = _maybe_log(self.train.loc[sup, target].values.astype(float), target)
        yte = _maybe_log(self.test.loc[mte, target].values.astype(float), target)
        tepred = self._fit_probe(self.Xtr[sup], ysup)(self.Xte[mte])
        return {"target": target, "sources": ["__FLOOR_RAW__"], "n_shot": int(len(sup)), "seed": seed,
                "test": {"idx": mte, "y_true": yte, "y_pred": tepred, **_metrics(yte, tepred, self._clip_range(target))},
                "select": None, "score": float("nan")}
