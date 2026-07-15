"""Molecule acquisition for active transfer learning: given a candidate pool
representation (n_pool x d), pick which n_shot molecules to label. Phase-A methods are
all LABEL-FREE and one-shot (no leakage, no rounds):

  random          -- uniform baseline (the floor).
  farthest_first  -- greedy farthest-point sampling: maximal spread (diversity).
  kmedoids        -- k-means then the medoid of each cluster: representative real mols.
  doptimal        -- greedy D-optimal design: sequentially add the highest-leverage
                     point x^T A^-1 x and rank-1 update A (Sherman-Morrison). By the
                     matrix determinant lemma det(A + xx^T) = det(A)(1 + x^T A^-1 x),
                     so max-leverage IS greedy determinant maximization. Label-free,
                     deterministic; the principled bridge diversity<->uncertainty.
                     (NB: not V-optimality, which minimizes MEAN predictive variance
                     over the pool and needs a different greedy step.)

Returns POSITIONS into the representation array (0..n_pool-1); the caller maps them back
to absolute pool indices. (Label-dependent iterative AL = Phase B, lives elsewhere.)
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import Ridge

METHODS = ("random", "farthest_first", "kmedoids", "doptimal")
METHODS_ITER = ("qbc",)  # label-dependent, needs y


def _z(rep: np.ndarray) -> np.ndarray:
    return StandardScaler().fit_transform(rep)


def random_acq(n_pool: int, k: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).choice(n_pool, size=min(k, n_pool), replace=False)


def farthest_first(rep: np.ndarray, k: int, seed: int) -> np.ndarray:
    Z = _z(rep)
    n = len(Z)
    k = min(k, n)
    first = int(np.random.default_rng(seed).integers(n))
    sel = [first]
    d = np.linalg.norm(Z - Z[first], axis=1)
    for _ in range(k - 1):
        i = int(np.argmax(d))
        sel.append(i)
        d = np.minimum(d, np.linalg.norm(Z - Z[i], axis=1))
    return np.array(sel, dtype=np.int64)


def kmedoids(rep: np.ndarray, k: int, seed: int) -> np.ndarray:
    Z = _z(rep)
    k = min(k, len(Z))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
    sel = []
    for c in range(k):
        members = np.where(km.labels_ == c)[0]
        if len(members) == 0:
            continue
        d = np.linalg.norm(Z[members] - km.cluster_centers_[c], axis=1)
        sel.append(int(members[int(np.argmin(d))]))
    return np.array(sel, dtype=np.int64)


def doptimal(rep: np.ndarray, k: int, seed: int, ridge: float = 1.0, max_dim: int = 64) -> np.ndarray:
    Z = _z(rep)
    if Z.shape[1] > max_dim:
        Z = PCA(n_components=max_dim, random_state=seed).fit_transform(Z)
    n = Z.shape[0]
    k = min(k, n)
    X = np.hstack([Z, np.ones((n, 1))])
    Ainv = np.eye(X.shape[1]) / ridge
    sel, chosen = [], np.zeros(n, dtype=bool)
    for _ in range(k):
        lev = np.einsum("ij,jk,ik->i", X, Ainv, X)
        lev[chosen] = -np.inf
        i = int(np.argmax(lev))
        sel.append(i)
        chosen[i] = True
        x = X[i:i + 1].T
        Ax = Ainv @ x
        Ainv = Ainv - (Ax @ Ax.T) / (1.0 + float(x.T @ Ax))
    return np.array(sel, dtype=np.int64)


def qbc(rep: np.ndarray, y: np.ndarray, k: int, seed: int, n_committee: int = 5,
        seed_size: int = 3, ridge: float = 1.0, max_dim: int = 64) -> np.ndarray:
    """Query-by-committee iterative AL (LABEL-dependent). Seed with farthest-first, then
    each round fit a committee of Ridge probes on bootstraps of the labeled set, predict
    the pool, and add the unlabeled molecule with the largest committee disagreement
    (prediction variance). Genuinely uses y + rounds -- distinct from label-free doptimal."""
    Z = _z(rep)
    if Z.shape[1] > max_dim:
        Z = PCA(n_components=max_dim, random_state=seed).fit_transform(Z)
    n = len(Z)
    k = min(k, n)
    rng = np.random.default_rng(seed)
    sel = list(farthest_first(rep, min(seed_size, k), seed))
    chosen = np.zeros(n, dtype=bool)
    chosen[sel] = True
    while len(sel) < k:
        S = np.array(sel)
        preds = np.zeros((n_committee, n))
        for c in range(n_committee):
            bs = rng.choice(len(S), size=len(S), replace=True)
            preds[c] = Ridge(alpha=ridge).fit(Z[S[bs]], y[S[bs]]).predict(Z)
        disagree = preds.var(axis=0)
        disagree[chosen] = -np.inf
        i = int(np.argmax(disagree))
        sel.append(i)
        chosen[i] = True
    return np.array(sel, dtype=np.int64)


def acquire(rep: np.ndarray, n_shot: int, method: str, seed: int, y: np.ndarray | None = None) -> np.ndarray:
    if method == "random":
        return random_acq(len(rep), n_shot, seed)
    if method == "farthest_first":
        return farthest_first(rep, n_shot, seed)
    if method == "kmedoids":
        return kmedoids(rep, n_shot, seed)
    if method == "doptimal":
        return doptimal(rep, n_shot, seed)
    if method == "qbc":
        if y is None:
            raise ValueError("qbc needs y")
        return qbc(rep, y, n_shot, seed)
    raise ValueError(method)
