"""Agent-driven molecule acquisition. The candidate pool is clustered in the (source-
conditioned) representation; the agent sees each cluster's size + mean ADMET property
profile and allocates the n_shot labeling budget across clusters, with a chemist
rationale. We materialize the allocation by taking the medoid-nearest molecules of each
chosen cluster, with a farthest-first fallback to fill the budget. One-shot (no rounds).

Used for Phase B (fixed sources) and the molecule half of Phase C (coupled selection).
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from module.acquire import farthest_first, kmedoids
from module.agent import _chat, _parse
from module.aitta import get_client
from module.data import ENDPOINTS, SMILES_COL

_SYS = """You are an experimental-design advisor for ADMET assays. A chemist can label only
n_shot molecules for a sparse TARGET assay and wants the MOST INFORMATIVE set to train a
predictor. The candidate pool is clustered by chemical/representation similarity. For each
cluster you see its size and the mean value of each measured ADMET property. Allocate the
n_shot budget across clusters to best COVER the chemical/property space and inform the
target -- prefer spreading across diverse clusters over concentrating in one.
Respond with EXACTLY ONE JSON object, nothing else:
  {"allocation": {"0": 2, "3": 2, "5": 1}, "rationale": "<=80 words, chemist-friendly"}
The counts must sum to n_shot. Output ONLY the JSON."""


def _cluster_summary(bench, pool, rep, n_clusters, seed):
    Z = StandardScaler().fit_transform(rep)
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(Z)
    sub = bench.train.loc[pool]
    clusters, medoid_order = {}, {}
    for c in range(n_clusters):
        members = np.where(km.labels_ == c)[0]  # positions into pool
        if len(members) == 0:
            continue
        d = np.linalg.norm(Z[members] - km.cluster_centers_[c], axis=1)
        medoid_order[c] = members[np.argsort(d)]  # nearest-to-centroid first
        props = {}
        for ep in ENDPOINTS:
            vals = sub.iloc[members][ep].values.astype(float)
            if np.any(~np.isnan(vals)):
                props[ep] = round(float(np.nanmean(vals)), 2)
        clusters[c] = {"size": int(len(members)), "mean_properties": props}
    return clusters, medoid_order


def acquire_agent(bench, target, sources, n_shot, seed,
                  model_name="meta-llama/Llama-3.3-70B-Instruct", n_clusters=8,
                  rep_kind="trunk", verbose=False) -> dict:
    pool, rep = bench.pool_representation(target, sources, kind=rep_kind)
    n_clusters = min(n_clusters, len(pool))
    clusters, medoid_order = _cluster_summary(bench, pool, rep, n_clusters, seed)
    context = {"target": target, "n_shot": n_shot, "n_clusters": len(clusters), "clusters": clusters}

    client, model = get_client(model_name)
    _chat(client, model, [{"role": "user", "content": "ping"}], max_retries=8, base_delay=20.0)
    raw = _chat(client, model, [
        {"role": "system", "content": _SYS},
        {"role": "user", "content": f"Problem:\n{json.dumps(context, indent=2)}\n\nYour allocation (JSON):"},
    ])
    obj = _parse(raw)
    alloc = (obj or {}).get("allocation", {}) or {}
    if verbose:
        print(raw.strip())

    sel_pos: list[int] = []
    for cid, cnt in alloc.items():
        try:
            c, cnt = int(cid), int(cnt)
        except (ValueError, TypeError):
            continue
        if c in medoid_order:
            sel_pos.extend(int(p) for p in medoid_order[c][:cnt])
    sel_pos = list(dict.fromkeys(sel_pos))
    if len(sel_pos) < n_shot:  # fallback: fill with farthest-first spread
        for p in farthest_first(rep, min(n_shot * 2, len(pool)), seed):
            if int(p) not in sel_pos:
                sel_pos.append(int(p))
            if len(sel_pos) >= n_shot:
                break
    sel_pos = sel_pos[:n_shot]
    return {"support_idx": pool[np.array(sel_pos, dtype=np.int64)],
            "allocation": alloc, "rationale": (obj or {}).get("rationale", ""), "raw": raw}


_SYS_PERMOL = """You are an experimental-design advisor for ADMET assays. A chemist has a
TARGET assay with NO measurements yet and can afford to measure only n_shot molecules first.
You are shown a diverse shortlist of candidate molecules; for each you see its SMILES, a few
interpretable RDKit descriptors, and its ALREADY-MEASURED values on the OTHER assays (the
target column is unknown). Pick EXACTLY n_shot molecules that, measured first, would best train
a predictor for the target -- prefer a set that spreads across scaffolds and covers the range of
the other-assay profiles (diverse, non-redundant), not near-duplicates. Give a short chemical
reason per molecule grounded in its profile/descriptors.
Respond with EXACTLY ONE JSON object, nothing else:
  {"selected": ["m3","m7","m12"], "reasons": {"m3":"<=20 words", "m7":"...", "m12":"..."}}
The list must have exactly n_shot ids from the candidates. Output ONLY the JSON."""

_DESCS = ("MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors", "NumRotatableBonds")


def _rdkit_desc(smiles: str) -> dict:
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return {}
    fns = {"MolWt": Descriptors.MolWt, "MolLogP": Crippen.MolLogP,
           "TPSA": rdMolDescriptors.CalcTPSA, "NumHDonors": rdMolDescriptors.CalcNumHBD,
           "NumHAcceptors": rdMolDescriptors.CalcNumHBA,
           "NumRotatableBonds": rdMolDescriptors.CalcNumRotatableBonds}
    return {k: round(float(fns[k](m)), 2) for k in _DESCS}


def acquire_agent_permol(bench, target, sources, n_shot, seed,
                         model_name="meta-llama/Llama-3.3-70B-Instruct",
                         shortlist_factor=3, max_shortlist=30, rep_kind="trunk",
                         verbose=False) -> dict:
    """Per-molecule cold-start acquisition. From a diverse shortlist (farthest-first in the
    source-conditioned representation), the agent NAMES the exact molecules to measure for the
    target, each with a chemical rationale -- using only other-assay values + descriptors, no
    target labels. Demo-facing: returns the named picks + reasons."""
    pool, rep = bench.pool_representation(target, sources, kind=rep_kind)
    n_cand = min(len(pool), max(n_shot * shortlist_factor, n_shot + 4), max_shortlist)
    # shortlist = representative medoids spanning the space (NOT farthest-first outliers --
    # extremes train worse predictors); the agent then picks among real chemotype exemplars.
    cand_pos = kmedoids(rep, n_cand, seed)
    others = [e for e in ENDPOINTS if e != target]

    candidates = []
    for j, pos in enumerate(cand_pos):
        r = bench.train.loc[pool[int(pos)]]
        profile = {ep: round(float(r[ep]), 2) for ep in others
                   if ep in r and not np.isnan(float(r[ep]))}
        candidates.append({"id": f"m{j}", "smiles": str(r[SMILES_COL]),
                           "descriptors": _rdkit_desc(str(r[SMILES_COL])),
                           "other_assays": profile})
    context = {"target": target, "n_shot": int(n_shot), "candidates": candidates}

    client, model = get_client(model_name)
    _chat(client, model, [{"role": "user", "content": "ping"}], max_retries=8, base_delay=20.0)
    raw = _chat(client, model, [
        {"role": "system", "content": _SYS_PERMOL},
        {"role": "user", "content": f"Problem:\n{json.dumps(context, indent=2)}\n\nYour picks (JSON):"},
    ])
    obj = _parse(raw)
    if verbose:
        print(raw.strip())
    sel_ids = (obj or {}).get("selected", []) or []
    id2pos = {f"m{j}": int(p) for j, p in enumerate(cand_pos)}
    sel_pos = list(dict.fromkeys(id2pos[i] for i in sel_ids if i in id2pos))
    for p in cand_pos:  # fallback: fill from the (diverse) shortlist in order
        if len(sel_pos) >= n_shot:
            break
        if int(p) not in sel_pos:
            sel_pos.append(int(p))
    sel_pos = sel_pos[:n_shot]
    picks = [{"id": f"m{j}", "smiles": candidates[j]["smiles"],
              "reason": (obj or {}).get("reasons", {}).get(f"m{j}", "")}
             for j, p in enumerate(cand_pos) if int(p) in sel_pos]
    return {"support_idx": pool[np.array(sel_pos, dtype=np.int64)],
            "picks": picks, "reasons": (obj or {}).get("reasons", {}), "raw": raw}
