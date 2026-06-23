"""Sandbox cold-start molecule acquisition: the agent gets the SAME input as the kmedoids
heuristic -- the full pool embedding `rep` (n_pool x d) -- plus chemistry (SMILES, RDKit
descriptors, the molecules' values on the OTHER assays) and a persistent python REPL with the
baseline acquisition functions exposed. It explores the geometry however it likes (cluster,
compute distances, run/modify kmedoids, blend with chemistry) and finalizes the molecule indices
to measure. ZERO target labels, NO test, NO target-validation signal -- true cold start.

The question this answers: given the heuristic's own input + its own tool + extra chemical info,
can an agent IMPROVE on plain kmedoids? Its safe move is to just call kmedoids (=tie); to win it
must add something the geometry alone misses.
"""

from __future__ import annotations

import contextlib
import io
import json
import signal
import traceback

import numpy as np

from module.acquire import farthest_first, kmedoids, voptimal
from module.agent import _chat, _parse
from module.aitta import get_client
from module.data import ENDPOINTS, SMILES_COL

_DESCS = ("MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors", "NumRotatableBonds")

_SYS = """You are an experimental-design agent choosing which molecules a chemist should MEASURE
FIRST for a TARGET assay with ZERO existing labels (cold start). You must pick n_shot molecules
from a candidate pool using ONLY chemistry + the pool's learned representation -- you have NO target
labels and NO way to test a selection, so reason from structure, not feedback.

You have a persistent Python REPL. Available in the namespace:
  rep          -- np.ndarray (n_pool x d): the pool's representation (embedding learned from the
                  OTHER assays). THIS IS THE EXACT INPUT THE BASELINE HEURISTIC USES.
  smiles       -- list[str], length n_pool (aligned to rep rows)
  other_assays -- pd.DataFrame (n_pool rows): each molecule's measured values on the OTHER assays
                  (the target column is absent). NaN = unmeasured.
  desc         -- pd.DataFrame (n_pool rows): RDKit descriptors (MolWt, MolLogP, TPSA, HBD, HBA, RotB)
  n_shot, target, np, pd, sklearn, scipy, Chem
  kmedoids(rep, k, seed) / farthest_first(rep, k, seed) / voptimal(rep, k, seed)
       -> positions into rep (0..n_pool-1). These ARE the baselines; you may call, inspect, or modify them.

The baseline to beat is kmedoids(rep, n_shot, seed): representative medoids spanning the embedding.
To improve on it, ADD what geometry alone misses -- e.g. prune near-duplicate scaffolds, ensure the
selection spans the range of the other-assay profiles, or blend representativeness with chemical
diversity. Print what you need to inspect.

Be efficient: write SMALL, FAST snippets (vectorized numpy, no big loops or sweeps); the REPL has a
hard ~25s per-call timeout. You have very few steps -- inspect once or twice, then finalize.
A reasonable plan: call kmedoids to get the baseline picks, inspect their chemical diversity, adjust
if clearly redundant, finalize.

Each turn output EXACTLY ONE JSON object, nothing else:
  {"thought": "...", "tool": "run_python", "code": "sel = kmedoids(rep, n_shot, 0); print(sel)"}
  {"thought": "...", "tool": "finalize", "indices": [3, 8, 12], "rationale": "<=60 words, chemist-facing"}
finalize.indices must be n_shot unique ints in 0..n_pool-1. Output ONLY the JSON."""


class _Timeout(Exception):
    pass


def _alarm(_s, _f):
    raise _Timeout()


def _descriptors(smiles_list):
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
    fns = {"MolWt": Descriptors.MolWt, "MolLogP": Crippen.MolLogP,
           "TPSA": rdMolDescriptors.CalcTPSA, "NumHDonors": rdMolDescriptors.CalcNumHBD,
           "NumHAcceptors": rdMolDescriptors.CalcNumHBA,
           "NumRotatableBonds": rdMolDescriptors.CalcNumRotatableBonds}
    rows = []
    for smi in smiles_list:
        m = Chem.MolFromSmiles(smi)
        rows.append({k: (round(float(fns[k](m)), 2) if m else float("nan")) for k in _DESCS})
    return pd.DataFrame(rows)


def _build_ns(bench, target, pool, rep):
    import pandas as pd
    import scipy
    import sklearn
    from rdkit import Chem
    others = [e for e in ENDPOINTS if e != target]
    sub = bench.train.loc[pool]
    smiles = sub[SMILES_COL].astype(str).tolist()
    return {
        "np": np, "pd": pd, "scipy": scipy, "sklearn": sklearn, "Chem": Chem,
        "rep": np.asarray(rep), "smiles": smiles,
        "other_assays": sub[others].reset_index(drop=True),
        "desc": _descriptors(smiles), "n_shot": None, "target": target,
        "kmedoids": kmedoids, "farthest_first": farthest_first, "voptimal": voptimal,
    }


def _run_python(ns, code, exec_timeout=60):
    buf = io.StringIO()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(exec_timeout)
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, ns)  # noqa: S102 -- offline node, own process, timeout
        out = buf.getvalue()
    except _Timeout:
        out = buf.getvalue() + f"\n[timed out after {exec_timeout}s]"
    except Exception:
        out = buf.getvalue() + "\n[error]\n" + traceback.format_exc().splitlines()[-1]
    finally:
        signal.alarm(0)
    return out[-3500:] if len(out) > 3500 else out


def acquire_agent_sandbox(bench, target, sources, n_shot, seed,
                          model_name="meta-llama/Llama-3.3-70B-Instruct", max_steps=5,
                          exec_timeout=25, verbose=False) -> dict:
    pool, rep = bench.pool_representation(target, sources, kind="trunk")
    ns = _build_ns(bench, target, pool, rep)
    ns["n_shot"] = int(n_shot)
    n_pool = len(pool)

    client, model = get_client(model_name)
    _chat(client, model, [{"role": "user", "content": "ping"}], max_retries=8, base_delay=20.0)
    messages = [{"role": "system", "content": _SYS},
                {"role": "user", "content":
                 f"target={target}, n_pool={n_pool}, n_shot={n_shot}, seed={seed}. Begin. Your move (JSON):"}]
    trace, indices, rationale = [], None, ""
    for step in range(max_steps):
        raw = _chat(client, model, messages)
        obj = _parse(raw)
        trace.append({"step": step, "raw": raw[:1500], "parsed": obj})
        if verbose:
            print(f"--- step {step} ---\n{raw.strip()[:500]}")
        messages.append({"role": "assistant", "content": raw})
        if obj is None:
            messages.append({"role": "user", "content": "Invalid. ONE JSON object only."})
            continue
        tool = obj.get("tool")
        if tool == "finalize":
            idx = obj.get("indices", [])
            indices = [int(i) for i in idx if isinstance(i, (int, float)) and 0 <= int(i) < n_pool]
            rationale = obj.get("rationale", "")
            if len(set(indices)) >= n_shot:
                break
            messages.append({"role": "user", "content":
                             f"Need {n_shot} unique valid indices in 0..{n_pool-1}; got {len(set(indices))}. Retry (JSON)."})
            indices = None
            continue
        try:
            obs = _run_python(ns, obj.get("code", ""), exec_timeout) if tool == "run_python" \
                else f"unknown tool {tool!r}; valid: run_python, finalize"
        except Exception:
            obs = "[tool error] " + traceback.format_exc().splitlines()[-1]
        left = max_steps - step - 1
        nudge = " You MUST finalize now." if left <= 1 else ""
        messages.append({"role": "user", "content":
                         f"Observation:\n{obs}\n\n{left} step(s) left.{nudge} Your move (JSON):"})

    sel = list(dict.fromkeys(indices or []))
    if len(sel) < n_shot:  # fallback: top up with kmedoids (the baseline)
        for p in kmedoids(np.asarray(rep), min(n_shot * 2, n_pool), seed):
            if int(p) not in sel:
                sel.append(int(p))
            if len(sel) >= n_shot:
                break
    sel = sel[:n_shot]
    return {"support_idx": pool[np.array(sel, dtype=np.int64)], "indices": sel,
            "rationale": rationale, "trace": trace}
