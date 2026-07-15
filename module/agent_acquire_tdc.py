"""TDC cold-start molecule acquisition (sandbox agent). Same design as
module.agent_acquire_sandbox, but for the TDC bench where each task is a SEPARATE assay
on its OWN molecules -- so a candidate molecule has NO values on the other assays. The
`other_assays` context that the OpenADMET sandbox agent gets does not exist here; the agent
reasons from the pool embedding + RDKit descriptors only (exactly kmedoids' input + chemistry).

    from module.agent_acquire_tdc import acquire_agent_sandbox_tdc
"""

from __future__ import annotations

import numpy as np

from module.acquire import farthest_first, kmedoids, doptimal
from module.agent import _chat, _parse
from module.agent_acquire_sandbox import _descriptors, _run_python
from module.aitta import get_client

_SYS = """You are an experimental-design agent choosing which molecules a chemist should MEASURE
FIRST for a TARGET assay with ZERO existing labels (cold start). You must pick n_shot molecules
from a candidate pool using ONLY chemistry + the pool's learned representation -- you have NO target
labels and NO way to test a selection, so reason from structure, not feedback.

You have a persistent Python REPL. Available in the namespace:
  rep     -- np.ndarray (n_pool x d): the pool's representation (embedding learned from the
             OTHER assays). THIS IS THE EXACT INPUT THE BASELINE HEURISTIC USES.
  smiles  -- list[str], length n_pool (aligned to rep rows)
  desc    -- pd.DataFrame (n_pool rows): RDKit descriptors (MolWt, MolLogP, TPSA, HBD, HBA, RotB)
  n_shot, target, np, pd, sklearn, scipy, Chem
  kmedoids(rep, k, seed) / farthest_first(rep, k, seed) / doptimal(rep, k, seed)
       -> positions into rep (0..n_pool-1). These ARE the baselines; you may call, inspect, or modify them.

The baseline to beat is kmedoids(rep, n_shot, seed): representative medoids spanning the embedding.
To improve on it, ADD what geometry alone misses -- e.g. prune near-duplicate scaffolds or blend
representativeness with chemical diversity from the descriptors. Print what you need to inspect.

Be efficient: write SMALL, FAST snippets (vectorized numpy, no big loops or sweeps); the REPL has a
hard ~25s per-call timeout. You have very few steps -- inspect once or twice, then finalize.
A reasonable plan: call kmedoids to get the baseline picks, inspect their chemical diversity, adjust
if clearly redundant, finalize.

Each turn output EXACTLY ONE JSON object, nothing else:
  {"thought": "...", "tool": "run_python", "code": "sel = kmedoids(rep, n_shot, 0); print(sel)"}
  {"thought": "...", "tool": "finalize", "indices": [3, 8, 12], "rationale": "<=60 words, chemist-facing"}
finalize.indices must be n_shot unique ints in 0..n_pool-1. Output ONLY the JSON."""


_SYS_EVEN = """You are an experimental-design agent choosing which molecules a chemist should MEASURE
FIRST for a TARGET assay with ZERO existing labels (cold start). Pick n_shot molecules from a
candidate pool using ONLY chemistry + the pool's learned representation -- you have NO target labels
and NO way to test a selection, so reason from structure, not feedback.

You have a persistent Python REPL. Available in the namespace:
  rep     -- np.ndarray (n_pool x d): the pool's representation (embedding learned from the OTHER assays)
  smiles  -- list[str], length n_pool (aligned to rep rows)
  desc    -- pd.DataFrame (n_pool rows): RDKit descriptors (MolWt, MolLogP, TPSA, HBD, HBA, RotB)
  n_shot, seed, target, np, pd, sklearn, scipy, Chem

Three principled label-free selection strategies are available as callable functions. NONE is
privileged -- they optimise DIFFERENT objectives, and which one best informs the predictor depends on
the pool's chemistry:
  kmedoids(rep, k, seed)       -- representative medoids: k typical exemplars spanning the embedding
                                  (coverage by typicality; robust when the pool is homogeneous).
  farthest_first(rep, k, seed) -- max-min spread: greedily most-distant points (coverage by spread;
                                  reaches the edges of chemical space, can pick outliers).
  doptimal(rep, k, seed)       -- greedy D-optimal design: sequentially takes the highest-leverage
                                  point, i.e. the one the current fit is least certain about
                                  (most informative directions; favours spread-out, high-leverage picks).
Each returns positions into rep (0..n_pool-1). You may call any of them, compare their picks, refine,
or combine. Adopting ONE strategy's output AS-IS is a perfectly valid final answer if you judge it best.

Your job is to REASON about which objective fits THIS pool and finalize the n_shot molecules. For a
heterogeneous / widely-spread pool, a design or spread objective may inform the predictor better than
typical medoids; for a homogeneous pool, representative medoids may generalise better. Inspect the
embedding / descriptors if it helps you decide.

Be efficient: SMALL, FAST snippets (vectorized numpy); the REPL has a hard ~25s per-call timeout. Very
few steps -- inspect once or twice, then finalize.

Each turn output EXACTLY ONE JSON object, nothing else:
  {"thought": "...", "tool": "run_python", "code": "km=kmedoids(rep,n_shot,seed); vo=doptimal(rep,n_shot,seed); print(km, vo)"}
  {"thought": "...", "tool": "finalize", "indices": [3, 8, 12], "method": "doptimal", "rationale": "<=60 words"}
finalize.indices must be n_shot unique ints in 0..n_pool-1. "method" = the strategy you based the pick
on ("kmedoids"/"farthest_first"/"doptimal"/"custom"). Output ONLY the JSON."""


def _build_ns(bench, target, pool):
    import pandas as pd
    import scipy
    import sklearn
    from rdkit import Chem
    smiles = [bench.smiles[target][int(i)] for i in pool]
    return {
        "np": np, "pd": pd, "scipy": scipy, "sklearn": sklearn, "Chem": Chem,
        "smiles": smiles, "desc": _descriptors(smiles), "n_shot": None, "target": target,
        "kmedoids": kmedoids, "farthest_first": farthest_first, "doptimal": doptimal,
    }


def acquire_agent_sandbox_tdc(bench, target, sources, n_shot, seed,
                              model_name="meta-llama/Llama-3.3-70B-Instruct", max_steps=5,
                              exec_timeout=25, verbose=False, even=False) -> dict:
    pool, rep = bench.pool_representation(target, sources, kind="trunk")
    ns = _build_ns(bench, target, pool)
    ns["rep"] = np.asarray(rep)
    ns["n_shot"] = int(n_shot)
    ns["seed"] = int(seed)  # so `kmedoids(rep, n_shot, seed)` reproduces the baseline exactly
    n_pool = len(pool)

    client, model = get_client(model_name)
    _chat(client, model, [{"role": "user", "content": "ping"}], max_retries=8, base_delay=20.0)
    messages = [{"role": "system", "content": _SYS_EVEN if even else _SYS},
                {"role": "user", "content":
                 f"target={target}, n_pool={n_pool}, n_shot={n_shot}, seed={seed}. Begin. Your move (JSON):"}]
    trace, indices, rationale, chosen_method = [], None, "", ""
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
            chosen_method = str(obj.get("method", ""))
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
            obs = "[tool error]"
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
            "rationale": rationale, "chosen_method": chosen_method, "trace": trace}
