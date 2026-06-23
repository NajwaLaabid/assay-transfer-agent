"""Heuristic source selection: |corr| ranking with a cooccur gate + std filter, and
greedy-forward-with-stopping that sets k adaptively per target via the leak-free
selection split. See notes/metric_audit.md and notes/final_plan.md.
"""

from __future__ import annotations

import numpy as np


def _eligible(st: dict, min_cooccur: int, min_std: float) -> bool:
    # gate: |corr| estimated from too few co-measured molecules is noise
    if st.get("cooccur_with_target", 0) < min_cooccur:
        return False
    # filter: a near-constant source has no signal to transfer
    if st.get("std", 0.0) <= min_std:
        return False
    return True


def rank_by_corr(stats: dict, min_cooccur: int = 20, min_std: float = 1e-9,
                 relax_on_empty: bool = True) -> list[str]:
    """Candidate sources ordered by |corr| to target, after gate+filter. Falls back
    to ungated ranking if the gate empties the pool (sparse targets)."""
    def ranked(pool):
        pool = [e for e in pool if not np.isnan(stats[e].get("abs_corr_to_target", np.nan))]
        return sorted(pool, key=lambda e: stats[e]["abs_corr_to_target"], reverse=True)

    elig = [e for e in stats if _eligible(stats[e], min_cooccur, min_std)]
    out = ranked(elig)
    if not out and relax_on_empty:
        out = ranked(list(stats))
    return out


def greedy_forward_stop(bench, target: str, n_shot: int, seed: int,
                        min_cooccur: int = 20, eps: float = 0.0,
                        max_k: int | None = None) -> dict:
    """Add sources best-first by |corr|, re-score on the selection split after each,
    stop when the next source no longer improves. k is set adaptively. Reuses the
    bench's cached trunks, so this is cheap once the powerset is pretrained."""
    stats = bench.candidate_stats(target)
    ranked = rank_by_corr(stats, min_cooccur=min_cooccur)
    floor = bench.evaluate_transfer(target, [], n_shot, seed)["score"]
    selected: list[str] = []
    best = floor
    history = [{"set": [], "score": float(floor)}]
    for src in ranked:
        cand = selected + [src]
        sc = bench.evaluate_transfer(target, cand, n_shot, seed)["score"]
        history.append({"set": list(cand), "score": float(sc)})
        if sc > best + eps:
            selected, best = cand, sc
            if max_k and len(selected) >= max_k:
                break
        else:
            break
    return {"target": target, "n_shot": n_shot, "seed": seed,
            "selected": selected, "select_score": float(best),
            "floor_score": float(floor), "ranked": ranked, "history": history}
