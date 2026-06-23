"""Data layer for the demo app -- fully torch-free.

Everything the UI needs is precomputed:
  - candidate menu + assay metadata: app/assets/candidate_stats.json
  - agent runs / traces / gauge: results/agent_pf/*, results/oracle_pf/summary.csv
  - any source-subset score (you-vs-agent AND the live agent's per-step feedback):
    looked up from results/oracle_pf (every 2^8 subset of each target's candidates is
    already evaluated there, on both the select and test splits)
  - latent 2D scatter: app/assets/latent_coords.parquet (precomputed offline)

The only runtime dependency beyond pandas/numpy is the Aitta LLM call in live mode
(remote, not CPU-bound). No torch / rdkit / xgboost / sklearn in the request path.
"""

from __future__ import annotations

import json
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().parent / "assets"
RESULTS = REPO / "results"
if str(REPO) not in sys.path:  # only for the lazy aitta import in live mode
    sys.path.insert(0, str(REPO))

INFO_CONDITIONS = ["full", "corr_only", "meta_only"]
N_SHOTS = [5, 10, 25, 50]
DEFAULT_MODEL = "meta-llama/Llama-3.3-70B-Instruct"
LATENT_CONDITIONS = ["No transfer", "Random pick", "Agent's pick", "All sources"]

REFERENCE_METHODS = {
    "floor": "No transfer",
    "all": "All sources",
    "greedy": "Heuristic (|corr|)",
    "oracle": "Oracle (cheats)",
    "ceiling": "Abundant-label ceiling",
}


# ----------------------------- menu (precomputed) -----------------------------
@lru_cache(maxsize=1)
def load_menu() -> dict:
    return json.loads((ASSETS / "candidate_stats.json").read_text())


def endpoints() -> list[str]:
    return load_menu()["endpoints"]


def candidate_overview(target: str) -> pd.DataFrame:
    """All candidate stats for a target (info-independent), for the menu plots."""
    m = load_menu()
    rows = []
    for ep, s in m["stats"][target].items():
        rows.append({"source": ep,
                     "coverage": s["coverage"],
                     "abs_corr": s["abs_corr_to_target"],
                     "cooccur": int(s["cooccur_with_target"]),
                     "stage": m["meta"][ep]["stage"]})
    return pd.DataFrame(rows).sort_values("abs_corr").reset_index(drop=True)


def target_values(target: str) -> pd.Series:
    """Measured target-endpoint values over its molecule pool (for the distribution)."""
    return latent_df(target, "No transfer")["value"]


def candidate_table(target: str, info: str) -> pd.DataFrame:
    m = load_menu()
    rows = []
    for ep, st in m["stats"][target].items():
        meta = m["meta"][ep]
        row = {"source": ep}
        if info in ("full", "corr_only"):
            row |= {"coverage": round(st["coverage"], 3),
                    "abs_corr": round(st["abs_corr_to_target"], 3),
                    "cooccur": int(st["cooccur_with_target"])}
        if info in ("full", "meta_only"):
            row |= {"stage": meta["stage"], "unit": meta["unit"]}
        rows.append(row)
    df = pd.DataFrame(rows)
    if "abs_corr" in df.columns:
        df = df.sort_values("abs_corr", ascending=False)
    return df.reset_index(drop=True)


# ----------------------------- agent runs + traces -----------------------------
@lru_cache(maxsize=1)
def load_agent_summary() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "agent_pf" / "summary.csv")


@lru_cache(maxsize=1)
def _load_selections() -> dict:
    out = {}
    with open(RESULTS / "agent_pf" / "selections.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            out[(r["target"], r["n_shot"], r["seed"], r["info"])] = r
    return out


def list_seeds(target: str, n_shot: int, info: str) -> list[int]:
    return sorted(s for (t, n, s, i) in _load_selections() if t == target and n == n_shot and i == info)


def get_run(target: str, n_shot: int, info: str, seed: int) -> Optional[dict]:
    return _load_selections().get((target, n_shot, seed, info))


# ----------------------------- subset score lookup -----------------------------
@lru_cache(maxsize=1)
def _oracle() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "oracle_pf" / "summary.csv")


@lru_cache(maxsize=1)
def _set_id_by_endpoints() -> dict:
    """frozenset(endpoint names) -> source_set_id (from the powerset enumeration)."""
    ss = pd.read_csv(RESULTS / "oracle_pf" / "source_sets.csv")
    out = {}
    for _, r in ss.iterrows():
        eps = frozenset(str(r["endpoints"]).split("|")) if pd.notna(r["endpoints"]) else frozenset()
        out[eps] = r["source_set_id"]
    return out


def lookup_score(target: str, sources, n_shot: int, split: str = "test") -> Optional[dict]:
    """Mean (over seeds) Spearman/MAE for an arbitrary source subset, from oracle_pf.
    Empty set -> the no-transfer floor (__random__ trunk)."""
    sources = [s for s in sources if s != target]
    sid = "__random__" if not sources else _set_id_by_endpoints().get(frozenset(sources))
    if sid is None:
        return None
    o = _oracle()
    sub = o[(o["target"] == target) & (o["n_shot"] == n_shot)
            & (o["split"] == split) & (o["source_set_id"] == sid)]
    if not len(sub):
        return None
    return {"spearman": float(sub["spearman"].mean()), "mae": float(sub["mae"].mean())}


def score_set(target: str, sources, n_shot: int) -> Optional[dict]:
    """You-vs-agent: test-split score for the picked set + the no-transfer floor."""
    s = lookup_score(target, sources, n_shot, "test")
    if s is None:
        return None
    floor = lookup_score(target, [], n_shot, "test")
    return {"test_spearman": s["spearman"], "test_mae": s["mae"],
            "floor_spearman": floor["spearman"] if floor else None}


@lru_cache(maxsize=1)
def _reference_table() -> pd.DataFrame:
    o = _oracle()
    return o[o["split"] == "test"]


def gauge_values(target: str, n_shot: int, info: str) -> dict:
    ref = _reference_table()
    sub = ref[(ref["target"] == target) & (ref["n_shot"] == n_shot)]
    out = {}
    for method, label in REFERENCE_METHODS.items():
        # ceiling = trained on the target's abundant labels, so its n_shot is the full
        # label count (not 5/10/25/50) -- look it up without the n_shot filter.
        rows = ref[ref["target"] == target] if method == "ceiling" else sub
        vals = rows[rows["method"] == method]["spearman"]
        if len(vals):
            out[label] = float(vals.mean())
    ag = load_agent_summary()
    agsub = ag[(ag["target"] == target) & (ag["n_shot"] == n_shot) & (ag["method"] == f"agent_{info}")]
    if len(agsub):
        out["Agent"] = float(agsub["test_spearman"].mean())
    return out


# ----------------------------- latent map (precomputed) -----------------------------
@lru_cache(maxsize=1)
def _latent() -> pd.DataFrame:
    return pd.read_parquet(ASSETS / "latent_coords.parquet")


def latent_df(target: str, condition: str) -> pd.DataFrame:
    d = _latent()
    return d[(d["target"] == target) & (d["condition"] == condition)]


def latent_sources_label(target: str, condition: str) -> str:
    d = latent_df(target, condition)
    return d["sources_label"].iloc[0] if len(d) else ""


# ----------------------------- replay -----------------------------
def iter_replay(run: dict, delay: float = 0.6) -> Iterator[dict]:
    for t in run.get("trace", []):
        obj = t.get("parsed")
        if not obj:
            continue
        step = t["step"]
        if obj.get("action") == "evaluate":
            yield {"kind": "evaluate", "step": step, "sources": obj.get("sources", []),
                   "reason": obj.get("reason", ""), "score": None}
        elif obj.get("action") == "finalize":
            yield {"kind": "finalize", "step": step,
                   "sources": obj.get("sources", run.get("selected", [])),
                   "rationale": obj.get("rationale", run.get("rationale", ""))}
        time.sleep(delay)
    if not any(t.get("parsed", {}).get("action") == "finalize" for t in run.get("trace", [])):
        yield {"kind": "finalize", "step": -1, "sources": run.get("selected", []),
               "rationale": run.get("rationale", "")}


# ----------------------------- live agent (remote LLM + lookup scoring) -----------------------------
# prompt pieces mirror module/agent_openadmet.py so the live demo matches the saved runs
_SYSTEM_HEAD = """You are a transfer-learning advisor for ADMET property prediction.
A chemist has a SPARSE target assay with only n_shot labeled molecules. Choose which
other (source) assays to multi-task pretrain a shared model on, so that fine-tuning on
the n_shot target labels predicts the target well -- and justify it for a chemist.
"""
_SYSTEM_INFO = {
    "full": """Each candidate source comes with: ADMET stage, unit, an assay description,
its training coverage, and |Pearson correlation| to the target on co-measured molecules
(abs_corr_to_target) plus how many molecules that was estimated from (cooccur). The
sources share molecules with the target, so correlation is informative -- but prefer
sources whose assay BIOLOGY is also mechanistically related (same ADMET process,
enzyme/tissue, or physicochemical axis), especially when cooccur is small.""",
    "meta_only": """Each candidate source comes with its ADMET stage, unit, and an assay
description. Reason about which sources to borrow from PURELY from assay BIOLOGY --
prefer sources mechanistically related to the target (same ADMET process, same
enzyme/tissue, same physicochemical axis).""",
    "corr_only": """Each candidate source comes with its training coverage and
|Pearson correlation| to the target (abs_corr_to_target) plus the number of co-measured
molecules (cooccur). Pick the sources most likely to transfer based on this.""",
}
_SYSTEM_TAIL = """
Respond with EXACTLY ONE JSON object per turn, nothing else:
  {"action": "evaluate", "sources": ["LogD", "KSOL"], "reason": "why try this"}
  {"action": "finalize", "sources": ["..."], "rationale": "<=120 words, chemist-friendly"}

Use `evaluate` to measure a candidate source set -- it returns a validation score
(Spearman, higher is better). Try a few sets, compare against the no-transfer floor,
then `finalize` with a small, well-justified set. Output ONLY the JSON."""
_STAT_KEEP = {"full": ("coverage", "abs_corr_to_target", "cooccur_with_target"),
              "meta_only": (), "corr_only": ("coverage", "abs_corr_to_target", "cooccur_with_target")}
_META_FIELDS = {"full": ("stage", "unit", "description"),
                "meta_only": ("stage", "unit", "description"), "corr_only": ()}


def _candidate_view(target: str, info: str) -> dict:
    m = load_menu()
    keep, mfields = _STAT_KEEP[info], _META_FIELDS[info]
    view = {}
    for ep, st in m["stats"][target].items():
        d = {k: (round(st[k], 3) if isinstance(st[k], float) else st[k]) for k in keep}
        for mf in mfields:
            d[mf] = m["meta"][ep][mf]
        view[ep] = d
    return view


def _parse(raw: str) -> Optional[dict]:
    import re
    mt = re.search(r"\{.*\}", raw, re.DOTALL)
    if not mt:
        return None
    try:
        return json.loads(mt.group(0))
    except json.JSONDecodeError:
        return None


def _chat(client, model, messages, max_retries: int = 6, base_delay: float = 15.0) -> str:
    import openai
    retryable = (openai.APIError, openai.APIConnectionError, openai.APITimeoutError,
                 openai.RateLimitError, openai.InternalServerError)
    for attempt in range(max_retries):
        try:
            return client.chat.completions.create(
                messages=messages, model=model.id, stream=False).choices[0].message.content
        except retryable:
            if attempt == max_retries - 1:
                raise
            time.sleep(base_delay * 2**attempt)


def iter_live(target: str, n_shot: int, info: str, seed: int = 0,
              model: str = DEFAULT_MODEL, max_steps: int = 6) -> Iterator[dict]:
    """Real Aitta loop; per-step scores come from the precomputed lookup, not torch."""
    try:
        from module.aitta import get_client
    except Exception as e:  # noqa: BLE001
        yield {"kind": "error", "message": f"aitta client import failed: {e}"}
        return

    valid = set(load_menu()["stats"][target])
    floor = lookup_score(target, [], n_shot, "select")
    floor_score = floor["spearman"] if floor else 0.0
    context = {"target": target, "n_shot": n_shot,
               "no_transfer_floor_val_spearman": round(floor_score, 3),
               "candidate_sources": _candidate_view(target, info)}
    if info != "corr_only":
        m = load_menu()["meta"][target]
        context["target_assay"] = {k: m[k] for k in ("stage", "unit", "description")}

    system = _SYSTEM_HEAD + _SYSTEM_INFO[info] + _SYSTEM_TAIL
    try:
        client, model_obj = get_client(model)
    except Exception as e:  # noqa: BLE001  -- missing/invalid AITTA key, etc.
        yield {"kind": "error", "message": f"Aitta unavailable: {e}"}
        return

    messages = [{"role": "system", "content": system},
                {"role": "user", "content": f"Problem:\n{json.dumps(context, indent=2)}\n\nYour move (JSON):"}]
    best = floor_score
    for step in range(max_steps):
        try:
            raw = _chat(client, model_obj, messages)
        except Exception as e:  # noqa: BLE001
            yield {"kind": "error", "message": f"LLM call failed: {e}"}
            return
        obj = _parse(raw)
        messages.append({"role": "assistant", "content": raw})
        if obj is None:
            messages.append({"role": "user", "content": "Invalid. Reply with ONE JSON object only."})
            continue
        if obj.get("action") == "finalize":
            yield {"kind": "finalize", "step": step, "sources": obj.get("sources", []),
                   "rationale": obj.get("rationale", "")}
            return
        if obj.get("action") == "evaluate":
            srcs = [s for s in obj.get("sources", []) if s in valid]
            res = lookup_score(target, srcs, n_shot, "select")
            score = res["spearman"] if res else floor_score
            best = max(best, score)
            yield {"kind": "evaluate", "step": step, "sources": srcs,
                   "reason": obj.get("reason", ""), "score": score}
            left = max_steps - step - 1
            nudge = " This is your LAST move -- you MUST finalize now." if left <= 1 else ""
            messages.append({"role": "user", "content":
                f"Result for {srcs}: val_spearman={score:.3f}. Floor={floor_score:.3f}. "
                f"{left} move(s) left.{nudge} Next move (JSON):"})
    yield {"kind": "finalize", "step": max_steps, "sources": [], "rationale": "auto-finalized (out of moves)."}
