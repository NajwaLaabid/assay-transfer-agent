"""OpenADMET source-selection agent (flat loop) over the pretrain->finetune bench.

Same JSON-action loop as module/agent.py, with the metadata-conditioning ablation of
module/agent_tdc.py ported to OpenADMET: three info conditions select what the model
sees -- corr_only (stats), meta_only (assay biology), full (both). Selection is scored
on the bench's leak-free validation/CV split, never test.
"""

from __future__ import annotations

import json

from module.agent import _chat, _parse
from module.aitta import get_client
from module.openadmet_meta import META

_SYSTEM_HEAD = """You are a transfer-learning advisor for ADMET property prediction.
A chemist has a SPARSE target assay with only n_shot labeled molecules. Choose which
other (source) assays to multi-task pretrain a shared model on, so that fine-tuning on
the n_shot target labels predicts the target well -- and justify it for a chemist.
"""

# system-prompt ablation: does the framing/persona of the head change selection quality?
_SYSTEM_HEADS = {
    "default": _SYSTEM_HEAD,
    "terse": ("Pick which source assays to multi-task pretrain on so that fine-tuning the "
              "n_shot target labels predicts the sparse target assay well.\n"),
    "persona": ("You are a senior medicinal chemist and machine-learning expert specializing "
                "in ADMET optimization. A team has a SPARSE target assay with only n_shot "
                "labeled molecules. Using your deep knowledge of assay biology and transfer "
                "learning, choose which other (source) assays to multi-task pretrain a shared "
                "model on so fine-tuning on the n_shot target labels predicts the target well, "
                "and justify it for a chemist.\n"),
}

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

# stat fields shown per info condition; metadata fields added separately below
_STAT_KEEP = {
    "full": ("coverage", "abs_corr_to_target", "cooccur_with_target"),
    "meta_only": (),
    "corr_only": ("coverage", "abs_corr_to_target", "cooccur_with_target"),
}
_META_FIELDS = {"full": ("stage", "unit", "description"),
                "meta_only": ("stage", "unit", "description"),
                "corr_only": ()}


def _candidate_view(stats: dict, info: str) -> dict:
    keep, mfields = _STAT_KEEP[info], _META_FIELDS[info]
    view = {}
    for ep, st in stats.items():
        d = {k: (round(st[k], 3) if isinstance(st[k], float) else st[k]) for k in keep}
        for mf in mfields:
            d[mf] = META[ep][mf]
        view[ep] = d
    return view


def select_sources_openadmet(
    target: str,
    bench,
    n_shot: int = 25,
    model_name: str = "meta-llama/Llama-3.3-70B-Instruct",
    max_steps: int = 6,
    seed: int = 0,
    info: str = "full",
    verbose: bool = False,
    system_variant: str = "default",
) -> dict:
    system = _SYSTEM_HEADS[system_variant] + _SYSTEM_INFO[info] + _SYSTEM_TAIL
    stats = bench.candidate_stats(target)
    floor = bench.evaluate_transfer(target, [], n_shot, seed)
    context = {
        "target": target,
        "n_shot": n_shot,
        "no_transfer_floor_val_spearman": round(floor["score"], 3),
        "candidate_sources": _candidate_view(stats, info),
    }
    if info != "corr_only":
        context["target_assay"] = {k: META[target][k] for k in ("stage", "unit", "description")}

    client, model = get_client(model_name)
    _chat(client, model, [{"role": "user", "content": "ping"}], max_retries=8, base_delay=20.0)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Problem:\n{json.dumps(context, indent=2)}\n\nYour move (JSON):"},
    ]

    trace, best = [], {"sources": [], "score": floor["score"]}
    for step in range(max_steps):
        raw = _chat(client, model, messages)
        obj = _parse(raw)
        if verbose:
            print(f"\n--- step {step} ---\n{raw.strip()}")
        trace.append({"step": step, "raw": raw, "parsed": obj})
        messages.append({"role": "assistant", "content": raw})
        if obj is None:
            messages.append({"role": "user", "content": "Invalid. Reply with ONE JSON object only."})
            continue
        if obj.get("action") == "finalize":
            return {"target": target, "n_shot": n_shot, "seed": seed, "info": info,
                    "selected": obj.get("sources", []), "rationale": obj.get("rationale", ""),
                    "floor_score": floor["score"], "best": best, "trace": trace}
        if obj.get("action") == "evaluate":
            res = bench.evaluate_transfer(target, obj.get("sources", []), n_shot, seed)
            if res["score"] > best["score"]:
                best = {"sources": res["sources"], "score": res["score"]}
            left = max_steps - step - 1
            nudge = " This is your LAST move -- you MUST finalize now." if left <= 1 else ""
            messages.append({"role": "user", "content":
                f"Result for {res['sources']}: val_spearman={res['score']:.3f}. "
                f"Floor={floor['score']:.3f}. {left} move(s) left.{nudge} Next move (JSON):"})

    return {"target": target, "n_shot": n_shot, "seed": seed, "info": info,
            "selected": best["sources"], "rationale": f"auto-finalized; best val={best['score']:.3f}.",
            "floor_score": floor["score"], "best": best, "trace": trace}


_SYSTEM_TAIL_STRUCT = """
You build the source set ONE assay at a time. Respond with EXACTLY ONE JSON object per turn:
  {"action": "add", "source": "LogD", "reason": "why this should help"}
  {"action": "remove", "source": "KSOL", "reason": "why drop it"}
  {"action": "finalize", "rationale": "<=120 words, chemist-friendly"}

After each add/remove I report the new validation Spearman and its MARGINAL change vs
the previous set. Add a source and watch whether it raises the held-out validation
score; if a source hurts, remove it. Build a small, well-justified set, then finalize.
The set you hold when you finalize is the one used. Output ONLY the JSON."""


def select_sources_structured(
    target: str,
    bench,
    n_shot: int = 25,
    model_name: str = "meta-llama/Llama-3.3-70B-Instruct",
    max_steps: int = 10,
    seed: int = 0,
    info: str = "full",
    verbose: bool = False,
    system_variant: str = "default",
) -> dict:
    """Refined agent: edit the source set one assay at a time (add/remove), with the
    bench reporting the MARGINAL validation gain after each edit -> per-source
    attribution. Same context conditions as the flat loop."""
    system = _SYSTEM_HEADS[system_variant] + _SYSTEM_INFO[info] + _SYSTEM_TAIL_STRUCT
    stats = bench.candidate_stats(target)
    floor = bench.evaluate_transfer(target, [], n_shot, seed)
    context = {
        "target": target,
        "n_shot": n_shot,
        "no_transfer_floor_val_spearman": round(floor["score"], 3),
        "candidate_sources": _candidate_view(stats, info),
    }
    if info != "corr_only":
        context["target_assay"] = {k: META[target][k] for k in ("stage", "unit", "description")}

    client, model = get_client(model_name)
    _chat(client, model, [{"role": "user", "content": "ping"}], max_retries=8, base_delay=20.0)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Problem:\n{json.dumps(context, indent=2)}\n\nYour move (JSON):"},
    ]

    valid = set(stats)
    current, cur_score = [], floor["score"]
    best = {"sources": [], "score": floor["score"]}
    attribution, history, trace = {}, [], []
    obj = None
    for step in range(max_steps):
        raw = _chat(client, model, messages)
        obj = _parse(raw)
        if verbose:
            print(f"\n--- step {step} ---\n{raw.strip()}")
        trace.append({"step": step, "raw": raw, "parsed": obj})
        messages.append({"role": "assistant", "content": raw})
        if obj is None:
            messages.append({"role": "user", "content": "Invalid. Reply with ONE JSON object only."})
            continue
        act = obj.get("action")
        if act == "finalize":
            break
        src = obj.get("source")
        if act == "add" and src in valid and src not in current:
            new = current + [src]
        elif act == "remove" and src in current:
            new = [s for s in current if s != src]
        else:
            messages.append({"role": "user", "content":
                f"Invalid {act} of {src!r}. Current set: {current or 'empty'}. "
                f"Add an unused candidate or remove a member. Next move (JSON):"})
            continue
        res = bench.evaluate_transfer(target, new, n_shot, seed)
        delta = res["score"] - cur_score
        if act == "add":
            attribution[src] = round(delta, 4)
        current, cur_score = new, res["score"]
        if cur_score > best["score"]:
            best = {"sources": list(current), "score": cur_score}
        history.append({"action": act, "source": src, "set": list(current),
                        "val": round(cur_score, 4), "delta": round(delta, 4)})
        left = max_steps - step - 1
        nudge = " This is your LAST move -- finalize now." if left <= 1 else ""
        messages.append({"role": "user", "content":
            f"{act} {src}: val_spearman={cur_score:.3f} (marginal {delta:+.3f}). "
            f"Current set: {current or 'empty'}. Floor={floor['score']:.3f}. "
            f"{left} move(s) left.{nudge} Next move (JSON):"})

    finalized = obj is not None and obj.get("action") == "finalize"
    selected = current if finalized else best["sources"]
    rationale = obj.get("rationale", "") if finalized else f"auto-finalized; best val={best['score']:.3f}."
    return {"target": target, "n_shot": n_shot, "seed": seed, "info": info,
            "selected": selected, "rationale": rationale, "floor_score": floor["score"],
            "best": best, "attribution": attribution, "history": history, "trace": trace}
