"""TDC source-selection agent: same JSON-action loop as module/agent.py, but the
candidate view is metadata-rich (each source task's ADMET stage, unit, type, and
official assay description) so the model can reason over biological relatedness
when target<->source label correlation is weak or provenance-driven.

Objective handed to the model is `score` = a uniform higher-is-better metric
(Spearman for regression targets, ROC-AUC for classification targets).
"""

from __future__ import annotations

import json

from module.agent import _chat, _parse
from module.aitta import get_client
from module.transfer_tdc import TDCMLPTransferBench

_SYSTEM_HEAD = """You are a transfer-learning advisor for ADMET property prediction.
A chemist has a SPARSE target assay with only n_shot labeled molecules. Choose
which other (source) assays to multi-task pretrain on, so a model fine-tuned on
the n_shot target labels predicts the target well -- and justify it for a chemist.
"""

# Per-info-condition middle paragraph (the ablation): what signal the agent may use.
_SYSTEM_INFO = {
    "full": """Each candidate source comes with metadata: its ADMET stage, unit, task type, an
assay description, the number of labels, and a predictive correlation to the
target (pred_abs_corr_to_target; may be unreliable, it is estimated from a model).
The sources are SEPARATE assays on DIFFERENT molecule sets, so correlation alone
is a weak guide -- prefer sources whose assay BIOLOGY is mechanistically related
to the target (same ADMET process, same enzyme/tissue, same physicochemical axis).""",
    "meta_only": """Each candidate source comes with metadata: its ADMET stage, unit, task type, an
assay description, and the number of labels. The sources are SEPARATE assays on
DIFFERENT molecule sets. Reason about which sources to borrow from PURELY from the
assay BIOLOGY -- prefer sources mechanistically related to the target (same ADMET
process, same enzyme/tissue, same physicochemical axis).""",
    "corr_only": """Each candidate source comes with its number of labels and a predictive correlation
to the target (pred_abs_corr_to_target, estimated from a model). Pick the sources
most likely to transfer based on this correlation.""",
}

_SYSTEM_TAIL = """
Respond with EXACTLY ONE JSON object per turn, nothing else:
  {"action": "evaluate", "sources": ["clearance_microsome_az", "half_life_obach"], "reason": "why try this"}
  {"action": "finalize", "sources": ["..."], "rationale": "<=120 words, chemist-friendly"}

Use `evaluate` to measure a candidate source set -- it returns `score` (higher is
better) on a held-out test set. Try a few sets, compare against the no-transfer
floor, then `finalize` with a small, well-justified set. Output ONLY the JSON."""

# fields dropped from the candidate view per info condition (mirrors the prompt)
_DROP = {"full": (), "meta_only": ("pred_abs_corr_to_target",),
         "corr_only": ("stage", "unit", "description")}


def select_sources_tdc(
    target: str,
    n_shot: int = 30,
    model_name: str = "meta-llama/Llama-3.3-70B-Instruct",
    max_steps: int = 6,
    seed: int = 0,
    verbose: bool = True,
    bench: TDCMLPTransferBench | None = None,
    info: str = "full",
    cold_start: bool = False,
) -> dict:
    bench = bench or TDCMLPTransferBench()
    system = _SYSTEM_HEAD + _SYSTEM_INFO[info] + _SYSTEM_TAIL
    drop = _DROP[info]
    sidx = bench.support_indices(target, n_shot, seed) if cold_start else None
    stats = bench.candidate_stats(target, sidx)
    stats = {k: {kk: vv for kk, vv in v.items() if kk not in drop} for k, v in stats.items()}
    floor = bench.evaluate_transfer(target, [], n_shot, seed)

    tgt_desc = bench.desc[target]
    context = {
        "target": target,
        "target_metric": bench.metric[target] + " (reported as higher-is-better score)",
        "target_type": "classification" if bench.is_clf[target] else "regression",
        "n_shot": n_shot,
        "no_transfer_floor_score": round(floor["score_hb"], 3),
        "candidate_sources": {
            k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()}
            for k, v in stats.items()
        },
    }
    if info != "corr_only":  # the metadata conditions also see the target's own assay text
        context["target_assay"] = {"stage": tgt_desc["stage"], "unit": tgt_desc["unit"],
                                   "description": tgt_desc["text"]}

    client, model = get_client(model_name)
    _chat(client, model, [{"role": "user", "content": "ping"}], max_retries=8, base_delay=20.0)

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Problem:\n{json.dumps(context, indent=2)}\n\nYour move (JSON):"},
    ]

    trace = []
    best = {"sources": [], "score": floor["score_hb"]}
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
            return {
                "target": target, "n_shot": n_shot,
                "selected": obj.get("sources", []),
                "rationale": obj.get("rationale", ""),
                "floor": floor, "best": best, "trace": trace,
            }
        if obj.get("action") == "evaluate":
            res = bench.evaluate_transfer(target, obj.get("sources", []), n_shot, seed)
            if res["score_hb"] > best["score"]:
                best = {"sources": res["sources"], "score": res["score_hb"]}
            if verbose:
                print(f"  -> score={res['score_hb']:.3f} (floor {floor['score_hb']:.3f})")
            left = max_steps - step - 1
            nudge = " This is your LAST move -- you MUST finalize now." if left <= 1 else ""
            messages.append({
                "role": "user",
                "content": f"Result for {res['sources']}: score={res['score_hb']:.3f}. "
                           f"Floor score={floor['score_hb']:.3f}. {left} move(s) left.{nudge} "
                           f"Next move (JSON):",
            })

    return {
        "target": target, "n_shot": n_shot, "selected": best["sources"],
        "rationale": f"auto-finalized at step budget; best evaluated set "
                     f"(score={best['score']:.3f} vs floor {floor['score_hb']:.3f}).",
        "floor": floor, "best": best, "trace": trace,
    }
