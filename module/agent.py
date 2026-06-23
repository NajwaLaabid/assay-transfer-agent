"""LLM agent that selects which source assays to transfer from, with a
chemist-facing rationale.

Model-agnostic JSON-action loop over the Aitta chat endpoint (no native
tool-calling). Each turn the model emits one JSON object: either an `evaluate`
call (which we run against TransferBench and feed back) or a `finalize` with the
chosen sources + rationale.
"""

from __future__ import annotations

import json
import re
import time

import openai

from module.aitta import get_client
from module.transfer import TransferBench

# transient Aitta failures: cold-start 504s, gateway timeouts, dropped connections
_RETRYABLE = (
    openai.InternalServerError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.RateLimitError,
)


def _chat(client, model, messages, max_retries: int = 6, base_delay: float = 15.0) -> str:
    """One chat completion with exponential backoff on transient errors. The Aitta
    worker cold-starts on the first call and can 504 for a minute or two."""
    for attempt in range(max_retries):
        try:
            return client.chat.completions.create(
                messages=messages, model=model.id, stream=False
            ).choices[0].message.content
        except _RETRYABLE as e:
            if attempt == max_retries - 1:
                raise
            delay = base_delay * 2**attempt
            print(f"  [retry {attempt + 1}/{max_retries}] {type(e).__name__}; sleeping {delay:.0f}s", flush=True)
            time.sleep(delay)

SYSTEM = """You are a transfer-learning advisor for ADMET property prediction.
A chemist has a SPARSE target assay with only n_shot labeled molecules. Choose
which other (source) assays to borrow predictive signal from, so a model trained
on the n_shot target labels predicts the target well -- and justify it for a chemist.

Respond with EXACTLY ONE JSON object per turn, nothing else:
  {"action": "evaluate", "sources": ["KSOL", "HLM CLint"], "reason": "why try this"}
  {"action": "finalize", "sources": ["..."], "rationale": "<=120 words, chemist-friendly"}

Use `evaluate` to measure a candidate source set -- it returns Spearman (higher is
better) and MAE on a held-out test set. Try a few sets (use the stats: high
|corr_to_target| and high cooccur are promising), compare against the no-transfer
floor, then `finalize` with a small, well-justified set. Output ONLY the JSON."""


def _parse(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def select_sources(
    target: str,
    n_shot: int = 30,
    model_name: str = "meta-llama/Llama-3.3-70B-Instruct",
    max_steps: int = 5,
    seed: int = 0,
    verbose: bool = True,
    bench: TransferBench | None = None,
) -> dict:
    bench = bench or TransferBench()
    stats = bench.candidate_stats(target)
    floor = bench.evaluate_transfer(target, [], n_shot, seed)

    context = {
        "target": target,
        "n_shot": n_shot,
        "no_transfer_floor_spearman": round(floor["spearman"], 3),
        "candidate_sources": {
            k: {kk: (round(vv, 3) if isinstance(vv, (int, float)) else vv) for kk, vv in v.items()}
            for k, v in stats.items()
        },
    }

    client, model = get_client(model_name)

    # warm the cold-start-prone worker before the real loop (patient backoff)
    _chat(client, model, [{"role": "user", "content": "ping"}], max_retries=8, base_delay=20.0)

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Problem:\n{json.dumps(context, indent=2)}\n\nYour move (JSON):"},
    ]

    trace = []
    best = {"sources": [], "spearman": floor["spearman"]}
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
            if res["spearman"] > best["spearman"]:
                best = {"sources": res["sources"], "spearman": res["spearman"]}
            if verbose:
                print(f"  -> spearman={res['spearman']:.3f} mae={res['mae']:.3f} (floor {floor['spearman']:.3f})")
            left = max_steps - step - 1
            nudge = " This is your LAST move -- you MUST finalize now." if left <= 1 else ""
            messages.append({
                "role": "user",
                "content": f"Result for {res['sources']}: spearman={res['spearman']:.3f}, "
                           f"mae={res['mae']:.3f}. Floor spearman={floor['spearman']:.3f}. "
                           f"{left} move(s) left.{nudge} Next move (JSON):",
            })

    return {
        "target": target, "n_shot": n_shot, "selected": best["sources"],
        "rationale": f"auto-finalized at step budget; best evaluated set "
                     f"(spearman={best['spearman']:.3f} vs floor {floor['spearman']:.3f}).",
        "floor": floor, "best": best, "trace": trace,
    }
