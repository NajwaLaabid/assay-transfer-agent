"""Autoresearch capstone (PoC): one agent drives the WHOLE transfer-learning pipeline for
a target endpoint, via a ReAct JSON-action loop over two action classes:

  R1 structured tools (bounded, over our tested bench, fully logged):
    inspect_data            -- target coverage, value stats, candidate sources + metadata, floor
    source_stats            -- |corr|/cooccur table to the target
    evaluate {sources, acquire, n_shot, seed}  -- VALIDATION metrics for a config (never test)
    finalize {report, best_config}             -- end; the runner then scores best_config on TEST once
  R2 run_python {code}      -- exec in a PERSISTENT namespace (train data + featurizer +
                               research_eval helper + np/pd/torch/sklearn/rdkit). The agent can
                               invent a descriptor / model / stat. TEST IS NOT in the namespace.

Honesty discipline: the agent only ever sees the VALIDATION signal; the held-out test set is
revealed once, by the runner, on the finalized config. The run_python sandbox is pragmatic,
NOT secure (in-process exec + stdout capture + wallclock timeout; LUMI compute is offline).
PoC, not a benchmark: non-reproducible (LLM), gains not attributable to one axis.
"""

from __future__ import annotations

import contextlib
import io
import json
import signal
import traceback

import numpy as np

from module.agent import _chat, _parse
from module.aitta import get_client
from module.data import ENDPOINTS
from module.openadmet_meta import META

_SYSTEM = """You are an autonomous ML researcher studying TRANSFER LEARNING for ADMET property
prediction. A chemist has a SPARSE target assay with few labeled molecules. Your job: CHARACTERIZE
its transferability and build the best few-shot predictor you can -- which source assays help,
which molecules are worth labeling, and why -- then report it for a chemist.

You work in a ReAct loop. Each turn output EXACTLY ONE JSON object, nothing else:
  {"thought": "...", "tool": "inspect_data"}
  {"thought": "...", "tool": "source_stats"}
  {"thought": "...", "tool": "evaluate", "args": {"sources": ["LogD","KSOL"], "acquire": "farthest_first", "n_shot": 25, "seed": 0}}
  {"thought": "...", "tool": "run_python", "code": "print(train['LogD'].corr(train[target]))"}
  {"thought": "...", "tool": "finalize", "report": "<chemist-facing characterization, <=200 words>", "best_config": {"sources": ["..."], "acquire": "farthest_first", "n_shot": 25}}

Tools:
- inspect_data / source_stats: orient yourself (free, no labels leaked).
- evaluate: returns VALIDATION Spearman/MAE for a config (acquire in {random, farthest_first, kmedoids,
  voptimal}). This is your only experimental signal -- the test set is hidden until you finalize.
- run_python: a persistent Python REPL. Available: `train` (DataFrame of train SMILES+labels),
  `target`, `ENDPOINTS`, `featurize(smiles_list)->array`, `research_eval(sources, n_shot, seed=0,
  acquire='random')->dict(val metrics)`, and np/pd/torch/sklearn/rdkit. Use it to test your own
  hypotheses (new descriptors, models, stats). TEST data is NOT available -- do not fabricate it.
- finalize: when you've characterized the target, give your report + the single best_config you found.

Form hypotheses, test them, compare against the no-transfer floor, and converge. Output ONLY the JSON."""


class _Timeout(Exception):
    pass


def _alarm(_s, _f):
    raise _Timeout()


class ResearchSession:
    """Holds the bench (test hidden from the agent), the persistent run_python namespace,
    and the structured tools. The runner owns the one-shot test eval at finalize."""

    def __init__(self, target, bench, n_shot_default=25, seed=0, exec_timeout=120):
        self.target = target
        self.bench = bench
        self.seed = seed
        self.exec_timeout = exec_timeout
        self.trace = []
        self._floor = bench.evaluate_transfer(target, [], n_shot_default, seed)["select"]["spearman"]
        self.ns = self._build_namespace()

    # ---- R1 structured tools (val only) ----
    def _research_eval(self, sources, n_shot, seed=0, acquire="random"):
        from module.acquire import acquire as _acq
        srcs = [s for s in (sources or []) if s in ENDPOINTS]
        if acquire == "random":
            support_idx = None
        else:
            pool, rep = self.bench.pool_representation(self.target, srcs, "trunk")
            support_idx = pool[_acq(rep, n_shot, acquire, seed)]
        res = self.bench.evaluate_transfer(self.target, srcs, n_shot, seed, support_idx=support_idx)
        return {"val_spearman": round(res["select"]["spearman"], 4),
                "val_mae": round(res["select"]["mae"], 4), "n_sources": len(srcs)}

    def inspect_data(self):
        y = self.bench.train[self.target].dropna().astype(float)
        cands = [e for e in ENDPOINTS if e != self.target]
        return {"target": self.target, "n_train_labeled": int(len(y)),
                "value_min": round(float(y.min()), 3), "value_max": round(float(y.max()), 3),
                "value_median": round(float(y.median()), 3),
                "no_transfer_floor_val_spearman": round(self._floor, 3),
                "candidate_sources": {e: {k: META[e][k] for k in ("stage", "unit")} for e in cands},
                "acquire_methods": ["random", "farthest_first", "kmedoids", "voptimal"]}

    def source_stats(self):
        st = self.bench.candidate_stats(self.target)
        return {e: {"abs_corr_to_target": round(st[e].get("abs_corr_to_target", float("nan")), 3),
                    "cooccur": st[e].get("cooccur_with_target", 0)} for e in st}

    def evaluate(self, args):
        return self._research_eval(args.get("sources", []), int(args.get("n_shot", 25)),
                                   int(args.get("seed", 0)), args.get("acquire", "random"))

    # ---- R2 sandbox ----
    def _build_namespace(self):
        import pandas as pd
        import sklearn
        import torch
        from rdkit import Chem
        from module.features import smiles_to_combined_features

        def featurize(smiles):
            X, valid = smiles_to_combined_features(list(smiles))
            return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        return {"np": np, "pd": pd, "torch": torch, "sklearn": sklearn, "Chem": Chem,
                "train": self.bench.train.copy(), "target": self.target, "ENDPOINTS": ENDPOINTS,
                "featurize": featurize, "research_eval": self._research_eval}

    def run_python(self, code):
        buf = io.StringIO()
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(self.exec_timeout)
        try:
            with contextlib.redirect_stdout(buf):
                exec(code, self.ns)  # noqa: S102 -- PoC sandbox (offline, own node, timeout)
            out = buf.getvalue()
        except _Timeout:
            out = buf.getvalue() + f"\n[timed out after {self.exec_timeout}s]"
        except Exception:
            out = buf.getvalue() + "\n[error]\n" + traceback.format_exc().splitlines()[-1]
        finally:
            signal.alarm(0)
        return out[-4000:] if len(out) > 4000 else out


def run_autoresearch(target, bench, model_name="meta-llama/Llama-3.3-70B-Instruct",
                     max_steps=20, seed=0, verbose=False):
    sess = ResearchSession(target, bench, seed=seed)
    client, model = get_client(model_name)
    _chat(client, model, [{"role": "user", "content": "ping"}], max_retries=8, base_delay=20.0)
    messages = [{"role": "system", "content": _SYSTEM},
                {"role": "user", "content": f"Target: {target}. Begin. Your move (JSON):"}]
    final = None
    for step in range(max_steps):
        raw = _chat(client, model, messages)
        obj = _parse(raw)
        if verbose:
            print(f"\n--- step {step} ---\n{raw.strip()[:600]}")
        sess.trace.append({"step": step, "raw": raw, "parsed": obj})
        messages.append({"role": "assistant", "content": raw})
        if obj is None:
            messages.append({"role": "user", "content": "Invalid. Reply with ONE JSON object only."})
            continue
        tool = obj.get("tool")
        if tool == "finalize":
            final = {"report": obj.get("report", ""), "best_config": obj.get("best_config", {})}
            break
        try:
            if tool == "inspect_data":
                obs = sess.inspect_data()
            elif tool == "source_stats":
                obs = sess.source_stats()
            elif tool == "evaluate":
                obs = sess.evaluate(obj.get("args", {}))
            elif tool == "run_python":
                obs = sess.run_python(obj.get("code", ""))
            else:
                obs = f"unknown tool {tool!r}; valid: inspect_data, source_stats, evaluate, run_python, finalize"
        except Exception:  # tool dispatch must never kill the loop
            obs = "[tool error] " + traceback.format_exc().splitlines()[-1]
        left = max_steps - step - 1
        nudge = " You MUST finalize now." if left <= 1 else ""
        obs_s = obs if isinstance(obs, str) else json.dumps(obs)
        messages.append({"role": "user", "content":
                         f"Observation:\n{obs_s[:4000]}\n\n{left} step(s) left.{nudge} Your move (JSON):"})

    return {"target": target, "seed": seed, "final": final, "trace": sess.trace,
            "floor_val": sess._floor}
