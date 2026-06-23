"""OpenADMET agent runs (flat loop) under the pretrain->finetune bench, for the
metadata-conditioning ablation (corr_only / meta_only / full). Reuses the trunk
checkpoints cached by scripts/run_oracle_pf.py (share --ckpt-dir), so each agent
`evaluate` is a cheap probe. Emits predictions in the SAME parquet schema so the
agent rows plug into tomorrow's evaluation alongside the oracle/baseline grid.

Outputs under --out-dir (default results/agent_pf/):
  predictions/<target>.parquet   method=agent_<info>, same columns as oracle_pf
  selections.jsonl   one row per (target,n_shot,seed,info): selected set + rationale + trace
  summary.csv        per-config test/select metrics for the agent's finalized set

    python scripts/run_openadmet_agent.py --info full corr_only meta_only \
        --ckpt-dir /path/shared/with/oracle
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module.agent_openadmet import select_sources_openadmet, select_sources_structured
from module.bench_pf import PretrainFinetuneBench
from module.data import ENDPOINTS

PRED_COLS = ["method", "source_set_id", "target", "n_shot", "seed", "split",
             "mol_idx", "y_true", "y_pred"]
SPARSE = ["MGMB", "MBPB", "MPPB"]


def add_rows(cols, method, set_id, res):
    for split in ("select", "test"):
        d = res.get(split)
        if not d:
            continue
        n = len(d["idx"])
        cols["method"].append(np.full(n, method))
        cols["source_set_id"].append(np.full(n, set_id))
        cols["target"].append(np.full(n, res["target"]))
        cols["n_shot"].append(np.full(n, res["n_shot"]))
        cols["seed"].append(np.full(n, res["seed"]))
        cols["split"].append(np.full(n, split))
        cols["mol_idx"].append(np.asarray(d["idx"], dtype=np.int64))
        cols["y_true"].append(np.asarray(d["y_true"], dtype=np.float64))
        cols["y_pred"].append(np.asarray(d["y_pred"], dtype=np.float64))


def run(args):
    out = Path(args.out_dir)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    common = dict(features=args.features, select_split=args.select_split,
                  pretrain_epochs=args.pretrain_epochs, seed=args.seed,
                  ckpt_dir=args.ckpt_dir, feat_cache_dir=args.feat_cache_dir)
    if args.pool:
        from module.bench_pf_pool import EXTERNAL_SOURCES, PooledPretrainFinetuneBench
        bench = PooledPretrainFinetuneBench(
            external_sources=list(EXTERNAL_SOURCES), external_stat=args.external_stat, **common)
    else:
        bench = PretrainFinetuneBench(**common)
    targets = args.targets or ENDPOINTS
    select_fn = select_sources_structured if args.loop == "structured" else select_sources_openadmet
    base_tag = "refined" if args.loop == "structured" else "agent"
    tag = f"pool_{args.external_stat}_{base_tag}" if args.pool else base_tag
    if args.system_variant != "default":
        tag = f"{tag}_sys-{args.system_variant}"
    sel_f = open(out / "selections.jsonl", "a")
    summary = []

    for target in targets:
        cols = {c: [] for c in PRED_COLS}
        for info in args.info:
            for n in args.n_shots:
                for sd in args.seeds:
                    g = select_fn(
                        target, bench, n_shot=n, model_name=args.model,
                        max_steps=args.max_steps, seed=sd, info=info, verbose=args.verbose,
                        system_variant=args.system_variant)
                    g["loop"] = args.loop
                    sel = g["selected"]
                    sid = bench._set_hash(sorted([s for s in sel if s in ENDPOINTS])) if sel else "__random__"
                    res = bench.evaluate_transfer(target, sel, n, sd)
                    add_rows(cols, f"{tag}_{info}", sid, res)
                    g["selected_set_id"] = sid
                    g["test_spearman"] = res["test"]["spearman"]
                    g["select_spearman"] = res["select"]["spearman"]
                    # drop heavy raw transcripts to keep jsonl light; keep parsed moves
                    g_light = {**g, "trace": [{"step": t["step"], "parsed": t["parsed"]} for t in g["trace"]]}
                    sel_f.write(json.dumps(g_light) + "\n")
                    sel_f.flush()
                    summary.append({
                        "method": f"{tag}_{info}", "target": target, "n_shot": n, "seed": sd,
                        "info": info, "source_set_id": sid, "n_selected": len(sel),
                        "selected": "|".join(sel), "test_spearman": res["test"]["spearman"],
                        "test_mae": res["test"]["mae"], "select_spearman": res["select"]["spearman"],
                        "floor_score": g["floor_score"], "rationale": g["rationale"],
                    })
                    print(f"[{target} {info} n={n} s={sd}] -> {sel} "
                          f"test_rho={res['test']['spearman']:.3f}", flush=True)
        df = pd.DataFrame({c: np.concatenate(v) if v else [] for c, v in cols.items()})
        df.to_parquet(out / "predictions" / f"{target.replace('/', '_')}.parquet", index=False)

    sel_f.close()
    # append to summary if it exists (multiple info runs)
    sp = out / "summary.csv"
    new = pd.DataFrame(summary)
    if sp.exists():
        new = pd.concat([pd.read_csv(sp), new], ignore_index=True)
    new.to_csv(sp, index=False)
    print(f"done -> {out}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results/agent_pf")
    p.add_argument("--info", nargs="*", default=["full", "corr_only", "meta_only"])
    p.add_argument("--targets", nargs="*", default=None)
    p.add_argument("--n-shots", nargs="*", type=int, default=[5, 10, 25, 50])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--model", default="meta-llama/Llama-3.3-70B-Instruct")
    p.add_argument("--max-steps", type=int, default=6)
    p.add_argument("--loop", default="flat", choices=["flat", "structured"])
    p.add_argument("--system-variant", default="default", choices=["default", "terse", "persona"])
    p.add_argument("--pool", action="store_true", help="expanded ASAP/Biogen source pool")
    p.add_argument("--external-stat", default="predictive", choices=["predictive", "coldstart"])
    p.add_argument("--features", default="combined")
    p.add_argument("--select-split", default="val", choices=["val", "cv"])
    p.add_argument("--pretrain-epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0, help="bench/pretrain seed")
    p.add_argument("--ckpt-dir", default=None, help="share with run_oracle_pf for reuse")
    p.add_argument("--feat-cache-dir", default=None)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.targets = args.targets or ["MBPB"]
        args.info = ["full", "corr_only"]
        args.n_shots = [10]
        args.seeds = [0]
        args.out_dir = "results/_smoke_agent_pf"
    run(args)


if __name__ == "__main__":
    main()
