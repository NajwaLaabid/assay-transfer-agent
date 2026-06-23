"""Agent row of the TDC few-shot grid, apples-to-apples with run_tdc_grid.py.

Run the agent ONCE per (target, n_shot) (decide-seed) to get its source
selection, then evaluate that selection across the SAME seeds as the non-agent
grid via the no-LLM evaluate_transfer.

    python scripts/run_tdc_agent_grid.py      # -> results/agent_mlp_tdc.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module.agent_tdc import select_sources_tdc
from module.transfer_tdc import TDCMLPTransferBench


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--targets", nargs="+", default=None, help="default: all 22")
    p.add_argument("--n-shots", nargs="+", type=int, default=[10, 25, 50])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--model", default="meta-llama/Llama-3.3-70B-Instruct")
    p.add_argument("--max-steps", type=int, default=6)
    p.add_argument("--decide-seed", type=int, default=0)
    p.add_argument("--pretrain-epochs", type=int, default=200)
    p.add_argument("--ft-epochs", type=int, default=150)
    p.add_argument("--info", choices=["full", "meta_only", "corr_only"], default="full",
                   help="ablation: what the agent sees in the candidate view")
    p.add_argument("--cold-start", action="store_true",
                   help="proxy-corr in the candidate view uses only the n_shot support labels")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--rationales-out", type=Path, default=None)
    args = p.parse_args()

    tag = ("" if args.info == "full" else f"_{args.info}") + ("_coldstart" if args.cold_start else "")
    args.out = args.out or Path(f"results/agent_mlp_tdc{tag}.csv")
    args.rationales_out = args.rationales_out or Path(f"results/agent_mlp_tdc{tag}_rationales.jsonl")

    bench = TDCMLPTransferBench(pretrain_epochs=args.pretrain_epochs, ft_epochs=args.ft_epochs)
    targets = args.targets or bench.all_sources
    rows, rationales = [], []
    for target in targets:
        for n in args.n_shots:
            out = select_sources_tdc(
                target, n_shot=n, model_name=args.model,
                max_steps=args.max_steps, seed=args.decide_seed,
                bench=bench, verbose=False, info=args.info, cold_start=args.cold_start,
            )
            selected = out["selected"]
            print(f"[{target} n={n}] agent selected: {selected}", flush=True)
            rationales.append({"target": target, "n_shot": n, "selected": selected,
                               "rationale": out["rationale"]})
            for seed in args.seeds:
                res = bench.evaluate_transfer(target, selected, n, seed)
                rows.append({
                    "target": target, "type": res["type"], "n_shot": res["n_shot"],
                    "method": "agent", "seed": seed, "k": len(res["sources"]),
                    "metric": res["metric"], "score": res["score"], "score_hb": res["score_hb"],
                    "spearman": res["spearman"], "mae": res["mae"],
                    "roc_auc": res["roc_auc"], "pr_auc": res["pr_auc"],
                    "sources": "|".join(res["sources"]),
                })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    with open(args.rationales_out, "w") as f:
        for r in rationales:
            f.write(json.dumps(r) + "\n")
    print(f"\nwrote {args.out} and {args.rationales_out}")


if __name__ == "__main__":
    main()
