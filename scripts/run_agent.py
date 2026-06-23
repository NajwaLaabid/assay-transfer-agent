"""Run the source-selection agent for one target endpoint.

    conda activate orion   # exports AITTA_API_KEY
    python scripts/run_agent.py "MGMB" --n-shot 30
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from module.agent import select_sources


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("target", help="target endpoint, e.g. 'MGMB'")
    p.add_argument("--n-shot", type=int, default=30)
    p.add_argument("--model", default="meta-llama/Llama-3.3-70B-Instruct")
    p.add_argument("--max-steps", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out = select_sources(
        args.target, n_shot=args.n_shot, model_name=args.model,
        max_steps=args.max_steps, seed=args.seed,
    )
    print("\n===== DECISION =====")
    print(f"target:   {out['target']}  (n_shot={out['n_shot']})")
    print(f"floor:    spearman={out['floor']['spearman']:.3f}")
    print(f"selected: {out['selected']}")
    print(f"rationale:\n{out['rationale']}")


if __name__ == "__main__":
    main()
