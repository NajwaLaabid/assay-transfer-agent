"""Compare ECFP, RDKit descriptors, and combined features on baselines.

Runs all three feature types with XGBoost and generates a comparison table
showing performance deltas.

    python scripts/compare_features.py --model xgboost
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

FEATURE_TYPES = ["ecfp", "rdkit", "combined"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["xgboost", "mlp"], default="xgboost")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    dfs = []
    for feat in FEATURE_TYPES:
        out_file = results_dir / f"baseline_{args.model}_{feat}.csv"
        print(f"\n{'='*60}")
        print(f"Running {args.model} with {feat} features...")
        print(f"{'='*60}")

        cmd = [
            sys.executable,
            "scripts/run_baselines.py",
            "--model", args.model,
            "--features", feat,
            "--out", str(out_file),
            "--seed", str(args.seed),
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)
        print(result.stdout)
        if result.returncode != 0:
            print(f"ERROR: {result.stderr}", file=sys.stderr)
            continue

        df = pd.read_csv(out_file)
        dfs.append(df)

    if len(dfs) < 3:
        print("\nERROR: Not all feature types completed successfully")
        return

    # Combine results
    combined = pd.concat(dfs, ignore_index=True)
    combined_file = results_dir / f"feature_comparison_{args.model}.csv"
    combined.to_csv(combined_file, index=False)

    # Compute improvement table
    print(f"\n{'='*60}")
    print("PERFORMANCE COMPARISON")
    print(f"{'='*60}\n")

    # Pivot to get feature types as columns
    pivot = combined.pivot_table(
        index="endpoint",
        columns="features",
        values="spearman",
        aggfunc="mean"
    )

    # Calculate improvements
    if "ecfp" in pivot.columns and "combined" in pivot.columns:
        pivot["Δ combined-ecfp"] = pivot["combined"] - pivot["ecfp"]
        pivot["% improvement"] = (pivot["Δ combined-ecfp"] / pivot["ecfp"].abs()) * 100

    # Sort by improvement
    if "Δ combined-ecfp" in pivot.columns:
        pivot = pivot.sort_values("Δ combined-ecfp", ascending=False)

    print(pivot.to_string(float_format=lambda x: f"{x:.4f}"))

    # Summary statistics
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    if "Δ combined-ecfp" in pivot.columns:
        mean_improvement = pivot["Δ combined-ecfp"].mean()
        median_improvement = pivot["Δ combined-ecfp"].median()
        wins = (pivot["Δ combined-ecfp"] > 0).sum()
        total = len(pivot)

        print(f"Mean Spearman improvement (combined vs ECFP): {mean_improvement:+.4f}")
        print(f"Median Spearman improvement: {median_improvement:+.4f}")
        print(f"Endpoints where combined wins: {wins}/{total}")
        print(f"Win rate: {100*wins/total:.1f}%")

    print(f"\nFull results saved to: {combined_file}")
    print(f"Comparison table saved above")


if __name__ == "__main__":
    main()
