"""Download the TDC ADMET Group (22 benchmarks) under data/tdc/ and dump a summary.

ADMET Group ships canonical scaffold splits (train_val + test) per task, plus a
machine-readable name/description/unit for each task -- the metadata the agent is
meant to reason over. We persist each task's full table (train/valid/test) and a
tasks.csv index with size + type + label stats.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from tdc.benchmark_group import admet_group
from tdc.metadata import admet_metrics

ROOT = Path(__file__).resolve().parents[1]
TDC_DIR = ROOT / "data" / "tdc"


def main() -> None:
    TDC_DIR.mkdir(parents=True, exist_ok=True)
    group = admet_group(path=str(TDC_DIR / "_raw"))

    rows = []
    for name in group.dataset_names:
        bench = group.get(name)
        train_val, test = bench["train_val"], bench["test"]
        train, valid = group.get_train_valid_split(benchmark=name, split_type="default", seed=1)

        out = TDC_DIR / name
        out.mkdir(exist_ok=True)
        train.to_csv(out / "train.csv", index=False)
        valid.to_csv(out / "valid.csv", index=False)
        test.to_csv(out / "test.csv", index=False)

        y = pd.concat([train_val["Y"], test["Y"]])
        n_unique = y.nunique()
        task_type = "classification" if n_unique <= 2 else "regression"
        rows.append(
            {
                "task": name,
                "metric": admet_metrics.get(name, ""),
                "type": task_type,
                "n_total": len(train_val) + len(test),
                "n_train": len(train),
                "n_valid": len(valid),
                "n_test": len(test),
                "y_min": round(float(y.min()), 4),
                "y_max": round(float(y.max()), 4),
                "y_mean": round(float(y.mean()), 4),
                "pos_frac": round(float(y.mean()), 4) if task_type == "classification" else "",
            }
        )

    index = pd.DataFrame(rows).sort_values("task").reset_index(drop=True)
    index.to_csv(TDC_DIR / "tasks.csv", index=False)
    print(index.to_string(index=False))
    print(f"\n{len(index)} tasks written under {TDC_DIR}")


if __name__ == "__main__":
    main()
