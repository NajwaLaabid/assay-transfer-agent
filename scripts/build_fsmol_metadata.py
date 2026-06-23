"""Join FS-Mol tasks to ChEMBL assay metadata.

FS-Mol ships per-task gzipped JSONL with only a ChEMBL `Assay_Id` + `AssayType`
-- no description text. This script builds the metadata the agent reasons over by
joining those assay ids to the ChEMBL SQLite dump:

  data/fsmol/{train,valid,test}/*.jsonl.gz  +  ChEMBL <db>.db
    -> data/fsmol/tasks.csv         (one row per task: split, size, label stats, metadata)
    -> data/fsmol/descriptions.json (assay_id -> {description, target, organism, ...})

Run on LUMI where both the extracted FS-Mol tree and the ChEMBL sqlite live:
  python scripts/build_fsmol_metadata.py \
      --fsmol-root data/fsmol --chembl-db data/chembl/chembl_37.db
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sqlite3
from pathlib import Path

import pandas as pd

SPLITS = ["train", "valid", "test"]


def _read_task(path: Path) -> dict:
    """First-record metadata + label stats for one task file (streamed)."""
    assay_id = assay_type = None
    n = n_active = 0
    with gzip.open(path, "rt") as f:
        for line in f:
            rec = json.loads(line)
            if assay_id is None:
                assay_id = str(rec.get("Assay_ID", rec.get("Assay_Id", "")))
                assay_type = rec.get("AssayType", "")
            n += 1
            try:
                if float(rec.get("Property", 0)) >= 0.5:
                    n_active += 1
            except (TypeError, ValueError):
                pass
    return {"assay_id": assay_id, "fsmol_assay_type": assay_type,
            "n_mols": n, "n_active": n_active}


def scan_tasks(root: Path, split_json: Path | None) -> pd.DataFrame:
    """Process task files. If split_json (fsmol-0.1.json) is given, restrict to the
    benchmark task set per split (e.g. 4938 train), else scan every file present."""
    allowed = json.loads(split_json.read_text()) if split_json else None
    rows = []
    for split in SPLITS:
        d = root / split
        if not d.exists():
            continue
        names = set(allowed[split]) if allowed else None
        for p in sorted(d.glob("*.jsonl.gz")):
            task = p.name[: -len(".jsonl.gz")]
            if names is not None and task not in names:
                continue
            info = _read_task(p)
            info.update(split=split, task=task)
            info["active_ratio"] = round(info["n_active"] / max(info["n_mols"], 1), 3)
            rows.append(info)
    return pd.DataFrame(rows)


def _chembl_ids(assay_ids: list[str]) -> dict[str, str]:
    """Map each raw FS-Mol Assay_Id to a ChEMBL chembl_id string when possible."""
    out = {}
    for a in assay_ids:
        m = re.search(r"CHEMBL\d+", a, re.I)
        out[a] = m.group(0).upper() if m else a
    return out


def fetch_metadata(db: Path, chembl_ids: list[str]) -> pd.DataFrame:
    con = sqlite3.connect(str(db))
    ph = ",".join("?" * len(chembl_ids))
    assays = pd.read_sql(
        f"""SELECT a.chembl_id AS chembl_id, a.assay_id AS _aid, a.description,
                   a.assay_type, a.bao_format, a.assay_organism, a.assay_tissue,
                   a.assay_cell_type, a.confidence_score,
                   td.pref_name AS target, td.organism AS target_organism
            FROM assays a LEFT JOIN target_dictionary td ON a.tid = td.tid
            WHERE a.chembl_id IN ({ph})""",
        con, params=chembl_ids,
    )
    # modal standard_type / units per assay
    if len(assays):
        aids = assays["_aid"].tolist()
        ph2 = ",".join("?" * len(aids))
        acts = pd.read_sql(
            f"""SELECT assay_id AS _aid, standard_type, standard_units, COUNT(*) AS c
                FROM activities WHERE assay_id IN ({ph2})
                GROUP BY assay_id, standard_type, standard_units""",
            con, params=aids,
        )
        top = (acts.sort_values("c").groupby("_aid").tail(1)
               .set_index("_aid")[["standard_type", "standard_units"]])
        assays = assays.join(top, on="_aid")
    con.close()
    return assays.drop(columns=["_aid"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fsmol-root", type=Path, default=Path("data/fsmol/fs-mol"),
                   help="dir containing train/ valid/ test/ of *.jsonl.gz")
    p.add_argument("--chembl-db", type=Path, required=True)
    p.add_argument("--split-json", type=Path, default=None,
                   help="fsmol-0.1.json to restrict to the 4938/40/157 benchmark tasks")
    p.add_argument("--out-dir", type=Path, default=Path("data/fsmol"))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tasks = scan_tasks(args.fsmol_root, args.split_json)
    print(f"scanned {len(tasks)} FS-Mol tasks across {tasks['split'].nunique()} splits")

    id_map = _chembl_ids(tasks["assay_id"].tolist())
    tasks["chembl_id"] = tasks["assay_id"].map(id_map)
    meta = fetch_metadata(args.chembl_db, sorted(set(tasks["chembl_id"])))
    print(f"matched {len(meta)} / {tasks['chembl_id'].nunique()} assay ids in ChEMBL")

    tasks = tasks.merge(meta, on="chembl_id", how="left")
    out_csv = args.out_dir / "tasks.csv"
    tasks.to_csv(out_csv, index=False)

    desc = {
        r.chembl_id: {
            "description": (r.description or ""), "target": (r.target or ""),
            "target_organism": (r.target_organism or ""),
            "assay_organism": (r.assay_organism or ""), "assay_type": (r.assay_type or ""),
            "standard_type": (getattr(r, "standard_type", "") or ""),
            "standard_units": (getattr(r, "standard_units", "") or ""),
            "confidence_score": (None if pd.isna(r.confidence_score) else int(r.confidence_score)),
        }
        for r in tasks.dropna(subset=["chembl_id"]).drop_duplicates("chembl_id").itertuples()
    }
    (args.out_dir / "descriptions.json").write_text(json.dumps(desc, indent=0))
    miss = tasks["description"].isna().sum()
    print(f"wrote {out_csv} and descriptions.json ({len(desc)} assays); "
          f"{miss} tasks with no ChEMBL description")


if __name__ == "__main__":
    main()
