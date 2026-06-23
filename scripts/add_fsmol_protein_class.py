"""Attach ChEMBL protein-family classification to FS-Mol tasks (for family-based
source retrieval, #2). Each task's target maps to a path Enzyme > Cytochrome P450
> ... ; we store levels l1/l2/l3. Family-level (l2/l3) is the transfer signal:
FS-Mol test targets are protein-disjoint from train at the leaf, but share l2/l3
families with train tasks.

  python scripts/add_fsmol_protein_class.py --chembl-db .../chembl_37.db
  -> updates data/fsmol/tasks.csv (adds l1,l2,l3) and writes families.json
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import pandas as pd

FSMOL_DIR = Path(__file__).resolve().parents[1] / "data" / "fsmol"


def _path_cache(con) -> dict[int, list[str]]:
    rows = con.execute("SELECT protein_class_id, parent_id, pref_name FROM protein_classification").fetchall()
    parent = {pid: par for pid, par, _ in rows}
    name = {pid: nm for pid, _, nm in rows}
    cache = {}
    for pid in parent:
        path, p = [], pid
        while p:
            path.append(name.get(p, "")); p = parent.get(p)
        cache[pid] = path[::-1]  # root -> leaf
    return cache


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chembl-db", type=Path, required=True)
    args = ap.parse_args()

    tasks = pd.read_csv(FSMOL_DIR / "tasks.csv")
    con = sqlite3.connect(str(args.chembl_db))
    paths = _path_cache(con)

    ids = tasks["chembl_id"].dropna().tolist()
    ph = ",".join("?" * len(ids))
    rows = con.execute(
        f"""SELECT a.chembl_id, cc.protein_class_id, pc.class_level
            FROM assays a JOIN target_components tc ON a.tid=tc.tid
            JOIN component_class cc ON tc.component_id=cc.component_id
            JOIN protein_classification pc ON cc.protein_class_id=pc.protein_class_id
            WHERE a.chembl_id IN ({ph})""",
        ids,
    ).fetchall()
    con.close()

    # most specific class per assay (max class_level)
    best: dict[str, tuple[int, int]] = {}
    for chid, cid, lvl in rows:
        if chid not in best or lvl > best[chid][1]:
            best[chid] = (cid, lvl)

    fam = {}
    for chid, (cid, _) in best.items():
        p = paths.get(cid, [])
        fam[chid] = {"l1": p[0] if len(p) > 0 else "",
                     "l2": p[1] if len(p) > 1 else "",
                     "l3": p[2] if len(p) > 2 else "",
                     "leaf": p[-1] if p else ""}

    for lvl in ("l1", "l2", "l3"):
        tasks[lvl] = tasks["chembl_id"].map(lambda c: fam.get(c, {}).get(lvl, ""))
    tasks.to_csv(FSMOL_DIR / "tasks.csv", index=False)
    (FSMOL_DIR / "families.json").write_text(json.dumps(fam, indent=0))
    n = (tasks["l2"] != "").sum()
    print(f"classified {n}/{len(tasks)} tasks")
    print("top L2 families (train):")
    print(tasks[tasks.split == "train"].l2.value_counts().head(12).to_string())
    print("\ntest-target L2 families covered by >=3 train tasks:")
    tr = tasks[tasks.split == "train"].l2.value_counts()
    te = tasks[tasks.split == "test"]
    ok = te[te.l2.map(lambda f: tr.get(f, 0) >= 3)]
    print(f"  {len(ok)}/{len(te)} test targets have a usable same-L2 train pool")


if __name__ == "__main__":
    main()
