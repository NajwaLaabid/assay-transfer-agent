"""OpenADMET-ExpansionRx loaders for the baselines."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

OPENADMET_DIR = Path(__file__).resolve().parents[1] / "data" / "openadmet"
SMILES_COL = "SMILES"

ENDPOINTS = [
    "LogD",
    "KSOL",
    "HLM CLint",
    "MLM CLint",
    "Caco-2 Permeability Papp A>B",
    "Caco-2 Permeability Efflux",
    "MPPB",
    "MBPB",
    "MGMB",
]

# Strictly-positive, right-skewed assays: model in log10 space so MAE/R^2 are
# meaningful. LogD is already a log; the %-unbound bindings are bounded [0,100].
LOG_ENDPOINTS = {
    "KSOL",
    "HLM CLint",
    "MLM CLint",
    "Caco-2 Permeability Papp A>B",
    "Caco-2 Permeability Efflux",
}


def load_openadmet(split: str) -> pd.DataFrame:
    """split in {'train', 'test', 'raw'}."""
    return pd.read_csv(OPENADMET_DIR / f"expansion_data_{split}.csv")
