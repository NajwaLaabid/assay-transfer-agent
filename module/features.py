"""SMILES -> feature matrices (ECFP, RDKit descriptors, or combined)."""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, Descriptors


def smiles_to_ecfp(
    smiles: list[str], radius: int = 2, n_bits: int = 2048
) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, valid) where X is (n, n_bits) float32 ECFP and valid is a
    boolean mask of rows whose SMILES parsed. Rows that fail to parse are zeros."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    X = np.zeros((len(smiles), n_bits), dtype=np.float32)
    valid = np.zeros(len(smiles), dtype=bool)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        X[i] = gen.GetFingerprintAsNumPy(mol)
        valid[i] = True
    return X, valid


def smiles_to_rdkit_descriptors(smiles: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, valid) where X is (n, n_descriptors) float32 RDKit 2D molecular
    descriptors and valid is a boolean mask of rows whose SMILES parsed successfully.

    Computes ~200 molecular descriptors including:
    - Physical properties (MW, LogP, TPSA, etc.)
    - Topological indices
    - Fragment counts
    - Partial charges

    Rows that fail to parse or have descriptor calculation errors are zeros.
    """
    # Get list of all descriptor calculation functions
    descriptor_names = [name for name, _ in Descriptors.descList]
    n_descriptors = len(descriptor_names)

    X = np.zeros((len(smiles), n_descriptors), dtype=np.float32)
    valid = np.zeros(len(smiles), dtype=bool)

    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue

        try:
            # Calculate all descriptors for this molecule
            desc_values = []
            for name, func in Descriptors.descList:
                try:
                    val = func(mol)
                    # Handle inf/nan values
                    if np.isnan(val) or np.isinf(val):
                        val = 0.0
                    desc_values.append(val)
                except:
                    desc_values.append(0.0)

            X[i] = np.array(desc_values, dtype=np.float32)
            valid[i] = True
        except:
            # If any error in descriptor calculation, leave as zeros
            continue

    return X, valid


def smiles_to_combined_features(
    smiles: list[str], radius: int = 2, n_bits: int = 2048
) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, valid) where X is ECFP + RDKit descriptors concatenated.

    Returns:
        X: (n, n_bits + n_descriptors) float32 array, ~2248-D
        valid: boolean mask where BOTH ECFP and descriptors succeeded
    """
    X_ecfp, valid_ecfp = smiles_to_ecfp(smiles, radius=radius, n_bits=n_bits)
    X_rdkit, valid_rdkit = smiles_to_rdkit_descriptors(smiles)

    # Concatenate features
    X = np.concatenate([X_ecfp, X_rdkit], axis=1)

    # Valid only where both succeeded
    valid = valid_ecfp & valid_rdkit

    return X, valid
