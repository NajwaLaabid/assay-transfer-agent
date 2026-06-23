"""Extra source->target transfer stats beyond |Pearson|: mutual information and
compound (Jaccard) overlap, combined into a single unweighted transferability
score. Only meaningful for sources that share the molecule space with the target
(OpenADMET-internal 8-pool); external pool sources have no overlap, so the pool
benches don't use these.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score


def pair_extra_stats(train: pd.DataFrame, source: str, target: str, n_bins: int = 8) -> dict:
    """MI (on quantile-binned co-measured labels) and Jaccard overlap of the
    molecule sets that have each label."""
    s_obs, t_obs = train[source].notna(), train[target].notna()
    union = int((s_obs | t_obs).sum())
    jaccard = float((s_obs & t_obs).sum() / union) if union else 0.0
    both = train[[source, target]].dropna()
    if len(both) > 5:
        sb = pd.qcut(both[source], n_bins, labels=False, duplicates="drop")
        tb = pd.qcut(both[target], n_bins, labels=False, duplicates="drop")
        mi = float(normalized_mutual_info_score(sb, tb))
    else:
        mi = float("nan")
    return {"mi_to_target": mi, "jaccard_with_target": jaccard}


def combined_score(abs_corr: float, mi: float, jaccard: float) -> float:
    """Unweighted sum |rho| + MI + Jaccard (NaNs treated as 0), ~[0, 3]."""
    return float(np.nansum([abs_corr, mi, jaccard]))
