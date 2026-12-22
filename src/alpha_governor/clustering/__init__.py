"""Deterministic stock-space dynamic clustering and cluster-aware neutralization.

Unified upstream clustering & neutralization interface for Alpha-Governor v11.0.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import numpy as np
import pandas as pd

from .residualizer import WardClusterResidualizer, WardResidualizerConfig
from .stock_cluster import (
    META_HIGH_VOL,
    META_LOW_VOL,
    UNCLUSTERED_LABEL,
    DeterministicStockClusterer,
    StockClusterConfig,
    StockClusterSnapshot,
    align_clusters_hungarian,
    blend_industry_and_cluster_neutralization,
    compute_adjusted_rand_index,
    ledoit_wolf_shrinkage_dual,
    residualize_returns_ols,
    neutralize_by_group,
)

NeutralizeMode = Literal["none", "ward_cluster", "industry_cluster_blend"]
VALID_NEUTRALIZE_MODES: tuple[str, ...] = (
    "none",
    "ward_cluster",
    "industry_cluster_blend",
)


def _sanitize_group_map(group_map: Mapping[str, object] | None) -> dict[str, str]:
    """Normalize group labels so None / empty strings route to UNCLUSTERED_LABEL."""
    if not group_map:
        return {}
    out: dict[str, str] = {}
    for sym, label in group_map.items():
        if label is None or (not isinstance(label, str) and bool(pd.isna(label))):
            out[str(sym)] = UNCLUSTERED_LABEL
        else:
            s_lbl = str(label).strip()
            out[str(sym)] = s_lbl if s_lbl else UNCLUSTERED_LABEL
    return out


def apply_neutralization(
    raw_frame: pd.DataFrame,
    neutralize_mode: str,
    cluster_map: Mapping[str, object] | None = None,
    industry_map: Mapping[str, object] | None = None,
    cluster_blend: float = 0.25,
    min_group_size: int = 3,
) -> pd.DataFrame:
    """Apply cross-sectional factor neutralization according to ``neutralize_mode``."""
    if neutralize_mode not in VALID_NEUTRALIZE_MODES:
        raise ValueError(
            f"Unsupported neutralize_mode: {neutralize_mode!r}. "
            f"Expected one of {VALID_NEUTRALIZE_MODES}."
        )
    if min_group_size < 1:
        raise ValueError(f"min_group_size must be >= 1, got {min_group_size}")
    if not (0.0 <= cluster_blend <= 1.0):
        raise ValueError(f"cluster_blend must be in [0, 1], got {cluster_blend}")

    if raw_frame.empty:
        return raw_frame.copy()

    if neutralize_mode == "none":
        return raw_frame.astype(np.float64).copy()

    clean_clusters = _sanitize_group_map(cluster_map)
    if neutralize_mode == "ward_cluster":
        return neutralize_by_group(
            raw_frame,
            group_map=clean_clusters,
            min_group_size=min_group_size,
        )

    clean_industries = _sanitize_group_map(industry_map)
    return blend_industry_and_cluster_neutralization(
        raw_frame,
        industry_map=clean_industries,
        cluster_map=clean_clusters,
        cluster_blend=cluster_blend,
        min_group_size=min_group_size,
    )


__all__ = [
    "META_HIGH_VOL",
    "META_LOW_VOL",
    "UNCLUSTERED_LABEL",
    "VALID_NEUTRALIZE_MODES",
    "DeterministicStockClusterer",
    "NeutralizeMode",
    "StockClusterConfig",
    "StockClusterSnapshot",
    "WardClusterResidualizer",
    "WardResidualizerConfig",
    "apply_neutralization",
    "align_clusters_hungarian",
    "blend_industry_and_cluster_neutralization",
    "compute_adjusted_rand_index",
    "ledoit_wolf_shrinkage_dual",
    "residualize_returns_ols",
    "neutralize_by_group",
]
