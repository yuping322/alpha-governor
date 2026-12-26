"""Upstream Ward-Cluster Cross-Sectional Residualizer (Alpha-Governor v10 Fix #4 & #8).

Elevates deterministic Ward stock-space clustering from a downstream risk-cap only
into a first-class upstream factor preprocessing operator. Uses single-stage Ward
cluster demeaning (avoiding dual industry+cluster over-neutralization, Fix #8).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .._numerics import is_constant_1d
from .._validation import (
    reject_bool_numeric,
    require_bool,
    require_float,
    require_int,
    require_unique_str_index,
    validate_datetime_index,
)
from .stock_cluster import (
    UNCLUSTERED_LABEL,
    DeterministicStockClusterer,
    StockClusterConfig,
)


@dataclass(frozen=True)
class WardResidualizerConfig:
    """Configuration for upstream Ward-cluster cross-sectional residualization."""

    lookback_days: int = 120
    min_coverage_ratio: float = 0.75
    n_clusters: int = 8
    shrinkage_lambda: float = 0.20
    min_group_size: int = 5
    standardize_within_cluster: bool = False

    def __post_init__(self) -> None:
        require_int(self.lookback_days, "lookback_days", min_value=2)
        require_float(self.min_coverage_ratio, "min_coverage_ratio", min_exclusive=0.0, max_value=1.0)
        require_int(self.n_clusters, "n_clusters", min_value=1)
        require_float(self.shrinkage_lambda, "shrinkage_lambda", min_value=0.0, max_value=1.0)
        require_int(self.min_group_size, "min_group_size", min_value=1)
        require_bool(self.standardize_within_cluster, "standardize_within_cluster")


class WardClusterResidualizer:
    """Deterministic, strict-PIT cross-sectional residualizer over Ward return clusters."""

    def __init__(self, config: WardResidualizerConfig | None = None) -> None:
        self.cfg = config or WardResidualizerConfig()
        self.clusterer = DeterministicStockClusterer(
            StockClusterConfig(
                lookback_days=self.cfg.lookback_days,
                min_coverage_ratio=self.cfg.min_coverage_ratio,
                n_clusters=self.cfg.n_clusters,
                shrinkage_lambda=self.cfg.shrinkage_lambda,
                linkage_method="ward",
            )
        )

    def residualize_cross_section(
        self,
        raw_scores: pd.Series,
        cluster_map: Mapping[str, int | str],
    ) -> pd.Series:
        """Demean (and optionally scale) a single date's cross-section within Ward clusters.

        Stocks in clusters smaller than ``min_group_size`` or unclustered fall back
        to cross-sectional demeaning so coverage is never silently dropped.
        """
        reject_bool_numeric(raw_scores, "raw_scores")
        clean_scores = require_unique_str_index(raw_scores, "raw_scores")
        out = pd.Series(np.nan, index=clean_scores.index, dtype=np.float64)
        numeric = pd.to_numeric(clean_scores, errors="coerce").astype(np.float64)
        valid = numeric[np.isfinite(numeric)]
        if valid.empty:
            out.index = raw_scores.index
            return out

        global_mean = float(valid.mean())
        global_const = is_constant_1d(valid.to_numpy(dtype=np.float64))
        if global_const:
            global_std = 1.0
        else:
            v_arr = valid.to_numpy(dtype=np.float64)
            v_max = float(np.max(np.abs(v_arr)))
            global_std = (
                float(np.std(v_arr / v_max, ddof=1)) * v_max
                if v_max > 1e100
                else float(np.std(v_arr, ddof=1))
            )
        if not np.isfinite(global_std) or global_std <= 0.0:
            global_const = True
            global_std = 1.0

        groups: dict[int | str, list[str]] = {}
        fallback: list[str] = []
        for sym in valid.index:
            cid = cluster_map.get(str(sym))
            if cid is None or pd.isna(cid) or str(cid).strip() in ("", UNCLUSTERED_LABEL):
                fallback.append(str(sym))
            else:
                groups.setdefault(cid, []).append(str(sym))

        for cid, members in groups.items():
            if len(members) < self.cfg.min_group_size:
                fallback.extend(members)
                continue
            vals = valid.loc[members].astype(np.float64)
            mu = float(vals.mean())
            if self.cfg.standardize_within_cluster:
                vals_arr = vals.to_numpy(dtype=np.float64)
                if is_constant_1d(vals_arr):
                    out.loc[members] = 0.0
                else:
                    va = vals.to_numpy(dtype=np.float64)
                    va_max = float(np.max(np.abs(va)))
                    sd = (
                        float(np.std(va / va_max, ddof=1)) * va_max
                        if va_max > 1e100
                        else float(np.std(va, ddof=1))
                    )
                    sd = sd if (np.isfinite(sd) and sd > 0.0) else global_std
                    out.loc[members] = (vals - mu) / sd
            else:
                out.loc[members] = vals - mu

        if fallback:
            vals = valid.loc[fallback].astype(np.float64)
            if self.cfg.standardize_within_cluster:
                if global_const:
                    out.loc[fallback] = 0.0
                else:
                    out.loc[fallback] = (vals - global_mean) / global_std
            else:
                out.loc[fallback] = vals - global_mean

        out.index = raw_scores.index
        return out

    def fit_transform_panel(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        eligible_mask: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Strictly PIT-safe panel residualization on each row date of ``factor_panel``.

        Returns ``(residualized_panel, cluster_labels_panel)``.
        """
        reject_bool_numeric(factor_panel, "factor_panel")
        reject_bool_numeric(returns_panel, "returns_panel")
        validate_datetime_index(factor_panel.index, "factor_panel")
        validate_datetime_index(returns_panel.index, "returns_panel")
        if factor_panel.columns.astype(str).has_duplicates:
            raise ValueError("factor_panel contains duplicate symbol columns")
        if returns_panel.columns.astype(str).has_duplicates:
            raise ValueError("returns_panel contains duplicate symbol columns")
        resid = pd.DataFrame(np.nan, index=factor_panel.index, columns=factor_panel.columns, dtype=np.float64)
        labels = pd.DataFrame(index=factor_panel.index, columns=factor_panel.columns, dtype=object)

        for dt in factor_panel.index:
            row = factor_panel.loc[dt]
            if eligible_mask is not None and dt in eligible_mask.index:
                aligned_mask = eligible_mask.loc[dt].reindex(factor_panel.columns, fill_value=False)
                elig = [
                    str(s)
                    for s, ok in zip(factor_panel.columns, aligned_mask.to_numpy())
                    if not pd.isna(ok) and bool(ok) and s in returns_panel.columns
                ]
            else:
                numeric_row = pd.to_numeric(row, errors="coerce").astype(np.float64)
                finite_idx = numeric_row[np.isfinite(numeric_row)].index
                elig = [str(s) for s in finite_idx if s in returns_panel.columns]

            if len(elig) < max(20, self.cfg.n_clusters * self.cfg.min_group_size):
                labels.loc[dt] = [UNCLUSTERED_LABEL for _ in factor_panel.columns]
                resid.loc[dt] = self.residualize_cross_section(row, {})
                continue

            snap = self.clusterer.fit_asof(returns_panel, dt, eligible_symbols=elig)
            cmap = snap.cluster_map
            labels.loc[dt] = [cmap.get(str(s)) for s in factor_panel.columns]
            resid.loc[dt] = self.residualize_cross_section(row, cmap)

        return resid, labels
