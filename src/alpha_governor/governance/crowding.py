"""Strict-PIT factor crowding diagnostics and continuous weight discounting.

Computes cross-sectional crowding proxies for each factor using only standard
daily market fields (turnover, valuation) plus dynamic stock-cluster HHI, then
converts trailing history into strictly causal crowding percentiles.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .._validation import (
    reject_bool_numeric,
    require_float,
    require_int,
    require_unique_str_index,
)
from .weights import apply_crowding_discount


@dataclass(frozen=True)
class CrowdingConfig:
    """Configuration for PIT factor crowding measurement and smooth discounting."""

    top_pct: float = 0.20
    history_window: int = 252
    min_history: int = 20
    discount_start_pct: float = 0.80
    max_discount: float = 0.35
    turnover_weight: float = 0.40
    valuation_weight: float = 0.30
    cluster_hhi_weight: float = 0.30

    def __post_init__(self) -> None:
        require_float(self.top_pct, "top_pct", min_exclusive=0.0, max_value=1.0)
        require_int(self.history_window, "history_window", min_value=2)
        require_int(self.min_history, "min_history", min_value=1)
        if self.min_history > self.history_window:
            raise ValueError(
                f"min_history ({self.min_history}) must be <= history_window ({self.history_window})"
            )
        require_float(self.discount_start_pct, "discount_start_pct", min_value=0.0, max_exclusive=1.0)
        require_float(self.max_discount, "max_discount", min_value=0.0, max_exclusive=1.0)
        require_float(self.turnover_weight, "turnover_weight", min_value=0.0)
        require_float(self.valuation_weight, "valuation_weight", min_value=0.0)
        require_float(self.cluster_hhi_weight, "cluster_hhi_weight", min_value=0.0)


def _normalized_hhi(labels: list[str]) -> float:
    """Return normalized Herfindahl-Hirschman Index in [0, 1]."""
    n = len(labels)
    if n <= 1:
        return 1.0
    counts: dict[str, int] = {}
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    k = len(counts)
    if k <= 1:
        return 1.0
    shares = np.array(list(counts.values()), dtype=np.float64) / float(n)
    hhi = float(np.sum(shares ** 2))
    return float(np.clip(hhi, 0.0, 1.0))


def compute_cross_sectional_crowding_raw(
    factor_frame: pd.DataFrame,
    turnover_series: pd.Series | None = None,
    valuation_series: pd.Series | None = None,
    cluster_map: Mapping[str, str] | None = None,
    cfg: CrowdingConfig | None = None,
) -> pd.Series:
    """Compute single-date raw crowding score per factor (higher = more crowded).

    Components (gracefully re-weighted when any optional series is unavailable):
    1. Relative turnover ratio: log(median_top / median_universe)
    2. Relative valuation ratio: log(median_top / median_universe) on positive values
    3. Dynamic cluster concentration (HHI) of top-ranked picks
    """
    c = cfg or CrowdingConfig()
    reject_bool_numeric(factor_frame, "factor_frame")
    if turnover_series is not None:
        reject_bool_numeric(turnover_series, "turnover_series")
    if valuation_series is not None:
        reject_bool_numeric(valuation_series, "valuation_series")
    if factor_frame.columns.astype(str).has_duplicates:
        raise ValueError("factor_frame contains duplicate factor columns")
    cols = list(factor_frame.columns)
    if factor_frame.empty or not cols:
        return pd.Series(dtype=np.float64)

    syms = factor_frame.index.astype(str)
    if syms.has_duplicates:
        raise ValueError("factor_frame contains duplicate symbol labels")
    to_s = (
        require_unique_str_index(turnover_series, "turnover_series")
        .reindex(syms)
        .astype(np.float64)
        .replace([np.inf, -np.inf], np.nan)
        if turnover_series is not None
        else None
    )
    val_s = (
        require_unique_str_index(valuation_series, "valuation_series")
        .reindex(syms)
        .astype(np.float64)
        .replace([np.inf, -np.inf], np.nan)
        if valuation_series is not None
        else None
    )

    univ_to_med = (
        float(np.nanmedian(to_s[to_s > 0]))
        if (to_s is not None and (to_s > 0).sum() >= 5)
        else np.nan
    )
    univ_val_med = (
        float(np.nanmedian(val_s[val_s > 0]))
        if (val_s is not None and (val_s > 0).sum() >= 5)
        else np.nan
    )

    out: dict[str, float] = {}
    for col in cols:
        s = factor_frame[col].astype(np.float64).replace([np.inf, -np.inf], np.nan).dropna()
        if len(s) < 5:
            out[col] = np.nan
            continue
        k = max(2, int(np.ceil(len(s) * c.top_pct)))
        order = s.sort_values(ascending=False, kind="mergesort")
        top_syms = list(order.index[:k].astype(str))

        weighted_sum = 0.0
        weight_total = 0.0

        if to_s is not None and np.isfinite(univ_to_med) and univ_to_med > 1e-12:
            top_to = to_s.loc[top_syms]
            pos_to = top_to[top_to > 0]
            if len(pos_to) >= 2:
                to_ratio = float(np.log(max(float(pos_to.median()) / univ_to_med, 1e-6)))
                weighted_sum += c.turnover_weight * to_ratio
                weight_total += c.turnover_weight

        if val_s is not None and np.isfinite(univ_val_med) and univ_val_med > 1e-12:
            top_val = val_s.loc[top_syms]
            pos_val = top_val[top_val > 0]
            if len(pos_val) >= 2:
                val_ratio = float(np.log(max(float(pos_val.median()) / univ_val_med, 1e-6)))
                weighted_sum += c.valuation_weight * val_ratio
                weight_total += c.valuation_weight

        if cluster_map is not None:
            top_clusters = []
            for sym in top_syms:
                raw_cid = cluster_map.get(sym, "C_UNCLUSTERED")
                if raw_cid is None or pd.isna(raw_cid) or not str(raw_cid).strip():
                    top_clusters.append("C_UNCLUSTERED")
                else:
                    top_clusters.append(str(raw_cid).strip())
            hhi = _normalized_hhi(top_clusters)
            weighted_sum += c.cluster_hhi_weight * hhi
            weight_total += c.cluster_hhi_weight

        out[col] = (weighted_sum / weight_total) if weight_total > 1e-12 else np.nan

    return pd.Series(out, index=cols, dtype=np.float64)


def compute_causal_crowding_percentile(
    raw_history: pd.DataFrame,
    asof_date: Any,
    cfg: CrowdingConfig | None = None,
) -> pd.Series:
    """Compute strictly causal trailing crowding percentile in [0, 1] as of ``asof_date``.

    Rows with ``date > asof_date`` are strictly excluded. During warmup
    (fewer than ``min_history`` observations), returns neutral 0.50.
    """
    c = cfg or CrowdingConfig()
    reject_bool_numeric(raw_history, "raw_history")
    if raw_history.columns.astype(str).has_duplicates:
        raise ValueError("raw_history contains duplicate factor columns")
    cols = list(raw_history.columns)
    if raw_history.empty or not cols:
        return pd.Series(dtype=np.float64)

    ts = pd.Timestamp(asof_date)
    if pd.isna(ts):
        raise ValueError("asof_date must not be NaT")
    if ts.tzinfo is not None:
        raise ValueError("asof_date must be timezone-naive")
    idx = pd.to_datetime(raw_history.index)
    if idx.tz is not None:
        raise ValueError("raw_history must have a timezone-naive date index")
    if idx.isna().any():
        raise ValueError("raw_history date index must not contain NaT values")
    if idx.has_duplicates:
        raise ValueError("raw_history index must not contain duplicate dates")
    order = np.argsort(idx.to_numpy(), kind="mergesort")
    sorted_hist = raw_history.iloc[order]
    sorted_idx = idx[order]
    causal = sorted_hist.loc[sorted_idx <= ts].iloc[-c.history_window :]
    if causal.empty:
        return pd.Series(0.5, index=cols, dtype=np.float64)

    pcts: dict[str, float] = {}
    for col in cols:
        series = causal[col].astype(np.float64).replace([np.inf, -np.inf], np.nan).dropna()
        if len(series) < c.min_history:
            pcts[col] = 0.5
            continue
        curr = float(series.iloc[-1])
        hist = series.to_numpy(dtype=np.float64)
        pcts[col] = float(np.mean(hist <= curr))

    return pd.Series(pcts, index=cols, dtype=np.float64)



__all__ = [
    "CrowdingConfig",
    "apply_crowding_discount",
    "compute_causal_crowding_percentile",
    "compute_cross_sectional_crowding_raw",
]
