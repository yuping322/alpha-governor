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
    cols = list(factor_frame.columns)
    if factor_frame.empty or not cols:
        return pd.Series(dtype=np.float64)

    syms = factor_frame.index.astype(str)
    to_s = (
        turnover_series.reindex(syms).astype(np.float64)
        if turnover_series is not None
        else None
    )
    val_s = (
        valuation_series.reindex(syms).astype(np.float64)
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
        s = factor_frame[col].astype(np.float64).dropna()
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
            top_clusters = [str(cluster_map.get(sym, "C_UNCLUSTERED")) for sym in top_syms]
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
    cols = list(raw_history.columns)
    if raw_history.empty or not cols:
        return pd.Series(dtype=np.float64)

    ts = pd.Timestamp(asof_date)
    idx = pd.to_datetime(raw_history.index)
    causal = raw_history.loc[idx <= ts].iloc[-c.history_window :]
    if causal.empty:
        return pd.Series(0.5, index=cols, dtype=np.float64)

    pcts: dict[str, float] = {}
    for col in cols:
        series = causal[col].astype(np.float64).dropna()
        if len(series) < c.min_history:
            pcts[col] = 0.5
            continue
        curr = float(series.iloc[-1])
        hist = series.to_numpy(dtype=np.float64)
        pcts[col] = float(np.mean(hist <= curr))

    return pd.Series(pcts, index=cols, dtype=np.float64)


def apply_crowding_discount(
    weights: pd.Series,
    crowding_pct: pd.Series | None,
    discount_start_pct: float = 0.80,
    max_discount: float = 0.35,
) -> pd.Series:
    """Apply smooth piecewise-linear crowding discount to factor weights.

    Factors with crowding percentile <= ``discount_start_pct`` are untouched.
    Above ``discount_start_pct``, weights are linearly scaled down up to
    ``max_discount`` (never zeroed out) and renormalized to preserve sum.
    """
    w = weights.astype(np.float64).copy()
    if w.empty or crowding_pct is None or crowding_pct.empty:
        return w
    if not (0.0 <= discount_start_pct < 1.0):
        raise ValueError(f"discount_start_pct must be in [0, 1), got {discount_start_pct}")
    if not (0.0 <= max_discount < 1.0):
        raise ValueError(f"max_discount must be in [0, 1), got {max_discount}")

    c_pct = crowding_pct.reindex(w.index).fillna(0.5).clip(0.0, 1.0)
    excess = ((c_pct - discount_start_pct) / (1.0 - discount_start_pct)).clip(0.0, 1.0)
    multipliers = 1.0 - max_discount * excess

    orig_sum = float(w.sum())
    discounted = w * multipliers
    new_sum = float(discounted.sum())
    if orig_sum > 1e-12 and new_sum > 1e-12:
        discounted = discounted * (orig_sum / new_sum)
    return discounted.astype(np.float64)
