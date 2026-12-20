"""Behavioral and capital-flow medium-horizon Super-Factors (SF10, SF11, SF12).

All factors operate on a pandas DataFrame ``panel`` indexed by a sorted
MultiIndex ``(date, symbol)`` and are strictly causal (zero lookahead).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from alpha_governor.factors.base import (
    BaseFactor,
    FactorSpec,
    _from_wide,
    _to_wide,
    cs_rank,
    ind_neutralize,
    ts_mean,
    ts_sum,
)

_EPS = 1e-8
_VERSION = "1.1.0"


def _get_series(
    panel: pd.DataFrame,
    primary: str,
    aliases: Sequence[str] = (),
) -> pd.Series:
    """Return a float64 Series for the first matching column, or all-NaN if absent."""
    for col in (primary, *aliases):
        if col in panel.columns:
            return pd.to_numeric(panel[col], errors="coerce").astype(np.float64)
    return pd.Series(np.nan, index=panel.index, name=primary, dtype=np.float64)


def _get_returns(panel: pd.DataFrame) -> pd.Series:
    """Return daily simple returns from ``returns`` column or causal close pct_change."""
    if "returns" in panel.columns:
        return pd.to_numeric(panel["returns"], errors="coerce").astype(np.float64)
    if "close" in panel.columns:
        wide, orig_idx = _to_wide(panel["close"])
        ret_wide = wide.pct_change(fill_method=None)
        return _from_wide(ret_wide, orig_idx, name="returns")
    return pd.Series(np.nan, index=panel.index, name="returns", dtype=np.float64)


# ---------------------------------------------------------------------------
# SF10: medium_20d (horizon=20) — Behavioral Salience Theory (STR)
# ---------------------------------------------------------------------------


class SalienceStr20d(BaseFactor):
    """Causal 20-day Salience Theory Return (STR) reversal proxy.

    Following Cosemans & Frehen (2021), daily salience measures how strongly
    a stock's return ``r_{i,t}`` stands out from the cross-sectional average
    return ``r_bar_t``:

        sigma_{i,t} = |r_{i,t} - r_bar_t| / (|r_{i,t}| + |r_bar_t| + theta)

    Within each strictly causal 20-day rolling window per symbol, days are
    ranked by salience (1 = most salient) and assigned exponentially decaying
    distortion weights ``delta^rank``. The salience-weighted excess return
    ``STR = sum(w_s * r_s) - mean(r_s)`` captures lottery-like salient upside
    that tends to mean-revert, so the alpha factor ranks ``-STR`` cross-sectionally.
    """

    spec = FactorSpec(
        factor_id="sf10_salience_str_20d",
        version=_VERSION,
        group_id="SF10",
        name="SalienceStr20d",
        horizon_days=20,
        track="medium_20d",
        direction=1,
        description=(
            "Cross-sectionally ranked negative 20d causal salience-weighted return "
            "(STR) weighting extreme daily returns vs cross-sectional mean return."
        ),
    )

    def __init__(
        self,
        window: int = 20,
        theta: float = 0.1,
        delta: float = 0.7,
        min_periods: int = 10,
    ) -> None:
        self.window = window
        self.theta = theta
        self.delta = delta
        self.min_periods = min_periods

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        returns = _get_returns(panel)
        ret_wide, orig_idx = _to_wide(returns)
        ret_arr = ret_wide.to_numpy(dtype=np.float64, copy=False)
        n_dates, n_syms = ret_arr.shape

        if n_dates == 0 or n_syms == 0:
            return pd.Series(np.nan, index=orig_idx, name=self.spec.factor_id, dtype=np.float64)

        # Cross-sectional mean return per date (strictly contemporaneous, no lookahead)
        with np.errstate(invalid="ignore"):
            cs_mean = np.nanmean(ret_arr, axis=1, keepdims=True)

        # Daily salience sigma(r_{i,t}, r_bar_t)
        salience = np.abs(ret_arr - cs_mean) / (
            np.abs(ret_arr) + np.abs(cs_mean) + self.theta
        )
        salience = np.where(np.isfinite(ret_arr) & np.isfinite(salience), salience, np.nan)

        w = self.window
        pad = np.full((w - 1, n_syms), np.nan, dtype=np.float64)
        ret_windows = np.lib.stride_tricks.sliding_window_view(
            np.vstack([pad, ret_arr]), window_shape=w, axis=0
        )  # (n_dates, n_syms, w)
        sal_windows = np.lib.stride_tricks.sliding_window_view(
            np.vstack([pad, salience]), window_shape=w, axis=0
        )  # (n_dates, n_syms, w)

        valid = np.isfinite(ret_windows) & np.isfinite(sal_windows)
        valid_counts = valid.sum(axis=-1)

        # Sort salience descending per window (NaNs pushed to the end via -inf)
        sort_key = np.where(valid, -sal_windows, np.inf)
        order = np.argsort(sort_key, axis=-1, kind="mergesort")

        # Gather returns and validity mask in descending salience order
        sorted_ret = np.take_along_axis(ret_windows, order, axis=-1)
        sorted_valid = np.take_along_axis(valid, order, axis=-1)

        # Salience distortion weights delta^k for rank k = 1..w
        rank_weights = self.delta ** np.arange(1, w + 1, dtype=np.float64)
        eff_weights = np.where(sorted_valid, rank_weights, 0.0)
        weight_sum = eff_weights.sum(axis=-1)

        safe_ret = np.where(sorted_valid, sorted_ret, 0.0)
        mask = (valid_counts >= self.min_periods) & (weight_sum > 0.0)

        safe_weight_sum = np.where(mask, weight_sum, 1.0)
        safe_counts = np.where(mask, valid_counts, 1.0)

        salience_weighted_ret = (eff_weights * safe_ret).sum(axis=-1) / safe_weight_sum
        equal_weighted_ret = safe_ret.sum(axis=-1) / safe_counts
        str_arr = np.where(mask, salience_weighted_ret - equal_weighted_ret, np.nan)

        str_wide = pd.DataFrame(str_arr, index=ret_wide.index, columns=ret_wide.columns)
        str_series = _from_wide(str_wide, orig_idx, name=self.spec.factor_id)
        return cs_rank(-str_series).rename(self.spec.factor_id)


# ---------------------------------------------------------------------------
# SF11: medium_20d (horizon=20) — Industry Reversal
# ---------------------------------------------------------------------------


class IndustryReversal20d(BaseFactor):
    """Negative 20-day industry-average cumulative return ranked cross-sectionally."""

    spec = FactorSpec(
        factor_id="sf11_ind_rev_20d",
        version=_VERSION,
        group_id="SF11",
        name="IndustryReversal20d",
        horizon_days=20,
        track="medium_20d",
        direction=1,
        description=(
            "Cross-sectionally ranked negative 20-day industry-average "
            "cumulative return."
        ),
    )

    def __init__(self, window: int = 20) -> None:
        self.window = window

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        if "industry" not in panel.columns:
            return pd.Series(np.nan, index=panel.index, name=self.spec.factor_id, dtype=np.float64)

        returns = _get_returns(panel)
        cum_ret_20d = ts_sum(returns, self.window)
        industry = panel["industry"].reindex(cum_ret_20d.index)
        date_level = cum_ret_20d.index.get_level_values(0)

        ind_avg_ret = cum_ret_20d.groupby([date_level, industry], observed=True).transform("mean")
        ind_avg_ret = ind_avg_ret.where(industry.notna(), np.nan)
        return cs_rank(-ind_avg_ret).rename(self.spec.factor_id)


# ---------------------------------------------------------------------------
# SF12: medium_20d (horizon=20) — Margin & Northbound Capital Flows
# ---------------------------------------------------------------------------


class MarginIndNeut20d(BaseFactor):
    """Industry-neutralized negative margin balance ranked cross-sectionally."""

    spec = FactorSpec(
        factor_id="sf12_margin_ind_neut_20d",
        version=_VERSION,
        group_id="SF12",
        name="MarginIndNeut20d",
        horizon_days=20,
        track="medium_20d",
        direction=1,
        description="cs_rank(ind_neutralize(-margin_balance, industry)).",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        if "industry" not in panel.columns:
            return pd.Series(np.nan, index=panel.index, name=self.spec.factor_id, dtype=np.float64)

        margin_balance = _get_series(
            panel,
            "margin_balance",
            aliases=("rz_balance", "margin_bal", "fin_balance"),
        )
        neutral = ind_neutralize(-margin_balance, panel["industry"])
        return cs_rank(neutral).rename(self.spec.factor_id)


class CrossAssetNorthMargin20d(BaseFactor):
    """Combined 20-day northbound net inflow and negative margin balance rank."""

    spec = FactorSpec(
        factor_id="sf12_north_margin_20d",
        version=_VERSION,
        group_id="SF12",
        name="CrossAssetNorthMargin20d",
        horizon_days=20,
        track="medium_20d",
        direction=1,
        description=(
            "cs_rank(ts_mean(north_net_inflow, 20)) + "
            "cs_rank(ts_mean(-margin_balance, 20))."
        ),
    )

    def __init__(self, window: int = 20) -> None:
        self.window = window

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        north_inflow = _get_series(
            panel,
            "north_net_inflow",
            aliases=("northbound_net_inflow", "hk_net_inflow", "north_flow"),
        )
        margin_balance = _get_series(
            panel,
            "margin_balance",
            aliases=("rz_balance", "margin_bal", "fin_balance"),
        )
        north_rank = cs_rank(ts_mean(north_inflow, self.window))
        margin_rank = cs_rank(ts_mean(-margin_balance, self.window))
        return (north_rank + margin_rank).rename(self.spec.factor_id)


def get_factors() -> list[BaseFactor]:
    """Return all behavioral and capital-flow Super-Factor members (SF10–SF12)."""
    return [
        # SF10 (medium_20d, horizon=20)
        SalienceStr20d(),
        # SF11 (medium_20d, horizon=20)
        IndustryReversal20d(),
        # SF12 (medium_20d, horizon=20)
        MarginIndNeut20d(),
        CrossAssetNorthMargin20d(),
    ]


__all__ = [
    "SalienceStr20d",
    "IndustryReversal20d",
    "MarginIndNeut20d",
    "CrossAssetNorthMargin20d",
    "get_factors",
]
