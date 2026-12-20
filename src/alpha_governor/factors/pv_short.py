"""Short-horizon (1d / 3d / 5d) price-volume Super-Factors (SF01, SF02, SF03).

All factors operate on a pandas DataFrame ``panel`` indexed by a sorted
MultiIndex ``(date, symbol)`` with columns:
``open``, ``high``, ``low``, ``close``, ``volume``, ``amount``,
``turnover_rate``, ``vwap``, ``returns``, ``industry``.

Every factor is strictly causal (no lookahead).
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd

from alpha_governor.factors.base import (
    BaseFactor,
    FactorSpec,
    cs_rank,
    ind_neutralize,
    ts_autocorr,  # noqa: F401
    ts_corr,
    ts_delta,
    ts_mean,
    ts_skew,
    ts_std,  # noqa: F401
    ts_sum,
)

_EPS = 1e-8


def _build_spec(
    name: str,
    super_factor: str,
    group: str,
    horizon: int,
    description: str,
) -> FactorSpec:
    """Construct a FactorSpec compatible with alpha_governor.factors.base."""
    sig = inspect.signature(FactorSpec)
    params = sig.parameters
    candidates = {
        "factor_id": name,
        "version": "1.0.0",
        "group_id": super_factor,
        "name": name,
        "super_factor": super_factor,
        "sf_id": super_factor,
        "super_factor_id": super_factor,
        "group": group,
        "family": group,
        "category": group,
        "track": group,
        "horizon": horizon,
        "horizon_days": horizon,
        "direction": 1,
        "description": description,
    }
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return FactorSpec(
            name=name,
            super_factor=super_factor,
            family=group,
            horizon=horizon,
            description=description,
        )
    kwargs = {k: v for k, v in candidates.items() if k in params}
    return FactorSpec(**kwargs)


# ---------------------------------------------------------------------------
# SF01: short_1d (horizon=1)
# ---------------------------------------------------------------------------


class ShadowImbalance1d(BaseFactor):
    """Cross-sectionally ranked lower-vs-upper candlestick shadow imbalance."""

    spec = _build_spec(
        name="sf01_shadow_imbalance_1d",
        super_factor="SF01",
        group="short_1d",
        horizon=1,
        description="Cross-sectionally ranked (lower_shadow - upper_shadow) / (high - low + 1e-8).",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        open_ = panel["open"]
        high = panel["high"]
        low = panel["low"]
        close = panel["close"]
        lower_shadow = np.minimum(open_, close) - low
        upper_shadow = high - np.maximum(open_, close)
        raw = (lower_shadow - upper_shadow) / (high - low + _EPS)
        return cs_rank(raw).rename(self.spec.name)


class VwapDeviation1d(BaseFactor):
    """1-day mean-reversion signal from close-to-VWAP deviation."""

    spec = _build_spec(
        name="sf01_vwap_dev_1d",
        super_factor="SF01",
        group="short_1d",
        horizon=1,
        description="Cross-sectionally ranked negative close deviation from daily VWAP.",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        raw = -(panel["close"] / (panel["vwap"] + _EPS) - 1.0)
        return cs_rank(raw).rename(self.spec.name)


class AmihudIlliquidity1d(BaseFactor):
    """1-day negative Amihud illiquidity ratio (|returns| / amount)."""

    spec = _build_spec(
        name="sf01_amihud_1d",
        super_factor="SF01",
        group="short_1d",
        horizon=1,
        description="Cross-sectionally ranked negative 1-day Amihud illiquidity.",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        raw = -panel["returns"].abs() / (panel["amount"] + _EPS)
        return cs_rank(raw).rename(self.spec.name)


class IntradayRev1d(BaseFactor):
    """1-day intraday reversal from open-to-close return."""

    spec = _build_spec(
        name="sf01_intraday_rev_1d",
        super_factor="SF01",
        group="short_1d",
        horizon=1,
        description="Cross-sectionally ranked negative intraday (close / open - 1) return.",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        raw = -(panel["close"] / (panel["open"] + _EPS) - 1.0)
        return cs_rank(raw).rename(self.spec.name)


# ---------------------------------------------------------------------------
# SF02: short_3d (horizon=3)
# ---------------------------------------------------------------------------


class VolConfirmReversal3d(BaseFactor):
    """3-day price reversal confirmed by 5-day average volume."""

    spec = _build_spec(
        name="sf02_vol_confirm_rev_3d",
        super_factor="SF02",
        group="short_3d",
        horizon=3,
        description="Product of ranked 3-day negative close delta and ranked 5-day mean volume.",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        rev_rank = cs_rank(-ts_delta(panel["close"], 3))
        vol_rank = cs_rank(ts_mean(panel["volume"], 5))
        return (rev_rank * vol_rank).rename(self.spec.name)


class IndNeutralRev3d(BaseFactor):
    """Industry-neutralized 3-day cumulative return reversal."""

    spec = _build_spec(
        name="sf02_ind_rev_3d",
        super_factor="SF02",
        group="short_3d",
        horizon=3,
        description="Cross-sectionally ranked industry-neutralized negative 3-day return sum.",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        neg_ret_3d = -ts_sum(panel["returns"], 3)
        neutral = ind_neutralize(neg_ret_3d, panel["industry"])
        return cs_rank(neutral).rename(self.spec.name)


class VolSurge3d(BaseFactor):
    """Negative 3-day vs 20-day volume surge ratio."""

    spec = _build_spec(
        name="sf02_vol_surge_3d",
        super_factor="SF02",
        group="short_3d",
        horizon=3,
        description="Cross-sectionally ranked negative ratio of 3-day to 20-day mean volume.",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        raw = -ts_mean(panel["volume"], 3) / (ts_mean(panel["volume"], 20) + _EPS)
        return cs_rank(raw).rename(self.spec.name)


# ---------------------------------------------------------------------------
# SF03: short_5d (horizon=5)
# ---------------------------------------------------------------------------


class PVCorr5d(BaseFactor):
    """Negative 5-day rolling price-volume correlation."""

    spec = _build_spec(
        name="sf03_pv_corr_5d",
        super_factor="SF03",
        group="short_5d",
        horizon=5,
        description="Cross-sectionally ranked negative 5-day rolling correlation of close and volume.",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        raw = -ts_corr(panel["close"], panel["volume"], 5)
        return cs_rank(raw).rename(self.spec.name)


class PVDivergence5d(BaseFactor):
    """Negative product of 5-day close delta and 5-day volume delta."""

    spec = _build_spec(
        name="sf03_pv_div_5d",
        super_factor="SF03",
        group="short_5d",
        horizon=5,
        description="Cross-sectionally ranked negative 5-day price-delta times volume-delta.",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        raw = -(ts_delta(panel["close"], 5) * ts_delta(panel["volume"], 5))
        return cs_rank(raw).rename(self.spec.name)


class RetSkew5d(BaseFactor):
    """Negative 5-day rolling return skewness."""

    spec = _build_spec(
        name="sf03_ret_skew_5d",
        super_factor="SF03",
        group="short_5d",
        horizon=5,
        description="Cross-sectionally ranked negative 5-day rolling skewness of returns.",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        raw = -ts_skew(panel["returns"], 5)
        return cs_rank(raw).rename(self.spec.name)


class BuyPressure5d(BaseFactor):
    """5-day mean close-location-value (buying pressure) factor."""

    spec = _build_spec(
        name="sf03_buy_pressure_5d",
        super_factor="SF03",
        group="short_5d",
        horizon=5,
        description="Cross-sectionally ranked 5-day mean of (close - low - (high - close)) / (high - low + 1e-8).",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        high = panel["high"]
        low = panel["low"]
        close = panel["close"]
        clv = (close - low - (high - close)) / (high - low + _EPS)
        return cs_rank(ts_mean(clv, 5)).rename(self.spec.name)


def get_factors() -> list[BaseFactor]:
    """Return all short-horizon (1d / 3d / 5d) price-volume Super-Factors."""
    return [
        # SF01 (short_1d, horizon=1)
        ShadowImbalance1d(),
        VwapDeviation1d(),
        AmihudIlliquidity1d(),
        IntradayRev1d(),
        # SF02 (short_3d, horizon=3)
        VolConfirmReversal3d(),
        IndNeutralRev3d(),
        VolSurge3d(),
        # SF03 (short_5d, horizon=5)
        PVCorr5d(),
        PVDivergence5d(),
        RetSkew5d(),
        BuyPressure5d(),
    ]


__all__ = [
    "ShadowImbalance1d",
    "VwapDeviation1d",
    "AmihudIlliquidity1d",
    "IntradayRev1d",
    "VolConfirmReversal3d",
    "IndNeutralRev3d",
    "VolSurge3d",
    "PVCorr5d",
    "PVDivergence5d",
    "RetSkew5d",
    "BuyPressure5d",
    "get_factors",
]
