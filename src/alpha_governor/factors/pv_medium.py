"""Medium-horizon (10d-60d) price-volume Super-Factors (SF04-SF09).

All factors operate on a pandas DataFrame ``panel`` indexed by a sorted
MultiIndex ``(date, symbol)`` with columns:
``open``, ``high``, ``low``, ``close``, ``volume``, ``amount``,
``turnover_rate``, ``vwap``, ``returns``, ``industry``.

Every factor is strictly causal (no lookahead).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_governor.factors.base import (
    BaseFactor,
    FactorSpec,
    cs_rank,
    ind_neutralize,
    ts_corr,
    ts_delta,
    ts_max,
    ts_mean,
    ts_std,
    ts_sum,
)

_EPS = 1e-8
_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# SF04: medium_20d (horizon=20) — CPV
# ---------------------------------------------------------------------------


class PVCorrRet20d(BaseFactor):
    """Negative 20-day rolling correlation between returns and volume."""

    spec = FactorSpec(
        factor_id="sf04_pv_corr_ret_20d",
        version=_VERSION,
        group_id="SF04",
        name="sf04_pv_corr_ret_20d",
        horizon_days=20,
        track="medium_20d",
        direction=1,
        description="Cross-sectionally ranked negative 20-day rolling correlation of returns and volume.",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        raw = -ts_corr(panel["returns"], panel["volume"], 20)
        return cs_rank(raw).rename(self.spec.factor_id)


class CPVCloseVol20d(BaseFactor):
    """Negative 20-day rolling correlation between close price and volume."""

    spec = FactorSpec(
        factor_id="sf04_cpv_close_vol_20d",
        version=_VERSION,
        group_id="SF04",
        name="sf04_cpv_close_vol_20d",
        horizon_days=20,
        track="medium_20d",
        direction=1,
        description="Cross-sectionally ranked negative 20-day rolling correlation of close and volume.",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        raw = -ts_corr(panel["close"], panel["volume"], 20)
        return cs_rank(raw).rename(self.spec.factor_id)


# ---------------------------------------------------------------------------
# SF05: medium_20d (horizon=20) — Turnover & Amount Stability
# ---------------------------------------------------------------------------


class TurnoverVolRatio5d(BaseFactor):
    """Turnover rate scaled by 20-day rolling volume standard deviation."""

    spec = FactorSpec(
        factor_id="sf05_turnover_vol_ratio_5d",
        version=_VERSION,
        group_id="SF05",
        name="sf05_turnover_vol_ratio_5d",
        horizon_days=20,
        track="medium_20d",
        direction=1,
        description="Cross-sectionally ranked turnover_rate / (ts_std(volume, 20) + 1e-8).",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        raw = panel["turnover_rate"] / (ts_std(panel["volume"], 20) + _EPS)
        return cs_rank(raw).rename(self.spec.factor_id)


class AmountStd20d(BaseFactor):
    """Negative 20-day rolling volatility of cross-sectionally ranked trading amount."""

    spec = FactorSpec(
        factor_id="sf05_amount_std_20d",
        version=_VERSION,
        group_id="SF05",
        name="sf05_amount_std_20d",
        horizon_days=20,
        track="medium_20d",
        direction=1,
        description="Cross-sectionally ranked negative 20-day rolling std of cross-sectionally ranked amount.",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        amt_rank = cs_rank(panel["amount"])
        raw = -ts_std(amt_rank, 20)
        return cs_rank(raw).rename(self.spec.factor_id)


class NegTurn20d(BaseFactor):
    """Negative 20-day mean turnover rate."""

    spec = FactorSpec(
        factor_id="sf05_neg_turn_20d",
        version=_VERSION,
        group_id="SF05",
        name="sf05_neg_turn_20d",
        horizon_days=20,
        track="medium_20d",
        direction=1,
        description="Cross-sectionally ranked negative 20-day rolling mean turnover rate.",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        raw = -ts_mean(panel["turnover_rate"], 20)
        return cs_rank(raw).rename(self.spec.factor_id)


# ---------------------------------------------------------------------------
# SF06: medium_20d (horizon=20) — Price Structure & RSI Reversal
# ---------------------------------------------------------------------------


class PriceStructure5d(BaseFactor):
    """Negative 5-day mean normalized intraday high-low price range."""

    spec = FactorSpec(
        factor_id="sf06_price_structure_5d",
        version=_VERSION,
        group_id="SF06",
        name="sf06_price_structure_5d",
        horizon_days=20,
        track="medium_20d",
        direction=1,
        description="Cross-sectionally ranked negative 5-day mean of (high - low) / (close + 0.01).",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        rel_range = (panel["high"] - panel["low"]) / (panel["close"] + 0.01)
        raw = -ts_mean(rel_range, 5)
        return cs_rank(raw).rename(self.spec.factor_id)


class RsiReversal21d(BaseFactor):
    """Inverted causal 21-day Wilder/EMA RSI."""

    spec = FactorSpec(
        factor_id="sf06_rsi_rev_21d",
        version=_VERSION,
        group_id="SF06",
        name="sf06_rsi_rev_21d",
        horizon_days=20,
        track="medium_20d",
        direction=1,
        description="Cross-sectionally ranked inverted causal 21-day Wilder/EMA RSI.",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        delta = ts_delta(panel["close"], 1)
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)

        alpha = 1.0 / 21.0
        avg_gain = gain.groupby(level=1, sort=False).transform(
            lambda s: s.ewm(alpha=alpha, adjust=False, min_periods=21).mean()
        )
        avg_loss = loss.groupby(level=1, sort=False).transform(
            lambda s: s.ewm(alpha=alpha, adjust=False, min_periods=21).mean()
        )
        rs = avg_gain / (avg_loss + _EPS)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        return cs_rank(-rsi).rename(self.spec.factor_id)


# ---------------------------------------------------------------------------
# SF07: medium_20d (horizon=20) — Mid-Term Trend & Efficiency
# ---------------------------------------------------------------------------


class CloseToMax120(BaseFactor):
    """Ratio of current close to 120-day rolling maximum close."""

    spec = FactorSpec(
        factor_id="sf07_close_max120",
        version=_VERSION,
        group_id="SF07",
        name="sf07_close_max120",
        horizon_days=20,
        track="medium_20d",
        direction=1,
        description="Cross-sectionally ranked close / (ts_max(close, 120) + 1e-8).",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        close = panel["close"]
        raw = close / (ts_max(close, 120) + _EPS)
        return cs_rank(raw).rename(self.spec.factor_id)


class Mom60dRiskAdj(BaseFactor):
    """60-day price momentum scaled by 60-day rolling price volatility."""

    spec = FactorSpec(
        factor_id="sf07_mom_60d_risk_adj",
        version=_VERSION,
        group_id="SF07",
        name="sf07_mom_60d_risk_adj",
        horizon_days=20,
        track="medium_20d",
        direction=1,
        description="Cross-sectionally ranked ts_delta(close, 60) / (ts_std(close, 60) + 1e-8).",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        close = panel["close"]
        raw = ts_delta(close, 60) / (ts_std(close, 60) + _EPS)
        return cs_rank(raw).rename(self.spec.factor_id)


class EfficiencyRatio20d(BaseFactor):
    """20-day Kaufman path efficiency ratio."""

    spec = FactorSpec(
        factor_id="sf07_efficiency_20d",
        version=_VERSION,
        group_id="SF07",
        name="sf07_efficiency_20d",
        horizon_days=20,
        track="medium_20d",
        direction=1,
        description="Cross-sectionally ranked abs(ts_delta(close, 20)) / (ts_sum(abs(ts_delta(close, 1)), 20) + 1e-8).",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        close = panel["close"]
        net_move = ts_delta(close, 20).abs()
        path_length = ts_sum(ts_delta(close, 1).abs(), 20)
        raw = net_move / (path_length + _EPS)
        return cs_rank(raw).rename(self.spec.factor_id)


# ---------------------------------------------------------------------------
# SF08: medium_20d (horizon=20) — OBV & Volume Dynamics
# ---------------------------------------------------------------------------


class ObvDelta10d(BaseFactor):
    """10-day change in causal On-Balance Volume (OBV)."""

    spec = FactorSpec(
        factor_id="sf08_obv_delta_10d",
        version=_VERSION,
        group_id="SF08",
        name="sf08_obv_delta_10d",
        horizon_days=20,
        track="medium_20d",
        direction=1,
        description="Cross-sectionally ranked 10-day delta of causal per-symbol OBV.",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        delta_close = ts_delta(panel["close"], 1)
        signed_vol = np.sign(delta_close).fillna(0.0) * panel["volume"].fillna(0.0)
        obv = signed_vol.groupby(level=1, sort=False).cumsum()
        raw = ts_delta(obv, 10)
        return cs_rank(raw).rename(self.spec.factor_id)


class LogVolStd60d(BaseFactor):
    """Negative 60-day rolling standard deviation of log(1 + volume)."""

    spec = FactorSpec(
        factor_id="sf08_log_vol_std_60d",
        version=_VERSION,
        group_id="SF08",
        name="sf08_log_vol_std_60d",
        horizon_days=20,
        track="medium_20d",
        direction=1,
        description="Cross-sectionally ranked negative 60-day rolling std of log1p(volume.clip(lower=0)).",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        log_vol = np.log1p(panel["volume"].clip(lower=0))
        raw = -ts_std(log_vol, 60)
        return cs_rank(raw).rename(self.spec.factor_id)


# ---------------------------------------------------------------------------
# SF09: medium_20d (horizon=20) — Low Volatility & Vol-of-Vol
# ---------------------------------------------------------------------------


class VolOfVol20d(BaseFactor):
    """Negative 20-day rolling standard deviation of 5-day return volatility."""

    spec = FactorSpec(
        factor_id="sf09_vol_of_vol_20d",
        version=_VERSION,
        group_id="SF09",
        name="sf09_vol_of_vol_20d",
        horizon_days=20,
        track="medium_20d",
        direction=1,
        description="Cross-sectionally ranked negative 20-day rolling std of 5-day return std.",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        short_vol = ts_std(panel["returns"], 5)
        raw = -ts_std(short_vol, 20)
        return cs_rank(raw).rename(self.spec.factor_id)


class IndLowVol20d(BaseFactor):
    """Industry-neutralized 20-day low price volatility factor."""

    spec = FactorSpec(
        factor_id="sf09_ind_low_vol_20d",
        version=_VERSION,
        group_id="SF09",
        name="sf09_ind_low_vol_20d",
        horizon_days=20,
        track="medium_20d",
        direction=1,
        description="Cross-sectionally ranked industry-neutralized rank of negative 20-day close std.",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        low_vol_rank = cs_rank(-ts_std(panel["close"], 20))
        neutral = ind_neutralize(low_vol_rank, panel["industry"])
        return cs_rank(neutral).rename(self.spec.factor_id)


class DownsideVolRatio20d(BaseFactor):
    """20-day return-to-volatility (Sharpe-like) ratio."""

    spec = FactorSpec(
        factor_id="sf09_downside_vol_20d",
        version=_VERSION,
        group_id="SF09",
        name="sf09_downside_vol_20d",
        horizon_days=20,
        track="medium_20d",
        direction=1,
        description="Cross-sectionally ranked ts_mean(returns, 20) / (ts_std(returns, 20) + 1e-8).",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        returns = panel["returns"]
        raw = ts_mean(returns, 20) / (ts_std(returns, 20) + _EPS)
        return cs_rank(raw).rename(self.spec.factor_id)


def get_factors() -> list[BaseFactor]:
    """Return all medium-horizon (10d-60d) price-volume Super-Factors (SF04-SF09)."""
    return [
        # SF04 (medium_20d, horizon=20) — CPV
        PVCorrRet20d(),
        CPVCloseVol20d(),
        # SF05 (medium_20d, horizon=20) — Turnover & Amount Stability
        TurnoverVolRatio5d(),
        AmountStd20d(),
        NegTurn20d(),
        # SF06 (medium_20d, horizon=20) — Price Structure & RSI Reversal
        PriceStructure5d(),
        RsiReversal21d(),
        # SF07 (medium_20d, horizon=20) — Mid-Term Trend & Efficiency
        CloseToMax120(),
        Mom60dRiskAdj(),
        EfficiencyRatio20d(),
        # SF08 (medium_20d, horizon=20) — OBV & Volume Dynamics
        ObvDelta10d(),
        LogVolStd60d(),
        # SF09 (medium_20d, horizon=20) — Low Volatility & Vol-of-Vol
        VolOfVol20d(),
        IndLowVol20d(),
        DownsideVolRatio20d(),
    ]


__all__ = [
    "PVCorrRet20d",
    "CPVCloseVol20d",
    "TurnoverVolRatio5d",
    "AmountStd20d",
    "NegTurn20d",
    "PriceStructure5d",
    "RsiReversal21d",
    "CloseToMax120",
    "Mom60dRiskAdj",
    "EfficiencyRatio20d",
    "ObvDelta10d",
    "LogVolStd60d",
    "VolOfVol20d",
    "IndLowVol20d",
    "DownsideVolRatio20d",
    "get_factors",
]
