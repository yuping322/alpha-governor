"""Fundamental base (SF13–SF14) and shadow event/microstructure (SF15) factors.

All factors operate on a pandas DataFrame ``panel`` indexed by a sorted
MultiIndex ``(date, symbol)`` and are strictly causal (zero lookahead, PIT).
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
    ts_delta,
    ts_mean,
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
# SF13: base_60d (horizon=60) — PIT Profitability & Quality
# ---------------------------------------------------------------------------


class RoeTtmPit(BaseFactor):
    """Point-in-time trailing-12-month Return on Equity ranked cross-sectionally."""

    spec = FactorSpec(
        factor_id="sf13_roe_ttm",
        version=_VERSION,
        group_id="SF13",
        name="RoeTtmPit",
        horizon_days=60,
        track="base_60d",
        direction=1,
        description="Cross-sectionally ranked point-in-time ROE (TTM).",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        roe = _get_series(panel, "roe_ttm", aliases=("roe_ttm_pit", "roe"))
        return cs_rank(roe).rename(self.spec.factor_id)


class RfScore7Pit(BaseFactor):
    """Point-in-time 7-factor fundamental quality score (RFScore7) ranked cross-sectionally."""

    spec = FactorSpec(
        factor_id="sf13_rfscore7",
        version=_VERSION,
        group_id="SF13",
        name="RfScore7Pit",
        horizon_days=60,
        track="base_60d",
        direction=1,
        description="Cross-sectionally ranked point-in-time RFScore7 quality composite.",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        rfscore = _get_series(
            panel,
            "rfscore7",
            aliases=("rfscore7_pit", "rf_score7", "rf_score_7"),
        )
        return cs_rank(rfscore).rename(self.spec.factor_id)


# ---------------------------------------------------------------------------
# SF14: base_60d (horizon=60) — PIT Dividend & Earnings Yield Value
# ---------------------------------------------------------------------------


class DvTtmCap10(BaseFactor):
    """Trailing-12-month dividend yield capped to [0, 0.10] then ranked cross-sectionally."""

    spec = FactorSpec(
        factor_id="sf14_dv_ttm_cap10",
        version=_VERSION,
        group_id="SF14",
        name="DvTtmCap10",
        horizon_days=60,
        track="base_60d",
        direction=1,
        description=(
            "Point-in-time TTM dividend yield clipped to [0.0, 0.10] to filter "
            "value-trap outliers, then cross-sectionally ranked."
        ),
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        dv = _get_series(
            panel,
            "dv_ttm",
            aliases=("dividend_yield_ttm", "div_yield_ttm", "dv_ratio"),
        )
        clipped = dv.clip(lower=0.0, upper=0.10)
        return cs_rank(clipped).rename(self.spec.factor_id)


class EpPosPit(BaseFactor):
    """Point-in-time positive earnings yield (EP) ranked cross-sectionally."""

    spec = FactorSpec(
        factor_id="sf14_ep_pos",
        version=_VERSION,
        group_id="SF14",
        name="EpPosPit",
        horizon_days=60,
        track="base_60d",
        direction=1,
        description=(
            "Cross-sectionally ranked positive PIT earnings yield (earnings-to-price "
            "floored at 0)."
        ),
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        if any(c in panel.columns for c in ("ep_pos", "ep_ttm", "ep_pit", "ep")):
            ep = _get_series(panel, "ep_pos", aliases=("ep_ttm", "ep_pit", "ep"))
        elif "pe_ttm" in panel.columns:
            pe = pd.to_numeric(panel["pe_ttm"], errors="coerce").astype(np.float64)
            ep = pd.Series(
                np.where(pe > 0.0, 1.0 / (pe + _EPS), 0.0),
                index=panel.index,
                dtype=np.float64,
            )
            ep = ep.where(pe.notna(), np.nan)
        else:
            ep = pd.Series(np.nan, index=panel.index, dtype=np.float64)

        ep_pos = ep.clip(lower=0.0)
        return cs_rank(ep_pos).rename(self.spec.factor_id)


# ---------------------------------------------------------------------------
# SF15: shadow (horizon=20) — Shadow Event & Microstructure Signals
# ---------------------------------------------------------------------------


class DtRetailNet(BaseFactor):
    """Dragon-tiger / retail net flow shadow signal ranked cross-sectionally."""

    spec = FactorSpec(
        factor_id="sf15_dt_retail_net",
        version=_VERSION,
        group_id="SF15",
        name="DtRetailNet",
        horizon_days=20,
        track="shadow",
        direction=1,
        description="Cross-sectionally ranked retail / dragon-tiger net flow signal (shadow).",
    )

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        retail_net = _get_series(
            panel,
            "dt_retail_net",
            aliases=("retail_net_inflow", "retail_net_flow", "lhb_retail_net"),
        )
        return cs_rank(retail_net).rename(self.spec.factor_id)


class NegSmartMoney20d(BaseFactor):
    """Negative 20-day smart-money indicator ranked cross-sectionally (shadow).

    Uses ``smart_money`` / ``smart_money_20d`` directly when supplied in the
    panel; otherwise falls back to a strictly causal OHLCV smart-money proxy
    ``|returns| / sqrt(volume + 1e-8)`` averaged over 20 days.
    """

    spec = FactorSpec(
        factor_id="sf15_neg_smart_money",
        version=_VERSION,
        group_id="SF15",
        name="NegSmartMoney20d",
        horizon_days=20,
        track="shadow",
        direction=1,
        description="Cross-sectionally ranked negative 20-day smart-money factor (shadow).",
    )

    def __init__(self, window: int = 20) -> None:
        self.window = window

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        if "smart_money_20d" in panel.columns:
            sm = _get_series(panel, "smart_money_20d")
            raw = -sm
        elif "smart_money" in panel.columns:
            sm = _get_series(panel, "smart_money")
            raw = -ts_mean(sm, self.window)
        elif "volume" in panel.columns:
            returns = _get_returns(panel)
            vol = pd.to_numeric(panel["volume"], errors="coerce").astype(np.float64)
            daily_sm = returns.abs() / (np.sqrt(vol.clip(lower=0.0)) + _EPS)
            raw = -ts_mean(daily_sm, self.window)
        else:
            raw = pd.Series(np.nan, index=panel.index, dtype=np.float64)

        return cs_rank(raw).rename(self.spec.factor_id)


class GdhsDelta5d(BaseFactor):
    """Negative 5-day shareholder count change (chip concentration) shadow signal."""

    spec = FactorSpec(
        factor_id="sf15_gdhs_delta_5d",
        version=_VERSION,
        group_id="SF15",
        name="GdhsDelta5d",
        horizon_days=20,
        track="shadow",
        direction=1,
        description=(
            "Cross-sectionally ranked negative 5-day change in shareholder count "
            "(gdhs), rewarding chip concentration (shadow)."
        ),
    )

    def __init__(self, window: int = 5) -> None:
        self.window = window

    def compute(self, panel: pd.DataFrame) -> pd.Series:
        if "gdhs_delta_5d" in panel.columns:
            raw = -_get_series(panel, "gdhs_delta_5d")
        else:
            gdhs = _get_series(
                panel,
                "gdhs",
                aliases=("gdhs_count", "shareholder_count", "holder_num"),
            )
            raw = -ts_delta(gdhs, self.window)
        return cs_rank(raw).rename(self.spec.factor_id)


def get_factors() -> list[BaseFactor]:
    """Return all fundamental base (SF13–SF14) and shadow (SF15) factor members."""
    return [
        # SF13 (base_60d, horizon=60)
        RoeTtmPit(),
        RfScore7Pit(),
        # SF14 (base_60d, horizon=60)
        DvTtmCap10(),
        EpPosPit(),
        # SF15 (shadow, horizon=20)
        DtRetailNet(),
        NegSmartMoney20d(),
        GdhsDelta5d(),
    ]


__all__ = [
    "RoeTtmPit",
    "RfScore7Pit",
    "DvTtmCap10",
    "EpPosPit",
    "DtRetailNet",
    "NegSmartMoney20d",
    "GdhsDelta5d",
    "get_factors",
]
