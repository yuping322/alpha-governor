"""Curated, strictly causal, zero-RNG breakthrough candidate factor bank (v9.2).

Designed to complement (not duplicate) the 8-factor Alpha-Governor v9.1 core:
    ep_ttm, bp_val, div_yield, low_vol_20d, low_to_20d,
    smooth_mom_60d, rev_20d, pv_corr_20d

Covers 6 under-exploited orthogonal families compatible with Full-A v2.3+/v2.4
market data lakes (gracefully skipping families whose optional tables are absent):
    1. MICROSTRUCTURE  (8 factors, daily OHLCV only)
    2. PV_INTERACTION  (4 factors, daily OHLCV + turnover)
    3. MONEY_FLOW      (5 factors, daily money_flow table)
    4. MARGIN_TRADING  (4 factors, daily margin_trading table)
    5. PIT_FUNDAMENTAL (5 factors, PIT quarterly fina_indicator / shareholder)
    6. EVENT_CLUSTER   (4 factors, PIT events + v9.1 Ward dynamic cluster residual)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CandidateSpec:
    """Metadata describing a single strictly causal candidate factor."""

    factor_id: str
    family: str
    description: str
    required_fields: tuple[str, ...]
    direction_hint: int = 1  # +1 means higher raw value expected to outperform


@dataclass
class MarketDataBundle:
    """Aligned wide-format (date x symbol) PIT market data bundle for mining.

    All DataFrames must share a DatetimeIndex (sorted ascending) and string
    symbol columns. Every field at row ``t`` must be strictly observable on or
    before market close of date ``t`` (zero look-ahead).
    """

    close: pd.DataFrame
    ret: pd.DataFrame
    adv20_rmb: pd.DataFrame
    open: pd.DataFrame | None = None
    high: pd.DataFrame | None = None
    low: pd.DataFrame | None = None
    volume: pd.DataFrame | None = None
    amount: pd.DataFrame | None = None
    turnover: pd.DataFrame | None = None
    # Valuation
    pe_ttm: pd.DataFrame | None = None
    pb_ratio: pd.DataFrame | None = None
    dv_ttm: pd.DataFrame | None = None
    total_mv: pd.DataFrame | None = None
    # MoneyFlow (daily)
    net_mf_amount: pd.DataFrame | None = None
    buy_elg_amount: pd.DataFrame | None = None
    sell_elg_amount: pd.DataFrame | None = None
    buy_lg_amount: pd.DataFrame | None = None
    sell_lg_amount: pd.DataFrame | None = None
    buy_sm_amount: pd.DataFrame | None = None
    sell_sm_amount: pd.DataFrame | None = None
    # Margin trading (daily)
    rzye: pd.DataFrame | None = None
    rzmre: pd.DataFrame | None = None
    rzche: pd.DataFrame | None = None
    rqye: pd.DataFrame | None = None
    # PIT Fundamentals (already aligned by ann_date <= t)
    roe_pit: pd.DataFrame | None = None
    ocf_to_op_pit: pd.DataFrame | None = None
    accrual_pit: pd.DataFrame | None = None
    gross_margin_pit: pd.DataFrame | None = None
    holder_num_chg_pit: pd.DataFrame | None = None
    # PIT Events (already aligned by ann_date <= t)
    forecast_surprise_pit: pd.DataFrame | None = None
    repurchase_yield_pit: pd.DataFrame | None = None
    unlock_overhang_pit: pd.DataFrame | None = None
    # Optional causal dynamic cluster labels (date x symbol -> cluster label str)
    cluster_labels: pd.DataFrame | None = None
    # Metadata
    industry_map: dict[str, str] = field(default_factory=dict)
    index_members: dict[str, dict[pd.Timestamp, set[str]]] = field(default_factory=dict)

    def has_fields(self, fields: Sequence[str]) -> bool:
        for f in fields:
            val = getattr(self, f, None)
            if val is None or (isinstance(val, pd.DataFrame) and val.empty):
                return False
        return True


CANDIDATE_SPECS: tuple[CandidateSpec, ...] = (
    # --- F1: MICROSTRUCTURE (8) ---
    CandidateSpec(
        "overnight_minus_intraday_20d",
        "MICROSTRUCTURE",
        "20d cumulative overnight return minus intraday return (auction vs retail)",
        ("open", "close"),
    ),
    CandidateSpec(
        "intraday_rev_clean_20d",
        "MICROSTRUCTURE",
        "Negative 20d cumulative intraday return (clean intraday reversal)",
        ("open", "close"),
    ),
    CandidateSpec(
        "amihud_illiq_20d",
        "MICROSTRUCTURE",
        "Negative log 20d Amihud illiquidity (low price impact resilience)",
        ("ret", "amount"),
    ),
    CandidateSpec(
        "amihud_elasticity_60d",
        "MICROSTRUCTURE",
        "20d vs 60d Amihud illiquidity improvement (liquidity deepening)",
        ("ret", "amount"),
    ),
    CandidateSpec(
        "vol_of_vol_60d",
        "MICROSTRUCTURE",
        "Negative 60d std of rolling 10d return volatility (low vol-of-vol)",
        ("ret",),
    ),
    CandidateSpec(
        "downside_semi_vol_ratio_60d",
        "MICROSTRUCTURE",
        "Negative 60d downside semivolatility share (crash asymmetry avoidance)",
        ("ret",),
    ),
    CandidateSpec(
        "tail_skew_60d",
        "MICROSTRUCTURE",
        "Negative 60d return skewness (anti-lottery premium)",
        ("ret",),
    ),
    CandidateSpec(
        "range_efficiency_20d",
        "MICROSTRUCTURE",
        "20d directional bar body-to-range efficiency",
        ("open", "high", "low", "close"),
    ),
    # --- F2: PV_INTERACTION (4) ---
    CandidateSpec(
        "high_vol_ret_divergence_20d",
        "PV_INTERACTION",
        "Negative mean return on high-turnover days over 20d (high-volume reversal)",
        ("ret", "turnover"),
    ),
    CandidateSpec(
        "low_vol_drift_20d",
        "PV_INTERACTION",
        "Positive mean return on quiet-turnover days over 20d (quiet accumulation)",
        ("ret", "turnover"),
    ),
    CandidateSpec(
        "turnover_cv_60d",
        "PV_INTERACTION",
        "Negative 60d coefficient of variation of turnover (stable participation)",
        ("turnover",),
    ),
    CandidateSpec(
        "close_pos_in_range_20d",
        "PV_INTERACTION",
        "Negative 20d mean close position within intraday high-low range",
        ("high", "low", "close"),
    ),
    # --- F3: MONEY_FLOW (5) ---
    CandidateSpec(
        "mf_elg_net_ratio_20d",
        "MONEY_FLOW",
        "20d extra-large order net inflow divided by traded amount",
        ("buy_elg_amount", "sell_elg_amount", "amount"),
    ),
    CandidateSpec(
        "mf_smart_minus_retail_20d",
        "MONEY_FLOW",
        "20d institutional (ELG+LG) minus retail (SM) net inflow ratio",
        ("buy_elg_amount", "sell_elg_amount", "buy_lg_amount", "sell_lg_amount", "buy_sm_amount", "sell_sm_amount", "amount"),
    ),
    CandidateSpec(
        "mf_inflow_persistence_20d",
        "MONEY_FLOW",
        "20d fraction of days with positive net money inflow",
        ("net_mf_amount",),
    ),
    CandidateSpec(
        "mf_elg_accel_10_40d",
        "MONEY_FLOW",
        "10d minus 40d extra-large net inflow ratio (accumulation acceleration)",
        ("buy_elg_amount", "sell_elg_amount", "amount"),
    ),
    CandidateSpec(
        "mf_price_divergence_20d",
        "MONEY_FLOW",
        "Cross-sectional z-score of 20d ELG inflow minus 20d return (hidden buying)",
        ("buy_elg_amount", "sell_elg_amount", "amount", "close"),
    ),
    # --- F4: MARGIN_TRADING (4) ---
    CandidateSpec(
        "margin_net_buy_20d",
        "MARGIN_TRADING",
        "20d net financing buy (rzmre - rzche) scaled by total market cap",
        ("rzmre", "rzche", "total_mv"),
    ),
    CandidateSpec(
        "margin_bal_chg_20d",
        "MARGIN_TRADING",
        "20d financing balance growth rate",
        ("rzye",),
    ),
    CandidateSpec(
        "margin_crowding_rev_60d",
        "MARGIN_TRADING",
        "Negative financing balance to market cap ratio (low leverage crowding)",
        ("rzye", "total_mv"),
    ),
    CandidateSpec(
        "short_to_margin_ratio_20d",
        "MARGIN_TRADING",
        "Negative 20d shorting-to-financing balance ratio (low short pressure)",
        ("rqye", "rzye"),
    ),
    # --- F5: PIT_FUNDAMENTAL (5) ---
    CandidateSpec(
        "pit_roe_quality",
        "PIT_FUNDAMENTAL",
        "Point-in-time ROE quality (strict ann_date alignment)",
        ("roe_pit",),
    ),
    CandidateSpec(
        "pit_cash_quality",
        "PIT_FUNDAMENTAL",
        "Point-in-time operating cashflow to operating profit ratio",
        ("ocf_to_op_pit",),
    ),
    CandidateSpec(
        "pit_low_accrual",
        "PIT_FUNDAMENTAL",
        "Negative PIT accrual ratio (Sloan earnings quality)",
        ("accrual_pit",),
    ),
    CandidateSpec(
        "pit_margin_expansion",
        "PIT_FUNDAMENTAL",
        "Point-in-time gross profit margin level",
        ("gross_margin_pit",),
    ),
    CandidateSpec(
        "pit_holder_concentration",
        "PIT_FUNDAMENTAL",
        "Negative PIT shareholder count QoQ change (chip concentration)",
        ("holder_num_chg_pit",),
    ),
    # --- F6: EVENT_CLUSTER (4) ---
    CandidateSpec(
        "event_forecast_pead",
        "EVENT_CLUSTER",
        "Point-in-time performance forecast surprise (PEAD, ann_date <= t)",
        ("forecast_surprise_pit",),
    ),
    CandidateSpec(
        "event_repurchase_yield",
        "EVENT_CLUSTER",
        "Trailing 180d announced share repurchase yield (ann_date <= t)",
        ("repurchase_yield_pit",),
    ),
    CandidateSpec(
        "event_low_unlock_overhang",
        "EVENT_CLUSTER",
        "Negative upcoming 30d restricted share unlock overhang ratio",
        ("unlock_overhang_pit",),
    ),
    CandidateSpec(
        "cluster_rel_mom_60d",
        "EVENT_CLUSTER",
        "60d return minus contemporaneous v9.1 Ward cluster median 60d return",
        ("close", "cluster_labels"),
    ),
)

CANDIDATE_SPEC_MAP: dict[str, CandidateSpec] = {s.factor_id: s for s in CANDIDATE_SPECS}


def _safe_div(num: pd.DataFrame, den: pd.DataFrame, eps: float = 1e-12) -> pd.DataFrame:
    return num / den.where(den.abs() > eps)


def _cs_zscore(df: pd.DataFrame) -> pd.DataFrame:
    mean = df.mean(axis=1)
    std = df.std(axis=1, ddof=1).replace(0.0, np.nan)
    return df.sub(mean, axis=0).div(std, axis=0)


def compute_v91_core_factors(bundle: MarketDataBundle) -> dict[str, pd.DataFrame]:
    """Compute the 8 baseline v9.1 core factors for orthogonality deduplication."""
    core: dict[str, pd.DataFrame] = {}
    close = bundle.close
    ret = bundle.ret

    if bundle.pe_ttm is not None:
        core["ep_ttm"] = (1.0 / bundle.pe_ttm.where(bundle.pe_ttm > 0.0)).fillna(0.0)
    if bundle.pb_ratio is not None:
        core["bp_val"] = (1.0 / bundle.pb_ratio.where(bundle.pb_ratio > 0.0)).fillna(0.0)
    if bundle.dv_ttm is not None:
        core["div_yield"] = bundle.dv_ttm.fillna(0.0)

    core["low_vol_20d"] = -ret.rolling(20, min_periods=15).std()
    ret_60d = close / close.shift(60) - 1.0
    vol_60d = ret.rolling(60, min_periods=40).std().replace(0.0, np.nan)
    core["smooth_mom_60d"] = ret_60d / vol_60d
    core["rev_20d"] = -(close / close.shift(20) - 1.0)

    if bundle.turnover is not None:
        core["low_to_20d"] = -bundle.turnover.rolling(20, min_periods=15).mean()
        core["pv_corr_20d"] = -ret.rolling(20, min_periods=15).corr(bundle.turnover)

    return core


def _compute_cluster_relative_momentum(
    close: pd.DataFrame,
    cluster_labels: pd.DataFrame,
    lookback: int = 60,
) -> pd.DataFrame:
    """Compute stock 60d return minus contemporaneous causal Ward cluster median."""
    mom60 = close / close.shift(lookback) - 1.0
    aligned_labels = cluster_labels.reindex(index=mom60.index, columns=mom60.columns).ffill()
    out = pd.DataFrame(np.nan, index=mom60.index, columns=mom60.columns, dtype=np.float64)

    for dt in mom60.index:
        m_row = mom60.loc[dt]
        c_row = aligned_labels.loc[dt]
        valid = m_row.notna() & c_row.notna()
        if valid.sum() < 5:
            continue
        sub_m = m_row[valid]
        sub_c = c_row[valid]
        med_by_c = sub_m.groupby(sub_c).transform("median")
        out.loc[dt, valid] = sub_m - med_by_c
    return out


def compute_candidate_factors(
    bundle: MarketDataBundle,
    families: Sequence[str] | None = None,
    factor_ids: Sequence[str] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Compute all eligible strictly causal candidate factors from ``bundle``.

    Returns
    -------
    factors : dict[str, pd.DataFrame]
        Computed factor panels (date x symbol) for all specs whose required
        fields are present in ``bundle``.
    skipped : dict[str, str]
        Mapping of skipped ``factor_id -> reason`` (missing optional tables).
    """
    allowed_families = {f.upper() for f in families} if families else None
    allowed_ids = set(factor_ids) if factor_ids else None

    factors: dict[str, pd.DataFrame] = {}
    skipped: dict[str, str] = {}

    close = bundle.close
    ret = bundle.ret
    open_w = bundle.open
    high_w = bundle.high
    low_w = bundle.low
    amt_w = bundle.amount
    to_w = bundle.turnover

    # Lazy shared intermediates
    intraday_ret = _safe_div(close, open_w) - 1.0 if (open_w is not None) else None
    overnight_ret = _safe_div(open_w, close.shift(1)) - 1.0 if (open_w is not None) else None
    amihud_daily = _safe_div(ret.abs(), amt_w.where(amt_w > 0.0)) if (amt_w is not None) else None

    for spec in CANDIDATE_SPECS:
        if allowed_families is not None and spec.family not in allowed_families:
            continue
        if allowed_ids is not None and spec.factor_id not in allowed_ids:
            continue
        if not bundle.has_fields(spec.required_fields):
            missing = [f for f in spec.required_fields if not bundle.has_fields((f,))]
            skipped[spec.factor_id] = f"missing_fields:{','.join(missing)}"
            continue

        fid = spec.factor_id
        if fid == "overnight_minus_intraday_20d":
            assert overnight_ret is not None and intraday_ret is not None
            factors[fid] = (
                overnight_ret.rolling(20, min_periods=12).sum()
                - intraday_ret.rolling(20, min_periods=12).sum()
            )
        elif fid == "intraday_rev_clean_20d":
            assert intraday_ret is not None
            factors[fid] = -intraday_ret.rolling(20, min_periods=12).sum()
        elif fid == "amihud_illiq_20d":
            assert amihud_daily is not None
            factors[fid] = -np.log1p(amihud_daily.rolling(20, min_periods=12).mean().clip(lower=0.0) * 1e8)
        elif fid == "amihud_elasticity_60d":
            assert amihud_daily is not None
            a20 = amihud_daily.rolling(20, min_periods=12).mean()
            a60 = amihud_daily.rolling(60, min_periods=35).mean()
            factors[fid] = -np.log(_safe_div(a20 + 1e-12, a60 + 1e-12).clip(lower=1e-4, upper=1e4))
        elif fid == "vol_of_vol_60d":
            v10 = ret.rolling(10, min_periods=7).std()
            factors[fid] = -v10.rolling(60, min_periods=35).std()
        elif fid == "downside_semi_vol_ratio_60d":
            neg_sq = (ret.clip(upper=0.0) ** 2).rolling(60, min_periods=35).mean()
            tot_sq = (ret ** 2).rolling(60, min_periods=35).mean()
            factors[fid] = -np.sqrt(_safe_div(neg_sq, tot_sq).clip(lower=0.0, upper=1.0))
        elif fid == "tail_skew_60d":
            factors[fid] = -ret.rolling(60, min_periods=35).skew()
        elif fid == "range_efficiency_20d":
            assert open_w is not None and high_w is not None and low_w is not None
            eff = _safe_div((close - open_w).abs(), (high_w - low_w).clip(lower=1e-8)).clip(0.0, 1.0)
            mom20_sign = np.sign(close / close.shift(20) - 1.0)
            factors[fid] = eff.rolling(20, min_periods=12).mean() * mom20_sign
        elif fid == "high_vol_ret_divergence_20d":
            assert to_w is not None
            to_med = to_w.rolling(20, min_periods=12).median()
            hi_ret = ret.where(to_w > to_med, 0.0)
            factors[fid] = -hi_ret.rolling(20, min_periods=12).mean()
        elif fid == "low_vol_drift_20d":
            assert to_w is not None
            to_med = to_w.rolling(20, min_periods=12).median()
            lo_ret = ret.where(to_w <= to_med, 0.0)
            factors[fid] = lo_ret.rolling(20, min_periods=12).mean()
        elif fid == "turnover_cv_60d":
            assert to_w is not None
            to_mean = to_w.rolling(60, min_periods=35).mean()
            to_std = to_w.rolling(60, min_periods=35).std()
            factors[fid] = -_safe_div(to_std, to_mean)
        elif fid == "close_pos_in_range_20d":
            assert high_w is not None and low_w is not None
            cpr = _safe_div(close - low_w, (high_w - low_w).clip(lower=1e-8)).clip(0.0, 1.0)
            factors[fid] = -cpr.rolling(20, min_periods=12).mean()
        elif fid == "mf_elg_net_ratio_20d":
            assert bundle.buy_elg_amount is not None and bundle.sell_elg_amount is not None and amt_w is not None
            elg_net = _safe_div(bundle.buy_elg_amount - bundle.sell_elg_amount, amt_w.where(amt_w > 0.0))
            factors[fid] = elg_net.rolling(20, min_periods=12).mean()
        elif fid == "mf_smart_minus_retail_20d":
            assert (
                bundle.buy_elg_amount is not None
                and bundle.sell_elg_amount is not None
                and bundle.buy_lg_amount is not None
                and bundle.sell_lg_amount is not None
                and bundle.buy_sm_amount is not None
                and bundle.sell_sm_amount is not None
                and amt_w is not None
            )
            smart = (bundle.buy_elg_amount - bundle.sell_elg_amount) + (bundle.buy_lg_amount - bundle.sell_lg_amount)
            retail = bundle.buy_sm_amount - bundle.sell_sm_amount
            factors[fid] = _safe_div(smart - retail, amt_w.where(amt_w > 0.0)).rolling(20, min_periods=12).mean()
        elif fid == "mf_inflow_persistence_20d":
            assert bundle.net_mf_amount is not None
            pos = (bundle.net_mf_amount > 0.0).astype(np.float64).where(bundle.net_mf_amount.notna())
            factors[fid] = pos.rolling(20, min_periods=12).mean()
        elif fid == "mf_elg_accel_10_40d":
            assert bundle.buy_elg_amount is not None and bundle.sell_elg_amount is not None and amt_w is not None
            elg_net = _safe_div(bundle.buy_elg_amount - bundle.sell_elg_amount, amt_w.where(amt_w > 0.0))
            factors[fid] = elg_net.rolling(10, min_periods=7).mean() - elg_net.rolling(40, min_periods=25).mean()
        elif fid == "mf_price_divergence_20d":
            assert bundle.buy_elg_amount is not None and bundle.sell_elg_amount is not None and amt_w is not None
            elg_net = _safe_div(bundle.buy_elg_amount - bundle.sell_elg_amount, amt_w.where(amt_w > 0.0)).rolling(20, min_periods=12).mean()
            ret20 = close / close.shift(20) - 1.0
            factors[fid] = _cs_zscore(elg_net) - _cs_zscore(ret20)
        elif fid == "margin_net_buy_20d":
            assert bundle.rzmre is not None and bundle.rzche is not None and bundle.total_mv is not None
            factors[fid] = _safe_div(bundle.rzmre - bundle.rzche, bundle.total_mv.where(bundle.total_mv > 0.0)).rolling(20, min_periods=12).mean()
        elif fid == "margin_bal_chg_20d":
            assert bundle.rzye is not None
            factors[fid] = _safe_div(bundle.rzye, bundle.rzye.shift(20)) - 1.0
        elif fid == "margin_crowding_rev_60d":
            assert bundle.rzye is not None and bundle.total_mv is not None
            factors[fid] = -_safe_div(bundle.rzye, bundle.total_mv.where(bundle.total_mv > 0.0)).rolling(20, min_periods=10).mean()
        elif fid == "short_to_margin_ratio_20d":
            assert bundle.rqye is not None and bundle.rzye is not None
            factors[fid] = -_safe_div(bundle.rqye, bundle.rzye.where(bundle.rzye > 0.0)).rolling(20, min_periods=10).mean()
        elif fid == "pit_roe_quality":
            assert bundle.roe_pit is not None
            factors[fid] = bundle.roe_pit.astype(np.float64)
        elif fid == "pit_cash_quality":
            assert bundle.ocf_to_op_pit is not None
            factors[fid] = bundle.ocf_to_op_pit.astype(np.float64)
        elif fid == "pit_low_accrual":
            assert bundle.accrual_pit is not None
            factors[fid] = -bundle.accrual_pit.astype(np.float64)
        elif fid == "pit_margin_expansion":
            assert bundle.gross_margin_pit is not None
            factors[fid] = bundle.gross_margin_pit.astype(np.float64)
        elif fid == "pit_holder_concentration":
            assert bundle.holder_num_chg_pit is not None
            factors[fid] = -bundle.holder_num_chg_pit.astype(np.float64)
        elif fid == "event_forecast_pead":
            assert bundle.forecast_surprise_pit is not None
            factors[fid] = bundle.forecast_surprise_pit.astype(np.float64)
        elif fid == "event_repurchase_yield":
            assert bundle.repurchase_yield_pit is not None
            factors[fid] = bundle.repurchase_yield_pit.astype(np.float64)
        elif fid == "event_low_unlock_overhang":
            assert bundle.unlock_overhang_pit is not None
            factors[fid] = -bundle.unlock_overhang_pit.astype(np.float64)
        elif fid == "cluster_rel_mom_60d":
            assert bundle.cluster_labels is not None
            factors[fid] = _compute_cluster_relative_momentum(close, bundle.cluster_labels, lookback=60)

    return factors, skipped
