"""Realistic synthetic A-share daily panel generator with regime-varying alpha."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _zscore(x: np.ndarray) -> np.ndarray:
    """Cross-sectional z-score with safe zero-variance handling."""
    mean = np.nanmean(x)
    std = np.nanstd(x)
    if not np.isfinite(std) or std < 1e-12:
        return np.zeros_like(x, dtype=float)
    z = (x - mean) / std
    return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)


def generate_synthetic_panel(
    n_stocks: int = 80,
    n_days: int = 420,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic synthetic A-share daily panel with MultiIndex (date, symbol).

    Embedded regime-varying alpha structure:
    - Regime 1 (first ~45% of days): short-term reversal (5d) and CPV
      (close-vwap / volume-price pressure) deliver strong alpha; momentum and
      northbound/quality trend signals are muted.
    - Regime 2 (remaining ~55% of days): short-term reversal and CPV decay
      sharply, while 20d momentum, quality (RFScore7/ROE), northbound inflows,
      and smart-money signals drive alpha.
    - Throughout both regimes: low-volatility, ROE (`roe_ttm`), and dividend
      yield (`dv_ttm`) provide steady, modest, low-turnover alpha.
    """
    if n_stocks <= 0 or n_days <= 0:
        raise ValueError("n_stocks and n_days must be positive integers.")

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start="2024-01-02", periods=n_days)

    # Realistic A-share tickers (split between Shanghai .SH and Shenzhen .SZ)
    symbols: list[str] = []
    for i in range(n_stocks):
        if i % 2 == 0:
            symbols.append(f"{600001 + i // 2:06d}.SH")
        else:
            symbols.append(f"{1 + i // 2:06d}.SZ")
    symbols = sorted(symbols)

    # Assign 10 industries (IND_01 .. IND_10)
    industries = np.array([f"IND_{(i % 10) + 1:02d}" for i in range(n_stocks)])
    industry_ids = np.array([i % 10 for i in range(n_stocks)], dtype=int)

    # Static / slowly-varying stock characteristics
    base_vol = rng.uniform(0.013, 0.030, size=n_stocks)  # daily idiosyncratic vol
    market_beta = rng.uniform(0.75, 1.30, size=n_stocks)
    float_shares = rng.lognormal(mean=19.8, sigma=0.7, size=n_stocks)  # ~100M-2B shares
    base_turnover = rng.uniform(0.010, 0.045, size=n_stocks)

    # Persistent latent quality & value traits
    latent_quality = rng.normal(0.0, 1.0, size=n_stocks)
    latent_value = rng.normal(0.0, 1.0, size=n_stocks)
    # Low-vol stocks lean slightly higher dividend & quality
    low_vol_trait = _zscore(-base_vol)

    # Pre-allocate (n_days, n_stocks) arrays
    open_arr = np.zeros((n_days, n_stocks), dtype=float)
    high_arr = np.zeros((n_days, n_stocks), dtype=float)
    low_arr = np.zeros((n_days, n_stocks), dtype=float)
    close_arr = np.zeros((n_days, n_stocks), dtype=float)
    vwap_arr = np.zeros((n_days, n_stocks), dtype=float)
    vol_arr = np.zeros((n_days, n_stocks), dtype=float)
    amt_arr = np.zeros((n_days, n_stocks), dtype=float)
    turn_arr = np.zeros((n_days, n_stocks), dtype=float)
    ret_arr = np.zeros((n_days, n_stocks), dtype=float)

    margin_arr = np.zeros((n_days, n_stocks), dtype=float)
    north_arr = np.zeros((n_days, n_stocks), dtype=float)
    roe_arr = np.zeros((n_days, n_stocks), dtype=float)
    ep_arr = np.zeros((n_days, n_stocks), dtype=float)
    dv_arr = np.zeros((n_days, n_stocks), dtype=float)
    rfscore_arr = np.zeros((n_days, n_stocks), dtype=float)
    dt_retail_arr = np.full((n_days, n_stocks), np.nan, dtype=float)
    gdhs_arr = np.zeros((n_days, n_stocks), dtype=float)
    smart_money_arr = np.zeros((n_days, n_stocks), dtype=float)

    tradable_arr = np.ones((n_days, n_stocks), dtype=bool)
    forensics_arr = np.full((n_days, n_stocks), "PASS", dtype=object)

    # Initialize state variables
    prev_close = rng.uniform(8.0, 75.0, size=n_stocks)
    margin_state = rng.uniform(120.0, 1800.0, size=n_stocks)  # RMB millions
    north_trend = rng.normal(0.0, 1.0, size=n_stocks)
    roe_state = np.clip(0.11 + 0.055 * latent_quality + 0.015 * low_vol_trait, -0.05, 0.32)
    ep_state = np.clip(0.045 + 0.022 * latent_value + 0.010 * latent_quality, 0.0, 0.14)
    dv_state = np.clip(0.022 + 0.012 * latent_value + 0.008 * low_vol_trait, 0.0, 0.065)
    rfscore_state = np.clip(
        np.round(4.0 + 1.4 * latent_quality + 0.5 * latent_value + rng.normal(0, 0.5, n_stocks)),
        0,
        7,
    )
    cpv_pressure_prev = np.zeros(n_stocks, dtype=float)
    smart_money_state = rng.normal(0.0, 0.012, size=n_stocks)
    gdhs_state = rng.normal(0.0, 0.02, size=n_stocks)

    # Sticky forensics_gate (~5% VETO, ~10% WARN, ~85% PASS)
    veto_mask = np.zeros(n_stocks, dtype=bool)
    warn_mask = np.zeros(n_stocks, dtype=bool)
    n_veto_init = max(1, int(round(0.05 * n_stocks)))
    n_warn_init = max(1, int(round(0.10 * n_stocks)))
    perm = rng.permutation(n_stocks)
    veto_mask[perm[:n_veto_init]] = True
    warn_mask[perm[n_veto_init : n_veto_init + n_warn_init]] = True

    # Smooth regime transition around 45% of sample
    t_switch = int(0.45 * n_days)

    for t in range(n_days):
        # Regime weights: w_reg1 high in Regime 1, w_reg2 high in Regime 2
        w_reg2 = 1.0 / (1.0 + np.exp(-(t - t_switch) / 6.0))
        w_reg1 = 1.0 - w_reg2

        # Quarterly fundamental refresh (~every 63 business days)
        if t > 0 and t % 63 == 0:
            latent_quality = 0.85 * latent_quality + np.sqrt(1 - 0.85**2) * rng.normal(0, 1, n_stocks)
            latent_value = 0.85 * latent_value + np.sqrt(1 - 0.85**2) * rng.normal(0, 1, n_stocks)
            roe_state = np.clip(
                0.11 + 0.055 * latent_quality + 0.015 * low_vol_trait + rng.normal(0, 0.008, n_stocks),
                -0.05,
                0.35,
            )
            ep_state = np.clip(
                0.045 + 0.022 * latent_value + 0.010 * latent_quality + rng.normal(0, 0.004, n_stocks),
                0.0,
                0.15,
            )
            dv_state = np.clip(
                0.022 + 0.012 * latent_value + 0.008 * low_vol_trait + rng.normal(0, 0.002, n_stocks),
                0.0,
                0.07,
            )
            rfscore_state = np.clip(
                np.round(4.0 + 1.4 * latent_quality + 0.5 * latent_value + rng.normal(0, 0.6, n_stocks)),
                0,
                7,
            )

        # Occasional forensics status transitions keeping ~5% VETO
        if t > 0 and t % 20 == 0:
            veto_indices = np.where(veto_mask)[0]
            non_veto_indices = np.where(~veto_mask)[0]
            if len(veto_indices) > 0 and len(non_veto_indices) > 0:
                drop_idx = rng.choice(veto_indices)
                add_idx = rng.choice(non_veto_indices)
                veto_mask[drop_idx] = False
                veto_mask[add_idx] = True
                warn_mask[add_idx] = False

        # Compute PIT lagged return signals (strictly using data up to t-1)
        if t >= 5:
            ret_5d = np.prod(1.0 + ret_arr[t - 5 : t], axis=0) - 1.0
        elif t >= 1:
            ret_5d = np.prod(1.0 + ret_arr[:t], axis=0) - 1.0
        else:
            ret_5d = np.zeros(n_stocks, dtype=float)

        if t >= 20:
            ret_20d = np.prod(1.0 + ret_arr[t - 20 : t], axis=0) - 1.0
        elif t >= 1:
            ret_20d = np.prod(1.0 + ret_arr[:t], axis=0) - 1.0
        else:
            ret_20d = np.zeros(n_stocks, dtype=float)

        if t >= 5:
            north_5d = np.mean(north_arr[t - 5 : t], axis=0)
        elif t >= 1:
            north_5d = np.mean(north_arr[:t], axis=0)
        else:
            north_5d = np.zeros(n_stocks, dtype=float)

        # Cross-sectional alpha components (all strictly known at t-1)
        rev_sig = -_zscore(ret_5d)
        cpv_sig = -_zscore(cpv_pressure_prev)
        mom_sig = _zscore(ret_20d)
        north_sig = _zscore(north_5d)
        qual_sig = 0.55 * _zscore(rfscore_state) + 0.45 * _zscore(roe_state)
        smart_sig = _zscore(smart_money_state)
        steady_sig = (
            0.40 * low_vol_trait
            + 0.30 * _zscore(roe_state)
            + 0.30 * _zscore(dv_state)
        )

        # Expected alpha for day t (calibrated for realistic A-share Rank ICs)
        alpha_t = (
            w_reg1 * (0.0018 * rev_sig + 0.0017 * cpv_sig)
            + w_reg2
            * (
                0.0009 * mom_sig
                + 0.0009 * north_sig
                + 0.0007 * qual_sig
                + 0.0005 * smart_sig
                - 0.0003 * rev_sig
            )
            + 0.00075 * steady_sig
        )

        # Market & industry shocks
        mkt_ret = rng.normal(0.0002, 0.011)
        ind_shocks = rng.normal(0.0, 0.007, size=10)
        idio_eps = rng.normal(0.0, base_vol)

        raw_ret = market_beta * mkt_ret + ind_shocks[industry_ids] + alpha_t + idio_eps
        daily_ret = np.clip(raw_ret, -0.10, 0.10)

        # Simulate ~1.5% random suspensions (zero return, not tradable)
        suspended = rng.random(n_stocks) < 0.015
        daily_ret = np.where(suspended, 0.0, daily_ret)

        close_t = prev_close * (1.0 + daily_ret)
        overnight_gap = np.where(suspended, 0.0, rng.normal(0.0, 0.004, size=n_stocks))
        open_t = np.clip(prev_close * (1.0 + overnight_gap), prev_close * 0.90, prev_close * 1.10)

        # Intraday high / low strictly bracketing open & close and within ±10% limits
        upper_wick = np.where(suspended, 0.0, np.abs(rng.normal(0.0, 0.008, size=n_stocks)))
        lower_wick = np.where(suspended, 0.0, np.abs(rng.normal(0.0, 0.008, size=n_stocks)))
        high_t = np.minimum(np.maximum(open_t, close_t) * (1.0 + upper_wick), prev_close * 1.10)
        low_t = np.maximum(np.minimum(open_t, close_t) * (1.0 - lower_wick), prev_close * 0.90)

        # VWAP strictly inside [low_t, high_t] with informative intraday close-vs-vwap structure
        mid_t = 0.25 * (open_t + high_t + low_t + close_t)
        vwap_tilt = rng.normal(0.0, 0.0035, size=n_stocks) * (high_t - low_t + 1e-6) / (mid_t + 1e-6)
        vwap_t = np.clip(mid_t * (1.0 + vwap_tilt), low_t, high_t)

        # Turnover, volume, and amount (amount == volume * vwap)
        activity_boost = 1.0 + 18.0 * np.abs(daily_ret)
        turn_t = np.clip(
            base_turnover * activity_boost * rng.lognormal(0.0, 0.35, size=n_stocks),
            0.001,
            0.25,
        )
        turn_t = np.where(suspended, 0.0, turn_t)
        vol_t = turn_t * float_shares
        amt_t = vol_t * vwap_t

        # Update CPV pressure proxy for next day (close-to-vwap divergence + volume-signed return)
        close_vs_vwap = (close_t - vwap_t) / np.maximum(vwap_t, 1e-6)
        vol_surprise = _zscore(np.log1p(turn_t / np.maximum(base_turnover, 1e-6)))
        cpv_pressure_prev = 0.65 * _zscore(close_vs_vwap) + 0.35 * (vol_surprise * np.sign(daily_ret))

        # Update flow, margin, chip concentration, and smart money columns
        north_trend = (
            0.90 * north_trend
            + 0.10 * (0.6 * latent_quality + 0.4 * _zscore(ret_20d))
            + rng.normal(0.0, 0.30, size=n_stocks)
        )
        north_t = 35.0 * north_trend + rng.normal(0.0, 22.0, size=n_stocks)

        margin_state = np.maximum(
            20.0,
            margin_state * (1.0 + 0.15 * daily_ret + rng.normal(0.0, 0.012, size=n_stocks)),
        )

        # gdhs_delta_5d: negative means shareholder count shrinking (chip concentration)
        gdhs_state = np.clip(
            0.75 * gdhs_state - 0.006 * _zscore(north_t) + rng.normal(0.0, 0.012, size=n_stocks),
            -0.12,
            0.12,
        )

        # smart_money_20d: institutional flow & quality-tilted smart money indicator
        smart_money_state = np.clip(
            0.88 * smart_money_state
            + 0.003 * _zscore(north_t)
            - 0.002 * _zscore(close_vs_vwap)
            + rng.normal(0.0, 0.004, size=n_stocks),
            -0.06,
            0.06,
        )

        # Sparse Dragon-Tiger retail net (~12% non-null, biased toward high |ret| / turnover days)
        event_score = _zscore(np.abs(daily_ret)) + 0.5 * _zscore(turn_t)
        prob_dt = 1.0 / (1.0 + np.exp(-(event_score - 2.35)))
        dt_trigger = rng.random(n_stocks) < np.clip(prob_dt * 0.92, 0.025, 0.52)
        dt_vals = rng.normal(0.0, 45.0, size=n_stocks) + 25.0 * np.sign(daily_ret)
        dt_retail_arr[t, dt_trigger] = dt_vals[dt_trigger]

        # Tradable flag: False if suspended or locked at ±9.8% limit
        limit_locked = np.abs(daily_ret) >= 0.098
        tradable_arr[t] = (~suspended) & (~limit_locked)

        # Forensics gate labels
        gate_t = np.where(veto_mask, "VETO", np.where(warn_mask, "WARN", "PASS"))
        forensics_arr[t] = gate_t

        # Record OHLCV & factor arrays
        open_arr[t] = open_t
        high_arr[t] = high_t
        low_arr[t] = low_t
        close_arr[t] = close_t
        vwap_arr[t] = vwap_t
        vol_arr[t] = vol_t
        amt_arr[t] = amt_t
        turn_arr[t] = turn_t
        ret_arr[t] = daily_ret

        margin_arr[t] = margin_state
        north_arr[t] = north_t
        roe_arr[t] = roe_state
        ep_arr[t] = ep_state
        dv_arr[t] = dv_state
        rfscore_arr[t] = rfscore_state
        gdhs_arr[t] = gdhs_state
        smart_money_arr[t] = smart_money_state

        prev_close = close_t

    index = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    industry_col = np.tile(industries, n_days)

    panel = pd.DataFrame(
        {
            "open": open_arr.ravel(),
            "high": high_arr.ravel(),
            "low": low_arr.ravel(),
            "close": close_arr.ravel(),
            "volume": vol_arr.ravel(),
            "amount": amt_arr.ravel(),
            "turnover_rate": turn_arr.ravel(),
            "vwap": vwap_arr.ravel(),
            "returns": ret_arr.ravel(),
            "industry": industry_col,
            "is_tradable": tradable_arr.ravel(),
            "forensics_gate": forensics_arr.ravel(),
            "margin_balance": margin_arr.ravel(),
            "north_net_inflow": north_arr.ravel(),
            "roe_ttm": roe_arr.ravel(),
            "ep_pos": ep_arr.ravel(),
            "dv_ttm": dv_arr.ravel(),
            "rfscore7": rfscore_arr.ravel(),
            "dt_retail_net": dt_retail_arr.ravel(),
            "gdhs_delta_5d": gdhs_arr.ravel(),
            "smart_money_20d": smart_money_arr.ravel(),
        },
        index=index,
    )
    return panel.sort_index(level=["date", "symbol"])
