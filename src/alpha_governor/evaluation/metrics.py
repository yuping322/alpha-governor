"""Multi-horizon cross-sectional factor evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

_MIN_CROSS_SECTION_OBS = 3
_RESIDUAL_TOL = 1e-10


def _resolve_date_level(index: pd.Index) -> str | int:
    """Identify the date level name or positional index for a MultiIndex."""
    if isinstance(index, pd.MultiIndex):
        for candidate in ("date", "trade_date", "datetime", "asof_date"):
            if candidate in index.names:
                return candidate
        return 0
    raise ValueError(
        "Expected a MultiIndex with (date, asset) levels for cross-sectional evaluation."
    )


def _spearman_corr_1d(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman rank correlation for two 1D finite arrays without warnings."""
    if x.size < _MIN_CROSS_SECTION_OBS:
        return float("nan")
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=np.float64)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=np.float64)
    rx_centered = rx - rx.mean()
    ry_centered = ry - ry.mean()
    denom = np.sqrt(np.dot(rx_centered, rx_centered) * np.dot(ry_centered, ry_centered))
    if denom <= 0.0 or not np.isfinite(denom):
        return float("nan")
    return float(np.dot(rx_centered, ry_centered) / denom)


def compute_daily_rank_ic(
    factor_series: pd.Series,
    fwd_ret: pd.Series,
) -> pd.Series:
    """Compute cross-sectional Spearman rank IC per date.

    Parameters
    ----------
    factor_series : pd.Series
        Factor exposure series indexed by ``(date, asset)`` MultiIndex.
    fwd_ret : pd.Series
        Forward return series indexed by ``(date, asset)`` MultiIndex.

    Returns
    -------
    pd.Series
        Daily Spearman rank IC series indexed by sorted dates, named ``"rank_ic"``.
    """
    if factor_series.empty or fwd_ret.empty:
        return pd.Series(dtype=np.float64, name="rank_ic")

    aligned = pd.concat(
        [factor_series.rename("factor"), fwd_ret.rename("fwd_ret")],
        axis=1,
        join="inner",
    ).dropna()

    if aligned.empty:
        return pd.Series(dtype=np.float64, name="rank_ic")

    date_level = _resolve_date_level(aligned.index)
    ic_by_date: dict[object, float] = {}
    for dt, grp in aligned.groupby(level=date_level, sort=True):
        x = grp["factor"].to_numpy(dtype=np.float64)
        y = grp["fwd_ret"].to_numpy(dtype=np.float64)
        ic_by_date[dt] = _spearman_corr_1d(x, y)

    return pd.Series(ic_by_date, dtype=np.float64, name="rank_ic")


def _compute_factor_autocorr_1d(factor_series: pd.Series, date_level: str | int) -> float:
    """Compute average 1-day cross-sectional rank autocorrelation (turnover proxy)."""
    if factor_series.empty:
        return float("nan")

    other_level = (
        1
        if date_level == 0
        else (
            0
            if date_level == 1
            else next(
                (i for i, n in enumerate(factor_series.index.names) if n != date_level),
                1,
            )
        )
    )
    wide = factor_series.unstack(level=other_level).sort_index()
    if wide.shape[0] < 2:
        return float("nan")

    # Cross-sectional rank per date, then correlate consecutive days on shared valid assets.
    corrs: list[float] = []
    values = wide.to_numpy(dtype=np.float64)
    for t in range(1, values.shape[0]):
        prev_row = values[t - 1]
        curr_row = values[t]
        valid = np.isfinite(prev_row) & np.isfinite(curr_row)
        if int(valid.sum()) < _MIN_CROSS_SECTION_OBS:
            continue
        c = _spearman_corr_1d(prev_row[valid], curr_row[valid])
        if np.isfinite(c):
            corrs.append(c)

    return float(np.mean(corrs)) if corrs else float("nan")


def evaluate_factor_window(
    factor_df: pd.DataFrame,
    fwd_ret: pd.Series,
    window: int = 60,
    half_life: int = 30,
) -> pd.DataFrame:
    """Evaluate factor predictive quality and stability over a trailing window.

    Parameters
    ----------
    factor_df : pd.DataFrame
        Factor matrix indexed by ``(date, asset)`` MultiIndex with factor columns.
    fwd_ret : pd.Series
        Forward return series indexed by ``(date, asset)`` MultiIndex.
    window : int, default 60
        Number of most recent trading dates to include in the evaluation window.
    half_life : int, default 30
        Half-life in trading days for exponentially weighted ICIR (``ewm_icir``).

    Returns
    -------
    pd.DataFrame
        Per-factor metrics indexed by factor name with columns:
        ``mean_ic``, ``ic_std``, ``icir``, ``ewm_icir``, ``ic_pos_ratio``,
        ``decay_slope``, and ``autocorr_1d``.
    """
    metric_cols = [
        "mean_ic",
        "ic_std",
        "icir",
        "ewm_icir",
        "ic_pos_ratio",
        "decay_slope",
        "autocorr_1d",
    ]
    if factor_df.empty:
        return pd.DataFrame(columns=metric_cols, dtype=np.float64)
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")
    if half_life <= 0:
        raise ValueError(f"half_life must be positive, got {half_life}")

    date_level = _resolve_date_level(factor_df.index)
    all_dates = factor_df.index.get_level_values(date_level).unique().sort_values()
    if len(all_dates) > window:
        window_dates = all_dates[-window:]
        date_mask = factor_df.index.get_level_values(date_level).isin(window_dates)
        factor_win = factor_df.loc[date_mask]
    else:
        window_dates = all_dates
        factor_win = factor_df

    fwd_date_level = _resolve_date_level(fwd_ret.index)
    fwd_win = fwd_ret.loc[fwd_ret.index.get_level_values(fwd_date_level).isin(window_dates)]

    rows: dict[str, dict[str, float]] = {}
    for col in factor_win.columns:
        series = factor_win[col]
        ic_series = compute_daily_rank_ic(series, fwd_win).dropna()

        if ic_series.empty:
            rows[col] = {k: float("nan") for k in metric_cols}
            rows[col]["autocorr_1d"] = _compute_factor_autocorr_1d(series, date_level)
            continue

        mean_ic = float(ic_series.mean())
        ic_std = float(ic_series.std(ddof=1)) if len(ic_series) >= 2 else float("nan")
        icir = (
            float(mean_ic / ic_std)
            if np.isfinite(ic_std) and ic_std > 0.0
            else float("nan")
        )

        if len(ic_series) >= 2:
            ewm = ic_series.ewm(halflife=half_life, adjust=True)
            ewm_mean = float(ewm.mean().iloc[-1])
            ewm_std = float(ewm.std(bias=False).iloc[-1])
            ewm_icir = (
                float(ewm_mean / ewm_std)
                if np.isfinite(ewm_std) and ewm_std > 0.0
                else float("nan")
            )
        else:
            ewm_icir = float("nan")

        ic_pos_ratio = float((ic_series > 0.0).mean())

        if len(ic_series) > 20:
            recent_20 = ic_series.iloc[-20:]
            prior_40 = ic_series.iloc[-60:-20]
            decay_slope = float(recent_20.mean() - prior_40.mean())
        else:
            decay_slope = float("nan")

        autocorr_1d = _compute_factor_autocorr_1d(series, date_level)

        rows[col] = {
            "mean_ic": mean_ic,
            "ic_std": ic_std,
            "icir": icir,
            "ewm_icir": ewm_icir,
            "ic_pos_ratio": ic_pos_ratio,
            "decay_slope": decay_slope,
            "autocorr_1d": autocorr_1d,
        }

    result = pd.DataFrame.from_dict(rows, orient="index", columns=metric_cols)
    result.index.name = "factor"
    return result


def compute_marginal_ic(
    candidate: pd.Series,
    existing_df: pd.DataFrame,
    fwd_ret: pd.Series,
) -> float:
    """Compute mean daily cross-sectional OLS residual rank IC for incremental admission.

    On each date, the candidate factor is regressed cross-sectionally against an
    intercept and all valid columns of ``existing_df`` via OLS. The Spearman rank IC
    between the resulting orthogonalized residual and ``fwd_ret`` is averaged across
    dates.

    Parameters
    ----------
    candidate : pd.Series
        Candidate factor series indexed by ``(date, asset)`` MultiIndex.
    existing_df : pd.DataFrame
        Existing admitted factor matrix indexed by ``(date, asset)`` MultiIndex.
    fwd_ret : pd.Series
        Forward return series indexed by ``(date, asset)`` MultiIndex.

    Returns
    -------
    float
        Mean daily residual Spearman rank IC across valid dates (or ``nan`` if no
        valid dates exist).
    """
    if candidate.empty or fwd_ret.empty:
        return float("nan")

    if existing_df is None or existing_df.empty or existing_df.shape[1] == 0:
        ic_series = compute_daily_rank_ic(candidate, fwd_ret).dropna()
        return float(ic_series.mean()) if not ic_series.empty else float("nan")

    cand_col = "__candidate__"
    ret_col = "__fwd_ret__"
    combined = pd.concat(
        [
            candidate.rename(cand_col),
            fwd_ret.rename(ret_col),
            existing_df,
        ],
        axis=1,
        join="inner",
    )
    if combined.empty:
        return float("nan")

    existing_cols = list(existing_df.columns)
    date_level = _resolve_date_level(combined.index)

    daily_res_ics: list[float] = []
    for _, grp in combined.groupby(level=date_level, sort=True):
        sub = grp.dropna(subset=[cand_col, ret_col])
        if len(sub) < _MIN_CROSS_SECTION_OBS:
            continue

        # Keep existing factor columns that have at least one valid observation on this date.
        active_cols = [c for c in existing_cols if sub[c].notna().any()]
        if active_cols:
            sub = sub.dropna(subset=active_cols)

        n_obs = len(sub)
        n_features = len(active_cols)
        if n_obs < max(_MIN_CROSS_SECTION_OBS, n_features + 2):
            continue

        y = sub[cand_col].to_numpy(dtype=np.float64)
        r = sub[ret_col].to_numpy(dtype=np.float64)

        if n_features == 0:
            resid = y
        else:
            x_mat = sub[active_cols].to_numpy(dtype=np.float64)
            x_aug = np.column_stack([np.ones(n_obs, dtype=np.float64), x_mat])
            beta, *_ = np.linalg.lstsq(x_aug, y, rcond=None)
            resid = y - x_aug @ beta

            y_std = float(np.std(y))
            resid_std = float(np.std(resid))
            if resid_std <= _RESIDUAL_TOL * max(y_std, 1.0):
                # Candidate is collinear with existing factors on this date -> zero marginal alpha.
                daily_res_ics.append(0.0)
                continue

        ic_val = _spearman_corr_1d(resid, r)
        if np.isfinite(ic_val):
            daily_res_ics.append(ic_val)

    return float(np.mean(daily_res_ics)) if daily_res_ics else float("nan")
