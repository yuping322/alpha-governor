"""Point-in-time (PIT) data snapshot and leak-free forward return utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _validate_and_normalize_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Validate (date, symbol) MultiIndex and return a sorted copy."""
    if not isinstance(panel, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(panel).__name__}")
    if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
        raise ValueError("Panel must have a 2-level MultiIndex of (date, symbol).")

    df = panel.copy()
    level_names = list(df.index.names)
    if level_names != ["date", "symbol"]:
        if set(level_names) == {"date", "symbol"}:
            df = df.swaplevel("date", "symbol")
        else:
            df.index = df.index.set_names(["date", "symbol"])

    date_level = pd.to_datetime(df.index.get_level_values("date"))
    symbol_level = df.index.get_level_values("symbol").astype(str)
    df.index = pd.MultiIndex.from_arrays(
        [date_level, symbol_level], names=["date", "symbol"]
    )
    if not df.index.is_monotonic_increasing:
        df = df.sort_index(level=["date", "symbol"])
    return df


class DataSnapshot:
    """Point-in-time wrapper around a sorted (date, symbol) MultiIndex panel."""

    def __init__(self, panel: pd.DataFrame) -> None:
        self._panel: pd.DataFrame = _validate_and_normalize_panel(panel)
        self._dates: pd.DatetimeIndex = pd.DatetimeIndex(
            self._panel.index.get_level_values("date").unique()
        ).sort_values()
        self._symbols: pd.Index = pd.Index(
            self._panel.index.get_level_values("symbol").unique()
        ).sort_values()

    @property
    def panel(self) -> pd.DataFrame:
        """Full underlying sorted panel (read-only view recommended)."""
        return self._panel

    @property
    def dates(self) -> pd.DatetimeIndex:
        """Sorted unique trading dates in the snapshot."""
        return self._dates

    @property
    def symbols(self) -> pd.Index:
        """Sorted unique symbols in the snapshot."""
        return self._symbols

    def __len__(self) -> int:
        return len(self._panel)

    def slice_asof(self, asof_date: pd.Timestamp) -> pd.DataFrame:
        """Return all rows with date <= asof_date (strict zero lookahead)."""
        ts = pd.Timestamp(asof_date)
        mask = self._panel.index.get_level_values("date") <= ts
        return self._panel.loc[mask].copy()

    def get_tradable_mask(self, asof_date: pd.Timestamp) -> pd.Series:
        """Return boolean tradable mask indexed by symbol as of `asof_date`.

        A symbol is tradable iff `is_tradable == True` and `forensics_gate != 'VETO'`.
        If `asof_date` is not an exact trading date, uses the latest available
        trading date <= `asof_date` (PIT as-of semantics).
        """
        ts = pd.Timestamp(asof_date)
        eligible_dates = self._dates[self._dates <= ts]
        if len(eligible_dates) == 0:
            return pd.Series(dtype=bool, name="is_tradable")

        effective_date = eligible_dates[-1]
        cross_section = self._panel.xs(effective_date, level="date")

        if "is_tradable" not in cross_section.columns:
            raise KeyError("Panel is missing required column 'is_tradable'.")
        if "forensics_gate" not in cross_section.columns:
            raise KeyError("Panel is missing required column 'forensics_gate'.")

        tradable = cross_section["is_tradable"].fillna(False).astype(bool)
        not_vetoed = (
            cross_section["forensics_gate"].fillna("").astype(str).str.upper()
            != "VETO"
        )
        mask = (tradable & not_vetoed).rename("is_tradable")
        return mask


def compute_forward_returns(
    panel: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 3, 5, 20),
) -> pd.DataFrame:
    """Compute per-symbol forward close-to-close returns `fwd_ret_{h}d`.

    Formula: `close.shift(-h) / close - 1` computed independently per symbol.
    """
    if not horizons:
        raise ValueError("horizons must be a non-empty tuple of positive integers.")
    for h in horizons:
        if not isinstance(h, int) or h <= 0:
            raise ValueError(f"All horizons must be positive integers, got {h!r}.")

    df = _validate_and_normalize_panel(panel)
    if "close" not in df.columns:
        raise KeyError("Panel is missing required column 'close'.")

    close = df["close"].astype(float)
    grouped_close = close.groupby(level="symbol")

    fwd_cols: dict[str, pd.Series] = {}
    for h in horizons:
        future_close = grouped_close.shift(-h)
        ret = (future_close / close) - 1.0
        ret = ret.replace([np.inf, -np.inf], np.nan)
        fwd_cols[f"fwd_ret_{h}d"] = ret

    return pd.DataFrame(fwd_cols, index=df.index)


def slice_known_forward_returns(
    fwd_df: pd.DataFrame,
    asof_date: pd.Timestamp,
    horizon: int,
) -> pd.DataFrame:
    """Expose only rows whose `horizon`-day forward return realized on or before `asof_date`.

    For each symbol, the target realization date of a row at date `d_t` is the
    date `d_{t + horizon}` (the `horizon`-th subsequent trading date for that symbol).
    Only rows with `realization_date <= asof_date` are returned, strictly preventing
    label leakage.
    """
    if not isinstance(horizon, int) or horizon <= 0:
        raise ValueError(f"horizon must be a positive integer, got {horizon!r}.")

    df = _validate_and_normalize_panel(fwd_df)
    ts = pd.Timestamp(asof_date)

    dates_series = pd.Series(
        df.index.get_level_values("date"),
        index=df.index,
        name="date",
    )
    realization_dates = dates_series.groupby(level="symbol").shift(-horizon)
    known_mask = realization_dates.notna() & (realization_dates <= ts)

    col_name = f"fwd_ret_{horizon}d"
    if col_name in df.columns:
        return df.loc[known_mask, [col_name]].copy()
    return df.loc[known_mask].copy()
