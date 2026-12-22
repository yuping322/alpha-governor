"""Zero-RNG deterministic synthetic fixtures for Alpha-Governor v11.0 test suites."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_governor.clustering import META_HIGH_VOL, META_LOW_VOL, UNCLUSTERED_LABEL


def make_synthetic_returns(
    n_days: int = 140,
    n_groups: int = 4,
    per_group: int = 8,
    start_date: str = "2025-01-02",
) -> pd.DataFrame:
    """Zero-RNG latent-cluster daily returns with orthogonal group drivers & vol tiers."""
    dates = pd.bdate_range(start_date, periods=n_days)
    t = np.arange(n_days, dtype=np.float64)
    mkt = 0.010 * np.sin(0.09 * t) + 0.005 * np.cos(0.17 * t)
    group_freqs = [0.23, 0.37, 0.53, 0.71, 0.89, 1.07]

    cols: dict[str, np.ndarray] = {}
    for g in range(n_groups):
        freq = group_freqs[g % len(group_freqs)]
        vol_scale = 0.008 + 0.006 * g
        latent = vol_scale * np.sin(freq * t + 0.4 * g)
        for j in range(per_group):
            sym = f"S{g:02d}_{j:02d}"
            beta = 0.80 + 0.04 * j
            idio = 0.002 * np.cos(1.31 * t + 0.7 * j + 1.9 * g)
            cols[sym] = beta * mkt + 0.90 * latent + idio

    return pd.DataFrame(cols, index=dates, dtype=np.float64)


def make_factor_excess_history(
    factors: Sequence[str],
    n_periods: int = 30,
    step_days: int = 20,
) -> tuple[list[int], pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Zero-RNG causal factor long/veto excess history + LOW/HIGH vol meta-cluster dfs."""
    signal_days = [i * step_days for i in range(n_periods)]
    p_idx = np.arange(n_periods, dtype=np.float64)[:, None]
    f_idx = np.arange(len(factors), dtype=np.float64)[None, :]

    drift = np.linspace(0.024, 0.002, len(factors))[None, :]
    wave_l = 0.016 * np.sin(0.55 * p_idx + 1.1 * f_idx)
    wave_v = 0.014 * np.cos(0.49 * p_idx + 0.9 * f_idx)

    long_ex = pd.DataFrame(drift + wave_l, columns=list(factors), dtype=np.float64)
    veto_ex = pd.DataFrame(drift * 1.1 + wave_v, columns=list(factors), dtype=np.float64)
    meta_long = {
        META_LOW_VOL: pd.DataFrame(drift * 1.2 + 0.012 * np.sin(0.51 * p_idx + 0.8 * f_idx), columns=list(factors)),
        META_HIGH_VOL: pd.DataFrame(drift * 0.6 + 0.020 * np.cos(0.63 * p_idx + 1.3 * f_idx), columns=list(factors)),
    }
    meta_veto = {
        META_LOW_VOL: veto_ex.copy(),
        META_HIGH_VOL: veto_ex.copy(),
    }
    return signal_days, long_ex, veto_ex, meta_long, meta_veto


def make_cross_section_inputs(
    n_stocks: int = 60,
    n_industries: int = 6,
    n_thematic_cluster: int = 20,
    n_unclustered: int = 0,
) -> tuple[list[str], dict[str, str], dict[str, str], pd.Series, pd.Series, pd.Series]:
    """Build deterministic cross-section stressing dual industry + cluster + unclustered caps."""
    symbols = [f"STK{i:02d}" for i in range(n_stocks)]
    base_scores = pd.Series(np.linspace(1.0, 0.01, n_stocks), index=symbols, dtype=np.float64)
    ind_map = {s: f"IND_{i % n_industries}" for i, s in enumerate(symbols)}

    clu_map: dict[str, str] = {}
    for i, s in enumerate(symbols):
        if i < n_unclustered:
            clu_map[s] = UNCLUSTERED_LABEL
        elif i < n_unclustered + n_thematic_cluster:
            clu_map[s] = "C00"
        else:
            clu_map[s] = f"C{1 + (i % 5):02d}"

    tradable = pd.Series(True, index=symbols, dtype=bool)
    mv = pd.Series(
        [1e12 if i < n_thematic_cluster + n_unclustered else 2e10 for i in range(n_stocks)],
        index=symbols,
        dtype=np.float64,
    )
    return symbols, ind_map, clu_map, tradable, mv, base_scores
