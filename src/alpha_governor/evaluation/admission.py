"""Automated 5-criteria factor admission gate with deterministic circular-shift placebo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .metrics import _resolve_date_level, compute_daily_rank_ic


@dataclass(frozen=True)
class AdmissionConfig:
    """Hard admission thresholds for new factors entering the ACTIVE library."""

    min_abs_ic: float = 0.015
    min_icir: float = 0.15
    min_half_life_days: float = 5.0
    max_abs_corr: float = 0.65
    min_h1_h2_consistency: bool = True
    min_incremental_sharpe: float = 0.02
    max_placebo_p: float = 0.05
    placebo_shifts: int = 25
    min_dates: int = 40
    annualization_factor: float = 252.0


@dataclass(frozen=True)
class AdmissionResult:
    """Structured admission verdict for a single candidate factor."""

    factor_id: str
    passed: bool
    mean_ic: float
    icir: float
    half_life_days: float
    max_abs_corr: float
    h1_ic: float
    h2_ic: float
    h1_h2_consistent: bool
    incremental_sharpe: float
    placebo_p_value: float
    checks: dict[str, bool]
    reject_reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_id": self.factor_id,
            "passed": self.passed,
            "mean_ic": self.mean_ic,
            "icir": self.icir,
            "half_life_days": self.half_life_days,
            "max_abs_corr": self.max_abs_corr,
            "h1_ic": self.h1_ic,
            "h2_ic": self.h2_ic,
            "h1_h2_consistent": self.h1_h2_consistent,
            "incremental_sharpe": self.incremental_sharpe,
            "placebo_p_value": self.placebo_p_value,
            "checks": dict(self.checks),
            "reject_reasons": list(self.reject_reasons),
        }


from factor_evaluation import (
    circular_shift_placebo,
    factor_correlation_matrix,
    signal_quality,
    spearman_1d,
)


def _safe_spearman_corr(a: pd.Series, b: pd.Series) -> float:
    """Delegate Spearman correlation with finite pair filtering to ``factor_evaluation.spearman_1d``."""
    if len(a) < 5 or len(b) != len(a):
        return float("nan")
    arr_a = a.to_numpy(dtype=np.float64)
    arr_b = b.to_numpy(dtype=np.float64)
    mask = np.isfinite(arr_a) & np.isfinite(arr_b)
    if int(mask.sum()) < 5:
        return float("nan")
    val = spearman_1d(arr_a[mask], arr_b[mask])
    return float(val) if np.isfinite(val) else float("nan")


def _resolve_asset_level(index: pd.MultiIndex, date_level: int | str) -> int:
    if isinstance(date_level, int):
        return 1 - date_level
    names = list(index.names)
    return [i for i, nm in enumerate(names) if nm != date_level][0]


def estimate_signal_half_life(factor_series: pd.Series, max_lag: int = 20) -> float:
    """Estimate cross-sectional rank autocorrelation half-life via ``factor_evaluation.signal_quality``."""
    if factor_series.empty:
        return 0.0

    date_level = _resolve_date_level(factor_series.index)
    asset_level = _resolve_asset_level(factor_series.index, date_level)
    wide = factor_series.unstack(level=asset_level).sort_index()
    if len(wide) < 3 or wide.shape[1] == 0:
        return 0.0

    # Ensure daily tz-naive unique columns and sanitize +/-inf for signal_quality
    wide_clean = wide.replace([np.inf, -np.inf], np.nan)
    wide_clean.index = pd.date_range("2000-01-01", periods=len(wide), freq="D")
    wide_clean.columns = [str(c) for c in wide.columns]
    elig = pd.DataFrame(True, index=wide_clean.index, columns=wide_clean.columns)
    sq = signal_quality(wide_clean, eligible=elig, min_cross_section=5)
    rhos = sq["autocorr"].dropna()
    if rhos.empty:
        return 0.0
    rho1 = float(rhos.mean())
    if rho1 <= 0.0:
        return 0.0
    if rho1 >= 0.999:
        return float(max_lag * 5.0)
    return float(np.clip(-np.log(2.0) / np.log(rho1), 0.0, max_lag * 5.0))


def _daily_long_short_spread(
    scores: pd.Series,
    fwd_ret: pd.Series,
    quantile: float = 0.20,
) -> pd.Series:
    """Compute simple deterministic top-minus-bottom quantile return spread per date."""
    df = pd.DataFrame({"s": scores, "r": fwd_ret}).dropna()
    if df.empty:
        return pd.Series(dtype=np.float64)

    date_level = _resolve_date_level(df.index)
    spreads: dict[Any, float] = {}
    for dt, grp in df.groupby(level=date_level, sort=True):
        if len(grp) < 10:
            continue
        hi = grp["s"].quantile(1.0 - quantile)
        lo = grp["s"].quantile(quantile)
        top = grp.loc[grp["s"] >= hi, "r"].mean()
        bot = grp.loc[grp["s"] <= lo, "r"].mean()
        if np.isfinite(top) and np.isfinite(bot):
            spreads[dt] = float(top - bot)
    return pd.Series(spreads, dtype=np.float64).sort_index()


def _annualized_sharpe(ret_series: pd.Series, ann: float = 252.0) -> float:
    clean = ret_series.dropna()
    if len(clean) < 5:
        return 0.0
    sd = float(clean.std(ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float(clean.mean() / sd * np.sqrt(ann))


def _deterministic_circular_shift_placebo(
    candidate_series: pd.Series,
    forward_returns: pd.Series,
    obs_abs_ic: float,
    n_shifts: int = 25,
) -> float:
    """Delegate zero-RNG circular date-shift placebo to ``factor_evaluation.circular_shift_placebo``."""
    if obs_abs_ic <= 1e-12 or candidate_series.empty or forward_returns.empty:
        return 1.0

    date_level = _resolve_date_level(candidate_series.index)
    asset_level = _resolve_asset_level(candidate_series.index, date_level)
    c_wide = candidate_series.unstack(level=asset_level).sort_index()
    r_wide = forward_returns.unstack(level=asset_level).sort_index()
    common_dates = c_wide.index.intersection(r_wide.index).sort_values()
    common_assets = c_wide.columns.intersection(r_wide.columns)
    n_dates = len(common_dates)
    if n_dates < 12 or len(common_assets) < 5:
        return 1.0

    min_gap = max(2, min(5, n_dates // 8))
    res = circular_shift_placebo(
        c_wide.reindex(index=common_dates, columns=common_assets),
        r_wide.reindex(index=common_dates, columns=common_assets),
        n_shifts=n_shifts,
        min_shift=min_gap,
        min_cross_section=5,
        method="rank",
        observed_override=obs_abs_ic,
    )
    if not np.isfinite(res.p_value):
        return 1.0
    return float(res.p_value)


def evaluate_factor_admission(
    candidate_series: pd.Series,
    forward_returns: pd.Series,
    active_panel: pd.DataFrame | None = None,
    active_combined_score: pd.Series | None = None,
    config: AdmissionConfig | None = None,
    factor_id: str | None = None,
) -> AdmissionResult:
    """Run all 5 hard admission checks + deterministic circular-shift placebo."""
    cfg = config or AdmissionConfig()
    fid = factor_id or str(candidate_series.name or "candidate")

    ic_series = compute_daily_rank_ic(candidate_series, forward_returns).dropna()
    n_dates = len(ic_series)
    mean_ic = float(ic_series.mean()) if n_dates > 0 else 0.0
    ic_std = float(ic_series.std(ddof=1)) if n_dates > 1 else 0.0
    icir = (mean_ic / ic_std) if ic_std > 1e-12 else 0.0
    sign_dir = 1.0 if mean_ic >= 0.0 else -1.0

    half_life = estimate_signal_half_life(candidate_series)

    # H1 / H2 split stability
    if n_dates >= 4:
        mid = n_dates // 2
        h1_ic = float(ic_series.iloc[:mid].mean())
        h2_ic = float(ic_series.iloc[mid:].mean())
        h1_h2_ok = (h1_ic * h2_ic > 0.0) and (abs(h1_ic) > 0.0) and (abs(h2_ic) > 0.0)
    else:
        h1_ic = 0.0
        h2_ic = 0.0
        h1_h2_ok = False

    # Maximum absolute correlation vs existing active factor library via factor_evaluation
    max_corr = 0.0
    if active_panel is not None and not active_panel.empty:
        date_level = _resolve_date_level(candidate_series.index)
        asset_level = _resolve_asset_level(candidate_series.index, date_level)
        c_wide = candidate_series.unstack(level=asset_level).sort_index()
        for col in active_panel.columns:
            if str(col) == fid:
                continue
            a_wide = active_panel[col].unstack(level=asset_level).sort_index()
            cd = c_wide.index.intersection(a_wide.index)
            ca = c_wide.columns.intersection(a_wide.columns)
            if len(cd) == 0 or len(ca) < 5:
                continue
            res_c = factor_correlation_matrix(
                {"__cand__": c_wide.reindex(index=cd, columns=ca), "__act__": a_wide.reindex(index=cd, columns=ca)},
                method="spearman",
                min_cross_section=5,
                abs_daily=True,
            )
            r_val = float(res_c.correlation_matrix.loc["__cand__", "__act__"])
            if np.isfinite(r_val):
                max_corr = max(max_corr, abs(r_val))

    # Incremental Sharpe test
    cand_aligned = sign_dir * candidate_series
    if active_combined_score is not None and not active_combined_score.empty:
        base_spread = _daily_long_short_spread(active_combined_score, forward_returns)
        blended_score = (
            0.80 * active_combined_score.reindex(cand_aligned.index).fillna(0.0)
            + 0.20 * cand_aligned.fillna(0.0)
        )
        blend_spread = _daily_long_short_spread(blended_score, forward_returns)
        inc_sharpe = _annualized_sharpe(blend_spread, cfg.annualization_factor) - _annualized_sharpe(
            base_spread, cfg.annualization_factor
        )
    else:
        cand_spread = _daily_long_short_spread(cand_aligned, forward_returns)
        inc_sharpe = _annualized_sharpe(cand_spread, cfg.annualization_factor)

    placebo_p = _deterministic_circular_shift_placebo(
        candidate_series=candidate_series,
        forward_returns=forward_returns,
        obs_abs_ic=abs(mean_ic),
        n_shifts=cfg.placebo_shifts,
    )

    checks = {
        "sufficient_dates": n_dates >= cfg.min_dates,
        "ic_and_icir": (abs(mean_ic) >= cfg.min_abs_ic) and (abs(icir) >= cfg.min_icir),
        "half_life": half_life >= cfg.min_half_life_days,
        "orthogonality": max_corr <= cfg.max_abs_corr,
        "incremental_sharpe": inc_sharpe >= cfg.min_incremental_sharpe,
        "h1_h2_consistency": (h1_h2_ok if cfg.min_h1_h2_consistency else True),
        "placebo": placebo_p <= cfg.max_placebo_p,
    }
    reasons = [name for name, ok in checks.items() if not ok]

    return AdmissionResult(
        factor_id=fid,
        passed=all(checks.values()),
        mean_ic=mean_ic,
        icir=icir,
        half_life_days=half_life,
        max_abs_corr=max_corr,
        h1_ic=h1_ic,
        h2_ic=h2_ic,
        h1_h2_consistent=h1_h2_ok,
        incremental_sharpe=inc_sharpe,
        placebo_p_value=placebo_p,
        checks=checks,
        reject_reasons=reasons,
    )


def run_admission_batch(
    candidate_panel: pd.DataFrame,
    forward_returns: pd.Series,
    active_panel: pd.DataFrame | None = None,
    active_combined_score: pd.Series | None = None,
    config: AdmissionConfig | None = None,
) -> pd.DataFrame:
    """Evaluate every column in ``candidate_panel`` and return a sorted audit DataFrame."""
    rows: list[dict[str, Any]] = []
    for col in candidate_panel.columns:
        res = evaluate_factor_admission(
            candidate_series=candidate_panel[col],
            forward_returns=forward_returns,
            active_panel=active_panel,
            active_combined_score=active_combined_score,
            config=config,
            factor_id=str(col),
        )
        rows.append(res.to_dict())
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return df.sort_values(by=["passed", "icir"], ascending=[False, False]).reset_index(drop=True)
