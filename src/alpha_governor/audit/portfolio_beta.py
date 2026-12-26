"""Portfolio-level Beta, Downside-Beta, Jensen's Alpha & Calmar audit (Fix #17)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .._validation import reject_bool_numeric, require_float, validate_datetime_index


@dataclass(frozen=True)
class PortfolioBetaAudit:
    """Fix #17: Portfolio Beta, Downside-Beta, Jensen's Alpha & Calmar Audit."""

    cagr: float
    excess_cagr: float
    jensen_alpha: float
    sharpe: float
    calmar: float
    ir: float
    max_dd: float
    excess_dd: float
    beta: float
    down_beta: float
    passed: bool
    warnings: tuple[str, ...]


def audit_portfolio_beta_exposure(
    port_returns: pd.Series | np.ndarray,
    bench_returns: pd.Series | np.ndarray,
    *,
    max_beta: float = 1.05,
    max_down_beta: float = 1.05,
    min_jensen_alpha: float = 0.02,
    min_calmar: float = 0.60,
    periods_per_year: float = 252.0,
) -> PortfolioBetaAudit:
    """Audit portfolio returns for hidden bull-market beta tailwinds (Fix #17)."""
    max_beta = require_float(max_beta, "max_beta")
    max_down_beta = require_float(max_down_beta, "max_down_beta")
    min_jensen_alpha = require_float(min_jensen_alpha, "min_jensen_alpha")
    min_calmar = require_float(min_calmar, "min_calmar")
    periods_per_year = require_float(periods_per_year, "periods_per_year", min_exclusive=0.0)
    reject_bool_numeric(port_returns, "port_returns")
    reject_bool_numeric(bench_returns, "bench_returns")

    if isinstance(port_returns, pd.Series) and isinstance(bench_returns, pd.Series):
        validate_datetime_index(port_returns.index, "port_returns")
        validate_datetime_index(bench_returns.index, "bench_returns")
        common_idx = port_returns.index.intersection(bench_returns.index).sort_values()
        pr = port_returns.reindex(common_idx).to_numpy(dtype=np.float64)
        br = bench_returns.reindex(common_idx).to_numpy(dtype=np.float64)
    else:
        pr = np.asarray(port_returns, dtype=np.float64)
        br = np.asarray(bench_returns, dtype=np.float64)
        if pr.ndim != 1 or br.ndim != 1:
            raise ValueError(
                f"port_returns and bench_returns must be 1D; got shapes {pr.shape} and {br.shape}"
            )
        if pr.shape != br.shape:
            raise ValueError(
                f"port_returns shape {pr.shape} does not match bench_returns shape {br.shape}"
            )
    mask = np.isfinite(pr) & np.isfinite(br)
    pr, br = pr[mask], br[mask]
    n = len(pr)
    if n < 20:
        return PortfolioBetaAudit(
            cagr=0.0,
            excess_cagr=0.0,
            jensen_alpha=0.0,
            sharpe=0.0,
            calmar=0.0,
            ir=0.0,
            max_dd=0.0,
            excess_dd=0.0,
            beta=1.0,
            down_beta=1.0,
            passed=False,
            warnings=("insufficient_observations",),
        )

    def _safe_std(arr: np.ndarray) -> float:
        d = arr - float(np.mean(arr))
        scale = float(np.max(np.abs(d)))
        if scale <= 0.0 or not np.isfinite(scale):
            return 0.0
        u = d / scale
        return float(scale * np.sqrt(float(np.sum(u * u)) / (len(arr) - 1)))

    def _safe_beta(y: np.ndarray, x: np.ndarray, fallback: float) -> float:
        dx = x - float(np.mean(x))
        sx = float(np.max(np.abs(dx)))
        if sx <= 0.0 or not np.isfinite(sx):
            return fallback
        ux = dx / sx
        denom = float(np.sum(ux * ux))
        std_x = sx * float(np.sqrt(denom / (len(x) - 1)))
        if std_x <= 1e-6 or denom <= 0.0:
            return fallback
        dy = y - float(np.mean(y))
        sy = float(np.max(np.abs(dy)))
        if sy <= 0.0 or not np.isfinite(sy):
            return 0.0
        uy = dy / sy
        return float((sy / sx) * (float(np.dot(uy, ux)) / denom))

    ex = pr - br
    log_nav = np.cumsum(np.log1p(np.clip(pr, -0.95, 5.0)))
    log_ex_nav = np.cumsum(np.log1p(np.clip(ex, -0.95, 5.0)))
    cagr = float(np.expm1(np.clip(log_nav[-1] * (periods_per_year / n), -700.0, 700.0)))
    ex_cagr = float(np.expm1(np.clip(log_ex_nav[-1] * (periods_per_year / n), -700.0, 700.0)))

    def _safe_mean_over_std(arr: np.ndarray) -> float:
        max_a = float(np.max(np.abs(arr))) if arr.size else 0.0
        if max_a == 0.0:
            return 0.0
        work = arr / max_a if max_a > 1e100 else arr
        std_w = float(np.std(work, ddof=1))
        thresh = 1e-12 / max_a if max_a > 1e100 else 1e-12
        if not np.isfinite(std_w) or std_w <= thresh:
            return 0.0
        return float(np.mean(work) / std_w)

    def _safe_ols_beta(y_arr: np.ndarray, x_arr: np.ndarray, default: float) -> float:
        max_x = float(np.max(np.abs(x_arr))) if x_arr.size else 0.0
        max_y = float(np.max(np.abs(y_arr))) if y_arr.size else 0.0
        if max_x == 0.0:
            return default
        sx = max_x if max_x > 1e100 else 1.0
        sy = max_y if max_y > 1e100 else 1.0
        xs = x_arr / sx
        ys = y_arr / sy
        var_xs = float(np.var(xs, ddof=1))
        var_thresh = 1e-12 / (sx * sx) if sx > 1.0 else 1e-12
        if not np.isfinite(var_xs) or var_xs <= var_thresh:
            return default
        cov_xy = float(np.cov(ys, xs, ddof=1)[0, 1])
        ratio = cov_xy / var_xs
        if sx == sy:
            return float(ratio) if np.isfinite(ratio) else default
        with np.errstate(over="ignore", invalid="ignore"):
            b = float(ratio * (sy / sx))
        return b if np.isfinite(b) else default

    sharpe = float(_safe_mean_over_std(pr) * np.sqrt(periods_per_year))
    ir = float(_safe_mean_over_std(ex) * np.sqrt(periods_per_year))
    mdd = float(np.min(np.expm1(log_nav - np.maximum.accumulate(log_nav))))
    ex_mdd = float(np.min(np.expm1(log_ex_nav - np.maximum.accumulate(log_ex_nav))))
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-9 else 0.0

    beta = _safe_ols_beta(pr, br, default=1.0)
    dn_mask = br < 0.0
    dn_beta = (
        _safe_ols_beta(pr[dn_mask], br[dn_mask], default=beta)
        if int(dn_mask.sum()) > 10
        else beta
    )
    with np.errstate(over="ignore", invalid="ignore"):
        jensen_raw = float((np.mean(pr) - beta * np.mean(br)) * periods_per_year)
    jensen_alpha = jensen_raw if np.isfinite(jensen_raw) else 0.0

    warns: list[str] = []
    if beta > max_beta:
        warns.append(f"beta_exceeds_{max_beta:.2f}")
    if dn_beta > max_down_beta:
        warns.append(f"down_beta_exceeds_{max_down_beta:.2f}")
    if jensen_alpha < min_jensen_alpha:
        warns.append(f"jensen_alpha_below_{min_jensen_alpha:.2%}")
    if calmar < min_calmar:
        warns.append(f"calmar_below_{min_calmar:.2f}")

    return PortfolioBetaAudit(
        cagr=cagr,
        excess_cagr=ex_cagr,
        jensen_alpha=jensen_alpha,
        sharpe=sharpe,
        calmar=calmar,
        ir=ir,
        max_dd=mdd,
        excess_dd=ex_mdd,
        beta=beta,
        down_beta=dn_beta,
        passed=(len(warns) == 0),
        warnings=tuple(warns),
    )


__all__ = ["PortfolioBetaAudit", "audit_portfolio_beta_exposure"]
