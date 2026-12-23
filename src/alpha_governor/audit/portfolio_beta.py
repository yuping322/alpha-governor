"""Portfolio-level Beta, Downside-Beta, Jensen's Alpha & Calmar audit (Fix #17)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .._validation import reject_bool_numeric, require_float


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
        if port_returns.index.has_duplicates:
            raise ValueError("port_returns index must not contain duplicate labels.")
        if bench_returns.index.has_duplicates:
            raise ValueError("bench_returns index must not contain duplicate labels.")
        common_idx = port_returns.index.intersection(bench_returns.index).sort_values()
        pr = port_returns.reindex(common_idx).to_numpy(dtype=np.float64)
        br = bench_returns.reindex(common_idx).to_numpy(dtype=np.float64)
    else:
        pr = np.asarray(port_returns, dtype=np.float64)
        br = np.asarray(bench_returns, dtype=np.float64)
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

    ex = pr - br
    nav = np.cumprod(1.0 + np.clip(pr, -0.95, 5.0))
    ex_nav = np.cumprod(1.0 + np.clip(ex, -0.95, 5.0))
    cagr = float(nav[-1] ** (periods_per_year / n) - 1.0)
    ex_cagr = float(ex_nav[-1] ** (periods_per_year / n) - 1.0)
    std_p = float(np.std(pr, ddof=1))
    std_e = float(np.std(ex, ddof=1))
    sharpe = float(np.mean(pr) / std_p * np.sqrt(periods_per_year)) if std_p > 1e-12 else 0.0
    ir = float(np.mean(ex) / std_e * np.sqrt(periods_per_year)) if std_e > 1e-12 else 0.0
    mdd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0))
    ex_mdd = float(np.min(ex_nav / np.maximum.accumulate(ex_nav) - 1.0))
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-9 else 0.0

    var_b = float(np.var(br, ddof=1))
    beta = float(np.cov(pr, br, ddof=1)[0, 1] / var_b) if var_b > 1e-12 else 1.0
    dn_mask = br < 0.0
    dn_beta = (
        float(np.cov(pr[dn_mask], br[dn_mask], ddof=1)[0, 1] / np.var(br[dn_mask], ddof=1))
        if int(dn_mask.sum()) > 10 and float(np.var(br[dn_mask], ddof=1)) > 1e-12
        else beta
    )
    jensen_alpha = float((np.mean(pr) - beta * np.mean(br)) * periods_per_year)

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
