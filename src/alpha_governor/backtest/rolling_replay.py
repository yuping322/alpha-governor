"""Strict point-in-time (PIT) rolling replay backtest engine for Alpha Governor."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from alpha_governor.allocator import (
    AllocatorConfig,
    DynamicGroupAllocator,
    FixedEqualWeightBaseline,
)
from alpha_governor.data.snapshot import (
    DataSnapshot,
    compute_forward_returns,
    slice_known_forward_returns,
)
from alpha_governor.evaluation.clustering import compute_cross_sectional_corr
from alpha_governor.evaluation.lifecycle import (
    FactorState,
    LifecycleConfig,
    LifecycleManager,
)
from alpha_governor.evaluation.metrics import evaluate_factor_window
from alpha_governor.portfolio import (
    CostAwarePortfolioOptimizer,
    ExecutionOverlay1d,
    PortfolioConfig,
    StaggeredTrancheEngine,
)

VALID_MODES: tuple[str, ...] = ("benchmark_0", "dynamic_raw", "dynamic_governed")
_SHADOW_DEFAULT_GROUPS: frozenset[str] = frozenset({"SF15"})


@dataclass
class BacktestConfig:
    """Configuration for strict PIT rolling replay backtests."""

    rebalance_freq_days: int = 5
    one_way_cost: float = 0.00155
    warmup_days: int = 140
    eval_window: int = 60
    eval_horizon: int = 5
    top_n: int = 20
    annualization_days: int = 252
    n_tranches: int = 3
    buy_quantile: float = 0.15
    hold_quantile: float = 0.35
    industry_cap: float = 0.20
    max_stock_weight: float = 0.08
    min_trade_delta: float = 0.005
    turnover_limit: float | None = 0.40
    overlay_weight: float = 0.15
    veto_bottom_pct: float = 0.10
    half_life: int = 30

    def __post_init__(self) -> None:
        if self.rebalance_freq_days < 1:
            raise ValueError(
                f"rebalance_freq_days must be >= 1, got {self.rebalance_freq_days}"
            )
        if self.one_way_cost < 0.0:
            raise ValueError(f"one_way_cost must be >= 0, got {self.one_way_cost}")
        if self.warmup_days < 1:
            raise ValueError(f"warmup_days must be >= 1, got {self.warmup_days}")
        if self.eval_window < 2:
            raise ValueError(f"eval_window must be >= 2, got {self.eval_window}")
        if self.eval_horizon < 1:
            raise ValueError(f"eval_horizon must be >= 1, got {self.eval_horizon}")
        if self.top_n < 1:
            raise ValueError(f"top_n must be >= 1, got {self.top_n}")
        if self.annualization_days < 1:
            raise ValueError(
                f"annualization_days must be >= 1, got {self.annualization_days}"
            )
        if self.n_tranches < 1:
            raise ValueError(f"n_tranches must be >= 1, got {self.n_tranches}")


@dataclass
class ReplayResult:
    """Structured output of a single PIT rolling replay mode."""

    name: str
    daily_gross_returns: pd.Series
    daily_net_returns: pd.Series
    turnover_series: pd.Series
    weight_history: pd.DataFrame
    lifecycle_history: list[dict[str, Any]]
    summary_metrics: dict[str, float]


def compute_performance_metrics(
    daily_gross_returns: pd.Series,
    daily_net_returns: pd.Series,
    turnover_series: pd.Series,
    annualization_days: int = 252,
) -> dict[str, float]:
    """Compute exact return, risk, turnover, and cost-drag metrics."""
    gross = daily_gross_returns.astype(float).fillna(0.0)
    net = daily_net_returns.astype(float).fillna(0.0)
    turnover = turnover_series.astype(float).fillna(0.0)

    n_days = int(len(net))
    if n_days == 0:
        return {
            "annualized_gross_return": 0.0,
            "annualized_net_return": 0.0,
            "annualized_volatility": 0.0,
            "annualized_gross_volatility": 0.0,
            "sharpe_ratio": 0.0,
            "gross_sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "calmar_ratio": 0.0,
            "annualized_turnover": 0.0,
            "total_cost_drag": 0.0,
            "annualized_cost_drag": 0.0,
            "total_cost_paid": 0.0,
            "cumulative_gross_return": 0.0,
            "cumulative_net_return": 0.0,
            "win_rate": 0.0,
            "n_days": 0.0,
        }

    gross_nav = (1.0 + gross).cumprod()
    net_nav = (1.0 + net).cumprod()

    cum_gross = float(gross_nav.iloc[-1] - 1.0)
    cum_net = float(net_nav.iloc[-1] - 1.0)

    scale = float(annualization_days) / float(n_days)
    ann_gross = (
        float((1.0 + cum_gross) ** scale - 1.0) if (1.0 + cum_gross) > 0.0 else -1.0
    )
    ann_net = (
        float((1.0 + cum_net) ** scale - 1.0) if (1.0 + cum_net) > 0.0 else -1.0
    )

    sqrt_ann = math.sqrt(float(annualization_days))
    net_std = float(net.std(ddof=1)) if n_days >= 2 else 0.0
    gross_std = float(gross.std(ddof=1)) if n_days >= 2 else 0.0

    ann_vol = net_std * sqrt_ann if math.isfinite(net_std) else 0.0
    ann_gross_vol = gross_std * sqrt_ann if math.isfinite(gross_std) else 0.0

    sharpe = (
        float((float(net.mean()) / net_std) * sqrt_ann)
        if math.isfinite(net_std) and net_std > 1e-12
        else 0.0
    )
    gross_sharpe = (
        float((float(gross.mean()) / gross_std) * sqrt_ann)
        if math.isfinite(gross_std) and gross_std > 1e-12
        else 0.0
    )

    running_peak = net_nav.cummax()
    drawdowns = (net_nav / running_peak) - 1.0
    max_dd = float(drawdowns.min()) if not drawdowns.empty else 0.0
    if not math.isfinite(max_dd):
        max_dd = 0.0

    calmar = float(ann_net / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0
    ann_turnover = float(turnover.sum()) * scale

    total_cost_drag = float(cum_gross - cum_net)
    ann_cost_drag = float(ann_gross - ann_net)
    total_cost_paid = float((gross - net).sum())
    win_rate = float((net > 0.0).mean())

    return {
        "annualized_gross_return": ann_gross,
        "annualized_net_return": ann_net,
        "annualized_volatility": ann_vol,
        "annualized_gross_volatility": ann_gross_vol,
        "sharpe_ratio": sharpe,
        "gross_sharpe_ratio": gross_sharpe,
        "max_drawdown": max_dd,
        "calmar_ratio": calmar,
        "annualized_turnover": ann_turnover,
        "total_cost_drag": total_cost_drag,
        "annualized_cost_drag": ann_cost_drag,
        "total_cost_paid": total_cost_paid,
        "cumulative_gross_return": cum_gross,
        "cumulative_net_return": cum_net,
        "win_rate": win_rate,
        "n_days": float(n_days),
    }


def _normalize_super_df(super_df: pd.DataFrame) -> pd.DataFrame:
    """Ensure ``super_df`` has a sorted ``(date, symbol)`` MultiIndex."""
    if not isinstance(super_df, pd.DataFrame):
        raise TypeError(f"Expected DataFrame for super_df, got {type(super_df).__name__}")
    if not isinstance(super_df.index, pd.MultiIndex) or super_df.index.nlevels != 2:
        raise ValueError("super_df must have a 2-level MultiIndex of (date, symbol).")

    df = super_df.copy()
    names = list(df.index.names)
    if names != ["date", "symbol"]:
        if set(names) == {"date", "symbol"}:
            df = df.swaplevel("date", "symbol")
        else:
            df.index = df.index.set_names(["date", "symbol"])

    dates = pd.to_datetime(df.index.get_level_values("date"))
    symbols = df.index.get_level_values("symbol").astype(str)
    df.index = pd.MultiIndex.from_arrays([dates, symbols], names=["date", "symbol"])
    if not df.index.is_monotonic_increasing:
        df = df.sort_index(level=["date", "symbol"])
    return df


def _drift_weights(
    weights: Mapping[str, float],
    day_returns: Mapping[str, float],
) -> dict[str, float]:
    """Mark-to-market drift of portfolio weights over one trading day."""
    if not weights:
        return {}

    prior_total = sum(float(w) for w in weights.values() if w > 1e-12)
    if prior_total <= 1e-12:
        return {}

    drifted: dict[str, float] = {}
    new_total = 0.0
    for sym, w in weights.items():
        if w <= 1e-12:
            continue
        r = float(day_returns.get(sym, 0.0))
        if not math.isfinite(r):
            r = 0.0
        updated = max(0.0, float(w) * (1.0 + r))
        if updated > 1e-12:
            drifted[sym] = updated
            new_total += updated

    if new_total <= 1e-12:
        return {}

    norm = prior_total / new_total if prior_total < 1.0 - 1e-12 else 1.0 / new_total
    return {sym: float(w * norm) for sym, w in drifted.items()}


def _apply_tradable_lock(
    target_weights: Mapping[str, float],
    current_weights: Mapping[str, float],
    tradable_mask: pd.Series,
) -> dict[str, float]:
    """Keep untradable current holdings locked and scale tradable targets to remaining capital."""
    mask = tradable_mask.copy() if tradable_mask is not None else pd.Series(dtype=bool)
    mask.index = mask.index.astype(str)

    locked: dict[str, float] = {}
    tradable_targets: dict[str, float] = {}

    for sym, curr_w in current_weights.items():
        if curr_w <= 1e-12:
            continue
        if not bool(mask.get(sym, False)):
            locked[sym] = float(curr_w)

    for sym, targ_w in target_weights.items():
        if targ_w <= 1e-12 or sym in locked:
            continue
        if bool(mask.get(sym, False)):
            tradable_targets[sym] = float(targ_w)

    locked_total = sum(locked.values())
    available = max(0.0, 1.0 - locked_total)
    tradable_total = sum(tradable_targets.values())

    executed: dict[str, float] = dict(locked)
    if tradable_total > 1e-12 and available > 1e-12:
        scale = available / tradable_total if tradable_total > available else 1.0
        for sym, w in tradable_targets.items():
            executed[sym] = float(w * scale)

    return {sym: w for sym, w in executed.items() if w > 1e-12}


class RollingReplayEngine:
    """Strict point-in-time (PIT) rolling replay engine comparing 3 governance modes.

    At every rebalance date ``t``, ONLY forward returns whose realization date
    is ``<= t`` (via ``slice_known_forward_returns`` semantics) are exposed for
    OOS factor ICIR evaluation, lifecycle transitions, and dynamic allocation.
    """

    def __init__(
        self,
        config: BacktestConfig | None = None,
        allocator_config: AllocatorConfig | None = None,
        lifecycle_config: LifecycleConfig | None = None,
        group_meta: Any | None = None,
        initial_states: Mapping[str, FactorState | str] | None = None,
        baseline_allocator: FixedEqualWeightBaseline | None = None,
        dynamic_allocator: DynamicGroupAllocator | None = None,
    ) -> None:
        self.config: BacktestConfig = config or BacktestConfig()
        self.allocator_config: AllocatorConfig = allocator_config or AllocatorConfig()
        self.lifecycle_config: LifecycleConfig = lifecycle_config or LifecycleConfig()
        self.group_meta: Any | None = group_meta
        self.initial_states: dict[str, FactorState] | None = (
            {str(k): FactorState(v) for k, v in initial_states.items()}
            if initial_states is not None
            else None
        )
        self.baseline_allocator: FixedEqualWeightBaseline = (
            baseline_allocator or FixedEqualWeightBaseline()
        )
        self.dynamic_allocator: DynamicGroupAllocator = (
            dynamic_allocator or DynamicGroupAllocator(config=self.allocator_config)
        )

    def _build_initial_states(self, factor_cols: Sequence[str]) -> dict[str, FactorState]:
        """Resolve initial lifecycle states for all factor columns."""
        if self.initial_states is not None:
            resolved = dict(self.initial_states)
            for col in factor_cols:
                if col not in resolved:
                    resolved[col] = (
                        FactorState.SHADOW
                        if col in _SHADOW_DEFAULT_GROUPS
                        else FactorState.ACTIVE
                    )
            return resolved

        states: dict[str, FactorState] = {}
        meta = self.group_meta if isinstance(self.group_meta, Mapping) else {}
        for col in factor_cols:
            info = meta.get(col, {}) if isinstance(meta, Mapping) else {}
            raw_state = (
                info.get("initial_state")
                if isinstance(info, Mapping)
                else getattr(info, "initial_state", None)
            )
            if raw_state is not None:
                states[col] = FactorState(str(raw_state).upper())
            elif col in _SHADOW_DEFAULT_GROUPS:
                states[col] = FactorState.SHADOW
            else:
                states[col] = FactorState.ACTIVE
        return states

    def _prepare_shared_context(
        self,
        snapshot: DataSnapshot,
        super_df: pd.DataFrame,
    ) -> dict[str, Any]:
        """Precompute close-to-close returns, forward return panel, and date lookup maps."""
        cfg = self.config
        norm_super = _normalize_super_df(super_df)
        panel = snapshot.panel
        all_dates = snapshot.dates

        if len(all_dates) <= cfg.warmup_days + 1:
            raise ValueError(
                f"Insufficient trading dates ({len(all_dates)}) for warmup_days={cfg.warmup_days}."
            )

        # Daily close-to-close return table (dates x symbols) for exact portfolio return accrual.
        close_wide = panel["close"].astype(float).unstack(level="symbol").reindex(all_dates)
        daily_ret_wide = close_wide.pct_change()

        # Precompute forward returns for PIT OOS evaluation.
        fwd_df = compute_forward_returns(panel, horizons=(cfg.eval_horizon,))
        fwd_col = f"fwd_ret_{cfg.eval_horizon}d"

        # Precompute realization date per (date, symbol) identical to slice_known_forward_returns.
        dates_series = pd.Series(
            fwd_df.index.get_level_values("date"),
            index=fwd_df.index,
            name="date",
        )
        realization_dates = dates_series.groupby(level="symbol").shift(-cfg.eval_horizon)

        # Cross-sectional lookups by date.
        has_industry = "industry" in panel.columns
        industries_by_date: dict[pd.Timestamp, pd.Series] = {}
        if has_industry:
            for dt, grp in panel["industry"].groupby(level="date", sort=False):
                industries_by_date[pd.Timestamp(dt)] = grp.droplevel("date")

        super_by_date: dict[pd.Timestamp, pd.DataFrame] = {}
        for dt, grp in norm_super.groupby(level="date", sort=False):
            super_by_date[pd.Timestamp(dt)] = grp.droplevel("date")

        rebalance_indices = list(
            range(cfg.warmup_days, len(all_dates) - 1, cfg.rebalance_freq_days)
        )
        rebalance_dates = [all_dates[i] for i in rebalance_indices]

        return {
            "norm_super": norm_super,
            "all_dates": all_dates,
            "daily_ret_wide": daily_ret_wide,
            "fwd_df": fwd_df,
            "fwd_col": fwd_col,
            "realization_dates": realization_dates,
            "industries_by_date": industries_by_date,
            "super_by_date": super_by_date,
            "rebalance_indices": rebalance_indices,
            "rebalance_dates": rebalance_dates,
            "pit_cache": {},
        }

    def _compute_pit_eval(
        self,
        asof_date: pd.Timestamp,
        ctx: dict[str, Any],
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Compute strictly causal OOS factor metrics and correlation matrix as of ``asof_date``.

        ONLY forward returns with ``realization_date <= asof_date`` are used.
        """
        cache: dict[pd.Timestamp, tuple[pd.DataFrame, pd.DataFrame]] = ctx["pit_cache"]
        if asof_date in cache:
            return cache[asof_date]

        cfg = self.config
        norm_super: pd.DataFrame = ctx["norm_super"]
        fwd_df: pd.DataFrame = ctx["fwd_df"]
        fwd_col: str = ctx["fwd_col"]
        realization_dates: pd.Series = ctx["realization_dates"]

        # Strict PIT mask: realization_date <= asof_date (matches slice_known_forward_returns).
        known_mask = realization_dates.notna() & (realization_dates <= asof_date)
        known_fwd = fwd_df.loc[known_mask, fwd_col]

        if known_fwd.empty:
            known_fwd = slice_known_forward_returns(
                fwd_df, asof_date=asof_date, horizon=cfg.eval_horizon
            )[fwd_col]

        if known_fwd.empty:
            metrics_df = pd.DataFrame(
                columns=[
                    "mean_ic",
                    "ic_std",
                    "icir",
                    "ewm_icir",
                    "ic_pos_ratio",
                    "decay_slope",
                    "autocorr_1d",
                ],
                dtype=float,
            )
        else:
            known_dates = (
                known_fwd.index.get_level_values("date").unique().sort_values()
            )
            window_dates = known_dates[-cfg.eval_window :]
            fwd_win = known_fwd.loc[
                known_fwd.index.get_level_values("date").isin(window_dates)
            ]
            factor_win = norm_super.loc[
                norm_super.index.get_level_values("date").isin(window_dates)
            ]
            metrics_df = evaluate_factor_window(
                factor_win,
                fwd_win,
                window=cfg.eval_window,
                half_life=cfg.half_life,
            )

        # Cross-sectional factor correlation strictly on causal dates <= asof_date.
        super_dates = norm_super.index.get_level_values("date")
        causal_dates = super_dates[super_dates <= asof_date].unique().sort_values()
        corr_window_dates = causal_dates[-cfg.eval_window :]
        corr_df = norm_super.loc[super_dates.isin(corr_window_dates)]
        pit_corr = compute_cross_sectional_corr(corr_df)

        cache[asof_date] = (metrics_df, pit_corr)
        return metrics_df, pit_corr

    @staticmethod
    def _compute_data_health(
        super_today: pd.DataFrame | None,
        factor_cols: Sequence[str],
    ) -> dict[str, bool]:
        """Check whether each factor group has valid finite observations on date ``t``."""
        if super_today is None or super_today.empty:
            return {col: False for col in factor_cols}
        health: dict[str, bool] = {}
        for col in factor_cols:
            if col not in super_today.columns:
                health[col] = False
                continue
            vals = super_today[col].to_numpy(dtype=float)
            health[col] = int(np.isfinite(vals).sum()) >= 3
        return health

    def _run_single_mode(
        self,
        mode: str,
        snapshot: DataSnapshot,
        ctx: dict[str, Any],
    ) -> ReplayResult:
        """Execute a single replay mode over the precomputed shared context."""
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}. Expected one of {VALID_MODES}.")

        cfg = self.config
        norm_super: pd.DataFrame = ctx["norm_super"]
        all_dates: pd.DatetimeIndex = ctx["all_dates"]
        daily_ret_wide: pd.DataFrame = ctx["daily_ret_wide"]
        industries_by_date: dict[pd.Timestamp, pd.Series] = ctx["industries_by_date"]
        super_by_date: dict[pd.Timestamp, pd.DataFrame] = ctx["super_by_date"]
        rebalance_set: set[int] = set(ctx["rebalance_indices"])
        factor_cols: list[str] = list(norm_super.columns)

        # Configure mode-specific components.
        use_dynamic = mode in ("dynamic_raw", "dynamic_governed")
        use_governed_exec = mode == "dynamic_governed"

        if use_governed_exec:
            portfolio_cfg = PortfolioConfig(
                top_n=cfg.top_n,
                buy_quantile=cfg.buy_quantile,
                hold_quantile=cfg.hold_quantile,
                industry_cap=cfg.industry_cap,
                max_stock_weight=cfg.max_stock_weight,
                min_trade_delta=cfg.min_trade_delta,
                turnover_limit=cfg.turnover_limit,
            )
            tranche_engine: StaggeredTrancheEngine | None = StaggeredTrancheEngine(
                n_tranches=cfg.n_tranches,
                seed_all_on_first=True,
            )
            overlay: ExecutionOverlay1d | None = ExecutionOverlay1d(
                overlay_weight=cfg.overlay_weight,
                veto_bottom_pct=cfg.veto_bottom_pct,
            )
        else:
            portfolio_cfg = PortfolioConfig(
                top_n=cfg.top_n,
                buy_quantile=cfg.buy_quantile,
                hold_quantile=cfg.hold_quantile,
                industry_cap=cfg.industry_cap,
                max_stock_weight=cfg.max_stock_weight,
                min_trade_delta=0.0,
                turnover_limit=None,
            )
            tranche_engine = None
            overlay = None

        optimizer = CostAwarePortfolioOptimizer(config=portfolio_cfg)
        lifecycle_mgr = LifecycleManager(
            config=self.lifecycle_config,
            initial_states=self._build_initial_states(factor_cols),
        )

        # Simulation state.
        current_weights: dict[str, float] = {}
        prev_group_weights: dict[str, float] | None = None
        pending_trade_cost: float = 0.0
        rebal_step: int = 0

        eval_dates = all_dates[cfg.warmup_days + 1 :]
        gross_returns_map: dict[pd.Timestamp, float] = {}
        net_returns_map: dict[pd.Timestamp, float] = {}
        turnover_map: dict[pd.Timestamp, float] = {
            pd.Timestamp(dt): 0.0 for dt in eval_dates
        }
        weight_records: dict[pd.Timestamp, dict[str, float]] = {}

        # Walk strictly forward day by day from warmup_days to the end.
        for idx in range(cfg.warmup_days, len(all_dates)):
            dt = pd.Timestamp(all_dates[idx])

            # 1. Realize daily returns for positions held from close of idx-1 to close of idx.
            if idx > cfg.warmup_days:
                day_ret_series = daily_ret_wide.loc[dt]
                day_ret_dict = day_ret_series.dropna().to_dict()

                gross_ret = 0.0
                for sym, w in current_weights.items():
                    r = float(day_ret_dict.get(sym, 0.0))
                    if math.isfinite(r):
                        gross_ret += w * r

                net_ret = gross_ret - pending_trade_cost
                gross_returns_map[dt] = float(gross_ret)
                net_returns_map[dt] = float(net_ret)
                pending_trade_cost = 0.0

                # Drift weights mark-to-market.
                if tranche_engine is not None:
                    current_weights = tranche_engine.mark_to_market(day_ret_dict)
                else:
                    current_weights = _drift_weights(current_weights, day_ret_dict)

            # No new trades on the final date since there is no next day to accrue return.
            if idx >= len(all_dates) - 1:
                break

            next_dt = pd.Timestamp(all_dates[idx + 1])

            # 2. Rebalance date logic (strictly PIT as of close of dt).
            if idx in rebalance_set:
                super_today = super_by_date.get(dt)
                tradable_mask = snapshot.get_tradable_mask(dt)
                industries = industries_by_date.get(
                    dt, pd.Series(dtype=object, name="industry")
                )

                if use_dynamic:
                    metrics_df, pit_corr = self._compute_pit_eval(dt, ctx)
                    health_ok = self._compute_data_health(super_today, factor_cols)
                    states = lifecycle_mgr.update_states(
                        asof_date=dt,
                        metrics_df=metrics_df,
                        data_health_ok=health_ok,
                    )
                    group_weights, _ = self.dynamic_allocator.allocate(
                        asof_date=dt,
                        metrics_df=metrics_df,
                        corr_matrix=pit_corr,
                        states=states,
                        prev_weights=prev_group_weights,
                        group_meta=self.group_meta,
                    )
                    if not group_weights:
                        group_weights = self.baseline_allocator.allocate(
                            asof_date=dt,
                            group_meta=self.group_meta,
                            active_groups=factor_cols,
                        )
                    prev_group_weights = dict(group_weights)
                    alpha_scores = (
                        self.dynamic_allocator.combine_predictions(
                            super_today, group_weights
                        )
                        if super_today is not None and not super_today.empty
                        else pd.Series(dtype=float)
                    )
                else:
                    group_weights = self.baseline_allocator.allocate(
                        asof_date=dt,
                        group_meta=self.group_meta,
                        active_groups=factor_cols,
                    )
                    prev_group_weights = dict(group_weights)
                    alpha_scores = (
                        self.baseline_allocator.combine_predictions(
                            super_today, group_weights
                        )
                        if super_today is not None and not super_today.empty
                        else pd.Series(dtype=float)
                    )

                weight_records[dt] = {
                    col: float(group_weights.get(col, 0.0)) for col in factor_cols
                }

                # Portfolio construction & execution by mode.
                if use_governed_exec and tranche_engine is not None and overlay is not None:
                    tranche_prev = tranche_engine.get_tranche_weights(rebal_step)
                    sf01_scores = (
                        super_today["SF01"]
                        if super_today is not None and "SF01" in super_today.columns
                        else None
                    )
                    adjusted_alpha, _ = overlay.adjust_buy_scores(
                        alpha_scores,
                        sf01_scores,
                        existing_holdings=tranche_prev,
                    )
                    raw_tranche_target = optimizer.build_target_weights(
                        alpha_scores=adjusted_alpha,
                        industries=industries,
                        tradable_mask=tradable_mask,
                        prev_weights=tranche_prev,
                        use_buffer=True,
                    )
                    reconciled_tranche = overlay.reconcile_execution(
                        target_weights=raw_tranche_target,
                        current_weights=tranche_prev,
                        tradable_mask=tradable_mask,
                        sf01_scores=sf01_scores,
                    )
                    new_weights = tranche_engine.update(rebal_step, reconciled_tranche)
                else:
                    raw_target = optimizer.build_target_weights(
                        alpha_scores=alpha_scores,
                        industries=industries,
                        tradable_mask=tradable_mask,
                        prev_weights=current_weights,
                        use_buffer=False,
                    )
                    new_weights = _apply_tradable_lock(
                        raw_target, current_weights, tradable_mask
                    )

                one_way_to = CostAwarePortfolioOptimizer.compute_turnover(
                    current_weights, new_weights
                )
                trade_cost = 2.0 * one_way_to * cfg.one_way_cost

                turnover_map[next_dt] = turnover_map.get(next_dt, 0.0) + float(one_way_to)
                pending_trade_cost += float(trade_cost)
                current_weights = new_weights
                rebal_step += 1

            # 3. Non-rebalance day: process pending exits for dynamic_governed.
            elif (
                use_governed_exec
                and overlay is not None
                and tranche_engine is not None
                and overlay.pending_exits
            ):
                tradable_mask = snapshot.get_tradable_mask(dt)
                updated_weights, executed_exits = overlay.process_pending_exits(
                    current_weights, tradable_mask
                )
                if executed_exits:
                    exit_set = set(executed_exits)
                    for i, tranche in enumerate(tranche_engine.tranches):
                        tranche_engine.tranches[i] = {
                            sym: w for sym, w in tranche.items() if sym not in exit_set
                        }
                    new_weights = tranche_engine.get_aggregated_weights()
                    one_way_to = CostAwarePortfolioOptimizer.compute_turnover(
                        current_weights, new_weights
                    )
                    trade_cost = 2.0 * one_way_to * cfg.one_way_cost
                    turnover_map[next_dt] = turnover_map.get(next_dt, 0.0) + float(
                        one_way_to
                    )
                    pending_trade_cost += float(trade_cost)
                    current_weights = new_weights

        daily_gross = pd.Series(
            gross_returns_map, index=eval_dates, dtype=float, name="gross_return"
        ).fillna(0.0)
        daily_net = pd.Series(
            net_returns_map, index=eval_dates, dtype=float, name="net_return"
        ).fillna(0.0)
        turnover_series = pd.Series(
            turnover_map, index=eval_dates, dtype=float, name="one_way_turnover"
        ).fillna(0.0)

        weight_history = (
            pd.DataFrame.from_dict(weight_records, orient="index")
            .reindex(columns=factor_cols)
            .sort_index()
            if weight_records
            else pd.DataFrame(columns=factor_cols, dtype=float)
        )
        weight_history.index.name = "date"

        summary_metrics = compute_performance_metrics(
            daily_gross_returns=daily_gross,
            daily_net_returns=daily_net,
            turnover_series=turnover_series,
            annualization_days=cfg.annualization_days,
        )
        summary_metrics["n_rebalances"] = float(rebal_step)

        return ReplayResult(
            name=mode,
            daily_gross_returns=daily_gross,
            daily_net_returns=daily_net,
            turnover_series=turnover_series,
            weight_history=weight_history,
            lifecycle_history=list(lifecycle_mgr.history),
            summary_metrics=summary_metrics,
        )

    def run_mode(
        self,
        mode: str,
        snapshot: DataSnapshot,
        super_df: pd.DataFrame,
    ) -> ReplayResult:
        """Run a single strict PIT replay mode (``benchmark_0``, ``dynamic_raw``, or ``dynamic_governed``)."""
        ctx = self._prepare_shared_context(snapshot, super_df)
        return self._run_single_mode(mode, snapshot, ctx)

    def run_all(
        self,
        snapshot: DataSnapshot,
        super_df: pd.DataFrame,
        modes: Sequence[str] = VALID_MODES,
    ) -> dict[str, ReplayResult]:
        """Run and compare all specified modes on identical dates, data, and PIT signals."""
        ctx = self._prepare_shared_context(snapshot, super_df)
        results: dict[str, ReplayResult] = {}
        for mode in modes:
            results[mode] = self._run_single_mode(mode, snapshot, ctx)
        return results
