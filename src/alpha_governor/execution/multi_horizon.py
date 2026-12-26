"""Multi-horizon staggered executor combining dual-cap half-life-adaptive baskets with ExecutionOverlay1d."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .._validation import require_bool, require_float, require_int
from .dual_cap_basket import (
    DEFAULT_INDUSTRY_LABEL,
    DualCapBasketConfig,
    WeightingMode,
    build_dual_cap_buffered_basket,
    half_life_sell_buffer_pct,
)
from .overlay import ExecutionOverlay1d


@dataclass(frozen=True)
class SleeveExecutionConfig:
    """Configuration for a single horizon sleeve inside ``DualHorizonStaggeredExecutor``."""

    name: str
    horizon_days: int
    n_tranches: int
    top_k: int
    factor_half_life_days: float
    industry_cap: float = 0.20
    cluster_cap: float = 0.35
    unclustered_cap: float = 0.10
    max_single_weight: float = 0.07
    max_rebalance_turnover: float | None = None
    weighting_mode: WeightingMode = "equal"
    score_tilt: float = 1.2
    enforce_weight_caps: bool = True
    sell_buffer_pct_override: float | None = None
    default_industry: str = DEFAULT_INDUSTRY_LABEL

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Sleeve name must be a non-empty string.")
        if isinstance(self.horizon_days, bool) or not isinstance(self.horizon_days, int) or self.horizon_days < 1:
            raise ValueError(f"horizon_days must be an int >= 1, got {self.horizon_days!r}")
        if isinstance(self.n_tranches, bool) or not isinstance(self.n_tranches, int) or self.n_tranches < 1:
            raise ValueError(f"n_tranches must be an int >= 1, got {self.n_tranches!r}")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
            raise ValueError(f"top_k must be an int >= 1, got {self.top_k!r}")
        if (
            isinstance(self.factor_half_life_days, bool)
            or not math.isfinite(float(self.factor_half_life_days))
            or float(self.factor_half_life_days) <= 0.0
        ):
            raise ValueError(
                f"factor_half_life_days must be finite and > 0, got {self.factor_half_life_days!r}"
            )
        if self.sell_buffer_pct_override is not None:
            require_float(
                self.sell_buffer_pct_override,
                "sell_buffer_pct_override",
                min_value=0.0,
                max_value=1.0,
            )
        self.to_basket_config()

    @property
    def sell_buffer_pct(self) -> float:
        if self.sell_buffer_pct_override is not None:
            return float(self.sell_buffer_pct_override)
        return half_life_sell_buffer_pct(self.factor_half_life_days)

    @property
    def step_days(self) -> int:
        return max(1, self.horizon_days // self.n_tranches)

    def to_basket_config(self) -> DualCapBasketConfig:
        return DualCapBasketConfig(
            top_k=self.top_k,
            sell_buffer_pct=self.sell_buffer_pct,
            industry_cap=self.industry_cap,
            cluster_cap=self.cluster_cap,
            unclustered_cap=self.unclustered_cap,
            max_single_weight=self.max_single_weight,
            max_rebalance_turnover=self.max_rebalance_turnover,
            weighting_mode=self.weighting_mode,
            score_tilt=self.score_tilt,
            enforce_weight_caps=self.enforce_weight_caps,
            default_industry=self.default_industry,
        )


class DualHorizonStaggeredExecutor:
    """Combines multiple staggered horizon sleeves using dual-cap half-life-adaptive baskets."""

    def __init__(
        self,
        sleeves: Sequence[tuple[SleeveExecutionConfig, float]],
        overlay: ExecutionOverlay1d | None = None,
    ) -> None:
        if not sleeves:
            raise ValueError("At least one sleeve is required.")

        seen_names: set[str] = set()
        for cfg, w in sleeves:
            if cfg.name in seen_names:
                raise ValueError(f"Duplicate sleeve name: {cfg.name!r}")
            seen_names.add(cfg.name)
            require_float(w, f"sleeve weight for {cfg.name!r}", min_value=0.0)

        total_w = sum(float(w) for _, w in sleeves)
        if total_w <= 0.0:
            raise ValueError("Sleeve weights must sum to a positive value.")

        self.sleeves: list[tuple[SleeveExecutionConfig, float]] = [
            (cfg, float(w) / total_w) for cfg, w in sleeves
        ]
        self.overlay: ExecutionOverlay1d | None = overlay
        self._tranche_holdings: dict[str, list[dict[str, float]]] = {
            cfg.name: [{} for _ in range(cfg.n_tranches)]
            for cfg, _ in self.sleeves
        }
        self._last_blended: dict[str, float] = {}
        self.last_net_trades: dict[str, float] = {}
        self.last_gross_vs_net_turnover_saved: float = 0.0
        self._last_day_index: int | None = None
        self._pre_step_tranches: dict[str, list[dict[str, float]]] = {}
        self._pre_step_blended: dict[str, float] = {}
        self._pre_step_pending_exits: set[str] = set()

    def reset(self) -> None:
        for cfg, _ in self.sleeves:
            self._tranche_holdings[cfg.name] = [{} for _ in range(cfg.n_tranches)]
        self._last_blended = {}
        self.last_net_trades = {}
        self.last_gross_vs_net_turnover_saved = 0.0
        self._last_day_index = None
        self._pre_step_tranches = {}
        self._pre_step_blended = {}
        self._pre_step_pending_exits = set()
        if self.overlay is not None:
            self.overlay.pending_exits.clear()

    def get_tranche_holdings(self, sleeve_name: str) -> list[dict[str, float]]:
        if sleeve_name not in self._tranche_holdings:
            raise KeyError(f"Unknown sleeve name: {sleeve_name!r}")
        return [dict(t) for t in self._tranche_holdings[sleeve_name]]

    def step(
        self,
        day_index: int,
        sleeve_scores: Mapping[str, pd.Series],
        ind_map: Mapping[str, str],
        *,
        cluster_map: Mapping[str, str] | None = None,
        tradable_mask: pd.Series | None = None,
        limit_up_mask: pd.Series | None = None,
        limit_dn_mask: pd.Series | None = None,
        short_pv_scores: pd.Series | None = None,
        total_mv_rmb: pd.Series | None = None,
        reconcile_overlay: bool = False,
        upstream_veto_syms: Collection[str] | None = None,
        net_target_execution: bool = True,
        min_trade_threshold: float = 0.0,
    ) -> dict[str, float]:
        require_int(day_index, "day_index", min_value=0)
        require_bool(reconcile_overlay, "reconcile_overlay")
        require_bool(net_target_execution, "net_target_execution")
        min_trade_threshold = require_float(min_trade_threshold, "min_trade_threshold", min_value=0.0)
        if self._last_day_index == day_index:
            self._tranche_holdings = {
                k: [dict(t) for t in v] for k, v in self._pre_step_tranches.items()
            }
            self._last_blended = dict(self._pre_step_blended)
            if self.overlay is not None:
                self.overlay.pending_exits = set(self._pre_step_pending_exits)
        else:
            self._last_day_index = day_index
            self._pre_step_tranches = {
                k: [dict(t) for t in v] for k, v in self._tranche_holdings.items()
            }
            self._pre_step_blended = dict(self._last_blended)
            self._pre_step_pending_exits = (
                set(self.overlay.pending_exits) if self.overlay is not None else set()
            )
        blended: dict[str, float] = {}
        rebalanced_any = False

        for cfg, sleeve_w in self.sleeves:
            if sleeve_w <= 0.0:
                continue
            tranches = self._tranche_holdings[cfg.name]
            step_days = cfg.step_days

            if day_index % step_days == 0:
                tranche_id = (day_index // step_days) % cfg.n_tranches
                scores = sleeve_scores.get(cfg.name)
                if scores is not None and not scores.dropna().empty:
                    tranches[tranche_id] = build_dual_cap_buffered_basket(
                        scores=scores,
                        prev_holdings=tranches[tranche_id],
                        industry_map=ind_map,
                        cluster_map=cluster_map,
                        cfg=cfg.to_basket_config(),
                        tradable_mask=tradable_mask,
                        limit_up_mask=limit_up_mask,
                        limit_dn_mask=limit_dn_mask,
                        short_pv_scores=short_pv_scores,
                        total_mv_rmb=total_mv_rmb,
                        overlay=self.overlay,
                        upstream_veto_syms=upstream_veto_syms,
                    )
                    rebalanced_any = True

            active_tranches = [t for t in tranches if t]
            if not active_tranches:
                continue
            tr_w = sleeve_w / len(active_tranches)
            for t_map in active_tranches:
                for sym, w in t_map.items():
                    blended[sym] = blended.get(sym, 0.0) + w * tr_w

        tot = sum(blended.values())
        if tot > 0.0:
            blended = {sym: w / tot for sym, w in blended.items() if w > 1e-12}

        if reconcile_overlay and self.overlay is not None and tradable_mask is not None:
            if rebalanced_any:
                blended = self.overlay.reconcile_execution(
                    target_weights=blended,
                    current_weights=self._last_blended,
                    tradable_mask=tradable_mask,
                    sf01_scores=short_pv_scores,
                )
            elif self.overlay.pending_exits:
                updated, _ = self.overlay.process_pending_exits(
                    current_weights=self._last_blended,
                    tradable_mask=tradable_mask,
                )
                blended = updated
            else:
                blended = dict(self._last_blended) if self._last_blended else blended

        if net_target_execution and self._last_blended:
            # Suppress micro-trades below min_trade_threshold at account level
            if min_trade_threshold > 0.0:
                netted: dict[str, float] = {}
                all_syms = set(self._last_blended.keys()) | set(blended.keys())
                for sym in all_syms:
                    prev_w = self._last_blended.get(sym, 0.0)
                    tgt_w = blended.get(sym, 0.0)
                    if abs(tgt_w - prev_w) < min_trade_threshold:
                        w_keep = prev_w
                    else:
                        w_keep = tgt_w
                    if w_keep > 1e-12:
                        netted[sym] = w_keep
                tot_n = sum(netted.values())
                if tot_n > 1e-12:
                    blended = {k: v / tot_n for k, v in netted.items()}

            trades = compute_account_net_trades(self._last_blended, blended)
            self.last_net_trades = trades
            net_turnover = 0.5 * sum(abs(v) for v in trades.values())
            # Compare against naive sum of individual tranche turnovers
            gross_turnover = 0.0
            for cfg, sleeve_w in self.sleeves:
                if sleeve_w <= 0.0:
                    continue
                active_tr = [t for t in self._tranche_holdings[cfg.name] if t]
                if active_tr and day_index % cfg.step_days == 0:
                    gross_turnover += sleeve_w / len(active_tr)
            self.last_gross_vs_net_turnover_saved = max(0.0, gross_turnover - net_turnover)
        else:
            self.last_net_trades = compute_account_net_trades(self._last_blended, blended)
            self.last_gross_vs_net_turnover_saved = 0.0

        self._last_blended = dict(blended)
        return blended


def build_static_hybrid_executor(
    top_k: int,
    mode: str = "balanced_50_50",
    *,
    industry_cap: float = 0.20,
    cluster_cap: float = 0.35,
    unclustered_cap: float = 0.10,
    max_single_weight: float = 0.07,
    weighting_mode: WeightingMode = "equal",
    overlay: ExecutionOverlay1d | None = None,
) -> DualHorizonStaggeredExecutor:
    """Build a static two-sleeve hybrid executor (forbids dynamic vol-timing switches)."""
    if mode == "balanced_50_50":
        w_alpha, w_def = 0.50, 0.50
    elif mode == "enhanced_70_30":
        w_alpha, w_def = 0.70, 0.30
    else:
        raise ValueError(
            f"Unsupported hybrid mode: {mode!r}. Expected 'balanced_50_50' or 'enhanced_70_30'."
        )

    sleeves = [
        (
            SleeveExecutionConfig(
                name="alpha_satellite",
                horizon_days=20,
                n_tranches=4,
                top_k=top_k,
                factor_half_life_days=20.0,
                industry_cap=industry_cap,
                cluster_cap=cluster_cap,
                unclustered_cap=unclustered_cap,
                max_single_weight=max_single_weight,
                weighting_mode=weighting_mode,
            ),
            w_alpha,
        ),
        (
            SleeveExecutionConfig(
                name="defensive_core",
                horizon_days=40,
                n_tranches=4,
                top_k=top_k,
                factor_half_life_days=60.0,
                industry_cap=industry_cap,
                cluster_cap=cluster_cap,
                unclustered_cap=unclustered_cap,
                max_single_weight=max_single_weight,
                weighting_mode=weighting_mode,
            ),
            w_def,
        ),
    ]
    return DualHorizonStaggeredExecutor(sleeves=sleeves, overlay=overlay)




def compute_account_net_trades(
    current_weights: Mapping[str, float],
    target_weights: Mapping[str, float],
    *,
    min_trade_threshold: float = 0.0,
) -> dict[str, float]:
    """Compute account-level net weight deltas across all staggered tranches."""
    thresh = max(1e-12, require_float(min_trade_threshold, "min_trade_threshold", min_value=0.0))
    trades: dict[str, float] = {}
    for sym in sorted(set(current_weights.keys()) | set(target_weights.keys())):
        raw_t = target_weights.get(sym, 0.0)
        raw_c = current_weights.get(sym, 0.0)
        t_val = (
            float(raw_t)
            if (raw_t is not None and not isinstance(raw_t, (bool, np.bool_)) and math.isfinite(float(raw_t)))
            else 0.0
        )
        c_val = (
            float(raw_c)
            if (raw_c is not None and not isinstance(raw_c, (bool, np.bool_)) and math.isfinite(float(raw_c)))
            else 0.0
        )
        delta = t_val - c_val
        if abs(delta) > thresh:
            trades[sym] = delta
    return trades

__all__ = [
    "DualHorizonStaggeredExecutor",
    "SleeveExecutionConfig",
    "build_static_hybrid_executor",
    "compute_account_net_trades",
]
