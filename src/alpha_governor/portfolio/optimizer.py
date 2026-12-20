"""Cost-aware portfolio optimizer with asymmetric rank buffering and turnover controls."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np
import pandas as pd


@dataclass
class PortfolioConfig:
    """Configuration for cost-aware portfolio construction."""

    top_n: int = 20
    buy_quantile: float = 0.15
    hold_quantile: float = 0.35
    industry_cap: float = 0.20
    max_stock_weight: float = 0.08
    min_trade_delta: float = 0.005
    turnover_limit: float | None = 0.40

    def __post_init__(self) -> None:
        if self.top_n < 1:
            raise ValueError(f"top_n must be >= 1, got {self.top_n}")
        if not (0.0 < self.buy_quantile <= 1.0):
            raise ValueError(f"buy_quantile must be in (0, 1], got {self.buy_quantile}")
        if not (0.0 < self.hold_quantile <= 1.0):
            raise ValueError(f"hold_quantile must be in (0, 1], got {self.hold_quantile}")
        if self.hold_quantile < self.buy_quantile:
            raise ValueError(
                f"hold_quantile ({self.hold_quantile}) must be >= buy_quantile ({self.buy_quantile})"
            )
        if not (0.0 < self.industry_cap <= 1.0):
            raise ValueError(f"industry_cap must be in (0, 1], got {self.industry_cap}")
        if not (0.0 < self.max_stock_weight <= 1.0):
            raise ValueError(
                f"max_stock_weight must be in (0, 1], got {self.max_stock_weight}"
            )
        if self.min_trade_delta < 0.0:
            raise ValueError(
                f"min_trade_delta must be >= 0, got {self.min_trade_delta}"
            )
        if self.turnover_limit is not None and self.turnover_limit <= 0.0:
            raise ValueError(
                f"turnover_limit must be > 0 or None, got {self.turnover_limit}"
            )


class CostAwarePortfolioOptimizer:
    """Constructs target weights using asymmetric rank buffers, industry caps, and turnover limits."""

    def __init__(self, config: PortfolioConfig | None = None) -> None:
        self.config = config or PortfolioConfig()

    @staticmethod
    def compute_turnover(
        prev_weights: Mapping[str, float] | None,
        target_weights: Mapping[str, float] | None,
    ) -> float:
        """Compute one-way portfolio turnover: 0.5 * sum(|w_target - w_prev|)."""
        prev = prev_weights or {}
        curr = target_weights or {}
        all_symbols = set(prev.keys()) | set(curr.keys())
        return 0.5 * sum(abs(float(curr.get(s, 0.0)) - float(prev.get(s, 0.0))) for s in all_symbols)

    def build_target_weights(
        self,
        alpha_scores: pd.Series,
        industries: pd.Series,
        tradable_mask: pd.Series,
        prev_weights: dict[str, float] | None = None,
        use_buffer: bool = True,
    ) -> dict[str, float]:
        """Build cost-aware target portfolio weights.

        Steps:
        1. Rank valid alpha scores into cross-sectional percentiles in (0, 1].
        2. When ``use_buffer=True``, retain existing holdings that are tradable and
           have percentile rank >= ``1 - hold_quantile`` while respecting ``industry_cap``.
        3. Fill remaining slots up to ``top_n`` from top-ranked tradable candidates
           (prioritizing ``rank >= 1 - buy_quantile`` when ``use_buffer=True``), strictly
           enforcing ``industry_cap`` (both max slot count and max industry weight).
        4. Allocate equal weights subject to ``max_stock_weight`` and ``industry_cap``.
        5. Apply no-trade zone (``min_trade_delta``) and optional ``turnover_limit``
           blending against ``prev_weights``.
        """
        cfg = self.config
        prev: dict[str, float] = {
            str(sym): float(w)
            for sym, w in (prev_weights or {}).items()
            if w is not None and math.isfinite(float(w)) and float(w) > 0.0
        }

        if alpha_scores is None or alpha_scores.empty:
            return {}

        scores = alpha_scores.copy()
        scores.index = scores.index.astype(str)
        valid_scores = scores.dropna()
        if valid_scores.empty:
            return {}

        ind_series = industries.copy() if industries is not None else pd.Series(dtype=object)
        ind_series.index = ind_series.index.astype(str)

        mask_series = tradable_mask.copy() if tradable_mask is not None else pd.Series(dtype=bool)
        mask_series.index = mask_series.index.astype(str)
        tradable = mask_series.reindex(valid_scores.index).fillna(False).astype(bool)

        pct_rank = valid_scores.rank(pct=True, method="average")
        max_per_industry = max(1, int(math.floor(cfg.top_n * cfg.industry_cap + 1e-12)))

        selected: list[str] = []
        selected_set: set[str] = set()
        industry_counts: dict[str, int] = {}

        def _get_industry(sym: str) -> str:
            val = ind_series.get(sym, None)
            if val is None or (isinstance(val, float) and math.isnan(val)):
                return f"__UNKNOWN_{sym}"
            return str(val)

        def _can_add(sym: str) -> bool:
            if sym in selected_set or len(selected) >= cfg.top_n:
                return False
            ind = _get_industry(sym)
            return industry_counts.get(ind, 0) < max_per_industry

        def _add(sym: str) -> None:
            ind = _get_industry(sym)
            selected.append(sym)
            selected_set.add(sym)
            industry_counts[ind] = industry_counts.get(ind, 0) + 1

        # 1. Asymmetric rank buffer: retain qualifying existing holdings first.
        if use_buffer and prev:
            hold_threshold = 1.0 - cfg.hold_quantile
            held_candidates = [
                sym
                for sym in prev
                if sym in valid_scores.index
                and bool(tradable.get(sym, False))
                and float(pct_rank[sym]) >= hold_threshold
            ]
            held_candidates.sort(key=lambda s: float(valid_scores[s]), reverse=True)
            for sym in held_candidates:
                if _can_add(sym):
                    _add(sym)

        # 2. Fill remaining slots from top-ranked tradable candidates.
        tradable_scores = valid_scores[tradable].sort_values(ascending=False)
        if use_buffer:
            buy_threshold = 1.0 - cfg.buy_quantile
            # Pass 1: candidates meeting the entry buy_quantile threshold.
            for sym in tradable_scores.index:
                if len(selected) >= cfg.top_n:
                    break
                if float(pct_rank[sym]) >= buy_threshold and _can_add(sym):
                    _add(sym)
            # Pass 2: if universe is small or industry-constrained, fill remaining slots.
            if len(selected) < cfg.top_n:
                for sym in tradable_scores.index:
                    if len(selected) >= cfg.top_n:
                        break
                    if _can_add(sym):
                        _add(sym)
        else:
            for sym in tradable_scores.index:
                if len(selected) >= cfg.top_n:
                    break
                if _can_add(sym):
                    _add(sym)

        if not selected:
            return {}

        # 3. Allocate equal weights with strict stock and industry weight caps.
        target = self._allocate_capped_weights(selected, _get_industry)

        # 4. Apply no-trade zone against previous weights.
        if prev and cfg.min_trade_delta > 0.0:
            target = self._apply_no_trade_zone(target, prev, _get_industry)

        # 5. Apply optional turnover limit by blending with previous weights.
        if prev and cfg.turnover_limit is not None:
            turnover = self.compute_turnover(prev, target)
            if turnover > cfg.turnover_limit:
                blend = cfg.turnover_limit / turnover
                all_syms = set(prev.keys()) | set(target.keys())
                blended: dict[str, float] = {}
                for sym in all_syms:
                    w = (1.0 - blend) * prev.get(sym, 0.0) + blend * target.get(sym, 0.0)
                    if w > 1e-12:
                        blended[sym] = w
                target = blended

        return {sym: float(w) for sym, w in target.items() if w > 1e-12}

    def _allocate_capped_weights(
        self,
        selected: list[str],
        get_industry,
    ) -> dict[str, float]:
        """Water-filling equal-weight allocation respecting max_stock_weight and industry_cap."""
        cfg = self.config
        n = len(selected)
        if n == 0:
            return {}

        weights: dict[str, float] = {sym: 0.0 for sym in selected}
        ind_map: dict[str, str] = {sym: get_industry(sym) for sym in selected}
        remaining_budget = 1.0

        for _ in range(n + 5):
            if remaining_budget <= 1e-12:
                break

            ind_totals: dict[str, float] = {}
            for sym, w in weights.items():
                ind = ind_map[sym]
                ind_totals[ind] = ind_totals.get(ind, 0.0) + w

            active: list[str] = []
            for sym in selected:
                stock_room = cfg.max_stock_weight - weights[sym]
                ind_room = cfg.industry_cap - ind_totals.get(ind_map[sym], 0.0)
                if stock_room > 1e-12 and ind_room > 1e-12:
                    active.append(sym)

            if not active:
                break

            # Count active stocks per industry so industry headroom is shared evenly.
            active_per_ind: dict[str, int] = {}
            for sym in active:
                ind = ind_map[sym]
                active_per_ind[ind] = active_per_ind.get(ind, 0) + 1

            equal_share = remaining_budget / len(active)
            added = 0.0
            for sym in active:
                ind = ind_map[sym]
                stock_room = cfg.max_stock_weight - weights[sym]
                ind_share_room = (cfg.industry_cap - ind_totals.get(ind, 0.0)) / active_per_ind[ind]
                delta = min(equal_share, stock_room, ind_share_room)
                if delta > 0.0:
                    weights[sym] += delta
                    added += delta

            remaining_budget -= added
            if added <= 1e-12:
                break

        return {sym: w for sym, w in weights.items() if w > 1e-12}

    def _apply_no_trade_zone(
        self,
        target: dict[str, float],
        prev: dict[str, float],
        get_industry,
    ) -> dict[str, float]:
        """Suppress weight changes smaller than min_trade_delta while keeping total weight <= 1."""
        cfg = self.config
        delta_thresh = cfg.min_trade_delta
        adjusted: dict[str, float] = {}
        frozen: set[str] = set()

        all_syms = set(target.keys()) | set(prev.keys())
        for sym in all_syms:
            tw = target.get(sym, 0.0)
            pw = prev.get(sym, 0.0)
            if abs(tw - pw) < delta_thresh:
                if pw > 1e-12:
                    adjusted[sym] = pw
                    frozen.add(sym)
            else:
                if tw > 1e-12:
                    adjusted[sym] = tw

        total = sum(adjusted.values())
        if total <= 1e-12:
            return {}

        # If total weight exceeds 1.0, scale down unfrozen positions first, then all if needed.
        if total > 1.0 + 1e-12:
            excess = total - 1.0
            unfrozen = [s for s in adjusted if s not in frozen]
            unfrozen_sum = sum(adjusted[s] for s in unfrozen)
            if unfrozen_sum >= excess and unfrozen_sum > 1e-12:
                scale = (unfrozen_sum - excess) / unfrozen_sum
                for s in unfrozen:
                    adjusted[s] *= scale
            else:
                scale = 1.0 / total
                for s in adjusted:
                    adjusted[s] *= scale

        # Ensure industry_cap and max_stock_weight are not breached by frozen adjustments.
        ind_totals: dict[str, float] = {}
        for s, w in adjusted.items():
            if w > cfg.max_stock_weight:
                adjusted[s] = cfg.max_stock_weight
            ind = get_industry(s)
            ind_totals[ind] = ind_totals.get(ind, 0.0) + adjusted[s]

        for ind, ind_w in ind_totals.items():
            if ind_w > cfg.industry_cap + 1e-12:
                scale = cfg.industry_cap / ind_w
                for s in adjusted:
                    if get_industry(s) == ind:
                        adjusted[s] *= scale

        return {s: w for s, w in adjusted.items() if w > 1e-12}
