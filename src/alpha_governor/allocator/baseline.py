"""Fixed equal-weight Benchmark-0 baseline allocator (§6.4)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_BENCHMARK_GROUPS: tuple[str, ...] = tuple(f"SF{i:02d}" for i in range(2, 15))
DEFAULT_EXCLUDED_GROUPS: tuple[str, ...] = ("SF01", "SF15")
DEFAULT_SHORT_TRACK_GROUPS: tuple[str, ...] = ("SF02", "SF03")
DEFAULT_BASE_TRACK_GROUPS: tuple[str, ...] = ("SF13", "SF14")


def _waterfill_capped_equal(
    groups: list[str],
    total_weight: float,
    max_weight: float,
) -> dict[str, float]:
    """Distribute ``total_weight`` equally across ``groups`` subject to ``max_weight``."""
    if not groups or total_weight <= 0.0:
        return {g: 0.0 for g in groups}

    remaining_groups = list(groups)
    weights: dict[str, float] = {}
    remaining_total = float(total_weight)

    while remaining_groups and remaining_total > 1e-15:
        equal_share = remaining_total / len(remaining_groups)
        if equal_share <= max_weight + 1e-15:
            for g in remaining_groups:
                weights[g] = equal_share
            remaining_total = 0.0
            break
        # All remaining groups hit the cap.
        for g in remaining_groups:
            weights[g] = max_weight
        remaining_total = max(0.0, remaining_total - max_weight * len(remaining_groups))
        remaining_groups = []

    for g in groups:
        weights.setdefault(g, 0.0)
    return weights


class FixedEqualWeightBaseline:
    """§6.4 Benchmark-0 fixed equal-weight allocator across SF02..SF14.

    Excludes ``SF01`` (execution overlay) and ``SF15`` (shadow) and enforces:
    - ``base_track`` (``SF13`` + ``SF14``) = ``0.24`` (capped by ``max_group_weight`` per group)
    - ``short_track`` (``SF02`` + ``SF03``) <= ``0.25``
    - remaining weight split equally across ``SF04``..``SF12`` (and ``SF02``..``SF03``
      when equal allocation does not breach ``short_track_max``)
    - single-group weight <= ``0.15``
    - normalized weights summing to ``1.0``
    """

    def __init__(
        self,
        max_group_weight: float = 0.15,
        short_track_max: float = 0.25,
        base_track_target: float = 0.24,
        eligible_groups: Iterable[str] = DEFAULT_BENCHMARK_GROUPS,
        excluded_groups: Iterable[str] = DEFAULT_EXCLUDED_GROUPS,
        short_track_groups: Iterable[str] = DEFAULT_SHORT_TRACK_GROUPS,
        base_track_groups: Iterable[str] = DEFAULT_BASE_TRACK_GROUPS,
    ) -> None:
        self.max_group_weight = float(max_group_weight)
        self.short_track_max = float(short_track_max)
        self.base_track_target = float(base_track_target)
        self.eligible_groups = tuple(eligible_groups)
        self.excluded_groups = frozenset(excluded_groups)
        self.short_track_groups = frozenset(short_track_groups)
        self.base_track_groups = frozenset(base_track_groups)

    def _resolve_tracks(
        self,
        groups: list[str],
        group_meta: Any | None = None,
    ) -> tuple[list[str], list[str], list[str]]:
        """Partition ``groups`` into (short_track, core_track, base_track)."""
        short_set = set(self.short_track_groups)
        base_set = set(self.base_track_groups)

        if group_meta is not None:
            meta_map = _extract_meta_map(group_meta)
            for gid, info in meta_map.items():
                track = str(info.get("track", "")).strip().lower()
                if track in {"short", "short_track"}:
                    short_set.add(gid)
                    base_set.discard(gid)
                elif track in {"base", "base_track"}:
                    base_set.add(gid)
                    short_set.discard(gid)

        short_groups = [g for g in groups if g in short_set]
        base_groups = [g for g in groups if g in base_set and g not in short_set]
        core_groups = [g for g in groups if g not in short_set and g not in base_set]
        return short_groups, core_groups, base_groups

    def allocate(
        self,
        asof_date: Any | None = None,
        metrics_df: pd.DataFrame | None = None,
        corr_matrix: pd.DataFrame | None = None,
        states: Mapping[str, Any] | None = None,
        prev_weights: Mapping[str, float] | None = None,
        group_meta: Any | None = None,
        active_groups: Iterable[str] | None = None,
    ) -> dict[str, float]:
        """Return normalized fixed Benchmark-0 weights summing to 1.0."""
        del asof_date, metrics_df, corr_matrix, states, prev_weights

        if active_groups is not None:
            candidates = [g for g in active_groups if g not in self.excluded_groups]
        else:
            candidates = [g for g in self.eligible_groups if g not in self.excluded_groups]

        # Preserve order while deduplicating.
        groups = list(dict.fromkeys(candidates))
        if not groups:
            return {}

        short_groups, core_groups, base_groups = self._resolve_tracks(groups, group_meta)

        # 1. Allocate base_track target (0.24 for SF13+SF14), respecting single-group cap.
        base_cap = len(base_groups) * self.max_group_weight
        base_total = min(self.base_track_target, base_cap, 1.0) if base_groups else 0.0
        base_weights = _waterfill_capped_equal(base_groups, base_total, self.max_group_weight)
        base_actual = sum(base_weights.values())

        # 2. Allocate remaining weight across non-base groups (short + core).
        remaining = max(0.0, 1.0 - base_actual)
        non_base = short_groups + core_groups

        if not non_base:
            weights = dict(base_weights)
        else:
            provisional = _waterfill_capped_equal(non_base, remaining, self.max_group_weight)
            short_sum = sum(provisional[g] for g in short_groups)

            if short_groups and short_sum > self.short_track_max + 1e-12:
                short_cap = min(self.short_track_max, len(short_groups) * self.max_group_weight)
                short_weights = _waterfill_capped_equal(
                    short_groups, short_cap, self.max_group_weight
                )
                core_rem = max(0.0, remaining - sum(short_weights.values()))
                core_weights = _waterfill_capped_equal(
                    core_groups, core_rem, self.max_group_weight
                )
                weights = {**short_weights, **core_weights, **base_weights}
            else:
                weights = {**provisional, **base_weights}

        # 3. If single-group caps left unallocated residual, distribute to uncapped groups.
        total = sum(weights.values())
        if total < 1.0 - 1e-12:
            residual = 1.0 - total
            # Prefer core -> short (within short cap) -> base (within single-group cap).
            for bucket, bucket_cap in (
                (core_groups, len(core_groups) * self.max_group_weight),
                (short_groups, min(self.short_track_max, len(short_groups) * self.max_group_weight)),
                (base_groups, len(base_groups) * self.max_group_weight),
            ):
                if residual <= 1e-12 or not bucket:
                    continue
                bucket_sum = sum(weights[g] for g in bucket)
                bucket_headroom = max(0.0, bucket_cap - bucket_sum)
                add_bucket = min(residual, bucket_headroom)
                if add_bucket <= 1e-12:
                    continue
                uncapped = [g for g in bucket if weights[g] < self.max_group_weight - 1e-12]
                while uncapped and add_bucket > 1e-12:
                    share = add_bucket / len(uncapped)
                    next_uncapped: list[str] = []
                    for g in uncapped:
                        room = self.max_group_weight - weights[g]
                        delta = min(share, room)
                        weights[g] += delta
                        add_bucket -= delta
                        residual -= delta
                        if weights[g] < self.max_group_weight - 1e-12:
                            next_uncapped.append(g)
                    if len(next_uncapped) == len(uncapped):
                        break
                    uncapped = next_uncapped

        # 4. Normalize strictly to 1.0.
        total = sum(weights.values())
        if total > 0.0:
            weights = {g: float(weights[g] / total) for g in groups}
        else:
            equal = 1.0 / len(groups)
            weights = {g: float(equal) for g in groups}

        return weights

    def combine_predictions(
        self,
        super_scores_today: pd.DataFrame,
        weights: Mapping[str, float] | None = None,
    ) -> pd.Series:
        """Combine cross-sectional group scores into a unified alpha prediction series."""
        w = dict(weights) if weights is not None else self.allocate()
        return _combine_cross_sectional_scores(super_scores_today, w)


def _extract_meta_map(group_meta: Any) -> dict[str, dict[str, Any]]:
    """Normalize ``group_meta`` (dict, DataFrame, or mapping of objects) to dict[str, dict]."""
    result: dict[str, dict[str, Any]] = {}
    if group_meta is None:
        return result

    if isinstance(group_meta, pd.DataFrame):
        df = group_meta.copy()
        if "group_id" in df.columns:
            df = df.set_index("group_id")
        for gid, row in df.iterrows():
            result[str(gid)] = row.to_dict()
        return result

    if isinstance(group_meta, Mapping):
        for gid, val in group_meta.items():
            if isinstance(val, Mapping):
                result[str(gid)] = dict(val)
            else:
                attrs = {
                    k: getattr(val, k)
                    for k in ("track", "role", "anchor_weight", "status", "state")
                    if hasattr(val, k)
                }
                result[str(gid)] = attrs
    return result


def _combine_cross_sectional_scores(
    super_scores_today: pd.DataFrame,
    weights: Mapping[str, float],
) -> pd.Series:
    """Weighted cross-sectional combination of group super-scores into ``Series(index=symbol)``."""
    if super_scores_today is None or super_scores_today.empty:
        return pd.Series(dtype=float, name="alpha_pred")

    df = super_scores_today
    # Support long-format input (symbol, group_id, score/super_score/value).
    if "symbol" in df.columns and "group_id" in df.columns:
        value_col = next(
            (c for c in ("score", "super_score", "prediction", "alpha", "value") if c in df.columns),
            None,
        )
        if value_col is None:
            numeric_cols = [
                c for c in df.columns if c not in {"symbol", "group_id", "date", "asof_date"}
            ]
            if not numeric_cols:
                return pd.Series(dtype=float, name="alpha_pred")
            value_col = numeric_cols[0]
        df = df.pivot_table(index="symbol", columns="group_id", values=value_col, aggfunc="last")

    index = df.index
    if index.name is None:
        index = index.rename("symbol")

    active_cols = [g for g, w in weights.items() if g in df.columns and float(w) > 0.0]
    if not active_cols:
        return pd.Series(np.nan, index=index, dtype=float, name="alpha_pred")

    score_mat = df[active_cols].astype(float)
    w_vec = np.array([float(weights[g]) for g in active_cols], dtype=float)

    valid_mask = np.isfinite(score_mat.to_numpy(dtype=float))
    safe_scores = np.where(valid_mask, score_mat.to_numpy(dtype=float), 0.0)
    weighted_sum = safe_scores @ w_vec
    weight_denom = valid_mask.astype(float) @ w_vec

    combined = np.where(
        weight_denom > 0.0,
        weighted_sum / np.where(weight_denom > 0.0, weight_denom, 1.0),
        np.nan,
    )
    return pd.Series(combined, index=index, dtype=float, name="alpha_pred")
