"""Two-layer dynamic group allocator and cross-sectional alpha combiner."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .baseline import (
    DEFAULT_BASE_TRACK_GROUPS,
    DEFAULT_SHORT_TRACK_GROUPS,
    FixedEqualWeightBaseline,
    _combine_cross_sectional_scores,
    _extract_meta_map,
)

ELIGIBLE_STATES = frozenset({"ACTIVE", "COOLDOWN"})
OVERLAY_ROLES = frozenset({"execution_overlay", "overlay", "execution"})


@dataclass
class AllocatorConfig:
    """Configuration for the two-layer dynamic group allocator."""

    max_group_weight: float = 0.15
    short_track_max: float = 0.30
    base_track_min: float = 0.20
    base_track_max: float = 0.25
    max_weight_delta: float = 0.03
    switch_penalty: float = 0.15
    anchor_blend: float = 0.60
    redundancy_penalty: float = 0.20
    cooldown_cap_ratio: float = 0.50
    softmax_temperature: float = 1.0
    excluded_groups: tuple[str, ...] = ("SF01",)
    short_track_groups: tuple[str, ...] = DEFAULT_SHORT_TRACK_GROUPS
    base_track_groups: tuple[str, ...] = DEFAULT_BASE_TRACK_GROUPS


def _normalize_state(state_val: Any) -> str:
    """Normalize enum or string lifecycle state to uppercase string."""
    if state_val is None:
        return ""
    if hasattr(state_val, "value"):
        return str(state_val.value).strip().upper()
    if hasattr(state_val, "name"):
        return str(state_val.name).strip().upper()
    return str(state_val).strip().upper()


def _project_box_simplex(
    targets: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    total: float,
) -> np.ndarray:
    """Euclidean projection of ``targets`` onto {w in [lower, upper] : sum(w) == total}."""
    n = len(targets)
    if n == 0:
        return np.array([], dtype=float)

    lo = np.asarray(lower, dtype=float)
    hi = np.maximum(lo, np.asarray(upper, dtype=float))
    t = np.asarray(targets, dtype=float)

    sum_lo = float(lo.sum())
    sum_hi = float(hi.sum())
    if total <= sum_lo + 1e-15:
        return lo.copy()
    if total >= sum_hi - 1e-15:
        return hi.copy()

    lam_low = float(np.min(lo - t)) - 1.0
    lam_high = float(np.max(hi - t)) + 1.0
    for _ in range(80):
        lam_mid = 0.5 * (lam_low + lam_high)
        s = float(np.clip(t + lam_mid, lo, hi).sum())
        if s < total:
            lam_low = lam_mid
        else:
            lam_high = lam_mid
    return np.clip(t + 0.5 * (lam_low + lam_high), lo, hi)


def _project_three_track_weights(
    groups: list[str],
    targets: dict[str, float],
    lower_bounds: dict[str, float],
    upper_bounds: dict[str, float],
    short_groups: list[str],
    base_groups: list[str],
    core_groups: list[str],
    short_track_max: float,
    base_track_min: float,
    base_track_max: float,
) -> tuple[dict[str, float], bool]:
    """Project weights onto group box bounds + track bounds + unit simplex.

    Returns ``(weights, feasible)`` where ``feasible`` indicates whether the
    provided box bounds admitted an exact sum-to-1.0 solution respecting all
    track constraints.
    """
    buckets = [short_groups, base_groups, core_groups]
    bucket_lo = np.zeros(3, dtype=float)
    bucket_hi = np.zeros(3, dtype=float)
    bucket_target = np.zeros(3, dtype=float)

    for idx, b_groups in enumerate(buckets):
        if not b_groups:
            continue
        lo_sum = sum(lower_bounds[g] for g in b_groups)
        hi_sum = sum(upper_bounds[g] for g in b_groups)
        t_sum = sum(
            float(np.clip(targets[g], lower_bounds[g], upper_bounds[g]))
            for g in b_groups
        )
        bucket_lo[idx] = lo_sum
        bucket_hi[idx] = hi_sum
        bucket_target[idx] = t_sum

    if short_groups:
        bucket_hi[0] = min(bucket_hi[0], short_track_max)
    if base_groups:
        bucket_lo[1] = max(bucket_lo[1], base_track_min)
        bucket_hi[1] = min(bucket_hi[1], base_track_max)

    feasible = (
        bool(np.all(bucket_lo <= bucket_hi + 1e-12))
        and float(bucket_lo.sum()) <= 1.0 + 1e-12
        and float(bucket_hi.sum()) >= 1.0 - 1e-12
    )
    if not feasible:
        return {}, False

    bucket_hi = np.maximum(bucket_lo, bucket_hi)
    bucket_totals = _project_box_simplex(bucket_target, bucket_lo, bucket_hi, 1.0)

    weights: dict[str, float] = {}
    for idx, b_groups in enumerate(buckets):
        if not b_groups:
            continue
        t_vec = np.array([targets[g] for g in b_groups], dtype=float)
        lo_vec = np.array([lower_bounds[g] for g in b_groups], dtype=float)
        hi_vec = np.array([upper_bounds[g] for g in b_groups], dtype=float)
        w_vec = _project_box_simplex(t_vec, lo_vec, hi_vec, float(bucket_totals[idx]))
        for g, w_val in zip(b_groups, w_vec):
            weights[g] = float(w_val)

    total = sum(weights.get(g, 0.0) for g in groups)
    if total > 0.0 and abs(total - 1.0) > 1e-14:
        weights = {g: float(weights.get(g, 0.0) / total) for g in groups}
    else:
        weights = {g: float(weights.get(g, 0.0)) for g in groups}
    return weights, True


class DynamicGroupAllocator:
    """Two-layer dynamic group allocator with anchor blending, hysteresis, and track caps."""

    def __init__(
        self,
        config: AllocatorConfig | None = None,
        anchor_baseline: FixedEqualWeightBaseline | None = None,
    ) -> None:
        self.config = config if config is not None else AllocatorConfig()
        self.anchor_baseline = (
            anchor_baseline
            if anchor_baseline is not None
            else FixedEqualWeightBaseline(
                max_group_weight=self.config.max_group_weight,
                short_track_max=min(0.25, self.config.short_track_max),
                base_track_target=min(
                    max(0.24, self.config.base_track_min),
                    self.config.base_track_max,
                ),
                short_track_groups=self.config.short_track_groups,
                base_track_groups=self.config.base_track_groups,
            )
        )

    def _collect_eligible_groups(
        self,
        metrics_df: pd.DataFrame | None,
        states: Mapping[str, Any] | None,
        prev_weights: Mapping[str, float] | None,
        meta_map: dict[str, dict[str, Any]],
    ) -> tuple[list[str], dict[str, str], dict[str, str]]:
        """Filter candidate groups to ACTIVE and COOLDOWN, excluding SF01 and overlays."""
        ordered_candidates: list[str] = []

        def _add_many(items: Any) -> None:
            for item in items:
                gid = str(item)
                if gid not in ordered_candidates:
                    ordered_candidates.append(gid)

        if states:
            _add_many(states.keys())
        if metrics_df is not None and not metrics_df.empty:
            if "group_id" in metrics_df.columns:
                _add_many(metrics_df["group_id"].dropna().tolist())
            else:
                _add_many(metrics_df.index.tolist())
        if meta_map:
            _add_many(meta_map.keys())
        if prev_weights:
            _add_many(prev_weights.keys())

        excluded_reasons: dict[str, str] = {}
        eligible: list[str] = []
        eligible_states: dict[str, str] = {}

        excluded_set = set(self.config.excluded_groups)
        for gid in ordered_candidates:
            if gid in excluded_set:
                excluded_reasons[gid] = "excluded_group"
                continue

            info = meta_map.get(gid, {})
            role = str(info.get("role", "")).strip().lower()
            if role in OVERLAY_ROLES:
                excluded_reasons[gid] = f"excluded_role:{role}"
                continue

            if states is not None and len(states) > 0:
                if gid not in states:
                    excluded_reasons[gid] = "missing_state"
                    continue
                norm_state = _normalize_state(states[gid])
            else:
                norm_state = _normalize_state(info.get("state") or info.get("status") or "ACTIVE")

            if norm_state not in ELIGIBLE_STATES:
                excluded_reasons[gid] = f"ineligible_state:{norm_state or 'UNKNOWN'}"
                continue

            eligible.append(gid)
            eligible_states[gid] = norm_state

        return eligible, eligible_states, excluded_reasons

    def _resolve_tracks(
        self,
        groups: list[str],
        meta_map: dict[str, dict[str, Any]],
    ) -> tuple[list[str], list[str], list[str]]:
        """Partition eligible groups into (short_track, base_track, core_track)."""
        short_set = set(self.config.short_track_groups)
        base_set = set(self.config.base_track_groups)

        for gid in groups:
            track = str(meta_map.get(gid, {}).get("track", "")).strip().lower()
            if track in {"short", "short_track"}:
                short_set.add(gid)
                base_set.discard(gid)
            elif track in {"base", "base_track"}:
                base_set.add(gid)
                short_set.discard(gid)

        short_groups = [g for g in groups if g in short_set]
        base_groups = [g for g in groups if g in base_set and g not in short_set]
        core_groups = [g for g in groups if g not in short_set and g not in base_set]
        return short_groups, base_groups, core_groups

    def _compute_anchor_weights(
        self,
        eligible_groups: list[str],
        meta_map: dict[str, dict[str, Any]],
    ) -> dict[str, float]:
        """Compute static anchor weights over ``eligible_groups``."""
        if not eligible_groups:
            return {}

        if meta_map and all(
            "anchor_weight" in meta_map.get(g, {})
            and np.isfinite(float(meta_map[g]["anchor_weight"]))
            and float(meta_map[g]["anchor_weight"]) >= 0.0
            for g in eligible_groups
        ):
            raw = {g: float(meta_map[g]["anchor_weight"]) for g in eligible_groups}
            total = sum(raw.values())
            if total > 0.0:
                return {g: raw[g] / total for g in eligible_groups}

        baseline = FixedEqualWeightBaseline(
            max_group_weight=self.config.max_group_weight,
            short_track_max=min(0.25, self.config.short_track_max),
            base_track_target=min(
                max(0.24, self.config.base_track_min),
                self.config.base_track_max,
            ),
            excluded_groups=self.config.excluded_groups,
            short_track_groups=self.config.short_track_groups,
            base_track_groups=self.config.base_track_groups,
        )
        return baseline.allocate(group_meta=meta_map, active_groups=eligible_groups)

    def _extract_group_metrics(
        self,
        asof_date: Any,
        metrics_df: pd.DataFrame | None,
        eligible_groups: list[str],
    ) -> dict[str, dict[str, float]]:
        """Extract ``expected_icir`` and ``stability_penalty`` per eligible group."""
        result = {
            g: {"expected_icir": 0.0, "stability_penalty": 0.0}
            for g in eligible_groups
        }
        if metrics_df is None or metrics_df.empty:
            return result

        df = metrics_df.copy()
        date_col = next((c for c in ("asof_date", "date", "trade_date") if c in df.columns), None)
        if date_col is not None and asof_date is not None:
            try:
                cutoff = pd.Timestamp(asof_date)
                df_dates = pd.to_datetime(df[date_col])
                filtered = df.loc[df_dates <= cutoff]
                if not filtered.empty:
                    df = filtered.sort_values(date_col)
            except (TypeError, ValueError):
                pass

        if "group_id" in df.columns:
            df = df.groupby("group_id", sort=False).last()
        else:
            df = df[~df.index.duplicated(keep="last")]

        icir_cols = (
            "expected_icir",
            "ewm_icir",
            "icir",
            "rank_icir",
            "icir_60d",
            "icir_20d",
            "rolling_icir",
            "sharpe",
        )
        stab_pen_cols = ("stability_penalty",)
        stab_score_cols = ("stability_score", "stability")
        vol_cols = ("ic_std", "icir_std", "rank_ic_std", "ic_vol")

        for g in eligible_groups:
            if g not in df.index:
                continue
            row = df.loc[g]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[-1]

            icir_val = 0.0
            for col in icir_cols:
                if col in row.index and pd.notna(row[col]):
                    val = float(row[col])
                    if np.isfinite(val):
                        icir_val = val
                        break

            stab_pen = 0.0
            found_stab = False
            for col in stab_pen_cols:
                if col in row.index and pd.notna(row[col]):
                    val = float(row[col])
                    if np.isfinite(val):
                        stab_pen = max(0.0, val)
                        found_stab = True
                        break
            if not found_stab:
                for col in stab_score_cols:
                    if col in row.index and pd.notna(row[col]):
                        val = float(row[col])
                        if np.isfinite(val):
                            stab_pen = max(0.0, 1.0 - val)
                            found_stab = True
                            break
            if not found_stab:
                for col in vol_cols:
                    if col in row.index and pd.notna(row[col]):
                        val = float(row[col])
                        if np.isfinite(val):
                            stab_pen = max(0.0, val)
                            break

            result[g] = {
                "expected_icir": icir_val,
                "stability_penalty": stab_pen,
            }
        return result

    def _compute_avg_abs_corr(
        self,
        corr_matrix: pd.DataFrame | Mapping[str, Mapping[str, float]] | None,
        eligible_groups: list[str],
    ) -> dict[str, float]:
        """Compute average off-diagonal absolute correlation per eligible group."""
        avg_corr = {g: 0.0 for g in eligible_groups}
        if corr_matrix is None or len(eligible_groups) <= 1:
            return avg_corr

        if isinstance(corr_matrix, pd.DataFrame):
            corr_df = corr_matrix
        else:
            corr_df = pd.DataFrame(corr_matrix)

        if corr_df.empty:
            return avg_corr

        present = [g for g in eligible_groups if g in corr_df.index and g in corr_df.columns]
        if len(present) <= 1:
            return avg_corr

        sub = corr_df.loc[present, present].astype(float).abs()
        arr = sub.to_numpy(dtype=float, copy=True)
        np.fill_diagonal(arr, np.nan)

        for idx, g in enumerate(present):
            row = arr[idx]
            finite = row[np.isfinite(row)]
            avg_corr[g] = float(finite.mean()) if len(finite) > 0 else 0.0

        return avg_corr

    def _dynamic_tilt_weights(
        self,
        eligible_groups: list[str],
        utilities: dict[str, float],
    ) -> dict[str, float]:
        """Convert group utility scores to positive Layer-1 dynamic tilt weights summing to 1."""
        if not eligible_groups:
            return {}
        u = np.array([utilities[g] for g in eligible_groups], dtype=float)
        temp = max(float(self.config.softmax_temperature), 1e-6)
        u_shift = (u - np.max(u)) / temp
        exp_u = np.exp(np.clip(u_shift, -50.0, 0.0))
        denom = float(exp_u.sum())
        if denom <= 0.0 or not np.isfinite(denom):
            equal = 1.0 / len(eligible_groups)
            return {g: equal for g in eligible_groups}
        return {g: float(val / denom) for g, val in zip(eligible_groups, exp_u)}

    def allocate(
        self,
        asof_date: Any,
        metrics_df: pd.DataFrame | None,
        corr_matrix: pd.DataFrame | Mapping[str, Mapping[str, float]] | None,
        states: Mapping[str, Any] | None,
        prev_weights: Mapping[str, float] | None,
        group_meta: Any | None = None,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        """Compute constrained two-layer dynamic group weights and diagnostics.

        Returns
        -------
        weights : dict[str, float]
            Normalized group weights summing to 1.0 across eligible groups.
        diagnostics : dict[str, Any]
            Detailed audit record of utility components, anchor/dynamic blends,
            hysteresis decisions, track totals, and constraint enforcement.
        """
        meta_map = _extract_meta_map(group_meta)
        eligible, eligible_states, excluded_reasons = self._collect_eligible_groups(
            metrics_df=metrics_df,
            states=states,
            prev_weights=prev_weights,
            meta_map=meta_map,
        )

        if not eligible:
            return {}, {
                "asof_date": str(asof_date) if asof_date is not None else None,
                "eligible_groups": [],
                "excluded_groups": excluded_reasons,
                "hysteresis_triggered": False,
                "turnover": 0.0,
            }

        short_groups, base_groups, core_groups = self._resolve_tracks(eligible, meta_map)

        # 1. Static anchor weights and per-group upper caps (COOLDOWN capped at 0.5x anchor).
        anchor_weights = self._compute_anchor_weights(eligible, meta_map)
        hard_upper: dict[str, float] = {}
        cooldown_groups: list[str] = []
        for g in eligible:
            cap = float(self.config.max_group_weight)
            if eligible_states[g] == "COOLDOWN":
                cooldown_groups.append(g)
                cap = min(cap, float(self.config.cooldown_cap_ratio) * anchor_weights[g])
            hard_upper[g] = max(0.0, cap)

        # 2. Utility score: expected_icir - stability_penalty - redundancy_penalty * avg_abs_corr.
        metric_vals = self._extract_group_metrics(asof_date, metrics_df, eligible)
        avg_abs_corr = self._compute_avg_abs_corr(corr_matrix, eligible)
        utilities: dict[str, float] = {}
        for g in eligible:
            u = (
                metric_vals[g]["expected_icir"]
                - metric_vals[g]["stability_penalty"]
                - float(self.config.redundancy_penalty) * avg_abs_corr[g]
            )
            utilities[g] = float(u)

        # 3. Layer-1 dynamic tilt + Layer-2 static anchor blend (default 60% anchor / 40% dynamic).
        dynamic_weights = self._dynamic_tilt_weights(eligible, utilities)
        alpha = float(np.clip(self.config.anchor_blend, 0.0, 1.0))
        blended_weights = {
            g: alpha * anchor_weights[g] + (1.0 - alpha) * dynamic_weights[g]
            for g in eligible
        }

        # 4. Switch cost / hysteresis + single-period weight change cap.
        has_prev = prev_weights is not None and len(prev_weights) > 0
        prev_aligned = {g: float(prev_weights.get(g, 0.0)) for g in eligible} if has_prev else {}
        hysteresis_triggered = False
        raw_utility_gain = 0.0
        switch_cost = 0.0
        target_weights = dict(blended_weights)

        if has_prev:
            prev_sum = sum(prev_aligned.values())
            prev_norm = (
                {g: prev_aligned[g] / prev_sum for g in eligible}
                if prev_sum > 0.0
                else dict(anchor_weights)
            )
            proposed_turnover = 0.5 * sum(
                abs(blended_weights[g] - prev_norm[g]) for g in eligible
            )
            raw_utility_gain = sum(
                (blended_weights[g] - prev_norm[g]) * utilities[g] for g in eligible
            )
            switch_cost = float(self.config.switch_penalty) * proposed_turnover
            net_gain = raw_utility_gain - switch_cost

            if proposed_turnover > 1e-12 and net_gain <= 0.0:
                hysteresis_triggered = True
                target_weights = dict(prev_aligned)
            elif proposed_turnover > 1e-12 and raw_utility_gain > 0.0:
                step_scale = float(np.clip(net_gain / raw_utility_gain, 0.0, 1.0))
                target_weights = {
                    g: prev_norm[g] + step_scale * (blended_weights[g] - prev_norm[g])
                    for g in eligible
                }

        # 5. Enforce single-group cap, COOLDOWN cap, track caps, and delta cap via exact projection.
        hard_lower = {g: 0.0 for g in eligible}
        delta_cap_relaxed = False

        eff_base_min = float(self.config.base_track_min) if base_groups else 0.0
        eff_base_max = float(self.config.base_track_max) if base_groups else 0.0
        if base_groups:
            max_possible_base = sum(hard_upper[g] for g in base_groups)
            eff_base_min = min(eff_base_min, max_possible_base)
            eff_base_max = max(eff_base_min, min(eff_base_max, max_possible_base))

        eff_short_max = float(self.config.short_track_max) if short_groups else 0.0

        final_weights: dict[str, float] = {}
        feasible = False

        if has_prev:
            delta_lo: dict[str, float] = {}
            delta_hi: dict[str, float] = {}
            max_delta = float(self.config.max_weight_delta)
            for g in eligible:
                hi = min(hard_upper[g], prev_aligned[g] + max_delta)
                lo = max(0.0, prev_aligned[g] - max_delta)
                if lo > hi:
                    lo = hi
                delta_lo[g] = lo
                delta_hi[g] = hi

            final_weights, feasible = _project_three_track_weights(
                groups=eligible,
                targets=target_weights,
                lower_bounds=delta_lo,
                upper_bounds=delta_hi,
                short_groups=short_groups,
                base_groups=base_groups,
                core_groups=core_groups,
                short_track_max=eff_short_max,
                base_track_min=eff_base_min,
                base_track_max=eff_base_max,
            )
            if not feasible:
                delta_cap_relaxed = True

        if not feasible:
            final_weights, feasible = _project_three_track_weights(
                groups=eligible,
                targets=target_weights,
                lower_bounds=hard_lower,
                upper_bounds=hard_upper,
                short_groups=short_groups,
                base_groups=base_groups,
                core_groups=core_groups,
                short_track_max=eff_short_max,
                base_track_min=eff_base_min,
                base_track_max=eff_base_max,
            )

        if not feasible:
            clipped = {
                g: float(np.clip(target_weights[g], 0.0, hard_upper[g]))
                for g in eligible
            }
            s = sum(clipped.values())
            if s > 0.0:
                final_weights = {g: clipped[g] / s for g in eligible}
            else:
                equal = 1.0 / len(eligible)
                final_weights = {g: equal for g in eligible}

        # 6. Compute post-projection diagnostics.
        short_total = sum(final_weights[g] for g in short_groups)
        base_total = sum(final_weights[g] for g in base_groups)
        core_total = sum(final_weights[g] for g in core_groups)

        if has_prev:
            all_keys = set(final_weights) | set(prev_weights or {})
            turnover = 0.5 * sum(
                abs(final_weights.get(g, 0.0) - float((prev_weights or {}).get(g, 0.0)))
                for g in all_keys
            )
            max_abs_delta = max(
                (abs(final_weights[g] - prev_aligned[g]) for g in eligible),
                default=0.0,
            )
        else:
            turnover = 0.0
            max_abs_delta = 0.0

        diagnostics: dict[str, Any] = {
            "asof_date": str(asof_date) if asof_date is not None else None,
            "eligible_groups": eligible,
            "cooldown_groups": cooldown_groups,
            "excluded_groups": excluded_reasons,
            "utilities": utilities,
            "expected_icir": {g: metric_vals[g]["expected_icir"] for g in eligible},
            "stability_penalty": {g: metric_vals[g]["stability_penalty"] for g in eligible},
            "avg_abs_corr": avg_abs_corr,
            "anchor_weights": anchor_weights,
            "dynamic_weights": dynamic_weights,
            "blended_weights": blended_weights,
            "hysteresis_triggered": hysteresis_triggered,
            "raw_utility_gain": float(raw_utility_gain),
            "switch_cost": float(switch_cost),
            "delta_cap_relaxed": delta_cap_relaxed,
            "turnover": float(turnover),
            "max_abs_delta": float(max_abs_delta),
            "track_weights": {
                "short_track": float(short_total),
                "base_track": float(base_total),
                "core_track": float(core_total),
            },
            "weight_sum": float(sum(final_weights.values())),
        }
        return final_weights, diagnostics

    def combine_predictions(
        self,
        super_scores_today: pd.DataFrame,
        weights: Mapping[str, float],
    ) -> pd.Series:
        """Combine cross-sectional group super-scores into a unified alpha prediction Series."""
        return _combine_cross_sectional_scores(super_scores_today, weights)
