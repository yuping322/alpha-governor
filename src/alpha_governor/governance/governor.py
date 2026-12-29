"""Unified Alpha Governor v11.0 fusing v9 causal shrunk-IR and v10 bounded-rank governance.

Zero hardcoded factor recipes, zero pool-specialist allowlist literals, and zero
factor-name substring matching. All factor weights, families, pool allowlists,
regime affinities, and avoidance gate rules are supplied explicitly via ``FactorMeta``
or ``UnifiedGovernorConfig``.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from .._validation import (
    reject_bool_numeric,
    require_bool,
    require_float,
    require_int,
    require_unique_str_index,
    sanitize_finite_weights,
)
from ..clustering import apply_neutralization
from ..clustering.stock_cluster import META_HIGH_VOL, META_LOW_VOL
from ..contracts import (
    BinaryGateRule,
    ContinuousAvoidGateRule,
    FactorMeta,
    NeutralizeMode,
    RegimeState,
)
from .lifecycle import LifecycleManager
from .regime_tilt import BoundedRegimeTilter
from .weights import (
    _enforce_simplex_caps,
    apply_crowding_discount,
    compute_correlation_penalty,
    compute_shrunk_ir,
    project_capped_weights,
    resolve_family_map,
)

WeightMode = Literal["static_prior", "causal_shrunk_ir"]
_ALPHA_RANKING_ROUTES: frozenset[str] = frozenset(
    {"MAIN_POOL", "CONDITIONAL_REGIME"}
)


def bounded_rank_percentile(series: pd.Series, concave_power: float = 1.0) -> pd.Series:
    """Map cross-section strictly into ``[0, 1]`` rank percentiles."""
    cp = require_float(concave_power, "concave_power", min_exclusive=0.0)
    reject_bool_numeric(series, "series")
    numeric = pd.to_numeric(series, errors="coerce").astype(np.float64)
    valid = numeric[np.isfinite(numeric)]
    out = pd.Series(np.nan, index=series.index, dtype=np.float64)
    if len(valid) < 2:
        if len(valid) == 1:
            out.loc[valid.index] = 0.5
        return out
    pct = valid.rank(method="average", pct=True).astype(np.float64)
    if cp != 1.0:
        pct = np.power(pct.clip(0.0, 1.0), cp)
    out.loc[valid.index] = pct
    return out


@dataclass(frozen=True)
class UnifiedGovernorConfig:
    """Unified configuration covering ``static_prior`` (v10) and ``causal_shrunk_ir`` (v9)."""

    weight_mode: WeightMode = "static_prior"
    pool_id: str | None = None

    # Shared lifecycle & crowding controls
    use_lifecycle_gate: bool = True
    use_crowding_discount: bool = False
    crowding_start_pct: float = 0.80
    crowding_max_discount: float = 0.35

    # Shared Stage-1 gate safety & neutralization controls
    max_total_exclusion_pct: float = 0.35
    neutralize_mode: NeutralizeMode = "none"
    cluster_blend: float = 0.25
    min_group_size: int = 3
    concave_power: float = 1.0
    continuous_avoid_gates: tuple[ContinuousAvoidGateRule, ...] = ()
    binary_avoid_gates: tuple[BinaryGateRule, ...] = ()

    # static_prior (v10) controls
    use_regime_tilt: bool = True
    regime_tilt_min: float = 0.70
    regime_tilt_max: float = 1.30
    enforce_pool_allowlist: bool = True

    # causal_shrunk_ir (v9) controls
    horizon_days: int = 20
    rolling_window_days: int = 252
    expanding_blend: float = 0.75
    shrinkage_k: float = 12.0
    factor_cap: float = 0.15
    family_cap: float = 0.30
    long_ir_threshold: float = 0.05
    veto_ir_threshold: float = 0.10
    ema_alpha: float = 0.25
    veto_drop_pct: float = 0.35
    corr_penalty_threshold: float = 0.35
    corr_max_penalty: float = 0.75
    use_corr_penalty: bool = True
    use_meta_cluster_weights: bool = False
    meta_local_blend: float = 0.30

    def __post_init__(self) -> None:
        if self.weight_mode not in ("static_prior", "causal_shrunk_ir"):
            raise ValueError(
                f"Unsupported weight_mode: {self.weight_mode!r}. "
                "Expected 'static_prior' or 'causal_shrunk_ir'."
            )
        if self.neutralize_mode not in ("none", "ward_cluster", "industry_cluster_blend"):
            raise ValueError(
                f"Unsupported neutralize_mode: {self.neutralize_mode!r}. "
                "Expected 'none', 'ward_cluster', or 'industry_cluster_blend'."
            )
        for bname in (
            "use_lifecycle_gate",
            "use_crowding_discount",
            "use_regime_tilt",
            "enforce_pool_allowlist",
            "use_corr_penalty",
            "use_meta_cluster_weights",
        ):
            require_bool(getattr(self, bname), bname)
        require_float(self.crowding_start_pct, "crowding_start_pct", min_value=0.0, max_exclusive=1.0)
        require_float(self.crowding_max_discount, "crowding_max_discount", min_value=0.0, max_exclusive=1.0)
        require_float(self.max_total_exclusion_pct, "max_total_exclusion_pct", min_value=0.0, max_value=1.0)
        require_float(self.cluster_blend, "cluster_blend", min_value=0.0, max_value=1.0)
        require_int(self.min_group_size, "min_group_size", min_value=1)
        require_float(self.concave_power, "concave_power", min_exclusive=0.0)
        tmin = require_float(self.regime_tilt_min, "regime_tilt_min", min_value=0.70, max_value=1.30)
        tmax = require_float(self.regime_tilt_max, "regime_tilt_max", min_value=0.70, max_value=1.30)
        if tmin > tmax:
            raise ValueError(f"regime_tilt_min ({tmin}) must be <= regime_tilt_max ({tmax})")
        require_int(self.horizon_days, "horizon_days", min_value=1)
        require_int(self.rolling_window_days, "rolling_window_days", min_value=2)
        require_float(self.expanding_blend, "expanding_blend", min_value=0.0, max_value=1.0)
        require_float(self.shrinkage_k, "shrinkage_k", min_value=0.0)
        require_float(self.factor_cap, "factor_cap", min_exclusive=0.0, max_value=1.0)
        require_float(self.family_cap, "family_cap", min_exclusive=0.0, max_value=1.0)
        require_float(self.long_ir_threshold, "long_ir_threshold")
        require_float(self.veto_ir_threshold, "veto_ir_threshold")
        require_float(self.ema_alpha, "ema_alpha", min_exclusive=0.0, max_value=1.0)
        require_float(self.veto_drop_pct, "veto_drop_pct", min_value=0.0, max_value=1.0)
        require_float(self.corr_penalty_threshold, "corr_penalty_threshold", min_value=0.0, max_value=1.0)
        require_float(self.corr_max_penalty, "corr_max_penalty", min_value=0.0, max_value=1.0)
        require_float(self.meta_local_blend, "meta_local_blend", min_value=0.0, max_value=1.0)


class _CausalPoolState:
    """Isolated EMA state for a single causal governor track (global or meta-cluster)."""

    def __init__(self) -> None:
        self.prev_long: dict[str, pd.Series] = {}
        self.prev_veto: dict[str, pd.Series] = {}
        self.last_t: dict[str, int] = {}
        self.pre_last_long: dict[str, pd.Series | None] = {}
        self.pre_last_veto: dict[str, pd.Series | None] = {}


class UnifiedAlphaGovernor:
    """Strict-PIT unified governor supporting ``static_prior`` and ``causal_shrunk_ir``."""

    def __init__(
        self,
        factor_metas: Sequence[FactorMeta] | Mapping[str, FactorMeta],
        config: UnifiedGovernorConfig | None = None,
        *,
        custom_weights: Mapping[str, float] | None = None,
        lifecycle_manager: LifecycleManager | None = None,
    ) -> None:
        self.cfg: UnifiedGovernorConfig = config or UnifiedGovernorConfig()
        self.factor_meta: dict[str, FactorMeta] = {}
        if isinstance(factor_metas, Mapping):
            for k, v in factor_metas.items():
                sk = str(k)
                if sk in self.factor_meta:
                    raise ValueError(f"Duplicate factor_id in factor_metas: {sk!r}")
                self.factor_meta[sk] = v
        else:
            for m in factor_metas:
                if m.factor_id in self.factor_meta:
                    raise ValueError(f"Duplicate factor_id in factor_metas: {m.factor_id!r}")
                self.factor_meta[m.factor_id] = m

        if not self.factor_meta:
            raise ValueError("factor_metas must be non-empty.")

        self.factor_ids: list[str] = list(self.factor_meta.keys())
        if custom_weights is not None:
            self.base_weights: dict[str, float] = {
                str(k): require_float(v, f"custom_weights[{k!r}]", min_value=0.0)
                for k, v in custom_weights.items()
            }
        else:
            self.base_weights = {
                fid: float(meta.base_weight) for fid, meta in self.factor_meta.items()
            }

        fam_overrides = {fid: meta.family for fid, meta in self.factor_meta.items()}
        self.family_map: dict[str, str] = resolve_family_map(
            self.factor_ids,
            family_overrides=fam_overrides,
        )
        self._fam_labels: list[str] = sorted(
            {str(self.family_map.get(fid, fid)) for fid in self.factor_ids}
        )
        fam_to_int = {lbl: idx for idx, lbl in enumerate(self._fam_labels)}
        self._f2fam: np.ndarray = np.array(
            [fam_to_int[str(self.family_map.get(fid, fid))] for fid in self.factor_ids],
            dtype=np.int32,
        )
        self.lifecycle_manager: LifecycleManager | None = lifecycle_manager
        self.tilter = BoundedRegimeTilter(self.cfg.regime_tilt_min, self.cfg.regime_tilt_max)

        self._latest_day: dict[str, int] = {}
        self._global_state = _CausalPoolState()
        self._meta_states: dict[str, _CausalPoolState] = {
            META_LOW_VOL: _CausalPoolState(),
            META_HIGH_VOL: _CausalPoolState(),
        }

    # ------------------------------------------------------------------
    # Shared governance helpers
    # ------------------------------------------------------------------

    def _is_alpha_ranking_eligible(self, fid: str, regime: RegimeState | None) -> bool:
        meta = self.factor_meta.get(fid)
        # REGIME_SCOPED records a historical sample, not a live activation rule.
        if meta is None:
            return False
        # Conditional factors need contemporaneous state. With a known
        # regime the existing tilter still controls off-regime damping.
        if meta.route == "CONDITIONAL_REGIME" and (
            not meta.gate6_pass or not meta.target_regimes or regime is None
            or not regime.has_four_axis_state
        ):
            return False
        if meta.route not in _ALPHA_RANKING_ROUTES:
            return False
        if (
            self.cfg.enforce_pool_allowlist
            and self.cfg.pool_id is not None
            and not meta.is_allowed_in_pool(self.cfg.pool_id)
        ):
            return False
        return True

    def _resolve_active_ids(
        self,
        asof_date: Any,
        candidate_ids: Sequence[str],
        metrics_df: pd.DataFrame | None = None,
        data_health_ok: dict[str, bool] | bool | None = None,
        explicit_active_ids: Sequence[str] | None = None,
    ) -> list[str]:
        cand = [str(x) for x in candidate_ids]
        if explicit_active_ids is not None:
            allowed = {str(x) for x in explicit_active_ids}
            cand = [fid for fid in cand if fid in allowed]

        if self.lifecycle_manager is not None and self.cfg.use_lifecycle_gate:
            if metrics_df is not None or data_health_ok is not None:
                self.lifecycle_manager.update_states(
                    asof_date=asof_date,
                    metrics_df=metrics_df if metrics_df is not None else pd.DataFrame(),
                    data_health_ok=data_health_ok,
                )
            active_set = set(self.lifecycle_manager.get_active_groups())
            return [fid for fid in cand if fid in active_set]

        return cand

    def _project_caps(self, w: pd.Series, live_ids: Sequence[str]) -> pd.Series:
        active_set = {str(x) for x in live_ids}
        active_mask = np.array([fid in active_set for fid in self.factor_ids], dtype=bool)
        arr = w.reindex(self.factor_ids).fillna(0.0).to_numpy(dtype=np.float64)
        capped = _enforce_simplex_caps(
            arr,
            active_mask=active_mask,
            f2fam=self._f2fam,
            n_fam=len(self._fam_labels),
            factor_cap=self.cfg.factor_cap,
            family_cap=self.cfg.family_cap,
        )
        return pd.Series(capped, index=self.factor_ids, dtype=np.float64)

    def _apply_ema_and_caps(
        self,
        new_w: pd.Series,
        prev_w: pd.Series | None,
        live_ids: Sequence[str],
    ) -> pd.Series:
        if prev_w is None:
            return new_w
        a = self.cfg.ema_alpha
        blended = a * new_w + (1.0 - a) * prev_w
        return self._project_caps(blended, live_ids)

    def _maybe_discount_crowding(
        self,
        w: pd.Series,
        crowding_pct: pd.Series | None,
    ) -> pd.Series:
        if not self.cfg.use_crowding_discount or crowding_pct is None or crowding_pct.empty:
            return w
        return apply_crowding_discount(
            w,
            crowding_pct=crowding_pct,
            discount_start_pct=self.cfg.crowding_start_pct,
            max_discount=self.cfg.crowding_max_discount,
        )

    # ------------------------------------------------------------------
    # Mode A: static_prior (v10 parity)
    # ------------------------------------------------------------------

    def compute_static_prior_weights(
        self,
        available_factor_ids: Sequence[str],
        *,
        asof_date: Any = None,
        regime: RegimeState | None = None,
        mkt_vol_z: float | None = None,
        shibor_z: float | None = None,
        crowding_pct: pd.Series | None = None,
        metrics_df: pd.DataFrame | None = None,
        data_health_ok: dict[str, bool] | bool | None = None,
        active_ids: Sequence[str] | None = None,
    ) -> pd.Series:
        """Compute static-prior weights with pool allowlist, lifecycle gate, regime tilt, and crowding."""
        avail_set = {str(x) for x in available_factor_ids}
        eligible: dict[str, float] = {}
        for fid, wt in self.base_weights.items():
            if fid not in avail_set or wt <= 0.0:
                continue
            if not self._is_alpha_ranking_eligible(fid, regime):
                continue
            eligible[fid] = wt

        live_ids = self._resolve_active_ids(
            asof_date=asof_date,
            candidate_ids=list(eligible.keys()),
            metrics_df=metrics_df,
            data_health_ok=data_health_ok,
            explicit_active_ids=active_ids,
        )
        live_weights = {fid: eligible[fid] for fid in live_ids}
        if not live_weights:
            warnings.warn(
                "UnifiedAlphaGovernor: no eligible live factors for static_prior weights; returning empty Series",
                UserWarning,
                stacklevel=2,
            )
            return pd.Series(dtype=np.float64)

        vz = regime.mkt_vol_z if (regime is not None and mkt_vol_z is None) else mkt_vol_z
        sz = regime.shibor_z if (regime is not None and shibor_z is None) else shibor_z

        if self.cfg.use_regime_tilt:
            tilted = self.tilter.compute_multipliers(
                live_weights,
                factor_meta=self.factor_meta,
                mkt_vol_z=vz,
                shibor_z=sz,
                regime=regime,
            )
        else:
            tot = sum(live_weights.values())
            tilted = {k: v / tot for k, v in live_weights.items()}

        w_series = pd.Series(tilted, dtype=np.float64)
        w_series = self._maybe_discount_crowding(w_series, crowding_pct)
        tot_w = float(w_series.sum())
        if tot_w > 1e-12:
            w_series /= tot_w
        return w_series

    # ------------------------------------------------------------------
    # Mode B: causal_shrunk_ir (v9 parity)
    # ------------------------------------------------------------------

    def _compute_causal_single(
        self,
        state: _CausalPoolState,
        t: int,
        signal_days: Sequence[int],
        long_ex_df: pd.DataFrame,
        veto_ex_df: pd.DataFrame,
        pool_key: str,
        live_ids: Sequence[str],
        corr_matrix: pd.DataFrame | None,
    ) -> tuple[pd.Series, pd.Series]:
        if not (len(signal_days) == len(long_ex_df) == len(veto_ex_df)):
            raise ValueError(
                f"Length mismatch: signal_days={len(signal_days)}, "
                f"long_ex_df={len(long_ex_df)}, veto_ex_df={len(veto_ex_df)}"
            )
        if long_ex_df.columns.astype(str).has_duplicates:
            raise ValueError("long_ex_df contains duplicate factor columns")
        if veto_ex_df.columns.astype(str).has_duplicates:
            raise ValueError("veto_ex_df contains duplicate factor columns")
        validated_days = [require_int(sd, "signal_days entry") for sd in signal_days]
        if len(set(validated_days)) != len(validated_days):
            raise ValueError("signal_days contains duplicate day indices")
        if not live_ids:
            warnings.warn(
                "UnifiedAlphaGovernor: no live factors available; returning zero weights",
                UserWarning,
                stacklevel=2,
            )
            state.prev_long.pop(pool_key, None)
            state.prev_veto.pop(pool_key, None)
            zeros = pd.Series(0.0, index=self.factor_ids, dtype=np.float64)
            return zeros, zeros.copy()

        cutoff = t - (self.cfg.horizon_days + 1)
        g_exp = [gi for gi, s in enumerate(validated_days) if s <= cutoff]
        if len(g_exp) < 6:
            warnings.warn(
                f"UnifiedAlphaGovernor: fewer than 6 causal observations ({len(g_exp)}); "
                "falling back to uniform warmup weights",
                UserWarning,
                stacklevel=2,
            )
            live_set = set(live_ids)
            uni = np.array(
                [1.0 if fid in live_set else 0.0 for fid in self.factor_ids], dtype=np.float64
            )
            uni /= max(float(uni.sum()), 1.0)
            s_uni = self._project_caps(
                pd.Series(uni, index=self.factor_ids, dtype=np.float64), live_ids
            )
            return s_uni, s_uni.copy()

        missing_l = [fid for fid in live_ids if fid not in long_ex_df.columns]
        missing_v = [fid for fid in live_ids if fid not in veto_ex_df.columns]
        if missing_l or missing_v:
            raise KeyError(
                f"Missing live factor columns: long_ex_df={missing_l}, veto_ex_df={missing_v}"
            )
        l_exp = long_ex_df.iloc[g_exp].reindex(columns=self.factor_ids).to_numpy(dtype=np.float64).T
        v_exp = veto_ex_df.iloc[g_exp].reindex(columns=self.factor_ids).to_numpy(dtype=np.float64).T
        ir_l_arr = compute_shrunk_ir(l_exp, self.cfg.shrinkage_k)
        ir_v_arr = compute_shrunk_ir(v_exp, self.cfg.shrinkage_k)

        g_roll = [
            gi
            for gi, s in enumerate(validated_days)
            if (cutoff - self.cfg.rolling_window_days) <= s <= cutoff
        ]
        if len(g_roll) >= 12:
            l_r = long_ex_df.iloc[g_roll].reindex(columns=self.factor_ids).to_numpy(dtype=np.float64).T
            v_r = veto_ex_df.iloc[g_roll].reindex(columns=self.factor_ids).to_numpy(dtype=np.float64).T
            b = self.cfg.expanding_blend
            ir_l_arr = b * ir_l_arr + (1.0 - b) * compute_shrunk_ir(l_r, self.cfg.shrinkage_k)
            ir_v_arr = b * ir_v_arr + (1.0 - b) * compute_shrunk_ir(v_r, self.cfg.shrinkage_k)

        ir_l = pd.Series(ir_l_arr, index=self.factor_ids, dtype=np.float64)
        ir_v = pd.Series(ir_v_arr, index=self.factor_ids, dtype=np.float64)

        corr_penalty: pd.Series | None = None
        if self.cfg.use_corr_penalty and corr_matrix is not None and not corr_matrix.empty:
            corr_penalty = compute_correlation_penalty(
                corr_matrix,
                threshold=self.cfg.corr_penalty_threshold,
                max_penalty=self.cfg.corr_max_penalty,
                active_ids=live_ids,
            )

        wl = project_capped_weights(
            ir_l,
            self.family_map,
            factor_cap=self.cfg.factor_cap,
            family_cap=self.cfg.family_cap,
            threshold=self.cfg.long_ir_threshold,
            active_ids=live_ids,
            corr_penalty=corr_penalty,
        )
        wv = project_capped_weights(
            ir_v,
            self.family_map,
            factor_cap=self.cfg.factor_cap,
            family_cap=self.cfg.family_cap,
            threshold=self.cfg.veto_ir_threshold,
            active_ids=live_ids,
            corr_penalty=corr_penalty,
        )

        if state.last_t.get(pool_key) == t:
            prev_l = state.pre_last_long.get(pool_key)
            prev_v = state.pre_last_veto.get(pool_key)
        else:
            prev_l = state.prev_long.get(pool_key)
            prev_v = state.prev_veto.get(pool_key)
            state.pre_last_long[pool_key] = prev_l.copy() if prev_l is not None else None
            state.pre_last_veto[pool_key] = prev_v.copy() if prev_v is not None else None
            state.last_t[pool_key] = t
        wl = self._apply_ema_and_caps(wl, prev_l, live_ids)
        wv = self._apply_ema_and_caps(wv, prev_v, live_ids)
        state.prev_long[pool_key] = wl.copy()
        state.prev_veto[pool_key] = wv.copy()
        return wl, wv

    def compute_causal_weights(
        self,
        t: int,
        signal_days: Sequence[int],
        long_ex_df: pd.DataFrame,
        veto_ex_df: pd.DataFrame,
        pool_key: str = "default",
        corr_matrix: pd.DataFrame | None = None,
        crowding_pct: pd.Series | None = None,
        metrics_df: pd.DataFrame | None = None,
        data_health_ok: dict[str, bool] | bool | None = None,
        active_ids: Sequence[str] | None = None,
        meta_long_ex_dfs: Mapping[str, pd.DataFrame] | None = None,
        meta_veto_ex_dfs: Mapping[str, pd.DataFrame] | None = None,
        *,
        regime: RegimeState | None = None,
    ) -> tuple[pd.Series, pd.Series, dict[str, tuple[pd.Series, pd.Series]]]:
        """Compute strictly causal shrunk-IR weights with crowding discount and optional meta-clusters."""
        t = require_int(t, "t")
        if t < self._latest_day.get(pool_key, t):
            raise ValueError("Cannot rewind causal weights for this pool. Replay with a fresh governor.")
        reject_bool_numeric(long_ex_df, "long_ex_df")
        reject_bool_numeric(veto_ex_df, "veto_ex_df")
        alpha_candidates = [fid for fid in self.factor_ids if self._is_alpha_ranking_eligible(fid, regime)]
        live_ids = self._resolve_active_ids(
            asof_date=t,
            candidate_ids=alpha_candidates,
            metrics_df=metrics_df,
            data_health_ok=data_health_ok,
            explicit_active_ids=active_ids,
        )
        wl, wv = self._compute_causal_single(
            state=self._global_state,
            t=t,
            signal_days=signal_days,
            long_ex_df=long_ex_df,
            veto_ex_df=veto_ex_df,
            pool_key=pool_key,
            live_ids=live_ids,
            corr_matrix=corr_matrix,
        )

        self._latest_day[pool_key] = t
        if self.cfg.use_crowding_discount and crowding_pct is not None and not crowding_pct.empty:
            wl = self._project_caps(self._maybe_discount_crowding(wl, crowding_pct), live_ids)
            wv = self._project_caps(self._maybe_discount_crowding(wv, crowding_pct), live_ids)

        meta_weights: dict[str, tuple[pd.Series, pd.Series]] = {}
        if self.cfg.use_meta_cluster_weights and meta_long_ex_dfs and meta_veto_ex_dfs:
            beta = float(np.clip(self.cfg.meta_local_blend, 0.0, 1.0))
            for meta_name in (META_LOW_VOL, META_HIGH_VOL):
                m_long = meta_long_ex_dfs.get(meta_name)
                m_veto = meta_veto_ex_dfs.get(meta_name)
                if m_long is None or m_veto is None:
                    continue
                m_wl, m_wv = self._compute_causal_single(
                    state=self._meta_states[meta_name],
                    t=t,
                    signal_days=signal_days,
                    long_ex_df=m_long,
                    veto_ex_df=m_veto,
                    pool_key=pool_key,
                    live_ids=live_ids,
                    corr_matrix=corr_matrix,
                )
                blended_l = self._project_caps((1.0 - beta) * wl + beta * m_wl, live_ids)
                blended_v = self._project_caps((1.0 - beta) * wv + beta * m_wv, live_ids)
                if self.cfg.use_crowding_discount and crowding_pct is not None and not crowding_pct.empty:
                    blended_l = self._project_caps(
                        self._maybe_discount_crowding(blended_l, crowding_pct), live_ids
                    )
                    blended_v = self._project_caps(
                        self._maybe_discount_crowding(blended_v, crowding_pct), live_ids
                    )
                meta_weights[meta_name] = (blended_l, blended_v)

        return wl, wv, meta_weights

    # ------------------------------------------------------------------
    # Stage-1 Gates & Stage-2 Bounded Cross-Sectional Scoring
    # ------------------------------------------------------------------

    def build_stage1_exclusion_mask(
        self,
        universe: pd.Index,
        gate_inputs: Mapping[str, pd.Series] | None = None,
    ) -> pd.Series:
        """Build Stage-1 exclusion mask prioritizing binary hard gates before continuous tail gates."""
        idx = pd.Index(sorted(universe.astype(str).unique()))
        binary_excl = pd.Series(False, index=idx, dtype=bool)
        cont_excl = pd.Series(False, index=idx, dtype=bool)
        if not gate_inputs or len(idx) == 0:
            return binary_excl

        # 1. Binary hard gates (prioritized first under safety cap)
        for rule in self.cfg.binary_avoid_gates:
            raw = gate_inputs.get(rule.factor_id)
            if raw is None or raw.empty:
                continue
            raw_clean = require_unique_str_index(raw, f"gate_inputs[{rule.factor_id!r}]")
            s = pd.to_numeric(raw_clean, errors="coerce").reindex(idx)
            finite = s.notna() & np.isfinite(s.to_numpy(dtype=np.float64))
            if rule.op == ">=":
                hit = finite & (s >= rule.threshold)
            elif rule.op == ">":
                hit = finite & (s > rule.threshold)
            elif rule.op == "<=":
                hit = finite & (s <= rule.threshold)
            else:
                hit = finite & (s < rule.threshold)
            binary_excl |= hit

        # 2. Continuous tail gates
        for c_rule in self.cfg.continuous_avoid_gates:
            raw = gate_inputs.get(c_rule.factor_id)
            if raw is None or raw.empty:
                continue
            reject_bool_numeric(raw, f"gate_inputs[{c_rule.factor_id!r}]")
            raw_clean = require_unique_str_index(raw, f"gate_inputs[{c_rule.factor_id!r}]")
            s = pd.to_numeric(raw_clean, errors="coerce").reindex(idx)
            finite = s.notna() & np.isfinite(s.to_numpy(dtype=np.float64))
            valid = s[finite]
            if len(valid) < 5:
                continue
            if c_rule.drop_high_tail:
                q_cut = float(valid.quantile(1.0 - c_rule.drop_pct))
                hit = finite & (s >= q_cut)
            else:
                q_cut = float(valid.quantile(c_rule.drop_pct))
                hit = finite & (s <= q_cut)
            cont_excl |= hit

        # 3. Enforce max_total_exclusion_pct cap: keep binary exclusions first, then continuous
        max_drop = int(np.floor(len(idx) * self.cfg.max_total_exclusion_pct))
        bin_syms = sorted(binary_excl[binary_excl].index.tolist())
        cont_only_syms = sorted((cont_excl & ~binary_excl)[cont_excl & ~binary_excl].index.tolist())
        ordered_drop = (bin_syms + cont_only_syms)[:max_drop]

        out = pd.Series(False, index=idx, dtype=bool)
        if ordered_drop:
            out.loc[ordered_drop] = True
        return out

    def score_cross_section(
        self,
        alpha_inputs: Mapping[str, pd.Series],
        *,
        weights: Mapping[str, float] | pd.Series | None = None,
        gate_inputs: Mapping[str, pd.Series] | None = None,
        cluster_map: Mapping[str, object] | None = None,
        industry_map: Mapping[str, object] | None = None,
        regime: RegimeState | None = None,
        mkt_vol_z: float | None = None,
        shibor_z: float | None = None,
        crowding_pct: pd.Series | None = None,
        asof_date: Any = None,
        active_ids: Sequence[str] | None = None,
    ) -> tuple[pd.Series, dict[str, float], pd.Series]:
        """Run optional neutralization, Stage-1 gates, and Stage-2 bounded ``[0, 1]`` scoring."""
        all_syms: set[str] = set()
        for s in alpha_inputs.values():
            all_syms.update(s.index.astype(str))
        if gate_inputs:
            for s in gate_inputs.values():
                all_syms.update(s.index.astype(str))
        idx = pd.Index(sorted(all_syms))
        if len(idx) == 0:
            empty = pd.Series(dtype=np.float64)
            return empty, {}, pd.Series(dtype=bool)

        if weights is None:
            if self.cfg.weight_mode == "causal_shrunk_ir":
                raise ValueError(
                    "weights must be provided when weight_mode='causal_shrunk_ir' "
                    "(compute them via compute_causal_weights first)"
                )
            w_series = self.compute_static_prior_weights(
                list(alpha_inputs.keys()),
                asof_date=asof_date,
                regime=regime,
                mkt_vol_z=mkt_vol_z,
                shibor_z=shibor_z,
                crowding_pct=crowding_pct,
                active_ids=active_ids,
            )
            used_weights = {str(k): float(v) for k, v in w_series.items() if float(v) > 0.0}
        else:
            clean_w = sanitize_finite_weights(weights, require_positive=True)
            active = set(self._resolve_active_ids(asof_date, list(alpha_inputs), explicit_active_ids=active_ids))
            raw_w = {
                k: v
                for k, v in clean_w.items()
                if k in active and self._is_alpha_ranking_eligible(k, regime)
            }
            tot = sum(raw_w.values())
            used_weights = {k: v / tot for k, v in raw_w.items()} if tot > 1e-12 else {}

        excl_mask = self.build_stage1_exclusion_mask(idx, gate_inputs)
        if not used_weights:
            return pd.Series(np.nan, index=idx, dtype=np.float64), {}, excl_mask

        # Assemble factor frame (applying FactorMeta.direction) & optional neutralization
        aligned_cols: dict[str, pd.Series] = {}
        for fid in sorted(used_weights.keys()):
            reject_bool_numeric(alpha_inputs[fid], f"alpha_inputs[{fid!r}]")
            raw_s = require_unique_str_index(alpha_inputs[fid], f"alpha_inputs[{fid!r}]")
            meta = self.factor_meta.get(fid)
            sign = float(meta.direction) if meta is not None else 1.0
            aligned_cols[fid] = pd.to_numeric(raw_s, errors="coerce").reindex(idx) * sign
        frame = pd.DataFrame(aligned_cols, index=idx, dtype=np.float64)
        if self.cfg.neutralize_mode != "none":
            frame = apply_neutralization(
                frame,
                neutralize_mode=self.cfg.neutralize_mode,
                cluster_map=cluster_map,
                industry_map=industry_map,
                cluster_blend=self.cfg.cluster_blend,
                min_group_size=self.cfg.min_group_size,
            )

        # Stage-2 bounded [0, 1] rank-percentile weighted combination on non-excluded stocks
        surv_idx = idx[~excl_mask]
        comp = pd.Series(0.0, index=surv_idx, dtype=np.float64)
        w_accum = pd.Series(0.0, index=surv_idx, dtype=np.float64)
        for fid, w in sorted(used_weights.items()):
            r = bounded_rank_percentile(
                frame.loc[surv_idx, fid],
                concave_power=self.cfg.concave_power,
            )
            valid = r.notna()
            comp.loc[valid] += w * r.loc[valid]
            w_accum.loc[valid] += w

        scores = pd.Series(np.nan, index=idx, dtype=np.float64)
        has_any = w_accum > 1e-12
        scores.loc[surv_idx[has_any]] = comp.loc[has_any] / w_accum.loc[has_any]
        return scores, used_weights, excl_mask


__all__ = [
    "UnifiedAlphaGovernor",
    "UnifiedGovernorConfig",
    "WeightMode",
    "bounded_rank_percentile",
]
