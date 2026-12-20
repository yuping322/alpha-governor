"""Alpha-Governor v9: Deterministic Cluster-Aware Factor Governor & Dual-Cap Executor.

Extends v8.1 slow asymmetric governance with:
1. Stock-space dynamic cluster neutralization blended with static industry neutralization.
2. Smooth PIT factor crowding discounts (never 0/1 hard switches).
3. Optional 2-Meta-Cluster (High-Vol vs Low-Vol) shrunk factor weights.
4. Dual-cap buffered portfolio construction enforcing both industry_cap and cluster_cap
   on selection counts and final portfolio weights.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from ..clustering.stock_cluster import (
    META_HIGH_VOL,
    META_LOW_VOL,
    UNCLUSTERED_LABEL,
    blend_industry_and_cluster_neutralization,
)
from ..evaluation.crowding import apply_crowding_discount
from ..evaluation.lifecycle import LifecycleManager
from ..portfolio.execution_overlay import ExecutionOverlay1d
from .v8_governor import (
    AsymmetricGovernorV8,
    V8GovernorConfig,
    _enforce_simplex_caps,
)


@dataclass(frozen=True)
class V9GovernorConfig:
    """Configuration for Alpha-Governor v9 Cluster-Aware Factor Governance."""

    # Core v8.1 slow governance parameters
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
    use_lifecycle_gate: bool = True

    # v9 additions: dynamic clustering & crowding timing
    cluster_blend: float = 0.25
    min_group_size: int = 3
    use_crowding_discount: bool = False
    crowding_start_pct: float = 0.80
    crowding_max_discount: float = 0.35
    use_meta_cluster_weights: bool = False
    meta_local_blend: float = 0.30

    def to_v8_config(self) -> V8GovernorConfig:
        """Convert core governance parameters to V8GovernorConfig."""
        return V8GovernorConfig(
            horizon_days=self.horizon_days,
            rolling_window_days=self.rolling_window_days,
            expanding_blend=self.expanding_blend,
            shrinkage_k=self.shrinkage_k,
            factor_cap=self.factor_cap,
            family_cap=self.family_cap,
            long_ir_threshold=self.long_ir_threshold,
            veto_ir_threshold=self.veto_ir_threshold,
            ema_alpha=self.ema_alpha,
            veto_drop_pct=self.veto_drop_pct,
            corr_penalty_threshold=self.corr_penalty_threshold,
            corr_max_penalty=self.corr_max_penalty,
            use_corr_penalty=self.use_corr_penalty,
            use_lifecycle_gate=self.use_lifecycle_gate,
        )


@dataclass(frozen=True)
class V9ExecutionConfig:
    """Dual-track buffered execution config with parallel industry + dynamic cluster caps."""

    n_hold: int = 40
    hold_buffer: int = 80
    industry_cap: float = 0.20
    cluster_cap: float = 0.35
    unclustered_cap: float = 0.10
    max_monthly_turnover: float | None = 0.25
    weighting_mode: Literal["sqrt_cap", "equal", "score_tilt"] = "sqrt_cap"
    score_tilt: float = 1.2
    max_single_weight: float = 0.07
    overlay_weight: float = 0.15
    overlay_veto_bottom_pct: float = 0.10
    enforce_weight_caps: bool = True


class ClusterAwareGovernorV9:
    """Cluster-aware and crowding-discounted strict-PIT factor governor."""

    def __init__(
        self,
        factor_ids: Sequence[str],
        config: V9GovernorConfig | None = None,
        registry_metadata: Mapping[str, Mapping[str, Any]] | None = None,
        family_overrides: Mapping[str, str] | None = None,
        lifecycle_manager: LifecycleManager | None = None,
    ) -> None:
        self.factor_ids: list[str] = [str(f) for f in factor_ids]
        self.cfg: V9GovernorConfig = config or V9GovernorConfig()
        v8_cfg = self.cfg.to_v8_config()

        self.global_governor = AsymmetricGovernorV8(
            factor_ids=self.factor_ids,
            config=v8_cfg,
            registry_metadata=registry_metadata,
            family_overrides=family_overrides,
            lifecycle_manager=lifecycle_manager,
        )
        self.family_map = self.global_governor.family_map

        # Separate meta-cluster governors share no mutable EMA state with global
        self.meta_governors: dict[str, AsymmetricGovernorV8] = {
            META_LOW_VOL: AsymmetricGovernorV8(
                factor_ids=self.factor_ids,
                config=v8_cfg,
                registry_metadata=registry_metadata,
                family_overrides=family_overrides,
                lifecycle_manager=None,
            ),
            META_HIGH_VOL: AsymmetricGovernorV8(
                factor_ids=self.factor_ids,
                config=v8_cfg,
                registry_metadata=registry_metadata,
                family_overrides=family_overrides,
                lifecycle_manager=None,
            ),
        }

    def _project_caps(self, w: pd.Series, live_ids: Sequence[str]) -> pd.Series:
        """Re-enforce factor_cap & family_cap on simplex after crowding/meta blending."""
        active_set = set(live_ids)
        active_mask = np.array([fid in active_set for fid in self.factor_ids], dtype=bool)
        fam_labels = sorted({str(self.family_map.get(fid, fid)) for fid in self.factor_ids})
        fam_to_int = {lbl: idx for idx, lbl in enumerate(fam_labels)}
        f2fam = np.array(
            [fam_to_int[str(self.family_map.get(fid, fid))] for fid in self.factor_ids],
            dtype=np.int32,
        )
        arr = w.reindex(self.factor_ids).fillna(0.0).to_numpy(dtype=np.float64)
        capped = _enforce_simplex_caps(
            arr,
            active_mask=active_mask,
            f2fam=f2fam,
            n_fam=len(fam_labels),
            factor_cap=self.cfg.factor_cap,
            family_cap=self.cfg.family_cap,
        )
        return pd.Series(capped, index=self.factor_ids, dtype=np.float64)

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
    ) -> tuple[pd.Series, pd.Series, dict[str, tuple[pd.Series, pd.Series]]]:
        """Compute strictly causal global + optional meta-cluster long/veto weights.

        Returns
        -------
        (w_long, w_veto, meta_weights)
            ``meta_weights`` maps ``LOW_VOL_CLUSTER`` / ``HIGH_VOL_CLUSTER`` to
            shrunk ``(w_long_m, w_veto_m)`` tuples when ``use_meta_cluster_weights``
            is enabled; otherwise empty dict.
        """
        wl, wv = self.global_governor.compute_causal_weights(
            t=t,
            signal_days=signal_days,
            long_ex_df=long_ex_df,
            veto_ex_df=veto_ex_df,
            pool_key=pool_key,
            corr_matrix=corr_matrix,
            metrics_df=metrics_df,
            data_health_ok=data_health_ok,
            active_ids=active_ids,
        )

        live_ids = [fid for fid in self.factor_ids if float(wl.get(fid, 0.0)) > 0.0 or float(wv.get(fid, 0.0)) > 0.0]
        if not live_ids:
            return wl, wv, {}

        if self.cfg.use_crowding_discount and crowding_pct is not None and not crowding_pct.empty:
            wl = apply_crowding_discount(
                wl,
                crowding_pct=crowding_pct,
                discount_start_pct=self.cfg.crowding_start_pct,
                max_discount=self.cfg.crowding_max_discount,
            )
            wl = self._project_caps(wl, live_ids)

        meta_weights: dict[str, tuple[pd.Series, pd.Series]] = {}
        if (
            self.cfg.use_meta_cluster_weights
            and meta_long_ex_dfs is not None
            and meta_veto_ex_dfs is not None
        ):
            b = float(np.clip(self.cfg.meta_local_blend, 0.0, 1.0))
            for meta_key in (META_LOW_VOL, META_HIGH_VOL):
                m_long_df = meta_long_ex_dfs.get(meta_key)
                m_veto_df = meta_veto_ex_dfs.get(meta_key)
                if m_long_df is None or m_veto_df is None:
                    meta_weights[meta_key] = (wl.copy(), wv.copy())
                    continue
                m_wl, m_wv = self.meta_governors[meta_key].compute_causal_weights(
                    t=t,
                    signal_days=signal_days,
                    long_ex_df=m_long_df,
                    veto_ex_df=m_veto_df,
                    pool_key=f"{pool_key}:{meta_key}",
                    corr_matrix=corr_matrix,
                    active_ids=live_ids,
                )
                if self.cfg.use_crowding_discount and crowding_pct is not None and not crowding_pct.empty:
                    m_wl = apply_crowding_discount(
                        m_wl,
                        crowding_pct=crowding_pct,
                        discount_start_pct=self.cfg.crowding_start_pct,
                        max_discount=self.cfg.crowding_max_discount,
                    )
                blended_l = self._project_caps((1.0 - b) * wl + b * m_wl, live_ids)
                blended_v = self._project_caps((1.0 - b) * wv + b * m_wv, live_ids)
                meta_weights[meta_key] = (blended_l, blended_v)

        return wl, wv, meta_weights

    def score_cross_section_v9(
        self,
        factor_frame: pd.DataFrame,
        industry_map: Mapping[str, str],
        cluster_map: Mapping[str, str],
        w_long: pd.Series,
        w_veto: pd.Series,
        meta_cluster_map: Mapping[str, str] | None = None,
        meta_weights: Mapping[str, tuple[pd.Series, pd.Series]] | None = None,
    ) -> pd.Series:
        """Neutralize factors by industry + dynamic cluster, then run 2-stage scoring."""
        if factor_frame.empty:
            return pd.Series(dtype=np.float64)

        fc = factor_frame.reindex(columns=self.factor_ids).astype(np.float64)
        neutralized = blend_industry_and_cluster_neutralization(
            fc,
            industry_map=industry_map,
            cluster_map=cluster_map,
            cluster_blend=self.cfg.cluster_blend,
            min_group_size=self.cfg.min_group_size,
        )

        if not (self.cfg.use_meta_cluster_weights and meta_cluster_map and meta_weights):
            return self.global_governor.score_cross_section(neutralized, w_long, w_veto)

        # Score per meta-cluster with shrunk local weights, then combine via global rank
        syms = neutralized.index.astype(str)
        veto_scores = pd.Series(index=neutralized.index, dtype=np.float64)
        long_scores = pd.Series(index=neutralized.index, dtype=np.float64)

        wl_g = w_long.reindex(self.factor_ids).fillna(0.0).to_numpy(dtype=np.float64)
        wv_g = w_veto.reindex(self.factor_ids).fillna(0.0).to_numpy(dtype=np.float64)

        meta_labels = pd.Series(
            [str(meta_cluster_map.get(s, UNCLUSTERED_LABEL)) for s in syms],
            index=neutralized.index,
            dtype=object,
        )

        for m_lbl, grp_idx in meta_labels.groupby(meta_labels).groups.items():
            sub_mat = neutralized.loc[grp_idx].fillna(0.0).to_numpy(dtype=np.float64)
            if m_lbl in meta_weights:
                m_wl, m_wv = meta_weights[m_lbl]
                wl_arr = m_wl.reindex(self.factor_ids).fillna(0.0).to_numpy(dtype=np.float64)
                wv_arr = m_wv.reindex(self.factor_ids).fillna(0.0).to_numpy(dtype=np.float64)
            else:
                wl_arr, wv_arr = wl_g, wv_g
            veto_scores.loc[grp_idx] = sub_mat @ wv_arr
            long_scores.loc[grp_idx] = sub_mat @ wl_arr

        cutoff = float(np.quantile(veto_scores.to_numpy(dtype=np.float64), self.cfg.veto_drop_pct))
        surv_mask = veto_scores >= cutoff
        if not bool(surv_mask.any()):
            return pd.Series(dtype=np.float64)

        return long_scores.loc[surv_mask].rank(pct=True).astype(np.float64)


def _project_dual_group_weight_caps(
    raw_w: np.ndarray,
    selected: Sequence[str],
    industry_map: Mapping[str, str],
    cluster_map: Mapping[str, str],
    max_single_weight: float,
    industry_cap: float,
    cluster_cap: float,
    unclustered_cap: float,
    n_iters: int = 30,
) -> np.ndarray:
    """Iteratively project weights onto single-stock, industry, and cluster caps."""
    n = len(selected)
    if n == 0:
        return raw_w
    w = np.maximum(raw_w.astype(np.float64, copy=True), 0.0)
    s = float(w.sum())
    if s <= 1e-12:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w /= s

    eff_single = max(max_single_weight, 1.0 / n)

    ind_groups: dict[str, list[int]] = {}
    clu_groups: dict[str, list[int]] = {}
    for i, sym in enumerate(selected):
        ind_groups.setdefault(str(industry_map.get(sym, "UNKNOWN")), []).append(i)
        clu_groups.setdefault(str(cluster_map.get(sym, UNCLUSTERED_LABEL)), []).append(i)

    # Check mathematical feasibility before enforcing group caps
    ind_feasible = sum(industry_cap for _ in ind_groups) >= 1.0 - 1e-9
    clu_caps = {
        cid: (unclustered_cap if cid == UNCLUSTERED_LABEL else cluster_cap)
        for cid in clu_groups
    }
    clu_feasible = sum(clu_caps.values()) >= 1.0 - 1e-9

    for _ in range(n_iters):
        w = np.minimum(w, eff_single)

        if ind_feasible:
            for idxs in ind_groups.values():
                grp_sum = float(w[idxs].sum())
                if grp_sum > industry_cap and grp_sum > 1e-12:
                    w[idxs] *= industry_cap / grp_sum

        if clu_feasible:
            for cid, idxs in clu_groups.items():
                cap = clu_caps[cid]
                grp_sum = float(w[idxs].sum())
                if grp_sum > cap and grp_sum > 1e-12:
                    w[idxs] *= cap / grp_sum

        total = float(w.sum())
        if total <= 1e-12:
            return np.full(n, 1.0 / n, dtype=np.float64)

        rem = 1.0 - total
        if abs(rem) <= 1e-9:
            break

        # Redistribute slack only to stocks with headroom across all constraints
        if rem > 0.0:
            ind_totals = {k: float(w[v].sum()) for k, v in ind_groups.items()}
            clu_totals = {k: float(w[v].sum()) for k, v in clu_groups.items()}
            free_mask = np.zeros(n, dtype=bool)
            for i, sym in enumerate(selected):
                ind = str(industry_map.get(sym, "UNKNOWN"))
                clu = str(cluster_map.get(sym, UNCLUSTERED_LABEL))
                ok_single = w[i] < eff_single - 1e-9
                ok_ind = (not ind_feasible) or (ind_totals[ind] < industry_cap - 1e-9)
                ok_clu = (not clu_feasible) or (clu_totals[clu] < clu_caps[clu] - 1e-9)
                free_mask[i] = ok_single and ok_ind and ok_clu

            if np.any(free_mask):
                free_sum = float(w[free_mask].sum())
                if free_sum > 1e-12:
                    w[free_mask] += rem * (w[free_mask] / free_sum)
                else:
                    w[free_mask] += rem / float(free_mask.sum())
            else:
                w /= total
                break
        else:
            w /= total

    w /= max(float(w.sum()), 1e-12)
    return w


def build_buffered_weights_v9(
    prev_weights: Mapping[str, float],
    base_scores: pd.Series,
    industry_map: Mapping[str, str],
    cluster_map: Mapping[str, str],
    tradable_mask: pd.Series,
    limit_up_mask: pd.Series | None = None,
    limit_dn_mask: pd.Series | None = None,
    short_pv_scores: pd.Series | None = None,
    total_mv_rmb: pd.Series | None = None,
    overlay: ExecutionOverlay1d | None = None,
    cfg: V9ExecutionConfig | None = None,
) -> dict[str, float]:
    """Dual-track buffered portfolio builder enforcing both industry_cap and cluster_cap."""
    c = cfg or V9ExecutionConfig()
    exec_overlay = overlay or ExecutionOverlay1d(
        overlay_weight=c.overlay_weight,
        veto_bottom_pct=c.overlay_veto_bottom_pct,
    )

    current = {
        str(k): float(v) for k, v in prev_weights.items() if v is not None and float(v) > 1e-12
    }
    held_set = set(current.keys())

    adj_scores, vetoed_buys = exec_overlay.adjust_buy_scores(
        base_alpha=base_scores,
        sf01_scores=short_pv_scores,
        existing_holdings=current,
    )
    adj_scores = adj_scores.dropna()
    if adj_scores.empty:
        return dict(current)

    ranked_syms = list(adj_scores.sort_values(ascending=False, kind="mergesort").index.astype(str))
    rank_map = {sym: r for r, sym in enumerate(ranked_syms)}

    def _flag(mask: pd.Series | None, sym: str, default: bool = False) -> bool:
        if mask is None or sym not in mask.index:
            return default
        return bool(mask.loc[sym])

    selected: list[str] = []
    ind_cnt: dict[str, int] = {}
    clu_cnt: dict[str, int] = {}

    max_per_ind = max(1, int(np.floor(c.n_hold * c.industry_cap + 1e-9)))
    max_per_clu = max(1, int(np.floor(c.n_hold * c.cluster_cap + 1e-9)))
    max_unclustered = max(1, int(np.floor(c.n_hold * c.unclustered_cap + 1e-9)))

    def _clu_limit(clu: str) -> int:
        return max_unclustered if clu == UNCLUSTERED_LABEL else max_per_clu

    def _can_add(sym: str) -> bool:
        ind = str(industry_map.get(sym, "UNKNOWN"))
        clu = str(cluster_map.get(sym, UNCLUSTERED_LABEL))
        return (ind_cnt.get(ind, 0) < max_per_ind) and (clu_cnt.get(clu, 0) < _clu_limit(clu))

    def _record(sym: str) -> None:
        selected.append(sym)
        ind = str(industry_map.get(sym, "UNKNOWN"))
        clu = str(cluster_map.get(sym, UNCLUSTERED_LABEL))
        ind_cnt[ind] = ind_cnt.get(ind, 0) + 1
        clu_cnt[clu] = clu_cnt.get(clu, 0) + 1

    forced: list[str] = []
    kept: list[tuple[int, str]] = []
    for sym in sorted(held_set):
        is_tradable = _flag(tradable_mask, sym, default=True)
        is_lim_dn = _flag(limit_dn_mask, sym, default=False)
        if is_lim_dn or (not is_tradable):
            forced.append(sym)
        elif sym in rank_map and rank_map[sym] < c.hold_buffer:
            kept.append((rank_map[sym], sym))

    kept.sort(key=lambda item: (item[0], item[1]))
    for sym in forced:
        _record(sym)

    for _, sym in kept:
        if len(selected) >= c.n_hold:
            break
        if _can_add(sym):
            _record(sym)

    if c.max_monthly_turnover is not None and held_set:
        min_keep = min(len(held_set), int(np.ceil(c.n_hold * (1.0 - c.max_monthly_turnover))))
        if len(selected) < min_keep:
            sel_set = set(selected)
            rem_held = [
                (rank_map.get(sym, 999999), sym) for sym in sorted(held_set) if sym not in sel_set
            ]
            rem_held.sort(key=lambda item: (item[0], item[1]))
            for _, sym in rem_held:
                if len(selected) >= min_keep or len(selected) >= c.n_hold:
                    break
                _record(sym)

    sel_set = set(selected)
    for sym in ranked_syms:
        if len(selected) >= c.n_hold:
            break
        if sym in sel_set or sym in vetoed_buys:
            continue
        if _flag(limit_up_mask, sym, default=False) or (not _flag(tradable_mask, sym, default=True)):
            continue
        if _can_add(sym):
            _record(sym)
            sel_set.add(sym)

    if not selected:
        return {}

    if c.weighting_mode == "sqrt_cap" and total_mv_rmb is not None:
        mvs = np.array(
            [
                max(float(total_mv_rmb.loc[sym]), 1e8)
                if (sym in total_mv_rmb.index and np.isfinite(float(total_mv_rmb.loc[sym])))
                else 1e9
                for sym in selected
            ],
            dtype=np.float64,
        )
        raw_w = np.sqrt(mvs)
    elif c.weighting_mode == "score_tilt" and c.score_tilt > 0:
        sc = np.array([max(float(adj_scores.get(sym, 0.0)), 0.01) for sym in selected], dtype=np.float64)
        sc = sc / (float(sc.mean()) + 1e-9)
        raw_w = sc ** c.score_tilt
    else:
        raw_w = np.full(len(selected), 1.0 / len(selected), dtype=np.float64)

    if c.enforce_weight_caps:
        final_w = _project_dual_group_weight_caps(
            raw_w=raw_w,
            selected=selected,
            industry_map=industry_map,
            cluster_map=cluster_map,
            max_single_weight=c.max_single_weight,
            industry_cap=c.industry_cap,
            cluster_cap=c.cluster_cap,
            unclustered_cap=c.unclustered_cap,
        )
    else:
        eff_max_w = max(c.max_single_weight, 1.0 / len(selected))
        final_w = raw_w / max(float(raw_w.sum()), 1e-12)
        for _ in range(15):
            final_w = np.minimum(final_w, eff_max_w)
            final_w /= max(float(final_w.sum()), 1e-12)

    return {sym: float(final_w[i]) for i, sym in enumerate(selected)}


def compute_aligned_factor_excess(
    factor_frame: pd.DataFrame,
    forward_returns: pd.Series,
    industry_map: Mapping[str, str],
    cluster_map: Mapping[str, int],
    *,
    cluster_blend: float = 0.25,
    min_group_size: int = 3,
    total_mv_rmb: pd.Series | None = None,
    weighting_mode: Literal["sqrt_cap", "equal"] = "sqrt_cap",
    top_frac: float = 0.20,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute execution-aligned causal factor long/veto excess returns.

    Evaluates each factor in the exact same blended industry+cluster neutralized space
    and portfolio weighting scheme (`sqrt_cap` or `equal`) that the executor trades,
    eliminating train-serve attribution mismatch.
    """
    if factor_frame.empty:
        return {}, {}

    aligned_ff = blend_industry_and_cluster_neutralization(
        factor_frame,
        industry_map=industry_map,
        cluster_map=cluster_map,
        cluster_blend=cluster_blend,
        min_group_size=min_group_size,
    )
    elig = list(aligned_ff.index)
    fwd = forward_returns.reindex(elig).astype(np.float64)

    if weighting_mode == "sqrt_cap" and total_mv_rmb is not None:
        mv_s = total_mv_rmb.reindex(elig).astype(np.float64)
        med = float(np.nanmedian(mv_s.to_numpy(dtype=np.float64)))
        if not np.isfinite(med) or med <= 0.0:
            med = 1e9
        w_base = np.sqrt(mv_s.fillna(med).clip(lower=1e8))
    else:
        w_base = pd.Series(1.0, index=elig, dtype=np.float64)

    valid_u = fwd.notna()
    if int(valid_u.sum()) == 0:
        return {str(c): 0.0 for c in aligned_ff.columns}, {str(c): 0.0 for c in aligned_ff.columns}

    uw = w_base.loc[valid_u]
    uw = uw / float(uw.sum())
    univ_mean = float((fwd.loc[valid_u] * uw).sum())

    long_ex: dict[str, float] = {}
    veto_ex: dict[str, float] = {}
    for col in aligned_ff.columns:
        s = aligned_ff[col].dropna()
        s = s.loc[s.index.intersection(fwd.dropna().index)]
        if len(s) < 10:
            long_ex[str(col)] = 0.0
            veto_ex[str(col)] = 0.0
            continue
        k = max(2, int(len(s) * float(top_frac)))
        order = s.sort_values(ascending=False, kind="mergesort")
        top_idx = order.index[:k]
        bot_idx = order.index[-k:]
        wt = w_base.reindex(top_idx)
        wt = wt / float(wt.sum())
        wb = w_base.reindex(bot_idx)
        wb = wb / float(wb.sum())
        long_ex[str(col)] = float((fwd.reindex(top_idx) * wt).sum()) - univ_mean
        veto_ex[str(col)] = univ_mean - float((fwd.reindex(bot_idx) * wb).sum())

    return long_ex, veto_ex
