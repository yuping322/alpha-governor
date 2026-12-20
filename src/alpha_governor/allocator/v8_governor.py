"""Alpha-Governor v8.1 Unified Core: Zero-Random-Seed Slow Governance.

Consolidates the best verified components from v1.0–v8.0 into a single clean pipeline:
- String-ID family mappings derived from ``FactorRegistry`` metadata (zero magic indices).
- Slow monthly/quarterly Shrunk-IR EMA governance (75% expanding + 25% 252d rolling, EMA 0.25).
- Deterministic intra-cluster correlation penalty weighting (from ``evaluation.clustering``).
- Optional ``LifecycleManager`` pre-trade gating (automatic COOLDOWN + instant data-health isolation).
- Fast/slow dual-track execution: ``ExecutionOverlay1d`` filters/ranks ONLY new buy candidates
  and NEVER force-sells existing holdings; slow rank buffer (Top-40 / Exit-80), industry cap,
  monthly one-way turnover cap, and ``sqrt_cap`` weighting control turnover and capacity.
- Strictly zero random seeds (PCA + K-Means from v7 has been removed).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from alpha_governor.evaluation.clustering import compute_correlation_penalty
from alpha_governor.evaluation.lifecycle import LifecycleManager
from alpha_governor.portfolio.execution_overlay import ExecutionOverlay1d


@dataclass(frozen=True)
class V8GovernorConfig:
    """Configuration for Alpha-Governor v8.1 Slow Asymmetric Governance."""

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


@dataclass(frozen=True)
class V8ExecutionConfig:
    """Configuration for dual-track buffered execution with 1d buy-side overlay."""

    n_hold: int = 40
    hold_buffer: int = 80
    industry_cap: float = 0.20
    max_monthly_turnover: Optional[float] = 0.25
    weighting_mode: Literal["sqrt_cap", "equal", "score_tilt"] = "sqrt_cap"
    score_tilt: float = 1.2
    max_single_weight: float = 0.07
    overlay_weight: float = 0.15
    overlay_veto_bottom_pct: float = 0.10


def resolve_family_map(
    factor_ids: Sequence[str],
    registry_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    family_overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Map string factor IDs to family/track names using registry metadata."""
    fam_map: dict[str, str] = {}
    for fid in factor_ids:
        sid = str(fid)
        if family_overrides and sid in family_overrides:
            fam_map[sid] = str(family_overrides[sid])
        elif registry_metadata and sid in registry_metadata:
            track = registry_metadata[sid].get("track") or registry_metadata[sid].get("family") or sid
            fam_map[sid] = str(track)
        else:
            fam_map[sid] = sid
    return fam_map


def compute_shrunk_ir(mat: np.ndarray, shrinkage_k: float = 12.0) -> np.ndarray:
    """Compute sample-size shrunk IR per factor (shape: ``(F, T_obs)``)."""
    n_factors = mat.shape[0]
    ir = np.zeros(n_factors, dtype=np.float64)
    for f in range(n_factors):
        v = mat[f]
        m = np.isfinite(v)
        cnt = int(m.sum())
        if cnt >= 6:
            mu = float(np.mean(v[m]))
            sd = float(np.std(v[m])) + 1e-6
            shrink = np.sqrt(cnt / (cnt + shrinkage_k))
            ir[f] = (mu / sd) * shrink
    return ir


def build_static9_invvol_ir_weights(
    ir_values: Mapping[str, float],
    vol_values: Mapping[str, float],
    min_ir_floor: float = 0.0,
    max_single_weight: float = 0.30,
) -> dict[str, float]:
    """Deterministic zero-seed Static-9 ``InvVol x IR`` factor weighting rule."""
    ids = sorted(ir_values.keys())
    if not ids:
        return {}
    raw = np.zeros(len(ids), dtype=np.float64)
    for i, fid in enumerate(ids):
        ir_v = max(float(ir_values.get(fid, 0.0)), min_ir_floor)
        vol_v = max(float(vol_values.get(fid, 1.0)), 1e-6)
        raw[i] = ir_v / vol_v
    if raw.sum() <= 1e-12:
        raw = np.ones(len(ids), dtype=np.float64)
    raw /= raw.sum()
    eff_cap = max(max_single_weight, 1.0 / len(ids))
    for _ in range(15):
        over = raw > eff_cap + 1e-12
        if not np.any(over):
            break
        excess = float(np.sum(raw[over] - eff_cap))
        raw[over] = eff_cap
        under = ~over
        if not np.any(under):
            break
        denom = float(raw[under].sum())
        if denom > 1e-12:
            raw[under] += excess * (raw[under] / denom)
        else:
            raw[under] += excess / float(under.sum())
    raw /= max(float(raw.sum()), 1e-12)
    return {fid: float(raw[i]) for i, fid in enumerate(ids)}


def _enforce_simplex_caps(
    w: np.ndarray,
    active_mask: np.ndarray,
    f2fam: np.ndarray,
    n_fam: int,
    factor_cap: float,
    family_cap: float,
) -> np.ndarray:
    """Enforce single-factor and family caps on the simplex over active factors."""
    w = np.where(active_mask, np.maximum(w, 0.0), 0.0).astype(np.float64)
    total = float(w.sum())
    if total <= 1e-12:
        if not np.any(active_mask):
            return w
        w = active_mask.astype(np.float64)
        return w / float(w.sum())
    w /= total

    for _ in range(30):
        changed = False
        over = w > factor_cap + 1e-12
        if np.any(over):
            excess = float(np.sum(w[over] - factor_cap))
            w[over] = factor_cap
            under = (~over) & active_mask & (w < factor_cap - 1e-12)
            if np.any(under):
                denom = float(w[under].sum())
                if denom > 1e-12:
                    w[under] += excess * (w[under] / denom)
                else:
                    w[under] += excess / float(under.sum())
            changed = True

        for fam_idx in range(n_fam):
            idx = (f2fam == fam_idx) & active_mask
            s = float(w[idx].sum())
            if s > family_cap + 1e-12:
                excess = s - family_cap
                w[idx] *= family_cap / s
                other = (~idx) & active_mask & (w < factor_cap - 1e-12)
                if np.any(other):
                    denom = float(w[other].sum())
                    if denom > 1e-12:
                        w[other] += excess * (w[other] / denom)
                    else:
                        w[other] += excess / float(other.sum())
                changed = True

        if not changed:
            break

    w = np.where(active_mask, w, 0.0)
    total = float(w.sum())
    if total > 1e-12:
        w /= total
    return w


def project_capped_weights(
    raw_ir: pd.Series,
    family_map: Mapping[str, str],
    factor_cap: float = 0.15,
    family_cap: float = 0.30,
    threshold: float = 0.05,
    active_ids: Sequence[str] | None = None,
    corr_penalty: pd.Series | None = None,
) -> pd.Series:
    """Project shrunk IR onto the simplex with single-factor, family, and correlation penalties."""
    ids = [str(k) for k in raw_ir.index]
    n_factors = len(ids)
    if n_factors == 0:
        return pd.Series(dtype=np.float64)

    active_set = set(str(k) for k in active_ids) if active_ids is not None else set(ids)
    active_mask = np.array([fid in active_set for fid in ids], dtype=bool)
    if not np.any(active_mask):
        return pd.Series(0.0, index=ids, dtype=np.float64)

    ir_arr = raw_ir.to_numpy(dtype=np.float64)
    w = np.where(active_mask, np.maximum(ir_arr - threshold, 0.0), 0.0)
    if int(np.sum(w > 0)) < min(5, int(active_mask.sum())):
        w = np.where(active_mask, np.maximum(ir_arr, 0.0), 0.0)

    if corr_penalty is not None and not corr_penalty.empty:
        pen = np.array([float(corr_penalty.get(fid, 1.0)) for fid in ids], dtype=np.float64)
        w = w * np.clip(pen, 0.05, 1.0)

    if w.sum() <= 1e-12:
        w = active_mask.astype(np.float64)
        return pd.Series(w / max(float(w.sum()), 1.0), index=ids, dtype=np.float64)

    w /= w.sum()
    fam_labels = sorted({str(family_map.get(fid, fid)) for fid in ids})
    fam_to_int = {lbl: idx for idx, lbl in enumerate(fam_labels)}
    f2fam = np.array([fam_to_int[str(family_map.get(fid, fid))] for fid in ids], dtype=np.int32)
    n_fam = len(fam_labels)

    min_needed = int(np.ceil(1.0 / max(factor_cap, 1e-6)))
    if int(active_mask.sum()) >= min_needed and int(np.sum(w > 0)) < min_needed:
        floor = active_mask.astype(np.float64)
        floor /= max(float(floor.sum()), 1.0)
        w = 0.70 * w + 0.30 * floor

    w = _enforce_simplex_caps(w, active_mask, f2fam, n_fam, factor_cap, family_cap)
    return pd.Series(w, index=ids, dtype=np.float64)


class AsymmetricGovernorV8:
    """Unified strict-PIT asymmetric factor governor with Lifecycle & Clustering wired in."""

    def __init__(
        self,
        factor_ids: Sequence[str],
        config: V8GovernorConfig | None = None,
        registry_metadata: Mapping[str, Mapping[str, Any]] | None = None,
        family_overrides: Mapping[str, str] | None = None,
        lifecycle_manager: LifecycleManager | None = None,
    ) -> None:
        self.factor_ids: list[str] = [str(f) for f in factor_ids]
        self.cfg: V8GovernorConfig = config or V8GovernorConfig()
        self.family_map: dict[str, str] = resolve_family_map(
            self.factor_ids,
            registry_metadata=registry_metadata,
            family_overrides=family_overrides,
        )
        self.lifecycle_manager: LifecycleManager | None = lifecycle_manager
        self._prev_long: dict[str, pd.Series] = {}
        self._prev_veto: dict[str, pd.Series] = {}

    def _resolve_active_ids(
        self,
        asof_date: Any,
        metrics_df: pd.DataFrame | None,
        data_health_ok: dict[str, bool] | bool | None,
        explicit_active_ids: Sequence[str] | None,
    ) -> list[str]:
        if explicit_active_ids is not None:
            return [str(x) for x in explicit_active_ids if str(x) in self.factor_ids]

        if self.lifecycle_manager is not None and self.cfg.use_lifecycle_gate:
            if metrics_df is not None or data_health_ok is not None:
                self.lifecycle_manager.update_states(
                    asof_date=asof_date,
                    metrics_df=metrics_df if metrics_df is not None else pd.DataFrame(),
                    data_health_ok=data_health_ok,
                )
            return [fid for fid in self.lifecycle_manager.get_active_groups() if fid in self.factor_ids]

        return list(self.factor_ids)

    def _apply_ema_and_caps(
        self,
        new_w: pd.Series,
        prev_w: pd.Series | None,
        live_ids: Sequence[str],
    ) -> pd.Series:
        active_set = set(live_ids)
        active_mask = np.array([fid in active_set for fid in self.factor_ids], dtype=bool)
        if prev_w is None:
            return new_w

        a = self.cfg.ema_alpha
        blended = (a * new_w + (1.0 - a) * prev_w).to_numpy(dtype=np.float64)
        fam_labels = sorted({str(self.family_map.get(fid, fid)) for fid in self.factor_ids})
        fam_to_int = {lbl: idx for idx, lbl in enumerate(fam_labels)}
        f2fam = np.array([fam_to_int[str(self.family_map.get(fid, fid))] for fid in self.factor_ids], dtype=np.int32)
        capped = _enforce_simplex_caps(
            blended,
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
        metrics_df: pd.DataFrame | None = None,
        data_health_ok: dict[str, bool] | bool | None = None,
        active_ids: Sequence[str] | None = None,
    ) -> Tuple[pd.Series, pd.Series]:
        """Compute strictly causal long/veto weights using ONLY dates ``s <= t - (H + 1)``."""
        if not (len(signal_days) == len(long_ex_df) == len(veto_ex_df)):
            raise ValueError(
                f"Length mismatch: signal_days={len(signal_days)}, "
                f"long_ex_df={len(long_ex_df)}, veto_ex_df={len(veto_ex_df)}"
            )

        cutoff = t - (self.cfg.horizon_days + 1)
        g_exp = [gi for gi, s in enumerate(signal_days) if s <= cutoff]

        live_ids = self._resolve_active_ids(
            asof_date=t,
            metrics_df=metrics_df,
            data_health_ok=data_health_ok,
            explicit_active_ids=active_ids,
        )
        if not live_ids:
            zeros = pd.Series(0.0, index=self.factor_ids, dtype=np.float64)
            return zeros, zeros.copy()

        if len(g_exp) < 6:
            uni = np.array([1.0 if fid in live_ids else 0.0 for fid in self.factor_ids], dtype=np.float64)
            uni /= max(float(uni.sum()), 1.0)
            s_uni = pd.Series(uni, index=self.factor_ids, dtype=np.float64)
            return s_uni, s_uni.copy()

        l_exp = long_ex_df.iloc[g_exp][self.factor_ids].to_numpy(dtype=np.float64).T
        v_exp = veto_ex_df.iloc[g_exp][self.factor_ids].to_numpy(dtype=np.float64).T
        ir_l_arr = compute_shrunk_ir(l_exp, self.cfg.shrinkage_k)
        ir_v_arr = compute_shrunk_ir(v_exp, self.cfg.shrinkage_k)

        g_roll = [
            gi for gi, s in enumerate(signal_days)
            if (cutoff - self.cfg.rolling_window_days) <= s <= cutoff
        ]
        if len(g_roll) >= 12:
            l_r = long_ex_df.iloc[g_roll][self.factor_ids].to_numpy(dtype=np.float64).T
            v_r = veto_ex_df.iloc[g_roll][self.factor_ids].to_numpy(dtype=np.float64).T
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

        # Re-enforce factor_cap & family_cap after EMA blending and COOLDOWN masking
        wl = self._apply_ema_and_caps(wl, self._prev_long.get(pool_key), live_ids)
        wv = self._apply_ema_and_caps(wv, self._prev_veto.get(pool_key), live_ids)

        self._prev_long[pool_key] = wl.copy()
        self._prev_veto[pool_key] = wv.copy()
        return wl, wv

    def score_cross_section(
        self,
        factor_frame: pd.DataFrame,
        w_long: pd.Series,
        w_veto: pd.Series,
    ) -> pd.Series:
        """Two-stage scoring: Stage-1 Risk Veto (drop bottom ``veto_drop_pct``), Stage-2 Long Rank."""
        if factor_frame.empty:
            return pd.Series(dtype=np.float64)

        fc = factor_frame.reindex(columns=self.factor_ids).astype(np.float64)
        med = fc.median(axis=0).fillna(0.0)
        fc = fc.fillna(med)

        wl = w_long.reindex(self.factor_ids).fillna(0.0).to_numpy(dtype=np.float64)
        wv = w_veto.reindex(self.factor_ids).fillna(0.0).to_numpy(dtype=np.float64)
        mat = fc.to_numpy(dtype=np.float64)

        veto_score = mat @ wv
        cutoff = float(np.quantile(veto_score, self.cfg.veto_drop_pct))
        surv_mask = veto_score >= cutoff
        if not np.any(surv_mask):
            return pd.Series(dtype=np.float64)

        long_score = (mat @ wl)[surv_mask]
        ranks = pd.Series(long_score, index=fc.index[surv_mask]).rank(pct=True)
        return ranks.astype(np.float64)


def build_buffered_weights_v8(
    prev_weights: Mapping[str, float],
    base_scores: pd.Series,
    industry_map: Mapping[str, str],
    tradable_mask: pd.Series,
    limit_up_mask: pd.Series | None = None,
    limit_dn_mask: pd.Series | None = None,
    short_pv_scores: pd.Series | None = None,
    total_mv_rmb: pd.Series | None = None,
    overlay: ExecutionOverlay1d | None = None,
    cfg: V8ExecutionConfig | None = None,
) -> dict[str, float]:
    """Dual-track portfolio builder combining slow rank-buffer & 1d buy-side ExecutionOverlay1d."""
    c = cfg or V8ExecutionConfig()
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
    max_per_ind = max(1, int(np.floor(c.n_hold * c.industry_cap + 1e-9)))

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
        selected.append(sym)
        ind = str(industry_map.get(sym, "UNKNOWN"))
        ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

    for _, sym in kept:
        if len(selected) >= c.n_hold:
            break
        ind = str(industry_map.get(sym, "UNKNOWN"))
        if ind_cnt.get(ind, 0) < max_per_ind:
            selected.append(sym)
            ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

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
                selected.append(sym)
                ind = str(industry_map.get(sym, "UNKNOWN"))
                ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

    sel_set = set(selected)
    for sym in ranked_syms:
        if len(selected) >= c.n_hold:
            break
        if sym in sel_set or sym in vetoed_buys:
            continue
        if _flag(limit_up_mask, sym, default=False) or (not _flag(tradable_mask, sym, default=True)):
            continue
        ind = str(industry_map.get(sym, "UNKNOWN"))
        if ind_cnt.get(ind, 0) < max_per_ind:
            selected.append(sym)
            sel_set.add(sym)
            ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

    if not selected:
        return {}

    eff_max_w = max(c.max_single_weight, 1.0 / len(selected))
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
        raw_w /= raw_w.sum()
        for _ in range(15):
            raw_w = np.minimum(raw_w, eff_max_w)
            raw_w /= raw_w.sum()
    elif c.weighting_mode == "score_tilt" and c.score_tilt > 0:
        sc = np.array([max(float(adj_scores.get(sym, 0.0)), 0.01) for sym in selected], dtype=np.float64)
        sc = sc / (float(sc.mean()) + 1e-9)
        raw_w = sc ** c.score_tilt
        raw_w /= raw_w.sum()
        for _ in range(15):
            raw_w = np.minimum(raw_w, eff_max_w)
            raw_w /= raw_w.sum()
    else:
        raw_w = np.full(len(selected), 1.0 / len(selected), dtype=np.float64)

    return {sym: float(raw_w[i]) for i, sym in enumerate(selected)}


def apply_futures_hedge_overlay(
    equity_returns: np.ndarray,
    index_returns: np.ndarray,
    hedge_ratio: float = 0.20,
    annual_basis_drag: float = 0.03,
) -> np.ndarray:
    """Apply static partial index futures beta hedge (e.g., IM/IC) with basis drag."""
    if not (0.0 <= hedge_ratio <= 1.0):
        raise ValueError("hedge_ratio must be in [0, 1]")
    daily_drag = hedge_ratio * (annual_basis_drag / 252.0)
    return equity_returns - hedge_ratio * index_returns - daily_drag


def apply_bond_etf_overlay(
    equity_returns: np.ndarray,
    bond_etf_returns: np.ndarray,
    equity_weight: float = 0.80,
) -> np.ndarray:
    """Blend equity sleeve with orthogonal Treasury Bond ETF sleeve (e.g., 511260)."""
    if not (0.0 <= equity_weight <= 1.0):
        raise ValueError("equity_weight must be in [0, 1]")
    return equity_weight * equity_returns + (1.0 - equity_weight) * bond_etf_returns
