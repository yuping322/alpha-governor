"""Alpha-Governor v10 16-Point Empirical Factor Admission & Stress-Probe Gate.

Codifies every empirically proven admission & red-team check from Batches 1-8:
  - Fix #1: Dual-track certification (LONG_ALPHA vs AVOIDANCE_GATE vs DUAL_TRACK)
  - Fix #2: Half-life-aware dual placebo (p_shift for fast/med + p_cs for all/slow)
  - Fix #3: Mandatory Style/Size Orthogonality gate (|corr_size| < 0.35, |corr_core| < 0.60)
  - Fix #5: Multi-year LOYO consistency floor (blocks 2Y mirages)
  - Fix #6: Minimum cross-sectional coverage floor (>= 0.30)
  - Fix #7: Q5-vs-Q4 crowded-cliff monotonicity check (>= -0.01)
  - Fix #8: Execution delay-1 IC retention check (>= 0.80)
  - Fix #11: Top-Q liquidity capacity ratio audit (>= 0.70 of pool median ADV20)
  - Fix #12: Double-cost 30bps survival (>= +1.5%) + period win-rate (>= 55%) + worst-period floor
  - Fix #13: 4-Phase start-date timing jitter audit (offset=0,5,10,15)
  - Fix #14: Live Top-K (Top-30/50) extreme-tail monotonicity check
  - Fix #15: Industry crowding audit (max single-industry weight <= 0.18)
  - Fix #16: Automatic Zero-Inflation detection (zero_share > 0.50 -> BINARY_EVENT_GATE)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from ..mining.factory import (
    _fast_half_life_wide,
    _mean_cross_sectional_corr,
    _newey_west_tstat,
    _safe_row_spearman,
)

FactorTrack = Literal["LONG_ALPHA", "AVOIDANCE_GATE", "DUAL_TRACK", "BINARY_EVENT_GATE", "REJECTED"]


@dataclass(frozen=True)
class V10AdmissionConfig:
    """Strict empirical redlines for Alpha-Governor v10 factor admission."""

    # Core statistical & coverage gates (#1, #2, #3, #5, #6)
    min_coverage_ratio: float = 0.30
    min_mean_ic: float = 0.020
    min_icir: float = 0.30
    min_nw_tstat: float = 1.80
    require_h1_h2_same_sign: bool = True
    min_loyo_pos_ratio: float = 0.70
    max_abs_corr_core: float = 0.60
    max_abs_corr_size: float = 0.35
    slow_half_life_threshold: float = 45.0
    max_p_shift_fast: float = 0.15
    max_p_cs: float = 0.05

    # Economic & structural stress gates (#7, #8, #11, #12, #13, #14, #15)
    min_long_net15: float = 0.015
    min_long_net30: float = 0.015
    min_avoid_net15: float = 0.010
    min_q5_minus_q4: float = -0.010
    min_delay1_retention: float = 0.80
    min_top_q_adv_ratio: float = 0.70
    min_period_win_rate: float = 0.55
    min_worst_period_excess: float = -0.050
    max_ind_weight_q5: float = 0.18
    max_phase_spread: float = 0.050
    min_phase_net15: float = 0.000
    min_live_topk_net15: float = 0.000

    # Zero-inflation binary event routing (#16)
    zero_inflation_threshold: float = 0.50
    min_event_avoid_spread: float = 0.008

    # Evaluation cadence
    horizon_days: int = 20
    min_obs: int = 25
    one_way_cost_base: float = 0.00155
    one_way_cost_stress: float = 0.00300


@dataclass(frozen=True)
class V10AdmissionVerdict:
    """Comprehensive v10 admission verdict with full probe diagnostics."""

    factor_id: str
    pool_id: str
    track: FactorTrack
    direction: int
    zero_share: float
    coverage_ratio: float
    mean_ic: float
    icir: float
    nw_tstat: float
    h1_h2_same_sign: bool
    loyo_pos_ratio: float
    half_life_days: float
    top_q5_net15: float
    top_q5_net30: float
    q5_minus_q4: float
    avoid_net15: float
    ann_to: float
    top_q_adv_ratio: float
    period_win_rate: float
    worst_period_excess: float
    max_ind_wt_q5: float
    delay1_ic_retention: float
    phase_min_net15: float
    phase_spread_net15: float
    live_top30_net15: float
    max_abs_corr_core: float
    abs_corr_size: float
    p_shift: float
    p_cs: float
    requires_staggered_tranches: bool
    checks: dict[str, bool]
    reject_reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_id": self.factor_id,
            "pool_id": self.pool_id,
            "track": self.track,
            "direction": self.direction,
            "zero_share": round(self.zero_share, 4),
            "coverage_ratio": round(self.coverage_ratio, 4),
            "mean_ic": round(self.mean_ic, 5),
            "icir": round(self.icir, 4),
            "nw_tstat": round(self.nw_tstat, 3),
            "h1_h2_same_sign": self.h1_h2_same_sign,
            "loyo_pos_ratio": round(self.loyo_pos_ratio, 3),
            "half_life_days": round(self.half_life_days, 1),
            "top_q5_net15": round(self.top_q5_net15, 5),
            "top_q5_net30": round(self.top_q5_net30, 5),
            "q5_minus_q4": round(self.q5_minus_q4, 5),
            "avoid_net15": round(self.avoid_net15, 5),
            "ann_to": round(self.ann_to, 2),
            "top_q_adv_ratio": round(self.top_q_adv_ratio, 3),
            "period_win_rate": round(self.period_win_rate, 3),
            "worst_period_excess": round(self.worst_period_excess, 4),
            "max_ind_wt_q5": round(self.max_ind_wt_q5, 3),
            "delay1_ic_retention": round(self.delay1_ic_retention, 3),
            "phase_min_net15": round(self.phase_min_net15, 4),
            "phase_spread_net15": round(self.phase_spread_net15, 4),
            "live_top30_net15": round(self.live_top30_net15, 4),
            "max_abs_corr_core": round(self.max_abs_corr_core, 4),
            "abs_corr_size": round(self.abs_corr_size, 4),
            "p_shift": round(self.p_shift, 4),
            "p_cs": round(self.p_cs, 4),
            "requires_staggered_tranches": self.requires_staggered_tranches,
            "reject_reasons": "; ".join(self.reject_reasons),
        }


def detect_zero_inflation(panel: pd.DataFrame, eps: float = 1e-12) -> float:
    """Return fraction of finite observations equal to zero (Fix #16)."""
    arr = panel.to_numpy(dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return 0.0
    return float(np.mean(np.abs(fin) <= eps))


def fast_circular_shift_placebo(
    oriented_panel: pd.DataFrame,
    fwd_ret_panel: pd.DataFrame,
    obs_abs_ic: float,
    min_obs: int = 25,
    n_shifts: int = 25,
) -> float:
    """Zero-RNG vectorized circular date-shift placebo p-value."""
    f_arr = oriented_panel.to_numpy(dtype=np.float64)
    r_arr = fwd_ret_panel.to_numpy(dtype=np.float64)
    t_len = f_arr.shape[0]
    if t_len < 6 or not np.isfinite(obs_abs_ic):
        return 1.0
    offsets = [k for k in range(2, t_len - 1)]
    if not offsets:
        return 1.0
    if len(offsets) > n_shifts:
        step = max(1, len(offsets) // n_shifts)
        offsets = offsets[::step][:n_shifts]
    exceed = 0
    for shift in offsets:
        r_sh = np.roll(r_arr, shift, axis=0)
        ics = [_safe_row_spearman(f_arr[i], r_sh[i], min_obs) for i in range(t_len)]
        valid = [x for x in ics if np.isfinite(x)]
        if valid and abs(float(np.mean(valid))) >= obs_abs_ic:
            exceed += 1
    return float((exceed + 1) / (len(offsets) + 1))


def fast_cs_block_placebo(
    oriented_panel: pd.DataFrame,
    fwd_ret_panel: pd.DataFrame,
    obs_abs_ic: float,
    min_obs: int = 25,
    n_shifts: int = 25,
) -> float:
    """Zero-RNG cross-sectional column-shift placebo (safe for slow factors, Fix #2)."""
    f_arr = oriented_panel.to_numpy(dtype=np.float64)
    r_arr = fwd_ret_panel.to_numpy(dtype=np.float64)
    t_len, n_cols = f_arr.shape
    if t_len < 4 or n_cols < min_obs or not np.isfinite(obs_abs_ic):
        return 1.0
    stride = max(1, n_cols // (n_shifts + 2))
    shifts = [k * stride for k in range(1, n_shifts + 1) if (k * stride) % n_cols != 0]
    if not shifts:
        return 1.0
    exceed = 0
    for s in shifts:
        r_sh = np.roll(r_arr, s, axis=1)
        ics = [_safe_row_spearman(f_arr[i], r_sh[i], min_obs) for i in range(t_len)]
        valid = [x for x in ics if np.isfinite(x)]
        if valid and abs(float(np.mean(valid))) >= obs_abs_ic:
            exceed += 1
    return float((exceed + 1) / (len(shifts) + 1))


def _evaluate_binary_event_tail(
    raw_panel: pd.DataFrame,
    fwd_ret_panel: pd.DataFrame,
    horizon_days: int,
    min_obs: int,
) -> tuple[float, float, int]:
    """Evaluate zero-inflated event factor as Non-Event minus Event-Triggered spread (Fix #16)."""
    spreads: list[float] = []
    avoid_gains: list[float] = []
    for dt in raw_panel.index:
        s = raw_panel.loc[dt].to_numpy(dtype=np.float64)
        r = fwd_ret_panel.loc[dt].to_numpy(dtype=np.float64)
        valid = np.isfinite(s) & np.isfinite(r)
        if int(valid.sum()) < min_obs:
            continue
        vs, vr = s[valid], r[valid]
        evt = np.abs(vs) > 1e-12
        non_evt = ~evt
        if int(evt.sum()) < 5 or int(non_evt.sum()) < 10:
            continue
        bench = float(np.mean(vr))
        r_non = float(np.mean(vr[non_evt]))
        r_evt = float(np.mean(vr[evt]))
        spreads.append(r_non - r_evt)
        avoid_gains.append(r_non - bench)

    if len(spreads) < 4:
        return 0.0, 0.0, -1
    ann = 252.0 / horizon_days
    mid = len(spreads) // 2
    h1_dir = -1 if float(np.mean(spreads[:mid])) >= 0.0 else 1
    oriented_avoid = np.array(avoid_gains) * (-1.0 if h1_dir == 1 else 1.0)
    avoid_cagr = float(np.prod(1.0 + np.clip(oriented_avoid, -0.95, 5.0)) ** (ann / len(oriented_avoid)) - 1.0)
    spread_ann = float(np.mean(spreads) * ann)
    return avoid_cagr, spread_ann, h1_dir


def _eval_quantile_and_probes(
    oriented_panel: pd.DataFrame,
    fwd_ret_panel: pd.DataFrame,
    adv20_panel: pd.DataFrame | None,
    ind_map: Mapping[str, str] | None,
    cfg: V10AdmissionConfig,
    live_top_k: int = 30,
) -> dict[str, float]:
    """Compute Net@15.5bps, Net@30bps, Q5-Q4, Avoid, TO, ADV ratio, WinRate, Worst20d, IndWt, LiveTopK."""
    prev_top: dict[str, float] = {}
    prev_keep: dict[str, float] = {}
    prev_topk: dict[str, float] = {}
    ex15, ex30, q5q4, avoid, to_list, adv_ratios, max_inds, topk_ex15 = [], [], [], [], [], [], [], []
    cols = list(oriented_panel.columns)

    for dt in oriented_panel.index:
        s = oriented_panel.loc[dt].to_numpy(dtype=np.float64)
        r = fwd_ret_panel.loc[dt].to_numpy(dtype=np.float64)
        valid = np.isfinite(s) & np.isfinite(r)
        n = int(valid.sum())
        if n < cfg.min_obs:
            continue
        vs, vr = s[valid], r[valid]
        vc = [cols[j] for j, ok in enumerate(valid) if ok]

        order = np.lexsort((np.arange(n), -vs))
        k20 = max(1, int(round(n * 0.20)))
        q5_idx = order[:k20]
        q4_idx = order[k20 : min(n, 2 * k20)]
        keep_idx = order[: max(1, n - k20)]
        tk = min(live_top_k, n)
        topk_idx = order[:tk]

        top_syms = [vc[i] for i in q5_idx]
        keep_syms = [vc[i] for i in keep_idx]
        topk_syms = [vc[i] for i in topk_idx]

        w_top = {sym: 1.0 / len(top_syms) for sym in top_syms}
        w_keep = {sym: 1.0 / len(keep_syms) for sym in keep_syms}
        w_topk = {sym: 1.0 / len(topk_syms) for sym in topk_syms}

        to_top = 0.0 if not prev_top else 0.5 * sum(abs(w_top.get(k, 0.0) - prev_top.get(k, 0.0)) for k in set(w_top) | set(prev_top))
        to_keep = 0.0 if not prev_keep else 0.5 * sum(abs(w_keep.get(k, 0.0) - prev_keep.get(k, 0.0)) for k in set(w_keep) | set(prev_keep))
        to_topk = 0.0 if not prev_topk else 0.5 * sum(abs(w_topk.get(k, 0.0) - prev_topk.get(k, 0.0)) for k in set(w_topk) | set(prev_topk))
        prev_top, prev_keep, prev_topk = w_top, w_keep, w_topk

        bench = float(np.mean(vr))
        q5_g = float(np.mean(vr[q5_idx]))
        q4_g = float(np.mean(vr[q4_idx])) if len(q4_idx) > 0 else np.nan
        keep_g = float(np.mean(vr[keep_idx]))
        topk_g = float(np.mean(vr[topk_idx]))

        ex15.append((q5_g - to_top * 2.0 * cfg.one_way_cost_base) - bench)
        ex30.append((q5_g - to_top * 2.0 * cfg.one_way_cost_stress) - bench)
        q5q4.append(q5_g - q4_g if np.isfinite(q4_g) else np.nan)
        avoid.append((keep_g - to_keep * 2.0 * cfg.one_way_cost_base) - bench)
        topk_ex15.append((topk_g - to_topk * 2.0 * cfg.one_way_cost_base) - bench)
        to_list.append(to_top)

        if adv20_panel is not None and dt in adv20_panel.index:
            a_row = adv20_panel.loc[dt].to_numpy(dtype=np.float64)[valid]
            a_all = a_row[np.isfinite(a_row)]
            a_q5 = a_row[q5_idx]
            a_q5 = a_q5[np.isfinite(a_q5)]
            if len(a_all) > 0 and len(a_q5) > 0 and float(np.median(a_all)) > 0:
                adv_ratios.append(float(np.median(a_q5) / np.median(a_all)))

        if ind_map is not None:
            cnts: dict[str, int] = {}
            for sym in top_syms:
                ind = ind_map.get(sym, "OTHER")
                cnts[ind] = cnts.get(ind, 0) + 1
            max_inds.append(max(cnts.values()) / len(top_syms))

    ann = 252.0 / cfg.horizon_days
    if len(ex15) < 4:
        return {
            "net15": np.nan, "net30": np.nan, "q5_minus_q4": np.nan, "avoid15": np.nan,
            "ann_to": np.nan, "adv_ratio": 1.0, "worst_20d": np.nan, "win_rate": np.nan,
            "max_ind_wt": 0.0, "live_top30_net15": np.nan,
        }
    arr15 = np.array(ex15)
    arr30 = np.array(ex30)
    arr_av = np.array(avoid)
    arr_tk = np.array(topk_ex15)
    arr_q = np.array([x for x in q5q4 if np.isfinite(x)])
    return {
        "net15": float(np.prod(1.0 + np.clip(arr15, -0.95, 5.0)) ** (ann / len(arr15)) - 1.0),
        "net30": float(np.prod(1.0 + np.clip(arr30, -0.95, 5.0)) ** (ann / len(arr30)) - 1.0),
        "q5_minus_q4": float(np.mean(arr_q) * ann) if len(arr_q) > 0 else np.nan,
        "avoid15": float(np.prod(1.0 + np.clip(arr_av, -0.95, 5.0)) ** (ann / len(arr_av)) - 1.0),
        "ann_to": float(np.mean(to_list) * ann),
        "adv_ratio": float(np.mean(adv_ratios)) if adv_ratios else 1.0,
        "worst_20d": float(np.min(arr15)),
        "win_rate": float(np.mean(arr15 > 0.0)),
        "max_ind_wt": float(np.mean(max_inds)) if max_inds else 0.0,
        "live_top30_net15": float(np.prod(1.0 + np.clip(arr_tk, -0.95, 5.0)) ** (ann / len(arr_tk)) - 1.0),
    }


def evaluate_v10_admission(
    factor_id: str,
    pool_id: str,
    factor_reb: pd.DataFrame,
    fwd_ret_reb: pd.DataFrame,
    pool_mask: pd.DataFrame,
    *,
    factor_daily: pd.DataFrame | None = None,
    fwd_ret_daily: pd.DataFrame | None = None,
    adv20_reb: pd.DataFrame | None = None,
    ind_map: Mapping[str, str] | None = None,
    core_panels_reb: Mapping[str, pd.DataFrame] | None = None,
    size_panel_reb: pd.DataFrame | None = None,
    fwd_ret_delay1_reb: pd.DataFrame | None = None,
    config: V10AdmissionConfig | None = None,
) -> V10AdmissionVerdict:
    """Run the full 16-point Alpha-Governor v10 admission audit on a candidate factor."""
    cfg = config or V10AdmissionConfig()
    sub_f = factor_reb.where(pool_mask)
    sub_r = fwd_ret_reb.where(pool_mask)

    cov = float(sub_f.notna().sum().sum() / max(1, int(pool_mask.sum().sum())))
    zero_share = detect_zero_inflation(sub_f)

    # Half-life estimation
    if factor_daily is not None and len(factor_daily) >= 10:
        hl = float(_fast_half_life_wide(factor_daily, max_samples=40, min_obs=20))
        if not np.isfinite(hl):
            hl = 45.0
    else:
        hl = 45.0

    # Cross-sectional IC & strictly causal H1-only sign orientation
    ic_s = pd.Series(
        {
            dt: _safe_row_spearman(
                sub_f.loc[dt].to_numpy(dtype=np.float64),
                sub_r.loc[dt].to_numpy(dtype=np.float64),
                cfg.min_obs,
            )
            for dt in sub_f.index
        },
        dtype=np.float64,
    ).dropna()

    if len(ic_s) < 6:
        return V10AdmissionVerdict(
            factor_id=factor_id, pool_id=pool_id, track="REJECTED", direction=1,
            zero_share=zero_share, coverage_ratio=cov, mean_ic=0.0, icir=0.0, nw_tstat=0.0,
            h1_h2_same_sign=False, loyo_pos_ratio=0.0, half_life_days=hl,
            top_q5_net15=0.0, top_q5_net30=0.0, q5_minus_q4=0.0, avoid_net15=0.0,
            ann_to=0.0, top_q_adv_ratio=0.0, period_win_rate=0.0, worst_period_excess=0.0,
            max_ind_wt_q5=0.0, delay1_ic_retention=0.0, phase_min_net15=0.0, phase_spread_net15=0.0,
            live_top30_net15=0.0, max_abs_corr_core=0.0, abs_corr_size=0.0,
            p_shift=1.0, p_cs=1.0, requires_staggered_tranches=False,
            checks={"sufficient_periods": False}, reject_reasons=["insufficient_valid_periods"],
        )

    mid = len(ic_s) // 2
    direction = 1 if float(ic_s.iloc[:mid].mean()) >= 0.0 else -1
    ori_ic = ic_s * direction
    ori_f = sub_f * direction

    mean_ic = float(ori_ic.mean())
    std_ic = float(ori_ic.std(ddof=1))
    icir = mean_ic / std_ic if std_ic > 1e-12 else 0.0
    nw_t = float(_newey_west_tstat(ori_ic, 1))
    h1_same = bool(float(ori_ic.iloc[:mid].mean()) > 0.0 and float(ori_ic.iloc[mid:].mean()) > 0.0)
    yr_means = ori_ic.groupby(ori_ic.index.year).mean()
    loyo_ratio = float((yr_means > 0.0).mean()) if len(yr_means) > 0 else 0.0

    # Fix #16: Route zero-inflated factors strictly to Binary Event Gate
    if zero_share > cfg.zero_inflation_threshold:
        ev_avoid, _, ev_dir = _evaluate_binary_event_tail(sub_f, sub_r, cfg.horizon_days, cfg.min_obs)
        p_cs = fast_cs_block_placebo(ori_f, sub_r, abs(mean_ic), cfg.min_obs)
        checks = {
            "zero_inflated_binary_route": True,
            "coverage": cov >= cfg.min_coverage_ratio,
            "ic_and_tstat": mean_ic >= cfg.min_mean_ic and nw_t >= cfg.min_nw_tstat,
            "h1_h2_same_sign": h1_same or (not cfg.require_h1_h2_same_sign),
            "event_avoid_gain": ev_avoid >= cfg.min_event_avoid_spread,
            "placebo_cs": p_cs <= cfg.max_p_cs,
        }
        reasons = [k for k, ok in checks.items() if not ok]
        track: FactorTrack = "BINARY_EVENT_GATE" if not reasons else "REJECTED"
        return V10AdmissionVerdict(
            factor_id=factor_id, pool_id=pool_id, track=track, direction=ev_dir,
            zero_share=zero_share, coverage_ratio=cov, mean_ic=mean_ic, icir=icir, nw_tstat=nw_t,
            h1_h2_same_sign=h1_same, loyo_pos_ratio=loyo_ratio, half_life_days=hl,
            top_q5_net15=0.0, top_q5_net30=0.0, q5_minus_q4=0.0, avoid_net15=ev_avoid,
            ann_to=0.0, top_q_adv_ratio=1.0, period_win_rate=0.5, worst_period_excess=0.0,
            max_ind_wt_q5=0.0, delay1_ic_retention=1.0, phase_min_net15=0.0, phase_spread_net15=0.0,
            live_top30_net15=0.0, max_abs_corr_core=0.0, abs_corr_size=0.0,
            p_shift=1.0, p_cs=p_cs, requires_staggered_tranches=False,
            checks=checks, reject_reasons=reasons,
        )

    # Fix #2: Dual placebo
    p_shift = fast_circular_shift_placebo(ori_f, sub_r, abs(mean_ic), cfg.min_obs)
    p_cs = fast_cs_block_placebo(ori_f, sub_r, abs(mean_ic), cfg.min_obs)
    placebo_ok = (p_cs <= cfg.max_p_cs) if hl > cfg.slow_half_life_threshold else (p_shift <= cfg.max_p_shift_fast and p_cs <= cfg.max_p_cs)

    # Fix #3: Core & Size Orthogonality
    max_corr_core = 0.0
    if core_panels_reb:
        for cv in core_panels_reb.values():
            cc = abs(float(_mean_cross_sectional_corr(ori_f, cv.where(pool_mask), 20)))
            if np.isfinite(cc) and cc > max_corr_core:
                max_corr_core = cc
    abs_corr_size = 0.0
    if size_panel_reb is not None:
        sz = abs(float(_mean_cross_sectional_corr(ori_f, size_panel_reb.where(pool_mask), 20)))
        abs_corr_size = sz if np.isfinite(sz) else 0.0

    # Fix #8: Delay-1 IC retention
    delay1_ret = 1.0
    if fwd_ret_delay1_reb is not None and mean_ic > 1e-6:
        sub_r1 = fwd_ret_delay1_reb.where(pool_mask)
        ic_d1 = pd.Series(
            {
                dt: _safe_row_spearman(
                    ori_f.loc[dt].to_numpy(dtype=np.float64),
                    sub_r1.loc[dt].to_numpy(dtype=np.float64),
                    cfg.min_obs,
                )
                for dt in ori_f.index
            },
            dtype=np.float64,
        ).dropna()
        if len(ic_d1) >= 4:
            delay1_ret = float(ic_d1.mean() / mean_ic)

    # Quantile & Probes (#7, #11, #12, #14, #15)
    st = _eval_quantile_and_probes(ori_f, sub_r, adv20_reb, ind_map, cfg, live_top_k=30)

    # Fix #13: 4-Phase Start-Date Jitter check if daily panels supplied
    phase_min = st["net15"]
    phase_spread = 0.0
    if factor_daily is not None and fwd_ret_daily is not None and len(factor_daily) >= 60:
        p_nets: list[float] = []
        d_idx = factor_daily.index
        for off in (0, 5, 10, 15):
            pdates = d_idx[off :: cfg.horizon_days]
            if len(pdates) < 5:
                continue
            f_p = (factor_daily.reindex(pdates) * direction)
            r_p = fwd_ret_daily.reindex(pdates)
            ps = _eval_quantile_and_probes(f_p, r_p, None, None, cfg, live_top_k=30)
            if np.isfinite(ps["net15"]):
                p_nets.append(ps["net15"])
        if len(p_nets) >= 2:
            phase_min = float(min(p_nets))
            phase_spread = float(max(p_nets) - min(p_nets))

    requires_staggered = bool(hl < 15.0 or phase_spread > cfg.max_phase_spread)

    # Common base checks
    base_checks = {
        "coverage": cov >= cfg.min_coverage_ratio,
        "mean_ic": mean_ic >= cfg.min_mean_ic,
        "icir": icir >= cfg.min_icir,
        "nw_tstat": nw_t >= cfg.min_nw_tstat,
        "h1_h2_same_sign": h1_same or (not cfg.require_h1_h2_same_sign),
        "loyo_consistency": loyo_ratio >= cfg.min_loyo_pos_ratio,
        "core_orthogonal": max_corr_core < cfg.max_abs_corr_core,
        "size_orthogonal": abs_corr_size < cfg.max_abs_corr_size,
        "dual_placebo": placebo_ok,
        "delay1_retention": delay1_ret >= cfg.min_delay1_retention,
    }
    long_checks = {
        "long_net15": bool(np.isfinite(st["net15"]) and st["net15"] >= cfg.min_long_net15),
        "long_net30_stress": bool(np.isfinite(st["net30"]) and st["net30"] >= cfg.min_long_net30),
        "q5_q4_monotonic": bool(np.isfinite(st["q5_minus_q4"]) and st["q5_minus_q4"] >= cfg.min_q5_minus_q4),
        "top_q_adv_capacity": bool(st["adv_ratio"] >= cfg.min_top_q_adv_ratio),
        "period_win_rate": bool(np.isfinite(st["win_rate"]) and st["win_rate"] >= cfg.min_period_win_rate),
        "worst_period_floor": bool(np.isfinite(st["worst_20d"]) and st["worst_20d"] >= cfg.min_worst_period_excess),
        "industry_crowding": bool(st["max_ind_wt"] <= cfg.max_ind_weight_q5),
        "phase_jitter_min": bool(np.isfinite(phase_min) and phase_min >= cfg.min_phase_net15),
        "live_top30_monotonic": bool(np.isfinite(st["live_top30_net15"]) and st["live_top30_net15"] >= cfg.min_live_topk_net15),
    }
    avoid_checks = {
        "avoid_net15": bool(np.isfinite(st["avoid15"]) and st["avoid15"] >= cfg.min_avoid_net15),
    }

    all_checks = {**base_checks, **long_checks, **avoid_checks}
    base_ok = all(base_checks.values())
    long_ok = base_ok and all(long_checks.values())
    avoid_ok = base_ok and all(avoid_checks.values())

    if long_ok and avoid_ok:
        track = "DUAL_TRACK"
    elif long_ok:
        track = "LONG_ALPHA"
    elif avoid_ok:
        track = "AVOIDANCE_GATE"
    else:
        track = "REJECTED"

    reasons = [k for k, ok in all_checks.items() if not ok] if track == "REJECTED" else []

    return V10AdmissionVerdict(
        factor_id=factor_id,
        pool_id=pool_id,
        track=track,
        direction=direction,
        zero_share=zero_share,
        coverage_ratio=cov,
        mean_ic=mean_ic,
        icir=icir,
        nw_tstat=nw_t,
        h1_h2_same_sign=h1_same,
        loyo_pos_ratio=loyo_ratio,
        half_life_days=hl,
        top_q5_net15=float(st["net15"]),
        top_q5_net30=float(st["net30"]),
        q5_minus_q4=float(st["q5_minus_q4"]),
        avoid_net15=float(st["avoid15"]),
        ann_to=float(st["ann_to"]),
        top_q_adv_ratio=float(st["adv_ratio"]),
        period_win_rate=float(st["win_rate"]),
        worst_period_excess=float(st["worst_20d"]),
        max_ind_wt_q5=float(st["max_ind_wt"]),
        delay1_ic_retention=delay1_ret,
        phase_min_net15=phase_min,
        phase_spread_net15=phase_spread,
        live_top30_net15=float(st["live_top30_net15"]),
        max_abs_corr_core=max_corr_core,
        abs_corr_size=abs_corr_size,
        p_shift=p_shift,
        p_cs=p_cs,
        requires_staggered_tranches=requires_staggered,
        checks=all_checks,
        reject_reasons=reasons,
    )
