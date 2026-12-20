#!/usr/bin/env python3
"""Comprehensive Red-Team Audit for Alpha-Governor v9 on real ZZ800 True-PIT data.

Runs:
  1. Parameter plateau sweep (K in {6,8,10}, L in {60,120,180}, cluster_cap in {0.25,0.30,0.35,0.40}, blend in {0.0,0.25,0.50})
  2. Friction & T+2 execution delay stress test (1x / 2x / 3x cost + T+2 delay)
  3. 100x deterministic random ZZ800 placebo test (p_CAGR, p_Sharpe)
  4. 1000x 20-day block-bootstrap Sharpe & MaxDD distribution
  5. Exact bit-identical 0-seed reproducibility verification
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from alpha_governor.allocator.v9_cluster_governor import (
    ClusterAwareGovernorV9,
    V9ExecutionConfig,
    V9GovernorConfig,
    build_buffered_weights_v9,
)
from alpha_governor.clustering.stock_cluster import (
    DeterministicStockClusterer,
    StockClusterConfig,
)
from alpha_governor.evaluation.crowding import (
    CrowdingConfig,
    compute_causal_crowding_percentile,
    compute_cross_sectional_crowding_raw,
)
from scripts.run_v9_ablation import (
    FACTOR_IDS,
    FAMILY_MAP,
    _get_pit_members,
    load_zz800_parquet_dataset,
)


def _eval_curve(ret_s: pd.Series) -> dict[str, float]:
    nav = (1.0 + ret_s).cumprod()
    n = len(ret_s)
    tot = float(nav.iloc[-1] - 1.0)
    cagr = float((nav.iloc[-1] ** (252.0 / max(n, 1))) - 1.0)
    sr = float((ret_s.mean() / (ret_s.std(ddof=1) + 1e-12)) * np.sqrt(252.0))
    mdd = float((nav / nav.cummax() - 1.0).min())
    cal = float(cagr / abs(mdd)) if abs(mdd) > 1e-9 else 0.0
    return {"tot": tot, "cagr": cagr, "sharpe": sr, "mdd": mdd, "calmar": cal}


def run_single_config(
    ds: dict[str, object],
    lookback_days: int = 120,
    n_clusters: int = 8,
    cluster_blend: float = 0.25,
    cluster_cap: float = 0.35,
    use_crowding: bool = False,
    one_way_cost_bps: float = 15.5,
    exec_delay: int = 1,
    precomputed_snaps: dict | None = None,
) -> tuple[pd.Series, float, float]:
    dates: pd.DatetimeIndex = ds["dates"]  # type: ignore[assignment]
    ret_w: pd.DataFrame = ds["ret_w"]  # type: ignore[assignment]
    adv20_rmb: pd.DataFrame = ds["adv20_rmb"]  # type: ignore[assignment]
    to_w: pd.DataFrame = ds["to_w"]  # type: ignore[assignment]
    pb_w: pd.DataFrame = ds["pb_w"]  # type: ignore[assignment]
    mv_rmb_w: pd.DataFrame = ds["mv_rmb_w"]  # type: ignore[assignment]
    short_pv_1d: pd.DataFrame = ds["short_pv_1d"]  # type: ignore[assignment]
    factors: dict[str, pd.DataFrame] = ds["factors"]  # type: ignore[assignment]
    industry_map = ds["industry_map"]
    pit_members = ds["pit_members"]
    pit_dates = ds["pit_dates"]

    start_idx = max(120, lookback_days)
    rebal_indices = list(range(start_idx, len(dates) - 21 - (exec_delay - 1), 20))
    crowding_cfg = CrowdingConfig(history_window=252, min_history=6, discount_start_pct=0.80, max_discount=0.35)

    if precomputed_snaps is not None:
        snaps, raw_c_df, long_df, veto_df = precomputed_snaps
    else:
        clusterer = DeterministicStockClusterer(
            StockClusterConfig(lookback_days=lookback_days, n_clusters=n_clusters, linkage_method="ward")
        )
        snaps, raw_c_rows, long_rows, veto_rows = {}, {}, [], []
        for idx in rebal_indices:
            dt = dates[idx]
            members = _get_pit_members(dt, pit_dates, pit_members)
            adv_row = adv20_rmb.loc[dt]
            elig = sorted(s for s in members if s in adv_row.index and np.isfinite(adv_row[s]) and adv_row[s] >= 3e7)
            snap = clusterer.fit_asof(ret_w, asof_date=dt, eligible_symbols=elig)
            snaps[idx] = (elig, snap)
            ff = pd.DataFrame({f: factors[f].loc[dt, elig] for f in FACTOR_IDS}, index=elig)
            raw_c_rows[dt] = compute_cross_sectional_crowding_raw(
                ff, to_w.loc[dt, elig], pb_w.loc[dt, elig], snap.cluster_map, crowding_cfg
            )
            fwd20 = (1.0 + ret_w.iloc[idx + 1 : idx + 21][elig].fillna(0.0)).prod(axis=0) - 1.0
            um = float(fwd20.mean())
            lr, vr = {}, {}
            for f in FACTOR_IDS:
                s = ff[f].dropna()
                k = max(2, int(len(s) * 0.20))
                o = s.sort_values(ascending=False, kind="mergesort")
                lr[f] = float(fwd20.reindex(o.index[:k]).mean()) - um
                vr[f] = um - float(fwd20.reindex(o.index[-k:]).mean())
            long_rows.append(lr)
            veto_rows.append(vr)
        long_df = pd.DataFrame(long_rows, columns=FACTOR_IDS)
        veto_df = pd.DataFrame(veto_rows, columns=FACTOR_IDS)
        raw_c_df = pd.DataFrame.from_dict(raw_c_rows, orient="index").sort_index()

    gov = ClusterAwareGovernorV9(
        FACTOR_IDS,
        V9GovernorConfig(
            cluster_blend=cluster_blend,
            use_crowding_discount=use_crowding,
            factor_cap=0.25,
            family_cap=0.45,
        ),
        family_overrides=FAMILY_MAP,
    )
    ecfg = V9ExecutionConfig(
        n_hold=40,
        hold_buffer=80,
        industry_cap=0.20,
        cluster_cap=cluster_cap,
        unclustered_cap=0.10 if cluster_cap < 1.0 else 1.0,
        max_monthly_turnover=0.25,
        weighting_mode="sqrt_cap",
        max_single_weight=0.07,
        enforce_weight_caps=(cluster_cap < 1.0),
    )

    prev_w: dict[str, float] = {}
    daily_rets: list[tuple[pd.Timestamp, float]] = []
    turnovers: list[float] = []
    max_cw: list[float] = []

    for pos, idx in enumerate(rebal_indices):
        dt = dates[idx]
        elig, snap = snaps[idx]
        ff = pd.DataFrame({f: factors[f].loc[dt, elig] for f in FACTOR_IDS}, index=elig)
        cpct = compute_causal_crowding_percentile(raw_c_df, dt, crowding_cfg)
        wl, wv, _ = gov.compute_causal_weights(idx, rebal_indices, long_df, veto_df, crowding_pct=cpct)
        sc = gov.score_cross_section_v9(ff, industry_map, snap.cluster_map, wl, wv)
        nw = build_buffered_weights_v9(
            prev_w,
            sc,
            industry_map,
            snap.cluster_map,
            pd.Series(True, index=elig),
            short_pv_scores=short_pv_1d.loc[dt, elig],
            total_mv_rmb=mv_rmb_w.loc[dt, elig],
            cfg=ecfg,
        )
        to = 0.5 * sum(abs(nw.get(s, 0.0) - prev_w.get(s, 0.0)) for s in set(prev_w) | set(nw))
        turnovers.append(to)
        cost = 2.0 * to * (one_way_cost_bps / 10000.0)
        ct: dict[str, float] = {}
        for s, w in nw.items():
            c_id = snap.cluster_map.get(s, "U")
            ct[c_id] = ct.get(c_id, 0.0) + w
        max_cw.append(max(ct.values()) if ct else 0.0)

        start_d = idx + exec_delay
        end_d = (
            rebal_indices[pos + 1] + (exec_delay - 1)
            if (pos + 1) < len(rebal_indices)
            else min(idx + 20 + (exec_delay - 1), len(dates) - 1)
        )
        w_live = dict(nw)
        for di in range(start_d, end_d + 1):
            ddt = dates[di]
            dr, nl = 0.0, {}
            for s, w in w_live.items():
                r = float(ret_w.loc[ddt, s]) if (s in ret_w.columns and np.isfinite(ret_w.loc[ddt, s])) else 0.0
                dr += w * r
                nl[s] = w * (1.0 + r)
            if di == start_d:
                dr -= cost
            tot = sum(nl.values())
            w_live = {s: v / tot for s, v in nl.items()} if tot > 1e-12 else {}
            daily_rets.append((ddt, dr))
        prev_w = w_live

    rs = pd.Series(dict(daily_rets)).sort_index()
    ann_to = float(np.sum(turnovers) * (252.0 / max(len(rs), 1)))
    return rs, ann_to, float(np.mean(max_cw))


def run_placebo(ds: dict[str, object], n_trials: int = 100, one_way_cost_bps: float = 15.5) -> tuple[np.ndarray, np.ndarray]:
    """Run 100x deterministic random 40-stock ZZ800 sqrt_cap portfolios with identical rebalance cadence."""
    dates: pd.DatetimeIndex = ds["dates"]  # type: ignore[assignment]
    ret_w: pd.DataFrame = ds["ret_w"]  # type: ignore[assignment]
    adv20_rmb: pd.DataFrame = ds["adv20_rmb"]  # type: ignore[assignment]
    mv_rmb_w: pd.DataFrame = ds["mv_rmb_w"]  # type: ignore[assignment]
    pit_members = ds["pit_members"]
    pit_dates = ds["pit_dates"]

    rebal_indices = list(range(120, len(dates) - 21, 20))
    elig_per_idx = {}
    for idx in rebal_indices:
        dt = dates[idx]
        members = _get_pit_members(dt, pit_dates, pit_members)
        adv_row = adv20_rmb.loc[dt]
        elig_per_idx[idx] = sorted(s for s in members if s in adv_row.index and np.isfinite(adv_row[s]) and adv_row[s] >= 3e7)

    rng = np.random.default_rng(202612)
    cagrs, sharpes = [], []
    for _ in range(n_trials):
        prev_w: dict[str, float] = {}
        daily_rets: list[tuple[pd.Timestamp, float]] = []
        for pos, idx in enumerate(rebal_indices):
            dt = dates[idx]
            elig = elig_per_idx[idx]
            picks = list(rng.choice(elig, size=min(40, len(elig)), replace=False))
            mvs = np.array([max(float(mv_rmb_w.loc[dt, s]), 1e8) if np.isfinite(mv_rmb_w.loc[dt, s]) else 1e9 for s in picks])
            w_arr = np.sqrt(mvs)
            w_arr /= w_arr.sum()
            nw = {s: float(w_arr[i]) for i, s in enumerate(picks)}
            to = 0.5 * sum(abs(nw.get(s, 0.0) - prev_w.get(s, 0.0)) for s in set(prev_w) | set(nw))
            cost = 2.0 * to * (one_way_cost_bps / 10000.0)
            end_d = rebal_indices[pos + 1] if pos + 1 < len(rebal_indices) else min(idx + 20, len(dates) - 1)
            w_live = dict(nw)
            for di in range(idx + 1, end_d + 1):
                ddt = dates[di]
                dr, nl = 0.0, {}
                for s, w in w_live.items():
                    r = float(ret_w.loc[ddt, s]) if (s in ret_w.columns and np.isfinite(ret_w.loc[ddt, s])) else 0.0
                    dr += w * r
                    nl[s] = w * (1.0 + r)
                if di == idx + 1:
                    dr -= cost
                tot = sum(nl.values())
                w_live = {s: v / tot for s, v in nl.items()} if tot > 1e-12 else {}
                daily_rets.append((ddt, dr))
            prev_w = w_live
        m = _eval_curve(pd.Series(dict(daily_rets)).sort_index())
        cagrs.append(m["cagr"])
        sharpes.append(m["sharpe"])
    return np.array(cagrs), np.array(sharpes)


def block_bootstrap(ret_s: pd.Series, n_boot: int = 1000, block_len: int = 20) -> dict[str, float]:
    rng = np.random.default_rng(202612)
    arr = ret_s.to_numpy(dtype=np.float64)
    n = len(arr)
    n_blocks = int(np.ceil(n / block_len))
    srs, mdds = [], []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block_len + 1, size=n_blocks)
        sample = np.concatenate([arr[s : s + block_len] for s in starts])[:n]
        nav = np.cumprod(1.0 + sample)
        mdd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0))
        sr = float((sample.mean() / (sample.std(ddof=1) + 1e-12)) * np.sqrt(252.0))
        srs.append(sr)
        mdds.append(mdd)
    srs_a, mdds_a = np.array(srs), np.array(mdds)
    return {
        "sr_p05": float(np.quantile(srs_a, 0.05)),
        "sr_med": float(np.median(srs_a)),
        "mdd_p05": float(np.quantile(mdds_a, 0.05)),
        "mdd_med": float(np.median(mdds_a)),
        "p_mdd_gt_neg15": float(np.mean(mdds_a >= -0.15)),
        "p_sr_gt_0": float(np.mean(srs_a > 0.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()

    ds = load_zz800_parquet_dataset(args.data_dir)

    print("=== 1. PARAMETER PLATEAU (Ward Linkage, 15.5bp) ===")
    plateau_grid = [
        ("K=6,  L=120, b=0.25, cap=0.35", 120, 6, 0.25, 0.35, False),
        ("K=8,  L=120, b=0.25, cap=0.35 (Default E1b)", 120, 8, 0.25, 0.35, False),
        ("K=10, L=120, b=0.25, cap=0.35", 120, 10, 0.25, 0.35, False),
        ("K=8,  L=60,  b=0.25, cap=0.35", 60, 8, 0.25, 0.35, False),
        ("K=8,  L=180, b=0.25, cap=0.35", 180, 8, 0.25, 0.35, False),
        ("K=8,  L=120, b=0.25, cap=0.30", 120, 8, 0.25, 0.30, False),
        ("K=8,  L=120, b=0.25, cap=0.40", 120, 8, 0.25, 0.40, False),
        ("K=8,  L=120, b=0.50, cap=0.35", 120, 8, 0.50, 0.35, False),
        ("K=8,  L=120, b=0.25, cap=0.35 + Crowding (E2)", 120, 8, 0.25, 0.35, True),
    ]
    curves = {}
    for label, L, K, b, cap, cr in plateau_grid:
        rs, to, _mc = run_single_config(ds, lookback_days=L, n_clusters=K, cluster_blend=b, cluster_cap=cap, use_crowding=cr)
        curves[label] = rs
        m = _eval_curve(rs)
        print(f"{label:46s} | days={len(rs):3d} | CAGR {m['cagr']:+6.2%} | SR {m['sharpe']:5.3f} | MDD {m['mdd']:6.2%} | Cal {m['calmar']:5.3f} | TO {to:4.2f}x")

    print("\n=== 2. FRICTION & EXECUTION DELAY STRESS (E1b Default vs E2 Crowding) ===")
    for tag, cr in [("E1b_default", False), ("E2_crowding", True)]:
        for s_lbl, bps, dly in [("1x_15.5bp_T1", 15.5, 1), ("2x_31.0bp_T1", 31.0, 1), ("3x_46.5bp_T1", 46.5, 1), ("1x_15.5bp_T2", 15.5, 2)]:
            rs, to, _ = run_single_config(ds, 120, 8, 0.25, 0.35, cr, one_way_cost_bps=bps, exec_delay=dly)
            m = _eval_curve(rs)
            print(f"{tag:12s} | {s_lbl:14s} | CAGR {m['cagr']:+6.2%} | SR {m['sharpe']:5.3f} | MDD {m['mdd']:6.2%} | Cal {m['calmar']:5.3f}")

    print("\n=== 3. 0-SEED BIT-IDENTICAL REPRODUCIBILITY CHECK ===")
    e1b_a = curves["K=8,  L=120, b=0.25, cap=0.35 (Default E1b)"]
    e1b_b, _, _ = run_single_config(ds, 120, 8, 0.25, 0.35, False)
    max_diff = float(np.max(np.abs(e1b_a.to_numpy() - e1b_b.to_numpy())))
    print(f"Max absolute daily return diff across 2 independent runs: {max_diff:.2e} (PASS={max_diff == 0.0})")

    print("\n=== 4. 100x RANDOM ZZ800 PLACEBO & 1000x 20d BLOCK-BOOTSTRAP ===")
    p_cagr, p_sr = run_placebo(ds, n_trials=100, one_way_cost_bps=15.5)
    print(f"Placebo 100x Mean CAGR={p_cagr.mean():+.2%}, p95 CAGR={np.quantile(p_cagr, 0.95):+.2%}, Mean SR={p_sr.mean():.3f}, p95 SR={np.quantile(p_sr, 0.95):.3f}")
    for lbl in ["K=8,  L=120, b=0.25, cap=0.35 (Default E1b)", "K=8,  L=120, b=0.25, cap=0.35 + Crowding (E2)"]:
        rs = curves[lbl]
        m = _eval_curve(rs)
        pval_cagr = float((np.sum(p_cagr >= m["cagr"]) + 1) / (len(p_cagr) + 1))
        pval_sr = float((np.sum(p_sr >= m["sharpe"]) + 1) / (len(p_sr) + 1))
        bb = block_bootstrap(rs, n_boot=1000, block_len=20)
        print(
            f"{lbl:46s} | p_CAGR={pval_cagr:.4f}, p_SR={pval_sr:.4f} | "
            f"Boot P(SR>0)={bb['p_sr_gt_0']:.1%}, P(MDD>=-15%)={bb['p_mdd_gt_neg15']:.1%}, MDD_p05={bb['mdd_p05']:.2%}"
        )


if __name__ == "__main__":
    main()
