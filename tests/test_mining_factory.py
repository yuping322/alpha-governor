"""Tests for Alpha-Governor v9.2 Fixed-Methodology Batch Factor Mining Factory."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_governor.mining import (
    CANDIDATE_SPECS,
    FactorMiningFactory,
    MarketDataBundle,
    MiningConfig,
    PoolMatrixBuilder,
    PoolMatrixConfig,
    compute_candidate_factors,
    compute_v91_core_factors,
)


def _make_deterministic_bundle(n_days: int = 440, n_stocks: int = 70) -> MarketDataBundle:
    dates = pd.bdate_range("2022-01-04", periods=n_days)
    symbols = [f"A{i:04d}.SZ" for i in range(n_stocks)]
    t = np.arange(n_days, dtype=np.float64)[:, None]
    s = np.arange(n_stocks, dtype=np.float64)[None, :]

    roe_sig = np.sin(0.019 * t + 0.41 * s)
    elg_sig = np.cos(0.021 * t + 0.67 * s)
    roe_lag = np.vstack([np.zeros((1, n_stocks)), roe_sig[:-1]])
    elg_lag = np.vstack([np.zeros((1, n_stocks)), elg_sig[:-1]])

    # Low-vol half (s < 35) vs high-vol half (s >= 35); elg_sig predicts ONLY high-vol half
    mkt = 0.003 * np.sin(0.06 * t)
    grp = np.where(s < n_stocks // 2, 0.004 * np.cos(0.08 * t), 0.013 * np.sin(0.09 * t))
    noise = 0.007 * np.sin(0.37 * t + 1.13 * s) * np.cos(0.11 * t - 0.59 * s)
    ret = mkt + grp + noise + 0.0016 * roe_lag + np.where(s >= n_stocks // 2, 0.0025 * elg_lag, 0.0)

    close = 15.0 * np.cumprod(1.0 + np.clip(ret, -0.09, 0.09), axis=0)
    open_p = close / (1.0 + 0.35 * ret)
    high_p = np.maximum(open_p, close) * 1.015
    low_p = np.minimum(open_p, close) * 0.985
    amt = 6e7 * (1.0 + 0.3 * np.sin(0.05 * t + 0.2 * s))
    to = 0.02 + 0.01 * (s >= n_stocks // 2) + 0.004 * np.abs(np.cos(0.13 * t + 0.4 * s))
    mv = np.where(s < n_stocks // 2, 4e10, 1e10) * np.ones_like(close)

    close_df = pd.DataFrame(close, index=dates, columns=symbols)
    ret_df = close_df.pct_change(fill_method=None).fillna(0.0)
    amt_df = pd.DataFrame(amt, index=dates, columns=symbols)
    adv20 = amt_df.rolling(20, min_periods=1).mean()

    buy_elg = pd.DataFrame(amt * (0.25 + 0.09 * elg_sig), index=dates, columns=symbols)
    sell_elg = pd.DataFrame(amt * (0.25 - 0.09 * elg_sig), index=dates, columns=symbols)

    return MarketDataBundle(
        close=close_df,
        ret=ret_df,
        adv20_rmb=adv20,
        open=pd.DataFrame(open_p, index=dates, columns=symbols),
        high=pd.DataFrame(high_p, index=dates, columns=symbols),
        low=pd.DataFrame(low_p, index=dates, columns=symbols),
        amount=amt_df,
        turnover=pd.DataFrame(to, index=dates, columns=symbols),
        pe_ttm=pd.DataFrame(16.0 + 4.0 * np.cos(0.03 * t + 0.3 * s), index=dates, columns=symbols),
        pb_ratio=pd.DataFrame(2.2 + 0.5 * np.sin(0.02 * t + 0.5 * s), index=dates, columns=symbols),
        dv_ttm=pd.DataFrame(0.025 + 0.005 * np.sin(0.01 * t + 0.2 * s), index=dates, columns=symbols),
        total_mv=pd.DataFrame(mv, index=dates, columns=symbols),
        net_mf_amount=buy_elg - sell_elg,
        buy_elg_amount=buy_elg,
        sell_elg_amount=sell_elg,
        roe_pit=pd.DataFrame(0.10 + 0.05 * roe_sig, index=dates, columns=symbols),
        index_members={
            "HS300": {dates[0]: set(symbols[:35])},
            "ZZ1000": {dates[0]: set(symbols[35:])},
        },
    )


def test_candidate_bank_coverage_and_graceful_skips() -> None:
    assert len(CANDIDATE_SPECS) == 30
    bundle = _make_deterministic_bundle(n_days=160, n_stocks=40)
    cands, skipped = compute_candidate_factors(bundle)
    # Daily OHLCV + turnover + elg moneyflow + roe_pit should compute; margin/events should skip cleanly
    assert "overnight_minus_intraday_20d" in cands
    assert "mf_elg_net_ratio_20d" in cands
    assert "pit_roe_quality" in cands
    assert "margin_net_buy_20d" in skipped
    assert "event_forecast_pead" in skipped


def test_strict_pit_causality_no_future_leakage() -> None:
    b1 = _make_deterministic_bundle(n_days=220, n_stocks=40)
    b2 = _make_deterministic_bundle(n_days=220, n_stocks=40)

    cut = 160
    # Mutate all data strictly AFTER cut
    b2.close.iloc[cut + 1 :] *= 3.5
    b2.ret = b2.close.pct_change(fill_method=None).fillna(0.0)
    assert b2.open is not None and b2.high is not None and b2.low is not None
    b2.open.iloc[cut + 1 :] *= 3.5
    b2.high.iloc[cut + 1 :] *= 3.5
    b2.low.iloc[cut + 1 :] *= 3.5

    pm = PoolMatrixBuilder(PoolMatrixConfig(cluster_rebalance_step=20))
    pools1, cl1 = pm.build(b1)
    pools2, cl2 = pm.build(b2)
    b1.cluster_labels = cl1
    b2.cluster_labels = cl2

    for pid in pools1:
        pd.testing.assert_frame_equal(pools1[pid].mask.iloc[: cut + 1], pools2[pid].mask.iloc[: cut + 1])

    c1, _ = compute_candidate_factors(b1)
    c2, _ = compute_candidate_factors(b2)
    for fid in c1:
        pd.testing.assert_frame_equal(c1[fid].iloc[: cut + 1], c2[fid].iloc[: cut + 1])


def test_factory_detects_broad_breakthrough_and_pool_specialist_deterministically() -> None:
    bundle = _make_deterministic_bundle(n_days=440, n_stocks=70)
    pools, cl = PoolMatrixBuilder(PoolMatrixConfig(cluster_rebalance_step=20)).build(bundle)
    bundle.cluster_labels = cl

    cands, skipped = compute_candidate_factors(bundle, factor_ids=["pit_roe_quality", "mf_elg_net_ratio_20d", "tail_skew_60d"])
    # Add an exact duplicate (lexicographically after pit_roe_quality) to verify greedy pairwise deduplication
    cands["pit_roe_zz_dup"] = cands["pit_roe_quality"] * 1.0

    core = compute_v91_core_factors(bundle)
    cfg = MiningConfig(
        horizon_days=20,
        warmup_days=40,
        min_cross_section=20,
        min_rebalance_periods=10,
        min_abs_ic=0.02,
        min_icir=0.25,
        min_nw_tstat=1.65,
        min_half_life_days=3.0,
        max_corr_with_core=0.65,
        max_pairwise_corr=0.70,
        max_placebo_p=0.10,
        min_loyo_positive_ratio=0.50,
    )
    factory = FactorMiningFactory(cfg)
    rep1 = factory.run(bundle, pools, candidates=cands, core_factors=core, skipped_factors=skipped)
    rep2 = factory.run(bundle, pools, candidates=cands, core_factors=core, skipped_factors=skipped)

    # Zero-RNG bit-for-bit reproducibility
    pd.testing.assert_frame_equal(rep1.to_dataframe(), rep2.to_dataframe())

    df = rep1.to_dataframe()
    # pit_roe_quality should pass broadly on FullA_Liquid
    roe_full = df[(df["pool_id"] == "FullA_Liquid") & (df["factor_id"] == "pit_roe_quality")].iloc[0]
    assert bool(roe_full["selected_after_dedup"]) is True
    assert roe_full["breakthrough_tier"] == "TIER1_BREAKTHROUGH"

    # Duplicate should be pruned as TIER2_REDUNDANT in FullA_Liquid
    dup_full = df[(df["pool_id"] == "FullA_Liquid") & (df["factor_id"] == "pit_roe_zz_dup")].iloc[0]
    assert bool(dup_full["selected_after_dedup"]) is False
    assert dup_full["breakthrough_tier"] == "TIER2_REDUNDANT"

    # mf_elg_net_ratio_20d should shine in ZZ1000 (high-vol specialist)
    elg_zz1000 = df[(df["pool_id"] == "ZZ1000") & (df["factor_id"] == "mf_elg_net_ratio_20d")].iloc[0]
    assert elg_zz1000["mean_ic"] > 0.15


def test_cli_demo_end_to_end(tmp_path: os.PathLike[str]) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = os.path.join(os.fspath(tmp_path), "mining_out")
    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "run_factor_mining_factory.py"),
        "--demo",
        "--out-dir",
        out_dir,
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src")
    res = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True, check=True)
    assert "Alpha-Governor v9.2 Batch Factor Mining Report" in res.stdout
    for fname in ("factor_pool_matrix.csv", "breakthrough_winners.csv", "mining_summary.json", "mining_report.md"):
        assert os.path.isfile(os.path.join(out_dir, fname))
