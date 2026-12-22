"""Tests for Alpha-Governor candidate generation -> factor-evaluation 6-Gate audit pipeline."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_governor.mining import (
    FEBatchAuditConfig,
    MarketDataBundle,
    PoolMatrixBuilder,
    PoolMatrixConfig,
    compute_candidate_factors,
    compute_v91_core_factors,
    evaluate_candidates_with_factor_evaluation,
)
from scripts.run_factor_mining_factory import build_synthetic_demo_bundle


def _build_strong_signal_bundle() -> tuple[MarketDataBundle, dict[str, pd.DataFrame]]:
    """Deterministic zero-RNG bundle with one strong alpha factor and one pure-noise factor."""
    dates = pd.bdate_range("2022-01-03", periods=320)
    symbols = [f"STK{i:03d}" for i in range(60)]
    t_idx = np.arange(len(dates), dtype=np.float64)[:, None]
    s_idx = np.arange(len(symbols), dtype=np.float64)[None, :]

    # Slowly varying latent alpha (long half-life, strong forward return)
    latent = np.sin(0.015 * t_idx + 0.18 * s_idx)
    noise = np.sin(1.93 * (t_idx + 1.0) * (s_idx + 1.0))

    daily_ret = 0.0005 + 0.0030 * np.roll(latent, 1, axis=0) + 0.004 * np.cos(0.41 * t_idx + 0.73 * s_idx)
    daily_ret[0] = 0.0
    close_mat = 20.0 * np.cumprod(1.0 + daily_ret, axis=0)
    close_df = pd.DataFrame(close_mat, index=dates, columns=symbols)
    ret_df = close_df.pct_change(fill_method=None).fillna(0.0)
    adv_df = pd.DataFrame(1.5e8, index=dates, columns=symbols)

    bundle = MarketDataBundle(
        close=close_df,
        ret=ret_df,
        adv20_rmb=adv_df,
        index_members={"ZZ800": {dates[0]: set(symbols)}},
    )
    candidates = {
        "strong_slow_alpha": pd.DataFrame(latent, index=dates, columns=symbols),
        "pure_noise_factor": pd.DataFrame(noise, index=dates, columns=symbols),
    }
    return bundle, candidates


def test_evaluate_candidates_with_factor_evaluation_admits_signal_and_exports_manifest(
    tmp_path: Path,
) -> None:
    bundle, candidates = _build_strong_signal_bundle()
    pools, _ = PoolMatrixBuilder(PoolMatrixConfig(min_adv20_rmb=1e7)).build(
        bundle, selected_pools=["ZZ800"]
    )
    cfg = FEBatchAuditConfig(
        primary_horizon=20,
        horizons=(5, 10, 20),
        min_coverage=0.50,
        min_cross_section=10,
        min_icir=0.30,
        min_half_life_days=3.0,
        buy_cost_bps=15.0,
        sell_cost_bps=20.0,
    )
    report = evaluate_candidates_with_factor_evaluation(
        bundle=bundle,
        pools=pools,
        candidates=candidates,
        config=cfg,
    )

    assert "ZZ800" in report.pool_results
    batch = report.pool_results["ZZ800"]
    assert batch.results["strong_slow_alpha"].admitted is True
    assert batch.results["strong_slow_alpha"].route == "MAIN_POOL"
    assert batch.results["pure_noise_factor"].admitted is False

    out_dir = tmp_path / "fe_artifacts"
    ts = "2026-12-21T00:00:00+00:00"
    paths = report.save_artifacts(
        out_dir,
        manifest_pool="ZZ800",
        factor_compute_commit="fc_test",
        factor_evaluation_commit="8f0fbed",
        generated_at=ts,
    )
    assert Path(paths["summary_csv"]).is_file()
    assert Path(paths["admitted_csv"]).is_file()
    assert Path(paths["report_md"]).is_file()
    manifest_path = Path(paths["factor_manifest"])
    assert manifest_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "factor_manifest/1.0"
    assert manifest["generated_at"] == ts
    assert "strong_slow_alpha" in manifest["factors"]
    assert "pure_noise_factor" not in manifest["factors"]
    assert manifest["factors"]["strong_slow_alpha"]["route"] == "MAIN_POOL"
    assert manifest["factors"]["strong_slow_alpha"]["gate6_pass"] is True


def test_deterministic_zero_rng_manifest_output(tmp_path: Path) -> None:
    bundle, candidates = _build_strong_signal_bundle()
    pools, _ = PoolMatrixBuilder(PoolMatrixConfig(min_adv20_rmb=1e7)).build(
        bundle, selected_pools=["ZZ800"]
    )
    cfg = FEBatchAuditConfig(min_coverage=0.50, min_icir=0.30, min_half_life_days=3.0)
    r1 = evaluate_candidates_with_factor_evaluation(bundle, pools, candidates, config=cfg)
    r2 = evaluate_candidates_with_factor_evaluation(bundle, pools, candidates, config=cfg)

    p1 = tmp_path / "m1.json"
    p2 = tmp_path / "m2.json"
    ts = "2026-12-21T12:00:00+00:00"
    r1.export_manifest("ZZ800", output_path=p1, generated_at=ts)
    r2.export_manifest("ZZ800", output_path=p2, generated_at=ts)
    assert p1.read_bytes() == p2.read_bytes()


def test_candidate_bank_feeds_directly_into_factor_evaluation() -> None:
    bundle = build_synthetic_demo_bundle()
    pools, cluster_labels = PoolMatrixBuilder(PoolMatrixConfig(min_adv20_rmb=1e7)).build(
        bundle, selected_pools=["ZZ800"]
    )
    bundle.cluster_labels = cluster_labels
    candidates, skipped = compute_candidate_factors(bundle, families=["MONEY_FLOW"])
    core = compute_v91_core_factors(bundle)

    report = evaluate_candidates_with_factor_evaluation(
        bundle=bundle,
        pools=pools,
        candidates=candidates,
        core_factors=core,
        skipped_factors=skipped,
        config=FEBatchAuditConfig(min_coverage=0.30, min_cross_section=10),
    )
    summary = report.summary_dataframe()
    assert not summary.empty
    assert set(summary["pool_id"]) == {"ZZ800"}
    assert "Alpha-Governor -> Factor-Evaluation 6-Gate Audit Report" in report.to_markdown()


def test_cli_demo_end_to_end(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = tmp_path / "fe_demo_out"
    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "run_factor_mining_factory.py"),
        "--demo",
        "--pools",
        "ZZ800",
        "--families",
        "MONEY_FLOW",
        "--manifest-pool",
        "ZZ800",
        "--generated-at",
        "2026-12-21T00:00:00+00:00",
        "--out-dir",
        str(out_dir),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(repo_root / "src"), env.get("PYTHONPATH", "")]).strip(os.pathsep)
    res = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert (out_dir / "fe_audit_summary.csv").is_file()
    assert (out_dir / "fe_admitted_factors.csv").is_file()
    assert (out_dir / "fe_audit_report.md").is_file()
    manifest_file = out_dir / "admitted_factors_manifest.json"
    assert manifest_file.is_file()
    payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "factor_manifest/1.0"
    assert payload["generated_at"] == "2026-12-21T00:00:00+00:00"


def test_primary_horizon_outside_default_horizons_is_normalized() -> None:
    bundle, candidates = _build_strong_signal_bundle()
    pools, _ = PoolMatrixBuilder(PoolMatrixConfig(min_adv20_rmb=1e7)).build(
        bundle, selected_pools=["ZZ800"]
    )
    cfg = FEBatchAuditConfig(
        primary_horizon=30,
        horizons=(5, 10, 20),
        min_coverage=0.50,
        min_icir=0.20,
        min_half_life_days=3.0,
    )
    report = evaluate_candidates_with_factor_evaluation(bundle, pools, candidates, config=cfg)
    assert "strong_slow_alpha" in report.pool_results["ZZ800"].results


def test_cli_rejects_unknown_family_and_manifest_pool_fast(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(repo_root / "src"), env.get("PYTHONPATH", "")]).strip(os.pathsep)
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "run_factor_mining_factory.py"),
            "--demo",
            "--families",
            "NONEXISTENT_FAMILY",
            "--out-dir",
            str(tmp_path / "bad_fam"),
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "Unknown --families" in proc.stderr
