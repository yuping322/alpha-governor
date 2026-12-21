"""Unit and CLI tests for the four-layer factor_manifest/1.0 bridge."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from alpha_governor.evaluation.v10_admission import V10AdmissionVerdict
from alpha_governor.mining.factory import FactorPoolScore, MiningConfig, MiningReport
from alpha_governor.reporting import (
    TRACK_TO_ROUTE,
    export_v10_factor_manifest,
    map_v10_track_to_route,
    mining_report_to_batch_admission,
    verdicts_to_batch_admission,
)


def _make_verdict(
    factor_id: str,
    *,
    pool_id: str = "ZZ800",
    track: str = "LONG_ALPHA",
    direction: int = 1,
    half_life_days: float = 24.4,
    nw_tstat: float = 2.8,
    mean_ic: float = 0.035,
    checks: dict[str, bool] | None = None,
) -> V10AdmissionVerdict:
    if checks is None:
        if track in ("LONG_ALPHA", "DUAL_TRACK"):
            checks = {
                "long_net30_stress": True,
                "top_q_adv_capacity": True,
                "delay1_retention": True,
                "live_top30_monotonic": True,
                "industry_crowding": True,
            }
        elif track == "RIGHT_TAIL_PIT_ALPHA":
            checks = {
                "rt_net30": True,
                "rt_adv_capacity": True,
            }
        elif track == "AVOIDANCE_GATE":
            checks = {
                "avoid_net15": True,
                "delay1_retention": True,
            }
        elif track == "BINARY_EVENT_GATE":
            checks = {
                "event_avoid_gain": True,
                "coverage": True,
                "placebo_cs": True,
            }
        else:
            checks = {"coverage": False}
    return V10AdmissionVerdict(
        factor_id=factor_id,
        pool_id=pool_id,
        track=track,  # type: ignore[arg-type]
        direction=direction,
        zero_share=0.05 if track != "BINARY_EVENT_GATE" else 0.72,
        coverage_ratio=0.92,
        mean_ic=mean_ic,
        icir=0.55,
        nw_tstat=nw_tstat,
        h1_h2_same_sign=True,
        loyo_pos_ratio=0.85,
        half_life_days=half_life_days,
        top_q5_net15=0.045,
        top_q5_net30=0.032,
        q5_minus_q4=0.012,
        avoid_net15=0.021,
        ann_to=2.4,
        top_q_adv_ratio=0.95,
        period_win_rate=0.65,
        worst_period_excess=-0.02,
        max_ind_wt_q5=0.14,
        delay1_ic_retention=0.93,
        phase_min_net15=0.018,
        phase_spread_net15=0.012,
        live_top30_net15=0.025,
        max_abs_corr_core=0.22,
        abs_corr_size=0.11,
        p_shift=0.01,
        p_cs=0.01,
        requires_staggered_tranches=False,
        checks=checks,
        reject_reasons=[] if track != "REJECTED" else ["coverage"],
    )


def _make_score(
    factor_id: str,
    *,
    pool_id: str = "ZZ800",
    direction: int = 1,
    passed_individual: bool = True,
    selected_after_dedup: bool = True,
    half_life_days: float = 18.2,
) -> FactorPoolScore:
    return FactorPoolScore(
        factor_id=factor_id,
        family="FLOW",
        pool_id=pool_id,
        pool_type="INDEX",
        direction=direction,
        n_periods=40,
        avg_cross_section=500.0,
        mean_ic=0.031,
        icir=0.48,
        nw_tstat=2.6,
        h1_ic=0.030,
        h2_ic=0.032,
        h1_h2_same_sign=True,
        loyo_pos_years=7,
        loyo_total_years=8,
        loyo_pos_ratio=0.875,
        half_life_days=half_life_days,
        top_q_net_excess_cagr=0.05,
        top_q_ann_turnover=2.1,
        max_abs_corr_core=0.19,
        most_corr_core_factor="low_vol_20",
        placebo_p_value=0.02,
        passed_individual=passed_individual,
        selected_after_dedup=selected_after_dedup,
        breakthrough_tier="CORE",
        reject_reasons=(),
    )


def test_track_to_route_mapping_and_unknown_track_rejected() -> None:
    assert map_v10_track_to_route("LONG_ALPHA") == "MAIN_POOL"
    assert map_v10_track_to_route("DUAL_TRACK") == "MAIN_POOL"
    assert map_v10_track_to_route("RIGHT_TAIL_PIT_ALPHA") == "MAIN_POOL"
    assert map_v10_track_to_route("AVOIDANCE_GATE") == "GATE_ONLY"
    assert map_v10_track_to_route("BINARY_EVENT_GATE") == "GATE_ONLY"
    assert map_v10_track_to_route("REJECTED") == "REJECT"
    assert set(TRACK_TO_ROUTE.values()) == {"MAIN_POOL", "GATE_ONLY", "REJECT"}

    with pytest.raises(ValueError, match="Unsupported v10 track"):
        map_v10_track_to_route("MYSTERY_TRACK")


def test_verdicts_roundtrip_to_factor_manifest_v1(tmp_path: Path) -> None:
    verdicts = [
        _make_verdict("parkinson_ov60", track="LONG_ALPHA", direction=1, half_life_days=21.6),
        _make_verdict("mf_lg_vs_sm_20d", track="DUAL_TRACK", direction=-1, half_life_days=14.2),
        _make_verdict("pit_right_tail_roe", track="RIGHT_TAIL_PIT_ALPHA", direction=1, half_life_days=40.0),
        _make_verdict("crowding_avoid_20d", track="AVOIDANCE_GATE", direction=-1, half_life_days=10.4),
        _make_verdict("pledge_event_gate", track="BINARY_EVENT_GATE", direction=-1, half_life_days=30.0),
        _make_verdict("weak_noise_factor", track="REJECTED", direction=1, half_life_days=5.0),
    ]
    out_file = tmp_path / "admitted_factors_manifest.json"
    manifest = export_v10_factor_manifest(
        verdicts,
        output_path=out_file,
        factor_compute_commit="fc_abc123",
        factor_evaluation_commit="fe_8f0fbed",
        generated_at="2026-12-21T00:00:00+00:00",
    )

    assert out_file.is_file()
    disk_manifest = json.loads(out_file.read_text(encoding="utf-8"))
    assert disk_manifest == manifest
    assert manifest["schema_version"] == "factor_manifest/1.0"
    assert manifest["factor_compute_commit"] == "fc_abc123"
    assert manifest["factor_evaluation_commit"] == "fe_8f0fbed"
    assert manifest["generated_at"] == "2026-12-21T00:00:00+00:00"

    factors = manifest["factors"]
    assert "weak_noise_factor" not in factors
    assert factors["parkinson_ov60"] == {
        "route": "MAIN_POOL",
        "direction": 1,
        "best_horizon": 22,
        "gate6_pass": True,
    }
    assert factors["mf_lg_vs_sm_20d"] == {
        "route": "MAIN_POOL",
        "direction": -1,
        "best_horizon": 14,
        "gate6_pass": True,
    }
    assert factors["pit_right_tail_roe"]["route"] == "MAIN_POOL"
    assert factors["pit_right_tail_roe"]["gate6_pass"] is True
    assert factors["crowding_avoid_20d"]["route"] == "GATE_ONLY"
    assert factors["crowding_avoid_20d"]["gate6_pass"] is True
    assert factors["pledge_event_gate"]["route"] == "GATE_ONLY"
    assert factors["pledge_event_gate"]["gate6_pass"] is True


def test_failed_v10_tradability_sets_gate6_pass_false() -> None:
    v_bad = _make_verdict(
        "illiquid_alpha",
        track="LONG_ALPHA",
        checks={
            "long_net30_stress": True,
            "top_q_adv_capacity": False,
            "delay1_retention": True,
            "live_top30_monotonic": True,
            "industry_crowding": True,
        },
    )
    manifest = export_v10_factor_manifest([v_bad], generated_at="2026-12-21T00:00:00+00:00")
    assert manifest["factors"]["illiquid_alpha"]["route"] == "MAIN_POOL"
    assert manifest["factors"]["illiquid_alpha"]["gate6_pass"] is False


def test_mining_report_is_strictly_fail_closed_for_gate6() -> None:
    report = MiningReport(
        config=MiningConfig(),
        scores=[
            _make_score("winner_a", passed_individual=True, selected_after_dedup=True, half_life_days=19.7),
            _make_score("deduped_b", passed_individual=True, selected_after_dedup=False),
            _make_score("failed_c", passed_individual=False, selected_after_dedup=False),
        ],
        skipped_factors={},
        n_dates=200,
        n_symbols=100,
        start_date="2024-01-01",
        end_date="2024-12-31",
    )
    batch = mining_report_to_batch_admission(report)
    assert batch.main_pool == ("winner_a",)
    assert set(batch.rejected) == {"deduped_b", "failed_c"}

    manifest = export_v10_factor_manifest(report, generated_at="2026-12-21T00:00:00+00:00")
    assert list(manifest["factors"].keys()) == ["winner_a"]
    assert manifest["factors"]["winner_a"]["route"] == "MAIN_POOL"
    assert manifest["factors"]["winner_a"]["best_horizon"] == 20
    assert manifest["factors"]["winner_a"]["gate6_pass"] is False


def test_cross_pool_direction_conflict_fails_closed() -> None:
    v1 = _make_verdict("conflicting_factor", pool_id="HS300", track="LONG_ALPHA", direction=1)
    v2 = _make_verdict("conflicting_factor", pool_id="ZZ1000", track="LONG_ALPHA", direction=-1)

    with pytest.raises(ValueError, match="Cross-pool direction conflict"):
        verdicts_to_batch_admission([v1, v2], strict_direction_consensus=True)

    # Filtering to a single pool resolves cleanly
    batch_hs300 = verdicts_to_batch_admission([v1, v2], pool_id="HS300")
    assert batch_hs300.results["conflicting_factor"].effective_direction == 1

    # Explicitly relaxing consensus selects deterministically
    batch_relaxed = verdicts_to_batch_admission([v1, v2], strict_direction_consensus=False)
    assert "conflicting_factor" in batch_relaxed.results


def test_manifest_export_is_byte_identical_deterministic(tmp_path: Path) -> None:
    verdicts = [
        _make_verdict("f_beta", pool_id="ZZ800", track="AVOIDANCE_GATE", direction=-1),
        _make_verdict("f_alpha", pool_id="ZZ800", track="LONG_ALPHA", direction=1),
    ]
    p1 = tmp_path / "m1.json"
    p2 = tmp_path / "m2.json"
    ts = "2026-12-21T12:00:00+00:00"
    export_v10_factor_manifest(verdicts, output_path=p1, generated_at=ts)
    export_v10_factor_manifest(list(reversed(verdicts)), output_path=p2, generated_at=ts)
    assert p1.read_bytes() == p2.read_bytes()


def test_cli_demo_export_manifest_smoke(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = tmp_path / "mining_out"
    manifest_path = tmp_path / "demo_manifest.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "run_factor_mining_factory.py"),
            "--demo",
            "--pools",
            "ZZ800",
            "--families",
            "FLOW",
            "--out-dir",
            str(out_dir),
            "--export-manifest",
            str(manifest_path),
            "--generated-at",
            "2026-12-21T00:00:00+00:00",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert manifest_path.is_file()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "factor_manifest/1.0"
    assert payload["generated_at"] == "2026-12-21T00:00:00+00:00"
    # Coarse MiningReport export must remain fail-closed (gate6_pass=False)
    for entry in payload["factors"].values():
        assert entry["gate6_pass"] is False
