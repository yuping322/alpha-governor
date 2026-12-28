"""Red-team audit regression tests for Alpha-Governor v11.2.0 (bug-only freeze)."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

import alpha_governor as ag
from alpha_governor.contracts import (
    compute_manifest_sha256,
    load_factor_metas_from_manifest,
)
from alpha_governor.governance.conditional_regime import (
    ConditionalRegimeConfig,
    evaluate_conditional_regime,
)
from alpha_governor.governance.weights import (
    cluster_capped_weights,
    compute_correlation_penalty,
    compute_shrunk_ir,
    project_capped_weights,
    shrunk_ir_weights,
)


def _full_signed_manifest() -> dict:
    payload = {
        "schema_version": "factor_manifest/1.1",
        "factor_compute_commit": "abc1234",
        "factor_evaluation_commit": "def5678",
        "generated_at": "2026-12-26T00:00:00Z",
        "factors": {
            "f_full": {
                "route": "CONDITIONAL_REGIME",
                "direction": -1,
                "best_horizon": 20,
                "gate6_pass": True,
                "family": "momentum",
                "neutralize_mode": "ward_cluster",
                "half_life_days": 15.0,
                "base_weight": 0.42,
                "allowed_pools": ["pool_a", "pool_b"],
                "regime_affinity": 1,
                "target_regimes": ["risk_on"],
                "conditional_icir_by_regime": {"risk_on": 1.25},
                "off_regime_floor_ic": -0.012,
                "valid_regime": "RISK_ON",
                "eval_window_days": 252,
            }
        },
    }
    payload["manifest_sha256"] = compute_manifest_sha256(payload)
    return payload


def test_manifest_lossless_full_field_parsing_and_type_guards() -> None:
    """Minefield 1: all manifest FactorMeta fields parse losslessly and reject malformed types."""
    m = _full_signed_manifest()
    metas = load_factor_metas_from_manifest(m, verify_sha256=True, require_sha256=True)
    assert len(metas) == 1
    f = metas[0]
    assert f.factor_id == "f_full"
    assert f.family == "momentum"
    assert f.neutralize_mode == "ward_cluster"
    assert f.half_life_days == 15.0
    assert f.base_weight == pytest.approx(0.42)
    assert f.allowed_pools == frozenset({"pool_a", "pool_b"})
    assert f.regime_affinity == 1
    assert f.route == "CONDITIONAL_REGIME"
    assert f.direction == -1
    assert f.gate6_pass is True
    assert f.target_regimes == frozenset({"RISK_ON"})
    assert f.conditional_icir_by_regime == {"RISK_ON": 1.25}
    assert f.off_regime_floor_ic == pytest.approx(-0.012)
    assert f.valid_regime == "RISK_ON"
    assert f.eval_window_days == 252

    # Explicit pool_id argument still overrides entry allowed_pools
    metas_pool = load_factor_metas_from_manifest(m, pool_id="ZZ800", verify_sha256=True)
    assert metas_pool[0].allowed_pools == frozenset({"ZZ800"})

    # Reject non-str valid_regime, falsy non-collection target_regimes, and non-str elements
    bad_vr = copy.deepcopy(m)
    bad_vr["factors"]["f_full"]["valid_regime"] = 123
    bad_vr["manifest_sha256"] = compute_manifest_sha256(bad_vr)
    with pytest.raises(TypeError, match="valid_regime"):
        load_factor_metas_from_manifest(bad_vr)

    bad_tr_bool = copy.deepcopy(m)
    bad_tr_bool["factors"]["f_full"]["target_regimes"] = False
    bad_tr_bool["manifest_sha256"] = compute_manifest_sha256(bad_tr_bool)
    with pytest.raises(TypeError, match="target_regimes"):
        load_factor_metas_from_manifest(bad_tr_bool)

    bad_tr_none = copy.deepcopy(m)
    bad_tr_none["factors"]["f_full"]["target_regimes"] = [None]
    bad_tr_none["manifest_sha256"] = compute_manifest_sha256(bad_tr_none)
    with pytest.raises(TypeError, match="target_regimes"):
        load_factor_metas_from_manifest(bad_tr_none)

    bad_pools = copy.deepcopy(m)
    bad_pools["factors"]["f_full"]["allowed_pools"] = "pool_a"
    bad_pools["manifest_sha256"] = compute_manifest_sha256(bad_pools)
    with pytest.raises(TypeError, match="allowed_pools"):
        load_factor_metas_from_manifest(bad_pools)

    bad_bw = copy.deepcopy(m)
    bad_bw["factors"]["f_full"]["base_weight"] = -0.1
    bad_bw["manifest_sha256"] = compute_manifest_sha256(bad_bw)
    with pytest.raises(ValueError, match="base_weight"):
        load_factor_metas_from_manifest(bad_bw)


def test_manifest_sha256_fail_closed_contradictory_flags_and_dict_nan() -> None:
    """Minefield 2: require_sha256=True cannot be bypassed by verify_sha256=False, and dict NaN/Inf is rejected."""
    unsigned = _full_signed_manifest()
    del unsigned["manifest_sha256"]

    with pytest.raises(ValueError, match="require_sha256=True cannot be combined"):
        load_factor_metas_from_manifest(unsigned, verify_sha256=False, require_sha256=True)

    nan_dict = copy.deepcopy(unsigned)
    nan_dict["extra_metric"] = float("nan")
    with pytest.raises(ValueError, match="Non-finite float"):
        load_factor_metas_from_manifest(nan_dict, verify_sha256=True, require_sha256=False)

    inf_dict = copy.deepcopy(unsigned)
    inf_dict["factors"]["f_full"]["extra_list"] = [1.0, float("inf")]
    with pytest.raises(ValueError, match="Non-finite float"):
        load_factor_metas_from_manifest(inf_dict, verify_sha256=False, require_sha256=False)


def test_conditional_regime_determinism_edge_cases_and_target_type_guard() -> None:
    """Minefield 3: bit-level determinism, missing trading days, short/constant/NaN series, target type guard."""
    dates = pd.bdate_range("2020-01-02", periods=120)
    rng = np.random.default_rng(77)
    ic = pd.Series(rng.normal(0.01, 0.04, size=120), index=dates)
    reg = pd.Series(["RISK_ON" if (i // 15) % 2 == 0 else "RISK_OFF" for i in range(120)], index=dates)
    # Introduce missing trading days in ic_series
    ic_missing = ic.drop(dates[30:45])

    cfg = ConditionalRegimeConfig(permutation_trials=200, random_seed=4242)
    r1 = evaluate_conditional_regime("f_det", ic_missing, reg, ["RISK_ON"], config=cfg)
    r2 = evaluate_conditional_regime("f_det", ic_missing, reg, ["RISK_ON"], config=cfg)
    assert r1.to_dict() == r2.to_dict()

    # Edge cases: empty, 1-row, short, constant, all-NaN, nullable Float64 must not crash
    edge_cases = [
        (pd.Series([], dtype=float), pd.Series([], dtype=object)),
        (pd.Series([0.05], index=dates[:1]), pd.Series(["RISK_ON"], index=dates[:1])),
        (pd.Series(np.full(60, 0.05), index=dates[:60]), reg.iloc[:60]),
        (pd.Series(np.full(60, np.nan), index=dates[:60]), reg.iloc[:60]),
        (pd.Series([0.05, pd.NA] * 30, dtype="Float64", index=dates[:60]), reg.iloc[:60]),
    ]
    for idx_case, (ic_s, reg_s) in enumerate(edge_cases):
        res = evaluate_conditional_regime(
            f"f_edge_{idx_case}",
            ic_s,
            reg_s,
            ["RISK_ON"],
            config=ConditionalRegimeConfig(permutation_trials=20, random_seed=7),
        )
        assert res.admitted is False
        assert res.route == "REJECT"

    # Non-str element in target_regimes must raise TypeError instead of becoming "NONE"
    with pytest.raises(TypeError, match="target_regimes entries must be str"):
        evaluate_conditional_regime("f_bad_target", ic, reg, [None, "RISK_ON"])  # type: ignore[list-item]


def test_weights_numerical_robustness_and_warning_paths() -> None:
    """Minefields 4 & 5: single-factor, all-neg/zero IR, collinear, overflow, infeasible caps, and warnings."""
    dates = pd.date_range("2020-01-31", periods=24, freq="ME")

    # Single factor
    w1 = shrunk_ir_weights(
        pd.DataFrame({"f1": np.linspace(0.01, 0.10, 24)}, index=dates),
        max_weight=1.0,
        min_weight=0.0,
    )
    assert np.allclose(w1.to_numpy(), 1.0)

    # All-negative / all-zero IR emits warning and remains finite & valid simplex
    with pytest.warns(UserWarning, match="all shrunk IRs are <= 0"):
        w_neg = shrunk_ir_weights(
            pd.DataFrame({"f1": -0.05 * np.ones(24), "f2": np.zeros(24)}, index=dates),
            max_weight=0.60,
            min_weight=0.10,
        )
    assert np.isfinite(w_neg.to_numpy()).all()
    assert np.allclose(w_neg.sum(axis=1).to_numpy(), 1.0)

    # Extreme finite magnitude (1e200) must not overflow or emit RuntimeWarning
    ic_huge = pd.DataFrame(
        {
            "f1": np.full(24, 1e200),
            "f2": np.arange(1, 25, dtype=float) * 1e199,
            "f3": np.ones(24) * 0.05,
        },
        index=dates,
    )
    w_huge = shrunk_ir_weights(ic_huge, max_weight=0.50, min_weight=0.05)
    assert np.isfinite(w_huge.to_numpy()).all()
    assert np.allclose(w_huge.sum(axis=1).to_numpy(), 1.0)

    ir_huge = compute_shrunk_ir(ic_huge.to_numpy(dtype=np.float64).T)
    assert np.isfinite(ir_huge).all()

    # Infinite values in shrunk_ir_weights rejected fail-closed
    ic_inf = pd.DataFrame({"f1": [0.05] * 23 + [np.inf], "f2": [0.02] * 24}, index=dates)
    with pytest.raises(ValueError, match="infinite"):
        shrunk_ir_weights(ic_inf, max_weight=0.60, min_weight=0.10)

    # Collinear singular correlation matrix produces finite bounded penalties
    corr_sing = pd.DataFrame(1.0, index=["a", "b", "c"], columns=["a", "b", "c"])
    pen = compute_correlation_penalty(corr_sing)
    assert np.isfinite(pen.to_numpy()).all()
    assert (pen >= 0.25 - 1e-12).all() and (pen <= 1.0 + 1e-12).all()

    # All-negative IR in project_capped_weights MUST warn AND still enforce family_cap
    raw_ir_neg = pd.Series({f"m{i}": -0.1 for i in range(7)} | {"v1": -0.1, "q1": -0.1, "s1": -0.1})
    fam_unbal = {f"m{i}": "mom" for i in range(7)} | {"v1": "val", "q1": "qual", "s1": "size"}
    with pytest.warns(UserWarning, match="no positive shrunk IR"):
        w_neg_proj = project_capped_weights(raw_ir_neg, fam_unbal, factor_cap=0.35, family_cap=0.35)
    mom_w = sum(float(w_neg_proj[f"m{i}"]) for i in range(7))
    assert mom_w <= 0.35 + 1e-9
    assert float(w_neg_proj.sum()) == pytest.approx(1.0, abs=1e-9)

    # Infeasible family_cap in project_capped_weights warns and relaxes symmetrically (not 0.70/0.30 ping-pong)
    raw_ir = pd.Series({"a": 0.5, "b": 0.4, "c": 0.3, "d": 0.2})
    fam_2 = {"a": "fam1", "b": "fam1", "c": "fam2", "d": "fam2"}
    with pytest.warns(UserWarning, match="infeasible caps"):
        w_inf = project_capped_weights(raw_ir, fam_2, factor_cap=0.35, family_cap=0.30)
    assert float(w_inf["a"] + w_inf["b"]) == pytest.approx(0.5, abs=1e-6)
    assert float(w_inf["c"] + w_inf["d"]) == pytest.approx(0.5, abs=1e-6)

    # cluster_capped_weights warns on all-zero weights and raises ValueError on infeasible cap
    with pytest.warns(UserWarning, match="total input weight <= 1e-12"):
        res_zero = cluster_capped_weights({"a": 0.0, "b": 0.0}, {"a": "c1", "b": "c2"}, max_cluster_weight=0.6)
    assert res_zero.factor_weights == {"a": pytest.approx(0.5), "b": pytest.approx(0.5)}
    with pytest.raises(ValueError, match="Infeasible cap"):
        cluster_capped_weights({"a": 0.5, "b": 0.5}, {"a": "c1", "b": "c2"}, max_cluster_weight=0.4)


def test_governor_fallback_paths_warn_and_exports_clean() -> None:
    """Minefields 5 & 6: governor empty/warmup fallbacks emit warnings; 43 public exports clean."""
    metas = [ag.FactorMeta("f1", "mom", base_weight=1.0)]
    gov = ag.UnifiedAlphaGovernor(metas)

    with pytest.warns(UserWarning, match="no eligible live factors"):
        empty_w = gov.compute_static_prior_weights(["unknown_factor"])
    assert empty_w.empty

    df_ex = pd.DataFrame({"f1": [0.02] * 3})
    with pytest.warns(UserWarning, match="no live factors"):
        wl0, wv0, _ = gov.compute_causal_weights(
            t=30, signal_days=[0, 1, 2], long_ex_df=df_ex, veto_ex_df=df_ex, active_ids=[]
        )
    assert float(wl0.sum()) == 0.0 and float(wv0.sum()) == 0.0

    with pytest.warns(UserWarning, match="fewer than 6 causal observations"):
        wl_w, wv_w, _ = gov.compute_causal_weights(
            t=30, signal_days=[0, 1, 2], long_ex_df=df_ex, veto_ex_df=df_ex
        )
    assert float(wl_w["f1"]) == pytest.approx(1.0) and float(wv_w["f1"]) == pytest.approx(1.0)

    # Minefield 6: exact 43 public exports, unique, all resolvable
    assert len(ag.__all__) == 43
    assert len(set(ag.__all__)) == 43
    for name in ag.__all__:
        assert hasattr(ag, name), f"Export {name!r} missing from alpha_governor"
