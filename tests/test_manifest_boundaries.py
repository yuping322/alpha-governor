"""Identical input cases for independent manifest producer and consumer checks."""

import pytest

from alpha_governor.contracts import (
    compute_manifest_sha256,
    load_factor_metas_from_manifest,
)


def manifest():
    return {
        "schema_version": "factor_manifest/1.1",
        "factor_compute_commit": "abcde12",
        "factor_evaluation_commit": "bcdef12",
        "generated_at": "2026-12-27T00:00:00Z",
        "factors": {
            "f": {
                "route": "MAIN_POOL",
                "direction": 1,
                "best_horizon": 5,
                "gate6_pass": True,
            },
        },
    }


def reject(raw):
    raw["manifest_sha256"] = compute_manifest_sha256(raw)
    with pytest.raises((TypeError, ValueError)):
        load_factor_metas_from_manifest(raw)


@pytest.mark.parametrize("field", ["route", "direction", "best_horizon", "gate6_pass"])
def test_missing_required_fields(field):
    raw = manifest()
    del raw["factors"]["f"][field]
    reject(raw)


@pytest.mark.parametrize("targets", [None, [], "BULL", [" "], ["BULL", None]])
def test_conditional_needs_explicit_targets(targets):
    raw = manifest()
    entry = raw["factors"]["f"]
    entry["route"] = "CONDITIONAL_REGIME"
    if targets is not None:
        entry["target_regimes"] = targets
    reject(raw)


def test_valid_conditional_keeps_targets():
    raw = manifest()
    raw["factors"]["f"].update(route="CONDITIONAL_REGIME", target_regimes=["BULL"])
    raw["manifest_sha256"] = compute_manifest_sha256(raw)
    assert load_factor_metas_from_manifest(raw)[0].target_regimes == {"BULL"}


def test_require_digest_and_explicit_legacy_mode():
    raw = manifest()
    with pytest.raises(ValueError, match="manifest_sha256"):
        load_factor_metas_from_manifest(raw)
    assert load_factor_metas_from_manifest(raw, require_sha256=False)


@pytest.mark.parametrize("days", [0, -1, False, 1.5, "3", None])
def test_invalid_eval_window(days):
    raw = manifest()
    raw["factors"]["f"]["eval_window_days"] = days
    reject(raw)


def test_scoped_requires_nonblank_sample_label():
    raw = manifest()
    raw["factors"]["f"].update(route="REGIME_SCOPED", valid_regime=" ")
    reject(raw)


def test_causal_time_and_explicit_weight_boundaries():
    import pandas as pd

    from alpha_governor.governance.governor import UnifiedAlphaGovernor

    raw = manifest()
    raw["factors"]["legacy"] = dict(raw["factors"]["f"], gate6_pass=False)
    raw["factors"]["sample"] = dict(raw["factors"]["f"], route="REGIME_SCOPED", valid_regime="bear")
    raw["manifest_sha256"] = compute_manifest_sha256(raw)
    gov = UnifiedAlphaGovernor(load_factor_metas_from_manifest(raw))
    assert set(gov.compute_static_prior_weights(["f", "legacy", "sample"]).index) == {"f"}
    panel = pd.DataFrame({"f": [1., 2.] * 10})
    for key, active in [("unknown", ["unknown"]), ("f", []), ("legacy", ["legacy"]), ("sample", ["sample"])]:
        assert not gov.score_cross_section({key: panel.f}, weights={key: 1.}, active_ids=active)[1]
    gov.compute_causal_weights(40, range(20), panel, panel)
    with pytest.raises(ValueError, match="rewind"):
        gov.compute_causal_weights(12, range(10), panel.iloc[:10], panel.iloc[:10])
    gov.compute_causal_weights(40, range(20), panel, panel)
    gov.compute_causal_weights(12, range(10), panel.iloc[:10], panel.iloc[:10], pool_key="other")
