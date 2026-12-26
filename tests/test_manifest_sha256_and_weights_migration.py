"""Tests for manifest SHA-256 verification, v1.0/v1.1 schema alignment, and migrated governance weights."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import alpha_governor as ag
from alpha_governor.contracts import (
    ALLOWED_MANIFEST_SCHEMAS,
    compute_manifest_sha256,
    load_factor_metas_from_manifest,
)
from alpha_governor.governance.weights import cluster_capped_weights, shrunk_ir_weights


def _signed_manifest(schema_version: str = "factor_manifest/1.0") -> dict:
    payload = {
        "schema_version": schema_version,
        "factor_compute_commit": "d056091",
        "factor_evaluation_commit": "4e8fa05",
        "generated_at": "2026-12-24T13:00:00Z",
        "factors": {
            "f_main": {
                "route": "MAIN_POOL",
                "direction": 1,
                "best_horizon": 20,
                "gate6_pass": True,
            },
            "f_gate": {
                "route": "GATE_ONLY",
                "direction": -1,
                "best_horizon": 10,
                "gate6_pass": False,
            },
        },
    }
    payload["manifest_sha256"] = compute_manifest_sha256(payload)
    return payload


def test_manifest_sha256_verify_v1_0_and_v1_1_and_tamper_fail_closed(tmp_path: Path) -> None:
    assert "factor_manifest/1.0" in ALLOWED_MANIFEST_SCHEMAS
    assert "factor_manifest/1.1" in ALLOWED_MANIFEST_SCHEMAS

    for sv in ("factor_manifest/1.0", "factor_manifest/1.1"):
        m = _signed_manifest(sv)
        metas = load_factor_metas_from_manifest(m, verify_sha256=True, require_sha256=True)
        assert [x.factor_id for x in metas] == ["f_gate", "f_main"]

        # File round-trip
        p = tmp_path / f"manifest_{sv.replace('/', '_')}.json"
        p.write_text(json.dumps(m, indent=2), encoding="utf-8")
        metas_file = load_factor_metas_from_manifest(p, verify_sha256=True, require_sha256=True)
        assert len(metas_file) == 2

        # Tampered field must be rejected
        tampered = copy.deepcopy(m)
        tampered["factors"]["f_main"]["direction"] = -1
        with pytest.raises(ValueError, match="tamper mismatch"):
            load_factor_metas_from_manifest(tampered, verify_sha256=True)

        # None or non-string digest must be rejected when key is present
        bad_digest = copy.deepcopy(m)
        bad_digest["manifest_sha256"] = None
        with pytest.raises(ValueError, match="tamper mismatch"):
            load_factor_metas_from_manifest(bad_digest, verify_sha256=True)

    # Missing digest fails when require_sha256=True
    unsigned = _signed_manifest()
    del unsigned["manifest_sha256"]
    with pytest.raises(ValueError, match="missing required 'manifest_sha256'"):
        load_factor_metas_from_manifest(unsigned, verify_sha256=True, require_sha256=True)

    # Non-bool flags rejected
    with pytest.raises(TypeError, match="verify_sha256"):
        load_factor_metas_from_manifest(_signed_manifest(), verify_sha256=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="require_sha256"):
        load_factor_metas_from_manifest(_signed_manifest(), require_sha256=1)  # type: ignore[arg-type]

    # Non-standard JSON constant (NaN) in file rejected
    nan_path = tmp_path / "nan_manifest.json"
    nan_path.write_text(
        '{"schema_version":"factor_manifest/1.0","factor_compute_commit":"a",'
        '"factor_evaluation_commit":"b","generated_at":"2026-12-24","factors":{},"x":NaN}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        load_factor_metas_from_manifest(nan_path)


def test_compute_manifest_sha256_order_invariant_and_rejects_nan() -> None:
    m1 = {"b": 2, "a": 1, "manifest_sha256": "ignored_a"}
    m2 = {"a": 1, "b": 2, "manifest_sha256": "ignored_b"}
    assert compute_manifest_sha256(m1) == compute_manifest_sha256(m2)
    with pytest.raises(ValueError):
        compute_manifest_sha256({"a": float("nan")})
    with pytest.raises(TypeError):
        compute_manifest_sha256(["not", "a", "mapping"])  # type: ignore[arg-type]


def test_migrated_shrunk_ir_weights_causality_order_invariance_and_guards() -> None:
    dates = pd.date_range("2020-01-31", periods=36, freq="ME")
    rng = np.random.default_rng(7)
    ic_df = pd.DataFrame(
        {
            "strong": rng.normal(0.10, 0.05, size=36),
            "mid": rng.normal(0.04, 0.05, size=36),
            "weak": rng.normal(-0.02, 0.05, size=36),
        },
        index=dates,
    )

    with pytest.raises(ValueError, match="lag must be >= 1"):
        shrunk_ir_weights(ic_df, lag=0)

    w_base = ag.shrunk_ir_weights(ic_df, max_weight=0.50, min_weight=0.05, lag=1)
    assert w_base.shape == ic_df.shape
    np.testing.assert_allclose(w_base.sum(axis=1).to_numpy(), 1.0, atol=1e-9)
    assert (w_base.to_numpy() >= 0.05 - 1e-9).all()
    assert (w_base.to_numpy() <= 0.50 + 1e-9).all()
    assert float(w_base["strong"].iloc[-1]) > float(w_base["weak"].iloc[-1])

    # Strict zero-lookahead check: perturbing future rows >= 20 must not affect rows <= 20
    ic_pert = ic_df.copy()
    ic_pert.iloc[20:] = -9.0
    w_pert = shrunk_ir_weights(ic_pert, max_weight=0.50, min_weight=0.05, lag=1)
    np.testing.assert_allclose(w_base.iloc[:21].to_numpy(), w_pert.iloc[:21].to_numpy(), atol=1e-12)

    # Unsorted row permutation invariance
    perm = rng.permutation(len(dates))
    w_unsorted = shrunk_ir_weights(ic_df.iloc[perm], max_weight=0.50, min_weight=0.05, lag=1)
    pd.testing.assert_frame_equal(w_base, w_unsorted, check_freq=False)

    # Boolean DataFrame and NaN bounds rejected
    bool_df = pd.DataFrame({"a": [True, False] * 10, "b": [False, True] * 10}, index=dates[:20])
    with pytest.raises(TypeError):
        shrunk_ir_weights(bool_df, max_weight=0.6)
    with pytest.raises(ValueError):
        shrunk_ir_weights(ic_df, min_weight=float("nan"), max_weight=0.6)


def test_migrated_cluster_capped_weights_invariants_and_guards() -> None:
    weights = {"a1": 0.40, "a2": 0.20, "b1": 0.20, "c1": 0.20}
    clusters = {"a1": "vol", "a2": "vol", "b1": "mom", "c1": "val"}

    res = ag.cluster_capped_weights(weights, clusters, max_cluster_weight=0.35)
    assert pytest.approx(sum(res.factor_weights.values()), abs=1e-9) == 1.0
    assert res.cluster_weights["vol"] <= 0.35 + 1e-9
    assert "vol" in res.capped_clusters
    assert pytest.approx(res.factor_weights["a1"] / res.factor_weights["a2"], rel=1e-6) == 2.0

    with pytest.raises(ValueError, match="Infeasible"):
        cluster_capped_weights(weights, clusters, max_cluster_weight=0.20)

    for bad_w in (
        {"a": float("nan"), "b": 0.5},
        {"a": float("inf"), "b": 0.5},
        {"a": -0.1, "b": 0.5},
    ):
        with pytest.raises(ValueError):
            cluster_capped_weights(bad_w, {"a": "c1", "b": "c2"}, max_cluster_weight=0.6)

    with pytest.raises(ValueError):
        cluster_capped_weights({"a": 0.5, "b": 0.5}, {"a": "c1", "b": "c2"}, max_cluster_weight=float("nan"))

    with pytest.raises(TypeError):
        cluster_capped_weights({"a": True, "b": 1.0}, {"a": "c1", "b": "c2"}, max_cluster_weight=0.6)  # type: ignore[dict-item]


def test_manifest_parses_entry_family_neutralize_mode_and_half_life() -> None:
    payload = _signed_manifest()
    payload["factors"]["f_main"].update(
        {
            "family": "momentum",
            "neutralize_mode": "ward_cluster",
            "half_life_days": 12.5,
        }
    )
    payload["manifest_sha256"] = compute_manifest_sha256(payload)

    # Without override maps, manifest fields must be preserved instead of collapsing to defaults.
    metas = load_factor_metas_from_manifest(payload, verify_sha256=True, require_sha256=True)
    m = {x.factor_id: x for x in metas}["f_main"]
    assert m.family == "momentum"
    assert m.neutralize_mode == "ward_cluster"
    assert m.half_life_days == 12.5

    # Explicit override maps still take precedence over manifest JSON entries.
    metas_override = load_factor_metas_from_manifest(
        payload,
        family_map={"f_main": "custom_fam"},
        neutralize_mode_map={"f_main": "none"},
        verify_sha256=True,
    )
    assert {x.factor_id: x for x in metas_override}["f_main"].family == "custom_fam"
    assert {x.factor_id: x for x in metas_override}["f_main"].neutralize_mode == "none"

    # Invalid neutralize_mode or half_life_days in manifest must raise ValueError.
    bad_neut = _signed_manifest()
    bad_neut["factors"]["f_main"]["neutralize_mode"] = "bogus_mode"
    with pytest.raises(ValueError, match="neutralize_mode"):
        load_factor_metas_from_manifest(bad_neut, verify_sha256=False)

    bad_hl = _signed_manifest()
    bad_hl["factors"]["f_main"]["half_life_days"] = -5.0
    with pytest.raises(ValueError, match="half_life_days"):
        load_factor_metas_from_manifest(bad_hl, verify_sha256=False)
