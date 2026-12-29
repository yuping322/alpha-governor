"""Missing observations must never appear to be a four-axis neutral day."""

import pytest

from alpha_governor.contracts import FactorMeta, RegimeState
from alpha_governor.governance.governor import UnifiedAlphaGovernor
from alpha_governor.governance.regime_tilt import CausalAShareRegimeClassifier

AXES = {"breadth_z": 0.0, "size_spread_z": 0.0, "concentration_z": 0.0, "vol_ts_z": 0.0}


@pytest.mark.parametrize("missing", [*AXES, "all"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_missing_state_never_gets_conditional_weight(missing, value):
    model = CausalAShareRegimeClassifier()
    meta = FactorMeta(
        factor_id="cond",
        family="x",
        route="CONDITIONAL_REGIME",
        gate6_pass=True,
        target_regimes=["NEUTRAL"],
    )
    gov = UnifiedAlphaGovernor([meta])
    partial = {k: value if missing in (k, "all") else v for k, v in AXES.items()}
    state = model.update(**partial)
    assert not state.has_four_axis_state
    assert not RegimeState(breadth_z=1).has_four_axis_state
    assert gov.compute_static_prior_weights(["cond"], regime=state).empty
    neutral = model.update(**AXES)
    assert neutral.has_four_axis_state
    assert gov.compute_static_prior_weights(["cond"], regime=neutral).to_dict() == {
        "cond": 1.0
    }
