"""Red-line reproducibility, portfolio constraint, turnover, and lifecycle hysteresis tests."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from alpha_governor.backtest import BacktestConfig, RollingReplayEngine
from alpha_governor.data import DataSnapshot, generate_synthetic_panel
from alpha_governor.evaluation import FactorState, LifecycleConfig, LifecycleManager
from alpha_governor.factors.registry import FactorRegistry
from alpha_governor.portfolio.optimizer import CostAwarePortfolioOptimizer, PortfolioConfig


def test_rolling_replay_bit_for_bit_reproducibility() -> None:
    """Running RollingReplayEngine twice on identical inputs yields bit-for-bit identical outputs."""
    panel = generate_synthetic_panel(n_stocks=40, n_days=240, seed=42)
    snapshot = DataSnapshot(panel)
    registry = FactorRegistry()
    super_df, _ = registry.compute_super_factors(snapshot.panel)
    group_meta = registry.get_group_metadata()

    cfg = BacktestConfig(
        warmup_days=120,
        rebalance_freq_days=5,
        eval_window=40,
        top_n=15,
    )

    engine_1 = RollingReplayEngine(config=cfg, group_meta=group_meta)
    engine_2 = RollingReplayEngine(config=cfg, group_meta=group_meta)

    res_1 = engine_1.run_all(snapshot, super_df)
    res_2 = engine_2.run_all(snapshot, super_df)

    assert set(res_1.keys()) == set(res_2.keys())
    for mode in ("benchmark_0", "dynamic_raw", "dynamic_governed"):
        r1 = res_1[mode]
        r2 = res_2[mode]
        pd.testing.assert_series_equal(
            r1.daily_net_returns, r2.daily_net_returns, check_exact=True
        )
        pd.testing.assert_series_equal(
            r1.daily_gross_returns, r2.daily_gross_returns, check_exact=True
        )
        pd.testing.assert_series_equal(
            r1.turnover_series, r2.turnover_series, check_exact=True
        )
        pd.testing.assert_frame_equal(
            r1.weight_history, r2.weight_history, check_exact=True
        )
        assert r1.lifecycle_history == r2.lifecycle_history
        assert r1.summary_metrics == r2.summary_metrics


def test_optimizer_industry_cap_and_veto_exclusion() -> None:
    """CostAwarePortfolioOptimizer enforces industry_cap <= 0.20 and excludes untradable/VETO stocks."""
    n_stocks = 50
    symbols = [f"{600001 + i:06d}.SH" for i in range(n_stocks)]
    asof_date = pd.Timestamp("2025-01-15")

    # Concentrate top 15 alpha scores inside IND_01 to stress the 20% industry cap.
    industries_list = ["IND_01"] * 15 + [
        f"IND_{((i - 15) % 7) + 2:02d}" for i in range(15, n_stocks)
    ]
    scores_list = [10.0 - 0.1 * i for i in range(n_stocks)]

    is_tradable_list = [True] * n_stocks
    forensics_list = ["PASS"] * n_stocks

    # Mark specific high-scoring stocks as untradable or forensics VETO.
    untradable_syms = {symbols[0], symbols[16]}
    vetoed_syms = {symbols[1], symbols[17], symbols[20]}
    for idx, sym in enumerate(symbols):
        if sym in untradable_syms:
            is_tradable_list[idx] = False
        if sym in vetoed_syms:
            forensics_list[idx] = "VETO"

    index = pd.MultiIndex.from_product([[asof_date], symbols], names=["date", "symbol"])
    panel = pd.DataFrame(
        {
            "close": [20.0] * n_stocks,
            "industry": industries_list,
            "is_tradable": is_tradable_list,
            "forensics_gate": forensics_list,
        },
        index=index,
    )
    snapshot = DataSnapshot(panel)
    tradable_mask = snapshot.get_tradable_mask(asof_date)

    alpha_scores = pd.Series(scores_list, index=symbols, name="alpha")
    industries = pd.Series(industries_list, index=symbols, name="industry")

    optimizer = CostAwarePortfolioOptimizer(
        config=PortfolioConfig(
            top_n=20,
            industry_cap=0.20,
            max_stock_weight=0.08,
            min_trade_delta=0.0,
            turnover_limit=None,
        )
    )

    excluded = untradable_syms | vetoed_syms

    # Test both fresh construction (no buffer) and buffered rebalance.
    for use_buffer, prev_w in (
        (False, None),
        (True, {symbols[2]: 0.05, symbols[18]: 0.05, symbols[22]: 0.05}),
    ):
        weights = optimizer.build_target_weights(
            alpha_scores=alpha_scores,
            industries=industries,
            tradable_mask=tradable_mask,
            prev_weights=prev_w,
            use_buffer=use_buffer,
        )
        assert len(weights) > 0
        assert sum(weights.values()) <= 1.0 + 1e-12

        # Strictly exclude untradable and forensics VETO symbols.
        assert excluded.isdisjoint(weights.keys()), (
            f"Excluded symbols leaked into portfolio: {excluded.intersection(weights.keys())}"
        )

        # Strictly respect industry_cap <= 0.20 across every industry.
        ind_weights: dict[str, float] = {}
        for sym, w in weights.items():
            assert w > 0.0
            ind = str(industries.loc[sym])
            ind_weights[ind] = ind_weights.get(ind, 0.0) + w

        for ind, ind_w in ind_weights.items():
            assert ind_w <= 0.20 + 1e-12, (
                f"Industry {ind} breached 0.20 cap with weight {ind_w:.6f}"
            )


def test_dynamic_governed_lower_turnover_than_dynamic_raw() -> None:
    """dynamic_governed (Buffer + 3-tranche) must achieve strictly lower annualized turnover than dynamic_raw."""
    panel = generate_synthetic_panel(n_stocks=60, n_days=280, seed=42)
    snapshot = DataSnapshot(panel)
    registry = FactorRegistry()
    super_df, _ = registry.compute_super_factors(snapshot.panel)

    engine = RollingReplayEngine(
        config=BacktestConfig(
            warmup_days=120,
            rebalance_freq_days=5,
            eval_window=40,
            top_n=20,
        ),
        group_meta=registry.get_group_metadata(),
    )
    results = engine.run_all(
        snapshot=snapshot,
        super_df=super_df,
        modes=("dynamic_raw", "dynamic_governed"),
    )

    to_raw = results["dynamic_raw"].summary_metrics["annualized_turnover"]
    to_gov = results["dynamic_governed"].summary_metrics["annualized_turnover"]
    assert to_raw > 0.0
    assert to_gov < to_raw, (
        f"Expected dynamic_governed turnover ({to_gov:.4f}) < dynamic_raw turnover ({to_raw:.4f})."
    )


def test_lifecycle_manager_hysteresis_and_no_flapping() -> None:
    """LifecycleManager must respect min_active_periods and cooldown_periods without flapping."""
    cfg = LifecycleConfig(
        min_active_periods=4,
        cooldown_periods=4,
        demote_icir_thresh=-0.05,
        recover_icir_thresh=0.10,
        retire_cooldown_limit=8,
        icir_column="ewm_icir",
    )
    mgr = LifecycleManager(
        config=cfg,
        initial_states={"SF05": FactorState.ACTIVE},
    )

    def _metrics(icir: float) -> pd.DataFrame:
        return pd.DataFrame({"ewm_icir": [icir]}, index=["SF05"])

    # 1. Periods 1..3 with negative ICIR must stay ACTIVE (min_active_periods = 4).
    for step in range(1, 4):
        mgr.update_states(f"2025-01-{step:02d}", _metrics(-0.25))
        assert mgr.get_state("SF05") == FactorState.ACTIVE, (
            f"Demoted prematurely at period {step} before min_active_periods=4."
        )

    # 2. Period 4 with negative ICIR triggers ACTIVE -> COOLDOWN.
    mgr.update_states("2025-01-04", _metrics(-0.25))
    assert mgr.get_state("SF05") == FactorState.COOLDOWN

    # 3. Periods 1..3 in COOLDOWN with strong ICIR must stay COOLDOWN (cooldown_periods = 4).
    for step in range(1, 4):
        mgr.update_states(f"2025-02-{step:02d}", _metrics(0.35))
        assert mgr.get_state("SF05") == FactorState.COOLDOWN, (
            f"Recovered prematurely at cooldown period {step} before cooldown_periods=4."
        )

    # 4. Period 4 in COOLDOWN with strong ICIR triggers COOLDOWN -> ACTIVE.
    mgr.update_states("2025-02-04", _metrics(0.35))
    assert mgr.get_state("SF05") == FactorState.ACTIVE

    # 5. Anti-flapping check: alternating bad/good ICIR after recovery must not flap immediately.
    transitions_before = len(mgr.history)
    mgr.update_states("2025-03-01", _metrics(-0.30))
    mgr.update_states("2025-03-02", _metrics(0.30))
    mgr.update_states("2025-03-03", _metrics(-0.30))
    assert mgr.get_state("SF05") == FactorState.ACTIVE
    assert len(mgr.history) == transitions_before
