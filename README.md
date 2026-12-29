# Alpha-Governor v11.0

Alpha-Governor is a lean, zero-random-seed **dynamic stock clustering, factor governance, and dual-cap execution** library.

Offline factor calculation (`factor-compute`), factor discovery & multi-pool mining (`qsearch`), and 6-Gate admission (`factor-evaluation`) live strictly upstream. `alpha-governor` consumes `factor_manifest/1.0` via stdlib-only `contracts.py` and has **zero runtime dependency** on `factor-evaluation` or `quant-core`.

## Package Layout

```text
src/alpha_governor/
├── _numerics.py          # Scale-invariant constant-dispersion guards
├── contracts.py          # FactorMeta, RegimeState, GateRules, load_factor_metas_from_manifest
├── clustering/           # DeterministicStockClusterer, WardClusterResidualizer, apply_neutralization
├── governance/           # UnifiedAlphaGovernor (static_prior + causal_shrunk_ir), BoundedRegimeTilter,
│                         # weights (shrunk IR + simplex caps), crowding, lifecycle
├── execution/            # DualCapBasketConfig, build_dual_cap_buffered_basket,
│                         # DualHorizonStaggeredExecutor, ExecutionOverlay1d
└── audit/                # PortfolioBetaAudit, audit_portfolio_beta_exposure
```

## Installation & Testing

```bash
pip install -e ".[dev]"
pytest -v
```

### Conditional state validity

All four finite axes are required to activate a conditional factor. A gap
interrupts pending confirmations and returns an incomplete state. Supply
a fresh observation for each decision. A previously confirmed label cannot
substitute for missing axes. Real zeroes still represent valid observations.
Manifest ingestion requires both source commits (7–40 hex digits per nonzero
Git identifiers) and a timezone-aware generation time.
