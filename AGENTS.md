# AGENTS.md — alpha-governor (v11.2.0)

## Maintenance / Bug-Only Freeze

`alpha-governor` is **feature-frozen (Bug-only maintenance mode)** as the lean, zero-random-seed dynamic stock clustering, factor governance, conditional regime protocol, and dual-cap execution primitive library.

## Hard Boundaries

- **Zero cross-repo source imports**: must remain standalone (no imports from `factor_evaluation`, `factor_compute`, `qsearch`, `strategy_evaluation`, `factor_portfolio_engine`, `short_alpha_admission`, or `analysis_v2`).
- **Contract-only consumption**: consumes `factor_manifest/1.0` and `factor_manifest/1.1` payloads cleanly without publishing admission certificates.
- **Allowed changes**: bug fixes, numerical/determinism hardening, and contract compatibility fixes only. No strategy admission, execution routing, or portfolio optimization services.

## Required Checks Before Push

```bash
ruff check src tests
pytest -v
```
