# Glicko (Football)

Spec-aligned implementation of **Glicko-1** and **Glicko-2** for football match data.

Primary references in this repo:
- `Specification.md`
- `implementationplan.md`
- `PROJECT_GUIDE.md` (high-level architecture + workflow)

## Package layout
Source lives under `src/glicko/`.

## Status
Core components are implemented and covered by unit/regression tests:

- Match loader + periodization
- Registry + snapshotting
- Glicko-1 and Glicko-2 engines (including volatility solver)
- Prediction helper (`home_E`) and storage writers

Next steps (see `implementationplan.md`) are to wire the end-to-end period loop in
`src/glicko/core/orchestrator.py` and implement the rolling backtest/ablation runners.
