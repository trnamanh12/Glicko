# Glicko Football Rating System

Spec-first Python research codebase for deterministic Glicko-1 and Glicko-2 football rating, forecasting, and ablation studies over Premier League data.

## Start Here

- `AGENTS.md`
- `Specification.md`
- `PROJECT_GUIDE.md`

## What Runs Today

- Live orchestration entry point: `src/glicko/eval/backtest.py::run_backtest`
- Multi-config experiment runner: `src/glicko/eval/ablation.py::run_ablation`
- Artifact writers: `src/glicko/io/storage.py`

Important placeholders:

- `src/glicko/core/orchestrator.py` is not the live pipeline.
- `main.py` is still a thin placeholder CLI, not the main research entry point.

## Implemented and Tested

- Glicko-1 and Glicko-2
- team, player, and hybrid modes
- `per_match`, `per_stage`, and `weekly` periodization
- rolling-origin backtest
- ordered-logit draw model
- MOV scoring
- market benchmark columns
- FIFA priors
- age-based volatility
- position weighting
- tactical covariates
- dominance weighting
- form tracking
- team-specific home advantage
- structural shocks
- deterministic storage writers

## Quick Usage

Run the test suite:

```bash
pytest
```

Run the example ablation script:

```bash
python evaluate_models.py
```

The detailed newcomer walkthrough, architecture map, and file-by-file guide live in `PROJECT_GUIDE.md`.
