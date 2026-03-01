# Complete Project Guide — Glicko Football Rating System

This guide is the single document you need to fully understand the project. It covers the high-level purpose, a recommended reading order, an explanation of every file, the mathematical concepts, the architecture and data flow, and the testing strategy.

---

## Table of Contents

1. [What This Project Does](#1-what-this-project-does)
2. [Steps to Understand the Project](#2-steps-to-understand-the-project)
3. [Every File Explained](#3-every-file-explained)
4. [Architecture and Data Flow](#4-architecture-and-data-flow)
5. [Key Design Principles](#5-key-design-principles)
6. [Mathematical Concepts Reference](#6-mathematical-concepts-reference)
7. [Configuration Reference](#7-configuration-reference)
8. [Testing Strategy](#8-testing-strategy)
9. [End-to-End Workflow](#9-end-to-end-workflow)
10. [Glossary](#10-glossary)

---

## 1. What This Project Does

This project implements the **Glicko-1** and **Glicko-2** chess/sports rating systems and applies them to **Premier League football data** for a thesis.

### The Core Problem

Given historical Premier League results, can we predict future match outcomes better than guessing?

The Elo/Glicko family of rating systems works as follows:

- Every team (or player) has a **rating R** — a number representing their skill level. Higher is better. The baseline is 1500.
- Every team also has a **rating deviation RD** — a number representing how *uncertain* we are about that rating. Newly seen teams have RD ≈ 350 (very uncertain). Established teams have lower RD.
- Glicko-2 adds a **volatility σ** — a number representing how *erratically* a team's performance fluctuates.

After each match (or batch of matches), ratings are updated using the actual result vs. the predicted result. A win against a strong opponent increases your rating more than a win against a weak opponent.

### What Gets Predicted

Before each match, the model predicts the **expected score** (E) for the home team:

```
E = P(home win) × 1.0 + P(draw) × 0.5 + P(away win) × 0.0
```

E is a value between 0 and 1. E = 0.6 means the model thinks the home team has a 60% "expected score" — roughly, they're favored.

### How Performance Is Measured

The primary metric is the **Brier score** — the mean squared error between E and the actual outcome S:

```
Brier = (1/n) × Σ (S - E)²
```

Lower is better. A model that always predicts E = 0.5 achieves Brier ≈ 0.25. The goal is to beat that.

### The Three Rating Modes

| Mode | What gets rated | Use case |
|------|----------------|----------|
| `team` | Each team as a single entity | Simplest, cleanest baseline |
| `player` | Each individual player | Uses lineup data from CSVs |
| `hybrid` | Both teams and players in parallel | Research into player-level signal |

---

## 2. Steps to Understand the Project

Follow this sequence. Each step builds on the previous one.

### Step 1 — Read the specification first (30 min)

**File**: `Specification.md`

Read sections 1–6 carefully. This is the authoritative description of *what* the code should do. The code is an implementation of this document. Understanding the spec first prevents confusion about *why* design decisions were made.

Focus on:
- §1: What "expected score" means (not a simple win probability)
- §2: What columns the CSV data has
- §3: What a "rating period" is and the three period modes
- §5: The Glicko-1 math (the simpler algorithm)
- §6: The Glicko-2 math (adds volatility)

### Step 2 — Understand the data types (15 min)

**File**: `src/glicko/types.py`

There are only three core types:

1. `EntityKey` — a tuple like `("team", 8634)` that uniquely identifies a team or player.
2. `EntityState` — the rating state for one entity: `(R, RD, sigma, last_active_period)`.
3. `Game` — one match result from one entity's perspective: who they faced, what the opponent's pre-match rating was, what the outcome was, and an optional weight.

Understanding these three types makes every other file easier to read.

### Step 3 — Understand configuration (10 min)

**File**: `src/glicko/config.py`

The `GlickoConfig` dataclass is the single source of truth for all parameters. It is frozen (immutable) and validated at construction time. Every function in the system accepts a `config` argument.

Pay attention to:
- `rating_system` — controls which algorithm runs (glicko1 or glicko2)
- `rating_mode` — controls what gets rated (team/player/hybrid)
- `period_mode` — controls how matches are batched (per_match/per_stage/weekly)
- The V2 extension flags (all default to False)

### Step 4 — Understand the data pipeline (20 min)

**Files**: `src/glicko/data/loader.py`, `src/glicko/core/periodization.py`

Read `loader.py` to see how the raw CSV is normalized into a canonical dataframe. Key columns: `match_id`, `home_team_id`, `away_team_id`, `home_goals`, `away_goals`, `S_home`, `S_away`, `date`.

Read `periodization.py` to see how matches are sorted into chronological rating periods. **This deterministic sort is critical** — it ensures reproducibility.

### Step 5 — Understand the registry (15 min)

**File**: `src/glicko/core/registry.py`

The `EntityRegistry` is the only *stateful* component in the system. It stores the current rating state for every entity. The critical method is `snapshot()` which creates a deep copy of all states — this copy is used for all calculations within a period, preventing "leakage."

### Step 6 — Understand the Glicko-1 engine (20 min)

**Files**: `src/glicko/core/glicko1.py`, `tests/test_glicko_regression.py`

Read the pure functions in `glicko1.py`. Then run the Glicko-1 regression test mentally: two teams with equal ratings (1500), big uncertainty (350), team A wins once — A's rating goes to ≈ 1662, B's to ≈ 1338.

The regression test verifies this exact scenario.

### Step 7 — Understand the Glicko-2 engine and volatility solver (30 min)

**Files**: `src/glicko/core/glicko2.py`, `src/glicko/core/volatility.py`

Glicko-2 is more complex. It adds an internal scale (R → μ, RD → φ via a fixed factor 173.7178), and a per-entity volatility σ. The volatility solver in `volatility.py` uses the **Illinois algorithm** (a variation of regula falsi root-finding) to find the new σ' each period. This is the most mathematically complex part of the codebase.

### Step 8 — Understand prediction (10 min)

**File**: `src/glicko/core/predict.py`

The `predict_home_E()` function computes the pre-match expected score. Key point: **home advantage is only ever applied here**, never stored in the ratings. This keeps stored ratings "neutral-venue."

### Step 9 — Understand the backtest (30 min)

**File**: `src/glicko/eval/backtest.py`

`run_backtest()` is the main entry point for evaluating the model. It implements a rolling-origin (walk-forward) backtest: for each period T, it uses only data from periods 0..T-1 to make predictions. Read the inline comments carefully — they spell out the snapshot → predict → update cycle.

### Step 10 — Understand the extensions (20 min)

**Directory**: `src/glicko/extensions/`

The V2 extensions are each isolated in their own file. Read them in this order (simplest to most complex):
1. `mov.py` — replaces discrete W/D/L with a continuous score based on goal difference
2. `market.py` — reads bookmaker odds as a benchmark (prediction-time only)
3. `fifa.py` — initializes player ratings using FIFA Overall scores
4. `age.py` — adjusts initial volatility based on player age
5. `positions.py` — weights player contributions by position (GK/DEF/MID/FWD)
6. `tactical.py` — adjusts predictions based on team tactical attributes
7. `dominance.py` — weights match results by how convincingly they were achieved

### Step 11 — Read the tests

**Directory**: `tests/`

The tests are executable documentation. Run the full suite and read the test code alongside the source code. Each test file focuses on one module and often contains worked numeric examples from the spec.

---

## 3. Every File Explained

### Root Level

| File | Purpose |
|------|---------|
| `Specification.md` | **The authoritative spec** — 1,500 lines of detailed mathematical specification, data contracts, edge cases, and worked examples. If there's ever ambiguity in the code, the spec wins. |
| `implementationplan.md` | Step-by-step implementation sequence. Historical record of the build order. |
| `PROJECT_GUIDE.md` | This file — your complete guide to the project. |
| `research.md` | Detailed end-to-end research report covering every component with mathematical formulas. Complementary to this guide. |
| `README.md` | Short overview and current status. |
| `main.py` | CLI entry point. Accepts command-line arguments, constructs a `GlickoConfig`, and triggers a backtest. Currently validates config and prints; the full pipeline runs via `run_backtest()`. |
| `pyproject.toml` | Python package metadata, build config (using hatchling), and tool settings (pytest, mypy). Declares the package as `glicko` with source in `src/`. |
| `requirements.txt` | Pinned dependencies: `numpy`, `pandas`, `pyarrow`, `pytest`. |

### `src/glicko/` — Main Library

#### `config.py`

**Class**: `GlickoConfig` — a frozen dataclass (immutable after construction).

Contains every tunable parameter for the system. `__post_init__` validates all values and raises `ValueError` immediately for bad configs. Key groups of fields:

- **Mode flags**: `rating_system`, `rating_mode`, `period_mode`
- **Common params**: `initial_R`, `initial_RD`, `rd_max`, `home_advantage_R`
- **Glicko-1 params**: `c` (RD inflation constant), `q` (computed property)
- **Glicko-2 params**: `scale`, `initial_sigma`, `tau`, `epsilon`, `max_iter`, `volatility_fail_policy`
- **V2 flags**: `mov_enabled`, `market_benchmark_enabled`, `fifa_prior_enabled`, `age_volatility_enabled`, `position_weights_enabled`, `tactical_covariate_enabled`, `dominance_weighting_enabled`

Every extension flag has corresponding parameter fields (e.g., `mov_lambda`, `fifa_gamma`, `tactical_beta`).

#### `types.py`

Defines the three fundamental data structures:

- `EntityType = Literal["team", "player"]`
- `EntityKey = tuple[EntityType, int]` — e.g., `("team", 8634)` or `("player", 30726)`
- `EntityState` — a dataclass with `slots=True` for memory efficiency: `R`, `RD`, `sigma`, `last_active_period`. Has a `copy()` method for snapshot safety.
- `Game` — a frozen (immutable) dataclass: `opp_key`, `opp_R`, `opp_RD`, `S`, `weight=1.0`. Stores opponent snapshot values, not references.

### `src/glicko/data/`

#### `loader.py`

**Functions**:

- `load_matches_csv(path)` — reads the raw CSV, renames columns to canonical names (`match_api_id` → `match_id`, etc.), parses dates, derives `S_home` (1.0/0.5/0.0) and `S_away = 1 - S_home`.
- `derive_S_discrete(home_goals, away_goals)` — pure function returning the discrete score mapping.
- `extract_lineup_ids(row, side)` — reads columns `{side}_player_1` through `{side}_player_11`, casts floats to ints, removes NaN/duplicates, returns sorted unique list. Used in player mode.

### `src/glicko/core/`

#### `glicko1.py`

Pure functions implementing the Glicko-1 algorithm. No state mutation, no I/O.

- `g_rd(rd_j, q)` — dampening function: reduces impact of opponents with high uncertainty.
  ```
  g(RD_j) = 1 / sqrt(1 + 3q²RD_j²/π²)
  ```
- `E_glicko1(R_i, R_j, RD_j, q)` — expected score (logistic function).
  ```
  E = 1 / (1 + 10^(-g(RD_j) × (R_i - R_j) / 400))
  ```
- `inflate_rd_glicko1(RD, c, dt, rd_max)` — grows RD during inactivity: `min(sqrt(RD² + c²×Δt), rd_max)`.
- `glicko1_period_update(self_state, games, q)` — core update. Returns `(R_new, RD_new)`. Supports weighted games (for player mode and dominance). If no games, returns unchanged `(R, RD)`.

#### `glicko2.py`

Pure functions implementing the Glicko-2 algorithm. Operates on an internal scale (μ, φ) derived from external (R, RD).

- `to_mu_phi(R, RD, scale)` — converts to internal scale: `μ = (R-1500)/scale`, `φ = RD/scale`.
- `to_R_RD(mu, phi, scale)` — converts back.
- `g_phi(phi_j)` — Glicko-2's dampening function.
- `E_glicko2(mu_i, mu_j, phi_j)` — expected score on internal scale.
- `compute_v(mu_i, games_internal)` — estimated variance of performance.
- `compute_delta(mu_i, v, games_internal)` — estimated rating improvement.
- `glicko2_period_update(...)` — full update. Steps: convert to internal scale → compute v and Δ → solve for σ' (calls `volatility.py`) → apply pre-period growth → update φ' and μ' → convert back. Returns `(R_new, RD_new, sigma_new)`.

#### `volatility.py`

Solves for the new volatility σ' in Glicko-2. This is a root-finding problem.

- `solve_sigma_prime(sigma, phi, v, delta, tau, epsilon, max_iter, fail_policy)` — implements the **Illinois algorithm** (a fast variant of regula falsi).

The function to find the root of is:
```
f(x) = [e^x × (Δ² - φ² - v - e^x)] / [2 × (φ² + v + e^x)²] - (x - a) / τ²
```
where `a = ln(σ²)`. The root `x*` gives `σ' = exp(x*/2)`.

The algorithm first brackets a root (finds A, B with opposite signs), then interpolates to convergence using the Illinois modification (halves the "older" endpoint to accelerate convergence).

On non-convergence: either raises an exception or silently keeps the old σ, depending on `fail_policy`.

#### `predict.py`

- `predict_home_E(home_state, away_state, home_advantage_R, config)` — computes E for the home team before the match.
  - For Glicko-1: calls `E_glicko1(home_R + H, away_R, away_RD, q)`.
  - For Glicko-2: converts both teams to internal scale, calls `E_glicko2()`.
  - `H = home_advantage_R` is added to home team's rating **only here**, never stored.
  - Uses **snapshot values**, never live registry values.

#### `periodization.py`

- `compute_period_key(df, mode)` — assigns a grouping key per row:
  - `"per_match"`: key = `match_id` (each match is its own period)
  - `"per_stage"`: key = `(season, stage)` tuple (one batch per league stage, ~10 matches)
  - `"weekly"`: key = `(iso_year, iso_week)` (all matches in a calendar week)
- `assign_period_index(df)` — converts period keys to monotonically increasing integers 0, 1, 2, ... using stable sort on `(min_date_of_group, period_key)`. Also sorts the full dataframe by `(period_index, date, match_id)` with mergesort for determinism.

#### `registry.py`

**Class** `EntityRegistry`:

- Internal state: `_states: dict[EntityKey, EntityState]`
- Constructor: accepts `config`, optional `fifa_lookup`, optional `age_lookup`.
- `get_or_create(key, match_date)` — returns existing state or creates a new one with default initialization. For players with V2 extensions enabled, uses FIFA priors and/or age-adjusted σ.
- `snapshot()` — returns `{key: state.copy() for key, state in self._states.items()}`. The deep copy is what enforces snapshot semantics — updates never touch this copy.
- `update(key, R, RD, sigma, last_active_period)` — applies a new state to the live registry after a period completes.

#### `orchestrator.py`

Currently a placeholder file. The orchestration logic (period loop with snapshot → predict → update cycle) lives in `eval/backtest.py`. Once extracted, `orchestrator.py` would be the reusable period loop that `backtest.py`, a CLI run command, and future online rating tools would all call.

### `src/glicko/eval/`

#### `backtest.py`

The most important evaluation file. Implements a **rolling-origin backtest** — the model only ever sees past data when making each prediction.

**Main function**: `run_backtest(matches_df, config, *, output_dir, return_predictions, team_attributes_csv, player_csv, player_attributes_csv)`

**Algorithm** (per period t):
1. Take `registry.snapshot()` to freeze all current states.
2. Apply inactivity growth (in an effective-state helper) to get inflated RD/φ for idle entities.
3. For each match in period t: call `predict_home_E()` using snapshot values only. Optionally apply tactical shift. Record `(match_id, home_E, S_home)`.
4. For each match in period t: build `Game` objects using snapshot values. Apply MOV scoring and dominance weights if enabled.
5. For each entity that played: call `glicko1_period_update` or `glicko2_period_update`. Collect all results.
6. Apply all results to the live registry simultaneously.

**Private helper**: `_build_player_games(row, side, ...)` — extracts lineup player IDs, computes per-player weights (uniform 1/N or position-based), creates one `Game` per player.

**Return value**: `{"brier": float, "n_predictions": int, "periods": int, "config": dict, "predictions": DataFrame}`.

**Supports three modes**: team, player, hybrid.

#### `ablation.py`

- `run_ablation(matches_df, base_config, configs, *, include_baseline, team_attributes_csv, player_csv, player_attributes_csv)` — runs `run_backtest()` for the baseline and every variant config, returns a DataFrame sorted by Brier score (lowest first) with columns: `name`, `brier`, `delta_vs_baseline`, `n_predictions`, `config`.

Typical use: sweep over hyperparameters (τ, λ_mov, home_advantage_R, etc.) to find the best config.

#### `metrics.py`

- `brier_score_expected(S, E)` — `mean((S - E)²)`. The primary evaluation metric. Lower is better.
- `calibration_table(pred_df, bins=10)` — bins predictions into deciles, computes mean_E vs mean_S per bin. A well-calibrated model has them equal. Reveals systematic over/under-confidence.

### `src/glicko/io/`

#### `storage.py`

Three write functions for the canonical output artifacts:

- `write_predictions(df, path)` — writes `predictions.csv`. Required first 7 columns: `match_id, date, season, stage, home_team_id, away_team_id, home_E`. Sorted by `(date, match_id)`.
- `write_current_ratings(registry, path)` — writes `current_ratings.csv`. Columns: `entity_type, entity_id, R, RD, sigma, last_active_period`. Sorted by `(entity_type, entity_id)`.
- `write_ratings_history(rows, path)` — writes `ratings_history.parquet` (falls back to CSV if pyarrow unavailable). One row per entity per period: `period_index, entity_type, entity_id, R, RD, sigma`. Enables plotting rating trajectories.

### `src/glicko/extensions/`

All extensions are **disabled by default** and independently togglable via config flags. When disabled, the code path is identical to the baseline. When enabled, they add signal in one of three places: initialization, prediction, or update.

#### `mov.py` — Margin-of-Victory

**When**: `config.mov_enabled = True`
**Where**: Affects `Game.S` (update-time only, never predictions)

Replaces discrete W/D/L with a continuous score:
```
S̃ = 1 / (1 + exp(-λ × (home_goals - away_goals)))
```
- Equal goals → S̃ = 0.5 (unchanged)
- 5-0 win → S̃ ≈ 0.97 (very strong signal)
- 1-0 win → S̃ ≈ 0.67 (moderate signal)

Parameter `λ = config.mov_lambda` (default 0.7) controls steepness.

#### `market.py` — Betting Market Benchmark

**When**: `config.market_benchmark_enabled = True`
**Where**: Prediction-time diagnostic only, never affects rating updates

- `odds_to_probs(O_H, O_D, O_A)` — converts decimal bookmaker odds to normalized probabilities (removes overround).
- `consensus_market_probs(row, bookmakers)` — averages across multiple bookmakers.
- `market_expected_score(p_H, p_D)` — converts to `E_market = p_H + 0.5 × p_D`.

Used to compare model predictions against the betting market baseline in the predictions CSV.

#### `fifa.py` — FIFA Player Rating Priors

**When**: `config.fifa_prior_enabled = True`, `rating_mode = "player"` or `"hybrid"`
**Where**: Entity initialization via `registry.get_or_create()`

**Class** `PlayerAttributesLookup`:
- Loads `Player_Attributes.csv` (columns: `player_api_id`, `date`, `overall_rating`).
- `get_overall_rating(player_id, match_date)` — binary search (`numpy.searchsorted`) for most recent rating on/before date. LRU-cached.

**Initialization formula**:
```
R_init   = fifa_F_center + fifa_gamma × (overall - 60)
RD_init  = fifa_initial_RD   ← lower than default (prior reduces uncertainty)
```
Example: FIFA 80 → `R = 1500 + 10×(80-60) = 1700`, `RD = 200`.

#### `age.py` — Age-Based Volatility

**When**: `config.age_volatility_enabled = True`, `rating_mode = "player"` or `"hybrid"`
**Where**: Entity initialization via `registry.get_or_create()`

**Class** `PlayerLookup`:
- Loads `Player.csv`, builds `player_api_id → birthday` lookup.

**Initialization formula**:
```
σ_init = max(1e-6, base_sigma + sigma_age_adj × (age - age_pivot))
```
Example with defaults (`sigma_age_adj = 0.02`, `age_pivot = 24`):
- Age 19: σ = 0.06 − 0.10 = −0.04 → clamped to **1e-6** (very stable prior for youth)
- Age 30: σ = 0.06 + 0.12 = **0.18** (experienced player, wide performance swings allowed)

#### `positions.py` — Position-Based Player Weights

**When**: `config.position_weights_enabled = True`, `rating_mode = "player"` or `"hybrid"`
**Where**: Game list construction in `backtest._build_player_games()`

- `classify_position(y)` — maps Y-coordinate in team formation to GK/DEF/MID/FWD.
- `compute_position_weights(row, side, config)` — assigns raw weight by position (`alpha_gk/def/mid/fwd`), normalizes so all 11 players sum to 1.0.

Defaults: GK=0.5, DEF=1.0, MID=1.2, FWD=1.3. FWDs contribute most to rating updates; GKs least.

#### `tactical.py` — Tactical Covariate

**When**: `config.tactical_covariate_enabled = True`
**Where**: Prediction-time only (added to home team's effective rating, never stored)

**Class** `TacticalLookup`:
- Loads `Team_Attributes.csv`. As-of lookup for team tactical scores.

- `tactical_rating_shift_R(home_id, away_id, match_date, lookup, beta)`:
  ```
  ΔR = beta × (tactical_score_home - tactical_score_away)
  ```
  Added to `home_advantage_R` during prediction. Not stored in registry.

#### `dominance.py` — Match Dominance Weighting

**When**: `config.dominance_weighting_enabled = True`
**Where**: Multiplies `Game.weight` at update time — never used in predictions

- `compute_dominance_weight(row, config, score_home)` — computes a confidence weight ω:
  1. Computes a dominance index D from in-match stats (possession, shots on target, corners):
     ```
     D = w1×(possession_home/100 − 0.5)
       + w2×(shots_home − shots_away) / (total + 1)
       + w3×(corners_home − corners_away) / (total + 1)
     ```
  2. Maps to weight:
     ```
     ω = max(0.1, 1 + κ × sign(score_home − 0.5) × D)
     ```
  - Win while dominating (D > 0): ω > 1 — "convincing win, emphasize it"
  - Win while outplayed (D < 0): ω < 1 — "lucky win, discount it"
  - Draw: sign term = 0, so ω = 1 always
  - ω ≥ 0.1 always (match never fully ignored)

### `tests/`

#### `conftest.py`

Adds `src/` to `sys.path` so `import glicko` works during tests without installing the package.

#### `test_glicko_regression.py`

The most important tests. Reproduces the **worked numeric examples** from `Specification.md §12`:

- Glicko-1: team A (1500, 350) beats team B (1500, 350) once → A ≈ (1662, 290), B ≈ (1338, 290).
- Glicko-2: same scenario but with volatility. Tests the full update cycle including σ'.

If these tests pass, the core algorithms are correct.

#### `test_registry.py`

Tests entity initialization: default values, FIFA prior overrides, age-based σ adjustments, snapshot deep copy (modifying snapshot does not change registry).

#### `test_predict.py`

Tests `predict_home_E`: symmetry (equal ratings → E = 0.5), home advantage (adds to home team), correct behavior for both Glicko-1 and Glicko-2.

#### `test_loader.py`

Tests CSV loading (column names, date parsing, score mapping) and all three periodization modes. Verifies that `period_index` assignment is deterministic and the dataframe is correctly sorted.

#### `test_volatility_solver.py`

Tests the Illinois solver in isolation: convergence from a known initial state, fail-policy behavior (`"raise"` vs `"keep_sigma"`).

#### `test_invariants_and_solver.py`

Tests the system-level invariants: snapshot semantics, atomic period updates, neutral-venue ratings, deterministic chronology.

#### `test_metrics.py`

Tests `brier_score_expected` and `calibration_table` with known inputs and expected outputs.

#### `test_storage.py`

Tests output schema: required column ordering in `predictions.csv`, correct dtypes in `current_ratings.csv`, Parquet roundtrip for `ratings_history`.

#### `test_backtest_and_ablation.py`

Integration tests using a tiny synthetic dataset (2 matches, 2 teams). Verifies that `run_backtest()` returns the expected keys and `run_ablation()` returns a properly structured comparison table.

#### `test_player_mode.py`

Tests player-mode and hybrid-mode backtest: players are initialized, their ratings update, and the predictions are still computed using team ratings.

#### `test_player_weights.py`

Tests the position-weight normalization: weights sum to 1.0, position classification is correct, weights are applied in game construction.

#### `test_dominance.py`

Tests `compute_dominance_weight`: a dominant win yields ω > 1, a lucky win yields ω < 1, a draw yields ω = 1, missing stats yield ω = 1 (graceful fallback).

#### `test_tactical_wiring.py`

Tests that the tactical delta is applied at prediction time and the `tactical_delta_R` diagnostic column appears in the predictions DataFrame.

---

## 4. Architecture and Data Flow

### Layer Overview

```
┌─────────────────────────────────────────────────────────┐
│  Layer 1: Data Ingestion                                │
│  loader.py → periodization.py                           │
│  CSV → canonical DataFrame → sorted periods             │
└──────────────────┬──────────────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────────────┐
│  Layer 2: State Management                              │
│  registry.py                                            │
│  Lazy entity creation → snapshot copies                 │
└──────────────────┬──────────────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────────────┐
│  Layer 3: Pure Rating Algorithms                        │
│  glicko1.py / glicko2.py / volatility.py / predict.py  │
│  Functions only — no state, no I/O                      │
└──────────────────┬──────────────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────────────┐
│  Layer 4: Orchestration                                 │
│  backtest.py (run_backtest)                             │
│  Period loop: snapshot → predict → build games → update │
└──────────────────┬──────────────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────────────┐
│  Layer 5: Extensions (opt-in)                           │
│  extensions/*.py → injected at init / predict / update  │
└──────────────────┬──────────────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────────────┐
│  Layer 6: Evaluation & Output                           │
│  metrics.py / ablation.py / storage.py                  │
└─────────────────────────────────────────────────────────┘
```

### The Period Loop (Core Algorithm)

```
for each period t in [0, T-1]:

  # Step 1 — Snapshot
  snap = registry.snapshot()              # deep copy, ALL entities
  eff  = apply_inactivity_growth(snap, t) # inflate RD/φ for idle entities

  # Step 2 — Predictions (use ONLY eff, never live registry)
  for each match in period t:
    ΔR_tactical = tactical_rating_shift(match) if enabled else 0
    E_home = predict_home_E(eff[home], eff[away],
                            H + ΔR_tactical, config)
    record(match_id, E_home, S_home)

  # Step 3 — Build Game lists (use ONLY eff)
  games = {}
  for each match in period t:
    S_upd = mov_S_tilde(match) if mov_enabled else discrete S
    ω     = compute_dominance_weight(match) if dom_enabled else 1.0
    games[home_key].append(Game(opp=away, opp_R=eff[away].R,
                                opp_RD=eff[away].RD, S=S_upd, weight=ω))
    games[away_key].append(Game(opp=home, ..., S=1-S_upd, weight=ω))
    # player mode: also build player games

  # Step 4 — Compute updates (pure functions, take from eff)
  new_states = {}
  for entity, game_list in games.items():
    new_R, new_RD, new_sigma = glicko2_period_update(
        eff[entity], game_list, config, t)
    new_states[entity] = (new_R, new_RD, new_sigma)

  # Step 5 — Apply ALL updates simultaneously
  for entity, (R, RD, sigma) in new_states.items():
    registry.update(entity, R, RD, sigma, last_active=t)
```

### Extension Integration Points

| Extension | When it fires | What it touches |
|-----------|--------------|-----------------|
| FIFA priors | Entity first seen | `EntityState.R`, `EntityState.RD` at init |
| Age volatility | Entity first seen | `EntityState.sigma` at init |
| MOV | Game list construction | `Game.S` (update signal, not prediction) |
| Dominance | Game list construction | `Game.weight` (update weighting, not prediction) |
| Tactical | Prediction step | Effective home rating for that match only |
| Position weights | Player game construction | `Game.weight` per player |
| Market odds | Post-prediction | Diagnostic column in output CSV only |

---

## 5. Key Design Principles

### Principle 1: Snapshot Semantics

Before any prediction or update in period t, all entity states are frozen into a snapshot. All computations within period t read **only from this snapshot**. This prevents "within-period leakage" — where a team's updated rating after match 1 is wrongly used when predicting match 2 in the same period.

```python
# Correct (snapshot semantics)
snap = registry.snapshot()
E1 = predict_home_E(snap[team_a], snap[team_b], ...)
E2 = predict_home_E(snap[team_c], snap[team_d], ...)
update(team_a, ...), update(team_b, ...)  # after ALL predictions

# Wrong (no snapshot)
E1 = predict_home_E(registry[team_a], registry[team_b])
update(team_a, ...)  # team_a's rating is now different!
E2 = predict_home_E(...)  # uses updated team_a — this is leakage
```

### Principle 2: Neutral-Venue Ratings

Stored ratings `R` are always "neutral-venue" — they do not bake in any home advantage. Home advantage is added only in `predict_home_E()` and never persisted. Benefits:

- Ratings are directly comparable regardless of who was home/away.
- The home advantage effect can be ablated as a single scalar.
- Historical ratings reflect "true strength."

### Principle 3: Pure Functions for Rating Math

`glicko1_period_update()` and `glicko2_period_update()` are completely pure: they take values in, return values out. No global state, no I/O, no side effects. This makes them:

- Independently testable with numeric regression tests.
- Composable with any orchestration layer.
- Safe to call in parallel.

### Principle 4: Immutable Game Records

`Game` is a frozen dataclass that stores `opp_R` and `opp_RD` directly (snapshot values), not a reference to the opponent's mutable `EntityState`. If it stored a reference, the snapshot semantics would be undermined. This is enforced at the data-structure level.

### Principle 5: Deterministic Chronology

All matches are sorted by `(period_index, date, match_id)` using stable sort (mergesort). Given the same input CSV, the system always produces **bit-identical output**. This matters for reproducibility in a thesis context.

### Principle 6: V2 Extensions Don't Touch Baseline Code Paths

When all V2 flags are `False`, the code path is identical to V1 baseline. Extensions are injected at clean seam points (initialization, prediction, game list construction). Disabling all extensions and re-running produces the exact same result as running without any extension code present.

---

## 6. Mathematical Concepts Reference

### Glicko-1 Formulas

| Symbol | Formula | Meaning |
|--------|---------|---------|
| q | `ln(10) / 400 ≈ 0.005756` | Conversion constant |
| g(RD_j) | `1 / sqrt(1 + 3q²RD_j²/π²)` | Dampens influence of uncertain opponents |
| E_ij | `1 / (1 + 10^(-g(RD_j)×(R_i-R_j)/400))` | Expected score for i vs j |
| d² | `1 / (q² × Σ w_j × g(RD_j)² × E_ij×(1-E_ij))` | Fisher information precision |
| RD' | `sqrt(1 / (1/RD² + 1/d²))` | Updated deviation (always decreases after playing) |
| R' | `R + (q/(1/RD²+1/d²)) × Σ w_j × g(RD_j) × (S_j - E_ij)` | Updated rating |
| RD inactivity | `min(sqrt(RD² + c²×Δt), rd_max)` | Grows uncertainty during idle periods |

### Glicko-2 Formulas

| Symbol | Formula | Meaning |
|--------|---------|---------|
| μ | `(R - 1500) / scale` | Internal mean rating |
| φ | `RD / scale` | Internal deviation |
| g(φ_j) | `1 / sqrt(1 + 3φ_j²/π²)` | Dampening on internal scale |
| E_ij | `1 / (1 + exp(-g(φ_j)×(μ_i-μ_j)))` | Expected score on internal scale |
| v | `1 / (Σ w_j × g(φ_j)² × E_ij×(1-E_ij))` | Estimated performance variance |
| Δ | `v × Σ w_j × g(φ_j) × (S_j - E_ij)` | Estimated improvement |
| σ' | root of f(x) via Illinois | New volatility |
| φ* (active) | `sqrt(φ² + Δt × σ'²)` | Pre-update deviation with new volatility |
| φ* (inactive) | `sqrt(φ² + Δt × σ²)` | Pre-update deviation with old volatility |
| φ' | `1 / sqrt(1/φ*² + 1/v)` | Final deviation after incorporating evidence |
| μ' | `μ + φ'² × Σ w_j × g(φ_j) × (S_j - E_ij)` | Final rating |

### Volatility Solver

The objective function (find x such that f(x) = 0):
```
f(x) = [e^x × (Δ² - φ² - v - e^x)] / [2 × (φ² + v + e^x)²]
       - (x - a) / τ²

where a = ln(σ²)
```

Illinois algorithm produces `σ' = exp(A/2)` where A is the converged bracket endpoint.

### Extension Formulas

| Extension | Formula |
|-----------|---------|
| MOV S̃ | `1 / (1 + exp(-λ×(home_goals - away_goals)))` |
| Market E | `pH + 0.5×pD` |
| Market odds normalization | `p_k = (1/O_k) / Σ (1/O_j)` |
| FIFA R init | `fifa_F_center + fifa_gamma × (overall - 60)` |
| Age σ init | `max(1e-6, base_sigma + sigma_age_adj × (age - age_pivot))` |
| Position weight | `α_pos / Σ α_i` (normalized) |
| Tactical ΔR | `beta × (score_home - score_away)` |
| Dominance ω | `max(0.1, 1 + κ × sign(S - 0.5) × D)` |
| Dominance D | `w1×(poss/100-0.5) + w2×(shots_diff/total+1) + w3×(corners_diff/total+1)` |

---

## 7. Configuration Reference

### Minimal Valid Configs

**Glicko-2 team mode (simplest)**:
```python
cfg = GlickoConfig(rating_system="glicko2")
```

**Glicko-1 team mode** (requires `c`):
```python
cfg = GlickoConfig(rating_system="glicko1", c=50.0)
```

**Glicko-2 with MOV and home advantage**:
```python
cfg = GlickoConfig(
    rating_system="glicko2",
    home_advantage_R=50.0,
    mov_enabled=True,
    mov_lambda=0.7,
)
```

**Glicko-2 player mode with FIFA priors and position weights**:
```python
cfg = GlickoConfig(
    rating_system="glicko2",
    rating_mode="player",
    fifa_prior_enabled=True,
    position_weights_enabled=True,
)
```

### Validation Rules (will raise ValueError if violated)

| Rule | Why |
|------|-----|
| `c` must be set when `rating_system="glicko1"` | Glicko-1 requires the RD inflation constant |
| `initial_RD <= rd_max` | Initial deviation can't exceed the max cap |
| `position_weights_enabled` requires `rating_mode` to be `"player"` or `"hybrid"` | Position weights only make sense for player entities |
| All numeric params must be finite and positive (except `home_advantage_R`, `tactical_beta`) | Algorithmic correctness |

---

## 8. Testing Strategy

### Run All Tests

```bash
cd /home/trnmah/programming/thesis/demo/Glicko
python -m pytest tests/ -v
```

### Test Categories

**Regression tests** (most important) — test correctness of the core algorithms against known numeric values from the spec:
- `test_glicko_regression.py`

**Invariant tests** — test system-level properties (snapshot semantics, determinism, etc.):
- `test_invariants_and_solver.py`

**Component tests** — test individual modules in isolation:
- `test_registry.py`, `test_predict.py`, `test_loader.py`, `test_metrics.py`, `test_storage.py`, `test_volatility_solver.py`

**Integration tests** — test multiple modules working together:
- `test_backtest_and_ablation.py`, `test_player_mode.py`

**Extension tests** — test V2 features:
- `test_dominance.py`, `test_tactical_wiring.py`, `test_player_weights.py`

### What Makes a Test "Good" Here

- References a section of `Specification.md` (making the spec executable)
- Tests boundary conditions (no games, missing stats, player with no FIFA data)
- Checks invariants (E in [0,1], RD decreases after playing, weights sum to 1)

---

## 9. End-to-End Workflow

```
# 1. Load and prepare data
df = load_matches_csv("dataset/Premier_League_Match.csv")
# df has: match_id, date, season, stage, home_team_id, away_team_id,
#         home_goals, away_goals, S_home, S_away

# 2. Choose a configuration
cfg = GlickoConfig(
    rating_system="glicko2",
    period_mode="per_match",
    home_advantage_R=50.0,
    tau=0.5,
)

# 3. Run backtest (handles all period logic, predictions, updates)
result = run_backtest(df, cfg, output_dir="output/", return_predictions=True)

print(f"Brier score: {result['brier']:.4f}")     # e.g. 0.2310
print(f"Predictions: {result['n_predictions']}")  # e.g. 3040
# output/ now contains predictions.csv, current_ratings.csv, ratings_history.parquet

# 4. Run ablation to compare configurations
variants = {
    "no_home_adv": GlickoConfig(rating_system="glicko2", home_advantage_R=0.0),
    "with_mov":    GlickoConfig(rating_system="glicko2", mov_enabled=True),
    "tau_03":      GlickoConfig(rating_system="glicko2", tau=0.3),
}
comparison = run_ablation(df, cfg, variants, include_baseline=True)
print(comparison[["name", "brier", "delta_vs_baseline"]])
#            name    brier  delta_vs_baseline
# 0      baseline  0.2310              0.000
# 1      with_mov  0.2298             -0.001
# 2    no_home_adv 0.2341             +0.003
# 3        tau_03  0.2315             +0.001
```

---

## 10. Glossary

| Term | Definition |
|------|-----------|
| **Entity** | The thing being rated — a team (in team mode) or a player (in player mode). Identified by an `EntityKey = (type, id)`. |
| **Rating (R)** | Mean skill estimate. Default starting value: 1500. Neutral-venue (no home/away bias). |
| **Rating Deviation (RD / φ)** | Uncertainty about R. High RD = uncertain. Low RD = confident. Decreases after playing, increases during inactivity. |
| **Volatility (σ)** | Glicko-2 only. How erratically an entity's performance fluctuates. Updated each period. |
| **Expected Score (E)** | Model prediction. `E = P(win)×1 + P(draw)×0.5 + P(loss)×0`. Lives in [0,1]. E=0.5 means equal expected outcome. |
| **Rating Period** | The batch unit for updates. All matches in a period use a pre-period snapshot. Options: per match, per stage (≈10 matches), or weekly. |
| **Snapshot** | A deep copy of all entity states frozen at the start of a period. Used for all predictions and game construction within that period. Prevents leakage. |
| **Inactivity Growth** | RD/φ increases when an entity hasn't played. Represents growing uncertainty about their current strength. |
| **Brier Score** | Evaluation metric: `mean((S - E)²)`. Lower is better. Random predictor (E=0.5 always) ≈ 0.25. |
| **Calibration** | Does E=0.6 correspond to 60% home win rate? A calibrated model's predictions match observed frequencies. |
| **MOV** | Margin of Victory. Replaces {0, 0.5, 1} with a continuous score based on goal difference. Affects updates only. |
| **Dominance (ω)** | Confidence weight on a match result based on in-game stats. Upweights convincing results, downweights lucky ones. |
| **Home Advantage (H)** | Added to home team's effective rating at prediction time only. Never stored. |
| **Neutral-Venue** | Stored ratings assume no home/away bias. True skill estimate. |
| **Glicko-1** | The simpler algorithm. Tracks R and RD only. |
| **Glicko-2** | The full algorithm. Adds volatility σ. Converts to internal scale (μ, φ) for computation. |
| **Illinois Solver** | Root-finding algorithm (modified regula falsi) used to solve for σ' in Glicko-2. |
| **Ablation Study** | Systematic comparison of multiple model configurations to identify which features contribute to prediction accuracy. |
| **Rolling-Origin Backtest** | Evaluation method: for each match, predict using only past data. No look-ahead. |

---

*This guide reflects the current state of the project as of February 2026. Every component listed under `src/glicko/` is fully implemented and tested except `orchestrator.py` (placeholder), which is superseded by the orchestration logic inside `eval/backtest.py`.*
