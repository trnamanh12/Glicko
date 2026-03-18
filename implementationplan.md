# Implementation Plan — Glicko-1 & Glicko-2 for Football (Spec-aligned)

This document is the **concrete build plan** for implementing the system specified in `Specification.md` (Glicko-1 / Glicko-2, football match data, team & player modes, plus V2 extensions). It is intentionally detailed (module boundaries, function signatures, update ordering rules) so implementation is mechanical and testable.

**Non-negotiables from the spec** (read these as invariants you must preserve):

- Deterministic chronology: sort by **`(period_index, date, match_id)`**.
- Rating-period batch semantics: compute all expectations/aggregates from **pre-period snapshot**, then apply updates **simultaneously**.
- Inactivity handling:
  - Glicko-1: RD inflation via $c$ and $\Delta t$.
  - Glicko-2: $\phi^*(\Delta t)=\sqrt{\phi^2+\Delta t\,\sigma^2}$ for inactivity; if active, compute $\sigma'$ first and use it in $\phi^*$.
- Home advantage $H$ affects **predictions only** (stored ratings remain neutral-venue).
- Player mode weighting: split one match into multiple player-events without inflating information using weights $w_{ij}$.

---

## 0) Delivery targets

### V1 (baseline)
- Team mode: entities are `team_api_id`
- Rating system: Glicko-2 (default), with optional Glicko-1
- Periodization modes: `per_match`, `per_stage`, `weekly`
- Outputs: `predictions.csv` with at least `home_E`; `current_ratings.csv` and (recommended) `ratings_history.parquet`
- Evaluation: Brier score on expected score (discrete outcome)

### V2 (extensions)
Incrementally add (each behind a toggle):
- MOV update outcome (post-match only)
- Market odds benchmark (pre-match)
- Ordered-logit draw model for 1X2 probabilities (prediction-time only)
- FIFA priors, position weights, age volatility (player/hybrid only)
- Tactical covariate (pre-match)
- Dominance weighting (post-match only)
- Rolling-origin backtest + ablation table

---

## 1) Repository layout (proposed)

Create a Python package for the library and a thin CLI entry point.

```
Glicko/
  Specification.md
  implementationplan.md
  data/
  output/
  src/
    glicko/
      __init__.py
      config.py
      types.py
      data/
        __init__.py
        loader.py
      core/
        __init__.py
        registry.py
        periodization.py
        glicko1.py
        glicko2.py
        volatility.py
        predict.py
        orchestrator.py
      eval/
        __init__.py
        metrics.py
        backtest.py
        ablation.py
      io/
        __init__.py
        storage.py
      extensions/
        __init__.py
        mov.py
        market.py
        draw_model.py
        fifa.py
        positions.py
        age.py
        tactical.py
        dominance.py
  tests/
    test_loader.py
    test_periodization.py
    test_glicko1_regression.py
    test_glicko2_regression.py
    test_volatility_solver.py
    test_player_weights.py
    test_market_odds.py
  main.py
  requirements.txt
  README.md
```

**Rationale:**
- `core/` is the spec-faithful rating engine.
- `extensions/` are pure, opt-in helpers; update-time extensions must not affect predictions.
- `eval/` contains backtesting and metrics.

---

## 2) Configuration contract (`src/glicko/config.py`)

Use a single dataclass config with strict validation.

### 2.1 Types

- `rating_system`: `"glicko1" | "glicko2"`
- `rating_mode`: `"team" | "player" | "hybrid"`
- `period_mode`: `"per_match" | "per_stage" | "weekly"`

### 2.2 Required config fields

Core:
- `initial_R: float = 1500.0`
- `initial_RD: float = 350.0`
- `rd_max: float = 350.0` (cap for Glicko-1; optional cap after Glicko-2 conversion)
- `home_advantage_R: float = 0.0`

Glicko-1:
- `q: float` computed as `ln(10)/400`
- `c: float` RD inflation constant (calibrated; see spec §4.2)

Glicko-2:
- `scale: float = 173.7178`
- `initial_sigma: float = 0.06`
- `tau: float` (e.g. 0.5)
- solver params: `epsilon`, `max_iter`
- `volatility_fail_policy: "raise" | "keep_sigma"` (recommended default: `raise` in tests; `keep_sigma` in production runs)

V2 toggles:
- `mov_enabled`, `mov_lambda`
- `draw_model: "none" | "ordered_logit" | "empirical_gap" | "market_gap" | "davidson"`
- `ordered_logit_min_matches`, `ordered_logit_refit_mode`, `ordered_logit_window_periods`, `ordered_logit_l2`
- `market_benchmark_enabled`, `market_bookmakers`
- `fifa_prior_enabled`, `fifa_gamma`, `fifa_F_center`, `fifa_initial_RD`
- `position_weights_enabled`, `position_alpha_*`
- `age_volatility_enabled`, `sigma_age_adj`, `age_pivot`
- `tactical_covariate_enabled`, `tactical_beta`
- `dominance_weighting_enabled`, `dominance_kappa`, `dominance_w1/w2/w3`

### 2.3 Validation rules
- `tau > 0`, `initial_sigma > 0`, `initial_RD > 0`
- if `rating_system == "glicko1"`, ensure `c` is set
- if `position_weights_enabled`, require player mode (or hybrid)

---

## 3) Data model (`src/glicko/types.py`)

Use small dataclasses so internals are type-safe.

### 3.1 Entity keys

```text
EntityType = Literal["team", "player"]
EntityKey = tuple[EntityType, int]
```

### 3.2 Entity state

Fields (always present; some unused depending on system):
- `R: float` external rating
- `RD: float` external deviation
- `sigma: float` (Glicko-2)
- `last_active_period: int` (period_index of last activity)

### 3.3 Game record (per-entity within a rating period)

A `Game` should carry opponent *snapshot* state and the outcome term used in updates.

Fields:
- `opp_key: EntityKey` (for debugging/auditing)
- `opp_R: float`
- `opp_RD: float`
- `S: float` (update score term; may be discrete S or MOV S̃)
- `weight: float` (player weights and dominance weights multiply here)

---

## 4) Data loading and normalization (`src/glicko/data/loader.py`)

### 4.1 Canonical match record

Load `data/Premier_League_Match.csv` and normalize to:
- `match_id` ← `match_api_id` (int)
- `date` parsed to timezone-naive pandas datetime
- `season` string
- `stage` int
- `home_team_id` ← `home_team_api_id` (int)
- `away_team_id` ← `away_team_api_id` (int)
- `home_goals` ← `home_team_goal` (int)
- `away_goals` ← `away_team_goal` (int)
- derived `S_home` (discrete) and `S_away = 1 - S_home`

### 4.2 Functions (signatures)

- `load_matches_csv(path: str) -> pd.DataFrame`
- `derive_S_discrete(home_goals: int, away_goals: int) -> float`
- `extract_lineup_ids(row: pd.Series, side: Literal["home","away"]) -> list[int]`
  - Must handle floats like `30726.0`, NaNs, and deduplicate within a team.

### 4.3 Deterministic ordering and periodization

Implement periodization in `src/glicko/core/periodization.py`:

- `compute_period_key(df: pd.DataFrame, mode: PeriodMode) -> pd.Series`
  - `per_match`: key can be `match_id`
  - `per_stage`: `(season, stage)`
  - `weekly`: `(iso_year, iso_week)` from match date

- `assign_period_index(df: pd.DataFrame, period_key_col: str = "period_key") -> pd.DataFrame`
  - Build a table of unique `period_key` values.
  - For each period_key, compute `min_date` within that period.
  - Sort unique periods by `(min_date, period_key)`.
  - Map to `period_index = 0..T-1`.

Finally enforce spec sort:
- `df.sort_values(["period_index", "date", "match_id"], kind="mergesort")`

**Note:** use stable sort (`mergesort`) to keep ordering deterministic.

### 4.4 Loader verification tests
- `match_id` unique
- all dates parse
- no negative goals
- sorted order is correct and stable

---

## 5) Entity registry & initialization (`src/glicko/core/registry.py`)

### 5.1 Registry responsibilities
- Single source of truth for all entity states.
- Lazy initialization on first appearance.
- Optional initialization hooks for V2 player priors.

### 5.2 Key APIs (signatures)

- `class EntityRegistry:`
  - `get_or_create(key: EntityKey, *, match_date: pd.Timestamp | None = None) -> EntityState`
  - `get(key: EntityKey) -> EntityState`
  - `keys() -> Iterable[EntityKey]`

- `snapshot(keys: Iterable[EntityKey]) -> dict[EntityKey, EntityState]`
  - Returns deep copies to guarantee snapshot immutability.

### 5.3 Initialization policy
- Team entities: always `initial_R, initial_RD, initial_sigma`.
- Player entities (if enabled):
  - FIFA prior for `R` and lower `RD` (spec V2 Ext 3)
  - age-based sigma/RD adjustment (spec V2 Ext 7)

**Performance note:** FIFA and tactical lookups must be “as-of” and cached (see §13).

---

## 6) Glicko-1 engine (`src/glicko/core/glicko1.py`)

Implement exactly spec §5.

### 6.1 Functions
- `g_rd(rd_j: float, q: float) -> float`
- `E_glicko1(R_i: float, R_j: float, RD_j: float, q: float) -> float`
- `inflate_rd_glicko1(RD: float, c: float, dt: int, rd_max: float) -> float`
- `glicko1_period_update(
    self_state: EntityState,
    games: list[Game],
    q: float,
) -> tuple[float, float]` returning `(R_new, RD_new)`

### 6.2 Weighting
In the $d^2$ sum and rating delta sum, multiply each opponent contribution by `game.weight`.

### 6.3 Regression test
Reproduce spec §12.1 (winner/loser values) to tight tolerance.

---

## 7) Glicko-2 engine (`src/glicko/core/glicko2.py` + `volatility.py`)

Implement exactly spec §6.

### 7.1 Conversion
- `to_mu_phi(R: float, RD: float, s: float) -> tuple[float, float]`
- `to_R_RD(mu: float, phi: float, s: float) -> tuple[float, float]`

### 7.2 Helpers
- `g_phi(phi_j: float) -> float`
- `E_glicko2(mu_i: float, mu_j: float, phi_j: float) -> float`

### 7.3 Weighted v and Δ
- `compute_v(mu_i: float, games_internal: list[tuple[mu_j, phi_j, S, w]]) -> float`
- `compute_delta(mu_i: float, v: float, games_internal: ...) -> float`

### 7.4 Volatility solver (`src/glicko/core/volatility.py`)

Implement Illinois/regula falsi bracketing as spec §6.6.

Key API:
- `solve_sigma_prime(
    *, sigma: float, phi: float, v: float, delta: float,
    tau: float, epsilon: float, max_iter: int,
    fail_policy: Literal["raise","keep_sigma"],
) -> float`

Requirements:
- Bracket selection exactly as spec.
- If not converged:
  - `raise` in dev/tests; or
  - return original sigma and log warning.

### 7.5 Period update
- `glicko2_period_update(
    self_state: EntityState,
    games: list[Game],
    *, s: float, tau: float, epsilon: float, max_iter: int,
    fail_policy: ..., current_period: int,
) -> tuple[float, float, float]` returning `(R_new, RD_new, sigma_new)`

Rules:
- If no games: inactivity growth only: $\phi^*(dt)=\sqrt{\phi^2+dt\sigma^2}$.
- If games:
  - compute v, Δ
  - compute $\sigma'$
  - compute $\phi^*=\sqrt{\phi^2+\sigma'^2}$
  - update $\phi'$ and $\mu'$ using weighted sum

### 7.6 Regression test
Reproduce spec §12.2 values.

---

## 8) Prediction layer (`src/glicko/core/predict.py`)

### 8.1 Required output
- Always output `home_E` (expected score for the home side).

### 8.2 Home advantage
Apply `home_advantage_R = H` as a **shift inside expectation only**:

- Team mode:
  - Use `(R_home + H) - R_away` when computing expected score.
- Player mode:
  - still output match-level `home_E` based on team snapshots (recommended baseline).

### 8.3 API
- `predict_home_E(
    *, rating_system: ..., home_state: EntityState, away_state: EntityState,
    home_advantage_R: float, config: GlickoConfig,
) -> float`

### 8.4 Ordered-logit draw model (prediction-time only)

Implement the draw model as a separate extension on top of the existing scalar predictor.

Recommended latent score:

$$
\eta_t = \beta \cdot \operatorname{logit}\!\left(\operatorname{clip}(home\_E\_{\text{scalar},t}, \varepsilon, 1-\varepsilon)\right)
$$

with ordered-logit probabilities:

$$
P(A)=\sigma(\theta_1-\eta_t),\quad
P(D)=\sigma(\theta_2-\eta_t)-\sigma(\theta_1-\eta_t),\quad
P(H)=1-\sigma(\theta_2-\eta_t)
$$

Key implementation rule:
- `home_E_scalar` is the scalar pre-match expectation produced by the existing prediction stack before any draw model.
- Final exported `home_E` must be recomputed from the 1X2 probabilities as `P(H) + 0.5 * P(D)`.
- This layer must never feed back into rating updates.

Suggested APIs in `src/glicko/extensions/draw_model.py`:
- `ordered_logit_probs(eta: np.ndarray | float, theta1: float, theta2: float) -> tuple[...]`
- `fit_ordered_logit(eta: np.ndarray, y: np.ndarray, *, l2: float) -> OrderedLogitParams`
- `rps_1x2(p_home: np.ndarray, p_draw: np.ndarray, p_away: np.ndarray, y: np.ndarray) -> float`

Suggested small dataclass:
- `OrderedLogitParams(theta1: float, theta2: float, beta: float, n_fit: int)`

---

## 9) Period processing & orchestration (`src/glicko/core/orchestrator.py`)

This is the core “golden path” (spec §11.2). The single most important correctness property is the **pre-period snapshot** and **simultaneous updates**.

### 9.1 High-level API
- `run_pipeline(matches_df: pd.DataFrame, config: GlickoConfig) -> tuple[pd.DataFrame, EntityRegistry, list[dict]]`
  - returns predictions DF, registry, history rows (optional)

### 9.2 Period loop responsibilities
For each period `t`:

1) Identify participants for this period.
2) Apply inactivity growth:
   - Glicko-1: inflate RD for entities with `dt>0` (safe for all entities)
   - Glicko-2: apply phi growth **only for entities not in participants** (inactive for dt>0)
3) Compute the set of entity keys needed for this period (participants + any opponents used by game building).
4) Snapshot only that set.
5) For each match in the period:
   - compute `home_E` using snapshot and store prediction row
6) Build `games_by_entity` from period matches using snapshot.
7) Compute per-entity updates from snapshot; apply to registry **simultaneously**.
8) Set `last_active_period = t` for entities with games in this period.

### 9.3 Building games (`build_games`)
Implement in `orchestrator.py` or `types.py` helpers.

- `build_games_team_mode(events_t: pd.DataFrame, snapshot: dict[EntityKey, EntityState], config: GlickoConfig) -> dict[EntityKey, list[Game]]`

- `build_games_player_mode_optionA(...) -> dict[EntityKey, list[Game]]`
  - player vs opponent TEAM aggregate rating
  - base weights sum to 1 per team per match

### 9.4 Outcome term used for update
- Evaluate always uses discrete `S_home` from goals.
- Update may use:
  - discrete S (V1)
  - MOV S̃ (V2) if enabled (post-match only)

Implement:
- `update_score_home(row, config) -> float` returning S used for rating update.

### 9.5 Update-time-only extensions (no leakage)
Dominance and MOV depend on post-match stats/goals → must affect **only** update score or game weights.

---

## 10) I/O & storage (`src/glicko/io/storage.py`)

### 10.1 Outputs
- `predictions.csv` required fields (spec §9.3):
  - `match_id`, `date`, `season`, `stage`, `home_team_id`, `away_team_id`, `home_E`
  - recommended: `S_home` (actual), `period_index`

- `current_ratings.csv` (spec §9.1):
  - `entity_type`, `entity_id`, `R`, `RD`, `sigma`, `last_active_period`

- `ratings_history.parquet` (recommended, spec §9.2)

### 10.2 APIs
- `write_predictions(df: pd.DataFrame, path: str) -> None`
- `write_current_ratings(registry: EntityRegistry, path: str) -> None`
- `write_ratings_history(rows: list[dict], path: str) -> None`

---

## 11) Evaluation (`src/glicko/eval/metrics.py`)

### 11.1 Brier score (required)
- `brier_score_expected(S: np.ndarray, E: np.ndarray) -> float`

Where `S` is discrete $\in \{0,0.5,1\}$ and `E` is predicted `home_E`.

### 11.2 Calibration summary (recommended)
- `calibration_table(pred_df: pd.DataFrame, bins: int = 10) -> pd.DataFrame`

### 11.3 Optional metrics
- multiclass log loss only if you implement an explicit draw model (spec §7.2)
- Ranked Probability Score (RPS) for ordered outcomes `{away, draw, home}`
- per-class calibration summaries for `home_win_prob`, `draw_prob`, `away_win_prob`

---

## 12) Backtesting & ablations (`src/glicko/eval/backtest.py`, `ablation.py`)

### 12.1 Rolling-origin backtest
Implement `run_backtest(matches_df, config) -> dict` that:
- runs the full chronological pipeline
- accumulates Brier score online (predict → score → update)
- returns metric summary and paths to artifacts (optional)

Ordered-logit fitting rule:
- At the start of period `t`, fit or refresh ordered-logit parameters using only periods `< t`.
- Freeze those parameters for all predictions in period `t`.
- Use a minimum-history threshold (`ordered_logit_min_matches`) before fitting; before that, export only scalar `home_E` or a fallback symmetric prior.

### 12.2 Ablation runner
Implement:
- `run_ablation(matches_df, base_config, configs: dict[str, GlickoConfig]) -> pd.DataFrame`

Suggested ablations:
- baseline (V1)
- baseline + MOV
- baseline + market benchmark (benchmark doesn’t change ratings, but adds columns)
- baseline + dominance
- all enabled

---

## 13) V2 extensions (hook design)

All extensions must be implemented so they can be toggled independently.

### 13.1 MOV (`src/glicko/extensions/mov.py`)
- `mov_S_tilde(home_goals: int, away_goals: int, lambda_: float) -> float`
- Used only inside update score calculation.

### 13.2 Market odds (`src/glicko/extensions/market.py`)
- `odds_to_probs(odds_H: float, odds_D: float, odds_A: float) -> tuple[float,float,float]`
- `consensus_market_probs(row: pd.Series, bookmakers: list[str]) -> tuple[float,float,float] | (nan,nan,nan)`
- `market_expected_score(pH: float, pD: float) -> float`

Usage:
- Always safe as a benchmark (pre-match).
- Optional ensemble is allowed but should be clearly separated from “pure Glicko” outputs.

### 13.3 Draw model (`src/glicko/extensions/draw_model.py`)

Implement draw-model logic as an optional extension module, not inside the core Glicko update code.

Responsibilities:
- Convert scalar `home_E_scalar` into 1X2 probabilities when `draw_model == "ordered_logit"`.
- Fit parameters chronologically with no leakage.
- Support `expanding` or `rolling` refit windows.
- Return diagnostics that can be written to `predictions.csv`.

Recommended fitting protocol:
1. Build a training table from already-scored historical matches with columns:
   - `period_index`
   - `home_E_scalar`
   - `y_ordinal` encoded as `0=away`, `1=draw`, `2=home`
2. Transform `home_E_scalar` to `eta_base = logit(clip(home_E_scalar, eps, 1-eps))`.
3. Fit `beta, theta1, theta2` by penalized negative log likelihood.
4. Warm-start each refit from the previous period’s parameters.
5. Constrain `theta1 < theta2` via a center-width parameterization or equivalent.

Important guardrails:
- Do not use current-period outcomes when fitting parameters for that period.
- Do not let market probabilities become the primary training target for the ordered-logit RQ4 path.
- If fitting fails, fall back cleanly to scalar `home_E` and record the fallback in diagnostics/logging.

### 13.4 FIFA priors (`src/glicko/extensions/fifa.py`)
Implement an **as-of** lookup:
- Load and sort attributes by `(player_api_id, date)`.
- Keep an index/pointer per player as matches progress.

API:
- `class PlayerAttributesLookup:`
  - `get_overall_rating(player_id: int, match_date: pd.Timestamp) -> int | None`

### 13.5 Position weights (`src/glicko/extensions/positions.py`)
- `classify_position(y: int) -> Literal["GK","DEF","MID","FWD"]`
- `compute_position_weights(row, side, config) -> dict[player_id, weight]` with normalized sum 1.

### 13.6 Age volatility (`src/glicko/extensions/age.py`)
- `age_years(birthday: Timestamp, match_date: Timestamp) -> float`
- `age_adjusted_sigma(...) -> float` (Glicko-2)
- `age_adjusted_RD(...) -> float` (Glicko-1)

### 13.7 Tactical covariate (`src/glicko/extensions/tactical.py`)
Implement team attributes as-of lookup and compute adjustment used **only in prediction**.

### 13.8 Dominance weighting (`src/glicko/extensions/dominance.py`)
Compute dominance index and result-confidence weight $\omega$ used **only for update weights**.

---

## 14) Test plan (required)

### 14.1 Regression tests (hard requirements)
- Glicko-1 worked example (§12.1)
- Glicko-2 worked example (§12.2)

### 14.2 Solver tests
- Volatility solver converges in normal cases
- If forced non-convergence (synthetic), obey fail policy

### 14.3 Loader/ordering tests
- Periodization keys
- Sorting by `(period_index, date, match_id)`

### 14.4 Player weighting tests
- float IDs parse correctly
- weights sum to 1 per side per match

---

## 15) Performance plan

Baseline target: handle ~3,040 matches comfortably.

Guidelines:
- Avoid per-row heavy pandas operations in inner loops.
- Convert matches to lightweight row dicts/tuples for the hot path if needed.
- Use cached as-of lookups for Player/Team attributes.

Player mode can create many events. Keep it efficient by:
- snapshotting only period-needed entities
- using simple Python lists and dicts for `games_by_entity`

---

## 16) Implementation order (build sequence)

Implement in the following order to keep the system always runnable:

1) Scaffolding + config + types
2) Loader + periodization + ordering tests
3) Entity registry + snapshot machinery
4) Glicko-1 engine + §12.1 test
5) Glicko-2 conversion + solver + §12.2 test
6) Orchestrator (team mode only) + `predictions.csv`
7) Storage writers + Brier evaluation
8) Player mode + weighting
9) Market benchmark columns
10) Ordered-logit draw model + 1X2 metrics
11) MOV update outcome
12) Remaining V2 extensions one-by-one
13) Rolling-origin backtest + ablation table

---

## 17) Ordered-logit implementation sequence

Implement the draw model in the following sub-steps:

1. Add config fields and validation for `draw_model`, `ordered_logit_*`.
2. Add `src/glicko/extensions/draw_model.py` with pure probability and fitting helpers.
3. In `run_backtest()`, compute and store `home_E_scalar` before any draw model.
4. Add a historical calibration buffer keyed by past periods only.
5. At each period boundary, refit ordered-logit params if enough history exists.
6. Export `home_win_prob`, `draw_prob`, `away_win_prob`, and recomputed `home_E`.
7. Add multiclass log loss, RPS, and per-class calibration summaries.
8. Add tests for no leakage, probability normalization, monotonicity, and fallback behavior.

---

## 18) CLI (`main.py`) minimal contract

Provide a CLI that can:
- choose config (or accept flags)
- run pipeline and write outputs
- optionally run ablations

Suggested options:
- `--rating-system glicko2|glicko1`
- `--rating-mode team|player|hybrid`
- `--period-mode per_match|per_stage|weekly`
- `--input data/Premier_League_Match.csv`
- `--output output/`
- toggles for V2

---

## 19) Acceptance criteria (definition of done)

V1 done when:
- All regression tests match spec §12.1 and §12.2
- Pipeline runs end-to-end producing `predictions.csv` and `current_ratings.csv`
- Ordering is deterministic and snapshot semantics are correct

V2 extensions done when:
- Each extension can be toggled independently
- Ablation runner produces a table of Brier scores and deltas
- No extension violates “no leakage” constraints (update-only vs prediction-only)
- Ordered-logit draw model improves or at least meaningfully evaluates 1X2 quality via log loss/RPS without corrupting scalar `home_E`
