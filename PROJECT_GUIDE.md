# Complete Project Guide — Glicko Football Rating System

This is the main onboarding document for the repository as it exists today.
It is written for a newcomer who wants to understand:

- what code actually runs
- what structures produce the model's behavior
- how the modules connect
- what each file is for
- what to read first

If you only read one guide after the spec, read this one.

---

## 1. Repository Truth Order

When two documents disagree, use this order:

1. `Specification.md`
2. tests under `tests/`
3. `research.md`
4. `PROJECT_GUIDE.md`
5. `implementationplan.md`
6. source code under `src/glicko/`
7. `README.md`

This order comes from `AGENTS.md` and matters. The repository is spec-first, not README-first.

Two immediate consequences:

- `src/glicko/eval/backtest.py::run_backtest` is the live orchestration entry point.
- `src/glicko/core/orchestrator.py` is still a placeholder and must not be treated as the production pipeline.

---

## 2. What This Repository Is

This repository is a deterministic football rating and forecasting system built around:

- Glicko-1
- Glicko-2
- team ratings
- player ratings
- hybrid team+player experiments
- rolling chronological backtesting
- thesis extensions such as form, team-specific home advantage, tactical covariates, margin of victory, dominance weighting, FIFA priors, and ordered-logit draw calibration

The core job of the codebase is:

1. load historical Premier League matches
2. turn them into a canonical match table
3. group matches into rating periods
4. predict each period from pre-period information only
5. update ratings simultaneously after the period closes
6. evaluate the predictions
7. optionally write stable artifacts

The repository is not a multi-agent runtime product. The "agents" in `AGENTS.md` are contributor roles, not software components.

---

## 3. What Actually Runs Today

### Live path

The live evaluation path is:

`load_matches_csv()` -> `run_backtest()` -> metrics/storage/ablation

### Important current facts

- Production orchestration lives in `src/glicko/eval/backtest.py`.
- `run_ablation()` in `src/glicko/eval/ablation.py` runs multiple configs by repeatedly calling `run_backtest()`.
- `main.py` is still a thin placeholder CLI; it validates config and prints status, but it is not the main research entry point.
- `src/glicko/core/orchestrator.py` is a placeholder.
- `draw_model` supports several enum values in config, but only `"none"` and `"ordered_logit"` are implemented end-to-end in `run_backtest()`.
- Stored ratings remain neutral-venue. Home advantage and related shifts are prediction-time only.

### One-screen execution graph

```text
dataset/Premier_League_Match.csv
        |
        v
src/glicko/data/loader.py
        |
        v
src/glicko/core/periodization.py
        |
        v
src/glicko/eval/backtest.py::run_backtest
        |
        +--> src/glicko/core/registry.py
        +--> src/glicko/core/predict.py
        +--> src/glicko/core/glicko1.py
        +--> src/glicko/core/glicko2.py
        +--> src/glicko/core/volatility.py
        +--> src/glicko/extensions/*.py
        +--> src/glicko/eval/metrics.py
        +--> src/glicko/io/storage.py
```

That graph is the real architecture to keep in your head while reading the code.

---

## 4. The Structures That Produce the Model's Behavior

When asking "what structures produce these results?", the answer is not one file. It is a small network of data structures and pure functions.

### 4.1 `GlickoConfig` controls all behavior

**File:** `src/glicko/config.py`

`GlickoConfig` is the configuration contract for the whole pipeline.

It decides:

- which rating system runs: `glicko1` or `glicko2`
- what gets rated: `team`, `player`, or `hybrid`
- how matches are batched: `per_match`, `per_stage`, `weekly`
- which extensions are enabled
- how invalid combinations are rejected

If you want to know why a behavior exists, first check whether it is gated by `GlickoConfig`.

### 4.2 `EntityKey`, `EntityState`, and `Game` are the core contracts

**File:** `src/glicko/types.py`

These three types are the structural backbone of the system.

#### `EntityKey`

```python
EntityKey = tuple[Literal["team", "player"], int]
```

This is how every rated object is identified.

Examples:

- `("team", 8455)`
- `("player", 30829)`

#### `EntityState`

```python
EntityState(R, RD, sigma, last_active_period, last_active_date)
```

This is the full persistent rating state of one entity:

- `R`: mean rating
- `RD`: rating deviation, meaning uncertainty
- `sigma`: volatility for Glicko-2
- `last_active_period`: last period in which the entity played
- `last_active_date`: calendar date of the entity's most recent match

This structure produces several visible behaviors:

- ratings move after wins/losses because `R` changes
- uncertainty expands after inactivity because `RD` depends on the stored last-activity markers
- Glicko-2 reacts differently to unstable teams because `sigma` changes

#### `Game`

```python
Game(opp_key, opp_R, opp_RD, S, weight)
```

A `Game` stores one update term from one entity's perspective.

The most important design choice is that `opp_R` and `opp_RD` are copied from the pre-period snapshot, not read live from the registry later. That is how the code enforces no within-period leakage.

### 4.3 `EntityRegistry` is the mutable state container

**File:** `src/glicko/core/registry.py`

The registry owns the current live state for all entities.

It is responsible for:

- lazy initialization of teams and players
- player initialization through FIFA and age lookups when enabled
- snapshot creation via `snapshot()`
- structural shocks via `apply_structural_shock()`

Behavior created by the registry:

- new teams/players appear only when first seen
- first-seen entities do not accumulate fake inactivity before their first period
- season and mid-season shocks can move team states without touching players

### 4.4 `OrderedLogitParams`, `FormTracker`, and `TeamHomeAdvantageTracker` are side-state structures

These structures are not part of the persistent registry rating state, but they still produce visible prediction behavior.

#### `OrderedLogitParams`

**File:** `src/glicko/extensions/draw_model.py`

This dataclass stores fitted ordered-logit parameters:

- `theta1`
- `theta2`
- `beta`
- `n_fit`

It transforms scalar `home_E` into 1X2 probabilities.

#### `FormTracker`

**File:** `src/glicko/extensions/form.py`

This stores short-term momentum outside the rating registry.

It affects prediction only. It does not change stored `R`, `RD`, or `sigma`.

#### `TeamHomeAdvantageTracker`

**File:** `src/glicko/extensions/team_home_advantage.py`

This stores team-specific venue effects as a separate EWMA process.

It affects prediction only. It does not change stored neutral-venue ratings.

### 4.5 Lookup structures provide as-of historical context

These modules create time-aware side information:

- `PlayerAttributesLookup` in `src/glicko/extensions/fifa.py`
- `PlayerLookup` in `src/glicko/extensions/age.py`
- `TacticalLookup` in `src/glicko/extensions/tactical.py`

These structures answer questions like:

- what was this player's latest FIFA overall before this match date?
- how old was this player on this date?
- what was this team's latest tactical profile before this match date?

They are all as-of lookups, which is critical for leakage prevention.

---

## 5. The Behavioral Pipeline: How Results Are Actually Produced

The most important file in the repository is:

- `src/glicko/eval/backtest.py`

`run_backtest()` is the live pipeline. Read it as the master script that wires everything together.

### Step 1. Validate the runtime mode

`run_backtest()` immediately checks:

- required columns exist
- `draw_model` is supported at runtime
- canonical dtypes are enforced

This is the first place where planned-vs-implemented behavior is filtered.

### Step 2. Enforce deterministic chronology

`_ensure_periodization()` ensures:

- `period_key`
- `period_index`
- stable sort by `("period_index", "date", "match_id")`

This is one of the most important invariants in the repo.

### Step 3. Build optional lookups and trackers

Depending on config, `run_backtest()` may build:

- `TacticalLookup`
- `PlayerAttributesLookup`
- `PlayerLookup`
- `FormTracker`
- `TeamHomeAdvantageTracker`

These are optional edges in the architecture graph.

### Step 4. Create the registry

`EntityRegistry` becomes the single mutable state store for the whole backtest.

At this point, the repository has:

- config
- canonical matches
- chronology
- optional lookup layers
- live entity state container

### Step 5. Loop over rating periods

For each period `t`, the pipeline does the following in order.

#### 5.1 Fit the draw model using history from earlier periods only

If `draw_model == "ordered_logit"`, `_draw_history_arrays()` collects only prior chronological history and `fit_ordered_logit()` may refit the parameters.

This is how 1X2 probabilities are generated without future leakage.

#### 5.2 Ensure required team entities exist

Teams appearing for the first time are initialized and stamped with the current period and match date as their first activity markers.

#### 5.3 Handle season-boundary side processes

Depending on config:

- form can reset on season change
- structural shocks can be applied at season or mid-season boundaries

#### 5.4 Snapshot the registry

```text
base_snapshot = registry.snapshot()
eff_snapshot = inactivity-adjusted copy of base_snapshot
```

This is the key design pattern of the entire system.

`base_snapshot` is the raw stored state.

`eff_snapshot` is the state actually used for predictions and opponents in the current period after applying inactivity growth.

By default, the inactivity mapping is break-aware and calendar-based:

```text
dt_eff = max(0, (days_since_last_match - 7) / 7)
```

#### 5.5 Predict every match in the period from snapshot values only

For each match, the code:

1. finds `h_eff` and `a_eff`
2. computes any tactical shift
3. computes any team-specific home advantage
4. calls `predict_home_E()`
5. optionally adds form
6. optionally maps scalar `home_E` to 1X2 via ordered logit
7. optionally computes market benchmark columns

The prediction rows written here later become:

- the prediction dataframe
- evaluation inputs
- optional `predictions.csv`

#### 5.6 Update prediction-only trackers

After the prediction is recorded:

- `TeamHomeAdvantageTracker` updates from the home residual
- `FormTracker` updates from the standardized residual

These updates happen online, but they do not modify stored team ratings.

#### 5.7 Build update-time `Game` objects

The same match now becomes one or more `Game` objects for rating updates.

What gets built depends on `rating_mode`:

- `team`: home team game + away team game
- `player`: player games only
- `hybrid`: both team games and player games

Optional update-time modifications:

- `mov_S_tilde()` can replace discrete `S` with continuous MOV `S_tilde`
- `compute_dominance_weight()` can scale the update weight
- `compute_position_weights()` can split player-side information across positions

#### 5.8 Apply simultaneous updates

Only after all games for the period have been built does the code compute new states.

This uses:

- `glicko1_period_update()` for Glicko-1
- `glicko2_period_update()` for Glicko-2

Then the updates are written back to the registry simultaneously.

No match inside the same period can update the registry before the next match in that period is predicted. That is the core chronological guarantee.

### Step 6. Compute metrics and optional artifacts

After all periods are complete:

- predictions are converted to a dataframe
- `brier_score_expected()` is always computed
- 1X2 log loss and RPS are computed when ordered-logit outputs exist
- optional artifacts are written through `src/glicko/io/storage.py`

---

## 6. Behavior-to-Module Map

If you observe a behavior in the outputs, use this table to find the code that caused it.

| Behavior you observe | Main structures/modules responsible |
|---|---|
| Ratings increase after wins and decrease after losses | `src/glicko/core/glicko1.py`, `src/glicko/core/glicko2.py`, `src/glicko/types.py::Game` |
| Uncertainty increases after inactivity | `src/glicko/eval/backtest.py::_effective_state_for_period`, `src/glicko/core/glicko1.py::inflate_rd_glicko1`, `src/glicko/core/glicko2.py::glicko2_period_update` |
| Predictions inside a period do not leak from earlier matches in that same period | `EntityRegistry.snapshot()`, `base_snapshot`, `eff_snapshot`, simultaneous update logic in `run_backtest()` |
| Home advantage shifts predictions but not stored ratings | `src/glicko/core/predict.py`, `home_advantage_R`, `src/glicko/extensions/team_home_advantage.py` |
| Team-specific home effects emerge over time | `TeamHomeAdvantageTracker` plus its update calls inside `run_backtest()` |
| Momentum/form changes later predictions | `src/glicko/extensions/form.py` plus prediction-time form delta inside `run_backtest()` |
| Ordered-logit 1X2 probabilities appear | `src/glicko/extensions/draw_model.py` plus draw-model wiring in `run_backtest()` |
| Market benchmark columns appear | `src/glicko/extensions/market.py` |
| Player ratings use team strength as opponent aggregate | `_build_player_games()` in `src/glicko/eval/backtest.py` |
| Player matches do not overcount information | `weight` on `Game`, uniform or `compute_position_weights()` normalized to 1 per side |
| Big wins affect updates more strongly | `src/glicko/extensions/mov.py` |
| Convincing or lucky wins change update weight | `src/glicko/extensions/dominance.py` |
| Team ratings jump or uncertainty spikes at season boundaries | `EntityRegistry.apply_structural_shock()` wired from `run_backtest()` |
| Predictions and ratings are written to deterministic schemas | `src/glicko/io/storage.py` |

---

## 7. Prediction-Time vs Update-Time vs Initialization-Time

A newcomer should understand this separation before changing anything.

| Feature | Files | When it acts | Changes stored ratings directly? |
|---|---|---|---|
| Global home advantage | `config.py`, `predict.py`, `backtest.py` | prediction time | no |
| Team-specific home advantage | `team_home_advantage.py`, `backtest.py` | prediction time | no |
| Tactical shift | `tactical.py`, `backtest.py` | prediction time | no |
| Form factor | `form.py`, `backtest.py` | prediction time | no |
| Ordered-logit draw model | `draw_model.py`, `backtest.py` | prediction output mapping | no |
| Market benchmark | `market.py`, `backtest.py` | prediction benchmarking | no |
| FIFA priors | `fifa.py`, `registry.py` | entity initialization | yes, by changing initial player state |
| Age-based volatility | `age.py`, `registry.py` | entity initialization | yes, by changing initial player state |
| Margin of victory | `mov.py`, `backtest.py` | update time | yes, through `Game.S` |
| Dominance weighting | `dominance.py`, `backtest.py` | update time | yes, through `Game.weight` |
| Position weights | `positions.py`, `_build_player_games()` | update time | yes, through player-game weights |
| Structural shocks | `registry.py`, `backtest.py` | period boundary state mutation | yes, team entities only |

That table encodes one of the main thesis architecture decisions in the repository.

---

## 8. Recommended Reading Order for a Newcomer

Read in this exact order if you want the fastest path to real understanding.

### Step 1. Read `AGENTS.md`

This tells you:

- which sources are authoritative
- which invariants must never be broken
- what the live entry point is
- which configured features are still only planned

### Step 2. Read `Specification.md`

This tells you what the code is supposed to do mathematically.

Pay special attention to:

- canonical match record
- rating periods and chronology
- expected score semantics
- Glicko-1 and Glicko-2 update rules
- prediction-time vs update-time separation

### Step 3. Read the type contracts in `src/glicko/types.py`

Question answered:

- what exactly is an entity?
- what exactly is a game?
- what data survives between periods?

### Step 4. Read `src/glicko/config.py`

Question answered:

- which modes exist?
- what is optional?
- what is invalid by construction?

### Step 5. Read the data boundary in `src/glicko/data/loader.py`

Question answered:

- what does the raw CSV become before the model sees it?

### Step 6. Read `src/glicko/core/periodization.py`

Question answered:

- how are rating periods formed?
- what guarantees the chronological order?

### Step 7. Read `src/glicko/core/registry.py`

Question answered:

- where do ratings live between periods?
- how are new entities initialized?
- how do snapshots and shocks work?

### Step 8. Read the pure math engines

Files:

- `src/glicko/core/glicko1.py`
- `src/glicko/core/glicko2.py`
- `src/glicko/core/volatility.py`
- `src/glicko/core/predict.py`

Question answered:

- how does the math update one entity for one period once the games are already built?

### Step 9. Read `src/glicko/eval/backtest.py`

This is where the architecture becomes concrete.

Question answered:

- how are all the pieces wired into a live rolling backtest?

### Step 10. Read extension modules in groups

Initialization-time:

- `src/glicko/extensions/fifa.py`
- `src/glicko/extensions/age.py`

Prediction-time:

- `src/glicko/extensions/form.py`
- `src/glicko/extensions/team_home_advantage.py`
- `src/glicko/extensions/tactical.py`
- `src/glicko/extensions/draw_model.py`
- `src/glicko/extensions/market.py`

Update-time:

- `src/glicko/extensions/mov.py`
- `src/glicko/extensions/dominance.py`
- `src/glicko/extensions/positions.py`

### Step 11. Read outputs and evaluation

Files:

- `src/glicko/eval/metrics.py`
- `src/glicko/eval/ablation.py`
- `src/glicko/io/storage.py`

Question answered:

- how are predictions scored?
- how are experiments compared?
- what gets written to disk?

### Step 12. Read the tests as executable examples

At this point the tests become much more valuable because you know what each module is trying to guarantee.

---

## 9. File-by-File Map

This section answers "what is the purpose of each file?" in grouped form.

### 9.1 Root documentation and planning files

| File | Purpose |
|---|---|
| `AGENTS.md` | Contributor operating contract: source-of-truth order, invariants, architecture facts, verification discipline. |
| `Specification.md` | Authoritative mathematical and behavioral specification. |
| `PROJECT_GUIDE.md` | Main onboarding guide for understanding the live repository. |
| `research.md` | Long-form research narrative and architecture explanation. Useful, but lower priority than spec/tests. |
| `implementationplan.md` | Historical build plan and module decomposition. Useful for intent and structure. |
| `README.md` | Short front-door summary and link hub. |
| `thesis_improvement_ideas.md` | Brainstormed future research directions, not current implemented behavior. |
| `step6_step7_explanation.md` | Deep explanatory note for Glicko-1, Glicko-2, and volatility solver. |
| `step8_step9_explained.md` | Deep explanatory note for prediction and backtest wiring. |
| `step10_step11_explanation.md` | Deep explanatory note for extensions and tests. |
| `a.ipynb` | Scratch notebook for local exploration; not part of the production pipeline. |

### 9.2 Root runnable/helper files

| File | Purpose |
|---|---|
| `main.py` | Thin placeholder CLI that validates config. Not the full pipeline entry point. |
| `evaluate_models.py` | Convenience script that loads the dataset and runs an ablation experiment. |
| `analyze_data.py` | Local data-inspection helper that prints file schemas and null patterns. |
| `pyproject.toml` | Package metadata and tool configuration. |
| `requirements.txt` | Python dependency list. |

### 9.3 Dataset files

| File | Purpose |
|---|---|
| `dataset/Premier_League_Match.csv` | Primary match table used for loading, prediction, and backtesting. |
| `dataset/Player.csv` | Player identity data, including birthdays for age lookups. |
| `dataset/Player_Attributes.csv` | Historical player attribute table used for FIFA-informed priors. |
| `dataset/Team_Attributes.csv` | Historical team attribute table used for tactical lookups. |
| `dataset/Team.csv` | Team reference table. |
| `dataset/League.csv` | League reference table. |
| `dataset/Country.csv` | Country reference table. |

### 9.4 Package root

| File | Purpose |
|---|---|
| `src/glicko/__init__.py` | Package marker. |
| `src/glicko/config.py` | `GlickoConfig` and typed configuration enums. |
| `src/glicko/types.py` | Core contracts: `EntityKey`, `EntityState`, `Game`. |

### 9.5 Data package

| File | Purpose |
|---|---|
| `src/glicko/data/__init__.py` | Package marker. |
| `src/glicko/data/loader.py` | CSV normalization, `S_home`/`S_away` derivation, lineup extraction for player mode. |

### 9.6 Core package

| File | Purpose |
|---|---|
| `src/glicko/core/__init__.py` | Package marker. |
| `src/glicko/core/periodization.py` | Computes `period_key`, assigns chronological `period_index`, enforces deterministic sort. |
| `src/glicko/core/registry.py` | Live mutable entity store, lazy initialization, snapshots, structural shocks. |
| `src/glicko/core/glicko1.py` | Pure Glicko-1 rating math. |
| `src/glicko/core/glicko2.py` | Pure Glicko-2 rating math and internal/external scale conversion. |
| `src/glicko/core/volatility.py` | Glicko-2 volatility solver. |
| `src/glicko/core/predict.py` | Expected-score prediction helper with prediction-time home advantage. |
| `src/glicko/core/orchestrator.py` | Placeholder module. Do not treat as live runtime behavior. |

### 9.7 Evaluation package

| File | Purpose |
|---|---|
| `src/glicko/eval/__init__.py` | Package marker. |
| `src/glicko/eval/backtest.py` | Live rolling-origin backtest and extension wiring. |
| `src/glicko/eval/ablation.py` | Deterministic multi-config experiment runner. |
| `src/glicko/eval/metrics.py` | Brier score, 1X2 log loss, RPS, and calibration summaries. |

### 9.8 IO package

| File | Purpose |
|---|---|
| `src/glicko/io/__init__.py` | Package marker. |
| `src/glicko/io/storage.py` | Deterministic writers for predictions, current ratings, and ratings history. |

### 9.9 Extensions package

| File | Purpose |
|---|---|
| `src/glicko/extensions/__init__.py` | Package marker. |
| `src/glicko/extensions/mov.py` | Continuous margin-of-victory score used only at update time. |
| `src/glicko/extensions/market.py` | Bookmaker-odds benchmark columns for prediction analysis only. |
| `src/glicko/extensions/fifa.py` | As-of lookup for player overall ratings used in player initialization. |
| `src/glicko/extensions/age.py` | Player birthday lookup and age-based initialization helpers. |
| `src/glicko/extensions/positions.py` | Position classification and normalized player weights. |
| `src/glicko/extensions/tactical.py` | As-of tactical lookup and home-side tactical rating shift. |
| `src/glicko/extensions/dominance.py` | Match dominance weight based on possession statistics. |
| `src/glicko/extensions/form.py` | Separate momentum tracker derived from standardized residuals. |
| `src/glicko/extensions/draw_model.py` | Ordered-logit calibration layer and 1X2 helper functions. |
| `src/glicko/extensions/team_home_advantage.py` | Team-specific home-advantage tracker. |

### 9.10 Helper scripts

| File | Purpose |
|---|---|
| `scripts/check_missing_columns.py` | Quick command-line utility to inspect null counts in selected CSV columns. |

### 9.11 Tests as executable documentation

| File | Purpose |
|---|---|
| `tests/conftest.py` | Shared pytest fixtures and setup. |
| `tests/test_config_validation.py` | Proves invalid config combinations fail early. |
| `tests/test_types_smoke.py` | Smoke tests for `EntityState.copy()` and `Game` defaults. |
| `tests/test_loader.py` | Verifies canonical loading and periodization behavior. |
| `tests/test_registry.py` | Verifies registry initialization, FIFA priors, age volatility, and snapshot behavior. |
| `tests/test_shocks_and_snapshots.py` | Verifies structural shocks and backtest snapshot/history interactions. |
| `tests/test_glicko_regression.py` | Numeric regression tests for Glicko-1 and Glicko-2 worked examples. |
| `tests/test_volatility_solver.py` | Verifies volatility solver convergence and failure policies. |
| `tests/test_invariants_and_solver.py` | Checks important monotonicity and solver invariants. |
| `tests/test_predict.py` | Verifies expected-score prediction semantics. |
| `tests/test_player_weights.py` | Verifies lineup extraction and position-weight normalization. |
| `tests/test_player_mode.py` | Verifies player-mode game construction and backtest behavior. |
| `tests/test_dominance.py` | Verifies dominance-weight helpers and gating logic. |
| `tests/test_draw_model.py` | Verifies ordered-logit encoding, fitting, and probability outputs. |
| `tests/test_extensions_lookup.py` | Verifies FIFA and player lookup helpers plus age calculation. |
| `tests/test_tactical_wiring.py` | Verifies tactical shift calculations and backtest wiring. |
| `tests/test_team_home_advantage.py` | Verifies team-home-advantage tracking and backtest effect. |
| `tests/test_metrics.py` | Verifies metric calculations and calibration tables. |
| `tests/test_storage.py` | Verifies artifact schemas and writers. |
| `tests/test_backtest_and_ablation.py` | Verifies end-to-end backtest outputs, form behavior, ablation, and ordered-logit export paths. |

---

## 10. Common Newcomer Questions

### Why is the stored rating neutral-venue?

Because `predict_home_E()` applies home advantage only inside the expectation calculation. The registry never stores venue-inflated ratings.

### Why can two matches in the same period not influence each other?

Because predictions and opponent values come from `base_snapshot` / `eff_snapshot`, and updates are applied only after the whole period has been processed.

### Where do 1X2 probabilities come from if Glicko only gives a scalar expected score?

From `src/glicko/extensions/draw_model.py`, not from raw Glicko math alone.

### How are player ratings connected to match predictions?

Predictions still use team ratings. In player mode and hybrid mode, player ratings are updated in parallel, and each player faces the opponent team aggregate in `_build_player_games()`.

### What if config says `draw_model="market_gap"` or `"davidson"`?

Those values are declared in config but are not implemented end-to-end in `run_backtest()`. The runtime raises `NotImplementedError`.

### What creates `home_E`, `home_win_prob`, and market columns?

- `home_E`: `predict_home_E()` and possibly the ordered-logit remapping
- `home_win_prob`, `draw_prob`, `away_win_prob`: ordered-logit module
- `market_pH`, `market_pD`, `market_pA`, `market_home_E`: market benchmark module

---

## 11. Where To Start If You Want To Change Something

| If you want to change... | Start here |
|---|---|
| config surface or feature gating | `src/glicko/config.py` and `tests/test_config_validation.py` |
| canonical match schema | `src/glicko/data/loader.py` and `tests/test_loader.py` |
| chronology or period grouping | `src/glicko/core/periodization.py` and `tests/test_loader.py` |
| state lifecycle / shocks / initialization | `src/glicko/core/registry.py`, `tests/test_registry.py`, `tests/test_shocks_and_snapshots.py` |
| core rating math | `src/glicko/core/glicko1.py`, `src/glicko/core/glicko2.py`, `src/glicko/core/volatility.py`, regression tests |
| prediction semantics | `src/glicko/core/predict.py` and `tests/test_predict.py` |
| the live pipeline | `src/glicko/eval/backtest.py` and `tests/test_backtest_and_ablation.py` |
| experiment comparisons | `src/glicko/eval/ablation.py` |
| output metrics | `src/glicko/eval/metrics.py` and `tests/test_metrics.py` |
| file outputs / schemas | `src/glicko/io/storage.py` and `tests/test_storage.py` |
| a specific extension | the relevant file under `src/glicko/extensions/` and its dedicated tests |

---

## 12. Final Mental Model

The repository becomes much easier once you reduce it to five layers:

1. **Contracts**
   `config.py`, `types.py`

2. **Data boundary**
   `loader.py`, `periodization.py`

3. **Persistent state**
   `registry.py`

4. **Pure math and optional side models**
   `glicko1.py`, `glicko2.py`, `volatility.py`, `predict.py`, `extensions/*.py`

5. **System wiring**
   `backtest.py`, `ablation.py`, `metrics.py`, `storage.py`

If you understand those five layers and the distinction between prediction-time and update-time behavior, you understand the codebase.
