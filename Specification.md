## Glicko-1 & Glicko-2 Implementation Specification (Sports Analytics)

This document specifies **what to implement** (behavior, data contracts, algorithms, edge cases) for Glicko-1 and Glicko-2 rating systems applied to football match data such as `data/Premier_League_Match.csv`.

The spec is written to support three modes:

1) **Team ratings** (recommended baseline): entities are `team_api_id`
2) **Player ratings** (lineup-based): entities are `player_api_id`
3) **Hybrid** (optional): separate team and player pools, possibly combined for prediction

---

## Contents

1. Definitions and goals
2. Inputs and canonical match record
3. Rating periods and chronology
4. Configuration (all tunables)
5. Glicko-1 algorithm
6. Glicko-2 algorithm
7. Prediction outputs (what probabilities mean)
8. Home advantage and other covariates (optional)
9. Storage / artifacts
10. Testing and evaluation

---

## 1) Definitions and goals

### 1.1 Entities

An **entity** is a rated unit. Depending on mode:

- Team mode: entity id = `team_api_id`
- Player mode: entity id = `player_api_id`

Each entity maintains a rating state over time.

### 1.2 Outcomes

For football match results, use the standard score mapping:

- Win: $S = 1$
- Draw: $S = 0.5$
- Loss: $S = 0$

This $S$ is the *observed score* used by both Glicko-1 and Glicko-2.

### 1.3 What the “expected score” is (important)

Both Glicko-1 and Glicko-2 produce an **expected score** $E \in (0,1)$ for a head-to-head contest.

- In a pure binary win/loss setting, $E$ can be interpreted as $\Pr(\text{win})$.
- In football with draws, $E$ is best interpreted as the expected value of $S$:

$$
E = \mathbb{E}[S] = 1\cdot \Pr(\text{win}) + 0.5\cdot \Pr(\text{draw}) + 0\cdot \Pr(\text{loss})
$$

Therefore:

- **Glicko alone does not uniquely determine** $(\Pr(\text{win}),\Pr(\text{draw}),\Pr(\text{loss}))$.
- This spec requires you to always output at least $E$ (“expected score for home”).
- If you output a full 1X2 distribution, you must implement an explicit draw model (Section 7.2).

### 1.4 Modeling assumptions (make these explicit in your thesis/code)

This spec assumes the following unless you intentionally extend it:

- Matches are independent conditional on latent strengths.
- Each match produces one outcome $S\in\{0,0.5,1\}$.
- Ratings are **neutral-venue** strengths. Any home advantage is applied only at prediction time (Section 8.1).
- Entities not seen before are initialized with the same prior $(R,RD,\sigma)$.
- The system is trained/evaluated **chronologically** (no leakage from future matches).

---

## 1.5 Notation (for implementation)

Throughout:

- $i$ = the entity being updated (e.g., home team)
- $j$ = an opponent in the same rating period
- $m$ = number of games for entity $i$ in the period
- $S_{ij}$ = observed score for $i$ vs $j$ in the period
- $E_{ij}$ = expected score for $i$ vs $j$ given pre-period ratings

When player mode uses **weights** (Section 2.4), each “game” term can be weighted by $w_{ij}>0$.

---

## 2) Inputs and canonical match record

### 2.1 Source tables

Primary:

- `data/Premier_League_Match.csv`

Optional joins:

- `data/Team.csv` (team names)
- `data/Player.csv` (player names)
- `data/Team_Attributes.csv`, `data/Player_Attributes.csv` (not required for baseline Glicko)

### 2.2 Canonical match record

From `Premier_League_Match.csv`, normalize each row to:

- `match_id`: `match_api_id` (or `id` if needed)
- `date`: parsed datetime
- `season`: raw season string
- `stage`: integer matchweek/stage
- `league_id`, `country_id`: ints (optional filters)
- `home_team_id`: `home_team_api_id`
- `away_team_id`: `away_team_api_id`
- `home_goals`: `home_team_goal`
- `away_goals`: `away_team_goal`

And derived:

$$
S_{\text{home}} =
\begin{cases}
1 & \text{if } home\_goals > away\_goals\\
0.5 & \text{if } home\_goals = away\_goals\\
0 & \text{if } home\_goals < away\_goals
\end{cases}
\qquad
S_{\text{away}} = 1 - S_{\text{home}}
$$

### 2.3 Entity extraction (modes)

**Team mode**

- Two entities per match: home_team_id and away_team_id.

**Player mode**

- Extract lineup columns `home_player_1..11` and `away_player_1..11`.
- Convert to integer `player_api_id` where possible.
- Remove nulls.
- De-duplicate within a team for that match.

Data requirement:

- Lineup player IDs in this dataset may appear as floats (e.g., `30726.0`). Implement parsing as: if value is null/NaN, drop; else cast to `int` safely.

Player mode requires selecting a match-to-games mapping:

- **Option A (recommended):** Each player plays one “game” vs an opponent *team strength* (Section 2.4).
- **Option B:** Each player plays vs each opponent player (computationally heavy; not recommended unless you have a specific research reason).

### 2.4 Opponent aggregation for player mode (required if player mode)

Define an opponent rating for a player’s game.

Recommended default:

- Maintain **team ratings** as the opponent aggregate even in player mode, so each player faces the opponent team rating.

Alternative:

- Opponent aggregate = mean of opponent players’ $\mu$ (Glicko-2) or $R$ (Glicko-1), possibly weighted by minutes (minutes not present in this dataset, so equal weights).

If using Option A, define the weight of each player-game in the period aggregation:

- Default: each player game has weight $w = 1/11$ so that a match contributes total weight 1 per team.

**How weights must be used:**

- In Glicko-1, multiply each opponent contribution in both the $d^2$ sum and the rating-change sum by $w_{ij}$.
- In Glicko-2, multiply each opponent contribution in both the $v$ sum and the $\Delta$ sum by $w_{ij}$.

This ensures that splitting one match into 11 player-events does not inflate information as if 11 independent matches were played.

---

## 3) Rating periods and chronology

### 3.1 Deterministic ordering

Processing must be deterministic:

1) Sort matches by `(period_key, date, match_id)` ascending.
2) Within a period, compute all expectations and updates using **pre-period** states.

Tie-breaking requirement (if keys are equal):

- Use `match_id` as the final tie-breaker to guarantee stable ordering.

### 3.2 Rating period definition

A **rating period** is a group of matches whose results update ratings “in batch”.

Allowed period keys:

- `per_match`: each match is its own period
- `per_stage`: `(season, stage)`
- `weekly`: ISO week from `date`

The implementation must expose `period_mode` and store a `period_index` integer assigned in chronological order.

### 3.3 Inactivity

An entity tracks `last_active_period`.

- Glicko-1 uses an explicit RD inflation rule with constant $c$.
- Glicko-2 increases uncertainty via the $\phi^*$ step every period; for multiple inactive periods, apply that growth repeatedly or use the closed form in Section 6.7.

---

## 4) Configuration (all tunables)

### 4.1 Common

- `rating_mode`: `team | player | hybrid`
- `period_mode`: `per_match | per_stage | weekly`
- `initial_R = 1500`
- `initial_RD = 350`
- `rd_max = 350` (cap for Glicko-1; optional cap after Glicko-2 conversion back)
- `home_advantage_R = 0` (rating points; applied only in prediction step)
- `float_dtype = float64`

Recommended additional toggles:

- `rating_system`: `glicko1 | glicko2`
- `cap_rd_after_glicko2 = true|false` (if true, apply `rd_max` after converting back)
- `min_prob = 1e-15` (for evaluation only; avoid clamping inside rating updates)

### 4.2 Glicko-1 specific

- $q = \ln(10)/400$
- RD inflation rate `c` (see calibration below)

Calibration requirement for `c`:

Pick target: “RD grows from $RD_{low}$ to $RD_{max}$ over $T$ inactive periods”. Then:

$$
c = \sqrt{\frac{RD_{max}^2 - RD_{low}^2}{T}}
$$

Default recommendation (explicitly configurable):

- `RD_low = 50`
- `T = 50` periods (if per_stage; adjust if per_match)

### 4.3 Glicko-2 specific

- Scale constant $s = 173.7178$
- `initial_sigma = 0.06`
- `tau` (system constant), recommended range $[0.3, 1.2]$
- Volatility solver:
  - `epsilon = 1e-6`
  - `max_iter = 100`
  - Illinois/regula falsi bracketing as specified

### 4.4 Recommended defaults (practical football baseline)

If you need strong defaults for a first working system:

- `rating_system = glicko2`
- `rating_mode = team`
- `period_mode = per_match`
- `home_advantage_R = 60` (common ballpark; tune on validation)
- `tau = 0.5`
- `initial_R = 1500`, `initial_RD = 350`, `initial_sigma = 0.06`

For Glicko-1 with `per_match`, you typically need a smaller `T` in the $c$ calibration than for `per_stage`.

---

## 5) Glicko-1 algorithm (per rating period)

### 5.1 State per entity

Store:

- $R$ (rating)
- $RD$ (rating deviation)
- `last_active_period`

### 5.2 Helper functions

For opponent with deviation $RD_j$:

$$
g(RD_j)=\frac{1}{\sqrt{1+\frac{3q^2 RD_j^2}{\pi^2}}}
$$

Expected score:

$$
E_{ij} = \frac{1}{1 + 10^{-g(RD_j)(R_i - R_j)/400}}
$$

### 5.3 RD inflation (inactivity)

Before computing updates for the current period, inflate each entity’s RD based on elapsed periods $\Delta t$:

$$
RD \leftarrow \min\left(\sqrt{RD^2 + c^2 \Delta t},\ RD_{max}\right)
$$

### 5.4 Period update

Given games $j=1..m$ in the period, with outcomes $S_{ij}\in\{0, 0.5, 1\}$.

If using weights $w_{ij}$ (player mode), treat each contribution as weighted.

$$
d^2 = \left[q^2 \sum_{j=1}^m w_{ij}\, g(RD_j)^2 E_{ij}(1-E_{ij})\right]^{-1}
$$

$$
RD' = \sqrt{\left(\frac{1}{RD^2}+\frac{1}{d^2}\right)^{-1}}
$$

$$
R' = R + \frac{q}{\frac{1}{RD^2}+\frac{1}{d^2}} \sum_{j=1}^m w_{ij}\, g(RD_j)\left(S_{ij}-E_{ij}\right)
$$

No games in the period: $R$ unchanged; only RD inflation applies.

### 5.5 Implementation ordering (must)

Within each rating period:

1) Snapshot all entities’ pre-period $(R, RD)$.
2) Compute all $E_{ij}$ and aggregates using the snapshot.
3) Apply $R', RD'$ simultaneously.

---

## 6) Glicko-2 algorithm (per rating period)

### 6.1 State per entity

Store:

- $R$ (external)
- $RD$ (external)
- $\sigma$ (volatility)
- `last_active_period`

### 6.2 Conversion

Internal scale:

$$
\mu = \frac{R - 1500}{s}, \qquad \phi = \frac{RD}{s}
$$

Convert back:

$$
R = 1500 + s\mu, \qquad RD = s\phi
$$

### 6.3 Helper functions

For opponent deviation $\phi_j$:

$$
g(\phi_j)=\frac{1}{\sqrt{1+\frac{3\phi_j^2}{\pi^2}}}
$$

Expected score:

$$
E_{ij} = \frac{1}{1+\exp\left(-g(\phi_j)(\mu_i-\mu_j)\right)}
$$

### 6.4 Step 1: variance $v$

$$
v = \left[\sum_{j=1}^m g(\phi_j)^2 E_{ij}(1-E_{ij})\right]^{-1}
$$

### 6.5 Step 2: delta $\Delta$

$$
\Delta = v \sum_{j=1}^m g(\phi_j)(S_{ij}-E_{ij})
$$

### 6.6 Step 3: volatility update (Illinois algorithm)

Let $a=\ln(\sigma^2)$ and define:

$$
f(x)=\frac{e^x(\Delta^2-\phi^2-v-e^x)}{2(\phi^2+v+e^x)^2}-\frac{x-a}{\tau^2}
$$

**Bracketing requirement (canonical Glicko-2):**

- Set $A=a$.
- If $\Delta^2 > \phi^2 + v$, set $B=\ln(\Delta^2-\phi^2-v)$.
- Otherwise, find the smallest integer $k\ge1$ such that $f(a-k\tau) < 0$ and set $B=a-k\tau$.

Then iterate Illinois/regula falsi until convergence $|B-A|\le \varepsilon$ or `max_iter` reached.

Output:

$$
\sigma' = \exp(A/2)
$$

Failure behavior requirement:

- If not converged, the implementation must either (a) raise a controlled error with diagnostics, or (b) fall back to $\sigma' = \sigma$ and log a warning.

Numerical robustness note (recommended):

- Due to floating-point rounding, it is possible that $f(a)$ is extremely close to 0 or has the opposite sign than expected. A robust implementation may bracket by stepping in either direction from $a$ until a sign change is found.

### 6.7 Step 4: deviation growth and final updates

The pre-period deviation (one period) is:

$$
\phi^* = \sqrt{\phi^2 + \sigma^2}
$$

If the entity is inactive for multiple periods $\Delta t$, you must apply this growth across periods.

Allowed implementations:

- Iterative: apply $\phi \leftarrow \sqrt{\phi^2 + \sigma^2}$ once per missing period.
- Closed form (recommended):

$$
\phi^*(\Delta t) = \sqrt{\phi^2 + \Delta t\,\sigma^2}
$$

If the entity has at least one game in the period, compute $\sigma'$ first (Step 3), then compute $\phi^*$ using $\sigma'$:

$$
\phi^* = \sqrt{\phi^2 + \sigma'^2}
$$

$$
\phi' = \left(\frac{1}{\phi^{*2}} + \frac{1}{v}\right)^{-1/2}
$$

$$
\mu' = \mu + \phi'^2 \sum_{j=1}^m w_{ij}\, g(\phi_j)(S_{ij}-E_{ij})
$$

If the entity has no games in the period:

- $\mu' = \mu$
- $\phi' = \phi^*(\Delta t)$

Convert back to $R', RD'$.

### 6.8 Implementation ordering (must)

Same as Glicko-1: snapshot pre-period states, compute all game terms from the snapshot, then apply updates simultaneously.

---

## 7) Prediction outputs (what to export)

### 7.1 Required prediction output

For each match, compute the **pre-match expected score** for the home side:

- Glicko-1: $E$ from Section 5.2
- Glicko-2: $E$ from Section 6.3

If applying home advantage $H$:

- Apply it only inside the expectation calculation as a shift in rating difference.

The required output field is:

- `home_E`: the model’s $E$ for the home side.

### 7.2 Optional: full 1X2 probabilities (win/draw/loss)

If you want `home_win_prob`, `draw_prob`, `away_win_prob`, you must add a draw model.

Acceptable approaches (choose one and document it in config):

1) **Empirical draw mapping**: fit $\Pr(\text{draw} \mid |\Delta R|)$ from training data using bins or a logistic curve; then set:

$$
\Pr(\text{home win}) = (1-\Pr(\text{draw}))\cdot p
$$

$$
\Pr(\text{away win}) = (1-\Pr(\text{draw}))\cdot (1-p)
$$

where $p$ is derived from $E$ (or directly from rating diff) and is symmetric.

2) **Davidson extension (tie parameter)**: a principled paired-comparison model with an explicit draw propensity parameter. (If you choose this, specify the exact likelihood and fitting procedure.)

If no draw model is used, do not export a fake `draw_prob`.

---

## 8) Home advantage and other covariates (optional)

### 8.1 Home advantage

Define `home_advantage_R = H` rating points.

Requirement:

- $H$ influences predictions only.
- Ratings stored in state remain “neutral venue” ratings.

### 8.2 Extensions (not required for baseline)

- Separate home/away ratings per team
- Seasonal carryover decay / reinitialization
- Incorporating team/player attributes as priors (advanced)

---

## 9) Storage / artifacts

### 9.1 Rating state storage

At minimum, produce:

- `current_ratings.csv` with columns:
  - `entity_type` (`team`/`player`)
  - `entity_id`
  - `R`
  - `RD`
  - `sigma` (only for Glicko-2)
  - `last_active_period`

### 9.2 Rating history storage (recommended)

- `ratings_history.parquet` (or `.csv`) with:
  - `period_index`, `date_end` (optional)
  - `entity_type`, `entity_id`
  - `R`, `RD`, `sigma` (if applicable)

### 9.3 Predictions storage

- `predictions.csv` with:
  - `match_id`, `date`, `season`, `stage`
  - `home_team_id`, `away_team_id`
  - `home_E`
  - optional 1X2 probabilities if draw model enabled

---

## 10) Testing and evaluation

### 10.1 Unit tests (required)

- Reproduce published worked examples for Glicko-1 and Glicko-2 (reference values).
- Ensure volatility solver converges on typical inputs and returns $\sigma'>0$.
- Invariants:
  - Winning against an equal opponent increases $R$ (all else equal).
  - RD decreases after informative games (subject to pre-period inflation).

### 10.2 Backtesting metrics

Minimum:

- **Brier score** on expected score: $(S_{home} - E)^2$ averaged.
- If using 1X2 probabilities: multiclass log loss over {H,D,A}.

### 10.3 Sanity checks

- Team ratings correlate with table strength (points / goal difference) within a season.
- Entities with many games stabilize to lower RD than rarely observed entities.

---

## 11) Reference pseudocode (eliminate ambiguity)

This section is the “golden path” for implementation.

### 11.1 Periodization and event building

```text
matches = load_matches_csv()
matches = normalize_and_validate(matches)
matches = assign_period_index(matches, period_mode)
matches = sort_by(period_index, date, match_id)

for each period_index t in increasing order:
  events_t = matches where period_index == t
  process_period(events_t, t)
```

### 11.2 process_period (common skeleton)

```text
def process_period(events_t, t):
  # 1) Find participating entities
  participants = entities_in(events_t, rating_mode)

  # 2) RD/phi growth for inactivity
  for entity in all_entities_tracked:
    dt = t - entity.last_active_period
    if dt > 0:
      if rating_system == glicko1:
        entity.RD = min(sqrt(entity.RD^2 + c^2 * dt), rd_max)
      else:  # glicko2
        # if entity has games in this period, phi* is computed after sigma' (Step 3)
        # if entity has no games in this period, apply phi growth here:
        if entity not in participants:
          entity.phi = sqrt(entity.phi^2 + dt * entity.sigma^2)
          entity.RD = s * entity.phi
          entity.last_active_period = t

  # 3) Snapshot pre-period states (critical)
  snapshot = deep_copy(entity_state for all_entities_needed_in_period)

  # 4) For each participant, collect its list of games in this period
  games_by_entity = build_games(events_t, rating_mode, snapshot)

  # 5) Compute updates from snapshot, apply simultaneously
  if rating_system == glicko1:
    updates = glicko1_period_updates(games_by_entity, snapshot)
  else:
    updates = glicko2_period_updates(games_by_entity, snapshot)

  apply_updates(updates)

  # 6) Update last_active_period for participants
  for entity in participants:
    entity.last_active_period = t
```

### 11.3 Building per-entity “games” (team mode)

For each match row in the period:

```text
home plays away with S_home and weight 1
away plays home with S_away and weight 1
```

### 11.4 Building per-entity “games” (player mode, Option A)

For each match:

```text
home_players = parsed lineup ids (<=11)
away_players = parsed lineup ids (<=11)

for p in home_players:
  opponent = away_team (or away_players aggregate)
  add game: p vs opponent with S_home, weight = 1/len(home_players)

for p in away_players:
  opponent = home_team (or home_players aggregate)
  add game: p vs opponent with S_away, weight = 1/len(away_players)
```

---

## 12) Worked numeric examples (verified)

These examples treat **one match as one rating period** and use the common defaults:

- Initial rating $R=1500$
- Initial deviation $RD=350$
- For Glicko-2: initial volatility $\sigma=0.06$, $\tau=0.5$
- Two equally rated opponents, and entity A wins ($S=1$)

### 12.1 Glicko-1: one game, equal opponents

Inputs:

- $R_i=1500,\ RD_i=350$
- $R_j=1500,\ RD_j=350$
- $S_{ij}=1$

Computed intermediate values:

- $q = \ln(10)/400 \approx 0.005756462732485115$
- $g(RD_j) \approx 0.6690693971819845$
- $E_{ij} = 0.5$

Final updated state for the winner (A):

- $R_i' \approx 1662.2120026057648$
- $RD_i' \approx 290.2305060910912$

Final updated state for the loser (B):

- $R_j' \approx 1337.7879973942352$
- $RD_j' \approx 290.2305060910912$

### 12.2 Glicko-2: one game, equal opponents

Inputs:

- $R_i=1500,\ RD_i=350,\sigma_i=0.06$
- $R_j=1500,\ RD_j=350$
- $S_{ij}=1$, $\tau=0.5$

Verified intermediate values:

- $g(\phi_j) \approx 0.6690694125812041$
- $E_{ij} = 0.5$
- $v \approx 8.935474903646744$
- $\Delta \approx 2.989226472458509$

Final updated state for the winner (A):

- $\sigma_i' \approx 0.05999967537308346$ (essentially unchanged)
- $R_i' \approx 1662.3108939063002$
- $RD_i' \approx 290.3189637179826$

Final updated state for the loser (B):

- $\sigma_j' \approx 0.05999967537308346$
- $R_j' \approx 1337.6891060936998$
- $RD_j' \approx 290.3189637179826$

These numbers are intended to be used as regression tests.

---

## 13) Implementation checklist (do not skip)

- [ ] Parse and validate match dates; enforce chronological processing.
- [ ] Choose and implement `period_mode` and deterministic sorting.
- [ ] Implement entity initialization and persistence.
- [ ] Snapshot pre-period states; apply updates simultaneously.
- [ ] Implement inactivity growth correctly:
  - [ ] Glicko-1: RD inflation via $c$ and $\Delta t$
  - [ ] Glicko-2: $\phi^*(\Delta t)=\sqrt{\phi^2+\Delta t\,\sigma^2}$ for inactivity; if active, use $\sigma'$ for $\phi^*$.
- [ ] If player mode uses multiple per-match events, implement weighting $w_{ij}$.
- [ ] Export `home_E` as the primary prediction.
- [ ] Only export 1X2 probabilities if a draw model is explicitly implemented.

---

## Appendix A) Design choices for football

This appendix records football-specific design choices and rationale. The goal is to make your thesis/code defensible: readers should understand *why* you picked a configuration and what trade-offs you accepted.

### A.1 Rating-period design (`period_mode`) rationale

Football scheduling creates a tension:

- Updating too frequently can make ratings overly reactive to single-match variance.
- Updating too infrequently blurs real time effects (injuries, form, transfers) and reduces the usefulness of uncertainty dynamics.

This spec supports three periodizations. Choose one intentionally.

#### A.1.1 `per_match` (recommended baseline)

**Use when:** you want the cleanest “predict-then-update” pipeline with minimal ambiguity.

**Pros**

- Most realistic online setting: each match is predicted using strictly pre-match ratings.
- Simplifies evaluation: one prediction per match, then one update.
- Natural foundation for match-level covariates later (home advantage, rest days).

**Cons / risks**

- Higher variance per update (each match is one period).
- Glicko-1 RD inflation calibration (`c`) becomes sensitive because there are many periods.

#### A.1.2 `per_stage` (season, stage)

**Use when:** you want “matchweek-like” batch updates and smoother rating trajectories.

**Pros**

- More stable updates (each team’s update aggregates within the stage).
- Intuitive for league reporting and plots.

**Cons / risks**

- Postponements/reschedules mean `stage` is not perfectly chronological.
- If your task is “predict each match in order”, you must avoid within-stage leakage. This spec does so by snapshotting pre-period states and applying updates in batch.

#### A.1.3 `weekly` (ISO week)

**Use when:** you want calendar-driven periods (especially for multi-league alignment).

**Pros**

- Calendar time is meaningful for narrative and uncertainty.
- Can be more robust to reschedules than `stage` in some datasets.

**Cons / risks**

- Teams can play multiple matches in a week (or none), making the “information unit” uneven.

#### A.1.4 Recommendation summary

- First correct baseline + cleanest backtesting: `per_match`.
- Smoother ratings for visualization: `per_stage`.
- Cross-league calendar alignment: `weekly`.

Whatever you pick, explicitly report it in artifacts and always sort deterministically by `(period_key, date, match_id)`.

---

### A.2 Calibration strategy (football baseline)

Treat calibration as **hyperparameter selection under strict chronology**. You are not maximizing in-sample fit; you are selecting values that improve out-of-sample predictive performance.

#### A.2.1 What to calibrate

**Glicko-2**

- `tau`: how quickly volatility can move.
- `initial_RD`, `initial_sigma`: how uncertain new entities are.

**Glicko-1**

- `c`: RD inflation speed (use Section 4.2’s calibration equation).

**Football-specific prediction layer**

- `home_advantage_R = H`: a single scalar shift applied only at prediction time.
- Any draw-model parameter(s) if you enable 1X2 probabilities.

#### A.2.2 How to calibrate without leakage

Recommended protocol: **rolling-origin backtest**.

- Process matches chronologically.
- For each match: compute pre-match prediction, score it, then update ratings.
- Aggregate losses over a validation range.

Use at least:

- **Brier score** on expected score $(S_{home}-E)^2$.
- A **reliability plot**: bin predicted $E$ and compare to empirical mean $\bar{S}_{home}$.

Keep the search modest and interpretable (small grid for `tau` and $H$ is usually thesis-friendly).

#### A.2.3 Home advantage tuning

Because $H$ affects predictions only (Section 8.1), tuning it on validation is straightforward and safe.

Practical strategy:

- Fix rating-system hyperparameters (e.g., `tau`) first.
- Then tune $H$ via a 1D grid search to minimize validation Brier score.

---

### A.3 Draw-model justification

#### A.3.1 Why Glicko alone does not give 1X2 probabilities

In football, outcomes are ternary (home/draw/away), but Glicko’s $E\in(0,1)$ is a scalar.

- Without an explicit draw model, $E$ is best interpreted as $\mathbb{E}[S]$ (Section 1.3).
- Many different 1X2 distributions can yield the same $E$.

Therefore, exporting a `draw_prob` without a draw model is misleading and must be avoided.

#### A.3.2 When `home_E` is sufficient

`home_E` is enough if your primary goals are:

- strength estimation and ranking
- expected-points style outputs
- evaluation via Brier score on $S\in\{0,0.5,1\}$

#### A.3.3 If you need 1X2: pick an explicit draw model

If you want 1X2 probabilities, choose and document a draw model (Section 7.2). Recommended first choice:

- **Empirical draw mapping** $\Pr(\text{draw}\mid |\Delta R|)$, fitted chronologically.

Design constraints to justify in writing:

- symmetry in teams (depends on closeness, not direction)
- draw probability decreases as teams become very unequal
- evaluation uses multiclass log loss and calibration, not just accuracy

Default recommendation:

- Baseline system exports only `home_E`.
- Add 1X2 only if it is necessary for your research question and you evaluate it properly.

---

## Appendix B) Ten advanced questions to challenge, upgrade, and advance the project

1) **Uncertainty-aware predictions:** Can you convert $(R,RD)$ (or $(\mu,\phi)$) into a *distribution* over expected score $E$ (not just a point estimate), and test whether “high-RD matches” are empirically less predictable?

2) **Real time vs period counts:** Does treating inactivity $\Delta t$ as *days since last match* (instead of number of rating periods) improve calibration? What mapping from days to $\Delta t$ is defensible, and how sensitive is performance to that choice?

3) **Home advantage heterogeneity:** Is a single scalar $H$ sufficient? Can you estimate team-specific and/or season-specific home advantage via hierarchical shrinkage without overfitting, and does it improve out-of-sample Brier/log loss?

4) **Season boundary dynamics:** Should you apply a soft reset at season start (RD bump or rating shrinkage toward 1500)? How does this affect early-season predictive quality and rating stability?

5) **Hybrid team+player integration:** If you maintain both team and player rating pools, what combination rule at prediction time avoids double-counting (additive in $\mu$, mixture model, or Bayesian-style updating), and how do you validate it?

6) **Lineup missingness and reliability:** In player mode, how much do missing/NaN lineup IDs harm ratings? Can you model lineup uncertainty (e.g., shrink player contribution toward the team prior when the lineup is incomplete) and show an improvement?

7) **Draw modeling necessity test:** If you implement a draw model, does it improve multiclass log loss *without* harming calibration of $\mathbb{E}[S]$? Are gains concentrated near small $|\Delta R|$ matches?

8) **Non-stationarity (“form” vs skill):** Can you add a second latent component for short-term form that mean-reverts, and compare it to pure Glicko on out-of-sample performance? Does it reduce overreaction to streaks while still adapting to regime changes?

9) **Post-hoc calibration layers:** Are predicted expected scores well-calibrated across the full range? Does a chronologically-fitted calibration map (isotonic regression / Platt-style) improve reliability and Brier score without leakage?

10) **Interpretability and causal claims:** If ratings are used for “team strength” claims, how much is confounded by schedule strength, injuries, or transfers? Can you quantify schedule effects (e.g., counterfactual schedule simulations) to separate “performance” from “opponent difficulty”?