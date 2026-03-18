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
w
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

An entity tracks:

- `last_active_period`
- `last_active_date`

- Glicko-1 uses an explicit RD inflation rule with constant $c$.
- Glicko-2 increases uncertainty via the $\phi^*$ step.
- The implementation must support two inactivity mappings:
  - `periods`: $\Delta t =$ elapsed rating periods
  - `days_break_aware` (default): use elapsed calendar days with a grace window:

$$
\Delta t_{\text{eff}} = \max\left(0,\; \frac{\text{days\_since\_last\_match} - \text{inactivity\_grace\_days}}{\text{inactivity\_unit\_days}}\right)
$$

Default recommendation:

- `inactivity_mode = "days_break_aware"`
- `inactivity_grace_days = 7`
- `inactivity_unit_days = 7`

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
- `inactivity_mode = periods | days_break_aware`
- `inactivity_grace_days = 7`
- `inactivity_unit_days = 7`
- `link_function = logistic | student_t`
- `cap_rd_after_glicko2 = true|false` (if true, apply `rd_max` after converting back)
- `min_prob = 1e-15` (for evaluation only; avoid clamping inside rating updates)
- `draw_model = none | ordered_logit | empirical_gap | market_gap | davidson`
- `ordered_logit_min_matches` (minimum chronological history before fitting)
- `ordered_logit_refit_mode = expanding | rolling`
- `ordered_logit_window_periods` (used only if rolling refit is selected)
- `ordered_logit_l2` (small regularization for stable chronological refits)

### 4.2 Glicko-1 specific

- $q = \ln(10)/400$
- RD inflation rate `c` (see calibration below)

Calibration requirement for `c`:

Pick target: “RD grows from $RD_{low}$ to $RD_{max}$ over $T$ effective inactivity units”. Then:

$$
c = \sqrt{\frac{RD_{max}^2 - RD_{low}^2}{T}}
$$

Default recommendation (explicitly configurable):

- `RD_low = 50`
- `T = 50` effective units
- under `days_break_aware`, one effective unit is one extra week beyond the 7-day grace window

### 4.3 Glicko-2 specific

- Scale constant $s = 173.7178$
- `initial_sigma = 0.06`
- `tau` (system constant), recommended range $[0.3, 1.2]$
- `link_function = "logistic"` by default
- `student_t_nu = 7.0` for the experimental Student-t link
- In v1, `link_function = "student_t"` is allowed only with `rating_system = "glicko2"`
- `student_t_nu` must be finite and $> 2.0$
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

Before computing updates for the current period, inflate each entity’s RD based on effective inactivity $\Delta t$.

Default break-aware mapping:

$$
\Delta t_{\text{eff}} = \max\left(0,\; \frac{\text{days\_since\_last\_match} - 7}{7}\right)
$$

Then:

$$
RD \leftarrow \min\left(\sqrt{RD^2 + c^2 \Delta t},\ RD_{max}\right)
$$

Legacy / ablation mode:

- `inactivity_mode = "periods"` uses $\Delta t =$ elapsed rating periods.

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

In v1, Glicko-2 supports two paired-comparison links selected by `link_function`.

**Logistic (default)**

For opponent deviation $\phi_j$:

$$
g(\phi_j)=\frac{1}{\sqrt{1+\frac{3\phi_j^2}{\pi^2}}}
$$

Expected score:

$$
E_{ij} = \frac{1}{1+\exp\left(-g(\phi_j)(\mu_i-\mu_j)\right)}
$$

This is the canonical Glicko-2 path and must preserve existing behavior exactly.

**Student-t (experimental, Glicko-2 only)**

For opponent deviation $\phi_j$ and degrees of freedom $\nu > 2$:

$$
g_t(\phi_j;\nu)=\frac{1}{\sqrt{1+\frac{3(\nu-2)}{\nu\pi^2}\phi_j^2}}
$$

Define

$$
z_{ij}=g_t(\phi_j;\nu)(\mu_i-\mu_j)
$$

and the expected score

$$
E_{ij}=T_\nu(z_{ij})
$$

where $T_\nu$ is the Student-t CDF with $\nu$ degrees of freedom.

For generic formulas below, let $g_{\text{link},ij}$ denote the active link attenuation and let $I_{ij}$ denote the active Fisher-information term:

$$
I_{ij}=
\begin{cases}
E_{ij}(1-E_{ij}) & \text{for logistic}\\[4pt]
\dfrac{f_\nu(z_{ij})^2}{E_{ij}(1-E_{ij})} & \text{for Student-t}
\end{cases}
$$

where $f_\nu$ is the Student-t PDF.

### 6.4 Step 1: variance $v$

$$
v = \left[\sum_{j=1}^m w_{ij}\, g_{\text{link},ij}^2\, I_{ij}\right]^{-1}
$$

### 6.5 Step 2: delta $\Delta$

Let the shared score multiplier be

$$
\kappa_{ij}=
\begin{cases}
g(\phi_j) & \text{for logistic}\\[4pt]
g_t(\phi_j;\nu)\dfrac{f_\nu(z_{ij})}{E_{ij}(1-E_{ij})} & \text{for Student-t}
\end{cases}
$$

Then

$$
\Delta = v \sum_{j=1}^m w_{ij}\,\kappa_{ij}(S_{ij}-E_{ij})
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

If the entity is inactive for effective duration $\Delta t$, you must apply this growth across that duration.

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
\mu' = \mu + \phi'^2 \sum_{j=1}^m w_{ij}\,\kappa_{ij}(S_{ij}-E_{ij})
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
- Glicko-2: $E$ from Section 6.3 using the configured `link_function`

If applying home advantage $H$:

- Apply it only inside the expectation calculation as a shift in rating difference.

The required output field is:

- `home_E`: the model’s $E$ for the home side.

### 7.2 Optional: full 1X2 probabilities (win/draw/loss)

If you want `home_win_prob`, `draw_prob`, `away_win_prob`, you must add a draw model.

Acceptable approaches (choose one and document it in config):

1) **Ordered logit calibration layer (recommended for this repository)**:

Define `home_E_scalar` as the model's existing scalar pre-match expected score **before** any draw model is applied, after all enabled prediction-time shifts (home advantage, tactical, form, team-specific home advantage, etc.). The active paired-comparison link (`logistic` or the experimental Student-t Glicko-2 link) changes this scalar only; it does not change the role of the draw model. Then define a latent score

$$
\eta_t = \beta \cdot \operatorname{logit}\!\left(\operatorname{clip}(home\_E\_{\text{scalar},t}, \varepsilon, 1-\varepsilon)\right)
$$

with $\beta > 0$ learned chronologically. The ordered-logit probabilities are:

$$
\Pr(\text{away win}) = \sigma(\theta_1 - \eta_t)
$$

$$
\Pr(\text{draw}) = \sigma(\theta_2 - \eta_t) - \sigma(\theta_1 - \eta_t)
$$

$$
\Pr(\text{home win}) = 1 - \sigma(\theta_2 - \eta_t)
$$

with $\theta_1 < \theta_2$ and $\sigma(x)=1/(1+e^{-x})$.

Requirements:

- Fit parameters using only matches strictly before the prediction period.
- Freeze the fitted parameters for the entire current period.
- Treat this as a **prediction-time only** layer; it must not change Glicko updates.
- Export final `home_E` as:

$$
home\_E = \Pr(\text{home win}) + 0.5\Pr(\text{draw})
$$

The direct latent-score form

$$
\eta_t = \beta \, g(\phi_{\text{away}})\,(\mu_{\text{home}}-\mu_{\text{away}} + H/s)
$$

is also acceptable, but the `logit(home_E_scalar)` form is preferred in this codebase because it works uniformly for Glicko-1, Glicko-2, and any enabled prediction-time covariates.

2) **Empirical draw mapping**: fit $\Pr(\text{draw} \mid |\Delta R|)$ from training data using bins or a logistic curve; then set:

$$
\Pr(\text{home win}) = (1-\Pr(\text{draw}))\cdot p
$$

$$
\Pr(\text{away win}) = (1-\Pr(\text{draw}))\cdot (1-p)
$$

where $p$ is derived from $E$ (or directly from rating diff) and is symmetric.

3) **Davidson extension (tie parameter)**: a principled paired-comparison model with an explicit draw propensity parameter. (If you choose this, specify the exact likelihood and fitting procedure.)

When a draw model is enabled:

- `home_E` remains the required output field.
- `home_E` must equal the expectation implied by the exported 1X2 probabilities.
- `home_E_scalar` may be exported as an optional diagnostic column.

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
  - `last_active_date`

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
  - optional `home_E_scalar` if a draw model is enabled
  - optional `home_win_prob`, `draw_prob`, `away_win_prob` if draw model enabled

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
- If using 1X2 probabilities: Ranked Probability Score (RPS).

Student-t link evaluation protocol in v1:

- Evaluate Student-t through the same rolling backtest path used by logistic Glicko-2.
- If `draw_model = "ordered_logit"`, continue to fit the ordered-logit layer on `home_E_scalar` and report `multiclass_log_loss`, `rps`, and `n_1x2_predictions` in addition to Brier score.
- Tune `student_t_nu` only through fixed ablation grids, not an internal optimizer.
- Recommended comparison set: logistic Glicko-2 plus Student-t Glicko-2 with $\nu \in \{3,5,7,10,20,50\}$.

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
    if inactivity_mode == "periods":
      dt = t - entity.last_active_period
    else:
      days_since_last = days_between(period_start_date, entity.last_active_date)
      dt = max(0, (days_since_last - inactivity_grace_days) / inactivity_unit_days)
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
          entity.last_active_date = period_end_date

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

  # 6) Update last_active_period / last_active_date for participants
  for entity in participants:
    entity.last_active_period = t
    entity.last_active_date = entity_latest_match_date_in_period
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

- **Ordered logit calibration layer** on top of the existing scalar `home_E` predictor, fitted chronologically.

Design constraints to justify in writing:

- symmetry in teams (depends on closeness, not direction)
- draw probability decreases as teams become very unequal
- evaluation uses multiclass log loss, RPS, and calibration, not just accuracy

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

10) **Interpretability and causal claims:** If ratings are used for "team strength" claims, how much is confounded by schedule strength, injuries, or transfers? Can you quantify schedule effects (e.g., counterfactual schedule simulations) to separate "performance" from "opponent difficulty"?

---
---

# V2: Data-Driven Extensions (Improved Glicko for Football)

The baseline spec (Sections 1--13, Appendices A--B) defines a faithful Glicko-1/Glicko-2 implementation that uses **only match outcomes** ($S\in\{0,0.5,1\}$), team/player IDs, and dates. However, the dataset contains substantially more information that the baseline discards. This V2 addendum specifies **seven concrete extensions** that leverage unused data fields to produce a stronger rating and prediction system while preserving the Glicko update core.

Each extension is self-contained: you may implement any subset. Dependencies between extensions are noted where they exist.

---

## 14) Gap analysis: unused data in the baseline

The table below maps every available data column to its usage status in the V1 baseline.

| Data source | Columns | V1 status | V2 extension |
|---|---|---|---|
| `Premier_League_Match.csv` | `home_team_goal`, `away_team_goal` | Used only for W/D/L mapping | Ext 1: margin-of-victory |
| `Premier_League_Match.csv` | `B365H/D/A`, `WHH/D/A`, `VCH/D/A` (+ 7 other bookmakers) | **Unused** | Ext 2: market benchmark & draw calibration |
| `Premier_League_Match.csv` | `shoton`, `shotoff`, `cross`, `corner` | **Unused** | Ext 6: match-dominance weighting |
| `Premier_League_Match.csv` | `possession_home`, `possession_away` | **Unused** | Ext 6: match-dominance weighting |
| `Premier_League_Match.csv` | `foulcommit`, `card` | **Unused** | Not used in V2 (low signal for strength) |
| `Premier_League_Match.csv` | `home_player_X1..11`, `home_player_Y1..11` (and away) | **Unused** | Ext 4: position-weighted player contributions |
| `Player_Attributes.csv` | `overall_rating`, `potential`, 35 skill attributes | Mentioned as "not required" | Ext 3: FIFA-informed priors; Ext 7: age-volatility |
| `Player.csv` | `birthday`, `height`, `weight` | **Unused** | Ext 7: age-based volatility |
| `Team_Attributes.csv` | 25 tactical/style columns | Mentioned as "not required" | Ext 5: tactical matchup covariate |

**Data completeness notes** (from inspection of all 3,040 Premier League matches):

- Betting odds: Bet365, William Hill, and VC Bet have **100% coverage**. Pinnacle has ~50% missing; Gamebookers/Betsson ~37% missing.
- Possession: **100% complete** (decimal percentages, e.g., 54.75 / 45.25).
- Match statistics (shoton, shotoff, cross, corner): **100% complete**, integer counts.
- Player positional data: **100% complete**; values are discrete formation-template slots (not continuous coordinates).
- Player Attributes: **183,978 rows** across ~11,000 players, time-series from 2007--2016.
- Team Attributes: **1,458 rows** across ~300 teams, time-series from 2010--2015.

---

## 15) Extension 1: Margin-of-victory outcome mapping

### 15.1 Motivation

The baseline maps every win to $S=1$ regardless of whether the scoreline was 1--0 or 7--0. In football, goal difference is a **strong signal of latent strength difference**: a 5--0 result contains more information about the gap between teams than a 1--0 result decided by a deflected shot.

Discarding this signal is the single largest information loss in the baseline.

### 15.2 Continuous outcome function

Replace the discrete $S\in\{0,0.5,1\}$ with a continuous outcome $\tilde{S}\in(0,1)$:

$$
\tilde{S}_{\text{home}} = \frac{1}{1 + e^{-\lambda\,\delta}}
$$

where $\delta = \text{home\_goals} - \text{away\_goals}$ and $\lambda > 0$ is a tunable **margin sensitivity** parameter.

Properties:

- $\delta=0 \Rightarrow \tilde{S}=0.5$ (draw unchanged).
- $\delta>0 \Rightarrow \tilde{S}>0.5$; $\delta<0 \Rightarrow \tilde{S}<0.5$.
- As $\lambda\to\infty$, $\tilde{S}$ converges to the discrete $\{0,0.5,1\}$ mapping.
- As $\lambda\to 0$, all outcomes collapse toward $0.5$ (no information).

$$
\tilde{S}_{\text{away}} = 1 - \tilde{S}_{\text{home}}
$$

### 15.3 Configuration

| Parameter | Symbol | Default | Range |
|---|---|---|---|
| `mov_enabled` | — | `false` | `true/false` |
| `mov_lambda` | $\lambda$ | 0.7 | $(0, \infty)$; recommended search: $[0.3, 1.5]$ |

**Calibration of $\lambda$:** Use the same rolling-origin Brier score protocol as Section A.2.2. A 1D grid search over $\lambda$ with other hyperparameters fixed is sufficient.

### 15.4 Where $\tilde{S}$ enters the algorithm

$\tilde{S}$ replaces $S$ **only** in the update equations:

- Glicko-1 Section 5.4: replace $S_{ij}$ with $\tilde{S}_{ij}$ in the rating-change sum.
- Glicko-2 Section 6.5: replace $S_{ij}$ with $\tilde{S}_{ij}$ in the $\Delta$ computation.

$\tilde{S}$ does **not** replace $S$ in evaluation metrics. Brier score and log loss must still use the actual discrete outcome $S\in\{0,0.5,1\}$.

### 15.5 Expected behavior

- Teams that win by large margins gain more rating than narrow winners.
- Teams that lose narrowly lose less rating than teams that are thrashed.
- Draw outcomes are unaffected ($\delta=0$ always gives $\tilde{S}=0.5$).
- With $\lambda\approx0.7$: a 1-goal win maps to $\tilde{S}\approx0.67$; a 3-goal win maps to $\tilde{S}\approx0.89$.

### 15.6 Alternative: capped linear mapping

If the logistic form is not desired, an alternative linear mapping is:

$$
\tilde{S}_{\text{home}} = \text{clip}\!\left(0.5 + \alpha\,\delta,\; \epsilon,\; 1-\epsilon\right)
$$

with $\alpha\approx0.075$ and $\epsilon=0.01$. This is simpler but less principled at extreme margins.

---

## 16) Extension 2: Betting market benchmark and draw model calibration

### 16.1 Motivation

The dataset contains decimal betting odds from up to 10 bookmakers. Three providers (Bet365, William Hill, VC Bet) have **100% coverage** across all 3,040 matches. Bookmaker odds represent **market-implied probabilities** produced by sophisticated models, large data teams, and market forces. They are the strongest available benchmark for any predictive model.

The baseline spec (Section 7.2) notes that a draw model is needed for 1X2 probabilities. Market odds provide a strong external benchmark for that 1X2 layer, and they can also be used as an optional supervised target for the empirical gap draw model.

### 16.2 Converting odds to implied probabilities

Decimal odds $O_H, O_D, O_A$ for home/draw/away are converted to raw implied probabilities:

$$
p_H^{\text{raw}} = \frac{1}{O_H},\quad p_D^{\text{raw}} = \frac{1}{O_D},\quad p_A^{\text{raw}} = \frac{1}{O_A}
$$

The overround (bookmaker margin) is $M = p_H^{\text{raw}} + p_D^{\text{raw}} + p_A^{\text{raw}} - 1$. Normalize via **multiplicative removal**:

$$
p_k = \frac{p_k^{\text{raw}}}{1 + M} \quad \text{for } k\in\{H,D,A\}
$$

### 16.3 Consensus market probability

Average the normalized probabilities across bookmakers with complete data for that match. The recommended default set is `{B365, WH, VC}` (all 100% complete). If more providers are available for a given match, include them:

$$
\bar{p}_k = \frac{1}{|B|} \sum_{b\in B} p_k^{(b)} \quad \text{for } k\in\{H,D,A\}
$$

where $B$ is the set of bookmakers with non-null odds for that match.

Store as additional columns: `market_home_prob`, `market_draw_prob`, `market_away_prob`.

### 16.4 Usage A: Evaluation benchmark

Add market-implied expected score as a benchmark prediction:

$$
E^{\text{market}}_{\text{home}} = \bar{p}_H + 0.5\,\bar{p}_D
$$

Report side-by-side:

| Metric | Glicko $E$ | Market $E^{\text{market}}$ |
|---|---|---|
| Brier score | $\text{BS}_{\text{glicko}}$ | $\text{BS}_{\text{market}}$ |
| Log loss (if 1X2) | $\text{LL}_{\text{glicko}}$ | $\text{LL}_{\text{market}}$ |

This answers the question: "How close does Glicko get to the information-rich betting market?"

### 16.5 Usage B: Market benchmark for draw-model evaluation

If you enable a draw model, market odds provide a strong external benchmark for the full 1X2 distribution. In particular, compare your model's `home_win_prob`, `draw_prob`, and `away_win_prob` against the consensus market probabilities on the same matches.

This is especially valuable for the ordered-logit draw model from Section 7.2 because the market gives a high-quality reference for whether the fitted draw channel is directionally sensible, without making market prices part of the primary training signal.

### 16.6 Usage C: Market-calibrated empirical gap draw model

The empirical draw mapping in Section 7.2, option 2, can optionally use market odds as a supervised target. Market odds provide a **supervised signal** for this fit.

Procedure (chronological, no leakage):

1. For each match $t$, record the tuple $(\Delta R_t,\; \bar{p}_{D,t})$ where $\Delta R_t = R_{\text{home}} - R_{\text{away}} + H$.
2. Fit a model $\hat{p}_D(|\Delta R|)$ using only matches $1..t-1$. Recommended functional form:

$$
\hat{p}_D(x) = \beta_0\,\exp\!\left(-\beta_1\, x^2\right)
$$

where $x = |\Delta R| / 400$ (normalized rating gap), $\beta_0$ is the peak draw probability at equal strength, and $\beta_1$ controls how fast draw probability decays with rating difference.

This Gaussian-shaped function satisfies the required constraints: symmetric in teams, peaks at $|\Delta R|=0$, decays toward zero for mismatches.

3. Fit $\beta_0, \beta_1$ by minimizing squared error against $\bar{p}_D$ on a rolling training window, or by maximum likelihood against actual draw outcomes.

### 16.7 Usage D: Glicko--market ensemble (optional, advanced)

Blend Glicko's $E$ with market $E^{\text{market}}$ via a mixing weight $\alpha_{\text{mix}}$:

$$
E^{\text{blend}} = \alpha_{\text{mix}}\, E^{\text{glicko}} + (1-\alpha_{\text{mix}})\, E^{\text{market}}
$$

Tune $\alpha_{\text{mix}} \in [0,1]$ on validation Brier score. This tests whether Glicko captures any signal **beyond** what the market already prices in.

### 16.8 Configuration

| Parameter | Default | Notes |
|---|---|---|
| `market_benchmark_enabled` | `true` | Always compute for comparison |
| `market_bookmakers` | `["B365", "WH", "VC"]` | Providers with 100% coverage |
| `draw_model` | `"none"` | `"ordered_logit"` recommended; `"market_gap"` allowed as an alternative |
| `market_ensemble_enabled` | `false` | Enable blended predictions |
| `market_ensemble_alpha` | 0.5 | Mixing weight; tune on validation |

### 16.9 Predictions storage (updated)

Extend `predictions.csv` with:

- `market_home_prob`, `market_draw_prob`, `market_away_prob`
- `market_home_E`
- `blend_home_E` (if ensemble enabled)

---

## 17) Extension 3: FIFA-rating-informed player priors

### 17.1 Motivation

The baseline initializes every new entity at $(R, RD) = (1500, 350)$, treating a world-class striker and an unknown youth player identically. `Player_Attributes.csv` contains FIFA `overall_rating` values (scale 0--100) for 11,000+ players with **time-series** granularity. This is a strong prior that dramatically reduces cold-start error.

### 17.2 Data join

For a player appearing for the first time in match at date $d$:

1. Look up all rows in `Player_Attributes.csv` where `player_api_id` matches and `date ≤ d`.
2. Select the row with the **most recent** `date` before $d$.
3. Extract `overall_rating` (integer, typically 40--95 for Premier League players).

If no prior attribute record exists (rare), fall back to $(R, RD) = (1500, 350)$.

### 17.3 Mapping FIFA rating to Glicko scale

Define a linear mapping from FIFA overall rating $F\in[0,100]$ to initial Glicko rating:

$$
R_{\text{init}}(F) = R_{\text{base}} + \gamma\,(F - F_{\text{center}})
$$

where:

| Parameter | Symbol | Default | Rationale |
|---|---|---|---|
| `fifa_prior_enabled` | — | `false` | Toggle |
| `fifa_R_base` | $R_{\text{base}}$ | 1500 | Center of Glicko scale |
| `fifa_F_center` | $F_{\text{center}}$ | 67 | Approximate median Premier League rating |
| `fifa_gamma` | $\gamma$ | 10 | Rating points per FIFA point; tune on validation |

Example: A player with FIFA rating 85 initializes at $R = 1500 + 10\times(85-67) = 1680$.

### 17.4 Initial RD with FIFA prior

Because the FIFA rating provides a meaningful prior, the initial uncertainty should be **reduced** compared to a completely unknown player:

$$
RD_{\text{init}} = RD_{\text{prior}} \quad \text{(e.g., 200 instead of 350)}
$$

| Parameter | Default | Notes |
|---|---|---|
| `fifa_initial_RD` | 200 | Lower than 350 because we have informative prior |

If no FIFA data is available, use the standard $(1500, 350)$.

### 17.5 Scope

This extension applies **only in player mode or hybrid mode**. In team mode, entities are teams and FIFA player ratings are not directly applicable. (A team-level variant could average the lineup's FIFA ratings, but that conflates this extension with Extension 4.)

### 17.6 Implementation requirement

- The FIFA attribute lookup must use **only data available before the match date** (no future leakage).
- Cache the most recent attribute per player to avoid repeated CSV scans.

---

## 18) Extension 4: Position-weighted player contributions

### 18.1 Motivation

The baseline (Section 2.4) assigns each of 11 players a uniform weight $w = 1/11$. But not all positions contribute equally to match outcome: a goalkeeper's individual skill matters differently than a central midfielder's. The positional data in the match CSV (`home_player_X1..11`, `home_player_Y1..11`) encodes **formation templates** — discrete slot positions that reveal each player's tactical role.

### 18.2 Position classification from formation data

Player position slot 1 (X=1, Y=1) is always the goalkeeper. For outfield players, classify by the Y-coordinate (which maps to the vertical line on the pitch in this dataset's encoding):

| Y-coordinate range | Position group | Typical slots |
|---|---|---|
| Y = 1 | Goalkeeper (GK) | Slot 1 only |
| Y ∈ {2, 3} | Defender (DEF) | Slots 2--5 typically |
| Y ∈ {4, 5, 6, 7} | Midfielder (MID) | Slots 6--8 typically |
| Y ∈ {8, 9, 10, 11} | Forward (FWD) | Slots 9--11 typically |

**Implementation note:** The X/Y values in this dataset are discrete (small integer ranges 1--11). Use Y-coordinate thresholds to classify. Verify by spot-checking known players' positions.

### 18.3 Position-based weight function

Define a weight for each position group:

$$
w_{\text{pos}} = \frac{\alpha_{\text{pos}}}{\sum_{p \in \text{lineup}} \alpha_{\text{pos}(p)}}
$$

where $\alpha$ is a raw importance factor:

| Position group | $\alpha$ (default) | Rationale |
|---|---|---|
| GK | 0.5 | Goalkeepers influence score outcomes less directly |
| DEF | 1.0 | Baseline |
| MID | 1.2 | Central to both creation and prevention |
| FWD | 1.3 | Direct influence on scoring |

The normalization ensures that per-match total weight sums to 1 per team (preserving the information-weighting principle from Section 2.4).

### 18.4 Configuration

| Parameter | Default | Notes |
|---|---|---|
| `position_weights_enabled` | `false` | Toggle |
| `position_alpha_gk` | 0.5 | Weight factor for GK |
| `position_alpha_def` | 1.0 | Weight factor for DEF |
| `position_alpha_mid` | 1.2 | Weight factor for MID |
| `position_alpha_fwd` | 1.3 | Weight factor for FWD |

### 18.5 Interaction with Extension 3

If both FIFA priors (Ext 3) and position weights (Ext 4) are enabled, apply both: FIFA rating sets the initial $R$, position weight sets the $w_{ij}$ contribution per game. They are orthogonal.

---

## 19) Extension 5: Team tactical matchup covariate

### 19.1 Motivation

`Team_Attributes.csv` contains detailed tactical profiles: build-up speed, defensive pressure, pressing intensity, chance creation style, and defensive line depth. Football experts widely recognize that **matchup dynamics** matter: a high-pressing team may perform better against a slow build-up team, but worse against a quick counter-attacking team. A flat Glicko update ignores this.

### 19.2 Tactical feature extraction

For each team at match date $d$, look up the most recent row in `Team_Attributes.csv` (by `team_api_id` and `date ≤ d`). Extract a reduced tactical feature vector using the numeric columns:

$$
\mathbf{t} = \bigl(\text{buildUpPlaySpeed},\ \text{buildUpPlayPassing},\ \text{chanceCreationPassing},\ \text{chanceCreationCrossing},\ \text{chanceCreationShooting},\ \text{defencePressure},\ \text{defenceAggression},\ \text{defenceTeamWidth}\bigr) \in \mathbb{R}^8
$$

### 19.3 Tactical distance

Define a **tactical distance** between home and away teams:

$$
d_{\text{tac}} = \|\mathbf{t}_{\text{home}} - \mathbf{t}_{\text{away}}\|_2
$$

Normalize by the training-set standard deviation of $d_{\text{tac}}$ to produce $\hat{d}_{\text{tac}} \in [0, \infty)$.

### 19.4 Tactical covariate in prediction

Apply the tactical distance as a covariate that **modulates the expected score** at prediction time (not inside the rating update):

$$
E'_{\text{home}} = E_{\text{home}} + \beta_{\text{tac}}\, f(\hat{d}_{\text{tac}},\; \mathbf{t}_{\text{home}},\; \mathbf{t}_{\text{away}})
$$

where $f$ is a matchup function to be learned. Recommended simple form:

$$
f = \hat{d}_{\text{tac}} \times \text{sign}(\text{defencePressure}_{\text{home}} - \text{buildUpPlaySpeed}_{\text{away}})
$$

This captures the intuition that a high-pressing home team gains an edge against a slow-building away team.

$\beta_{\text{tac}}$ is a small scalar tuned on validation (recommended search range: $[-0.02, 0.02]$).

### 19.5 Configuration

| Parameter | Default | Notes |
|---|---|---|
| `tactical_covariate_enabled` | `false` | Toggle |
| `tactical_beta` | 0.0 | Matchup adjustment; tune on validation |

### 19.6 Scope and limitations

- Only applicable to teams present in `Team_Attributes.csv`. If a team has no tactical data, $\beta_{\text{tac}}$ contribution is zero for that match.
- Tactical attributes are updated infrequently (a few times per season), so this captures **strategic identity** rather than match-by-match form.
- This extension is **prediction-layer only** — it does not affect stored ratings.

---

## 20) Extension 6: Match-dominance weighting

### 20.1 Motivation

Not all wins are equally informative. A team that wins 1--0 with 30% possession likely "got lucky." A team that wins 1--0 with 70% possession likely dominated but was clinical. The baseline treats both identically.

This project uses only the per-team possession columns (`possession_home`, `possession_away`) to quantify how **dominant** a team was, independent of the scoreline. This dominance signal weights the **confidence** the rating system places in a result.

### 20.2 Dominance index

Define a possession-only **dominance index** $D$ for the home side:

$$
D_{\text{home}} = w_1\,(\text{poss\_share}_{\text{home}} - 0.5)
$$

where:

- $\text{poss\_share}_{\text{home}} = \frac{\text{possession\_home}}{\text{possession\_home} + \text{possession\_away}}$ when both columns exist and sum to $>0$
- If only `possession_home` exists, interpret it as a percentage and use $\text{poss\_share}_{\text{home}} = \text{possession\_home}/100$
- $w_1$ controls the strength of the dominance signal

$D_{\text{home}} \in (-0.5w_1, 0.5w_1)$; positive means home dominated.

### 20.3 Data requirements

If the required possession columns are missing or invalid for a **non-draw** match, set $\omega = 1.0$ (normal-win baseline) for that match.

### 20.4 Result-confidence weight

Compute a **result-confidence weight** $\omega \in [\omega_{\min}, \omega_{\max}]$:

$$
\omega =
\begin{cases}
1.0, & \tilde{S}_{\text{home}} = 0.5 \\\\
1.0, & p_{\text{lucky}} \le p_{\text{win}} \le 1 - p_{\text{lucky}} \\\\
\max(0.1,\; 1.0 + \kappa \cdot \text{sign}(\tilde{S}_{\text{home}} - 0.5) \cdot D_{\text{home}}), & p_{\text{win}} < p_{\text{lucky}} \\\\
\max(0.1,\; 1.0 + \kappa \cdot \text{sign}(\tilde{S}_{\text{home}} - 0.5) \cdot D_{\text{home}}), & p_{\text{win}} > 1 - p_{\text{lucky}}
\end{cases}
$$

where:

- $p_{\text{win}}$ is the **winner's possession share**:
  - if home won: $p_{\text{win}} = \text{poss\_share}_{\text{home}}$
  - if away won: $p_{\text{win}} = 1 - \text{poss\_share}_{\text{home}}$
- $p_{\text{lucky}} \in (0, 0.5)$ is a threshold (default 0.43) defining what counts as "very low possession"

Interpretation:

- Draws use $\omega = 1.0$ (neutral).
- Wins with near-even possession (e.g., 48–52) use $\omega = 1.0$ (normal win).
- Wins where the winner had very low possession ($p_{\text{win}} < p_{\text{lucky}}$) can yield $\omega < 1$ (lucky win).
- Wins where the winner had very high possession ($p_{\text{win}} > 1 - p_{\text{lucky}}$) yield $\omega > 1$ (convincing win).

Clamp: $\omega \ge 0.1$ to prevent non-positive weights.

$\kappa > 0$ controls sensitivity. Default: $\kappa = 0.3$.

### 20.5 Where $\omega$ enters the algorithm

$\omega$ acts as a **per-game weight** multiplier, exactly like $w_{ij}$ in Section 2.4:

- Glicko-1: multiply the game's contribution in $d^2$ and the rating-change sum by $\omega$.
- Glicko-2: multiply the game's contribution in $v$ and $\Delta$ by $\omega$.

If Extension 4 (position weights) is also active in player mode, the total weight becomes $w_{ij} \times \omega$.

### 20.6 Configuration

| Parameter | Default | Notes |
|---|---|---|
| `dominance_weighting_enabled` | `false` | Toggle |
| `dominance_kappa` | 0.3 | Sensitivity; tune on validation |
| `dominance_w1` | 0.5 | Possession weight |
| `dominance_w2` | 0.35 | Unused (reserved for future multi-factor D) |
| `dominance_w3` | 0.15 | Unused (reserved for future multi-factor D) |
| `dominance_lucky_possession_threshold` | 0.43 | Winner-possession threshold for “lucky win” gating (must be in (0, 0.5)) |

### 20.7 Caution

This extension **uses post-match data** (possession) to adjust rating updates. This means ratings depend on in-match statistics, not just outcomes. This is a philosophical departure from pure Glicko (which uses only outcomes). Document this choice explicitly. At prediction time, $\omega$ is not available (future match hasn't happened), so predictions use $\omega=1$. The weighting affects only how much the system **learns** from each result.

---

## 21) Extension 7: Age-based volatility initialization (player mode)

### 21.1 Motivation

A 19-year-old academy graduate's skill trajectory is far more uncertain than a 30-year-old established international's. The baseline gives all new players the same $\sigma = 0.06$ (Glicko-2) or the same RD (Glicko-1). `Player.csv` contains `birthday`, enabling age-based volatility priors.

### 21.2 Age computation

At first-appearance date $d$ for a player with birthday $b$:

$$
\text{age} = \frac{d - b}{365.25}
$$

### 21.3 Age-dependent initial volatility (Glicko-2)

$$
\sigma_{\text{init}}(\text{age}) = \sigma_{\text{base}} + \sigma_{\text{age\_adj}} \cdot \max(0,\; \text{age\_pivot} - \text{age}) / \text{age\_pivot}
$$

| Parameter | Default | Rationale |
|---|---|---|
| `age_volatility_enabled` | `false` | Toggle |
| `sigma_base` | 0.06 | Standard volatility |
| `sigma_age_adj` | 0.02 | Extra volatility for youngest players |
| `age_pivot` | 24 | Age below which volatility is elevated |

Example: A 19-year-old gets $\sigma = 0.06 + 0.02 \times (24-19)/24 \approx 0.064$. A 28-year-old gets $\sigma = 0.06$ (no adjustment).

### 21.4 Age-dependent initial RD (Glicko-1)

Similarly, for Glicko-1:

$$
RD_{\text{init}}(\text{age}) = RD_{\text{base}} + RD_{\text{age\_adj}} \cdot \max(0,\; \text{age\_pivot} - \text{age}) / \text{age\_pivot}
$$

with $RD_{\text{base}} = 200$ (if FIFA prior is active) or $350$ (if not), and $RD_{\text{age\_adj}} = 50$.

### 21.5 Interaction with Extension 3

If both FIFA priors and age volatility are active, apply both: FIFA sets $R_{\text{init}}$, age sets $\sigma_{\text{init}}$ (or $RD_{\text{init}}$). A young player with a high FIFA rating gets a strong prior mean but high uncertainty — appropriate for a talented but unproven player.

---

## 21A) Extension 8: Momentum / form factor (prediction-time only)

### 21A.1 Motivation

Baseline Glicko is (approximately) Markovian in $(R, RD, \sigma)$: once you know the current state, the model treats the sequence ordering of past results as irrelevant. In football, short-term streaks ("form") may carry predictive signal beyond the long-run skill estimate.

This extension adds a short-term latent component $f_i$ per team that mean-reverts to 0 and is updated online from *past* match residuals only (no future leakage). Importantly, $f_i$ affects **predictions only** and does not change stored ratings.

### 21A.2 Standardized residual

For a match at time $t$ (home vs away), compute the baseline expected score (without form):

$$
E^{\text{base}}_t = \texttt{predict\_home\_E}(\text{home }R + H,\; \text{away }R,\; \ldots)
$$

Define the standardized residual (variance-stabilized, clipped):

$$
r_t^* = \text{clip}\!\left(\frac{S_t - E^{\text{base}}_t}{\sqrt{E^{\text{base}}_t(1 - E^{\text{base}}_t)}},\; -c,\; c\right)
$$

where $S_t \in \{0, 0.5, 1\}$ is the realized home score, $c>0$ is a clipping threshold (e.g. $c=5$), and $E^{\text{base}}_t$ is clamped away from $\{0,1\}$ numerically.

### 21A.3 AR(1) / EWMA update for form

Update form as a mean-reverting AR(1) (equivalently EWMA on residuals):

$$
f_{\text{home}} \leftarrow \rho f_{\text{home}} + (1-\rho) r_t^*
$$
$$
f_{\text{away}} \leftarrow \rho f_{\text{away}} - (1-\rho) r_t^*
$$

with $\rho \in [0,1)$ controlling the memory length (typical grid: $[0.7, 0.95]$). Initialize $f_i=0$ for unseen teams.

### 21A.4 Prediction-time incorporation

At prediction time, convert form into rating points and apply as a **relative** rating shift:

$$
\Delta R_{\text{form}} = \beta_F\,(f_{\text{home}} - f_{\text{away}})
$$

Then predict using:

$$
E_t = \texttt{predict\_home\_E}(\text{home }R + H + \Delta R_{\text{form}},\; \text{away }R,\; \ldots)
$$

Design constraint: stored $(R, RD, \sigma)$ remain neutral-venue and are updated by baseline Glicko; form does not enter the update equations.

### 21A.5 Implementation notes (this repository)

- The form state is tracked in a separate map, not inside `EntityState`.
- Form is updated online in strict chronological order (within a rating period, match order is `(date, match_id)`).
- To avoid self-referential feedback, $r_t^*$ is computed from $E^{\text{base}}_t$ (excluding form), even when the final predicted $E_t$ includes form.
- Optional season reset: clear all $f_i$ at season boundaries to avoid carrying "form" across long breaks.
- Diagnostics: export `home_E_base`, `form_home`, `form_away`, `form_delta_R` when enabled.

## 22) V2 configuration summary

All V2 parameters in one place, extending Section 4.

### 22.1 Extension toggles

| Parameter | Type | Default |
|---|---|---|
| `mov_enabled` | bool | `false` |
| `mov_lambda` | float | 0.7 |
| `form_enabled` | bool | `false` |
| `form_rho` | float | 0.85 |
| `form_beta_R` | float | 50.0 |
| `form_residual_clip` | float | 5.0 |
| `form_reset_on_season` | bool | `true` |
| `draw_model` | str | `"none"` |
| `ordered_logit_min_matches` | int | 200 |
| `ordered_logit_refit_mode` | str | `"expanding"` |
| `ordered_logit_window_periods` | int or null | `null` |
| `ordered_logit_l2` | float | `1e-3` |
| `market_benchmark_enabled` | bool | `true` |
| `market_bookmakers` | list | `["B365", "WH", "VC"]` |
| `market_ensemble_enabled` | bool | `false` |
| `market_ensemble_alpha` | float | 0.5 |
| `fifa_prior_enabled` | bool | `false` |
| `fifa_gamma` | float | 10 |
| `fifa_F_center` | float | 67 |
| `fifa_initial_RD` | float | 200 |
| `position_weights_enabled` | bool | `false` |
| `position_alpha_gk` | float | 0.5 |
| `position_alpha_def` | float | 1.0 |
| `position_alpha_mid` | float | 1.2 |
| `position_alpha_fwd` | float | 1.3 |
| `tactical_covariate_enabled` | bool | `false` |
| `tactical_beta` | float | 0.0 |
| `dominance_weighting_enabled` | bool | `false` |
| `dominance_kappa` | float | 0.3 |
| `age_volatility_enabled` | bool | `false` |
| `sigma_age_adj` | float | 0.02 |
| `age_pivot` | float | 24 |

### 22.2 Recommended V2 baseline configuration

For a first V2 system on Premier League data, enable incrementally:

1. **Start with V1 baseline** (team mode, Glicko-2, per_match, $H=60$, $\tau=0.5$).
2. **Add market benchmark** (`market_benchmark_enabled = true`) — zero cost, immediate evaluation value.
3. **Add margin-of-victory** (`mov_enabled = true`, $\lambda = 0.7$) — highest expected improvement.
4. **Add ordered-logit draw model** (`draw_model = "ordered_logit"`) — if 1X2 probabilities are needed.
5. **Add remaining extensions** one at a time, measuring Brier score lift at each step.

---

## 23) V2 evaluation framework

### 23.1 Extended metrics

In addition to the V1 metrics (Section 10.2), V2 requires:

| Metric | What it measures | When to use |
|---|---|---|
| Brier score (expected score) | $(S - E)^2$ averaged | Always |
| Multiclass log loss | $-\sum_k y_k \ln p_k$ over {H,D,A} | If 1X2 model enabled |
| Ranked Probability Score (RPS) | Ordered three-outcome probability quality | If 1X2 model enabled |
| Brier skill score (BSS) | $1 - \text{BS}_{\text{model}} / \text{BS}_{\text{reference}}$ | Compare against market benchmark |
| Calibration plot | Binned predicted $E$ vs. empirical $\bar{S}$ | Always |
| Market delta | $\text{BS}_{\text{glicko}} - \text{BS}_{\text{market}}$ | Always (measures gap to market) |

### 23.2 Ablation protocol

Each V2 extension must be evaluated in isolation and in combination:

1. V1 baseline (no extensions).
2. V1 + Ext $k$ (one extension at a time).
3. V1 + all enabled extensions.

Report $\Delta\text{BS} = \text{BS}_{\text{extended}} - \text{BS}_{\text{baseline}}$ for each. Negative $\Delta\text{BS}$ = improvement.

### 23.3 Predicting with V2 extensions at match time

At prediction time for a new match, the available information is:

| Extension | Available at prediction time? | How used |
|---|---|---|
| Ext 1 (MOV) | No (goals not yet known) | Prediction uses standard $E$; MOV only affects the update |
| Ext 2 (Market) | Yes (odds published pre-match) | Benchmark or ensemble |
| Ext 3 (FIFA prior) | Yes (attributes known pre-match) | Reflected in current ratings |
| Ext 4 (Position weights) | Yes (lineup known pre-match) | Reflected in current ratings |
| Ext 5 (Tactical) | Yes (tactical profile known) | Covariate adjustment to $E$ |
| Ext 6 (Dominance) | No (stats not yet known) | Only affects the update, not prediction |
| Ext 7 (Age volatility) | Yes (age known) | Reflected in current $\sigma / RD$ |
| Ext 8 (Form / momentum) | Yes (derived from past residuals) | Prediction-time rating shift: $\Delta R_{\text{form}}=\beta_F(f_h-f_a)$ |

---

## 24) V2 predictions storage (updated)

Extend `predictions.csv` from Section 9.3 with:

- `home_E` (Glicko prediction, possibly with home advantage and tactical covariate)
- `home_E_scalar` (pre-draw scalar predictor, if draw model enabled)
- `home_E_base`, `form_home`, `form_away`, `form_delta_R` (if form enabled; diagnostics)
- `market_home_prob`, `market_draw_prob`, `market_away_prob` (if market benchmark enabled)
- `market_home_E` (market-implied expected score)
- `home_win_prob`, `draw_prob`, `away_win_prob` (if draw model enabled)
- `blend_home_E` (if ensemble enabled)
- `mov_S_home` (the $\tilde{S}$ used for update, for diagnostics)
- `dominance_omega` (the result-confidence weight used, for diagnostics)

---

## 25) V2 implementation checklist

Extends the V1 checklist (Section 13):

- [ ] Implement betting odds parser: normalize odds to probabilities, compute consensus.
- [ ] Add market expected score to evaluation pipeline (always-on benchmark).
- [ ] Implement ordered-logit draw model with chronological refits and frozen within-period parameters.
- [ ] Export `home_E_scalar`, `home_win_prob`, `draw_prob`, `away_win_prob` when draw model enabled.
- [ ] Add multiclass log loss and RPS for 1X2 evaluation.
- [ ] Implement MOV sigmoid mapping; verify $\lambda\to\infty$ recovers V1 behavior.
- [ ] Implement FIFA attribute lookup with date filtering (no future leakage).
- [ ] Implement position classifier from X/Y coordinates.
- [ ] Implement position-based weight normalization.
- [ ] Implement tactical feature extraction with most-recent-before-date lookup.
- [ ] Implement dominance index computation from possession and match statistics.
- [ ] Implement result-confidence weight $\omega$ and verify clamping.
- [ ] Implement age-based volatility initialization.
- [ ] Add ablation framework: toggle extensions independently, report $\Delta\text{BS}$.
- [ ] Verify that all data lookups respect chronological ordering (no leakage).
- [ ] Export extended predictions CSV with all V2 diagnostic columns.
