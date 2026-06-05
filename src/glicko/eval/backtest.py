"""Rolling-origin backtest.

rolling-origin backtest:

- Deterministic chronology via periodization + stable sorting.
- Predict using pre-period snapshot (incl. inactivity uncertainty growth).
- Update ratings in batch per rating period (simultaneous updates).
- Evaluate using Brier score on *discrete* S in {0, 0.5, 1}.

Supports:
- Team mode: 2 Game objects per match (home team vs away team).
- Player mode: up to 22 Game objects per match (each player vs opposing team).
  Uses team ratings as opponent aggregate (Spec §2.4 Option A).hy
  Optionally applies position-based weights (Spec §18).
- Hybrid mode: team + player entities updated in parallel.
  Prediction uses team ratings; player ratings updated alongside.
"""

from __future__ import annotations

from datetime import date
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from glicko.config import GlickoConfig
from glicko.core.glicko1 import glicko1_period_update, inflate_rd_glicko1
from glicko.core.glicko2 import glicko2_period_update, to_mu_phi, to_R_RD
from glicko.core.periodization import assign_period_index, compute_period_key
from glicko.core.predict import predict_home_E
from glicko.core.registry import EntityRegistry
from glicko.data.loader import extract_lineup_ids
from glicko.eval.metrics import (
	brier_score_expected,
	calibration_table,
	multiclass_log_loss_1x2_losses,
	outcome_calibration_table,
	ranked_probability_score_losses_1x2,
	accuracy_1x2,
)
from glicko.extensions.draw_model import (
	DavidsonParams,
	OrderedLogitParams,
	fit_davidson,
	fit_ordered_logit,
	outcome_to_ordinal,
	predict_davidson_from_home_E,
	predict_ordered_logit_from_home_E,
)
from glicko.extensions.dominance import compute_dominance_weight
from glicko.extensions.form import FormTracker, standardized_residual
from glicko.extensions.market import consensus_market_probs, market_expected_score
from glicko.extensions.mov import mov_S_tilde, mov_S_tilde_surprise_adjusted
from glicko.extensions.stacking import (
	StackingParams,
	build_stacking_feature_map,
	build_stacking_history_arrays,
	fit_stacking_model,
	predict_stacked_home_E,
	stacking_feature_names,
)
from glicko.extensions.positions import compute_position_weights
from glicko.extensions.team_home_advantage import TeamHomeAdvantageTracker
from glicko.extensions.tactical import TacticalLookup
from glicko.extensions.unbeaten import UnbeatenStreakTracker
from glicko.io.storage import write_current_ratings, write_predictions, write_ratings_history
from glicko.types import EntityKey, EntityState, Game

logger = logging.getLogger(__name__)

def _draw_history_arrays(
	draw_history: list[tuple[int, float, int]],
	*,
	current_period: int,
	config: GlickoConfig,
) -> tuple[np.ndarray, np.ndarray] | None:
	"""Build chronological training arrays for learned draw models."""
	if config.draw_model not in ("ordered_logit", "davidson"):
		return None
	if len(draw_history) < int(config.ordered_logit_min_matches):
		return None

	rows = draw_history
	if config.ordered_logit_refit_mode == "rolling":
		assert config.ordered_logit_window_periods is not None
		min_period = int(current_period) - int(config.ordered_logit_window_periods)
		rows = [row for row in draw_history if int(row[0]) >= min_period]
		if len(rows) < int(config.ordered_logit_min_matches):
			return None
	if len({int(row[2]) for row in rows}) < 3:
		return None

	home_E_scalar = np.asarray([float(row[1]) for row in rows], dtype=float)
	y = np.asarray([int(row[2]) for row in rows], dtype=int)
	return (home_E_scalar, y)


def _fit_stacking_model_for_period(
	stacking_history: list[tuple[int, dict[str, float], float]],
	*,
	current_period: int,
	config: GlickoConfig,
	stacking_params: StackingParams | None,
) -> StackingParams | None:
	"""Chronologically refit the stacking model at period start."""
	if not config.stacking_enabled:
		return stacking_params

	feature_names = stacking_feature_names(config)
	arrays = build_stacking_history_arrays(
		stacking_history,
		current_period=int(current_period),
		feature_names=feature_names,
		refit_mode=str(config.stacking_refit_mode),
		window_periods=config.stacking_window_periods,
		min_matches=int(config.stacking_min_matches),
	)
	if arrays is None:
		return None

	X_hist, y_hist, _n_fit = arrays
	try:
		return fit_stacking_model(
			X_hist, # X_hist is the feature vector for the match
			y_hist, # y_hist is the actual outcome of the match
			feature_names=feature_names, 
			model=config.stacking_model,
			l2=float(config.stacking_l2),
			l1_ratio=float(config.stacking_l1_ratio),
			max_iter=int(config.stacking_max_iter),
			fitted_period=int(current_period),
			initial_params=stacking_params,
		)
	except Exception as exc:
		logger.warning(
			"Stacking fit failed at period %s; using raw home_E fallback: %s",
			current_period,
			exc,
		)
		return None


def _require_cols(df: pd.DataFrame, cols: list[str]) -> None:
	missing = [c for c in cols if c not in df.columns]
	if missing:
		raise ValueError(f"matches_df is missing required columns: {missing}")


def _ensure_periodization(matches_df: pd.DataFrame, config: GlickoConfig) -> pd.DataFrame:
	"""Ensure `period_key` and `period_index` exist and enforce deterministic sort.
	
	Note [Determinism]: The entire backtest hinges on a stable, deterministic ordering. 
	By explicitly sorting by `(period_index, date, match_id)` using mergesort (which is stable),
	we prevent any platform-specific row ordering from leaking into the results.
	"""
	df = matches_df.copy()
	if "period_key" not in df.columns:
		df["period_key"] = compute_period_key(df, config.period_mode)
	if "period_index" not in df.columns:
		df = assign_period_index(df, period_key_col="period_key")
	else:
		# Still enforce spec ordering.
		df = df.sort_values(["period_index", "date", "match_id"], kind="mergesort")
	return df


def _as_match_date(value: Any) -> date:
	"""Convert a dataframe match-date value into a plain calendar date."""
	return pd.Timestamp(value).normalize().date()


def _inactivity_dt_for_state(
	state: EntityState,
	*,
	config: GlickoConfig,
	current_period: int,
	current_date: date,
) -> float:
	"""Map inactivity into an effective Δt used for RD / phi growth."""
	period_dt = float(max(0, int(current_period) - int(state.last_active_period)))
	if config.inactivity_mode == "periods":
		return period_dt

	if state.last_active_date is None:
		return period_dt

	days_since_last = (current_date - state.last_active_date).days
	if days_since_last <= 0:
		return 0.0

	return float(
		max(
			0.0,
			(float(days_since_last) - float(config.inactivity_grace_days))
			/ float(config.inactivity_unit_days),
		)
	)


def _effective_state_for_period(
	state: EntityState,
	*,
	config: GlickoConfig,
	current_period: int,
	current_date: date,
) -> EntityState:
	"""Return a copy of `state` with inactivity uncertainty applied for this period.

	This implements the spec's "inactivity growth" for *using* ratings at the
	start of a rating period, without mutating the stored base state.

	Note [Snapshot Invariants]: We intentionally do **not** update `last_active_period` here
	because this effective state is ephemeral. It represents "what the system thinks
	the entity's strength is right now", given they haven't played recently. The 
	base state is only permanently mutated during the batch update phase.
	"""
	eff = state.copy()
	dt = _inactivity_dt_for_state(
		state,
		config=config,
		current_period=int(current_period),
		current_date=current_date,
	)

	if dt == 0:
		return eff

	if config.rating_system == "glicko1":
		if config.c is None:
			raise ValueError("Glicko-1 requires config.c")
		eff.RD = float(inflate_rd_glicko1(eff.RD, config.c, cast(int, dt), config.rd_max))
		return eff

	# Glicko-2: phi*(dt) = sqrt(phi^2 + dt*sigma^2), convert back.
	mu, phi = to_mu_phi(eff.R, eff.RD, config.scale)
	phi_star = float(np.sqrt(phi * phi + float(dt) * (float(eff.sigma) ** 2)))
	R_new, RD_new = to_R_RD(mu, phi_star, config.scale)
	eff.R = float(R_new)
	eff.RD = float(RD_new)
	return eff


def _build_player_games(
	row: pd.Series,
	side: str,
	*,
	opp_team_key: EntityKey,
	opp_team_eff: EntityState,
	S_update: float,
	omega: float,
	config: GlickoConfig,
	registry: EntityRegistry,
	current_period: int,
) -> dict[EntityKey, Game]:
	"""Build per-player Game objects for one side of a match.

	Each player plays one "game" against the opposing team's aggregate rating.
	Weights sum to 1.0 per side.

	Note [Position Weighting]: If enabled, weights are distributed based on tactical position 
	(e.g., attackers might get more weight for a win). Otherwise, they are distributed 
	uniformly (1/N). Sum of weights per team is strictly 1.0 before the dominance multiplier 
	is applied, ensuring we don't artificially inflate the total information in the system.

	Returns:
		Mapping from player EntityKey to their Game object.
	"""
	player_ids = extract_lineup_ids(row, side)  # type: ignore[arg-type]
	if not player_ids:
		return {}

	# Determine per-player weights.
	if config.position_weights_enabled:
		weights = compute_position_weights(row, side, config)  # type: ignore[arg-type]
		# Fall back to uniform for any players not in the weights dict
		# (e.g., if Y-coordinate data is missing for some).
		for pid in player_ids:
			if pid not in weights:
				weights[pid] = 1.0 / len(player_ids)
		# Re-normalize after adding any fallback entries.
		total_w = sum(weights.get(pid, 0.0) for pid in player_ids)
		if total_w > 0:
			weights = {pid: weights.get(pid, 0.0) / total_w for pid in player_ids}
		else:
			weights = {pid: 1.0 / len(player_ids) for pid in player_ids}
	else:
		# Uniform 1/N (Spec §2.4).
		n = len(player_ids)
		weights = {pid: 1.0 / n for pid in player_ids}

	result: dict[EntityKey, Game] = {}
	for pid in player_ids:
		p_key: EntityKey = ("player", pid)
		# Ensure player entity exists in the registry.
		if registry.get(p_key) is None:
			p_state = registry.get_or_create(p_key, match_date=row["date"])
			p_state.last_active_period = int(current_period)
			p_state.last_active_date = _as_match_date(row["date"])

		player_weight = weights.get(pid, 1.0 / len(player_ids))
		result[p_key] = Game(
			opp_key=opp_team_key,
			opp_R=float(opp_team_eff.R),
			opp_RD=float(opp_team_eff.RD),
			S=S_update,
			weight=float(player_weight * omega),
		)
	return result


def _initialise_backtest_lookups(
	config: GlickoConfig,
	*,
	is_player_mode: bool,
	team_attributes_csv: str | None,
	player_csv: str | None,
	player_attributes_csv: str | None,
) -> tuple[TacticalLookup | None, Any | None, Any | None]:
	"""Build optional extension lookups without hiding setup order."""
	tactical_lookup: TacticalLookup | None = None
	if getattr(config, "stacking_tactical_gap_enabled", False):
		if team_attributes_csv is not None:
			tactical_lookup = TacticalLookup(team_attributes_csv)
		else:
			logger.warning(
				"Tactical features enabled but no team_attributes_csv provided; "
				"tactical shift and gaps will be 0 for all matches."
			)

	fifa_lookup: Any | None = None
	age_lookup: Any | None = None
	
	needs_fifa = config.fifa_prior_enabled or getattr(config, "stacking_lineup_enabled", False)
	if needs_fifa and player_attributes_csv is not None:
		from glicko.extensions.fifa import PlayerAttributesLookup
		fifa_lookup = PlayerAttributesLookup(player_attributes_csv)

	if is_player_mode and config.age_volatility_enabled and player_csv is not None:
		from glicko.extensions.age import PlayerLookup
		age_lookup = PlayerLookup(player_csv)

	return tactical_lookup, fifa_lookup, age_lookup


from glicko.extensions.rolling_stats import RollingDominanceTracker

def _initialise_backtest_trackers(
	config: GlickoConfig,
) -> tuple[FormTracker | None, UnbeatenStreakTracker | None, TeamHomeAdvantageTracker | None, RollingDominanceTracker | None]:
	"""Create prediction-layer trackers used during the rolling backtest."""
	form_tracker: FormTracker | None = None
	if config.form_enabled:
		form_tracker = FormTracker(rho=float(config.form_rho), residual_clip=float(config.form_residual_clip))

	unbeaten_tracker: UnbeatenStreakTracker | None = None
	if config.unbeaten_enabled:
		unbeaten_tracker = UnbeatenStreakTracker()

	team_home_tracker: TeamHomeAdvantageTracker | None = None
	if config.team_home_advantage_enabled:
		team_home_tracker = TeamHomeAdvantageTracker(
			baseline_R=float(config.home_advantage_R),
			alpha=float(config.team_home_advantage_alpha),
			k_R=float(config.team_home_advantage_k_R),
		)

	rolling_dominance_tracker: RollingDominanceTracker | None = None
	if getattr(config, "stacking_rolling_dominance_enabled", False):
		rolling_dominance_tracker = RollingDominanceTracker()

	return form_tracker, unbeaten_tracker, team_home_tracker, rolling_dominance_tracker


def _fit_draw_model_for_period(
	draw_history: list[tuple[int, float, int]],
	*,
	current_period: int,
	config: GlickoConfig,
	draw_model_params: OrderedLogitParams | DavidsonParams | None,
) -> OrderedLogitParams | DavidsonParams | None:
	"""Chronologically refit the active draw model at period start."""
	if config.draw_model not in ("ordered_logit", "davidson"):
		return draw_model_params

	arrays = _draw_history_arrays(draw_history, current_period=int(current_period), config=config)
	if arrays is None:
		return None

	home_E_hist, y_hist = arrays
	try:
		if config.draw_model == "ordered_logit":
			return fit_ordered_logit(
				home_E_hist,
				y_hist,
				l2=float(config.ordered_logit_l2),
				initial_params=draw_model_params if isinstance(draw_model_params, OrderedLogitParams) else None,
			)
		return fit_davidson(
			home_E_hist,
			y_hist,
			l2=float(config.ordered_logit_l2),
			initial_params=draw_model_params if isinstance(draw_model_params, DavidsonParams) else None,
		)
	except Exception as exc:
		logger.warning(
			"%s fit failed at period %s; using scalar home_E fallback: %s",
			"Ordered-logit" if config.draw_model == "ordered_logit" else "Davidson",
			current_period,
			exc,
		)
		return None


def run_backtest(
	matches_df: pd.DataFrame,
	config: GlickoConfig,
	*,
	output_dir: str | Path | None = None,
	return_predictions: bool = False,
	return_current_ratings: bool = False,
	return_tracker_state: bool = False,
	include_historical_ratings: bool = False,
	team_attributes_csv: str | None = None,
	player_csv: str | None = None,
	player_attributes_csv: str | None = None,
	eval_seasons: set[str] | None = None,
) -> dict[str, Any]:
	"""Run a rolling-origin backtest.

	The backtest is "online" at the rating-period level:
	- For each period: predict all matches using a pre-period snapshot;
	  then apply updates simultaneously.

	Note [The Golden Period Loop]:
	This function strictly enforces the invariants from Spec §11:
	  1. Snapshot entity states at the start of the period.
	  2. Derive effective states (apply inactivity growth).
	  3. Predict match outcomes using only effective states and prediction-time covariates.
	  4. Build Game arrays using effective opponent states.
	  5. Apply updates in batch simultaneously at the end of the period.
	This strict separation prevents "within-period leakage" where match A's result 
	influences the prediction of match B in the same period.

	Args:
		matches_df: canonical match dataframe (can be raw loader output)
		config: validated configuration
		output_dir: if provided, write `predictions.csv` and `current_ratings.csv`
		return_predictions: include predictions dataframe in the return dict
		return_current_ratings: include a snapshot of all entity states and draw
		    model history in the return dict (for downstream simulation)
		return_tracker_state: include snapshots of all prediction-time trackers
		    (form, unbeaten, team home advantage) and period metadata in the
		    return dict, enabling live simulation to resume from this checkpoint
		team_attributes_csv: path to Team_Attributes.csv for tactical lookup
		player_csv: path to Player.csv for age lookup
		player_attributes_csv: path to Player_Attributes.csv for FIFA lookup

	Returns:
		A dict with at least: brier, n_predictions, and config summary.
	"""
	if config.draw_model not in ("none", "ordered_logit", "davidson"):
		raise NotImplementedError(
			f"draw_model={config.draw_model!r} is not implemented yet; "
			"currently supported: 'none', 'ordered_logit', 'davidson'"
		)

	_require_cols(
		matches_df,
		[
			"match_id",
			"date",
			"season",
			"stage",
			"home_team_id",
			"away_team_id",
			"S_home",
		],
	)

	is_player_mode = config.rating_mode in ("player", "hybrid")

	df = matches_df.copy()
	# Ensure stable dtypes.
	df["match_id"] = df["match_id"].astype(int)
	df["home_team_id"] = df["home_team_id"].astype(int)
	df["away_team_id"] = df["away_team_id"].astype(int)
	df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
	if "S_away" not in df.columns:
		df["S_away"] = 1.0 - df["S_home"].astype(float)

	# Deterministic chronology.
	df = _ensure_periodization(df, config)

	# --- Construct V2 extension lookups and trackers ---
	tactical_lookup, fifa_lookup, age_lookup = _initialise_backtest_lookups(
		config,
		is_player_mode=is_player_mode,
		team_attributes_csv=team_attributes_csv,
		player_csv=player_csv,
		player_attributes_csv=player_attributes_csv,
	)
	registry = EntityRegistry(config, fifa_lookup=fifa_lookup, age_lookup=age_lookup) # registry holds base states without inactivity growth applied
	form_tracker, unbeaten_tracker, team_home_tracker, rolling_dominance_tracker = _initialise_backtest_trackers(config)

	pred_rows: list[dict[str, Any]] = [] # pred_rows is the list of predictions for each match, which will be converted to a DataFrame at the end; we build it incrementally during the backtest loop
	draw_history: list[tuple[int, float, int]] = [] # draw_history is a chronological list of tuples (period_index, home_E_scalar, outcome) used to fit the draw model; it grows over time as we observe more matches and outcomes
	stacking_history: list[tuple[int, dict[str, float], float]] = [] # stacking_history is a chronological list of tuples (period_index, feature_map, S_home) used to fit the stacking model; it grows over time as we observe more matches and outcomes, and is used to build the training arrays for the stacking model refit at each period
	historical_ratings: list[dict[str, Any]] = [] # historical_ratings is a list of snapshots of all entity ratings at the end of each period, along with period metadata; it's only populated if include_historical_ratings is True, and can be used for analysis or visualization of rating trajectories over time
	last_season: str | None = None # last_season tracks the season of the last processed period, used to detect season boundaries for optional form/unbeaten/home advantage resets and shock application
	mid_season_applied: bool = False # mid_season_applied tracks whether the mid-season shock has been applied in the current season, to ensure it's only applied once per season if enabled
	draw_model_params: OrderedLogitParams | DavidsonParams | None = None
	stacking_params: StackingParams | None = None

	# Iterate rating periods in chronological order.
	# Note [Chronology]: By strictly ascending through periods, we guarantee no future data leaks.
	periods = df["period_index"].dropna().astype(int).unique().tolist() 
	# defensive: ensure periods are ints, not floats, for downstream indexing and comparisons; also ensures NaN periods are ignored if assign_period_index didn't fill them in for some reason
	periods.sort()
	# defensive: ensure periods are processed in sorted order, even if assign_period_index didn't fully sort them (e.g., due to NaNs or pre-existing period_index)

	for t in periods:
		stacking_params = _fit_stacking_model_for_period(
			stacking_history,
			current_period=int(t),
			config=config,
			stacking_params=stacking_params,
		)
		draw_model_params = _fit_draw_model_for_period(
			draw_history,
			current_period=int(t),
			config=config,
			draw_model_params=draw_model_params,
		)

		events_t = df.loc[df["period_index"] == t].sort_values(["date", "match_id"], kind="mergesort")
		# events_t should already be sorted by assign_period_index, but re-sort here to be defensive and ensure spec-aligned ordering (Spec §3.1): by date, then match_id, both with stable sorting to preserve any pre-existing order.
		period_start_date = _as_match_date(events_t["date"].iloc[0]) # period_start_date is the date of the earliest match in this period, used for calculating inactivity growth and as the "current date" for the effective state snapshot; we take it from the first match in events_t, which is sorted by date, to ensure it's the true start date of the period
		period_end_date = pd.Timestamp(events_t["date"].max()).normalize() # period_end_date is the date of the latest match in this period, used for updating last_active_date after processing all matches; we take it from the max date in events_t to ensure it's the true end date of the period, even if matches are not perfectly sorted by date within the period
		period_draw_history: list[tuple[int, float, int]] = [] # period_draw_history is a temporary list of draw history tuples for matches in this period, which will be appended to the overall draw_history at the end of the period; we build it incrementally during the match loop, and it allows us to fit the draw model at the start of the next period using only past data, example: if we are in period t, we build period_draw_history for all matches in period t, and then at the start of period t+1, we fit the draw model using draw_history which includes all tuples from previous periods plus the tuples from period_draw_history of period t, ensuring no future data leaks into the draw model fitting. example value: [(0, 0.45, 1), (0, 0.30, 0), (0, 0.25, 2)] where each tuple is (period_index, home_E_scalar, outcome) for a match in the current period t; we then extend draw_history with period_draw_history at the end of the period loop to make these tuples available for fitting the draw model at the start of the next period. This way, the draw model is always fit using only data from completed periods, and never sees any matches from the current or future periods during its fitting process.

		# Ensure team entities exist before snapshotting.
		for _, row in events_t.iterrows():
			h_key: EntityKey = ("team", int(row["home_team_id"]))
			a_key: EntityKey = ("team", int(row["away_team_id"]))
			# Important: first appearance should not accumulate fictitious inactivity.
			if registry.get(h_key) is None:
				h_lineup = extract_lineup_ids(row, "home")
				h_state = registry.get_or_create(h_key, match_date=row["date"], lineup_ids=h_lineup)
				h_state.last_active_period = int(t)
				h_state.last_active_date = _as_match_date(row["date"])
			if registry.get(a_key) is None:
				a_lineup = extract_lineup_ids(row, "away")
				a_state = registry.get_or_create(a_key, match_date=row["date"], lineup_ids=a_lineup)
				a_state.last_active_period = int(t)
				a_state.last_active_date = _as_match_date(row["date"])

		curr_season = str(events_t["season"].iloc[0])
		curr_stage = int(events_t["stage"].iloc[0])

		# Optional: reset form signal at season boundaries (avoid carrying "form"
		# across long breaks).
		if (
			form_tracker is not None
			and config.form_reset_on_season
			and last_season is not None
			and curr_season != last_season
		):
			form_tracker.reset_all()
		if (
			unbeaten_tracker is not None
			and config.unbeaten_reset_on_season
			and last_season is not None
			and curr_season != last_season
		):
			unbeaten_tracker.reset_all()
		if (
			team_home_tracker is not None
			and config.team_ha_reset_on_season
			and last_season is not None
			and curr_season != last_season
		):
			team_home_tracker.reset_all()

		if config.shock_enabled:
			if last_season is not None and curr_season != last_season:
				registry.apply_structural_shock(
					decay_factor=config.shock_season_decay,
					rd_boost=config.shock_season_rd_boost,
					reset_sigma=config.shock_season_reset_sigma,
				)
				mid_season_applied = False
			elif curr_stage >= config.shock_mid_stage and not mid_season_applied:
				registry.apply_structural_shock(
					decay_factor=config.shock_mid_decay,
					rd_boost=config.shock_mid_rd_boost,
					reset_sigma=config.shock_mid_reset_sigma,
				)
				mid_season_applied = True

		last_season = curr_season

		# Note [Snapshot Isolation]: We copy the entire registry to `base_snapshot`. 
		# This guarantees that all predictions and opponent representations (the `opp_R`/`opp_RD` in Game objects)
		# are frozen in time at the start of the period.
		base_snapshot = registry.snapshot()
		# Effective snapshot applies inactivity growth for *using* ratings at period start.
		eff_snapshot: dict[EntityKey, EntityState] = {
			k: _effective_state_for_period(
				v,
				config=config,
				current_period=int(t),
				current_date=period_start_date,
			)
			for k, v in base_snapshot.items()
		}
		prediction_form_tracker = form_tracker.snapshot() if form_tracker is not None else None
		prediction_unbeaten_tracker = unbeaten_tracker.snapshot() if unbeaten_tracker is not None else None
		prediction_team_home_tracker = team_home_tracker.snapshot() if team_home_tracker is not None else None
		prediction_rolling_dominance_tracker = rolling_dominance_tracker.snapshot() if rolling_dominance_tracker is not None else None

		games_by_entity: dict[EntityKey, list[Game]] = {} # games_by_entity is a mapping from each EntityKey (team or player) to the list of Game objects they are involved in for this period; we build this incrementally during the match loop, and it's used to apply batch updates at the end of the period according to the Glicko-1 or Glicko-2 formulas, ensuring that all entities are updated simultaneously based on their performance in this period without any within-period leakage
		activity_date_by_entity: dict[EntityKey, date] = {} # activity_date_by_entity is a mapping from each EntityKey to the date of their most recent match in this period; we update this incrementally during the match loop, and it's used to update the last_active_date for each entity at the end of the period, ensuring that inactivity growth is calculated correctly for the next period based on the true last active date of each entity

		# 1) Predict & build games for each match in this period.
		# Note [Separation of Concerns]: Predictions use prediction-time covariates only (e.g., Form, Unbeaten, Tactical).
		# They CANNOT use post-match statistics like goals scored.
		for _, row in events_t.iterrows():
			h_key = ("team", int(row["home_team_id"]))
			a_key = ("team", int(row["away_team_id"]))
			match_date = _as_match_date(row["date"])
			h_eff = eff_snapshot[h_key]
			a_eff = eff_snapshot[a_key]

			# Prediction uses team ratings regardless of rating_mode (Spec §2.4).
			team_home_advantage_R = float(config.home_advantage_R)
			if prediction_team_home_tracker is not None:
				team_home_advantage_R = float(prediction_team_home_tracker.get(h_key))
			base_H = team_home_advantage_R
			# home_E_base is the predicted home win probability from ratings alone, before applying any prediction-layer covariate shifts (form, unbeaten, tactical, market, stacking).
			home_E_base = predict_home_E(
				rating_system=config.rating_system,
				home_state=h_eff,
				away_state=a_eff,
				home_advantage_R=base_H,
				config=config,
			)

			home_form = 0.0
			away_form = 0.0
			form_delta_R = 0.0
			# form tracker will track an exponentially weighted residual of past match outcomes vs expected, capped by config.form_residual_clip to avoid extreme values dominating the predictions; beta controls how strongly form impacts the ratings-based prediction (home_E_base), by mapping form difference into an additive shift in the home advantage term (form_delta_R) used when predicting home_E. This allows form to increase or decrease the predicted home win probability based on recent performance relative to expectations.
			if prediction_form_tracker is not None:
				home_form = float(prediction_form_tracker.get(h_key))
				away_form = float(prediction_form_tracker.get(a_key))
				form_delta_R = float(config.form_beta_R) * (home_form - away_form)

			unbeaten_home = 0
			unbeaten_away = 0
			unbeaten_delta_R = 0.0
			# unbeaten tracker will track the current unbeaten streak in terms of consecutive matches without a loss (for both home and away teams), capped by config.unbeaten_cap_matches to prevent excessively long streaks from dominating the predictions; beta maps the difference in unbeaten streaks into an additive shift in the home advantage term (unbeaten_delta_R), allowing teams on longer unbeaten runs to receive a boost in their predicted win probability.
			if prediction_unbeaten_tracker is not None:
				unbeaten_home = min(
					int(prediction_unbeaten_tracker.get(h_key)),
					int(config.unbeaten_cap_matches),
				)
				unbeaten_away = min(
					int(prediction_unbeaten_tracker.get(a_key)),
					int(config.unbeaten_cap_matches),
				)
				unbeaten_delta_R = float(config.unbeaten_beta_R) * float(unbeaten_home - unbeaten_away)

			market_home_prob = float("nan")
			market_draw_prob = float("nan")
			market_away_prob = float("nan")
			market_pH = float("nan")
			market_pD = float("nan")
			market_pA = float("nan")
			market_home_E = float("nan")
			# market benchmark
			if config.market_benchmark_enabled:
				market_home_prob, market_draw_prob, market_away_prob = consensus_market_probs(row, list(config.market_bookmakers))
				market_pH = float(market_home_prob)
				market_pD = float(market_draw_prob)
				market_pA = float(market_away_prob)
				market_home_E = float(market_expected_score(market_home_prob, market_draw_prob))

			# home_E_base_scalar is the predicted home win probability used as a baseline for the stacking model, which may be shifted by the prediction-layer covariates (form, unbeaten, tactical) to produce the final home_E_scalar input to the stacking model. If no covariates are enabled, home_E_base_scalar is simply home_E_base. If covariates are enabled, home_E_base_scalar incorporates their combined effect as an additive shift in the home advantage term when predicting home_E. This allows the stacking model to learn on top of a more informed baseline prediction that includes the effects of form, unbeaten streaks, and tactical factors, rather than just the raw ratings-based prediction.
			home_E_base_scalar = float(home_E_base)
			total_prediction_shift_R = float(form_delta_R + unbeaten_delta_R)
			# calculate home_E from actual rating + tactical shift + form shift + unbeaten shift
			if total_prediction_shift_R != 0.0:
				home_E_base_scalar = float(
					predict_home_E(
						rating_system=config.rating_system,
						home_state=h_eff,
						away_state=a_eff,
						home_advantage_R=base_H + total_prediction_shift_R,
						config=config,
					)
				)

			extra_features = {}
			if config.stacking_lineup_enabled:
				from glicko.extensions.fifa import compute_lineup_quality_gaps
				h_mean_gap, h_top3_gap = compute_lineup_quality_gaps(row, match_date, fifa_lookup)
				extra_features["lineup_rating_gap"] = h_mean_gap
				extra_features["star_power_gap"] = h_top3_gap

			# We check if the stacking formation feature is enabled. If so, we compute the
			# difference in midfield density (derived from player Y-coordinates on the pitch)
			# to capture tactical formation matchups (e.g., 4-5-1 vs 4-3-3 midfield battle).
			if config.stacking_formation_enabled:
				from glicko.extensions.positions import compute_midfield_density_gap
				extra_features["midfield_density_gap"] = compute_midfield_density_gap(row)

			if config.stacking_tactical_gap_enabled:
				from glicko.extensions.tactical import tactical_raw_gaps
				raw_gaps = tactical_raw_gaps(int(row["home_team_id"]), int(row["away_team_id"]), match_date, tactical_lookup)
				extra_features.update(raw_gaps)

			if config.stacking_rolling_dominance_enabled:
				if prediction_rolling_dominance_tracker is not None:
					poss_gap, sot_gap = prediction_rolling_dominance_tracker.get_gaps(h_key, a_key)
					extra_features["rolling_possession_gap"] = poss_gap
					extra_features["rolling_sot_gap"] = sot_gap

			stacking_feature_map = build_stacking_feature_map(
				home_E_base_scalar=home_E_base_scalar,
				home_RD=float(h_eff.RD),
				away_RD=float(a_eff.RD),
				form_delta_R=float(form_delta_R),
				unbeaten_delta_R=float(unbeaten_delta_R),
				team_home_advantage_R=float(team_home_advantage_R),
				market_home_E=float(market_home_E),
				extra_features=extra_features,
			)

			home_E_scalar = float(home_E_base_scalar)
			if stacking_params is not None: 
				# home_E from stacking	
				home_E_scalar = float(predict_stacked_home_E(stacking_feature_map, stacking_params))

			home_win_prob = float("nan")
			draw_prob = float("nan")
			away_win_prob = float("nan")
			home_E = float(home_E_scalar)
			ordered_logit_n_fit = float("nan")
			davidson_n_fit = float("nan")
			if config.draw_model == "ordered_logit" and isinstance(draw_model_params, OrderedLogitParams):
				home_win_prob, draw_prob, away_win_prob = predict_ordered_logit_from_home_E(
					home_E_scalar,
					draw_model_params,
				)
				home_E = float(home_win_prob + 0.5 * draw_prob)
				ordered_logit_n_fit = float(draw_model_params.n_fit)
			elif config.draw_model == "davidson" and isinstance(draw_model_params, DavidsonParams):
				home_win_prob, draw_prob, away_win_prob = predict_davidson_from_home_E(
					home_E_scalar,
					draw_model_params,
				)
				home_E = float(home_win_prob + 0.5 * draw_prob)
				davidson_n_fit = float(draw_model_params.n_fit)

			stacking_n_fit = float(stacking_params.n_fit) if stacking_params is not None else float("nan")

			mov_E_anchor = float("nan")
			mov_margin_scale = float("nan")

			# Update score term: discrete S by default, or MOV S~ if enabled.
			# Note [Update-time Features]: Margin of Victory (MOV) is processed here,
			# when building the Game object for the rating update, NOT when predicting the match.
			if config.mov_enabled and ("home_goals" in row) and ("away_goals" in row):
				# For the surprise-adjusted MOV model, we compute an "anchor" expected score (mov_E_anchor) using the same inputs as the prediction (including any prediction-layer covariate shifts), but with a fixed home advantage of 0. This represents the expected score purely based on the teams' effective ratings and the neutral baseline, without any home advantage. We then use this mov_E_anchor to adjust the margin of victory scaling in mov_S_tilde_surprise_adjusted, which allows the MOV adjustment to be sensitive to how surprising the outcome was relative to the teams' ratings. If the outcome was very surprising (e.g., a heavy underdog win), mov_E_anchor would be low, leading to a larger adjustment in S_home_update for a given goal margin. This allows the MOV adjustment to have a bigger impact on the rating update when the result was unexpected, which can help the model learn more effectively from surprising outcomes. If the simpler MOV model is used, we just compute S_home_update directly from the goal margin and lambda, without any adjustment based on the teams' ratings or the expected outcome.
				if config.mov_model == "surprise_adjusted":
					mov_E_anchor = float(
						predict_home_E(
							rating_system=config.rating_system,
							home_state=h_eff,
							away_state=a_eff,
							home_advantage_R=0.0,
							config=config,
						)
					)
					S_home_update, mov_margin_scale = mov_S_tilde_surprise_adjusted(
						S_home=float(row["S_home"]),
						home_E_neutral=mov_E_anchor,
						home_goals=int(row["home_goals"]),
						away_goals=int(row["away_goals"]),
						lambda_=config.mov_lambda,
					)
				else:
					S_home_update = float(
						mov_S_tilde(int(row["home_goals"]), int(row["away_goals"]), config.mov_lambda)
					)
				S_away_update = 1.0 - S_home_update
			else:
				S_home_update = float(row["S_home"])
				S_away_update = float(row["S_away"])

			# Update-time dominance weighting (confidence weight) if enabled.
			omega = 1.0
			if config.dominance_weighting_enabled:
				omega = float(compute_dominance_weight(row, config, score_home=S_home_update))

			pred_row: dict[str, Any] = {
				"match_id": int(row["match_id"]),
				"date": row["date"],
				"season": str(row["season"]),
				"stage": int(row["stage"]),
				"home_team_id": int(row["home_team_id"]),
				"away_team_id": int(row["away_team_id"]),
				"period_index": int(t),
				"home_R": float(h_eff.R),
				"home_RD": float(h_eff.RD),
				"home_sigma": float(h_eff.sigma),
				"away_R": float(a_eff.R),
				"away_RD": float(a_eff.RD),
				"away_sigma": float(a_eff.sigma),
				"home_E_base": float(home_E_base),
				"home_E_base_scalar": float(home_E_base_scalar),
				"home_E_scalar": float(home_E_scalar),
				"home_E": float(home_E),
				"S_home": float(row["S_home"]),
				"mov_S_home": float(S_home_update),
				"mov_S_away": float(S_away_update),
				"dominance_omega": float(omega),
				"stacking_n_fit": float(stacking_n_fit),
			}
			if config.mov_enabled and config.mov_model == "surprise_adjusted":
				pred_row["mov_E_anchor"] = float(mov_E_anchor)
				pred_row["mov_margin_scale"] = float(mov_margin_scale)
			if config.draw_model in ("ordered_logit", "davidson"):
				pred_row["home_win_prob"] = float(home_win_prob)
				pred_row["draw_prob"] = float(draw_prob)
				pred_row["away_win_prob"] = float(away_win_prob)
			if config.draw_model == "ordered_logit":
				pred_row["ordered_logit_n_fit"] = float(ordered_logit_n_fit)
			if config.draw_model == "davidson":
				pred_row["davidson_n_fit"] = float(davidson_n_fit)
			if prediction_team_home_tracker is not None:
				pred_row["team_home_advantage_R"] = float(team_home_advantage_R)
			if prediction_form_tracker is not None:
				pred_row["home_E_base"] = float(home_E_base)
				pred_row["form_home"] = float(home_form)
				pred_row["form_away"] = float(away_form)
				pred_row["form_delta_R"] = float(form_delta_R)
			if prediction_unbeaten_tracker is not None:
				pred_row["unbeaten_home"] = int(unbeaten_home)
				pred_row["unbeaten_away"] = int(unbeaten_away)
				pred_row["unbeaten_delta_R"] = float(unbeaten_delta_R)



			# Optional: add market benchmark (pre-match) columns.
			if config.market_benchmark_enabled:
				pred_row["market_home_prob"] = float(market_home_prob)
				pred_row["market_draw_prob"] = float(market_draw_prob)
				pred_row["market_away_prob"] = float(market_away_prob)
				pred_row["market_pH"] = float(market_pH)
				pred_row["market_pD"] = float(market_pD)
				pred_row["market_pA"] = float(market_pA)
				pred_row["market_home_E"] = float(market_home_E)

			pred_rows.append(pred_row)
			if config.stacking_enabled:
				stacking_history.append(
					(
						int(t),
						dict(stacking_feature_map),
						float(row["S_home"]),
					)
				)
			period_draw_history.append(
				(
					int(t),
					float(home_E_scalar),
					int(outcome_to_ordinal(float(row["S_home"]))),
				)
			)

			if team_home_tracker is not None:
				# Direction 2: Calculate Neutral E (without any H) for the tracker
				if config.team_ha_double_count_fix == "direction2_tracker_neutral":
					E_for_tracker = float(
						predict_home_E(
							rating_system=config.rating_system,
							home_state=h_eff,
							away_state=a_eff,
							home_advantage_R=0.0,
							config=config,
						)
					)
				else:
					E_for_tracker = float(home_E_base)
					
				team_home_tracker.update_from_home_result(
					h_key,
					S=float(row["S_home"]),
					E=E_for_tracker,
					update_version=config.team_ha_update_version,
				)

			# Update form online from the *base* residual (excluding form adjustment).
			if form_tracker is not None:
				r_star = standardized_residual(
					float(row["S_home"]),
					float(home_E_base),
					clip=float(config.form_residual_clip),
				)
				form_tracker.update_from_home_residual(h_key, a_key, r_star)
			if unbeaten_tracker is not None:
				unbeaten_tracker.update_from_match_result(
					h_key,
					a_key,
					float(row["S_home"]),
				)

			if rolling_dominance_tracker is not None:
				rolling_dominance_tracker.update_from_match(
					h_key,
					a_key,
					row
				)

			# 2) Build per-entity games for this rating period.
			# --- Team-mode games (always created for team and hybrid modes) ---
			if config.rating_mode in ("team", "hybrid"):
				# Direction 1: Core aware of H
				a_eff_R_for_home = float(a_eff.R)
				h_eff_R_for_away = float(h_eff.R)
				if config.team_ha_double_count_fix == "direction1_core_aware":
					a_eff_R_for_home -= float(team_home_advantage_R)
					h_eff_R_for_away += float(team_home_advantage_R)
					
				games_by_entity.setdefault(h_key, []).append(
					Game(
						opp_key=a_key,
						opp_R=a_eff_R_for_home,
						opp_RD=float(a_eff.RD),
						S=S_home_update,
						weight=float(omega),
					)
				) # we build the Game object for the home team (h_key) with the opponent being the away team (a_key), using a_eff_R_for_home which may have been adjusted for home advantage if direction1_core_aware is enabled; we also include the opponent's RD, the score S_home_update, and the dominance weight omega. This Game object will be used later to update the home team's rating based on this match.
				games_by_entity.setdefault(a_key, []).append(
					Game(
						opp_key=h_key,
						opp_R=h_eff_R_for_away,
						opp_RD=float(h_eff.RD),
						S=S_away_update,
						weight=float(omega),
					)
				)
				activity_date_by_entity[h_key] = match_date
				activity_date_by_entity[a_key] = match_date

			# --- Player-mode games (Spec §2.4, §18) ---
			# Note [Player Games]: In player mode, we create games for both teams' players, using the same opponent team ratings (adjusted for home advantage if direction1_core_aware is enabled) for all players on the same team. This means that all home players will have games against the away team's effective rating, and all away players will have games against the home team's effective rating, ensuring consistency in how player games are constructed relative to the team-level ratings and home advantage adjustments.
			if is_player_mode:
				# Direction 1: Core aware of H
				a_eff_R_for_home = float(a_eff.R)
				h_eff_R_for_away = float(h_eff.R)
				if config.team_ha_double_count_fix == "direction1_core_aware":
					a_eff_R_for_home -= float(team_home_advantage_R)
					h_eff_R_for_away += float(team_home_advantage_R)
					
				a_eff_for_home = a_eff.copy()
				a_eff_for_home.R = a_eff_R_for_home
				h_eff_for_away = h_eff.copy()
				h_eff_for_away.R = h_eff_R_for_away
				
				# Home players vs away team.
				home_player_games = _build_player_games(
					row, "home",
					opp_team_key=a_key,
					opp_team_eff=a_eff_for_home,
					S_update=S_home_update,
					omega=omega,
					config=config,
					registry=registry,
					current_period=int(t),
				) # home_player_games is a mapping from each home player EntityKey to their corresponding Game object for this match, built using the _build_player_games function which takes into account the opponent team's effective rating (a_eff_for_home), the score update S_home_update, the dominance weight omega, and other contextual information from the row and registry. This allows us to create individualized games for each player based on the team-level matchup and the match outcome. We then iterate over these home_player_games and add them to the games_by_entity mapping, and also update the activity_date_by_entity for each player to the match date, ensuring that their rating updates will be based on the correct opponent representation and that their last active date is accurately tracked for inactivity growth in future periods. 
				for p_key, game in home_player_games.items():
					games_by_entity.setdefault(p_key, []).append(game)
					activity_date_by_entity[p_key] = match_date

				# Away players vs home team.
				away_player_games = _build_player_games(
					row, "away",
					opp_team_key=h_key,
					opp_team_eff=h_eff_for_away,
					S_update=S_away_update,
					omega=omega,
					config=config,
					registry=registry,
					current_period=int(t),
				)
				for p_key, game in away_player_games.items():
					games_by_entity.setdefault(p_key, []).append(game)
					activity_date_by_entity[p_key] = match_date

		# Refresh snapshot for player entities created during game building.
		if is_player_mode:
			# We need effective states for newly-registered player entities too.
			for key in list(games_by_entity.keys()):
				if key not in eff_snapshot:
					base_state = registry.get(key)
					if base_state is not None:
						base_snapshot[key] = base_state.copy()
						eff_snapshot[key] = _effective_state_for_period(
							base_state,
							config=config,
							current_period=int(t),
							current_date=period_start_date,
						)

		# 3) Compute updates from snapshot and apply simultaneously.
		# Note [Simultaneous Batch Update]: The Glicko math assumes all games in a rating period 
		# are played simultaneously against opponents with known, fixed ratings. We compute the delta 
		# for everyone using the snapshot, and only apply the mutations below.

		updates: dict[EntityKey, EntityState] = {}
		# updates is a mapping from each EntityKey to their new EntityState after applying the Glicko update based on the games they played in this period; we build this mapping by iterating over each entity and their corresponding games in games_by_entity, using the base_snapshot to get the initial state for the update calculations, and then applying either glicko1_period_update or glicko2_period_update depending on the rating system. This allows us to calculate all updates based on a consistent snapshot of ratings at the start of the period, ensuring that the updates are simultaneous and there is no within-period leakage of rating changes affecting other updates.
		for key, games in games_by_entity.items():

			base_self = base_snapshot.get(key) # we get the base_self state from the base_snapshot, which represents the state of the entity at the start of the period before any matches are processed. This ensures that all updates are calculated based on a consistent snapshot of ratings at the start of the period, without any within-period leakage. However, if base_self is None, it means this entity was not present in the snapshot, which can happen if it was created during this period (e.g., a player who appears for the first time). In that case, we need to get its current state from the registry, since it won't be in the base_snapshot. This is necessary to ensure that we have a valid state for the entity to apply the update, even if it wasn't present at the start of the period. We then copy this state to use as the base_self for the update calculations.
			if base_self is None:
				# Entity was just created this period; use its current state.
				base_self = registry.get(key) # we go back to the registry to get the current state of the entity, which should exist since it was created during this period; this is necessary because it won't be in the base_snapshot which was taken at the start of the period before this entity was created. We need to use the actual current state of the entity for the update, rather than a non-existent snapshot.
				if base_self is None:
					continue
				base_self = base_self.copy()

			if config.rating_system == "glicko1":
				# For Glicko-1, we apply inactivity growth to the effective snapshot ratings used for the update, but we do NOT update sigma or apply inactivity growth to the base_self state, since Glicko-1 does not have a volatility parameter and the rating deviation already grows with inactivity. This means that for Glicko-1, the main effect of inactivity is through the increased RD in the effective snapshot, which leads to larger rating changes when an inactive player returns to play, but we don't need to adjust sigma or do anything special with the base_self state for inactivity.
				self_eff = eff_snapshot.get(key, base_self)
				R_new, RD_new = glicko1_period_update(self_eff, games, config.q)
				updates[key] = EntityState(
					R=float(R_new),
					RD=float(RD_new),
					sigma=float(base_self.sigma),
					last_active_period=int(t),
					last_active_date=activity_date_by_entity.get(key, period_start_date),
				)
			else:
				# For Glicko-2, we need to calculate inactivity growth for the base_self state to determine the correct sigma update, since sigma is affected by the volatility update which depends on the time since last activity. We also apply inactivity growth to the effective snapshot ratings used for the update, which affects the rating changes. This means that for Glicko-2, we need to carefully calculate inactivity growth for both the base_self state (to get the correct sigma update) and the effective snapshot (to get the correct rating updates), ensuring that both aspects of inactivity are properly accounted for in the period update. The _inactivity_dt_for_state function calculates the time difference for inactivity growth based on the last active period and date of the entity, and this is used in the glicko2_period_update function
				inactivity_dt = _inactivity_dt_for_state(
					base_self,
					config=config,
					current_period=int(t),
					current_date=period_start_date,
				) # we calculate inactivity_dt for the base_self state, which represents the time difference used for calculating inactivity growth in the Glicko-2 update; this is important because the sigma update in Glicko-2 depends on how long the entity has been inactive, so we need to get this right based on the last active period and date of the entity. We also pass this inactivity_dt to the glicko2_period_update function, which will use it to apply inactivity growth to the ratings and to calculate the new sigma.
				R_new, RD_new, sigma_new = glicko2_period_update(
					base_self,
					games,
					s=config.scale,
					tau=config.tau,
					epsilon=config.epsilon,
					max_iter=config.max_iter,
					fail_policy=config.volatility_fail_policy,
					current_period=int(t),
					inactivity_dt=inactivity_dt,
					link_function=config.link_function,
					student_t_nu=config.student_t_nu,
				)
				updates[key] = EntityState(
					R=float(R_new),
					RD=float(RD_new),
					sigma=float(sigma_new),
					last_active_period=int(t),
					last_active_date=activity_date_by_entity.get(key, period_start_date),
				)

		# Apply updates.
		for key, new_state in updates.items():
			cur = registry.get(key)
			if cur is None:
				# Shouldn't happen, but keep it safe.
				registry.get_or_create(key, match_date=pd.Timestamp.utcnow())
				cur = registry.get(key)
			assert cur is not None
			cur.R = float(new_state.R)
			cur.RD = float(new_state.RD)
			cur.sigma = float(new_state.sigma)
			cur.last_active_period = int(new_state.last_active_period)
			cur.last_active_date = new_state.last_active_date

		if include_historical_ratings:
			for key in sorted(registry.keys(), key=lambda item: (item[0], item[1])):
				state = registry.get(key)
				if state is None:
					continue
				historical_ratings.append(
					{
						"period_index": int(t),
						"date_end": period_end_date,
						"entity_type": str(key[0]),
						"entity_id": int(key[1]),
						"R": float(state.R),
						"RD": float(state.RD),
						"sigma": float(state.sigma),
					}
				)

		if config.draw_model in ("ordered_logit", "davidson") and period_draw_history:
			draw_history.extend(period_draw_history)

	pred_df = pd.DataFrame(pred_rows)
	if eval_seasons is not None and len(pred_df) > 0:
		pred_df = pred_df[pred_df["season"].isin(eval_seasons)].copy()

	if len(pred_df) > 0:
		# Enforce deterministic output order.
		pred_df = pred_df.sort_values(["date", "match_id"], kind="mergesort").reset_index(drop=True)
		S_home_arr = pred_df["S_home"].to_numpy(dtype=float)
		home_E_arr = pred_df["home_E"].to_numpy(dtype=float)
		home_E_scalar_arr = pred_df["home_E_scalar"].to_numpy(dtype=float)
		home_E_raw_scalar_arr = pred_df["home_E_base_scalar"].to_numpy(dtype=float)
		pred_df["brier_loss"] = (pred_df["S_home"].astype(float) - pred_df["home_E"].astype(float)) ** 2
		pred_df["brier_loss_scalar"] = (pred_df["S_home"].astype(float) - pred_df["home_E_scalar"].astype(float)) ** 2
		pred_df["brier_loss_raw_scalar"] = (
			pred_df["S_home"].astype(float) - pred_df["home_E_base_scalar"].astype(float)
		) ** 2
	else:
		S_home_arr = np.asarray([], dtype=float)
		home_E_arr = np.asarray([], dtype=float)
		home_E_scalar_arr = np.asarray([], dtype=float)
		home_E_raw_scalar_arr = np.asarray([], dtype=float)

	if "home_win_prob" in pred_df.columns:
		pred_df["log_loss_1x2"] = float("nan")
		pred_df["rps_loss"] = float("nan")
		model_1x2_mask = pred_df[["home_win_prob", "draw_prob", "away_win_prob"]].notna().all(axis=1)
		if int(model_1x2_mask.sum()) > 0:
			pred_df.loc[model_1x2_mask, "log_loss_1x2"] = multiclass_log_loss_1x2_losses(
				np.asarray(pred_df.loc[model_1x2_mask, "S_home"], dtype=float),
				np.asarray(pred_df.loc[model_1x2_mask, "home_win_prob"], dtype=float),
				np.asarray(pred_df.loc[model_1x2_mask, "draw_prob"], dtype=float),
				np.asarray(pred_df.loc[model_1x2_mask, "away_win_prob"], dtype=float),
			)
			pred_df.loc[model_1x2_mask, "rps_loss"] = ranked_probability_score_losses_1x2(
				np.asarray(pred_df.loc[model_1x2_mask, "S_home"], dtype=float),
				np.asarray(pred_df.loc[model_1x2_mask, "home_win_prob"], dtype=float),
				np.asarray(pred_df.loc[model_1x2_mask, "draw_prob"], dtype=float),
				np.asarray(pred_df.loc[model_1x2_mask, "away_win_prob"], dtype=float),
			)

	market_brier = float("nan")
	market_delta = float("nan")
	bss_vs_market = float("nan")
	market_n_predictions = 0
	market_multiclass_log_loss = float("nan")
	market_rps = float("nan")
	market_accuracy = float("nan")
	market_n_1x2_predictions = 0
	market_calibration_expected_score: pd.DataFrame | None = None
	market_mask = pd.Series(False, index=pred_df.index, dtype=bool)
	market_prob_mask = pd.Series(False, index=pred_df.index, dtype=bool)
	if "market_home_E" in pred_df.columns:
		pred_df["market_brier_loss"] = float("nan")
		market_mask = pred_df["market_home_E"].notna()
		market_n_predictions = int(market_mask.sum())
		if market_n_predictions > 0:
			pred_df.loc[market_mask, "market_brier_loss"] = (
				pred_df.loc[market_mask, "S_home"].astype(float)
				- pred_df.loc[market_mask, "market_home_E"].astype(float)
			) ** 2
			market_brier = float(
				brier_score_expected(
					np.asarray(pred_df.loc[market_mask, "S_home"], dtype=float),
					np.asarray(pred_df.loc[market_mask, "market_home_E"], dtype=float),
				)
			)
			model_brier_on_market_subset = float(
				brier_score_expected(
					np.asarray(pred_df.loc[market_mask, "S_home"], dtype=float),
					np.asarray(pred_df.loc[market_mask, "home_E"], dtype=float),
				)
			)
			market_delta = float(model_brier_on_market_subset - market_brier)
			if market_brier > 0.0:
				bss_vs_market = float(1.0 - (model_brier_on_market_subset / market_brier))
			market_calibration_expected_score = calibration_table(
				pred_df.loc[market_mask, ["market_home_E", "S_home"]].rename(columns={"market_home_E": "home_E"})
			)

	if "market_home_prob" in pred_df.columns:
		pred_df["market_log_loss_1x2"] = float("nan")
		pred_df["market_rps_loss"] = float("nan")
		market_prob_mask = pred_df[["market_home_prob", "market_draw_prob", "market_away_prob"]].notna().all(axis=1)
		market_n_1x2_predictions = int(market_prob_mask.sum())
		if market_n_1x2_predictions > 0:
			pred_df.loc[market_prob_mask, "market_log_loss_1x2"] = multiclass_log_loss_1x2_losses(
				np.asarray(pred_df.loc[market_prob_mask, "S_home"], dtype=float),
				np.asarray(pred_df.loc[market_prob_mask, "market_home_prob"], dtype=float),
				np.asarray(pred_df.loc[market_prob_mask, "market_draw_prob"], dtype=float),
				np.asarray(pred_df.loc[market_prob_mask, "market_away_prob"], dtype=float),
			)
			pred_df.loc[market_prob_mask, "market_rps_loss"] = ranked_probability_score_losses_1x2(
				np.asarray(pred_df.loc[market_prob_mask, "S_home"], dtype=float),
				np.asarray(pred_df.loc[market_prob_mask, "market_home_prob"], dtype=float),
				np.asarray(pred_df.loc[market_prob_mask, "market_draw_prob"], dtype=float),
				np.asarray(pred_df.loc[market_prob_mask, "market_away_prob"], dtype=float),
			)
			market_multiclass_log_loss = float(np.asarray(pred_df.loc[market_prob_mask, "market_log_loss_1x2"], dtype=float).mean())
			market_rps = float(np.asarray(pred_df.loc[market_prob_mask, "market_rps_loss"], dtype=float).mean())
			market_accuracy = float(accuracy_1x2(
				np.asarray(pred_df.loc[market_prob_mask, "S_home"], dtype=float),
				np.asarray(pred_df.loc[market_prob_mask, "market_home_prob"], dtype=float),
				np.asarray(pred_df.loc[market_prob_mask, "market_draw_prob"], dtype=float),
				np.asarray(pred_df.loc[market_prob_mask, "market_away_prob"], dtype=float),
			))

	brier = brier_score_expected(S_home_arr, home_E_arr)
	brier_scalar = brier_score_expected(S_home_arr, home_E_scalar_arr)
	brier_raw_scalar = brier_score_expected(S_home_arr, home_E_raw_scalar_arr)

	calibration_expected_score = calibration_table(pred_df)
	if "home_win_prob" in pred_df.columns:
		calibration_home_win = outcome_calibration_table(pred_df, prob_col="home_win_prob", outcome="home")
		calibration_draw = outcome_calibration_table(pred_df, prob_col="draw_prob", outcome="draw")
		calibration_away_win = outcome_calibration_table(pred_df, prob_col="away_win_prob", outcome="away")
	else:
		calibration_home_win = pd.DataFrame(columns=["bin", "n", "mean_p", "observed_rate", "brier"])
		calibration_draw = pd.DataFrame(columns=["bin", "n", "mean_p", "observed_rate", "brier"])
		calibration_away_win = pd.DataFrame(columns=["bin", "n", "mean_p", "observed_rate", "brier"])

	n_1x2_predictions = 0
	multiclass_log_loss = float("nan")
	rps = float("nan")
	accuracy = float("nan")
	if "home_win_prob" in pred_df.columns:
		model_1x2_mask = pred_df[["home_win_prob", "draw_prob", "away_win_prob"]].notna().all(axis=1)
		n_1x2_predictions = int(model_1x2_mask.sum())
		if n_1x2_predictions > 0:
			multiclass_log_loss = float(np.asarray(pred_df.loc[model_1x2_mask, "log_loss_1x2"], dtype=float).mean())
			rps = float(np.asarray(pred_df.loc[model_1x2_mask, "rps_loss"], dtype=float).mean())
			accuracy = float(accuracy_1x2(
				np.asarray(pred_df.loc[model_1x2_mask, "S_home"], dtype=float),
				np.asarray(pred_df.loc[model_1x2_mask, "home_win_prob"], dtype=float),
				np.asarray(pred_df.loc[model_1x2_mask, "draw_prob"], dtype=float),
				np.asarray(pred_df.loc[model_1x2_mask, "away_win_prob"], dtype=float),
			))

	team_home_advantages_df: pd.DataFrame | None = None
	if team_home_tracker is not None:
		team_home_advantages_df = pd.DataFrame(team_home_tracker.to_rows())
		if len(team_home_advantages_df) == 0:
			team_home_advantages_df = pd.DataFrame(columns=["team_id", "team_home_advantage_R", "home_matches"])
		else:
			team_home_advantages_df = team_home_advantages_df.sort_values(["team_id"], kind="mergesort").reset_index(drop=True)

	historical_ratings_df: pd.DataFrame | None = None
	if include_historical_ratings:
		historical_ratings_df = pd.DataFrame(historical_ratings)
		if len(historical_ratings_df) == 0:
			historical_ratings_df = pd.DataFrame(
				columns=["period_index", "date_end", "entity_type", "entity_id", "R", "RD", "sigma"]
			)
		else:
			historical_ratings_df = historical_ratings_df.sort_values(
				["period_index", "entity_type", "entity_id"],
				kind="mergesort",
			).reset_index(drop=True)

	artifacts: dict[str, str] = {}
	if output_dir is not None:
		out = Path(output_dir)
		out.mkdir(parents=True, exist_ok=True)
		pred_path = out / "predictions.csv"
		ratings_path = out / "current_ratings.csv"
		write_predictions(pred_df, str(pred_path))
		write_current_ratings(registry, str(ratings_path))
		artifacts["predictions_csv"] = str(pred_path)
		artifacts["current_ratings_csv"] = str(ratings_path)

		calibration_expected_path = out / "calibration_expected_score.csv"
		calibration_home_path = out / "calibration_home_win.csv"
		calibration_draw_path = out / "calibration_draw.csv"
		calibration_away_path = out / "calibration_away_win.csv"
		calibration_expected_score.to_csv(calibration_expected_path, index=False)
		calibration_home_win.to_csv(calibration_home_path, index=False)
		calibration_draw.to_csv(calibration_draw_path, index=False)
		calibration_away_win.to_csv(calibration_away_path, index=False)
		artifacts["calibration_expected_score_csv"] = str(calibration_expected_path)
		artifacts["calibration_home_win_csv"] = str(calibration_home_path)
		artifacts["calibration_draw_csv"] = str(calibration_draw_path)
		artifacts["calibration_away_win_csv"] = str(calibration_away_path)

		if market_calibration_expected_score is not None:
			market_calibration_path = out / "market_calibration_expected_score.csv"
			market_calibration_expected_score.to_csv(market_calibration_path, index=False)
			artifacts["market_calibration_expected_score_csv"] = str(market_calibration_path)

		if historical_ratings_df is not None:
			history_path = out / "ratings_history.parquet"
			history_fallback_path = history_path.with_suffix(".csv")
			try:
				write_ratings_history(historical_ratings_df, str(history_path))
			except RuntimeError as exc:
				logger.warning("Ratings history parquet write failed; using CSV fallback if available: %s", exc)
			if history_path.exists():
				artifacts["ratings_history_parquet"] = str(history_path)
			elif history_fallback_path.exists():
				artifacts["ratings_history_csv"] = str(history_fallback_path)

		if team_home_advantages_df is not None:
			team_home_path = out / "team_home_advantages.csv"
			team_home_advantages_df.to_csv(team_home_path, index=False)
			artifacts["team_home_advantages_csv"] = str(team_home_path)

	result: dict[str, Any] = {
		"brier": float(brier),
		"brier_scalar": float(brier_scalar),
		"brier_raw_scalar": float(brier_raw_scalar),
		"n_predictions": int(len(pred_df)),
		"periods": int(len(periods)),
		"artifacts": artifacts,
		"config": asdict(config),
		"n_1x2_predictions": int(n_1x2_predictions),
		"multiclass_log_loss": float(multiclass_log_loss),
		"rps": float(rps),
		"accuracy": float(accuracy),
		"market_brier": float(market_brier),
		"market_multiclass_log_loss": float(market_multiclass_log_loss),
		"market_rps": float(market_rps),
		"market_accuracy": float(market_accuracy),
		"market_delta": float(market_delta),
		"bss_vs_market": float(bss_vs_market),
		"market_n_predictions": int(market_n_predictions),
		"market_n_1x2_predictions": int(market_n_1x2_predictions),
		"calibration_expected_score": calibration_expected_score,
		"calibration_home_win": calibration_home_win,
		"calibration_draw": calibration_draw,
		"calibration_away_win": calibration_away_win,
	}
	if market_calibration_expected_score is not None:
		result["market_calibration_expected_score"] = market_calibration_expected_score
	if return_predictions:
		result["predictions"] = pred_df
	if return_current_ratings:
		# Return a snapshot of all entity states for downstream simulation.
		result["current_ratings_snapshot"] = {
			key: registry.get(key).copy()
			for key in registry.keys()
			if registry.get(key) is not None
		}
		# Include draw model state so simulation can do one final fit.
		result["draw_history"] = list(draw_history)
		result["draw_model_params"] = draw_model_params
	if return_tracker_state:
		# Return snapshots of all mutable tracker state for live simulation.
		result["form_tracker"] = form_tracker.snapshot() if form_tracker is not None else None
		result["unbeaten_tracker"] = unbeaten_tracker.snapshot() if unbeaten_tracker is not None else None
		result["team_home_tracker"] = team_home_tracker.snapshot() if team_home_tracker is not None else None
		result["last_period_index"] = int(periods[-1]) if periods else 0
		result["last_season"] = last_season
	if team_home_advantages_df is not None:
		result["team_home_advantages"] = team_home_advantages_df
	if historical_ratings_df is not None:
		result["historical_ratings"] = historical_ratings_df
	return result
