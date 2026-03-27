"""Rolling-origin backtest.

Implements spec-aligned rolling-origin backtest:

- Deterministic chronology via periodization + stable sorting.
- Predict using pre-period snapshot (incl. inactivity uncertainty growth).
- Update ratings in batch per rating period (simultaneous updates).
- Evaluate using Brier score on *discrete* S in {0, 0.5, 1}.

Supports:
- Team mode: 2 Game objects per match (home team vs away team).
- Player mode: up to 22 Game objects per match (each player vs opposing team).
  Uses team ratings as opponent aggregate (Spec §2.4 Option A).
  Optionally applies position-based weights (Spec §18).
- Hybrid mode: team + player entities updated in parallel.
  Prediction uses team ratings; player ratings updated alongside.
"""

from __future__ import annotations

from datetime import date
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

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
)
from glicko.extensions.draw_model import OrderedLogitParams, fit_ordered_logit, outcome_to_ordinal, predict_ordered_logit_from_home_E
from glicko.extensions.dominance import compute_dominance_weight
from glicko.extensions.form import FormTracker, standardized_residual
from glicko.extensions.market import consensus_market_probs, market_expected_score
from glicko.extensions.mov import mov_S_tilde, mov_S_tilde_surprise_adjusted
from glicko.extensions.positions import compute_position_weights
from glicko.extensions.team_home_advantage import TeamHomeAdvantageTracker
from glicko.extensions.tactical import TacticalLookup, tactical_rating_shift_R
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
	"""Build chronological training arrays for the ordered-logit draw model."""
	if config.draw_model != "ordered_logit":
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


def _require_cols(df: pd.DataFrame, cols: list[str]) -> None:
	missing = [c for c in cols if c not in df.columns]
	if missing:
		raise ValueError(f"matches_df is missing required columns: {missing}")


def _ensure_periodization(matches_df: pd.DataFrame, config: GlickoConfig) -> pd.DataFrame:
	"""Ensure `period_key` and `period_index` exist and enforce deterministic sort."""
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

	We intentionally do **not** update `last_active_period` here.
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
		eff.RD = float(inflate_rd_glicko1(eff.RD, config.c, dt, config.rd_max))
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

	Each player plays one "game" against the opposing team's aggregate rating
	(Spec §2.4 Option A). Weights sum to 1.0 per side.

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


def run_backtest(
	matches_df: pd.DataFrame,
	config: GlickoConfig,
	*,
	output_dir: str | Path | None = None,
	return_predictions: bool = False,
	include_historical_ratings: bool = False,
	team_attributes_csv: str | None = None,
	player_csv: str | None = None,
	player_attributes_csv: str | None = None,
) -> dict[str, Any]:
	"""Run a rolling-origin backtest.

	The backtest is "online" at the rating-period level:
	- For each period: predict all matches using a pre-period snapshot;
	  then apply updates simultaneously.

	Args:
		matches_df: canonical match dataframe (can be raw loader output)
		config: validated configuration
		output_dir: if provided, write `predictions.csv` and `current_ratings.csv`
		return_predictions: include predictions dataframe in the return dict
		team_attributes_csv: path to Team_Attributes.csv for tactical lookup
		player_csv: path to Player.csv for age lookup
		player_attributes_csv: path to Player_Attributes.csv for FIFA lookup

	Returns:
		A dict with at least: brier, n_predictions, and config summary.
	"""
	if config.draw_model not in ("none", "ordered_logit"):
		raise NotImplementedError(
			f"draw_model={config.draw_model!r} is not implemented yet; "
			"currently supported: 'none', 'ordered_logit'"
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

	# --- Construct V2 extension lookups ---

	# Tactical covariate (Spec §19).
	tactical_lookup: TacticalLookup | None = None
	if config.tactical_covariate_enabled:
		if team_attributes_csv is not None:
			tactical_lookup = TacticalLookup(team_attributes_csv)
		else:
			logger.warning(
				"tactical_covariate_enabled=True but no team_attributes_csv provided; "
				"tactical shift will be 0 for all matches."
			)

	# FIFA priors and age volatility lookups for player mode.
	fifa_lookup = None
	age_lookup = None
	if is_player_mode:
		if config.fifa_prior_enabled and player_attributes_csv is not None:
			from glicko.extensions.fifa import PlayerAttributesLookup
			fifa_lookup = PlayerAttributesLookup(player_attributes_csv)
		if config.age_volatility_enabled and player_csv is not None:
			from glicko.extensions.age import PlayerLookup
			age_lookup = PlayerLookup(player_csv)

	registry = EntityRegistry(config, fifa_lookup=fifa_lookup, age_lookup=age_lookup)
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

	pred_rows: list[dict[str, Any]] = []
	draw_history: list[tuple[int, float, int]] = []
	historical_ratings: list[dict[str, Any]] = []
	last_season: str | None = None
	mid_season_applied: bool = False
	draw_model_params: OrderedLogitParams | None = None

	# Iterate rating periods in chronological order.
	periods = df["period_index"].dropna().astype(int).unique().tolist()
	periods.sort()

	for t in periods:
		if config.draw_model == "ordered_logit":
			arrays = _draw_history_arrays(draw_history, current_period=int(t), config=config)
			if arrays is not None:
				home_E_hist, y_hist = arrays
				try:
					draw_model_params = fit_ordered_logit(
						home_E_hist,
						y_hist,
						l2=float(config.ordered_logit_l2),
						initial_params=draw_model_params,
					)
				except Exception as exc:
					logger.warning("Ordered-logit fit failed at period %s; using scalar home_E fallback: %s", t, exc)
					draw_model_params = None

		events_t = df.loc[df["period_index"] == t].sort_values(["date", "match_id"], kind="mergesort")
		period_start_date = _as_match_date(events_t["date"].iloc[0])
		period_end_date = pd.Timestamp(events_t["date"].max()).normalize()
		period_draw_history: list[tuple[int, float, int]] = []

		# Ensure team entities exist before snapshotting.
		for _, row in events_t.iterrows():
			h_key: EntityKey = ("team", int(row["home_team_id"]))
			a_key: EntityKey = ("team", int(row["away_team_id"]))
			# Important: first appearance should not accumulate fictitious inactivity.
			if registry.get(h_key) is None:
				h_state = registry.get_or_create(h_key, match_date=row["date"])
				h_state.last_active_period = int(t)
				h_state.last_active_date = _as_match_date(row["date"])
			if registry.get(a_key) is None:
				a_state = registry.get_or_create(a_key, match_date=row["date"])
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

		games_by_entity: dict[EntityKey, list[Game]] = {}
		activity_date_by_entity: dict[EntityKey, date] = {}

		# 1) Predict & build games for each match in this period.
		for _, row in events_t.iterrows():
			h_key = ("team", int(row["home_team_id"]))
			a_key = ("team", int(row["away_team_id"]))
			match_date = _as_match_date(row["date"])
			h_eff = eff_snapshot[h_key]
			a_eff = eff_snapshot[a_key]

			# Compute tactical shift (prediction-layer only, Spec §19).
			tactical_delta_R = 0.0
			if config.tactical_covariate_enabled:
				tactical_delta_R = tactical_rating_shift_R(
					home_team_id=int(row["home_team_id"]),
					away_team_id=int(row["away_team_id"]),
					match_date=row["date"],
					lookup=tactical_lookup,
					beta=config.tactical_beta,
				)

			# Prediction uses team ratings regardless of rating_mode (Spec §2.4).
			team_home_advantage_R = float(config.home_advantage_R)
			if prediction_team_home_tracker is not None:
				team_home_advantage_R = float(prediction_team_home_tracker.get(h_key))
			base_H = team_home_advantage_R + tactical_delta_R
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
			if prediction_form_tracker is not None:
				home_form = float(prediction_form_tracker.get(h_key))
				away_form = float(prediction_form_tracker.get(a_key))
				form_delta_R = float(config.form_beta_R) * (home_form - away_form)

			unbeaten_home = 0
			unbeaten_away = 0
			unbeaten_delta_R = 0.0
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

			home_E_scalar = float(home_E_base)
			total_prediction_shift_R = float(form_delta_R + unbeaten_delta_R)
			if total_prediction_shift_R != 0.0:
				home_E_scalar = float(
					predict_home_E(
						rating_system=config.rating_system,
						home_state=h_eff,
						away_state=a_eff,
						home_advantage_R=base_H + total_prediction_shift_R,
						config=config,
					)
				)

			home_win_prob = float("nan")
			draw_prob = float("nan")
			away_win_prob = float("nan")
			home_E = float(home_E_scalar)
			ordered_logit_n_fit = float("nan")
			if config.draw_model == "ordered_logit" and draw_model_params is not None:
				home_win_prob, draw_prob, away_win_prob = predict_ordered_logit_from_home_E(
					home_E_scalar,
					draw_model_params,
				)
				home_E = float(home_win_prob + 0.5 * draw_prob)
				ordered_logit_n_fit = float(draw_model_params.n_fit)

			mov_E_anchor = float("nan")
			mov_margin_scale = float("nan")

			# Update score term: discrete S by default, or MOV S~ if enabled.
			if config.mov_enabled and ("home_goals" in row) and ("away_goals" in row):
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
				"home_E": float(home_E),
				"S_home": float(row["S_home"]),
				"mov_S_home": float(S_home_update),
				"mov_S_away": float(S_away_update),
				"dominance_omega": float(omega),
			}
			if config.mov_enabled and config.mov_model == "surprise_adjusted":
				pred_row["mov_E_anchor"] = float(mov_E_anchor)
				pred_row["mov_margin_scale"] = float(mov_margin_scale)
			if config.draw_model == "ordered_logit":
				pred_row["home_E_scalar"] = float(home_E_scalar)
				pred_row["home_win_prob"] = float(home_win_prob)
				pred_row["draw_prob"] = float(draw_prob)
				pred_row["away_win_prob"] = float(away_win_prob)
				pred_row["ordered_logit_n_fit"] = float(ordered_logit_n_fit)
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

			# Tactical diagnostic column.
			if config.tactical_covariate_enabled:
				pred_row["tactical_delta_R"] = float(tactical_delta_R)

			# Optional: add market benchmark (pre-match) columns.
			if config.market_benchmark_enabled:
				pH, pD, pA = consensus_market_probs(row, list(config.market_bookmakers))
				pred_row["market_home_prob"] = float(pH)
				pred_row["market_draw_prob"] = float(pD)
				pred_row["market_away_prob"] = float(pA)
				pred_row["market_pH"] = float(pH)
				pred_row["market_pD"] = float(pD)
				pred_row["market_pA"] = float(pA)
				pred_row["market_home_E"] = float(market_expected_score(pH, pD))

			pred_rows.append(pred_row)
			period_draw_history.append(
				(
					int(t),
					float(home_E_scalar),
					int(outcome_to_ordinal(float(row["S_home"]))),
				)
			)

			if team_home_tracker is not None:
				team_home_tracker.update_from_home_result(
					h_key,
					S=float(row["S_home"]),
					E=float(home_E_base),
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

			# 2) Build per-entity games for this rating period.
			# --- Team-mode games (always created for team and hybrid modes) ---
			if config.rating_mode in ("team", "hybrid"):
				games_by_entity.setdefault(h_key, []).append(
					Game(
						opp_key=a_key,
						opp_R=float(a_eff.R),
						opp_RD=float(a_eff.RD),
						S=S_home_update,
						weight=float(omega),
					)
				)
				games_by_entity.setdefault(a_key, []).append(
					Game(
						opp_key=h_key,
						opp_R=float(h_eff.R),
						opp_RD=float(h_eff.RD),
						S=S_away_update,
						weight=float(omega),
					)
				)
				activity_date_by_entity[h_key] = match_date
				activity_date_by_entity[a_key] = match_date

			# --- Player-mode games (Spec §2.4, §18) ---
			if is_player_mode:
				# Home players vs away team.
				home_player_games = _build_player_games(
					row, "home",
					opp_team_key=a_key,
					opp_team_eff=a_eff,
					S_update=S_home_update,
					omega=omega,
					config=config,
					registry=registry,
					current_period=int(t),
				)
				for p_key, game in home_player_games.items():
					games_by_entity.setdefault(p_key, []).append(game)
					activity_date_by_entity[p_key] = match_date

				# Away players vs home team.
				away_player_games = _build_player_games(
					row, "away",
					opp_team_key=h_key,
					opp_team_eff=h_eff,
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
		updates: dict[EntityKey, EntityState] = {}
		for key, games in games_by_entity.items():
			base_self = base_snapshot.get(key)
			if base_self is None:
				# Entity was just created this period; use its current state.
				base_self = registry.get(key)
				if base_self is None:
					continue
				base_self = base_self.copy()

			if config.rating_system == "glicko1":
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
				inactivity_dt = _inactivity_dt_for_state(
					base_self,
					config=config,
					current_period=int(t),
					current_date=period_start_date,
				)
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

		if config.draw_model == "ordered_logit" and period_draw_history:
			draw_history.extend(period_draw_history)

	pred_df = pd.DataFrame(pred_rows)
	if len(pred_df) > 0:
		# Enforce deterministic output order.
		pred_df = pred_df.sort_values(["date", "match_id"], kind="mergesort").reset_index(drop=True)
		S_home_arr = pred_df["S_home"].to_numpy(dtype=float)
		home_E_arr = pred_df["home_E"].to_numpy(dtype=float)
		scalar_col = "home_E_scalar" if "home_E_scalar" in pred_df.columns else "home_E"
		home_E_scalar_arr = pred_df[scalar_col].to_numpy(dtype=float)
		pred_df["brier_loss"] = (pred_df["S_home"].astype(float) - pred_df["home_E"].astype(float)) ** 2
		pred_df["brier_loss_scalar"] = (pred_df["S_home"].astype(float) - pred_df[scalar_col].astype(float)) ** 2
	else:
		S_home_arr = np.asarray([], dtype=float)
		home_E_arr = np.asarray([], dtype=float)
		home_E_scalar_arr = np.asarray([], dtype=float)

	if "home_win_prob" in pred_df.columns:
		pred_df["log_loss_1x2"] = float("nan")
		pred_df["rps_loss"] = float("nan")
		model_1x2_mask = pred_df[["home_win_prob", "draw_prob", "away_win_prob"]].notna().all(axis=1)
		if int(model_1x2_mask.sum()) > 0:
			pred_df.loc[model_1x2_mask, "log_loss_1x2"] = multiclass_log_loss_1x2_losses(
				pred_df.loc[model_1x2_mask, "S_home"].to_numpy(),
				pred_df.loc[model_1x2_mask, "home_win_prob"].to_numpy(),
				pred_df.loc[model_1x2_mask, "draw_prob"].to_numpy(),
				pred_df.loc[model_1x2_mask, "away_win_prob"].to_numpy(),
			)
			pred_df.loc[model_1x2_mask, "rps_loss"] = ranked_probability_score_losses_1x2(
				pred_df.loc[model_1x2_mask, "S_home"].to_numpy(),
				pred_df.loc[model_1x2_mask, "home_win_prob"].to_numpy(),
				pred_df.loc[model_1x2_mask, "draw_prob"].to_numpy(),
				pred_df.loc[model_1x2_mask, "away_win_prob"].to_numpy(),
			)

	market_brier = float("nan")
	market_delta = float("nan")
	bss_vs_market = float("nan")
	market_n_predictions = 0
	market_multiclass_log_loss = float("nan")
	market_rps = float("nan")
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
					pred_df.loc[market_mask, "S_home"].to_numpy(),
					pred_df.loc[market_mask, "market_home_E"].to_numpy(),
				)
			)
			model_brier_on_market_subset = float(
				brier_score_expected(
					pred_df.loc[market_mask, "S_home"].to_numpy(),
					pred_df.loc[market_mask, "home_E"].to_numpy(),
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
				pred_df.loc[market_prob_mask, "S_home"].to_numpy(),
				pred_df.loc[market_prob_mask, "market_home_prob"].to_numpy(),
				pred_df.loc[market_prob_mask, "market_draw_prob"].to_numpy(),
				pred_df.loc[market_prob_mask, "market_away_prob"].to_numpy(),
			)
			pred_df.loc[market_prob_mask, "market_rps_loss"] = ranked_probability_score_losses_1x2(
				pred_df.loc[market_prob_mask, "S_home"].to_numpy(),
				pred_df.loc[market_prob_mask, "market_home_prob"].to_numpy(),
				pred_df.loc[market_prob_mask, "market_draw_prob"].to_numpy(),
				pred_df.loc[market_prob_mask, "market_away_prob"].to_numpy(),
			)
			market_multiclass_log_loss = float(pred_df.loc[market_prob_mask, "market_log_loss_1x2"].mean())
			market_rps = float(pred_df.loc[market_prob_mask, "market_rps_loss"].mean())

	brier = brier_score_expected(S_home_arr, home_E_arr)
	brier_scalar = brier_score_expected(S_home_arr, home_E_scalar_arr)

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
	if "home_win_prob" in pred_df.columns:
		model_1x2_mask = pred_df[["home_win_prob", "draw_prob", "away_win_prob"]].notna().all(axis=1)
		n_1x2_predictions = int(model_1x2_mask.sum())
		if n_1x2_predictions > 0:
			multiclass_log_loss = float(pred_df.loc[model_1x2_mask, "log_loss_1x2"].mean())
			rps = float(pred_df.loc[model_1x2_mask, "rps_loss"].mean())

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
		"n_predictions": int(len(pred_df)),
		"periods": int(len(periods)),
		"artifacts": artifacts,
		"config": asdict(config),
		"n_1x2_predictions": int(n_1x2_predictions),
		"multiclass_log_loss": float(multiclass_log_loss),
		"rps": float(rps),
		"market_brier": float(market_brier),
		"market_multiclass_log_loss": float(market_multiclass_log_loss),
		"market_rps": float(market_rps),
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
	if team_home_advantages_df is not None:
		result["team_home_advantages"] = team_home_advantages_df
	if historical_ratings_df is not None:
		result["historical_ratings"] = historical_ratings_df
	return result
