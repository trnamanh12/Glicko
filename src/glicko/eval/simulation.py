"""Monte Carlo season standings simulation.

Spec-compliant season simulator with two modes:

**Frozen mode** (``run_season_simulation``):
  - Train ratings chronologically through a cutoff (season, after_stage).
  - Freeze team ratings at that point.
  - Sample remaining real fixtures from an explicit 1X2 draw model.
  - Compare simulated final standings against the actual final table.

**Live mode** (``run_live_season_simulation``):
  - Train ratings chronologically through a cutoff.
  - For each simulation run, clone the full state (ratings + trackers).
  - Process remaining fixtures period-by-period:
      predict → sample → update ratings → update trackers.
  - Prediction-time extensions (form, unbeaten, tactical, team home
    advantage) evolve naturally during the simulation.
  - Compare simulated final standings against the actual final table.

restrictions (frozen mode):
  - rating_mode="team" only.
  - draw_model in {"ordered_logit", "davidson"} (scalar home_E alone is not
    a valid 1X2 distribution).
  - Points-only tie-breaking with average ranks for simulated ties.
  - No goals simulation (points table only).
  - Prediction-time extensions disabled.

Live mode restrictions:
  - Same as v1, except prediction-time extensions ARE allowed:
    form, unbeaten streak, tactical covariate, team-specific home advantage.
  - MOV uses discrete S (no goals), dominance uses omega=1.0 (no stats).
  - Market benchmark and stacking are NOT available.
"""

from __future__ import annotations

import copy
import logging
import warnings
from datetime import date
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau

from glicko.config import GlickoConfig
from glicko.core.glicko1 import glicko1_period_update, inflate_rd_glicko1
from glicko.core.glicko2 import glicko2_period_update, to_mu_phi, to_R_RD
from glicko.core.predict import predict_home_E
from glicko.eval.backtest import (
    run_backtest,
    _effective_state_for_period,
    _inactivity_dt_for_state,
    _fit_draw_model_for_period,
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
from glicko.extensions.form import FormTracker, standardized_residual
from glicko.extensions.team_home_advantage import TeamHomeAdvantageTracker
from glicko.extensions.tactical import TacticalLookup, tactical_rating_shift_R
from glicko.extensions.unbeaten import UnbeatenStreakTracker
from glicko.types import EntityKey, EntityState, Game

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
#       for v1 simulation
# ---------------------------------------------------------------------------
_V1_REJECTED_EXTENSIONS: list[tuple[str, str]] = [
    ("form_enabled", "form"),
    ("unbeaten_enabled", "unbeaten streak"),
    ("team_home_advantage_enabled", "team-specific home advantage"),
    ("tactical_covariate_enabled", "tactical covariate"),
    ("stacking_enabled", "stacking"),
    ("market_benchmark_enabled", "market benchmark"),
]


def _validate_simulation_config(config: GlickoConfig) -> None:
    """Raise early for unsupported v1 simulation configurations."""
    if config.rating_mode != "team":
        raise ValueError(
            f"v1 simulation supports rating_mode='team' only, got {config.rating_mode!r}"
        )
    if config.draw_model not in ("ordered_logit", "davidson"):
        raise ValueError(
            f"Simulation requires draw_model in {{'ordered_logit', 'davidson'}}, "
            f"got {config.draw_model!r}. Scalar home_E alone is not a valid 1X2 "
            "distribution for sampling W/D/L outcomes."
        )
    for attr, label in _V1_REJECTED_EXTENSIONS:
        if getattr(config, attr, False):
            raise ValueError(
                f"v1 simulation does not support {label} "
                f"({attr}=True). Disable it in the config."
            )


# ---------------------------------------------------------------------------
# Standings builder
# ---------------------------------------------------------------------------

def build_actual_standings(
    matches_df: pd.DataFrame,
    season: str,
    *,
    max_stage: int | None = None,
    team_names: dict[int, str] | None = None,
) -> pd.DataFrame:
    """Compute PL-style W/D/L/GF/GA/GD/points standings for a season.

    Args:
        matches_df: canonical match dataframe with S_home, home_goals, away_goals.
        season: season string to filter on.
        max_stage: if provided, include only stages <= max_stage.
        team_names: optional mapping from team_api_id to team name.

    Returns:
        DataFrame sorted by (points desc, GD desc, GF desc) with columns:
        team_id, team_name, played, W, D, L, GF, GA, GD, points, rank.
    """
    df = matches_df[matches_df["season"].astype(str) == str(season)].copy()
    if max_stage is not None:
        df = df[df["stage"].astype(int) <= int(max_stage)]
    if len(df) == 0:
        return pd.DataFrame(
            columns=[
                "team_id", "team_name", "played", "W", "D", "L",
                "GF", "GA", "GD", "points", "rank",
            ]
        )

    records: dict[int, dict[str, Any]] = {}

    def _ensure(tid: int) -> dict[str, Any]:
        if tid not in records:
            records[tid] = {"W": 0, "D": 0, "L": 0, "GF": 0, "GA": 0}
        return records[tid]

    for _, row in df.iterrows():
        h_id = int(row["home_team_id"])
        a_id = int(row["away_team_id"])
        hg = int(row["home_goals"])
        ag = int(row["away_goals"])
        h = _ensure(h_id)
        a = _ensure(a_id)
        h["GF"] += hg
        h["GA"] += ag
        a["GF"] += ag
        a["GA"] += hg
        if hg > ag:
            h["W"] += 1
            a["L"] += 1
        elif hg == ag:
            h["D"] += 1
            a["D"] += 1
        else:
            h["L"] += 1
            a["W"] += 1

    rows = []
    for tid, r in records.items():
        name = (team_names or {}).get(tid, str(tid))
        played = r["W"] + r["D"] + r["L"]
        gd = r["GF"] - r["GA"]
        pts = 3 * r["W"] + r["D"]
        rows.append({
            "team_id": tid,
            "team_name": name,
            "played": played,
            "W": r["W"],
            "D": r["D"],
            "L": r["L"],
            "GF": r["GF"],
            "GA": r["GA"],
            "GD": gd,
            "points": pts,
        })

    out = pd.DataFrame(rows)
    # Sort by points desc, GD desc, GF desc for display.
    out = out.sort_values(
        ["points", "GD", "GF"], ascending=[False, False, False], kind="mergesort"
    ).reset_index(drop=True)
    # Points-only rank with average for ties.
    out["rank"] = out["points"].rank(ascending=False, method="average").astype(float)
    return out


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _compute_fixture_probs(
    fixtures_df: pd.DataFrame,
    ratings: dict[EntityKey, EntityState],
    config: GlickoConfig,
    draw_params: OrderedLogitParams | DavidsonParams,
) -> pd.DataFrame:
    """Compute frozen 1X2 probabilities for each remaining fixture.
    This function returns a DataFrame with columns:
        "match_id", "prob_home", "prob_draw", "prob_away"
    """
    rows = []
    for _, row in fixtures_df.iterrows():
        h_key: EntityKey = ("team", int(row["home_team_id"]))
        a_key: EntityKey = ("team", int(row["away_team_id"]))
        h_state = ratings.get(h_key)
        a_state = ratings.get(a_key)
        if h_state is None or a_state is None:
            logger.warning(
                "Missing rating for match %s (home=%s, away=%s); using prior.",
                row.get("match_id", "?"), h_key, a_key,
            )
            h_state = h_state or EntityState(
                R=config.initial_R, RD=config.initial_RD,
                sigma=config.initial_sigma, last_active_period=0,
            )
            a_state = a_state or EntityState(
                R=config.initial_R, RD=config.initial_RD,
                sigma=config.initial_sigma, last_active_period=0,
            )

        home_E_scalar = predict_home_E(
            rating_system=config.rating_system,
            home_state=h_state,
            away_state=a_state,
            home_advantage_R=float(config.home_advantage_R),
            config=config,
        )

        if isinstance(draw_params, OrderedLogitParams):
            pH, pD, pA = predict_ordered_logit_from_home_E(home_E_scalar, draw_params)
        else:
            pH, pD, pA = predict_davidson_from_home_E(home_E_scalar, draw_params)

        rows.append({
            "match_id": int(row["match_id"]),
            "date": row["date"],
            "stage": int(row["stage"]),
            "home_team_id": int(row["home_team_id"]),
            "away_team_id": int(row["away_team_id"]),
            "home_E_scalar": float(home_E_scalar),
            "home_win_prob": float(pH),
            "draw_prob": float(pD),
            "away_win_prob": float(pA),
        })
    return pd.DataFrame(rows)


def _simulate_once(
    fixture_probs: np.ndarray,
    home_ids: np.ndarray,
    away_ids: np.ndarray,
    start_points: dict[int, int],
    rng: np.random.Generator,
) -> dict[int, int]:
    """Run one simulation: sample outcomes and return total points per team.           
    """
    points = dict(start_points)
    n = len(home_ids)
    # Sample outcomes: 0=home win, 1=draw, 2=away win
    cum_pH = fixture_probs[:, 0]
    cum_pHD = fixture_probs[:, 0] + fixture_probs[:, 1]
    u = rng.random(n)
    for i in range(n):
        h = int(home_ids[i])
        a = int(away_ids[i])
        if u[i] < cum_pH[i]:
            points[h] = points.get(h, 0) + 3
        elif u[i] < cum_pHD[i]:
            points[h] = points.get(h, 0) + 1
            points[a] = points.get(a, 0) + 1
        else:
            points[a] = points.get(a, 0) + 3
    return points


def _points_rank(pts_series: pd.Series) -> pd.Series:
    """Points-only rank with average for ties (rank 1 = most points)."""
    return pts_series.rank(ascending=False, method="average")


def _fit_final_draw_model(
    draw_history: list[tuple[int, float, int]],
    config: GlickoConfig,
    existing_params: OrderedLogitParams | DavidsonParams | None,
) -> OrderedLogitParams | DavidsonParams:
    """Fit the draw model on the complete prefix history.

    The backtest fits draw params at the START of each period, so after the
    last period the params exclude the last period's data.  This helper does
    one final fit on the complete draw_history.
    """
    if len(draw_history) < int(config.ordered_logit_min_matches):
        raise ValueError(
            f"Insufficient history to fit draw model: "
            f"{len(draw_history)} matches < ordered_logit_min_matches="
            f"{config.ordered_logit_min_matches}. "
            "Cannot generate valid 1X2 probabilities for simulation."
        )

    home_E_arr = np.asarray([float(r[1]) for r in draw_history], dtype=float)
    y_arr = np.asarray([int(r[2]) for r in draw_history], dtype=int)

    # Check class coverage.
    if len(set(y_arr.tolist())) < 3:
        raise ValueError(
            "Draw model fit requires examples of all three outcomes "
            "(home, draw, away) in the prefix history. "
            f"Found classes: {sorted(set(y_arr.tolist()))}"
        )

    if config.draw_model == "ordered_logit":
        return fit_ordered_logit(
            home_E_arr, y_arr,
            l2=float(config.ordered_logit_l2),
            initial_params=(
                existing_params
                if isinstance(existing_params, OrderedLogitParams)
                else None
            ),
        )
    else:
        return fit_davidson(
            home_E_arr, y_arr,
            l2=float(config.ordered_logit_l2),
            initial_params=(
                existing_params
                if isinstance(existing_params, DavidsonParams)
                else None
            ),
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_season_simulation(
    matches_df: pd.DataFrame,
    config: GlickoConfig,
    season: str,
    after_stage: int,
    *,
    n_simulations: int = 10_000,
    seed: int = 0,
    output_dir: str | Path | None = None,
    team_csv: str | None = None,
    team_attributes_csv: str | None = None,
    player_csv: str | None = None,
    player_attributes_csv: str | None = None,
) -> dict[str, Any]:
    """Run a Monte Carlo season simulation.

    1. Train ratings chronologically on matches up through (season, after_stage).
    2. Freeze team ratings at the cutoff.
    3. Compute one frozen 1X2 probability per remaining fixture.
    4. Sample ``n_simulations`` season completions.
    5. Compare simulated standings against the actual final table.

    Returns a dict with summary DataFrames and aggregate metrics.
    """
    _validate_simulation_config(config)

    # Load team names if available.
    team_names: dict[int, str] | None = None
    if team_csv is not None:
        try:
            teams = pd.read_csv(team_csv)
            if "team_api_id" in teams.columns and "team_long_name" in teams.columns:
                team_names = dict(
                    zip(teams["team_api_id"].astype(int), teams["team_long_name"].astype(str))
                )
        except Exception as exc:
            logger.warning("Failed to load team names from %s: %s", team_csv, exc)

    # ---- Split data --------------------------------------------------------
    # [Step 1] Partition the season data into matches already played (prefix)
    # and fixtures remaining to be simulated (remaining).
    df = matches_df.copy()
    df["season"] = df["season"].astype(str)
    df["stage"] = df["stage"].astype(int)

    season_mask = df["season"] == str(season)
    prefix_mask = (~season_mask) | (season_mask & (df["stage"] <= int(after_stage)))
    remaining_mask = season_mask & (df["stage"] > int(after_stage))

    prefix_df = df[prefix_mask].copy()
    remaining_df = df[remaining_mask].copy()

    if len(remaining_df) == 0:
        raise ValueError(
            f"No remaining fixtures found for season={season!r} "
            f"after stage {after_stage}. Check season/stage values."
        )

    logger.info(
        "Simulation split: %d prefix matches, %d remaining fixtures.",
        len(prefix_df), len(remaining_df),
    )

    # ---- Train ratings on prefix -------------------------------------------
    # [Step 2] Run a historical backtest through the prefix matches.
    # This establishes the baseline ratings for all teams at the cutoff point.
    backtest_result = run_backtest(
        prefix_df,
        config,
        return_predictions=True,
        return_current_ratings=True,
        team_attributes_csv=team_attributes_csv,
        player_csv=player_csv,
        player_attributes_csv=player_attributes_csv,
    )

    ratings: dict[EntityKey, EntityState] = backtest_result["current_ratings_snapshot"]
    draw_history: list[tuple[int, float, int]] = backtest_result["draw_history"]
    existing_draw_params = backtest_result.get("draw_model_params")

    # ---- Fit final draw model on complete prefix ---------------------------
    # [Step 3] Fit the 1X2 draw probability model (Ordered Logit or Davidson) 
    # using the empirical match outcomes and rating differences observed in the prefix.
    draw_params = _fit_final_draw_model(draw_history, config, existing_draw_params)
    logger.info(
        "Final draw model fitted on %d matches (%s).",
        len(draw_history), type(draw_params).__name__,
    )

    # ---- Compute start points from prefix season matches -------------------
    # [Step 4] Calculate the actual standings and points accumulated up to the cutoff.
    # These act as the starting points for the simulation.
    prefix_season_standings = build_actual_standings(
        prefix_df, season, max_stage=after_stage, team_names=team_names,
    )
    start_points: dict[int, int] = {}
    if len(prefix_season_standings) > 0:
        start_points = dict(
            zip(
                prefix_season_standings["team_id"].astype(int),
                prefix_season_standings["points"].astype(int),
            )
        )

    # ---- Compute frozen 1X2 probabilities ----------------------------------
    # [Step 5] Since this is frozen mode, compute the win/draw/loss probabilities 
    # for all remaining fixtures statically, using the cutoff-stage ratings.
    fixture_probs_df = _compute_fixture_probs(
        remaining_df, ratings, config, draw_params,
    )

    # ---- Monte Carlo simulation --------------------------------------------
    # [Step 6] Execute the Monte Carlo loop. Since probabilities are static, we 
    # can vectorize the simulation and sample n_simulations season completions.
    probs_arr = fixture_probs_df[["home_win_prob", "draw_prob", "away_win_prob"]].to_numpy(dtype=float)
    home_ids = fixture_probs_df["home_team_id"].to_numpy(dtype=int)
    away_ids = fixture_probs_df["away_team_id"].to_numpy(dtype=int)

    # Collect all team IDs.
    all_teams = sorted(set(home_ids.tolist()) | set(away_ids.tolist()) | set(start_points.keys()))
    for tid in all_teams:
        start_points.setdefault(tid, 0)

    rng = np.random.default_rng(seed)
    sim_points = np.zeros((n_simulations, len(all_teams)), dtype=int)
    team_idx = {tid: i for i, tid in enumerate(all_teams)}

    for sim in range(n_simulations):
        total_pts = _simulate_once(probs_arr, home_ids, away_ids, start_points, rng)
        for tid in all_teams:
            sim_points[sim, team_idx[tid]] = total_pts.get(tid, start_points.get(tid, 0))

    # ---- Aggregate simulation results --------------------------------------
    # [Step 7] Aggregate the simulated season points to calculate summary statistics
    # such as mean points, confidence intervals, and probabilities of top 4/relegation.
    sim_points_float = sim_points.astype(float)
    mean_pts = sim_points_float.mean(axis=0)
    std_pts = sim_points_float.std(axis=0)
    lo_pts = np.percentile(sim_points_float, 5, axis=0)
    hi_pts = np.percentile(sim_points_float, 95, axis=0)

    # Compute simulated ranks per simulation (average for ties).
    sim_ranks = np.zeros_like(sim_points_float)
    for sim in range(n_simulations):
        pts_s = pd.Series(sim_points_float[sim, :])
        sim_ranks[sim, :] = pts_s.rank(ascending=False, method="average").to_numpy()

    mean_ranks = sim_ranks.mean(axis=0)

    # Probability calculations.
    n_teams = len(all_teams)
    title_prob = np.zeros(n_teams)
    top4_prob = np.zeros(n_teams)
    bottom3_prob = np.zeros(n_teams)
    for i in range(n_teams):
        title_prob[i] = float(np.mean(sim_ranks[:, i] == 1.0))
        top4_prob[i] = float(np.mean(sim_ranks[:, i] <= 4.0))
        bottom3_prob[i] = float(np.mean(sim_ranks[:, i] > (n_teams - 3)))

    # ---- Actual final standings --------------------------------------------
    actual_standings = build_actual_standings(
        df, season, team_names=team_names,
    )
    actual_pts_map = dict(
        zip(actual_standings["team_id"].astype(int), actual_standings["points"].astype(int))
    )
    actual_rank_map = dict(
        zip(actual_standings["team_id"].astype(int), actual_standings["rank"].astype(float))
    )

    # ---- Build simulation summary ------------------------------------------
    summary_rows = []
    for i, tid in enumerate(all_teams):
        name = (team_names or {}).get(tid, str(tid))
        actual_p = actual_pts_map.get(tid, 0)
        actual_r = actual_rank_map.get(tid, float("nan"))
        summary_rows.append({
            "team_id": tid,
            "team_name": name,
            "start_points": start_points.get(tid, 0),
            "actual_points": actual_p,
            "mean_simulated_points": float(mean_pts[i]),
            "std_simulated_points": float(std_pts[i]),
            "points_lo_5": float(lo_pts[i]),
            "points_hi_95": float(hi_pts[i]),
            "mean_rank": float(mean_ranks[i]),
            "actual_rank": actual_r,
            "title_prob": float(title_prob[i]),
            "top4_prob": float(top4_prob[i]),
            "bottom3_prob": float(bottom3_prob[i]),
            "points_error": float(mean_pts[i]) - float(actual_p),
            "rank_error": float(mean_ranks[i]) - float(actual_r),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values(
        "mean_rank", ascending=True, kind="mergesort"
    ).reset_index(drop=True)

    # ---- Simulation metrics ------------------------------------------------
    valid_mask = summary_df["actual_rank"].notna()
    valid = summary_df[valid_mask]

    mae_points = float(valid["points_error"].abs().mean()) if len(valid) > 0 else float("nan")
    rmse_points = float(np.sqrt((valid["points_error"] ** 2).mean())) if len(valid) > 0 else float("nan")
    mean_abs_rank_error = float(valid["rank_error"].abs().mean()) if len(valid) > 0 else float("nan")

    spearman_corr = float("nan")
    kendall_corr = float("nan")
    if len(valid) >= 3:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                sp = spearmanr(valid["mean_rank"].to_numpy(), valid["actual_rank"].to_numpy())
                spearman_corr = float(sp.statistic) if hasattr(sp, "statistic") else float(sp[0])
            except Exception:
                pass
            try:
                kt = kendalltau(valid["mean_rank"].to_numpy(), valid["actual_rank"].to_numpy())
                kendall_corr = float(kt.statistic) if hasattr(kt, "statistic") else float(kt[0])
            except Exception:
                pass

    metrics = {
        "mae_points": mae_points,
        "rmse_points": rmse_points,
        "mean_abs_rank_error": mean_abs_rank_error,
        "spearman_rank_correlation": spearman_corr,
        "kendall_rank_correlation": kendall_corr,
        "n_simulations": n_simulations,
        "n_remaining_fixtures": len(remaining_df),
        "n_teams": n_teams,
        "seed": seed,
    }
    metrics_df = pd.DataFrame([metrics])

    # ---- Write artifacts ---------------------------------------------------
    artifacts: dict[str, str] = {}
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        p = out / "simulation_summary.csv"
        summary_df.to_csv(p, index=False)
        artifacts["simulation_summary_csv"] = str(p)

        p = out / "actual_final_standings.csv"
        actual_standings.to_csv(p, index=False)
        artifacts["actual_final_standings_csv"] = str(p)

        p = out / "remaining_fixture_probabilities.csv"
        fixture_probs_df.to_csv(p, index=False)
        artifacts["remaining_fixture_probabilities_csv"] = str(p)

        p = out / "simulation_metrics.csv"
        metrics_df.to_csv(p, index=False)
        artifacts["simulation_metrics_csv"] = str(p)

    return {
        "simulation_summary": summary_df,
        "actual_final_standings": actual_standings,
        "remaining_fixture_probabilities": fixture_probs_df,
        "simulation_metrics": metrics,
        "artifacts": artifacts,
        "config": config,
    }


# ---------------------------------------------------------------------------
# Live simulation (v2): predict → sample → update per period
# ---------------------------------------------------------------------------

# Extensions that remain unavailable even in live mode (no goals/stats/market).
_LIVE_REJECTED_EXTENSIONS: list[tuple[str, str]] = [
    ("stacking_enabled", "stacking"),
    ("market_benchmark_enabled", "market benchmark"),
]


def _validate_live_simulation_config(config: GlickoConfig) -> None:
    """Raise early for unsupported live simulation configurations."""
    if config.rating_mode != "team":
        raise ValueError(
            f"Live simulation supports rating_mode='team' only, got {config.rating_mode!r}"
        )
    if config.draw_model not in ("ordered_logit", "davidson"):
        raise ValueError(
            f"Simulation requires draw_model in {{'ordered_logit', 'davidson'}}, "
            f"got {config.draw_model!r}. Scalar home_E alone is not a valid 1X2 "
            "distribution for sampling W/D/L outcomes."
        )
    for attr, label in _LIVE_REJECTED_EXTENSIONS:
        if getattr(config, attr, False):
            raise ValueError(
                f"Live simulation does not support {label} "
                f"({attr}=True). Disable it in the config."
            )


def _as_match_date(value) -> date:
    """Convert a dataframe match-date value into a plain calendar date."""
    return pd.Timestamp(value).normalize().date()


def _sample_discrete_S(prob_home: float, prob_draw: float, u: float) -> float:
    """Map a uniform draw to a discrete S_home ∈ {0.0, 0.5, 1.0}."""
    if u < prob_home:
        return 1.0
    elif u < prob_home + prob_draw:
        return 0.5
    else:
        return 0.0


def _simulate_one_run_live(
    remaining_periods: list[tuple[int, pd.DataFrame]],
    ratings: dict[EntityKey, EntityState],
    config: GlickoConfig,
    draw_model_params: OrderedLogitParams | DavidsonParams | None,
    draw_history: list[tuple[int, float, int]],
    form_tracker: FormTracker | None,
    unbeaten_tracker: UnbeatenStreakTracker | None,
    team_home_tracker: TeamHomeAdvantageTracker | None,
    tactical_lookup: TacticalLookup | None,
    start_points: dict[int, int],
    rng: np.random.Generator,
    *,
    refit_draw_model: bool = True,
) -> dict[int, int]:
    """Execute one full live simulation run across all remaining periods.

    For each period:
      1. Compute effective states (with inactivity growth).
      2. Predict 1X2 probabilities using current ratings + extensions.
      3. Sample W/D/L outcomes stochastically.
      4. Build Game objects from sampled discrete outcomes.
      5. Update ratings via Glicko batch update.
      6. Update prediction-time trackers (form, unbeaten, team home).
      7. Optionally refit draw model with expanded history.

    Returns:
        Final accumulated points per team_id.
    """
    # Track points accumulated within this specific simulation run
    points = dict(start_points)

    # [Live Sim Step 1] Process the remaining schedule chronologically, period-by-period
    for period_idx, period_df in remaining_periods:
        # [Live Sim Step 1a] Periodically refit the draw model with the latest 
        # (simulated) match history to allow draw baselines to drift naturally.
        if refit_draw_model and draw_history:
            draw_model_params = _fit_draw_model_for_period(
                draw_history,
                current_period=period_idx,
                config=config,
                draw_model_params=draw_model_params,
            ) or draw_model_params

        period_start_date = _as_match_date(period_df["date"].iloc[0])

        # Ensure all teams exist in the ratings dict.
        for _, row in period_df.iterrows():
            for tid_col in ("home_team_id", "away_team_id"):
                key: EntityKey = ("team", int(row[tid_col]))
                if key not in ratings:
                    ratings[key] = EntityState(
                        R=config.initial_R, RD=config.initial_RD,
                        sigma=config.initial_sigma,
                        last_active_period=period_idx,
                        last_active_date=_as_match_date(row["date"]),
                    )

        # [Live Sim Step 1b] Compute the effective ratings (inflating variance for inactivity)
        # before making any predictions for this period's fixtures.
        eff_snapshot: dict[EntityKey, EntityState] = {
            k: _effective_state_for_period(
                v, config=config,
                current_period=period_idx, current_date=period_start_date,
            )
            for k, v in ratings.items()
        }

        # [Live Sim Step 1c] Snapshot trackers (form, streaks, etc.) so that all matches 
        # played within this same period share the exact same starting context.
        pred_form = form_tracker.snapshot() if form_tracker is not None else None
        pred_unbeaten = unbeaten_tracker.snapshot() if unbeaten_tracker is not None else None
        pred_team_home = team_home_tracker.snapshot() if team_home_tracker is not None else None

        games_by_entity: dict[EntityKey, list[Game]] = {}
        activity_date_by_entity: dict[EntityKey, date] = {}
        period_draw_history: list[tuple[int, float, int]] = []

        n_matches = len(period_df)
        u_arr = rng.random(n_matches)

        # [Live Sim Step 2] Sample outcomes for every match in this period
        for match_i, (_, row) in enumerate(period_df.iterrows()):
            h_key: EntityKey = ("team", int(row["home_team_id"]))
            a_key: EntityKey = ("team", int(row["away_team_id"]))
            match_date_val = _as_match_date(row["date"])
            h_eff = eff_snapshot[h_key]
            a_eff = eff_snapshot[a_key]

            # --- Prediction-time covariates ---
            # [Live Sim Step 2a] Calculate contextual shifts in expected strength based on tracking extensions
            tactical_delta_R = 0.0
            if config.tactical_covariate_enabled and tactical_lookup is not None:
                tactical_delta_R = tactical_rating_shift_R(
                    home_team_id=int(row["home_team_id"]),
                    away_team_id=int(row["away_team_id"]),
                    match_date=row["date"],
                    lookup=tactical_lookup,
                    beta=config.tactical_beta,
                )

            team_home_advantage_R = float(config.home_advantage_R)
            if pred_team_home is not None:
                team_home_advantage_R = float(pred_team_home.get(h_key))
            base_H = team_home_advantage_R + tactical_delta_R

            form_delta_R = 0.0
            if pred_form is not None:
                home_form = float(pred_form.get(h_key))
                away_form = float(pred_form.get(a_key))
                form_delta_R = float(config.form_beta_R) * (home_form - away_form)

            unbeaten_delta_R = 0.0
            if pred_unbeaten is not None:
                ub_home = min(int(pred_unbeaten.get(h_key)), int(config.unbeaten_cap_matches))
                ub_away = min(int(pred_unbeaten.get(a_key)), int(config.unbeaten_cap_matches))
                unbeaten_delta_R = float(config.unbeaten_beta_R) * float(ub_home - ub_away)

            total_shift = form_delta_R + unbeaten_delta_R
            home_E_scalar = float(predict_home_E(
                rating_system=config.rating_system,
                home_state=h_eff, away_state=a_eff,
                home_advantage_R=base_H + total_shift,
                config=config,
            ))
            home_E_base = float(predict_home_E(
                rating_system=config.rating_system,
                home_state=h_eff, away_state=a_eff,
                home_advantage_R=base_H,
                config=config,
            ))

            # 1X2 from draw model.
            if draw_model_params is None:
                # Fallback: cannot sample without a valid draw model.
                # Use a simple split: pH = home_E_scalar, pA = 1 - home_E_scalar, pD ~ 0.
                pH, pD, pA = home_E_scalar, 0.0, 1.0 - home_E_scalar
            elif isinstance(draw_model_params, OrderedLogitParams):
                pH, pD, pA = predict_ordered_logit_from_home_E(home_E_scalar, draw_model_params)
            else:
                pH, pD, pA = predict_davidson_from_home_E(home_E_scalar, draw_model_params)

            # [Live Sim Step 2b] Stochastically sample a concrete discrete outcome 
            # (Win, Draw, or Loss) from the predicted probability distribution.
            S_home = _sample_discrete_S(float(pH), float(pD), float(u_arr[match_i]))
            S_away = 1.0 - S_home

            # [Live Sim Step 2c] Award league points based on the sampled outcome.
            h_id = int(row["home_team_id"])
            a_id = int(row["away_team_id"])
            if S_home == 1.0:
                points[h_id] = points.get(h_id, 0) + 3
            elif S_home == 0.5:
                points[h_id] = points.get(h_id, 0) + 1
                points[a_id] = points.get(a_id, 0) + 1
            else:
                points[a_id] = points.get(a_id, 0) + 3

            # Build Game objects for rating update (discrete S, omega=1.0).
            games_by_entity.setdefault(h_key, []).append(Game(
                opp_key=a_key, opp_R=float(a_eff.R), opp_RD=float(a_eff.RD),
                S=S_home, weight=1.0,
            ))
            games_by_entity.setdefault(a_key, []).append(Game(
                opp_key=h_key, opp_R=float(h_eff.R), opp_RD=float(h_eff.RD),
                S=S_away, weight=1.0,
            ))
            activity_date_by_entity[h_key] = match_date_val
            activity_date_by_entity[a_key] = match_date_val

            # [Live Sim Step 2d] Update live trackers using the sampled outcome.
            # This allows streaks and form to evolve as the simulation progresses.
            if team_home_tracker is not None:
                team_home_tracker.update_from_home_result(
                    h_key, S=S_home, E=home_E_base,
                )
            if form_tracker is not None:
                r_star = standardized_residual(
                    S_home, home_E_base, clip=float(config.form_residual_clip),
                )
                form_tracker.update_from_home_residual(h_key, a_key, r_star)
            if unbeaten_tracker is not None:
                unbeaten_tracker.update_from_match_result(h_key, a_key, S_home)

            # Record for draw model history.
            period_draw_history.append((
                period_idx, float(home_E_scalar),
                int(outcome_to_ordinal(S_home)),
            ))

        # --- Batch update ratings ---
        # [Live Sim Step 3] Update team ratings using the Glicko formulas based on the sampled matches.
        # These new ratings will be used for predictions in the next period.
        base_snapshot = {k: v.copy() for k, v in ratings.items()}
        updates: dict[EntityKey, EntityState] = {}

        for key, games in games_by_entity.items():
            base_self = base_snapshot.get(key)
            if base_self is None:
                continue

            if config.rating_system == "glicko1":
                self_eff = eff_snapshot.get(key, base_self)
                R_new, RD_new = glicko1_period_update(self_eff, games, config.q)
                updates[key] = EntityState(
                    R=float(R_new), RD=float(RD_new),
                    sigma=float(base_self.sigma),
                    last_active_period=period_idx,
                    last_active_date=activity_date_by_entity.get(key, period_start_date),
                )
            else:
                inactivity_dt = _inactivity_dt_for_state(
                    base_self, config=config,
                    current_period=period_idx, current_date=period_start_date,
                )
                R_new, RD_new, sigma_new = glicko2_period_update(
                    base_self, games, s=config.scale, tau=config.tau,
                    epsilon=config.epsilon, max_iter=config.max_iter,
                    fail_policy=config.volatility_fail_policy,
                    current_period=period_idx, inactivity_dt=inactivity_dt,
                    link_function=config.link_function,
                    student_t_nu=config.student_t_nu,
                )
                updates[key] = EntityState(
                    R=float(R_new), RD=float(RD_new), sigma=float(sigma_new),
                    last_active_period=period_idx,
                    last_active_date=activity_date_by_entity.get(key, period_start_date),
                )

        # Apply updates to the live ratings dict.
        for key, new_state in updates.items():
            ratings[key] = new_state

        # Extend draw history for potential refitting.
        if period_draw_history:
            draw_history.extend(period_draw_history)

    return points


def run_live_season_simulation(
    matches_df: pd.DataFrame,
    config: GlickoConfig,
    season: str,
    after_stage: int,
    *,
    n_simulations: int = 10_000,
    seed: int = 0,
    refit_draw_model: bool = True,
    output_dir: str | Path | None = None,
    team_csv: str | None = None,
    team_attributes_csv: str | None = None,
    player_csv: str | None = None,
    player_attributes_csv: str | None = None,
) -> dict[str, Any]:
    """Run a live Monte Carlo season simulation with period-by-period updates.

    Unlike ``run_season_simulation`` (frozen mode), this function processes
    remaining fixtures **period-by-period**: predict → sample → update.
    Prediction-time extensions (form, unbeaten, tactical, team home advantage)
    evolve naturally during each simulation run.

    Args:
        matches_df: canonical match dataframe.
        config: validated configuration.  May enable form, unbeaten, tactical,
            and team-specific home advantage (unlike frozen mode).
        season: target season string.
        after_stage: cutoff stage (inclusive); stages > after_stage are simulated.
        n_simulations: number of Monte Carlo runs.
        seed: RNG seed for reproducibility.
        refit_draw_model: if True, refit the draw model at each simulated
            period start using expanded (simulated) history.
        output_dir: if provided, write CSV artifacts.
        team_csv: path to Team.csv for team names.
        team_attributes_csv: path to Team_Attributes.csv for tactical lookup.
        player_csv: path to Player.csv (unused in team mode; forwarded).
        player_attributes_csv: path to Player_Attributes.csv (forwarded).

    Returns:
        A dict with the same schema as ``run_season_simulation``.
    """
    _validate_live_simulation_config(config)

    # Load team names.
    team_names: dict[int, str] | None = None
    if team_csv is not None:
        try:
            teams = pd.read_csv(team_csv)
            if "team_api_id" in teams.columns and "team_long_name" in teams.columns:
                team_names = dict(
                    zip(teams["team_api_id"].astype(int), teams["team_long_name"].astype(str))
                )
        except Exception as exc:
            logger.warning("Failed to load team names from %s: %s", team_csv, exc)

    # ---- Split data --------------------------------------------------------
    df = matches_df.copy()
    df["season"] = df["season"].astype(str)
    df["stage"] = df["stage"].astype(int)

    season_mask = df["season"] == str(season)
    prefix_mask = (~season_mask) | (season_mask & (df["stage"] <= int(after_stage)))
    remaining_mask = season_mask & (df["stage"] > int(after_stage))

    prefix_df = df[prefix_mask].copy()
    remaining_df = df[remaining_mask].copy()

    if len(remaining_df) == 0:
        raise ValueError(
            f"No remaining fixtures found for season={season!r} "
            f"after stage {after_stage}. Check season/stage values."
        )

    logger.info(
        "Live simulation split: %d prefix matches, %d remaining fixtures.",
        len(prefix_df), len(remaining_df),
    )

    # ---- Train ratings on prefix -------------------------------------------
    # [Step 1] Run backtest on the prefix to initialize ratings and trackers.
    backtest_result = run_backtest(
        prefix_df,
        config,
        return_predictions=True,
        return_current_ratings=True,
        return_tracker_state=True,
        team_attributes_csv=team_attributes_csv,
        player_csv=player_csv,
        player_attributes_csv=player_attributes_csv,
    )

    base_ratings: dict[EntityKey, EntityState] = backtest_result["current_ratings_snapshot"]
    base_draw_history: list[tuple[int, float, int]] = backtest_result["draw_history"]
    base_draw_params = backtest_result.get("draw_model_params")
    base_form_tracker: FormTracker | None = backtest_result.get("form_tracker")
    base_unbeaten_tracker: UnbeatenStreakTracker | None = backtest_result.get("unbeaten_tracker")
    base_team_home_tracker: TeamHomeAdvantageTracker | None = backtest_result.get("team_home_tracker")
    last_period_index: int = backtest_result.get("last_period_index", 0)

    # Fit final draw model on complete prefix (same as frozen mode).
    base_draw_params = _fit_final_draw_model(base_draw_history, config, base_draw_params)

    # Build tactical lookup (static, shared across all simulation runs).
    tactical_lookup: TacticalLookup | None = None
    if config.tactical_covariate_enabled and team_attributes_csv is not None:
        tactical_lookup = TacticalLookup(team_attributes_csv)

    # ---- Prepare remaining fixtures by period (stage) ----------------------
    # [Step 2] Group remaining fixtures into consecutive periods (stages).
    remaining_df = remaining_df.sort_values(
        ["stage", "date", "match_id"], kind="mergesort"
    )
    remaining_periods: list[tuple[int, pd.DataFrame]] = []
    for stage_val, grp in remaining_df.groupby("stage", sort=True):
        # Assign synthetic period indices continuing from the prefix.
        period_idx = last_period_index + int(stage_val) - int(after_stage)
        remaining_periods.append((period_idx, grp.sort_values(
            ["date", "match_id"], kind="mergesort",
        )))

    # ---- Compute start points from prefix season matches -------------------
    prefix_season_standings = build_actual_standings(
        prefix_df, season, max_stage=after_stage, team_names=team_names,
    )
    start_points: dict[int, int] = {}
    if len(prefix_season_standings) > 0:
        start_points = dict(zip(
            prefix_season_standings["team_id"].astype(int),
            prefix_season_standings["points"].astype(int),
        ))

    # Collect all team IDs.
    all_home = remaining_df["home_team_id"].astype(int).unique().tolist()
    all_away = remaining_df["away_team_id"].astype(int).unique().tolist()
    all_teams = sorted(set(all_home) | set(all_away) | set(start_points.keys()))
    for tid in all_teams:
        start_points.setdefault(tid, 0)

    # ---- Monte Carlo simulation --------------------------------------------
    # [Step 3] Run the live Monte Carlo loop. Each iteration is an independent future pathway.
    rng = np.random.default_rng(seed)
    sim_points = np.zeros((n_simulations, len(all_teams)), dtype=int)
    team_idx = {tid: i for i, tid in enumerate(all_teams)}

    for sim in range(n_simulations):
        # [Step 3a] Deep-copy the base ratings and tracker states so each run evolves independently.
        run_ratings = {k: v.copy() for k, v in base_ratings.items()}
        run_draw_history = list(base_draw_history)
        run_draw_params = copy.deepcopy(base_draw_params)
        run_form = base_form_tracker.snapshot() if base_form_tracker is not None else None
        run_unbeaten = base_unbeaten_tracker.snapshot() if base_unbeaten_tracker is not None else None
        run_team_home = base_team_home_tracker.snapshot() if base_team_home_tracker is not None else None

        # [Step 3b] Execute the full remaining schedule for this simulation run.
        total_pts = _simulate_one_run_live(
            remaining_periods,
            run_ratings,
            config,
            run_draw_params,
            run_draw_history,
            run_form,
            run_unbeaten,
            run_team_home,
            tactical_lookup,
            start_points,
            rng,
            refit_draw_model=refit_draw_model,
        )

        for tid in all_teams:
            sim_points[sim, team_idx[tid]] = total_pts.get(tid, start_points.get(tid, 0))

    # ---- Aggregate (identical to frozen mode) ------------------------------
    sim_points_float = sim_points.astype(float)
    mean_pts = sim_points_float.mean(axis=0)
    std_pts = sim_points_float.std(axis=0)
    lo_pts = np.percentile(sim_points_float, 5, axis=0)
    hi_pts = np.percentile(sim_points_float, 95, axis=0)

    sim_ranks = np.zeros_like(sim_points_float)
    for sim in range(n_simulations):
        pts_s = pd.Series(sim_points_float[sim, :])
        sim_ranks[sim, :] = pts_s.rank(ascending=False, method="average").to_numpy()
    mean_ranks = sim_ranks.mean(axis=0)

    n_teams = len(all_teams)
    title_prob = np.zeros(n_teams)
    top4_prob = np.zeros(n_teams)
    bottom3_prob = np.zeros(n_teams)
    for i in range(n_teams):
        title_prob[i] = float(np.mean(sim_ranks[:, i] == 1.0))
        top4_prob[i] = float(np.mean(sim_ranks[:, i] <= 4.0))
        bottom3_prob[i] = float(np.mean(sim_ranks[:, i] > (n_teams - 3)))

    # ---- Actual final standings --------------------------------------------
    actual_standings = build_actual_standings(df, season, team_names=team_names)
    actual_pts_map = dict(
        zip(actual_standings["team_id"].astype(int), actual_standings["points"].astype(int))
    )
    actual_rank_map = dict(
        zip(actual_standings["team_id"].astype(int), actual_standings["rank"].astype(float))
    )

    # ---- Build simulation summary ------------------------------------------
    summary_rows = []
    for i, tid in enumerate(all_teams):
        name = (team_names or {}).get(tid, str(tid))
        actual_p = actual_pts_map.get(tid, 0)
        actual_r = actual_rank_map.get(tid, float("nan"))
        summary_rows.append({
            "team_id": tid,
            "team_name": name,
            "start_points": start_points.get(tid, 0),
            "actual_points": actual_p,
            "mean_simulated_points": float(mean_pts[i]),
            "std_simulated_points": float(std_pts[i]),
            "points_lo_5": float(lo_pts[i]),
            "points_hi_95": float(hi_pts[i]),
            "mean_rank": float(mean_ranks[i]),
            "actual_rank": actual_r,
            "title_prob": float(title_prob[i]),
            "top4_prob": float(top4_prob[i]),
            "bottom3_prob": float(bottom3_prob[i]),
            "points_error": float(mean_pts[i]) - float(actual_p),
            "rank_error": float(mean_ranks[i]) - float(actual_r),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values(
        "mean_rank", ascending=True, kind="mergesort"
    ).reset_index(drop=True)

    # ---- Simulation metrics ------------------------------------------------
    valid_mask = summary_df["actual_rank"].notna()
    valid = summary_df[valid_mask]

    mae_points = float(valid["points_error"].abs().mean()) if len(valid) > 0 else float("nan")
    rmse_points = float(np.sqrt((valid["points_error"] ** 2).mean())) if len(valid) > 0 else float("nan")
    mean_abs_rank_error = float(valid["rank_error"].abs().mean()) if len(valid) > 0 else float("nan")

    spearman_corr = float("nan")
    kendall_corr = float("nan")
    if len(valid) >= 3:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                sp = spearmanr(valid["mean_rank"].to_numpy(), valid["actual_rank"].to_numpy())
                spearman_corr = float(sp.statistic) if hasattr(sp, "statistic") else float(sp[0])
            except Exception:
                pass
            try:
                kt = kendalltau(valid["mean_rank"].to_numpy(), valid["actual_rank"].to_numpy())
                kendall_corr = float(kt.statistic) if hasattr(kt, "statistic") else float(kt[0])
            except Exception:
                pass

    metrics = {
        "mae_points": mae_points,
        "rmse_points": rmse_points,
        "mean_abs_rank_error": mean_abs_rank_error,
        "spearman_rank_correlation": spearman_corr,
        "kendall_rank_correlation": kendall_corr,
        "n_simulations": n_simulations,
        "n_remaining_fixtures": len(remaining_df),
        "n_teams": n_teams,
        "seed": seed,
        "mode": "live",
    }
    metrics_df = pd.DataFrame([metrics])

    # ---- Write artifacts ---------------------------------------------------
    artifacts: dict[str, str] = {}
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        p = out / "simulation_summary.csv"
        summary_df.to_csv(p, index=False)
        artifacts["simulation_summary_csv"] = str(p)

        p = out / "actual_final_standings.csv"
        actual_standings.to_csv(p, index=False)
        artifacts["actual_final_standings_csv"] = str(p)

        p = out / "simulation_metrics.csv"
        metrics_df.to_csv(p, index=False)
        artifacts["simulation_metrics_csv"] = str(p)

    return {
        "simulation_summary": summary_df,
        "actual_final_standings": actual_standings,
        "simulation_metrics": metrics,
        "artifacts": artifacts,
        "config": config,
    }
