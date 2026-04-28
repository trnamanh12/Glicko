"""Tests for season simulation (src/glicko/eval/simulation.py).

Covers:
  - Standings builder computes PL-style W/D/L/GF/GA/GD/points correctly.
  - draw_model="none" raises before simulation.
  - Identical seed gives identical simulation summaries.
  - Changing future results does not change remaining_fixture_probabilities.
  - Points-only tie handling uses average simulated ranks.
  - Live simulation: predict → sample → update per period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from glicko.config import GlickoConfig
from glicko.eval.simulation import (
    build_actual_standings,
    run_season_simulation,
    run_live_season_simulation,
)


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

def _tiny_season_df() -> pd.DataFrame:
    """Two-team season: 4 stages, 4 matches.

    Stage 1-2 form the prefix, stages 3-4 are remaining fixtures.
    """
    return pd.DataFrame({
        "match_id": [1, 2, 3, 4],
        "date": ["2020-01-01", "2020-01-08", "2020-01-15", "2020-01-22"],
        "season": ["2019/2020"] * 4,
        "stage": [1, 2, 3, 4],
        "home_team_id": [1, 2, 1, 2],
        "away_team_id": [2, 1, 2, 1],
        "home_goals": [2, 0, 1, 0],
        "away_goals": [0, 0, 0, 1],
        "S_home": [1.0, 0.5, 1.0, 0.0],
    })


def _multi_season_df() -> pd.DataFrame:
    """Prior season + target season for simulation testing."""
    prior = pd.DataFrame({
        "match_id": [101, 102, 103, 104],
        "date": ["2019-01-01", "2019-01-08", "2019-01-15", "2019-01-22"],
        "season": ["2018/2019"] * 4,
        "stage": [1, 2, 3, 4],
        "home_team_id": [1, 2, 1, 2],
        "away_team_id": [2, 1, 2, 1],
        "home_goals": [1, 1, 0, 2],
        "away_goals": [0, 0, 1, 1],
        "S_home": [1.0, 1.0, 0.0, 1.0],
    })
    target = _tiny_season_df()
    return pd.concat([prior, target], ignore_index=True)


def _three_team_season_df() -> pd.DataFrame:
    """Three-team season for tie-breaking tests."""
    return pd.DataFrame({
        "match_id": list(range(1, 7)),
        "date": [
            "2020-01-01", "2020-01-08", "2020-01-15",
            "2020-01-22", "2020-01-29", "2020-02-05",
        ],
        "season": ["2019/2020"] * 6,
        "stage": [1, 2, 3, 4, 5, 6],
        "home_team_id": [1, 2, 3, 1, 2, 3],
        "away_team_id": [2, 3, 1, 3, 1, 2],
        "home_goals": [1, 1, 1, 0, 0, 0],
        "away_goals": [1, 1, 1, 0, 0, 0],
        "S_home": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    })


def _simulation_config(**overrides) -> GlickoConfig:
    """Config suitable for simulation testing (small min_matches)."""
    defaults = dict(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        draw_model="ordered_logit",
        ordered_logit_min_matches=3,
        home_advantage_R=0.0,
    )
    defaults.update(overrides)
    return GlickoConfig(**defaults)


# ---------------------------------------------------------------------------
# Tests: build_actual_standings
# ---------------------------------------------------------------------------

class TestBuildActualStandings:
    def test_basic_standings(self):
        df = _tiny_season_df()
        standings = build_actual_standings(df, "2019/2020")
        assert len(standings) == 2
        assert set(standings.columns) >= {
            "team_id", "played", "W", "D", "L", "GF", "GA", "GD", "points", "rank",
        }
        t1 = standings[standings["team_id"] == 1].iloc[0]
        # Team 1: home W(2-0), away D(0-0), home W(1-0), away W(0-1 => S=0 => L)
        # Actually: match 1 home W, match 2 away D, match 3 home W, match 4 away W(S=0 => away wins => team 1 is away => team 1 wins)
        # Match 4: home=2 away=1, home_goals=0 away_goals=1, S_home=0 => away wins
        # Team 1 is away in match 4 => team 1 wins
        assert int(t1["W"]) == 3  # matches 1, 3, 4(as away)
        assert int(t1["D"]) == 1  # match 2
        assert int(t1["L"]) == 0
        assert int(t1["points"]) == 10  # 3*3 + 1

    def test_max_stage_filter(self):
        df = _tiny_season_df()
        standings = build_actual_standings(df, "2019/2020", max_stage=2)
        t1 = standings[standings["team_id"] == 1].iloc[0]
        assert int(t1["played"]) == 2
        assert int(t1["W"]) == 1  # match 1
        assert int(t1["D"]) == 1  # match 2 (as away, 0-0)
        assert int(t1["points"]) == 4  # 3 + 1

    def test_empty_season(self):
        df = _tiny_season_df()
        standings = build_actual_standings(df, "2099/2100")
        assert len(standings) == 0

    def test_ties_get_average_rank(self):
        df = _three_team_season_df()
        standings = build_actual_standings(df, "2019/2020")
        # All teams draw all matches => 6 points each => all rank 2.0 (average of 1,2,3)
        assert len(standings) == 3
        assert standings["points"].nunique() == 1
        assert standings["rank"].tolist() == pytest.approx([2.0, 2.0, 2.0])

    def test_team_names_applied(self):
        df = _tiny_season_df()
        names = {1: "Arsenal", 2: "Chelsea"}
        standings = build_actual_standings(df, "2019/2020", team_names=names)
        assert "Arsenal" in standings["team_name"].tolist()
        assert "Chelsea" in standings["team_name"].tolist()


# ---------------------------------------------------------------------------
# Tests: run_season_simulation
# ---------------------------------------------------------------------------

class TestRunSeasonSimulation:
    def test_draw_model_none_raises(self):
        cfg = _simulation_config(draw_model="none")
        # draw_model="none" should fail validation
        with pytest.raises(ValueError, match="draw_model"):
            run_season_simulation(
                _multi_season_df(), cfg, season="2019/2020", after_stage=2,
                n_simulations=10, seed=0,
            )

    def test_player_mode_raises(self):
        with pytest.raises(ValueError, match="rating_mode"):
            cfg = GlickoConfig(
                rating_system="glicko2",
                rating_mode="player",
                period_mode="per_match",
                draw_model="ordered_logit",
                ordered_logit_min_matches=3,
            )
            run_season_simulation(
                _multi_season_df(), cfg, season="2019/2020", after_stage=2,
                n_simulations=10, seed=0,
            )

    def test_form_enabled_raises(self):
        cfg = _simulation_config(form_enabled=True, form_rho=0.85, form_beta_R=50.0)
        with pytest.raises(ValueError, match="form"):
            run_season_simulation(
                _multi_season_df(), cfg, season="2019/2020", after_stage=2,
                n_simulations=10, seed=0,
            )

    def test_identical_seed_gives_identical_results(self):
        cfg = _simulation_config()
        df = _multi_season_df()
        r1 = run_season_simulation(df, cfg, "2019/2020", 2, n_simulations=100, seed=42)
        r2 = run_season_simulation(df, cfg, "2019/2020", 2, n_simulations=100, seed=42)

        s1 = r1["simulation_summary"].sort_values("team_id").reset_index(drop=True)
        s2 = r2["simulation_summary"].sort_values("team_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(s1, s2)

    def test_different_seed_gives_different_results(self):
        cfg = _simulation_config()
        df = _multi_season_df()
        r1 = run_season_simulation(df, cfg, "2019/2020", 2, n_simulations=100, seed=0)
        r2 = run_season_simulation(df, cfg, "2019/2020", 2, n_simulations=100, seed=999)

        s1 = r1["simulation_summary"].sort_values("team_id").reset_index(drop=True)
        s2 = r2["simulation_summary"].sort_values("team_id").reset_index(drop=True)
        # Means should differ (probabilistically, almost certainly with 100 sims)
        assert not np.allclose(
            s1["mean_simulated_points"].to_numpy(),
            s2["mean_simulated_points"].to_numpy(),
        )

    def test_changing_future_results_does_not_change_fixture_probs(self):
        cfg = _simulation_config()
        df1 = _multi_season_df()
        df2 = _multi_season_df()
        # Change future match outcomes (stages 3, 4).
        future_mask = (df2["season"] == "2019/2020") & (df2["stage"] > 2)
        df2.loc[future_mask, "home_goals"] = 0
        df2.loc[future_mask, "away_goals"] = 3
        df2.loc[future_mask, "S_home"] = 0.0

        r1 = run_season_simulation(df1, cfg, "2019/2020", 2, n_simulations=10, seed=0)
        r2 = run_season_simulation(df2, cfg, "2019/2020", 2, n_simulations=10, seed=0)

        fp1 = r1["remaining_fixture_probabilities"].sort_values("match_id").reset_index(drop=True)
        fp2 = r2["remaining_fixture_probabilities"].sort_values("match_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(
            fp1[["home_win_prob", "draw_prob", "away_win_prob"]],
            fp2[["home_win_prob", "draw_prob", "away_win_prob"]],
        )

    def test_simulation_produces_expected_artifacts(self, tmp_path):
        cfg = _simulation_config()
        result = run_season_simulation(
            _multi_season_df(), cfg, "2019/2020", 2,
            n_simulations=50, seed=0, output_dir=str(tmp_path),
        )
        artifacts = result["artifacts"]
        assert "simulation_summary_csv" in artifacts
        assert "actual_final_standings_csv" in artifacts
        assert "remaining_fixture_probabilities_csv" in artifacts
        assert "simulation_metrics_csv" in artifacts
        for path in artifacts.values():
            assert pd.read_csv(path) is not None

    def test_simulation_metrics_are_finite(self):
        cfg = _simulation_config()
        result = run_season_simulation(
            _multi_season_df(), cfg, "2019/2020", 2,
            n_simulations=100, seed=0,
        )
        m = result["simulation_metrics"]
        assert np.isfinite(m["mae_points"])
        assert np.isfinite(m["rmse_points"])
        assert np.isfinite(m["mean_abs_rank_error"])

    def test_davidson_draw_model_works(self):
        cfg = _simulation_config(draw_model="davidson")
        result = run_season_simulation(
            _multi_season_df(), cfg, "2019/2020", 2,
            n_simulations=50, seed=0,
        )
        assert len(result["simulation_summary"]) == 2
        assert len(result["remaining_fixture_probabilities"]) == 2

    def test_no_remaining_fixtures_raises(self):
        cfg = _simulation_config()
        with pytest.raises(ValueError, match="No remaining fixtures"):
            run_season_simulation(
                _multi_season_df(), cfg, "2019/2020", 99,
                n_simulations=10, seed=0,
            )

    def test_points_only_tie_handling_uses_average_ranks(self):
        """When all teams tie on points, average rank should be used."""
        cfg = _simulation_config()
        df = _three_team_season_df()
        # Add a prior season for training history.
        prior = pd.DataFrame({
            "match_id": [101, 102, 103, 104],
            "date": ["2019-01-01", "2019-01-08", "2019-01-15", "2019-01-22"],
            "season": ["2018/2019"] * 4,
            "stage": [1, 2, 3, 4],
            "home_team_id": [1, 2, 3, 1],
            "away_team_id": [2, 3, 1, 3],
            "home_goals": [1, 0, 0, 2],
            "away_goals": [0, 1, 1, 0],
            "S_home": [1.0, 0.0, 0.0, 1.0],
        })
        combined = pd.concat([prior, df], ignore_index=True)
        result = run_season_simulation(
            combined, cfg, "2019/2020", 3,
            n_simulations=100, seed=0,
        )
        # The actual standings have all ties -> rank should be 2.0 for all.
        actual = result["actual_final_standings"]
        assert actual["rank"].tolist() == pytest.approx([2.0, 2.0, 2.0])


# ---------------------------------------------------------------------------
# Tests: run_live_season_simulation
# ---------------------------------------------------------------------------

class TestRunLiveSeasonSimulation:
    def test_live_identical_seed_gives_identical_results(self):
        cfg = _simulation_config()
        df = _multi_season_df()
        r1 = run_live_season_simulation(df, cfg, "2019/2020", 2, n_simulations=50, seed=42)
        r2 = run_live_season_simulation(df, cfg, "2019/2020", 2, n_simulations=50, seed=42)

        s1 = r1["simulation_summary"].sort_values("team_id").reset_index(drop=True)
        s2 = r2["simulation_summary"].sort_values("team_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(s1, s2)

    def test_live_different_seed_gives_different_results(self):
        cfg = _simulation_config()
        df = _multi_season_df()
        r1 = run_live_season_simulation(df, cfg, "2019/2020", 2, n_simulations=50, seed=0)
        r2 = run_live_season_simulation(df, cfg, "2019/2020", 2, n_simulations=50, seed=999)

        s1 = r1["simulation_summary"].sort_values("team_id").reset_index(drop=True)
        s2 = r2["simulation_summary"].sort_values("team_id").reset_index(drop=True)
        assert not np.allclose(
            s1["mean_simulated_points"].to_numpy(),
            s2["mean_simulated_points"].to_numpy(),
        )

    def test_live_metrics_are_finite(self):
        cfg = _simulation_config()
        result = run_live_season_simulation(
            _multi_season_df(), cfg, "2019/2020", 2,
            n_simulations=50, seed=0,
        )
        m = result["simulation_metrics"]
        assert np.isfinite(m["mae_points"])
        assert np.isfinite(m["rmse_points"])
        assert np.isfinite(m["mean_abs_rank_error"])
        assert m["mode"] == "live"

    def test_live_form_enabled_works(self):
        """Form tracker should be allowed and evolve during live simulation."""
        cfg = _simulation_config(
            form_enabled=True, form_rho=0.85, form_beta_R=50.0,
        )
        df = _multi_season_df()
        result = run_live_season_simulation(
            df, cfg, "2019/2020", 2, n_simulations=30, seed=0,
        )
        assert len(result["simulation_summary"]) == 2
        assert np.isfinite(result["simulation_metrics"]["mae_points"])

    def test_live_unbeaten_enabled_works(self):
        """Unbeaten tracker should be allowed and evolve during live simulation."""
        cfg = _simulation_config(
            unbeaten_enabled=True, unbeaten_beta_R=10.0,
        )
        df = _multi_season_df()
        result = run_live_season_simulation(
            df, cfg, "2019/2020", 2, n_simulations=30, seed=0,
        )
        assert len(result["simulation_summary"]) == 2
        assert np.isfinite(result["simulation_metrics"]["mae_points"])

    def test_live_team_home_advantage_works(self):
        """Team-specific home advantage should be allowed in live mode."""
        cfg = _simulation_config(
            team_home_advantage_enabled=True,
            home_advantage_R=30.0,
            team_home_advantage_alpha=0.15,
            team_home_advantage_k_R=30.0,
        )
        df = _multi_season_df()
        result = run_live_season_simulation(
            df, cfg, "2019/2020", 2, n_simulations=30, seed=0,
        )
        assert len(result["simulation_summary"]) == 2

    def test_live_produces_expected_artifacts(self, tmp_path):
        cfg = _simulation_config()
        result = run_live_season_simulation(
            _multi_season_df(), cfg, "2019/2020", 2,
            n_simulations=30, seed=0, output_dir=str(tmp_path),
        )
        artifacts = result["artifacts"]
        assert "simulation_summary_csv" in artifacts
        assert "actual_final_standings_csv" in artifacts
        assert "simulation_metrics_csv" in artifacts
        for path in artifacts.values():
            assert pd.read_csv(path) is not None

    def test_live_draw_model_none_raises(self):
        cfg = _simulation_config(draw_model="none")
        with pytest.raises(ValueError, match="draw_model"):
            run_live_season_simulation(
                _multi_season_df(), cfg, season="2019/2020", after_stage=2,
                n_simulations=10, seed=0,
            )

    def test_live_stacking_raises(self):
        cfg = _simulation_config(stacking_enabled=True, stacking_min_matches=3)
        with pytest.raises(ValueError, match="stacking"):
            run_live_season_simulation(
                _multi_season_df(), cfg, season="2019/2020", after_stage=2,
                n_simulations=10, seed=0,
            )

    def test_live_no_remaining_fixtures_raises(self):
        cfg = _simulation_config()
        with pytest.raises(ValueError, match="No remaining fixtures"):
            run_live_season_simulation(
                _multi_season_df(), cfg, "2019/2020", 99,
                n_simulations=10, seed=0,
            )

    def test_live_davidson_works(self):
        cfg = _simulation_config(draw_model="davidson")
        result = run_live_season_simulation(
            _multi_season_df(), cfg, "2019/2020", 2,
            n_simulations=30, seed=0,
        )
        assert len(result["simulation_summary"]) == 2

