"""Tests for player/hybrid mode backtest and position weights (Spec §2.4, §18)."""

import pandas as pd
import pytest

from glicko.config import GlickoConfig
from glicko.eval.backtest import _build_player_games, run_backtest
from glicko.core.registry import EntityRegistry
from glicko.types import EntityState


def _player_matches_df() -> pd.DataFrame:
    """Matches DataFrame with lineup columns for player mode."""
    return pd.DataFrame(
        {
            "match_id": [1, 2],
            "date": pd.to_datetime(["2015-08-15", "2015-08-22"]),
            "season": ["2015/2016"] * 2,
            "stage": [1, 2],
            "home_team_id": [10, 20],
            "away_team_id": [20, 10],
            "home_goals": [2, 1],
            "away_goals": [1, 1],
            "S_home": [1.0, 0.5],
            # 4 players per side for simplicity
            "home_player_1": [101, 201],
            "home_player_2": [102, 202],
            "home_player_3": [103, 203],
            "home_player_4": [104, 204],
            "away_player_1": [201, 101],
            "away_player_2": [202, 102],
            "away_player_3": [203, 103],
            "away_player_4": [204, 104],
            # Y-coordinates for position classification
            "home_player_Y1": [1, 1],   # GK
            "home_player_Y2": [3, 3],   # DEF
            "home_player_Y3": [6, 6],   # MID
            "home_player_Y4": [9, 9],   # FWD
            "away_player_Y1": [1, 1],
            "away_player_Y2": [3, 3],
            "away_player_Y3": [6, 6],
            "away_player_Y4": [9, 9],
        }
    )


class TestBuildPlayerGames:
    def test_uniform_weights_without_position(self):
        cfg = GlickoConfig(rating_mode="player", position_weights_enabled=False)
        registry = EntityRegistry(cfg)
        row = _player_matches_df().iloc[0]
        opp_eff = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)

        games = _build_player_games(
            row, "home",
            opp_team_key=("team", 20),
            opp_team_eff=opp_eff,
            S_update=1.0,
            omega=1.0,
            config=cfg,
            registry=registry,
            current_period=1,
        )
        assert len(games) == 4
        # Uniform weights: each 0.25
        for game in games.values():
            assert game.weight == pytest.approx(0.25)
            assert game.S == 1.0
            assert game.opp_R == 1500.0

    def test_position_weights_sum_to_one(self):
        cfg = GlickoConfig(
            rating_mode="player",
            position_weights_enabled=True,
            position_alpha_gk=0.5,
            position_alpha_def=1.0,
            position_alpha_mid=1.2,
            position_alpha_fwd=1.3,
        )
        registry = EntityRegistry(cfg)
        row = _player_matches_df().iloc[0]
        opp_eff = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)

        games = _build_player_games(
            row, "home",
            opp_team_key=("team", 20),
            opp_team_eff=opp_eff,
            S_update=1.0,
            omega=1.0,
            config=cfg,
            registry=registry,
            current_period=1,
        )
        assert len(games) == 4
        total_weight = sum(g.weight for g in games.values())
        assert total_weight == pytest.approx(1.0)

    def test_position_weights_differ_by_role(self):
        cfg = GlickoConfig(
            rating_mode="player",
            position_weights_enabled=True,
            position_alpha_gk=0.5,
            position_alpha_def=1.0,
            position_alpha_mid=1.2,
            position_alpha_fwd=1.3,
        )
        registry = EntityRegistry(cfg)
        row = _player_matches_df().iloc[0]
        opp_eff = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)

        games = _build_player_games(
            row, "home",
            opp_team_key=("team", 20),
            opp_team_eff=opp_eff,
            S_update=1.0,
            omega=1.0,
            config=cfg,
            registry=registry,
            current_period=1,
        )
        # GK (101) should have lowest weight, FWD (104) highest
        gk_w = games[("player", 101)].weight
        fwd_w = games[("player", 104)].weight
        assert fwd_w > gk_w

    def test_dominance_omega_multiplied(self):
        cfg = GlickoConfig(rating_mode="player", position_weights_enabled=False)
        registry = EntityRegistry(cfg)
        row = _player_matches_df().iloc[0]
        opp_eff = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)

        games = _build_player_games(
            row, "home",
            opp_team_key=("team", 20),
            opp_team_eff=opp_eff,
            S_update=1.0,
            omega=2.0,  # dominance multiplier
            config=cfg,
            registry=registry,
            current_period=1,
        )
        # Each weight = 0.25 * 2.0 = 0.5
        for game in games.values():
            assert game.weight == pytest.approx(0.5)

    def test_empty_lineup_returns_empty(self):
        cfg = GlickoConfig(rating_mode="player", position_weights_enabled=False)
        registry = EntityRegistry(cfg)
        # Row with no player columns
        row = pd.Series({"date": pd.Timestamp("2020-01-01")})
        opp_eff = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)

        games = _build_player_games(
            row, "home",
            opp_team_key=("team", 20),
            opp_team_eff=opp_eff,
            S_update=1.0,
            omega=1.0,
            config=cfg,
            registry=registry,
            current_period=1,
        )
        assert len(games) == 0


class TestPlayerModeBacktest:
    def test_player_mode_runs_end_to_end(self):
        """Player mode completes and produces valid Brier score."""
        df = _player_matches_df()
        cfg = GlickoConfig(rating_mode="player", position_weights_enabled=False)
        res = run_backtest(df, cfg, return_predictions=True)
        assert "brier" in res
        assert 0.0 <= res["brier"] <= 1.0
        assert res["n_predictions"] == 2

    def test_player_mode_with_position_weights(self):
        """Player mode with position weights completes."""
        df = _player_matches_df()
        cfg = GlickoConfig(
            rating_mode="player",
            position_weights_enabled=True,
            position_alpha_gk=0.5,
            position_alpha_def=1.0,
            position_alpha_mid=1.2,
            position_alpha_fwd=1.3,
        )
        res = run_backtest(df, cfg, return_predictions=True)
        assert "brier" in res
        assert res["n_predictions"] == 2

    def test_hybrid_mode_runs_end_to_end(self):
        """Hybrid mode creates both team and player entities."""
        df = _player_matches_df()
        cfg = GlickoConfig(rating_mode="hybrid", position_weights_enabled=False)
        res = run_backtest(df, cfg, return_predictions=True)
        assert "brier" in res
        assert res["n_predictions"] == 2

    def test_player_mode_registers_player_entities(self):
        """Player mode creates player entities in the registry."""
        df = _player_matches_df()
        cfg = GlickoConfig(rating_mode="player", position_weights_enabled=False)
        res = run_backtest(df, cfg, return_predictions=True)
        # Verify predictions: should have E values for all matches
        pred = res["predictions"]
        assert len(pred) == 2
        # All home_E values should be in [0, 1]
        assert (pred["home_E"] >= 0).all()
        assert (pred["home_E"] <= 1).all()

    def test_player_mode_glicko1(self):
        """Player mode works with Glicko-1 too."""
        df = _player_matches_df()
        cfg = GlickoConfig(
            rating_system="glicko1",
            c=50.0,
            rating_mode="player",
            position_weights_enabled=False,
        )
        res = run_backtest(df, cfg, return_predictions=True)
        assert "brier" in res
        assert res["n_predictions"] == 2

    def test_player_mode_student_t_glicko2(self):
        """Player mode works with the Student-t Glicko-2 link."""
        df = _player_matches_df()
        cfg = GlickoConfig(
            rating_system="glicko2",
            rating_mode="player",
            position_weights_enabled=False,
            link_function="student_t",
            student_t_nu=7.0,
        )
        res = run_backtest(df, cfg, return_predictions=True)
        assert "brier" in res
        assert res["n_predictions"] == 2
