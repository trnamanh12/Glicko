"""Tests for tactical covariate wiring in the backtest (Spec §19)."""

import pandas as pd
import pytest

from glicko.config import GlickoConfig
from glicko.eval.backtest import run_backtest
from glicko.extensions.tactical import TacticalLookup, tactical_rating_shift_R


def _small_matches_df() -> pd.DataFrame:
    """Minimal matches DataFrame for team-mode backtest."""
    return pd.DataFrame(
        {
            "match_id": [1, 2, 3],
            "date": pd.to_datetime(["2015-08-15", "2015-08-16", "2015-08-22"]),
            "season": ["2015/2016"] * 3,
            "stage": [1, 1, 2],
            "home_team_id": [10, 20, 30],
            "away_team_id": [20, 30, 10],
            "home_goals": [2, 1, 0],
            "away_goals": [1, 1, 3],
            "S_home": [1.0, 0.5, 0.0],
        }
    )


class TestTacticalRatingShift:
    def test_no_lookup_returns_zero(self):
        shift = tactical_rating_shift_R(
            home_team_id=1,
            away_team_id=2,
            match_date=pd.Timestamp("2020-01-01"),
            lookup=None,
            beta=5.0,
        )
        assert shift == 0.0

    def test_known_teams_return_nonzero(self, tmp_path):
        csv = tmp_path / "team_attr.csv"
        csv.write_text(
            "id,team_api_id,date,buildUpPlaySpeed,defencePressure\n"
            "1,10,2015-01-01,70,50\n"
            "2,20,2015-01-01,50,30\n"
        )
        lookup = TacticalLookup(str(csv))
        shift = tactical_rating_shift_R(
            home_team_id=10,
            away_team_id=20,
            match_date=pd.Timestamp("2015-08-15"),
            lookup=lookup,
            beta=5.0,
        )
        # Home team has higher tactical score => positive shift
        assert shift > 0.0

    def test_missing_team_returns_zero(self, tmp_path):
        csv = tmp_path / "team_attr.csv"
        csv.write_text(
            "id,team_api_id,date,buildUpPlaySpeed\n"
            "1,10,2015-01-01,70\n"
        )
        lookup = TacticalLookup(str(csv))
        shift = tactical_rating_shift_R(
            home_team_id=10,
            away_team_id=999,  # not in CSV
            match_date=pd.Timestamp("2015-08-15"),
            lookup=lookup,
            beta=5.0,
        )
        assert shift == 0.0

    def test_beta_zero_returns_zero(self, tmp_path):
        csv = tmp_path / "team_attr.csv"
        csv.write_text(
            "id,team_api_id,date,buildUpPlaySpeed\n"
            "1,10,2015-01-01,70\n"
            "2,20,2015-01-01,50\n"
        )
        lookup = TacticalLookup(str(csv))
        shift = tactical_rating_shift_R(
            home_team_id=10,
            away_team_id=20,
            match_date=pd.Timestamp("2015-08-15"),
            lookup=lookup,
            beta=0.0,
        )
        assert shift == 0.0


class TestTacticalInBacktest:
    def test_tactical_disabled_no_column(self):
        """Tactical disabled => no tactical_delta_R column in predictions."""
        df = _small_matches_df()
        cfg = GlickoConfig(tactical_covariate_enabled=False)
        res = run_backtest(df, cfg, return_predictions=True)
        pred = res["predictions"]
        assert "tactical_delta_R" not in pred.columns

    def test_tactical_enabled_without_csv_still_runs(self):
        """Tactical enabled but no CSV => shift is 0, column still present."""
        df = _small_matches_df()
        cfg = GlickoConfig(tactical_covariate_enabled=True, tactical_beta=5.0)
        res = run_backtest(df, cfg, return_predictions=True)
        pred = res["predictions"]
        assert "tactical_delta_R" in pred.columns
        assert (pred["tactical_delta_R"] == 0.0).all()

    def test_tactical_enabled_with_csv_produces_shift(self, tmp_path):
        """Tactical enabled with CSV => shift values appear in predictions."""
        csv = tmp_path / "team_attr.csv"
        csv.write_text(
            "id,team_api_id,date,buildUpPlaySpeed,defencePressure\n"
            "1,10,2015-01-01,80,60\n"
            "2,20,2015-01-01,40,30\n"
            "3,30,2015-01-01,50,50\n"
        )
        df = _small_matches_df()
        cfg = GlickoConfig(tactical_covariate_enabled=True, tactical_beta=5.0)
        res = run_backtest(
            df, cfg, return_predictions=True, team_attributes_csv=str(csv)
        )
        pred = res["predictions"]
        assert "tactical_delta_R" in pred.columns
        # At least one match should have non-zero shift (teams 10 vs 20 differ).
        assert pred["tactical_delta_R"].abs().max() > 0.0
