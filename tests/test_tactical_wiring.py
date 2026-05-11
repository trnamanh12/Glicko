"""Tests for tactical covariate gaps in the backtest (stacking features)."""

import pandas as pd
import pytest

from glicko.config import GlickoConfig
from glicko.eval.backtest import run_backtest
from glicko.extensions.tactical import TacticalLookup, tactical_raw_gaps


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


class TestTacticalRawGaps:
    def test_no_lookup_returns_empty(self):
        gaps = tactical_raw_gaps(
            home_team_id=1,
            away_team_id=2,
            match_date=pd.Timestamp("2020-01-01"),
            lookup=None,
        )
        assert gaps == {}

    def test_known_teams_return_gaps(self, tmp_path):
        csv = tmp_path / "team_attr.csv"
        csv.write_text(
            "id,team_api_id,date,buildUpPlaySpeed,defencePressure\n"
            "1,10,2015-01-01,70,60\n"
            "2,20,2015-01-01,30,40\n"
        )
        lookup = TacticalLookup(str(csv))
        gaps = tactical_raw_gaps(
            home_team_id=10,
            away_team_id=20,
            match_date=pd.Timestamp("2015-08-15"),
            lookup=lookup,
        )
        # Should contain gap features for the columns present
        assert "buildUpPlaySpeed_gap" in gaps
        assert "defencePressure_gap" in gaps
        # 70 - 30 = 40
        assert gaps["buildUpPlaySpeed_gap"] == 40.0
        # 60 - 40 = 20
        assert gaps["defencePressure_gap"] == 20.0

    def test_missing_team_returns_empty(self, tmp_path):
        csv = tmp_path / "team_attr.csv"
        csv.write_text(
            "id,team_api_id,date,buildUpPlaySpeed,defencePressure\n"
            "1,10,2015-01-01,70,50\n"
        )
        lookup = TacticalLookup(str(csv))
        gaps = tactical_raw_gaps(
            home_team_id=10,
            away_team_id=999,  # not in CSV
            match_date=pd.Timestamp("2015-08-15"),
            lookup=lookup,
        )
        assert gaps == {}
