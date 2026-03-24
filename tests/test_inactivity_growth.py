import pandas as pd
import pytest

from glicko.config import GlickoConfig
from glicko.core.glicko1 import inflate_rd_glicko1
from glicko.eval.backtest import run_backtest


def _matches_df(second_match_date: str) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "match_id": [1, 2],
            "date": ["2024-01-01", second_match_date],
            "season": ["23/24", "23/24"],
            "stage": [1, 2],
            "home_team_id": [1, 1],
            "away_team_id": [2, 2],
            "home_goals": [1, 1],
            "away_goals": [0, 0],
            "S_home": [1.0, 1.0],
            "S_away": [0.0, 0.0],
        }
    )
    df["date"] = pd.to_datetime(df["date"])
    return df


def _team1_after_first_period(res: dict) -> pd.Series:
    preds = res["predictions"]
    hist = res["historical_ratings"]
    first_period = int(preds.iloc[0]["period_index"])
    return hist[
        (hist["period_index"] == first_period)
        & (hist["entity_type"] == "team")
        & (hist["entity_id"] == 1)
    ].iloc[0]


def test_day_based_inactivity_has_no_growth_at_seven_day_gap():
    config = GlickoConfig(
        rating_system="glicko1",
        rating_mode="team",
        period_mode="per_match",
        c=40.0,
        inactivity_mode="days_break_aware",
        inactivity_grace_days=7.0,
        inactivity_unit_days=7.0,
    )

    res = run_backtest(
        _matches_df("2024-01-08"),
        config,
        return_predictions=True,
        include_historical_ratings=True,
    )

    preds = res["predictions"]
    team1_after_match1 = _team1_after_first_period(res)

    assert preds.iloc[1]["home_RD"] == pytest.approx(team1_after_match1["RD"], abs=1e-9)


def test_day_based_inactivity_scales_with_elapsed_days_beyond_grace():
    config = GlickoConfig(
        rating_system="glicko1",
        rating_mode="team",
        period_mode="per_match",
        c=40.0,
        inactivity_mode="days_break_aware",
        inactivity_grace_days=7.0,
        inactivity_unit_days=7.0,
    )

    res = run_backtest(
        _matches_df("2024-01-22"),
        config,
        return_predictions=True,
        include_historical_ratings=True,
    )

    preds = res["predictions"]
    team1_after_match1 = _team1_after_first_period(res)
    expected_rd = inflate_rd_glicko1(float(team1_after_match1["RD"]), config.c, 2.0, config.rd_max)

    assert preds.iloc[1]["home_RD"] == pytest.approx(expected_rd, abs=1e-9)


def test_period_based_inactivity_mode_remains_available():
    config = GlickoConfig(
        rating_system="glicko1",
        rating_mode="team",
        period_mode="per_match",
        c=40.0,
        inactivity_mode="periods",
    )

    res = run_backtest(
        _matches_df("2024-01-22"),
        config,
        return_predictions=True,
        include_historical_ratings=True,
    )

    preds = res["predictions"]
    team1_after_match1 = _team1_after_first_period(res)
    expected_rd = inflate_rd_glicko1(float(team1_after_match1["RD"]), config.c, 1.0, config.rd_max)

    assert preds.iloc[1]["home_RD"] == pytest.approx(expected_rd, abs=1e-9)
