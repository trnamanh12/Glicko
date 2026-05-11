import pandas as pd
import pytest

from glicko.config import GlickoConfig
from glicko.eval.backtest import run_backtest
from glicko.extensions.team_home_advantage import TeamHomeAdvantageTracker


def _repeat_home_matches_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [1, 2],
            "date": pd.to_datetime(["2020-01-01", "2020-01-08"]),
            "season": ["2019/2020", "2019/2020"],
            "stage": [1, 2],
            "home_team_id": [1, 1],
            "away_team_id": [2, 2],
            "home_goals": [1, 1],
            "away_goals": [0, 0],
            "S_home": [1.0, 1.0],
        }
    )


def _same_week_repeat_home_matches_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [1, 2],
            "date": pd.to_datetime(["2020-01-06", "2020-01-08"]),
            "season": ["2019/2020", "2019/2020"],
            "stage": [1, 2],
            "home_team_id": [1, 1],
            "away_team_id": [2, 2],
            "home_goals": [1, 1],
            "away_goals": [0, 0],
            "S_home": [1.0, 1.0],
        }
    )


def test_team_home_advantage_tracker_uses_ewma_update():
    tracker = TeamHomeAdvantageTracker(baseline_R=30.0, alpha=0.2, k_R=100.0)
    key = ("team", 10)

    assert tracker.get(key) == pytest.approx(30.0)

    updated = tracker.update_from_home_result(key, S=1.0, E=0.25)
    expected = 0.8 * 30.0 + 0.2 * (30.0 + (1.0 - 0.25) * 100.0)

    assert updated == pytest.approx(expected)
    assert tracker.home_matches(key) == 1


def test_team_home_advantage_in_backtest_boosts_later_home_prediction():
    df = _repeat_home_matches_df()
    base = GlickoConfig(rating_system="glicko2", rating_mode="team", period_mode="per_match")
    with_team_home = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        team_home_advantage_enabled=True,
        team_home_advantage_alpha=0.8,
        team_home_advantage_k_R=100.0,
    )

    res0 = run_backtest(df, base, return_predictions=True)
    res1 = run_backtest(df, with_team_home, return_predictions=True)

    pred0 = res0["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)
    pred1 = res1["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    assert "team_home_advantage_R" not in pred0.columns
    assert "team_home_advantage_R" in pred1.columns

    assert float(pred1.loc[0, "team_home_advantage_R"]) == pytest.approx(0.0)
    assert float(pred1.loc[1, "team_home_advantage_R"]) == pytest.approx(40.0, abs=1e-10)
    assert float(pred1.loc[1, "home_E"]) > float(pred0.loc[1, "home_E"])

    team_home_df = res1["team_home_advantages"].sort_values(["team_id"], kind="mergesort").reset_index(drop=True)
    team1 = team_home_df.loc[team_home_df["team_id"] == 1].iloc[0]
    expected_final = 0.2 * 40.0 + 0.8 * (40.0 + (1.0 - float(pred1.loc[1, "home_E"])) * 100.0)

    assert float(team1["team_home_advantage_R"]) == pytest.approx(expected_final)
    assert int(team1["home_matches"]) == 2


def test_team_home_advantage_is_frozen_within_weekly_period():
    df = _same_week_repeat_home_matches_df()
    base = GlickoConfig(rating_system="glicko2", rating_mode="team", period_mode="weekly")
    with_team_home = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="weekly",
        team_home_advantage_enabled=True,
        team_home_advantage_alpha=0.8,
        team_home_advantage_k_R=100.0,
    )

    res0 = run_backtest(df, base, return_predictions=True)
    res1 = run_backtest(df, with_team_home, return_predictions=True)

    pred0 = res0["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)
    pred1 = res1["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    assert pred1["team_home_advantage_R"].tolist() == pytest.approx([0.0, 0.0])
    assert pred1["home_E"].tolist() == pytest.approx(pred0["home_E"].tolist())

    team_home_df = res1["team_home_advantages"].sort_values(["team_id"], kind="mergesort").reset_index(drop=True)
    team1 = team_home_df.loc[team_home_df["team_id"] == 1].iloc[0]
    assert int(team1["home_matches"]) == 2
    assert float(team1["team_home_advantage_R"]) > 0.0
