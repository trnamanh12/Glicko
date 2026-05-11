import importlib.util
from pathlib import Path

import pandas as pd
import pytest


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "add_goal_shot_conversion_features.py"
)
SPEC = importlib.util.spec_from_file_location(
    "add_goal_shot_conversion_features", SCRIPT_PATH
)
feature_module = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(feature_module)


def _sample_matches() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": "2020-01-03",
                "match_api_id": 3,
                "home_team_api_id": 1,
                "away_team_api_id": 4,
                "home_team_goal": 2,
                "away_team_goal": 0,
                "HS": 10,
                "AS": 8,
            },
            {
                "date": "2020-01-01",
                "match_api_id": 1,
                "home_team_api_id": 1,
                "away_team_api_id": 2,
                "home_team_goal": 2,
                "away_team_goal": 0,
                "HS": 10,
                "AS": 5,
            },
            {
                "date": "2020-01-02",
                "match_api_id": 2,
                "home_team_api_id": 3,
                "away_team_api_id": 1,
                "home_team_goal": 0,
                "away_team_goal": 1,
                "HS": 20,
                "AS": 10,
            },
            {
                "date": "2020-01-04",
                "match_api_id": 4,
                "home_team_api_id": 5,
                "away_team_api_id": 1,
                "home_team_goal": 0,
                "away_team_goal": 1,
                "HS": 6,
                "AS": 15,
            },
            {
                "date": "2020-01-05",
                "match_api_id": 5,
                "home_team_api_id": 1,
                "away_team_api_id": 6,
                "home_team_goal": 0,
                "away_team_goal": 0,
                "HS": 12,
                "AS": 9,
            },
        ]
    )


def test_rolling_conversion_uses_team_history_across_venues_and_restores_order():
    df = _sample_matches()

    result = feature_module.add_goal_shot_conversion_features(
        df,
        windows=(2, 3),
        initial_prior=0.10,
    )

    assert result["match_api_id"].tolist() == df["match_api_id"].tolist()

    by_match = result.set_index("match_api_id")
    assert by_match.loc[1, "home_goals_per_shot_rolling_avg_2"] == 0.10
    assert by_match.loc[2, "away_goals_per_shot_rolling_avg_2"] == pytest.approx(
        2 / 10
    )
    assert by_match.loc[3, "home_goals_per_shot_rolling_avg_2"] == pytest.approx(
        (2 + 1) / (10 + 10)
    )


def test_rolling_conversion_uses_ratio_of_sums_not_mean_of_ratios():
    df = _sample_matches()

    result = feature_module.add_goal_shot_conversion_features(
        df,
        windows=(2, 3),
        initial_prior=0.10,
    )

    row = result.set_index("match_api_id").loc[5]
    assert row["home_goals_per_shot_rolling_avg_2"] == pytest.approx(
        round((2 + 1) / (10 + 15), 4)
    )
    assert row["home_goals_per_shot_rolling_avg_3"] == pytest.approx(
        round((1 + 2 + 1) / (10 + 10 + 15), 4)
    )


def test_first_appearance_uses_side_specific_prior_from_earlier_dates():
    df = _sample_matches()

    result = feature_module.add_goal_shot_conversion_features(
        df,
        windows=(2,),
        initial_prior=0.10,
    )

    by_match = result.set_index("match_api_id")
    assert by_match.loc[2, "home_goals_per_shot_rolling_avg_2"] == pytest.approx(
        round(2 / 10, 4)
    )
    assert by_match.loc[3, "away_goals_per_shot_rolling_avg_2"] == pytest.approx(
        round((0 + 1) / (5 + 10), 4)
    )


def test_rolling_conversion_is_rounded_to_four_decimals():
    df = pd.DataFrame(
        [
            {
                "date": "2020-01-01",
                "match_api_id": 1,
                "home_team_api_id": 7,
                "away_team_api_id": 8,
                "home_team_goal": 1,
                "away_team_goal": 0,
                "HS": 7,
                "AS": 9,
            },
            {
                "date": "2020-01-02",
                "match_api_id": 2,
                "home_team_api_id": 9,
                "away_team_api_id": 10,
                "home_team_goal": 0,
                "away_team_goal": 0,
                "HS": 11,
                "AS": 11,
            },
            {
                "date": "2020-01-03",
                "match_api_id": 3,
                "home_team_api_id": 11,
                "away_team_api_id": 7,
                "home_team_goal": 0,
                "away_team_goal": 0,
                "HS": 8,
                "AS": 8,
            },
        ]
    )

    result = feature_module.add_goal_shot_conversion_features(
        df,
        windows=(1,),
        initial_prior=0.10,
    )

    rounded = result.set_index("match_api_id").loc[3, "away_goals_per_shot_rolling_avg_1"]
    assert rounded == pytest.approx(round(1 / 7, 4))
