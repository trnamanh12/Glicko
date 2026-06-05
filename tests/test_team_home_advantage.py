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
        team_ha_update_version="v1_naive",  # v1_naive: implied_H = current + (S-E)*k_R
    )

    res0 = run_backtest(df, base, return_predictions=True)
    res1 = run_backtest(df, with_team_home, return_predictions=True)

    pred0 = res0["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)
    pred1 = res1["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    assert "team_home_advantage_R" not in pred0.columns
    assert "team_home_advantage_R" in pred1.columns

    # Match 1: tracker at baseline (0.0 = home_advantage_R default)
    assert float(pred1.loc[0, "team_home_advantage_R"]) == pytest.approx(0.0)
    # Match 2: after 1 home win where E≈0.5 (equal ratings, HA=0)
    # v1_naive: implied_H = 0 + (1-0.5)*100 = 50; updated = 0.2*0 + 0.8*50 = 40
    assert float(pred1.loc[1, "team_home_advantage_R"]) == pytest.approx(40.0, abs=1e-10)
    assert float(pred1.loc[1, "home_E"]) > float(pred0.loc[1, "home_E"])

    # Final tracker state after match 2 update (v1_naive formula):
    # implied_H = 40 + (1 - E_match2) * 100; updated = 0.2*40 + 0.8*implied_H
    team_home_df = res1["team_home_advantages"].sort_values(["team_id"], kind="mergesort").reset_index(drop=True)
    team1 = team_home_df.loc[team_home_df["team_id"] == 1].iloc[0]
    # E_for_tracker = home_E_base (home_E since no stacking/draw model here)
    home_E_match2 = float(pred1.loc[1, "home_E"])
    implied_H_match2 = 40.0 + (1.0 - home_E_match2) * 100.0
    expected_final = (1.0 - 0.8) * 40.0 + 0.8 * implied_H_match2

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


def test_team_home_advantage_v2_bayesian_anchors_to_baseline():
    """v2_bayesian always anchors the match-specific H to baseline_R.

    For match 1 with S=1.0, E≈0.5 (equal teams, HA=0):
      match_specific_H = baseline_R + (1.0 - 0.5) * k_R = 0 + 50 = 50
      updated = (1-alpha)*0 + alpha*50 = 0.2*50 = 10

    In v1_naive with the same inputs:
      implied_H = 0 + (1-0.5)*100 = 50
      updated = 0.2*0 + 0.8*50 = 40

    So v2_bayesian produces a smaller first update relative to v1_naive
    when alpha is large, because it always snaps back toward baseline_R.
    """
    df = _repeat_home_matches_df()
    cfg_naive = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        team_home_advantage_enabled=True,
        team_home_advantage_alpha=0.8,
        team_home_advantage_k_R=100.0,
        team_ha_update_version="v1_naive",
    )
    cfg_bayes = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        team_home_advantage_enabled=True,
        team_home_advantage_alpha=0.8,
        team_home_advantage_k_R=100.0,
        team_ha_update_version="v2_bayesian",
    )

    res_naive = run_backtest(df, cfg_naive, return_predictions=True)
    res_bayes = run_backtest(df, cfg_bayes, return_predictions=True)

    pred_naive = res_naive["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)
    pred_bayes = res_bayes["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    # Match 1: both start at baseline=0, so update is the same for v1 and v2 when current=0.
    assert float(pred_naive.loc[0, "team_home_advantage_R"]) == pytest.approx(0.0)
    assert float(pred_bayes.loc[0, "team_home_advantage_R"]) == pytest.approx(0.0)

    # After match 1, v2_bayesian anchors to baseline_R, so the post-update H is smaller
    # when the current value has drifted above baseline_R in a second match.
    # Both produce 40.0 after match 1 (symmetric case with current=0).
    assert float(pred_naive.loc[1, "team_home_advantage_R"]) == pytest.approx(40.0, abs=1e-10)
    assert float(pred_bayes.loc[1, "team_home_advantage_R"]) == pytest.approx(40.0, abs=1e-10)

    # After two consecutive home wins, v2_bayesian should produce a smaller final
    # state than v1_naive because it anchors the second update to baseline_R (=0),
    # while v1_naive continues from the current drift.
    team_naive = res_naive["team_home_advantages"]
    team_bayes = res_bayes["team_home_advantages"]
    h_naive = float(team_naive.loc[team_naive["team_id"] == 1, "team_home_advantage_R"].iloc[0])
    h_bayes = float(team_bayes.loc[team_bayes["team_id"] == 1, "team_home_advantage_R"].iloc[0])
    assert h_bayes < h_naive  # v2 reverts toward baseline faster than v1
