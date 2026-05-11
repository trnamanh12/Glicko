from pathlib import Path

import pandas as pd
import pytest

from glicko.config import GlickoConfig
from glicko.eval.ablation import run_ablation
from glicko.eval.backtest import run_backtest
from glicko.eval.metrics import brier_score_expected, multiclass_log_loss_1x2, ranked_probability_score
from glicko.extensions.mov import mov_S_tilde


def _tiny_matches_df() -> pd.DataFrame:
    # Two matches, two teams, chronological order.
    # Match 1: team 1 beats team 2
    # Match 2: team 2 draws team 1
    return pd.DataFrame(
        {
            "match_id": [1, 2],
            "date": ["2020-01-01", "2020-01-08"],
            "season": ["2019/2020", "2019/2020"],
            "stage": [1, 2],
            "home_team_id": [1, 2],
            "away_team_id": [2, 1],
            "home_goals": [1, 0],
            "away_goals": [0, 0],
            "S_home": [1.0, 0.5],
        }
    )


def _draw_model_matches_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [1, 2, 3, 4],
            "date": ["2020-01-01", "2020-01-08", "2020-01-15", "2020-01-22"],
            "season": ["2019/2020"] * 4,
            "stage": [1, 2, 3, 4],
            "home_team_id": [1, 2, 1, 2],
            "away_team_id": [2, 1, 2, 1],
            "home_goals": [1, 0, 0, 2],
            "away_goals": [0, 0, 1, 1],
            "S_home": [1.0, 0.5, 0.0, 1.0],
        }
    )


def _weekly_form_matches_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [1, 2],
            "date": ["2020-01-06", "2020-01-08"],
            "season": ["2019/2020", "2019/2020"],
            "stage": [1, 2],
            "home_team_id": [1, 2],
            "away_team_id": [2, 1],
            "home_goals": [1, 0],
            "away_goals": [0, 0],
            "S_home": [1.0, 0.5],
        }
    )


def _weekly_unbeaten_matches_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [1, 2],
            "date": ["2020-01-06", "2020-01-08"],
            "season": ["2019/2020", "2019/2020"],
            "stage": [1, 2],
            "home_team_id": [1, 2],
            "away_team_id": [2, 1],
            "home_goals": [1, 0],
            "away_goals": [0, 0],
            "S_home": [1.0, 0.5],
        }
    )


def _unbeaten_cap_matches_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [1, 2, 3, 4],
            "date": ["2020-01-01", "2020-01-08", "2020-01-15", "2020-01-22"],
            "season": ["2019/2020"] * 4,
            "stage": [1, 2, 3, 4],
            "home_team_id": [1, 1, 1, 1],
            "away_team_id": [2, 2, 2, 2],
            "home_goals": [1, 1, 1, 1],
            "away_goals": [0, 0, 0, 0],
            "S_home": [1.0, 1.0, 1.0, 1.0],
        }
    )


def _unbeaten_draw_carry_matches_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [1, 2, 3],
            "date": ["2020-01-01", "2020-01-08", "2020-01-15"],
            "season": ["2019/2020"] * 3,
            "stage": [1, 2, 3],
            "home_team_id": [1, 2, 1],
            "away_team_id": [2, 1, 2],
            "home_goals": [1, 0, 0],
            "away_goals": [0, 0, 0],
            "S_home": [1.0, 0.5, 0.5],
        }
    )


def _market_matches_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [1, 2],
            "date": ["2020-01-01", "2020-01-08"],
            "season": ["2019/2020", "2019/2020"],
            "stage": [1, 2],
            "home_team_id": [1, 2],
            "away_team_id": [2, 1],
            "home_goals": [1, 0],
            "away_goals": [0, 1],
            "S_home": [1.0, 0.0],
            "B365H": [2.0, 4.0],
            "B365D": [4.0, 4.0],
            "B365A": [4.0, 2.0],
        }
    )


def _stacking_matches_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [1, 2, 3],
            "date": ["2020-01-01", "2020-01-08", "2020-01-15"],
            "season": ["2019/2020"] * 3,
            "stage": [1, 2, 3],
            "home_team_id": [1, 2, 1],
            "away_team_id": [2, 1, 2],
            "home_goals": [1, 0, 2],
            "away_goals": [0, 0, 1],
            "S_home": [1.0, 0.5, 1.0],
        }
    )


def _mov_dominance_matches_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [1],
            "date": ["2020-01-01"],
            "season": ["2019/2020"],
            "stage": [1],
            "home_team_id": [1],
            "away_team_id": [2],
            "home_goals": [3],
            "away_goals": [0],
            "S_home": [1.0],
            "possession_home": [65.0],
            "possession_away": [35.0],
        }
    )


def _hybrid_matches_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [1, 2],
            "date": ["2020-01-01", "2020-01-08"],
            "season": ["2019/2020", "2019/2020"],
            "stage": [1, 2],
            "home_team_id": [10, 20],
            "away_team_id": [20, 10],
            "home_goals": [2, 1],
            "away_goals": [0, 1],
            "S_home": [1.0, 0.5],
            "home_player_1": [101, 201],
            "home_player_2": [102, 202],
            "away_player_1": [201, 101],
            "away_player_2": [202, 102],
        }
    )


def test_run_backtest_returns_expected_keys_and_lengths_glicko2():
    cfg = GlickoConfig(rating_system="glicko2", rating_mode="team", period_mode="per_match")
    res = run_backtest(_tiny_matches_df(), cfg, return_predictions=True)
    assert set(["brier", "brier_scalar", "n_predictions", "config", "calibration_expected_score"]).issubset(res.keys())
    assert res["n_predictions"] == 2
    pred = res["predictions"]
    assert len(pred) == 2
    assert set(["match_id", "home_E", "S_home", "period_index", "brier_loss", "brier_loss_scalar"]).issubset(pred.columns)


def test_stacking_extension_is_period_frozen_and_reports_raw_metrics():
    cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        stacking_enabled=True,
        stacking_min_matches=1,
        stacking_model="ridge",
    )

    res = run_backtest(_stacking_matches_df(), cfg, return_predictions=True)
    pred = res["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    assert set(["home_E_base_scalar", "home_E_scalar", "stacking_n_fit", "brier_loss_raw_scalar"]).issubset(pred.columns)
    assert pd.isna(pred.loc[0, "stacking_n_fit"])
    assert float(pred.loc[1, "stacking_n_fit"]) == pytest.approx(1.0)
    assert float(pred.loc[2, "stacking_n_fit"]) == pytest.approx(2.0)
    assert float(pred.loc[0, "home_E_scalar"]) == pytest.approx(float(pred.loc[0, "home_E_base_scalar"]))
    assert res["brier_raw_scalar"] == pytest.approx(
        brier_score_expected(pred["S_home"].to_numpy(), pred["home_E_base_scalar"].to_numpy())
    )
    assert res["brier_scalar"] == pytest.approx(
        brier_score_expected(pred["S_home"].to_numpy(), pred["home_E_scalar"].to_numpy())
    )
    assert res["brier"] == pytest.approx(brier_score_expected(pred["S_home"].to_numpy(), pred["home_E"].to_numpy()))


def test_stacking_extension_can_feed_the_draw_model():
    cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        stacking_enabled=True,
        stacking_min_matches=1,
        stacking_model="ridge",
        draw_model="ordered_logit",
        ordered_logit_min_matches=3,
    )

    res = run_backtest(_draw_model_matches_df(), cfg, return_predictions=True)
    pred = res["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    assert set(["home_E_base_scalar", "home_E_scalar", "home_win_prob", "draw_prob", "away_win_prob"]).issubset(pred.columns)
    assert float(pred.loc[0, "home_E_scalar"]) == pytest.approx(float(pred.loc[0, "home_E_base_scalar"]))
    last = pred.iloc[-1]
    assert float(last["home_E"]) == pytest.approx(float(last["home_win_prob"]) + 0.5 * float(last["draw_prob"]))


def test_form_extension_affects_later_match_only():
    base = GlickoConfig(rating_system="glicko2", rating_mode="team", period_mode="per_match")
    with_form = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        form_enabled=True,
        form_rho=0.85,
        form_beta_R=50.0,
        form_residual_clip=5.0,
    )

    res0 = run_backtest(_tiny_matches_df(), base, return_predictions=True)
    res1 = run_backtest(_tiny_matches_df(), with_form, return_predictions=True)
    p0 = res0["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)
    p1 = res1["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    assert float(p1.loc[0, "match_id"]) == 1
    assert abs(float(p1.loc[0, "home_E"]) - float(p0.loc[0, "home_E"])) < 1e-12

    assert float(p1.loc[1, "match_id"]) == 2
    assert set(["home_E_base", "form_home", "form_away", "form_delta_R"]).issubset(p1.columns)
    assert float(p1.loc[1, "home_E"]) < float(p1.loc[1, "home_E_base"])
    assert float(p1.loc[1, "home_E"]) < float(p0.loc[1, "home_E"])


def test_form_extension_is_frozen_within_weekly_period():
    base = GlickoConfig(rating_system="glicko2", rating_mode="team", period_mode="weekly")
    with_form = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="weekly",
        form_enabled=True,
        form_rho=0.85,
        form_beta_R=50.0,
        form_residual_clip=5.0,
    )

    res0 = run_backtest(_weekly_form_matches_df(), base, return_predictions=True)
    res1 = run_backtest(_weekly_form_matches_df(), with_form, return_predictions=True)
    p0 = res0["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)
    p1 = res1["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    assert set(["home_E_base", "form_home", "form_away", "form_delta_R"]).issubset(p1.columns)
    assert p1["form_home"].tolist() == pytest.approx([0.0, 0.0])
    assert p1["form_away"].tolist() == pytest.approx([0.0, 0.0])
    assert p1["form_delta_R"].tolist() == pytest.approx([0.0, 0.0])
    assert p1["home_E"].tolist() == pytest.approx(p1["home_E_base"].tolist())
    assert p1["home_E"].tolist() == pytest.approx(p0["home_E"].tolist())


def test_unbeaten_extension_affects_later_match_only():
    base = GlickoConfig(rating_system="glicko2", rating_mode="team", period_mode="per_match")
    with_unbeaten = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        unbeaten_enabled=True,
        unbeaten_beta_R=50.0,
        unbeaten_cap_matches=5,
    )

    res0 = run_backtest(_tiny_matches_df(), base, return_predictions=True)
    res1 = run_backtest(_tiny_matches_df(), with_unbeaten, return_predictions=True)
    p0 = res0["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)
    p1 = res1["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    assert "unbeaten_home" not in p0.columns
    assert set(["unbeaten_home", "unbeaten_away", "unbeaten_delta_R"]).issubset(p1.columns)
    assert p1["unbeaten_home"].tolist()[0] == 0
    assert p1["unbeaten_away"].tolist()[0] == 0
    assert float(p1.loc[0, "home_E"]) == pytest.approx(float(p0.loc[0, "home_E"]))

    assert float(p1.loc[1, "unbeaten_home"]) == pytest.approx(0.0)
    assert float(p1.loc[1, "unbeaten_away"]) == pytest.approx(1.0)
    assert float(p1.loc[1, "unbeaten_delta_R"]) == pytest.approx(-50.0)
    assert float(p1.loc[1, "home_E"]) < float(p0.loc[1, "home_E"])


def test_unbeaten_extension_is_frozen_within_weekly_period():
    base = GlickoConfig(rating_system="glicko2", rating_mode="team", period_mode="weekly")
    with_unbeaten = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="weekly",
        unbeaten_enabled=True,
        unbeaten_beta_R=50.0,
        unbeaten_cap_matches=5,
    )

    res0 = run_backtest(_weekly_unbeaten_matches_df(), base, return_predictions=True)
    res1 = run_backtest(_weekly_unbeaten_matches_df(), with_unbeaten, return_predictions=True)
    p0 = res0["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)
    p1 = res1["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    assert p1["unbeaten_home"].tolist() == [0, 0]
    assert p1["unbeaten_away"].tolist() == [0, 0]
    assert p1["unbeaten_delta_R"].tolist() == pytest.approx([0.0, 0.0])
    assert p1["home_E"].tolist() == pytest.approx(p0["home_E"].tolist())


def test_unbeaten_extension_caps_exposed_streak_length():
    cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        unbeaten_enabled=True,
        unbeaten_beta_R=10.0,
        unbeaten_cap_matches=2,
    )

    pred = run_backtest(_unbeaten_cap_matches_df(), cfg, return_predictions=True)["predictions"]
    pred = pred.sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    assert pred["unbeaten_home"].tolist() == [0, 1, 2, 2]
    assert pred["unbeaten_away"].tolist() == [0, 0, 0, 0]
    assert pred["unbeaten_delta_R"].tolist() == pytest.approx([0.0, 10.0, 20.0, 20.0])


def test_unbeaten_draw_result_carries_streak_for_both_teams():
    cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        unbeaten_enabled=True,
        unbeaten_beta_R=10.0,
        unbeaten_cap_matches=5,
    )

    pred = run_backtest(_unbeaten_draw_carry_matches_df(), cfg, return_predictions=True)["predictions"]
    pred = pred.sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    assert pred.loc[2, "unbeaten_home"] == 2
    assert pred.loc[2, "unbeaten_away"] == 1
    assert float(pred.loc[2, "unbeaten_delta_R"]) == pytest.approx(10.0)


def test_form_and_unbeaten_extensions_are_additive_and_keep_home_E_base():
    base = GlickoConfig(rating_system="glicko2", rating_mode="team", period_mode="per_match")
    with_form = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        form_enabled=True,
        form_rho=0.85,
        form_beta_R=50.0,
        form_residual_clip=5.0,
    )
    with_unbeaten = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        unbeaten_enabled=True,
        unbeaten_beta_R=25.0,
        unbeaten_cap_matches=5,
    )
    with_both = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        form_enabled=True,
        form_rho=0.85,
        form_beta_R=50.0,
        form_residual_clip=5.0,
        unbeaten_enabled=True,
        unbeaten_beta_R=25.0,
        unbeaten_cap_matches=5,
    )

    p0 = run_backtest(_tiny_matches_df(), base, return_predictions=True)["predictions"]
    p_form = run_backtest(_tiny_matches_df(), with_form, return_predictions=True)["predictions"]
    p_unbeaten = run_backtest(_tiny_matches_df(), with_unbeaten, return_predictions=True)["predictions"]
    p_both = run_backtest(_tiny_matches_df(), with_both, return_predictions=True)["predictions"]

    p0 = p0.sort_values(["match_id"], kind="mergesort").reset_index(drop=True)
    p_form = p_form.sort_values(["match_id"], kind="mergesort").reset_index(drop=True)
    p_unbeaten = p_unbeaten.sort_values(["match_id"], kind="mergesort").reset_index(drop=True)
    p_both = p_both.sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    assert set(["home_E_base", "form_delta_R", "unbeaten_delta_R"]).issubset(p_both.columns)
    assert float(p_both.loc[1, "home_E_base"]) == pytest.approx(float(p0.loc[1, "home_E"]))
    assert float(p_both.loc[1, "form_delta_R"]) < 0.0
    assert float(p_both.loc[1, "unbeaten_delta_R"]) < 0.0
    assert float(p_both.loc[1, "home_E"]) < float(p_form.loc[1, "home_E"])
    assert float(p_both.loc[1, "home_E"]) < float(p_unbeaten.loc[1, "home_E"])


def test_run_ablation_returns_table_with_baseline_and_delta():
    base = GlickoConfig(rating_system="glicko2", rating_mode="team", period_mode="per_match")
    variants = {
        "ha_60": GlickoConfig(
            rating_system="glicko2",
            rating_mode="team",
            period_mode="per_match",
            home_advantage_R=60.0,
        ),
    }
    tab = run_ablation(_tiny_matches_df(), base, variants, include_baseline=True)
    assert "baseline" in set(tab["name"])
    assert "ha_60" in set(tab["name"])
    assert set(["brier", "delta_vs_baseline", "n_predictions", "brier_scalar"]).issubset(tab.columns)
    baseline_row = tab.loc[tab["name"] == "baseline"].iloc[0]
    assert float(baseline_row["delta_vs_baseline"]) == 0.0


def test_run_ablation_surfaces_raw_and_stacked_scalar_metrics():
    base = GlickoConfig(rating_system="glicko2", rating_mode="team", period_mode="per_match")
    variants = {
        "stacking": GlickoConfig(
            rating_system="glicko2",
            rating_mode="team",
            period_mode="per_match",
            stacking_enabled=True,
            stacking_min_matches=1,
            stacking_model="ridge",
        ),
    }
    tab = run_ablation(_stacking_matches_df(), base, variants, include_baseline=True)

    assert set(["brier_raw_scalar", "delta_raw_scalar_vs_baseline", "delta_stacked_vs_raw_scalar"]).issubset(tab.columns)
    variant_row = tab.loc[tab["name"] == "stacking"].iloc[0]
    assert int(variant_row["n_predictions"]) == 3


def test_ordered_logit_draw_model_exports_probabilities_and_metrics():
    cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        draw_model="ordered_logit",
        ordered_logit_min_matches=3,
    )
    res = run_backtest(_draw_model_matches_df(), cfg, return_predictions=True)
    pred = res["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    assert set(["home_E_scalar", "home_win_prob", "draw_prob", "away_win_prob", "log_loss_1x2", "rps_loss"]).issubset(pred.columns)
    assert int(res["n_1x2_predictions"]) == 1
    last = pred.iloc[-1]
    assert float(last["home_win_prob"]) + float(last["draw_prob"]) + float(last["away_win_prob"]) == pytest.approx(1.0)
    assert float(last["home_E"]) == pytest.approx(float(last["home_win_prob"]) + 0.5 * float(last["draw_prob"]))
    assert res["brier"] == pytest.approx(brier_score_expected(pred["S_home"].to_numpy(), pred["home_E"].to_numpy()))
    assert res["brier_scalar"] == pytest.approx(brier_score_expected(pred["S_home"].to_numpy(), pred["home_E_scalar"].to_numpy()))
    assert "multiclass_log_loss" in res
    assert "rps" in res


def test_ordered_logit_draw_model_supports_student_t_scalar_link():
    cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        draw_model="ordered_logit",
        ordered_logit_min_matches=3,
        link_function="student_t",
        student_t_nu=7.0,
    )
    res = run_backtest(_draw_model_matches_df(), cfg, return_predictions=True)
    pred = res["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    assert int(res["n_1x2_predictions"]) == 1
    last = pred.iloc[-1]
    assert float(last["home_win_prob"]) + float(last["draw_prob"]) + float(last["away_win_prob"]) == pytest.approx(1.0)
    assert float(last["home_E"]) == pytest.approx(float(last["home_win_prob"]) + 0.5 * float(last["draw_prob"]))
    assert "multiclass_log_loss" in res
    assert "rps" in res


def test_davidson_draw_model_exports_probabilities_and_metrics():
    cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        draw_model="davidson",
        ordered_logit_min_matches=3,
    )
    res = run_backtest(_draw_model_matches_df(), cfg, return_predictions=True)
    pred = res["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    assert set(["home_E_scalar", "home_win_prob", "draw_prob", "away_win_prob", "davidson_n_fit", "log_loss_1x2", "rps_loss"]).issubset(pred.columns)
    assert int(res["n_1x2_predictions"]) == 1
    last = pred.iloc[-1]
    assert float(last["home_win_prob"]) + float(last["draw_prob"]) + float(last["away_win_prob"]) == pytest.approx(1.0)
    assert float(last["home_E"]) == pytest.approx(float(last["home_win_prob"]) + 0.5 * float(last["draw_prob"]))
    assert res["brier"] == pytest.approx(brier_score_expected(pred["S_home"].to_numpy(), pred["home_E"].to_numpy()))
    assert res["brier_scalar"] == pytest.approx(brier_score_expected(pred["S_home"].to_numpy(), pred["home_E_scalar"].to_numpy()))
    assert "multiclass_log_loss" in res
    assert "rps" in res


def test_davidson_draw_model_supports_student_t_scalar_link():
    cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        draw_model="davidson",
        ordered_logit_min_matches=3,
        link_function="student_t",
        student_t_nu=7.0,
    )
    res = run_backtest(_draw_model_matches_df(), cfg, return_predictions=True)
    pred = res["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    assert int(res["n_1x2_predictions"]) == 1
    last = pred.iloc[-1]
    assert float(last["home_win_prob"]) + float(last["draw_prob"]) + float(last["away_win_prob"]) == pytest.approx(1.0)
    assert float(last["home_E"]) == pytest.approx(float(last["home_win_prob"]) + 0.5 * float(last["draw_prob"]))
    assert "multiclass_log_loss" in res
    assert "rps" in res


def test_davidson_draw_model_falls_back_when_outcome_support_is_insufficient():
    cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        draw_model="davidson",
        ordered_logit_min_matches=1,
    )
    res = run_backtest(_tiny_matches_df(), cfg, return_predictions=True)
    pred = res["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    assert int(res["n_1x2_predictions"]) == 0
    assert pred["home_win_prob"].isna().all()
    assert pred["draw_prob"].isna().all()
    assert pred["away_win_prob"].isna().all()
    assert pred["home_E"].equals(pred["home_E_scalar"])


def test_davidson_draw_model_falls_back_when_fit_fails(monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("glicko.eval.backtest.fit_davidson", _boom)
    cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        draw_model="davidson",
        ordered_logit_min_matches=3,
    )
    res = run_backtest(_draw_model_matches_df(), cfg, return_predictions=True)
    pred = res["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    assert int(res["n_1x2_predictions"]) == 0
    last = pred.iloc[-1]
    assert pd.isna(last["home_win_prob"])
    assert pd.isna(last["draw_prob"])
    assert pd.isna(last["away_win_prob"])
    assert float(last["home_E"]) == pytest.approx(float(last["home_E_scalar"]))


def test_market_benchmark_metrics_match_manual_calculations():
    cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        market_benchmark_enabled=True,
        market_bookmakers=("B365",),
    )
    res = run_backtest(_market_matches_df(), cfg, return_predictions=True)
    pred = res["predictions"].sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    market_home_prob = pred["market_home_prob"].to_numpy()
    market_draw_prob = pred["market_draw_prob"].to_numpy()
    market_away_prob = pred["market_away_prob"].to_numpy()
    market_home_E = pred["market_home_E"].to_numpy()
    S_home = pred["S_home"].to_numpy()
    model_home_E = pred["home_E"].to_numpy()

    expected_market_brier = brier_score_expected(S_home, market_home_E)
    expected_market_log_loss = multiclass_log_loss_1x2(S_home, market_home_prob, market_draw_prob, market_away_prob)
    expected_market_rps = ranked_probability_score(S_home, market_home_prob, market_draw_prob, market_away_prob)
    expected_model_brier_on_market = brier_score_expected(S_home, model_home_E)

    assert res["market_n_predictions"] == 2
    assert res["market_n_1x2_predictions"] == 2
    assert res["market_brier"] == pytest.approx(expected_market_brier)
    assert res["market_multiclass_log_loss"] == pytest.approx(expected_market_log_loss)
    assert res["market_rps"] == pytest.approx(expected_market_rps)
    assert res["market_delta"] == pytest.approx(expected_model_brier_on_market - expected_market_brier)
    assert res["bss_vs_market"] == pytest.approx(1.0 - (expected_model_brier_on_market / expected_market_brier))


def test_prediction_rows_include_canonical_market_columns_and_legacy_aliases():
    cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        market_benchmark_enabled=True,
        market_bookmakers=("B365",),
    )
    pred = run_backtest(_market_matches_df(), cfg, return_predictions=True)["predictions"]

    assert set(
        [
            "market_home_prob",
            "market_draw_prob",
            "market_away_prob",
            "market_pH",
            "market_pD",
            "market_pA",
            "market_home_E",
            "market_brier_loss",
            "market_log_loss_1x2",
            "market_rps_loss",
        ]
    ).issubset(pred.columns)
    assert pred["market_home_prob"].tolist() == pytest.approx(pred["market_pH"].tolist())
    assert pred["market_draw_prob"].tolist() == pytest.approx(pred["market_pD"].tolist())
    assert pred["market_away_prob"].tolist() == pytest.approx(pred["market_pA"].tolist())


def test_prediction_rows_include_mov_and_dominance_diagnostics_when_enabled():
    cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        mov_enabled=True,
        dominance_weighting_enabled=True,
    )
    pred = run_backtest(_mov_dominance_matches_df(), cfg, return_predictions=True)["predictions"]

    assert set(["mov_S_home", "mov_S_away", "dominance_omega", "brier_loss", "brier_loss_scalar"]).issubset(pred.columns)
    assert float(pred.loc[0, "mov_S_home"]) != pytest.approx(float(pred.loc[0, "S_home"]))
    assert float(pred.loc[0, "dominance_omega"]) > 1.0


def test_surprise_adjusted_mov_exports_anchor_and_margin_scale():
    cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        mov_enabled=True,
        mov_model="surprise_adjusted",
    )
    pred = run_backtest(_mov_dominance_matches_df(), cfg, return_predictions=True)["predictions"]

    assert set(["mov_S_home", "mov_S_away", "mov_E_anchor", "mov_margin_scale"]).issubset(pred.columns)
    assert float(pred.loc[0, "mov_E_anchor"]) == pytest.approx(0.5)
    assert float(pred.loc[0, "mov_margin_scale"]) > 0.0
    assert float(pred.loc[0, "mov_S_home"]) == pytest.approx(mov_S_tilde(3, 0, cfg.mov_lambda))


def test_surprise_adjusted_mov_anchor_ignores_prediction_time_adjustments(tmp_path):
    csv = tmp_path / "team_attr.csv"
    csv.write_text(
        "id,team_api_id,date,buildUpPlaySpeed,defencePressure\n"
        "1,1,2019-01-01,80,60\n"
        "2,2,2019-01-01,40,30\n"
    )

    base_cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        mov_enabled=True,
        mov_model="surprise_adjusted",
    )
    feature_cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        mov_enabled=True,
        mov_model="surprise_adjusted",
        form_enabled=True,
        form_rho=0.85,
        form_beta_R=50.0,
        form_residual_clip=5.0,
        team_home_advantage_enabled=True,

        draw_model="ordered_logit",
        ordered_logit_min_matches=3,
    )

    pred_base = run_backtest(_draw_model_matches_df(), base_cfg, return_predictions=True)["predictions"]
    pred_feature = run_backtest(
        _draw_model_matches_df(),
        feature_cfg,
        return_predictions=True,
        team_attributes_csv=str(csv),
    )["predictions"]

    pred_base = pred_base.sort_values(["match_id"], kind="mergesort").reset_index(drop=True)
    pred_feature = pred_feature.sort_values(["match_id"], kind="mergesort").reset_index(drop=True)

    assert pred_feature["mov_E_anchor"].tolist() == pytest.approx(pred_base["mov_E_anchor"].tolist())
    assert float(pred_feature.loc[3, "home_E"]) != pytest.approx(float(pred_base.loc[3, "home_E"]))


def test_surprise_adjusted_mov_runs_in_hybrid_mode():
    cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="hybrid",
        period_mode="per_match",
        mov_enabled=True,
        mov_model="surprise_adjusted",
    )
    pred = run_backtest(_hybrid_matches_df(), cfg, return_predictions=True)["predictions"]

    assert len(pred) == 2
    assert set(["mov_S_home", "mov_S_away", "mov_E_anchor", "mov_margin_scale"]).issubset(pred.columns)


def test_historical_ratings_full_schema_includes_player_rows_in_hybrid_mode():
    cfg = GlickoConfig(rating_system="glicko2", rating_mode="hybrid", period_mode="per_match")
    res = run_backtest(_hybrid_matches_df(), cfg, include_historical_ratings=True)
    hist = res["historical_ratings"]

    assert list(hist.columns) == ["period_index", "date_end", "entity_type", "entity_id", "R", "RD", "sigma"]
    assert {"team", "player"}.issubset(set(hist["entity_type"]))
    assert hist["period_index"].nunique() == 2


def test_artifacts_include_calibration_history_and_team_home_outputs(tmp_path):
    cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        market_benchmark_enabled=True,
        market_bookmakers=("B365",),
        team_home_advantage_enabled=True,
    )
    res = run_backtest(
        _market_matches_df(),
        cfg,
        output_dir=tmp_path,
        return_predictions=True,
        include_historical_ratings=True,
    )

    artifacts = res["artifacts"]
    expected_keys = {
        "predictions_csv",
        "current_ratings_csv",
        "team_home_advantages_csv",
        "calibration_expected_score_csv",
        "calibration_home_win_csv",
        "calibration_draw_csv",
        "calibration_away_win_csv",
        "market_calibration_expected_score_csv",
    }
    assert expected_keys.issubset(artifacts.keys())
    for key in expected_keys:
        assert Path(artifacts[key]).exists()

    history_key = "ratings_history_parquet" if "ratings_history_parquet" in artifacts else "ratings_history_csv"
    assert history_key in artifacts
    assert Path(artifacts[history_key]).exists()
    assert "market_calibration_expected_score" in res


def test_run_ablation_surfaces_1x2_metrics_for_student_t_variants():
    base = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        draw_model="ordered_logit",
        ordered_logit_min_matches=3,
    )
    variants = {
        "student_t_nu_7": GlickoConfig(
            rating_system="glicko2",
            rating_mode="team",
            period_mode="per_match",
            draw_model="ordered_logit",
            ordered_logit_min_matches=3,
            link_function="student_t",
            student_t_nu=7.0,
        ),
    }
    tab = run_ablation(_draw_model_matches_df(), base, variants, include_baseline=True)

    assert "student_t_nu_7" in set(tab["name"])
    assert set(["n_1x2_predictions", "multiclass_log_loss", "rps", "brier_scalar"]).issubset(tab.columns)
    variant_row = tab.loc[tab["name"] == "student_t_nu_7"].iloc[0]
    assert int(variant_row["n_1x2_predictions"]) == 1


def _stacking_rich_matches_df() -> pd.DataFrame:
    rows = []
    for i in range(1, 8):
        row = {
            "match_id": i,
            "date": f"2020-0{(i % 9) + 1}-01",
            "season": "2019/2020",
            "stage": i,
            "home_team_id": 1,
            "away_team_id": 2,
            "home_goals": i % 3,
            "away_goals": (i + 1) % 3,
            "S_home": [1.0, 0.5, 0.0][i % 3],
            "possession_home": 55.0,
            "possession_away": 45.0,
            "HST": 5,
            "AST": 3,
        }
        for j in range(1, 12):
            row[f"home_player_Y{j}"] = [1, 3, 3, 3, 3, 6, 6, 6, 8, 8, 10][j - 1]
            row[f"away_player_Y{j}"] = [1, 3, 3, 3, 3, 6, 6, 6, 8, 8, 10][j - 1]
        rows.append(row)
    return pd.DataFrame(rows)


def test_stacking_with_rolling_dominance_and_formation_runs_end_to_end():
    cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        stacking_enabled=True,
        stacking_min_matches=3,
        stacking_model="ridge",
        stacking_formation_enabled=True,
        stacking_rolling_dominance_enabled=True,
    )
    res = run_backtest(_stacking_rich_matches_df(), cfg, return_predictions=True)
    assert res["n_predictions"] == 7
    preds = res["predictions"].sort_values("match_id").reset_index(drop=True)
    assert float(preds.loc[3, "stacking_n_fit"]) >= 3.0
