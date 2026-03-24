from pathlib import Path

import pandas as pd
import pytest

from glicko.config import GlickoConfig
from glicko.eval.ablation import run_ablation
from glicko.eval.backtest import run_backtest
from glicko.eval.metrics import brier_score_expected, multiclass_log_loss_1x2, ranked_probability_score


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
