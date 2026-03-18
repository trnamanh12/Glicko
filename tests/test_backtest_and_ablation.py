import pandas as pd
import pytest

from glicko.config import GlickoConfig
from glicko.eval.ablation import run_ablation
from glicko.eval.backtest import run_backtest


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


def test_run_backtest_returns_expected_keys_and_lengths_glicko2():
	cfg = GlickoConfig(rating_system="glicko2", rating_mode="team", period_mode="per_match")
	res = run_backtest(_tiny_matches_df(), cfg, return_predictions=True)
	assert set(["brier", "n_predictions", "config"]).issubset(res.keys())
	assert res["n_predictions"] == 2
	pred = res["predictions"]
	assert len(pred) == 2
	assert set(["match_id", "home_E", "S_home", "period_index"]).issubset(pred.columns)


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

	# Match 1: form is initially zero, so prediction should match baseline.
	assert float(p1.loc[0, "match_id"]) == 1
	assert abs(float(p1.loc[0, "home_E"]) - float(p0.loc[0, "home_E"])) < 1e-12

	# Match 2: after match 1, team 1 should have positive form and team 2 negative,
	# reducing home expectation for team 2 vs baseline.
	assert float(p1.loc[1, "match_id"]) == 2
	assert set(["home_E_base", "form_home", "form_away", "form_delta_R"]).issubset(p1.columns)
	assert float(p1.loc[1, "home_E"]) < float(p1.loc[1, "home_E_base"])
	assert float(p1.loc[1, "home_E"]) < float(p0.loc[1, "home_E"])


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
	assert set(["brier", "delta_vs_baseline", "n_predictions"]).issubset(tab.columns)
	# baseline row delta should be 0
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

	assert set(["home_E_scalar", "home_win_prob", "draw_prob", "away_win_prob"]).issubset(pred.columns)
	assert int(res["n_1x2_predictions"]) == 1
	last = pred.iloc[-1]
	assert float(last["home_win_prob"]) + float(last["draw_prob"]) + float(last["away_win_prob"]) == pytest.approx(1.0)
	assert float(last["home_E"]) == pytest.approx(float(last["home_win_prob"]) + 0.5 * float(last["draw_prob"]))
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
	assert set(["n_1x2_predictions", "multiclass_log_loss", "rps"]).issubset(tab.columns)
	variant_row = tab.loc[tab["name"] == "student_t_nu_7"].iloc[0]
	assert int(variant_row["n_1x2_predictions"]) == 1
