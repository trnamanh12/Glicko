import pytest

from glicko.config import GlickoConfig


def test_glicko1_requires_c():
    with pytest.raises(ValueError, match="requires c"):
        GlickoConfig(rating_system="glicko1")


def test_position_weights_requires_player_or_hybrid():
    with pytest.raises(ValueError, match="position_weights_enabled requires"):
        GlickoConfig(rating_mode="team", position_weights_enabled=True)


def test_team_home_advantage_alpha_must_be_between_zero_and_one():
    with pytest.raises(ValueError, match="team_home_advantage_alpha"):
        GlickoConfig(team_home_advantage_alpha=0.0)


def test_team_home_advantage_k_R_must_be_positive():
    with pytest.raises(ValueError, match="team_home_advantage_k_R"):
        GlickoConfig(team_home_advantage_k_R=0.0)


def test_ordered_logit_rolling_requires_window_periods():
    with pytest.raises(ValueError, match="ordered_logit_window_periods"):
        GlickoConfig(draw_model="ordered_logit", ordered_logit_refit_mode="rolling")


def test_stacking_rolling_requires_window_periods():
    with pytest.raises(ValueError, match="stacking_window_periods"):
        GlickoConfig(stacking_enabled=True, stacking_refit_mode="rolling")


def test_stacking_model_must_be_known_value():
    with pytest.raises(ValueError, match="stacking_model must be one of"):
        GlickoConfig(stacking_model="unknown")  # type: ignore[arg-type]


def test_stacking_l1_ratio_must_be_in_unit_interval():
    with pytest.raises(ValueError, match="stacking_l1_ratio"):
        GlickoConfig(stacking_l1_ratio=1.5)


def test_stacking_max_iter_must_be_positive():
    with pytest.raises(ValueError, match="stacking_max_iter"):
        GlickoConfig(stacking_max_iter=0)


def test_draw_model_must_be_known_value():
    with pytest.raises(ValueError, match="draw_model must be one of"):
        GlickoConfig(draw_model="unknown")  # type: ignore[arg-type]


def test_link_function_must_be_known_value():
    with pytest.raises(ValueError, match="link_function must be one of"):
        GlickoConfig(link_function="unknown")  # type: ignore[arg-type]


def test_student_t_requires_nu_greater_than_two():
    with pytest.raises(ValueError, match="student_t_nu must be > 2.0"):
        GlickoConfig(link_function="student_t", student_t_nu=2.0)


def test_student_t_link_requires_glicko2():
    with pytest.raises(ValueError, match="supported only with rating_system='glicko2'"):
        GlickoConfig(rating_system="glicko1", c=10.0, link_function="student_t")


def test_inactivity_mode_must_be_known_value():
    with pytest.raises(ValueError, match="inactivity_mode"):
        GlickoConfig(inactivity_mode="unknown")  # type: ignore[arg-type]


def test_inactivity_unit_days_must_be_positive():
    with pytest.raises(ValueError, match="inactivity_unit_days"):
        GlickoConfig(inactivity_unit_days=0.0)


def test_mov_model_accepts_surprise_adjusted():
    cfg = GlickoConfig(mov_model="surprise_adjusted")
    assert cfg.mov_model == "surprise_adjusted"


def test_mov_model_must_be_known_value():
    with pytest.raises(ValueError, match="mov_model must be one of"):
        GlickoConfig(mov_model="unknown")  # type: ignore[arg-type]


def test_unbeaten_beta_R_must_be_non_negative():
    with pytest.raises(ValueError, match="unbeaten_beta_R"):
        GlickoConfig(unbeaten_beta_R=-1.0)


def test_unbeaten_cap_matches_must_be_positive():
    with pytest.raises(ValueError, match="unbeaten_cap_matches"):
        GlickoConfig(unbeaten_cap_matches=0)


def test_dominance_component_weights_must_be_non_negative():
    with pytest.raises(ValueError, match="dominance_shots_weight"):
        GlickoConfig(dominance_shots_weight=-0.1)


def test_dominance_component_weights_must_be_finite():
    with pytest.raises(ValueError, match="dominance_sot_weight"):
        GlickoConfig(dominance_sot_weight=float("inf"))


def test_dominance_kappa_must_be_non_negative():
    with pytest.raises(ValueError, match="dominance_kappa"):
        GlickoConfig(dominance_kappa=-0.1)


def test_enabled_dominance_requires_positive_enabled_component_weight():
    with pytest.raises(ValueError, match="at least one enabled dominance component"):
        GlickoConfig(
            dominance_weighting_enabled=True,
            dominance_possession_enabled=True,
            dominance_shots_enabled=True,
            dominance_sot_enabled=True,
            dominance_corners_enabled=True,
            dominance_possession_weight=0.0,
            dominance_shots_weight=0.0,
            dominance_sot_weight=0.0,
            dominance_corners_weight=0.0,
        )


def test_enabled_dominance_ignores_positive_weight_on_disabled_component():
    with pytest.raises(ValueError, match="at least one enabled dominance component"):
        GlickoConfig(
            dominance_weighting_enabled=True,
            dominance_possession_enabled=False,
            dominance_shots_enabled=False,
            dominance_sot_enabled=False,
            dominance_corners_enabled=False,
            dominance_possession_weight=1.0,
            dominance_shots_weight=1.0,
            dominance_sot_weight=1.0,
            dominance_corners_weight=1.0,
        )
