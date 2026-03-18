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


def test_draw_model_must_be_known_value():
    with pytest.raises(ValueError, match="draw_model must be one of"):
        GlickoConfig(draw_model="unknown")  # type: ignore[arg-type]
