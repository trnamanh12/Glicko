import pytest

from glicko.extensions.mov import mov_S_tilde, mov_S_tilde_surprise_adjusted


def test_surprise_adjusted_draw_returns_half_and_zero_margin_scale():
    s_tilde, margin_scale = mov_S_tilde_surprise_adjusted(
        S_home=0.5,
        home_E_neutral=0.63,
        home_goals=1,
        away_goals=1,
        lambda_=0.7,
    )

    assert s_tilde == pytest.approx(0.5)
    assert margin_scale == pytest.approx(0.0)


def test_surprise_adjusted_away_score_is_complement_of_home_score():
    home_s_tilde, _ = mov_S_tilde_surprise_adjusted(
        S_home=1.0,
        home_E_neutral=0.62,
        home_goals=2,
        away_goals=0,
        lambda_=0.7,
    )
    away_s_tilde, _ = mov_S_tilde_surprise_adjusted(
        S_home=0.0,
        home_E_neutral=0.38,
        home_goals=0,
        away_goals=2,
        lambda_=0.7,
    )

    assert away_s_tilde == pytest.approx(1.0 - home_s_tilde)


@pytest.mark.parametrize("lambda_", [0.3, 0.7, 1.0])
@pytest.mark.parametrize(
    ("home_goals", "away_goals", "S_home"),
    [
        (1, 0, 1.0),
        (3, 1, 1.0),
        (0, 2, 0.0),
    ],
)
def test_surprise_adjusted_matches_logistic_when_anchor_is_half(
    lambda_: float,
    home_goals: int,
    away_goals: int,
    S_home: float,
):
    surprise_s_tilde, _ = mov_S_tilde_surprise_adjusted(
        S_home=S_home,
        home_E_neutral=0.5,
        home_goals=home_goals,
        away_goals=away_goals,
        lambda_=lambda_,
    )

    assert surprise_s_tilde == pytest.approx(mov_S_tilde(home_goals, away_goals, lambda_))


def test_surprise_adjusted_gives_larger_update_residual_for_upsets():
    upset_s_tilde, _ = mov_S_tilde_surprise_adjusted(
        S_home=1.0,
        home_E_neutral=0.25,
        home_goals=1,
        away_goals=0,
        lambda_=0.7,
    )
    expected_s_tilde, _ = mov_S_tilde_surprise_adjusted(
        S_home=1.0,
        home_E_neutral=0.75,
        home_goals=1,
        away_goals=0,
        lambda_=0.7,
    )

    assert abs(upset_s_tilde - 0.25) > abs(expected_s_tilde - 0.75)


def test_surprise_adjusted_update_residual_grows_with_goal_margin():
    residuals = []
    for home_goals in (1, 2, 3):
        s_tilde, _ = mov_S_tilde_surprise_adjusted(
            S_home=1.0,
            home_E_neutral=0.4,
            home_goals=home_goals,
            away_goals=0,
            lambda_=0.7,
        )
        residuals.append(abs(s_tilde - 0.4))

    assert residuals[0] < residuals[1] < residuals[2]
