import math

import pytest

from glicko.core.glicko1 import glicko1_period_update
from glicko.core.glicko2 import compute_v, glicko2_period_update
from glicko.types import EntityState, Game


def test_glicko1_worked_example_equal_opponents_one_game():
    """Regression test for Specification.md §12.1."""

    q = math.log(10.0) / 400.0

    A = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)
    B = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)

    games_A = [Game(opp_key=("team", 2), opp_R=B.R, opp_RD=B.RD, S=1.0, weight=1.0)]
    games_B = [Game(opp_key=("team", 1), opp_R=A.R, opp_RD=A.RD, S=0.0, weight=1.0)]

    A_R_new, A_RD_new = glicko1_period_update(A, games_A, q)
    B_R_new, B_RD_new = glicko1_period_update(B, games_B, q)

    assert A_R_new == pytest.approx(1662.2120026057648, abs=1e-9)
    assert A_RD_new == pytest.approx(290.2305060910912, abs=1e-9)
    assert B_R_new == pytest.approx(1337.7879973942352, abs=1e-9)
    assert B_RD_new == pytest.approx(290.2305060910912, abs=1e-9)


def test_glicko2_worked_example_equal_opponents_one_game():
    """Regression test for Specification.md §12.2."""

    s = 173.7178
    tau = 0.5

    A = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)
    B = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)

    games_A = [Game(opp_key=("team", 2), opp_R=B.R, opp_RD=B.RD, S=1.0, weight=1.0)]
    games_B = [Game(opp_key=("team", 1), opp_R=A.R, opp_RD=A.RD, S=0.0, weight=1.0)]

    A_R_new, A_RD_new, A_sigma_new = glicko2_period_update(
        A,
        games_A,
        s=s,
        tau=tau,
        epsilon=1e-6,
        max_iter=100,
        fail_policy="raise",
        current_period=1,
    )
    B_R_new, B_RD_new, B_sigma_new = glicko2_period_update(
        B,
        games_B,
        s=s,
        tau=tau,
        epsilon=1e-6,
        max_iter=100,
        fail_policy="raise",
        current_period=1,
    )

    assert A_sigma_new == pytest.approx(0.05999967537308346, abs=1e-12)
    assert A_R_new == pytest.approx(1662.3108939063002, abs=1e-9)
    assert A_RD_new == pytest.approx(290.3189637179826, abs=1e-9)

    assert B_sigma_new == pytest.approx(0.05999967537308346, abs=1e-12)
    assert B_R_new == pytest.approx(1337.6891060936998, abs=1e-9)
    assert B_RD_new == pytest.approx(290.3189637179826, abs=1e-9)


def test_glicko2_student_t_win_against_equal_opponent_increases_rating():
    A = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)
    B = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)

    A_R_new, A_RD_new, _A_sigma_new = glicko2_period_update(
        A,
        [Game(opp_key=("team", 2), opp_R=B.R, opp_RD=B.RD, S=1.0, weight=1.0)],
        s=173.7178,
        tau=0.5,
        epsilon=1e-6,
        max_iter=100,
        fail_policy="raise",
        current_period=1,
        link_function="student_t",
        student_t_nu=7.0,
    )

    assert A_R_new > A.R
    assert A_RD_new < A.RD


def test_glicko2_student_t_very_large_upset_is_smaller_than_logistic():
    underdog = EntityState(R=700.0, RD=90.0, sigma=0.06, last_active_period=0)
    favorite = EntityState(R=2300.0, RD=90.0, sigma=0.06, last_active_period=0)
    games = [Game(opp_key=("team", 2), opp_R=favorite.R, opp_RD=favorite.RD, S=1.0, weight=1.0)]

    logistic_R_new, _logistic_RD_new, _logistic_sigma_new = glicko2_period_update(
        underdog,
        games,
        s=173.7178,
        tau=0.5,
        epsilon=1e-6,
        max_iter=100,
        fail_policy="raise",
        current_period=1,
        link_function="logistic",
    )
    student_t_R_new, _student_t_RD_new, _student_t_sigma_new = glicko2_period_update(
        underdog,
        games,
        s=173.7178,
        tau=0.5,
        epsilon=1e-6,
        max_iter=100,
        fail_policy="raise",
        current_period=1,
        link_function="student_t",
        student_t_nu=7.0,
    )

    assert abs(student_t_R_new - underdog.R) < abs(logistic_R_new - underdog.R)


def test_glicko2_student_t_compute_v_is_positive_and_finite():
    mu_i = 0.0
    games_internal = [
        (0.0, 350.0 / 173.7178, 1.0, 1.0),
        (0.5, 80.0 / 173.7178, 0.0, 0.5),
    ]
    v = compute_v(
        mu_i,
        games_internal,
        link_function="student_t",
        student_t_nu=7.0,
    )

    assert math.isfinite(v)
    assert v > 0.0


def test_glicko2_student_t_inactivity_growth_matches_logistic_when_no_games():
    state = EntityState(R=1500.0, RD=120.0, sigma=0.06, last_active_period=3)

    logistic = glicko2_period_update(
        state,
        [],
        s=173.7178,
        tau=0.5,
        epsilon=1e-6,
        max_iter=100,
        fail_policy="raise",
        current_period=6,
        inactivity_dt=2.5,
        link_function="logistic",
    )
    student_t = glicko2_period_update(
        state,
        [],
        s=173.7178,
        tau=0.5,
        epsilon=1e-6,
        max_iter=100,
        fail_policy="raise",
        current_period=6,
        inactivity_dt=2.5,
        link_function="student_t",
        student_t_nu=7.0,
    )

    assert student_t == pytest.approx(logistic)
