import math

import pytest

from glicko.core.glicko1 import glicko1_period_update
from glicko.core.glicko2 import glicko2_period_update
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
