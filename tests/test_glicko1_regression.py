import math

import pytest

from glicko.core.glicko1 import glicko1_period_update
from glicko.types import EntityState, Game


def test_glicko1_worked_example_equal_opponents_one_game():
    """Regression test for Specification.md §12.1.

    One rating period containing a single game between two equal opponents.
    Initial: R=1500, RD=350 for both.
    Outcome: A wins (S=1 for A, S=0 for B).
    """

    q = math.log(10.0) / 400.0

    A = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)
    B = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)

    games_A = [Game(opp_key=("team", 2), opp_R=B.R, opp_RD=B.RD, S=1.0, weight=1.0)]
    games_B = [Game(opp_key=("team", 1), opp_R=A.R, opp_RD=A.RD, S=0.0, weight=1.0)]

    A_R_new, A_RD_new = glicko1_period_update(A, games_A, q)
    B_R_new, B_RD_new = glicko1_period_update(B, games_B, q)

    # Verified reference values from spec.
    assert A_R_new == pytest.approx(1662.2120026057648, abs=1e-9)
    assert A_RD_new == pytest.approx(290.2305060910912, abs=1e-9)
    assert B_R_new == pytest.approx(1337.7879973942352, abs=1e-9)
    assert B_RD_new == pytest.approx(290.2305060910912, abs=1e-9)
