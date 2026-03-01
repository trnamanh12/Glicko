import math

from glicko.core.glicko1 import glicko1_period_update
from glicko.core.glicko2 import glicko2_period_update
from glicko.types import EntityState, Game


def test_invariant_win_increases_rating_glicko1_equal_opponent():
    q = math.log(10.0) / 400.0
    A = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)
    B = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)

    A_R_new, A_RD_new = glicko1_period_update(
        A,
        [Game(opp_key=("team", 2), opp_R=B.R, opp_RD=B.RD, S=1.0, weight=1.0)],
        q,
    )

    assert A_R_new > A.R
    assert A_RD_new < A.RD


def test_invariant_win_increases_rating_glicko2_equal_opponent():
    s = 173.7178
    tau = 0.5
    A = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)
    B = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)

    A_R_new, A_RD_new, _A_sigma_new = glicko2_period_update(
        A,
        [Game(opp_key=("team", 2), opp_R=B.R, opp_RD=B.RD, S=1.0, weight=1.0)],
        s=s,
        tau=tau,
        epsilon=1e-6,
        max_iter=100,
        fail_policy="raise",
        current_period=1,
    )

    assert A_R_new > A.R
    assert A_RD_new < A.RD


