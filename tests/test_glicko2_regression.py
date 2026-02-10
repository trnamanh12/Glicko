import pytest

from glicko.core.glicko2 import glicko2_period_update
from glicko.types import EntityState, Game


def test_glicko2_worked_example_equal_opponents_one_game():
    """Regression test for Specification.md §12.2.

    One rating period containing a single game between two equal opponents.
    Initial: R=1500, RD=350, sigma=0.06 for both.
    Outcome: A wins (S=1 for A, S=0 for B).

    Note: This test uses current_period=1 and last_active_period=0 so dt=1,
    matching the spec's worked example (one period elapses).
    """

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

    # Verified reference values from spec.
    assert A_sigma_new == pytest.approx(0.05999967537308346, abs=1e-12)
    assert A_R_new == pytest.approx(1662.3108939063002, abs=1e-9)
    assert A_RD_new == pytest.approx(290.3189637179826, abs=1e-9)

    assert B_sigma_new == pytest.approx(0.05999967537308346, abs=1e-12)
    assert B_R_new == pytest.approx(1337.6891060936998, abs=1e-9)
    assert B_RD_new == pytest.approx(290.3189637179826, abs=1e-9)
