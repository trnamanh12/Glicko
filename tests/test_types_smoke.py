from datetime import date

from glicko.types import EntityState, Game


def test_entity_state_copy():
    s = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=-1, last_active_date=date(2024, 1, 1))
    s2 = s.copy()
    assert s2 is not s
    assert s2.R == s.R and s2.RD == s.RD and s2.sigma == s.sigma
    assert s2.last_active_date == s.last_active_date


def test_game_defaults():
    g = Game(opp_key=("team", 1), opp_R=1500.0, opp_RD=350.0, S=1.0)
    assert g.weight == 1.0
