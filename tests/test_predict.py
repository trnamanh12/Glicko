import pytest

from glicko.config import GlickoConfig
from glicko.core.predict import predict_home_E
from glicko.types import EntityState


def test_predict_home_E_glicko2_equal_no_home_advantage_is_half():
    cfg = GlickoConfig(rating_system="glicko2")
    home = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)
    away = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)
    E = predict_home_E(
        rating_system="glicko2",
        home_state=home,
        away_state=away,
        home_advantage_R=0.0,
        config=cfg,
    )
    assert E == pytest.approx(0.5, abs=1e-12)


def test_predict_home_E_glicko1_home_advantage_increases_expectation():
    cfg = GlickoConfig(rating_system="glicko1", c=10.0)
    home = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)
    away = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)

    E0 = predict_home_E(
        rating_system="glicko1",
        home_state=home,
        away_state=away,
        home_advantage_R=0.0,
        config=cfg,
    )
    E1 = predict_home_E(
        rating_system="glicko1",
        home_state=home,
        away_state=away,
        home_advantage_R=60.0,
        config=cfg,
    )

    assert E0 == pytest.approx(0.5, abs=1e-12)
    assert E1 > E0
