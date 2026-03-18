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


def test_predict_home_E_glicko2_student_t_equal_no_home_advantage_is_half():
    cfg = GlickoConfig(rating_system="glicko2", link_function="student_t", student_t_nu=7.0)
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


def test_predict_home_E_glicko2_student_t_home_advantage_increases_expectation():
    cfg = GlickoConfig(rating_system="glicko2", link_function="student_t", student_t_nu=7.0)
    home = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)
    away = EntityState(R=1500.0, RD=350.0, sigma=0.06, last_active_period=0)

    E0 = predict_home_E(
        rating_system="glicko2",
        home_state=home,
        away_state=away,
        home_advantage_R=0.0,
        config=cfg,
    )
    E1 = predict_home_E(
        rating_system="glicko2",
        home_state=home,
        away_state=away,
        home_advantage_R=60.0,
        config=cfg,
    )

    assert E0 == pytest.approx(0.5, abs=1e-12)
    assert E1 > E0


def test_predict_home_E_glicko2_student_t_is_monotone_in_rating_gap():
    cfg = GlickoConfig(rating_system="glicko2", link_function="student_t", student_t_nu=7.0)
    away = EntityState(R=1500.0, RD=120.0, sigma=0.06, last_active_period=0)
    home_small_gap = EntityState(R=1525.0, RD=120.0, sigma=0.06, last_active_period=0)
    home_large_gap = EntityState(R=1700.0, RD=120.0, sigma=0.06, last_active_period=0)

    E_small = predict_home_E(
        rating_system="glicko2",
        home_state=home_small_gap,
        away_state=away,
        home_advantage_R=0.0,
        config=cfg,
    )
    E_large = predict_home_E(
        rating_system="glicko2",
        home_state=home_large_gap,
        away_state=away,
        home_advantage_R=0.0,
        config=cfg,
    )

    assert E_small > 0.5
    assert E_large > E_small


def test_predict_home_E_glicko2_student_t_is_less_extreme_than_logistic_for_very_large_gap():
    logistic_cfg = GlickoConfig(rating_system="glicko2", link_function="logistic")
    student_t_cfg = GlickoConfig(rating_system="glicko2", link_function="student_t", student_t_nu=7.0)
    # With the variance-matched g_t(phi), the Student-t link becomes less
    # extreme than logistic only deep in the tail.
    home = EntityState(R=3000.0, RD=80.0, sigma=0.06, last_active_period=0)
    away = EntityState(R=0.0, RD=80.0, sigma=0.06, last_active_period=0)

    logistic_E = predict_home_E(
        rating_system="glicko2",
        home_state=home,
        away_state=away,
        home_advantage_R=0.0,
        config=logistic_cfg,
    )
    student_t_E = predict_home_E(
        rating_system="glicko2",
        home_state=home,
        away_state=away,
        home_advantage_R=0.0,
        config=student_t_cfg,
    )

    assert 0.5 < student_t_E < logistic_E < 1.0
