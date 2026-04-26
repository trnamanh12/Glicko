import numpy as np
import pytest

from glicko.extensions.draw_model import (
    DavidsonParams,
    OrderedLogitParams,
    fit_davidson,
    fit_ordered_logit,
    outcome_to_ordinal,
    predict_davidson_from_home_E,
    predict_ordered_logit_from_home_E,
)


def test_outcome_to_ordinal_maps_football_scores():
    arr = outcome_to_ordinal(np.array([0.0, 0.5, 1.0]))
    assert np.array_equal(arr, np.array([0, 1, 2]))


def test_fit_ordered_logit_requires_all_three_outcomes():
    with pytest.raises(ValueError, match="requires historical examples"):
        fit_ordered_logit(np.array([0.4, 0.6]), np.array([0, 2]))


def test_fit_davidson_requires_all_three_outcomes():
    with pytest.raises(ValueError, match="requires historical examples"):
        fit_davidson(np.array([0.4, 0.6]), np.array([0, 2]))


def test_predict_ordered_logit_from_home_E_returns_normalized_probs():
    params = OrderedLogitParams(theta1=-0.5, theta2=0.5, beta=1.0, n_fit=100)
    p_home, p_draw, p_away = predict_ordered_logit_from_home_E(0.5, params)
    assert p_home == pytest.approx(p_away)
    assert p_draw > 0.0
    assert p_home + p_draw + p_away == pytest.approx(1.0)


def test_predict_davidson_from_home_E_returns_normalized_probs():
    params = DavidsonParams(beta=1.0, nu=0.6, n_fit=100)
    p_home, p_draw, p_away = predict_davidson_from_home_E(0.5, params)
    assert p_home == pytest.approx(p_away)
    assert p_draw > 0.0
    assert p_home + p_draw + p_away == pytest.approx(1.0)


def test_predict_davidson_home_win_probability_is_monotone():
    params = DavidsonParams(beta=1.1, nu=0.4, n_fit=100)
    p_home, p_draw, p_away = predict_davidson_from_home_E(np.array([0.2, 0.5, 0.8]), params)
    assert np.allclose(p_home + p_draw + p_away, 1.0)
    assert np.all(np.diff(p_home) > 0.0)


def test_predict_davidson_tiny_nu_matches_binary_bradley_terry():
    home_E_scalar = np.array([0.2, 0.5, 0.8], dtype=float)
    params = DavidsonParams(beta=1.0, nu=1e-9, n_fit=100)
    p_home, p_draw, p_away = predict_davidson_from_home_E(home_E_scalar, params)
    assert np.all(p_draw < 1e-6)
    assert np.allclose(p_home, home_E_scalar, atol=1e-8)
    assert np.allclose(p_away, 1.0 - home_E_scalar, atol=1e-8)


def test_fit_ordered_logit_returns_valid_parameters():
    home_E_scalar = np.array([0.20, 0.35, 0.50, 0.52, 0.65, 0.80, 0.45, 0.55, 0.30], dtype=float)
    y = np.array([0, 0, 1, 1, 2, 2, 1, 2, 0], dtype=int)
    params = fit_ordered_logit(home_E_scalar, y, l2=1e-3)
    assert params.beta > 0.0
    assert params.theta1 < params.theta2
    p_home, p_draw, p_away = predict_ordered_logit_from_home_E(home_E_scalar, params)
    total = p_home + p_draw + p_away
    assert np.allclose(total, 1.0)


def test_fit_davidson_returns_valid_parameters():
    home_E_scalar = np.array([0.20, 0.35, 0.50, 0.52, 0.65, 0.80, 0.45, 0.55, 0.30], dtype=float)
    y = np.array([0, 0, 1, 1, 2, 2, 1, 2, 0], dtype=int)
    params = fit_davidson(home_E_scalar, y, l2=1e-3)
    assert params.beta > 0.0
    assert params.nu > 0.0
    p_home, p_draw, p_away = predict_davidson_from_home_E(home_E_scalar, params)
    total = p_home + p_draw + p_away
    assert np.allclose(total, 1.0)
