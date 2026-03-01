import math

import pytest

from glicko.core.glicko2 import to_mu_phi
from glicko.core.volatility import solve_sigma_prime


def test_volatility_solver_converges_and_returns_positive():
    # Typical values from the spec worked example.
    s = 173.7178
    _mu, phi = to_mu_phi(1500.0, 350.0, s)
    sigma = 0.06
    v = 8.935474903646744
    delta = 2.989226472458509

    sigma_prime = solve_sigma_prime(
        sigma=sigma,
        phi=phi,
        v=v,
        delta=delta,
        tau=0.5,
        epsilon=1e-8,
        max_iter=200,
        fail_policy="raise",
    )

    assert sigma_prime > 0.0
    assert math.isfinite(sigma_prime)


def test_volatility_solver_failure_policy_keep_sigma_when_not_converged():
    # Force non-convergence by making epsilon extremely small and iteration budget tiny.
    s = 173.7178
    _mu, phi = to_mu_phi(1500.0, 350.0, s)
    sigma = 0.06
    v = 8.935474903646744
    delta = 2.989226472458509

    sigma_prime = solve_sigma_prime(
        sigma=sigma,
        phi=phi,
        v=v,
        delta=delta,
        tau=0.5,
        epsilon=1e-50,
        max_iter=1,
        fail_policy="keep_sigma",
    )
    assert sigma_prime == pytest.approx(sigma)


def test_volatility_solver_failure_policy_raise_when_not_converged():
    s = 173.7178
    _mu, phi = to_mu_phi(1500.0, 350.0, s)
    sigma = 0.06
    v = 8.935474903646744
    delta = 2.989226472458509

    with pytest.raises(RuntimeError):
        solve_sigma_prime(
            sigma=sigma,
            phi=phi,
            v=v,
            delta=delta,
            tau=0.5,
            epsilon=1e-50,
            max_iter=1,
            fail_policy="raise",
        )
