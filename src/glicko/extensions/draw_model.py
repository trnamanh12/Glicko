"""Draw-model helpers.

This module implements prediction-time-only 1X2 layers on top of the scalar
`home_E` predictor already produced by the rating system.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

MIN_PROB = 1e-12


@dataclass(frozen=True, slots=True)
class OrderedLogitParams:
    """Fitted ordered-logit parameters."""

    theta1: float
    theta2: float
    beta: float
    n_fit: int


@dataclass(frozen=True, slots=True)
class DavidsonParams:
    """Fitted Davidson paired-comparison parameters."""

    beta: float
    nu: float
    n_fit: int


def clip_prob(p: np.ndarray | float, *, eps: float = MIN_PROB) -> np.ndarray | float:
    """Clip probabilities away from 0 and 1."""
    if np.isscalar(p):
        return float(np.clip(float(p), eps, 1.0 - eps))
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps) # make the probailities fall in the range [eps, 1-eps]


def logit_home_E_scalar(home_E_scalar: np.ndarray | float, *, eps: float = MIN_PROB) -> np.ndarray | float:
    """Transform scalar expected scores to the ordered-logit latent base scale."""
    p = clip_prob(home_E_scalar, eps=eps)
    if np.isscalar(p):
        p_f = float(p)
        return float(math.log(p_f / (1.0 - p_f)))
    arr = np.asarray(p, dtype=float)
    return np.log(arr / (1.0 - arr)) # transform the expected score to the log-odds scale, which serves as the latent variable for the ordered logit model


def ordered_logit_probs(
    eta: np.ndarray | float,
    theta1: float,
    theta2: float,
) -> tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float]:
    """Return (p_home, p_draw, p_away) from ordered-logit parameters."""
    eta_arr = np.asarray(eta, dtype=float) # eta is the latent variable representing the expected score on the log-odds scale, and theta1 and theta2 are the thresholds that determine the probabilities of the three outcomes. The ordered logit model assumes that as eta increases, the probability of a home win increases, while the probabilities of a draw and away win decrease.
    s1 = expit(float(theta1) - eta_arr)  # calculates the probability of an away win
    s2 = expit(float(theta2) - eta_arr) 
    p_away = s1
    p_draw = np.maximum(s2 - s1, 0.0)
    p_home = np.maximum(1.0 - s2, 0.0)
    total = p_home + p_draw + p_away
    total = np.where(total > 0.0, total, 1.0) # total probability mass, with a safeguard against division by zero
    # total is the sum of the unnormalized probabilities for home win, draw, and away win. In a well-behaved model, this should always be positive, but we include a safeguard to set it to 1.0 if it is zero or negative to avoid division by zero in the next step.
    p_home = p_home / total
    p_draw = p_draw / total
    p_away = p_away / total
    if np.isscalar(eta):
        return (float(p_home), float(p_draw), float(p_away))
    return (p_home, p_draw, p_away)


def davidson_probs(
    eta: np.ndarray | float,
    nu: float,
) -> tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float]:
    """Return (p_home, p_draw, p_away) from Davidson parameters."""
    eta_arr = np.asarray(eta, dtype=float)
    log_nu = math.log(max(float(nu), MIN_PROB))

    log_score_away = np.zeros_like(eta_arr, dtype=float)
    log_score_draw = float(math.log(2.0)) + log_nu + 0.5 * eta_arr
    log_score_home = eta_arr

    max_score = np.maximum.reduce([log_score_away, log_score_draw, log_score_home])
    score_away = np.exp(log_score_away - max_score)
    score_draw = np.exp(log_score_draw - max_score)
    score_home = np.exp(log_score_home - max_score)
    total = score_home + score_draw + score_away
    total = np.where(total > 0.0, total, 1.0)

    p_home = score_home / total
    p_draw = score_draw / total
    p_away = score_away / total
    if np.isscalar(eta):
        return (float(p_home), float(p_draw), float(p_away))
    return (p_home, p_draw, p_away)


def predict_ordered_logit_from_home_E(
    home_E_scalar: np.ndarray | float,
    params: OrderedLogitParams,
    *,
    eps: float = MIN_PROB,
) -> tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float]:
    """Predict 1X2 probabilities from scalar expected score and fitted params."""
    eta_base = logit_home_E_scalar(home_E_scalar, eps=eps)
    eta = float(params.beta) * np.asarray(eta_base, dtype=float)
    return ordered_logit_probs(eta, params.theta1, params.theta2)


def predict_davidson_from_home_E(
    home_E_scalar: np.ndarray | float,
    params: DavidsonParams,
    *,
    eps: float = MIN_PROB,
) -> tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float]:
    """Predict 1X2 probabilities from scalar expected score and Davidson params."""
    eta_base = logit_home_E_scalar(home_E_scalar, eps=eps)
    eta = float(params.beta) * np.asarray(eta_base, dtype=float)
    return davidson_probs(eta, params.nu)


def outcome_to_ordinal(S_home: np.ndarray | float) -> np.ndarray | int:
    """Encode outcomes as 0=away, 1=draw, 2=home."""
    arr = np.asarray(S_home, dtype=float)
    out = np.full(arr.shape, -1, dtype=int)
    out[np.isclose(arr, 0.0)] = 0
    out[np.isclose(arr, 0.5)] = 1
    out[np.isclose(arr, 1.0)] = 2
    if np.any(out < 0):
        raise ValueError("S_home must contain only 0.0, 0.5, or 1.0")
    if np.isscalar(S_home):
        return int(out.item())
    return out


def _initial_params_from_outcomes(y: np.ndarray) -> tuple[float, float, float]:
    """Choose a stable default initialization from historical draw rate."""
    draw_rate = float(np.mean(y == 1))
    draw_rate = float(np.clip(draw_rate, 1e-3, 0.95))
    width = float(np.log((1.0 + draw_rate) / max(1.0 - draw_rate, 1e-6)))
    width = max(width, 1e-3)
    beta = 1.0
    center = 0.0
    return (math.log(beta), center, math.log(width))


def _pack_params(init: OrderedLogitParams) -> tuple[float, float, float]:
    width = max((float(init.theta2) - float(init.theta1)) / 2.0, 1e-6)
    center = (float(init.theta1) + float(init.theta2)) / 2.0
    beta = max(float(init.beta), 1e-6)
    return (math.log(beta), center, math.log(width))


def _initial_davidson_params_from_outcomes(y: np.ndarray) -> tuple[float, float]:
    """Choose a stable Davidson initialization from historical draw rate."""
    draw_rate = float(np.mean(y == 1))
    draw_rate = float(np.clip(draw_rate, 1e-3, 0.95))
    beta = 1.0
    nu = draw_rate / max(1.0 - draw_rate, 1e-6)
    return (math.log(beta), math.log(max(nu, 1e-6)))


def _pack_davidson_params(init: DavidsonParams) -> tuple[float, float]:
    beta = max(float(init.beta), 1e-6)
    nu = max(float(init.nu), 1e-6)
    return (math.log(beta), math.log(nu))


def fit_ordered_logit(
    home_E_scalar: np.ndarray,
    y: np.ndarray,
    *,
    l2: float = 1e-3,
    initial_params: OrderedLogitParams | None = None,
    eps: float = MIN_PROB,
    max_iter: int = 200,
) -> OrderedLogitParams:
    """Fit ordered-logit parameters on historical scalar predictions and outcomes."""
    p = np.asarray(home_E_scalar, dtype=float) # ensure home_E_scalar is a numpy array of floats
    y_arr = np.asarray(y, dtype=int) # ensure y is a numpy array of integers
    if p.ndim != 1 or y_arr.ndim != 1 or p.shape != y_arr.shape:
        raise ValueError("home_E_scalar and y must be 1D arrays of the same shape")
    if p.size == 0:
        raise ValueError("Cannot fit ordered logit on an empty dataset")
    if np.any((y_arr < 0) | (y_arr > 2)):
        raise ValueError("y must contain only ordinal labels 0, 1, 2")
    if np.unique(y_arr).size < 3:
        raise ValueError("Ordered-logit fit requires historical examples of away, draw, and home outcomes")

    x = np.asarray(logit_home_E_scalar(p, eps=eps), dtype=float)
    init = _pack_params(initial_params) if initial_params is not None else _initial_params_from_outcomes(y_arr)

    def objective(params_vec: np.ndarray) -> tuple[float, np.ndarray]:
        log_beta, center, log_width = [float(v) for v in params_vec]
        beta = math.exp(log_beta)
        width = math.exp(log_width)
        theta1 = center - width
        theta2 = center + width
        eta = beta * x

        z1 = theta1 - eta
        z2 = theta2 - eta
        s1 = expit(z1) 
        s2 = expit(z2)
        p_away = np.clip(s1, eps, 1.0)
        p_draw = np.clip(s2 - s1, eps, 1.0)
        p_home = np.clip(1.0 - s2, eps, 1.0)

        nll = np.empty_like(x)
        d_theta1 = np.zeros_like(x) # gradient of the negative log-likelihood with respect to theta1
        d_theta2 = np.zeros_like(x)
        d_eta = np.zeros_like(x)

        mask_away = y_arr == 0
        mask_draw = y_arr == 1
        mask_home = y_arr == 2

        if np.any(mask_away):
            s1_a = s1[mask_away]
            nll[mask_away] = -np.log(p_away[mask_away])
            d_theta1[mask_away] = -(1.0 - s1_a)
            d_eta[mask_away] = 1.0 - s1_a

        if np.any(mask_draw):
            s1_d = s1[mask_draw]
            s2_d = s2[mask_draw]
            p_d = p_draw[mask_draw]
            ds1 = s1_d * (1.0 - s1_d)
            ds2 = s2_d * (1.0 - s2_d)
            nll[mask_draw] = -np.log(p_d)
            d_theta1[mask_draw] = ds1 / p_d
            d_theta2[mask_draw] = -ds2 / p_d
            d_eta[mask_draw] = (ds2 - ds1) / p_d

        if np.any(mask_home):
            s2_h = s2[mask_home]
            nll[mask_home] = -np.log(p_home[mask_home])
            d_theta2[mask_home] = s2_h
            d_eta[mask_home] = -s2_h

        reg = 0.5 * float(l2) * (log_beta * log_beta + center * center + log_width * log_width)
        loss = float(np.sum(nll) + reg)

        grad_log_beta = float(np.sum(d_eta * eta) + float(l2) * log_beta)
        grad_center = float(np.sum(d_theta1 + d_theta2) + float(l2) * center)
        grad_log_width = float(np.sum((-d_theta1 + d_theta2) * width) + float(l2) * log_width)

        grad = np.asarray([grad_log_beta, grad_center, grad_log_width], dtype=float)
        return (loss, grad)

    res = minimize(
        fun=lambda v: objective(v)[0],
        x0=np.asarray(init, dtype=float),
        jac=lambda v: objective(v)[1],
        method="L-BFGS-B",
        options={"maxiter": int(max_iter)},
    )
    if not res.success:
        raise RuntimeError(f"Ordered-logit fit failed: {res.message}")

    log_beta, center, log_width = [float(v) for v in res.x]
    beta = math.exp(log_beta)
    width = math.exp(log_width)
    theta1 = center - width
    theta2 = center + width
    return OrderedLogitParams(theta1=float(theta1), theta2=float(theta2), beta=float(beta), n_fit=int(p.size))


def fit_davidson(
    home_E_scalar: np.ndarray,
    y: np.ndarray,
    *,
    l2: float = 1e-3,
    initial_params: DavidsonParams | None = None,
    eps: float = MIN_PROB,
    max_iter: int = 200,
) -> DavidsonParams:
    """Fit Davidson parameters on historical scalar predictions and outcomes."""
    p = np.asarray(home_E_scalar, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    if p.ndim != 1 or y_arr.ndim != 1 or p.shape != y_arr.shape:
        raise ValueError("home_E_scalar and y must be 1D arrays of the same shape")
    if p.size == 0:
        raise ValueError("Cannot fit Davidson model on an empty dataset")
    if np.any((y_arr < 0) | (y_arr > 2)):
        raise ValueError("y must contain only ordinal labels 0, 1, 2")
    if np.unique(y_arr).size < 3:
        raise ValueError("Davidson fit requires historical examples of away, draw, and home outcomes")

    x = np.asarray(logit_home_E_scalar(p, eps=eps), dtype=float)
    init = _pack_davidson_params(initial_params) if initial_params is not None else _initial_davidson_params_from_outcomes(y_arr)

    def objective(params_vec: np.ndarray) -> tuple[float, np.ndarray]:
        log_beta, log_nu = [float(v) for v in params_vec]
        beta = math.exp(log_beta)
        nu = math.exp(log_nu)
        eta = beta * x

        lambda_ratio = np.exp(np.clip(eta, -700.0, 700.0))
        sqrt_lambda = np.sqrt(lambda_ratio)
        z = lambda_ratio + 1.0 + 2.0 * nu * sqrt_lambda

        p_away = np.clip(1.0 / z, eps, 1.0)
        p_draw = np.clip((2.0 * nu * sqrt_lambda) / z, eps, 1.0)
        p_home = np.clip(lambda_ratio / z, eps, 1.0)

        dz_deta = lambda_ratio + nu * sqrt_lambda
        a = dz_deta / z

        nll = np.empty_like(x)
        d_nll_deta = np.zeros_like(x)
        d_nll_dlog_nu = np.zeros_like(x)

        mask_away = y_arr == 0
        mask_draw = y_arr == 1
        mask_home = y_arr == 2

        if np.any(mask_away):
            nll[mask_away] = -np.log(p_away[mask_away])
            d_nll_deta[mask_away] = a[mask_away]
            d_nll_dlog_nu[mask_away] = (2.0 * nu * sqrt_lambda[mask_away]) / z[mask_away]

        if np.any(mask_draw):
            nll[mask_draw] = -np.log(p_draw[mask_draw])
            d_nll_deta[mask_draw] = a[mask_draw] - 0.5
            d_nll_dlog_nu[mask_draw] = (2.0 * nu * sqrt_lambda[mask_draw]) / z[mask_draw] - 1.0

        if np.any(mask_home):
            nll[mask_home] = -np.log(p_home[mask_home])
            d_nll_deta[mask_home] = a[mask_home] - 1.0
            d_nll_dlog_nu[mask_home] = (2.0 * nu * sqrt_lambda[mask_home]) / z[mask_home]

        reg = 0.5 * float(l2) * (log_beta * log_beta + log_nu * log_nu)
        loss = float(np.sum(nll) + reg)

        grad_log_beta = float(np.sum(d_nll_deta * eta) + float(l2) * log_beta)
        grad_log_nu = float(np.sum(d_nll_dlog_nu) + float(l2) * log_nu)
        grad = np.asarray([grad_log_beta, grad_log_nu], dtype=float)
        return (loss, grad)

    res = minimize(
        fun=lambda v: objective(v)[0],
        x0=np.asarray(init, dtype=float),
        jac=lambda v: objective(v)[1],
        method="L-BFGS-B",
        options={"maxiter": int(max_iter)},
    )
    if not res.success:
        raise RuntimeError(f"Davidson fit failed: {res.message}")

    log_beta, log_nu = [float(v) for v in res.x]
    beta = math.exp(log_beta)
    nu = math.exp(log_nu)
    return DavidsonParams(beta=float(beta), nu=float(nu), n_fit=int(p.size))


def ranked_probability_score_1x2(
    y: np.ndarray | list[int],
    p_home: np.ndarray | list[float],
    p_draw: np.ndarray | list[float],
    p_away: np.ndarray | list[float],
) -> float:
    """Compute the Ranked Probability Score for ordered outcomes away/draw/home."""
    y_arr = np.asarray(y, dtype=int)
    pH = np.asarray(p_home, dtype=float)
    pD = np.asarray(p_draw, dtype=float)
    pA = np.asarray(p_away, dtype=float)
    if y_arr.shape != pH.shape or y_arr.shape != pD.shape or y_arr.shape != pA.shape:
        raise ValueError("All inputs must have the same shape")
    if y_arr.size == 0:
        return float("nan")
    if np.any((y_arr < 0) | (y_arr > 2)):
        raise ValueError("y must contain only ordinal labels 0, 1, 2")

    F1 = pA
    F2 = pA + pD
    O1 = (y_arr <= 0).astype(float) 
    # the true cumulative distribution function for the observed outcome, 
    # where O1 is 1 if the outcome is away (0) and 0 otherwise, and O2 is 1 
    # if the outcome is away (0) or draw (1) and 0 if it's home (2)
    O2 = (y_arr <= 1).astype(float)
    return float(0.5 * np.mean((F1 - O1) ** 2 + (F2 - O2) ** 2))
