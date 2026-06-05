"""Prediction-time stacking / meta-model helpers.

This module implements a small, deterministic scalar calibrator that blends
pre-match signals into a better expected score. It is intentionally separated
from the rating engine so it cannot affect stored ratings or update equations.

Default path:
- Ridge regression on the latent logit scale
- Optional elastic-net with a smooth L1 penalty
- Optional GBDT behind the ``ml`` extra

The stacker is period-frozen: callers fit it once per rating period using only
completed-period history, then reuse the fitted parameters for all predictions
within that period.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import importlib
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit

from glicko.config import GlickoConfig, StackingModel
from glicko.extensions.draw_model import MIN_PROB, clip_prob, logit_home_E_scalar

STACKING_TARGET_EPS = 1e-4
_STACKING_L1_SMOOTH_EPS = 1e-8


@dataclass(frozen=True, slots=True)
class StackingParams:
    """Frozen fitted parameters for the stacking meta-model."""

    model: StackingModel
    feature_names: tuple[str, ...] 
    feature_means: np.ndarray
    feature_scales: np.ndarray
    intercept: float
    coef: np.ndarray
    n_fit: int
    fitted_period: int
    l2: float
    l1_ratio: float
    target_eps: float = STACKING_TARGET_EPS
    gbdt_model: Any | None = None


def _finite_or_zero(value: float) -> float:
    val = float(value)
    if not math.isfinite(val):
        return 0.0
    return val


def stacking_feature_names(config: GlickoConfig) -> tuple[str, ...]:
    """Return the closed feature schema for the stacker.

    The schema is intentionally deterministic and driven by enabled prediction-
    time signals. Features are derived from the period-snapshot prediction row
    and then standardized inside the fitter.
    """
    names: list[str] = [
        "home_E_base_logit",
        "home_RD",
        "away_RD",
        "combined_RD",
        "rd_gap",
    ]

    # enabled extensions are used 
    if config.form_enabled:
        names.append("form_delta_R")
    if config.unbeaten_enabled:
        names.append("unbeaten_delta_R")
    if config.team_home_advantage_enabled:
        names.append("team_home_advantage_R")

    if config.market_benchmark_enabled and getattr(config, "stacking_use_market_features", True):
        names.extend(["market_home_E", "market_gap"])

    # --- New stacking-only feature blocks (Features 3-6) ---
    if getattr(config, "stacking_lineup_enabled", False):
        names.extend(["lineup_rating_gap", "star_power_gap"])
    if getattr(config, "stacking_tactical_gap_enabled", False):
        from glicko.extensions.tactical import TACTICAL_COLS
        for col in TACTICAL_COLS:
            names.append(f"{col}_gap")
    if getattr(config, "stacking_formation_enabled", False):
        names.append("midfield_density_gap")
    if getattr(config, "stacking_rolling_dominance_enabled", False):
        names.extend(["rolling_possession_gap", "rolling_sot_gap"])

    return tuple(names)


def build_stacking_feature_map(
    *,
    home_E_base_scalar: float,
    home_RD: float,
    away_RD: float,
    form_delta_R: float = 0.0, 
    unbeaten_delta_R: float = 0.0,

    team_home_advantage_R: float = 0.0,
    market_home_E: float = float("nan"),
    extra_features: dict[str, float] | None = None,
) -> dict[str, float]:
    """Build the raw feature map used by the stacker."""
    home_E_base_scalar = float(home_E_base_scalar)
    home_RD = float(home_RD)
    away_RD = float(away_RD)
    base_logit = float(logit_home_E_scalar(home_E_base_scalar, eps=STACKING_TARGET_EPS))
    combined_RD = 0.5 * (home_RD + away_RD)
    rd_gap = home_RD - away_RD

    market_home_E = float(market_home_E)
    if math.isfinite(market_home_E):
        market_gap = market_home_E - home_E_base_scalar
    else:
        market_home_E = 0.0
        market_gap = 0.0

    base_map = {
        "home_E_base_logit": base_logit,
        "home_RD": _finite_or_zero(home_RD),
        "away_RD": _finite_or_zero(away_RD),
        "combined_RD": _finite_or_zero(combined_RD),
        "rd_gap": _finite_or_zero(rd_gap),
        "form_delta_R": _finite_or_zero(form_delta_R),
        "unbeaten_delta_R": _finite_or_zero(unbeaten_delta_R),
        "team_home_advantage_R": _finite_or_zero(team_home_advantage_R),

        "market_home_E": _finite_or_zero(market_home_E),
        "market_gap": _finite_or_zero(market_gap),
    }
    if extra_features is not None:
        for k, v in extra_features.items():
            base_map[k] = _finite_or_zero(v)
    return base_map


def _feature_matrix_from_map_rows(
    rows: Sequence[Mapping[str, float]],
    feature_names: Sequence[str],
) -> np.ndarray:
    """Convert a sequence of feature maps into a dense matrix."""
    if len(rows) == 0:
        return np.empty((0, len(feature_names)), dtype=float)
    X = np.asarray(
        [
            [_finite_or_zero(row.get(name, 0.0)) for name in feature_names]
            for row in rows
        ],
        dtype=float,
    )
    if X.ndim != 2:
        raise ValueError("Feature matrix must be 2D")
    return X


def _prepare_standardization(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize features using fit-window local mean/std statistics."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array")
    if X.shape[0] == 0:
        raise ValueError("Cannot standardize an empty matrix")

    n_features = X.shape[1]
    means = np.zeros(n_features, dtype=float)
    scales = np.ones(n_features, dtype=float)
    X_filled = X.copy()

    for j in range(n_features):
        col = X[:, j]
        finite = np.isfinite(col)
        if np.any(finite):
            vals = col[finite]
            means[j] = float(vals.mean())
            std = float(vals.std(ddof=0))
            scales[j] = std if std > 1e-12 else 1.0
            X_filled[~finite, j] = means[j]
        else:
            means[j] = 0.0
            scales[j] = 1.0
            X_filled[:, j] = 0.0

    X_std = (X_filled - means) / scales
    return X_std, means, scales


def _fit_logistic_regression_theta(
    X_std: np.ndarray,
    y: np.ndarray,
    *,
    l2: float,
    l1_ratio: float,
    max_iter: int,
    initial_theta: np.ndarray | None = None,
) -> np.ndarray:
    """Fit logistic regression parameters with Ridge or ElasticNet penalty.

    The penalty is convex and deterministic; the smooth approximation keeps the
    objective differentiable for L-BFGS-B.
    """
    n_samples, n_features = X_std.shape
    if initial_theta is None:
        theta0 = np.zeros(n_features + 1, dtype=float)
    else:
        theta0 = np.asarray(initial_theta, dtype=float).copy()
        if theta0.shape != (n_features + 1,):
            theta0 = np.zeros(n_features + 1, dtype=float) # theta0 shape is (n_features + 1)  

    l2 = float(l2)
    l1_ratio = float(l1_ratio)
    l1_weight = l2 * l1_ratio
    ridge_weight = l2 * (1.0 - l1_ratio)
    y = np.asarray(y, dtype=float)

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        intercept = float(theta[0])
        beta = np.asarray(theta[1:], dtype=float)
        pred_z = intercept + X_std @ beta
        
        # Binary Cross-Entropy / Log-Loss
        loss = -float(np.sum(y * log_expit(pred_z) + (1.0 - y) * log_expit(-pred_z)))
        
        # Penalties
        loss += 0.5 * ridge_weight * float(np.dot(beta, beta))
        loss += l1_weight * float(np.sum(np.sqrt(beta * beta + _STACKING_L1_SMOOTH_EPS)))

        # Gradient
        p = expit(pred_z)
        resid = p - y

        grad_intercept = float(np.sum(resid))
        grad_beta = X_std.T @ resid
        grad_beta = grad_beta + ridge_weight * beta
        grad_beta = grad_beta + l1_weight * (beta / np.sqrt(beta * beta + _STACKING_L1_SMOOTH_EPS))
        
        grad = np.concatenate(([grad_intercept], np.asarray(grad_beta, dtype=float)))
        return (loss, grad)

    res = minimize(
        fun=lambda theta: objective(theta)[0],
        x0=theta0,
        jac=lambda theta: objective(theta)[1],
        method="L-BFGS-B",
        options={"maxiter": int(max_iter)},
    )
    if not res.success:
        raise RuntimeError(f"Logistic regression fit failed: {res.message}")
    return np.asarray(res.x, dtype=float)


def fit_stacking_model(
    X: np.ndarray,
    y: np.ndarray,
    *,
    feature_names: Sequence[str],
    model: StackingModel,
    l2: float,
    l1_ratio: float,
    max_iter: int,
    fitted_period: int,
    initial_params: StackingParams | None = None,
) -> StackingParams:
    """Fit a stacking model on historical feature rows and scores."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array")
    if y.ndim != 1:
        raise ValueError("y must be a 1D array")
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have the same number of rows")
    if X.shape[0] == 0:
        raise ValueError("Cannot fit stacking model on an empty dataset")
    if len(feature_names) != X.shape[1]:
        raise ValueError("feature_names must match X columns")

    X_std, means, scales = _prepare_standardization(X)
    y_clipped = np.clip(y, STACKING_TARGET_EPS, 1.0 - STACKING_TARGET_EPS)

    if model == "ridge":
        theta = _fit_logistic_regression_theta(
            X_std,
            y_clipped,
            l2=float(l2),
            l1_ratio=0.0,
            max_iter=int(max_iter),
        )
        intercept = float(theta[0])
        coef = np.asarray(theta[1:], dtype=float)
        return StackingParams(
            model=model,
            feature_names=tuple(feature_names),
            feature_means=np.asarray(means, dtype=float),
            feature_scales=np.asarray(scales, dtype=float),
            intercept=intercept,
            coef=coef,
            n_fit=int(X.shape[0]),
            fitted_period=int(fitted_period),
            l2=float(l2),
            l1_ratio=float(l1_ratio),
        )

    if model == "elastic_net":
        initial_theta = None
        if initial_params is not None and tuple(initial_params.feature_names) == tuple(feature_names):
            initial_theta = np.concatenate(([float(initial_params.intercept)], np.asarray(initial_params.coef, dtype=float)))
        theta = _fit_logistic_regression_theta(
            X_std,
            y_clipped,
            l2=float(l2),
            l1_ratio=float(l1_ratio),
            max_iter=int(max_iter),
            initial_theta=initial_theta,
        )
        intercept = float(theta[0])
        coef = np.asarray(theta[1:], dtype=float)
        return StackingParams(
            model=model,
            feature_names=tuple(feature_names),
            feature_means=np.asarray(means, dtype=float),
            feature_scales=np.asarray(scales, dtype=float),
            intercept=intercept,
            coef=coef,
            n_fit=int(X.shape[0]),
            fitted_period=int(fitted_period),
            l2=float(l2),
            l1_ratio=float(l1_ratio),
        )

    if model == "gbdt":
        try:
            sklearn_ensemble = importlib.import_module("sklearn.ensemble")
            HistGradientBoostingRegressor = getattr(sklearn_ensemble, "HistGradientBoostingRegressor")
        except Exception as exc:  # pragma: no cover - dependency-gated path
            raise ImportError(
                "stacking_model='gbdt' requires the optional 'ml' extra with scikit-learn installed"
            ) from exc

        estimator = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.05,
            max_depth=3,
            max_iter=int(max_iter),
            l2_regularization=float(l2),
            early_stopping=False,
            random_state=0,
        )
        estimator.fit(X_std, y_clipped)
        return StackingParams(
            model=model,
            feature_names=tuple(feature_names),
            feature_means=np.asarray(means, dtype=float),
            feature_scales=np.asarray(scales, dtype=float),
            intercept=0.0,
            coef=np.zeros(X.shape[1], dtype=float),
            n_fit=int(X.shape[0]),
            fitted_period=int(fitted_period),
            l2=float(l2),
            l1_ratio=float(l1_ratio),
            gbdt_model=estimator,
        )

    raise ValueError(f"Unsupported stacking model: {model!r}")


def vectorize_stacking_features(
    feature_map: Mapping[str, float],
    params: StackingParams,
) -> np.ndarray:
    """Convert a feature map into a standardized feature vector."""
    feature_names = tuple(params.feature_names)
    raw = np.asarray([_finite_or_zero(feature_map.get(name, 0.0)) for name in feature_names], dtype=float)
    means = np.asarray(params.feature_means, dtype=float)
    scales = np.asarray(params.feature_scales, dtype=float)
    if raw.shape != means.shape or raw.shape != scales.shape:
        raise ValueError("Feature vector does not match fitted parameter shape")
    return (raw - means) / scales


def predict_stacked_home_E(
    feature_map: Mapping[str, float],
    params: StackingParams,
) -> float:
    """Predict the stacked scalar expected score for a single match."""
    X = vectorize_stacking_features(feature_map, params)
    if params.model == "gbdt":
        if params.gbdt_model is None:
            raise RuntimeError("GBDT stacking params are missing the fitted estimator")
        p = float(np.asarray(params.gbdt_model.predict(X.reshape(1, -1)), dtype=float)[0])
    else:
        z = float(params.intercept + float(np.dot(params.coef, X)))
        p = float(expit(z))
    return float(clip_prob(p, eps=float(params.target_eps)))


def build_stacking_history_arrays(
    history: Sequence[tuple[int, Mapping[str, float], float]],
    *,
    current_period: int,
    feature_names: Sequence[str],
    refit_mode: str,
    window_periods: int | None,
    min_matches: int,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Convert stacked history to fit arrays for a given period.

    History rows are tuples of ``(period_index, feature_map, S_home)``.
    """
    if len(history) == 0:
        return None

    rows = [row for row in history if int(row[0]) < int(current_period)]
    if refit_mode == "rolling":
        if window_periods is None:
            raise ValueError("window_periods is required for rolling refits")
        min_period = int(current_period) - int(window_periods)
        rows = [row for row in rows if int(row[0]) >= min_period]

    if len(rows) < int(min_matches):
        return None

    feature_rows = [row[1] for row in rows]
    X = _feature_matrix_from_map_rows(feature_rows, feature_names)
    y = np.asarray([float(row[2]) for row in rows], dtype=float)
    if X.shape[0] != y.shape[0]:
        raise ValueError("stacking history feature rows and outcomes are misaligned")
    return (X, y, int(len(rows)))


def stacking_model_summary(params: StackingParams) -> dict[str, Any]:
    """Compact, serializable summary for diagnostics and artifacts."""
    summary: dict[str, Any] = {
        "model": params.model,
        "n_fit": int(params.n_fit),
        "fitted_period": int(params.fitted_period),
        "feature_names": list(params.feature_names),
        "l2": float(params.l2),
        "l1_ratio": float(params.l1_ratio),
    }
    if params.model == "gbdt" and params.gbdt_model is not None:
        summary["gbdt_params"] = params.gbdt_model.get_params(deep=False)
    else:
        summary["intercept"] = float(params.intercept)
        summary["coef"] = [float(v) for v in np.asarray(params.coef, dtype=float)]
    return summary
