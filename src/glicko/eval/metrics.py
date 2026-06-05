"""Evaluation metrics. Spec 10.2

Metrics: brier_score, multiclass_log_loss_1x2, ranked_probability_score
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from glicko.extensions.draw_model import MIN_PROB, outcome_to_ordinal


_EXPECTED_CALIBRATION_COLUMNS = ["bin", "n", "mean_E", "mean_S", "brier"]
_OUTCOME_CALIBRATION_COLUMNS = ["bin", "n", "mean_p", "observed_rate", "brier"]


def _empty_expected_calibration_table() -> pd.DataFrame:
    return pd.DataFrame(columns=_EXPECTED_CALIBRATION_COLUMNS)


def _empty_outcome_calibration_table() -> pd.DataFrame:
    return pd.DataFrame(columns=_OUTCOME_CALIBRATION_COLUMNS)


def _prepare_probabilities_1x2(
    p_home: np.ndarray,
    p_draw: np.ndarray,
    p_away: np.ndarray,
    *,
    min_prob: float = MIN_PROB,
) -> np.ndarray:
    """Validate, clip, and renormalize away/draw/home probabilities."""
    pH = np.asarray(p_home, dtype=float)
    pD = np.asarray(p_draw, dtype=float)
    pA = np.asarray(p_away, dtype=float)
    if pH.shape != pD.shape or pH.shape != pA.shape:
        raise ValueError("All 1X2 probability inputs must have the same shape")
    if pH.size == 0:
        return np.empty((0, 3), dtype=float)

    eps = float(min_prob)
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"min_prob must be finite and > 0, got {min_prob!r}")

    probs = np.stack([pA, pD, pH], axis=1)
    if not np.isfinite(probs).all():
        raise ValueError("1X2 probabilities must be finite")

    row_sums = probs.sum(axis=1)
    if not np.isfinite(row_sums).all() or np.any(row_sums <= 0.0):
        raise ValueError("1X2 probability rows must have finite positive sums before renormalization")

    probs = np.clip(probs, eps, 1.0)
    clipped_sums = probs.sum(axis=1, keepdims=True)
    if not np.isfinite(clipped_sums).all() or np.any(clipped_sums <= 0.0):
        raise ValueError("1X2 probability rows must have finite positive sums after clipping")

    return probs / clipped_sums


def multiclass_log_loss_1x2_losses(
    S_home: np.ndarray,
    p_home: np.ndarray,
    p_draw: np.ndarray,
    p_away: np.ndarray,
    *,
    min_prob: float = MIN_PROB,
) -> np.ndarray:
    """Return row-wise multiclass log-loss values for away/draw/home predictions."""
    y_arr = np.asarray(outcome_to_ordinal(S_home), dtype=int)
    probs = _prepare_probabilities_1x2(p_home, p_draw, p_away, min_prob=min_prob)
    if y_arr.shape != (probs.shape[0],):
        raise ValueError("S_home and 1X2 probabilities must have the same shape")
    if y_arr.size == 0:
        return np.asarray([], dtype=float)
    return -np.log(probs[np.arange(y_arr.size), y_arr]) 


def ranked_probability_score_losses_1x2(
    S_home: np.ndarray,
    p_home: np.ndarray,
    p_draw: np.ndarray,
    p_away: np.ndarray,
    *,
    min_prob: float = MIN_PROB,
) -> np.ndarray:
    """Return row-wise RPS values for away/draw/home predictions."""
    y_arr = np.asarray(outcome_to_ordinal(S_home), dtype=int)
    probs = _prepare_probabilities_1x2(p_home, p_draw, p_away, min_prob=min_prob)
    if y_arr.shape != (probs.shape[0],):
        raise ValueError("S_home and 1X2 probabilities must have the same shape")
    if y_arr.size == 0:
        return np.asarray([], dtype=float)

    F1 = probs[:, 0]
    F2 = probs[:, 0] + probs[:, 1]
    O1 = (y_arr <= 0).astype(float)
    O2 = (y_arr <= 1).astype(float)
    return 0.5 * ((F1 - O1) ** 2 + (F2 - O2) ** 2)


def brier_score_expected(S: np.ndarray, E: np.ndarray) -> float:
    """Brier score on expected score.

    Spec (§10.2): average of (S_home - E)^2, where S_home ∈ {0, 0.5, 1}.

    Args:
        S: observed score array
        E: expected score array (predicted)
    """
    S_arr = np.asarray(S, dtype=float)
    E_arr = np.asarray(E, dtype=float)
    if S_arr.shape != E_arr.shape:
        raise ValueError(f"S and E must have the same shape, got {S_arr.shape} vs {E_arr.shape}")
    if S_arr.size == 0:
        return float("nan")
    if not np.isfinite(S_arr).all() or not np.isfinite(E_arr).all():
        raise ValueError("S and E must contain only finite values")

    valid_S = np.isclose(S_arr, 0.0) | np.isclose(S_arr, 0.5) | np.isclose(S_arr, 1.0)
    if not np.all(valid_S):
        raise ValueError("S_home must contain only 0.0, 0.5, or 1.0")
    if np.any((E_arr < 0.0) | (E_arr > 1.0)):
        raise ValueError("E must lie within [0, 1]")

    return float(np.mean((S_arr - E_arr) ** 2))


def calibration_table(pred_df: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Simple calibration summary for expected score predictions.

    This is optional but useful for diagnostics. It bins by predicted `home_E`.

    Required columns in pred_df:
        - home_E
        - S_home (actual)
    """
    if "home_E" not in pred_df.columns or "S_home" not in pred_df.columns:
        raise ValueError("pred_df must contain columns 'home_E' and 'S_home'")
    if bins <= 1:
        raise ValueError("bins must be > 1")

    df = pred_df[["home_E", "S_home"]].copy()
    df = df.dropna(subset=["home_E", "S_home"])
    if len(df) == 0:
        return _empty_expected_calibration_table()

    df["home_E"] = df["home_E"].astype(float)
    df["S_home"] = df["S_home"].astype(float)
    finite_mask = np.isfinite(df["home_E"]) & np.isfinite(df["S_home"])
    df = df.loc[finite_mask].copy()
    if len(df) == 0:
        return _empty_expected_calibration_table()

    df["home_E"] = df["home_E"].clip(0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, bins + 1)
    df["bin"] = pd.cut(df["home_E"], bins=bin_edges, include_lowest=True)

    agg = (
        df.groupby("bin", observed=False)
        .agg(n=("home_E", "size"), mean_E=("home_E", "mean"), mean_S=("S_home", "mean"))
        .reset_index()
    )
    df["sq_err"] = (df["S_home"] - df["home_E"]) ** 2
    brier_by_bin = df.groupby("bin", observed=False)["sq_err"].mean().rename("brier").reset_index()
    return agg.merge(brier_by_bin, on="bin", how="left")


def multiclass_log_loss_1x2(
    S_home: np.ndarray,
    p_home: np.ndarray,
    p_draw: np.ndarray,
    p_away: np.ndarray,
    *,
    min_prob: float = MIN_PROB,
) -> float:
    """Multiclass log loss for home/draw/away predictions."""
    losses = multiclass_log_loss_1x2_losses(
        S_home,
        p_home,
        p_draw,
        p_away,
        min_prob=min_prob,
    )
    if losses.size == 0:
        return float("nan")
    return float(losses.mean())


def ranked_probability_score(
    S_home: np.ndarray,
    p_home: np.ndarray,
    p_draw: np.ndarray,
    p_away: np.ndarray,
    *,
    min_prob: float = MIN_PROB,
) -> float:
    """Ranked Probability Score for away/draw/home ordered outcomes."""
    losses = ranked_probability_score_losses_1x2(
        S_home,
        p_home,
        p_draw,
        p_away,
        min_prob=min_prob,
    )
    if losses.size == 0:
        return float("nan")
    return float(losses.mean())


def accuracy_1x2(
    S_home: np.ndarray,
    p_home: np.ndarray,
    p_draw: np.ndarray,
    p_away: np.ndarray,
    *,
    min_prob: float = MIN_PROB,
) -> float:
    """Accuracy for away/draw/home ordered predictions."""
    y_arr = np.asarray(outcome_to_ordinal(S_home), dtype=int)
    probs = _prepare_probabilities_1x2(p_home, p_draw, p_away, min_prob=min_prob)
    if y_arr.shape != (probs.shape[0],):
        raise ValueError("S_home and 1X2 probabilities must have the same shape")
    if y_arr.size == 0:
        return float("nan")

    preds = np.argmax(probs, axis=1)
    return float(np.mean(preds == y_arr))


def outcome_calibration_table(
    pred_df: pd.DataFrame,
    *,
    prob_col: str,
    outcome: str,
    bins: int = 10,
) -> pd.DataFrame:
    """Calibration summary for a single 1X2 probability channel."""
    if prob_col not in pred_df.columns or "S_home" not in pred_df.columns:
        raise ValueError("pred_df must contain the requested prob_col and 'S_home'")
    if outcome not in ("home", "draw", "away"):
        raise ValueError("outcome must be one of 'home', 'draw', 'away'")
    if bins <= 1:
        raise ValueError("bins must be > 1")

    df = pred_df[[prob_col, "S_home"]].copy()
    df = df.dropna(subset=[prob_col, "S_home"])
    if len(df) == 0:
        return _empty_outcome_calibration_table()

    df[prob_col] = df[prob_col].astype(float)
    df["S_home"] = df["S_home"].astype(float)
    finite_mask = np.isfinite(df[prob_col]) & np.isfinite(df["S_home"])
    df = df.loc[finite_mask].copy()
    if len(df) == 0:
        return _empty_outcome_calibration_table()

    prob = df[prob_col].clip(0.0, 1.0)
    if outcome == "home":
        actual = np.isclose(df["S_home"], 1.0).astype(float)
    elif outcome == "draw":
        actual = np.isclose(df["S_home"], 0.5).astype(float)
    else:
        actual = np.isclose(df["S_home"], 0.0).astype(float)

    df["_prob"] = prob
    df["_actual"] = actual
    bin_edges = np.linspace(0.0, 1.0, bins + 1)
    df["bin"] = pd.cut(df["_prob"], bins=bin_edges, include_lowest=True)
    agg = (
        df.groupby("bin", observed=False)
        .agg(n=("_prob", "size"), mean_p=("_prob", "mean"), observed_rate=("_actual", "mean"))
        .reset_index()
    )
    df["_sq_err"] = (df["_prob"] - df["_actual"]) ** 2
    brier_by_bin = df.groupby("bin", observed=False)["_sq_err"].mean().rename("brier").reset_index()
    return agg.merge(brier_by_bin, on="bin", how="left")
