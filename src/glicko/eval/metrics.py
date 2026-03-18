"""Evaluation metrics.

Implements `Specification.md` §10.2 and `implementationplan.md` §11.

Primary required metric:
- Brier score on expected score E (football outcomes with draws).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from glicko.extensions.draw_model import MIN_PROB, outcome_to_ordinal, ranked_probability_score_1x2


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
	# Clamp only for binning / display; do not clamp inside the rating update.
	df["home_E"] = df["home_E"].astype(float).clip(0.0, 1.0)
	# Use inclusive bins on [0,1].
	bin_edges = np.linspace(0.0, 1.0, bins + 1)
	df["bin"] = pd.cut(df["home_E"], bins=bin_edges, include_lowest=True)

	agg = (
		df.groupby("bin", observed=False)
		.agg(n=("home_E", "size"), mean_E=("home_E", "mean"), mean_S=("S_home", "mean"))
		.reset_index()
	)
	# Per-bin Brier (expected-score Brier).
	# Compute on the original rows then aggregate.
	df["sq_err"] = (df["S_home"].astype(float) - df["home_E"].astype(float)) ** 2
	brier_by_bin = df.groupby("bin", observed=False)["sq_err"].mean().rename("brier").reset_index()
	agg = agg.merge(brier_by_bin, on="bin", how="left")
	return agg


def multiclass_log_loss_1x2(
	S_home: np.ndarray,
	p_home: np.ndarray,
	p_draw: np.ndarray,
	p_away: np.ndarray,
	*,
	min_prob: float = MIN_PROB,
) -> float:
	"""Multiclass log loss for home/draw/away predictions."""
	y = outcome_to_ordinal(S_home)
	pH = np.asarray(p_home, dtype=float)
	pD = np.asarray(p_draw, dtype=float)
	pA = np.asarray(p_away, dtype=float)
	y_arr = np.asarray(y, dtype=int)
	if y_arr.shape != pH.shape or y_arr.shape != pD.shape or y_arr.shape != pA.shape:
		raise ValueError("All inputs must have the same shape")
	if y_arr.size == 0:
		return float("nan")

	probs = np.stack(
		[
			np.clip(pA, min_prob, 1.0),
			np.clip(pD, min_prob, 1.0),
			np.clip(pH, min_prob, 1.0),
		],
		axis=1,
	)
	return float(-np.mean(np.log(probs[np.arange(y_arr.size), y_arr])))


def ranked_probability_score(
	S_home: np.ndarray,
	p_home: np.ndarray,
	p_draw: np.ndarray,
	p_away: np.ndarray,
) -> float:
	"""Ranked Probability Score for away/draw/home ordered outcomes."""
	y = outcome_to_ordinal(S_home)
	return float(ranked_probability_score_1x2(y, p_home, p_draw, p_away))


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
		return pd.DataFrame(columns=["bin", "n", "mean_p", "observed_rate", "brier"])

	prob = df[prob_col].astype(float).clip(0.0, 1.0)
	if outcome == "home":
		actual = np.isclose(df["S_home"].astype(float), 1.0).astype(float)
	elif outcome == "draw":
		actual = np.isclose(df["S_home"].astype(float), 0.5).astype(float)
	else:
		actual = np.isclose(df["S_home"].astype(float), 0.0).astype(float)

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
