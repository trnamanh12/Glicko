"""Evaluation metrics.

Implements `Specification.md` §10.2 and `implementationplan.md` §11.

Primary required metric:
- Brier score on expected score E (football outcomes with draws).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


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

