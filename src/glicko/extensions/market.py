"""Extension: betting market benchmark.

Spec: `Specification.md` V2 (market benchmark) and `implementationplan.md` §13.2.

This is a **prediction-time benchmark** only; it must not affect rating updates.

The dataset contains bookmaker odds columns such as (only use the following columns because the others have many missing values):
	B365H, B365D, B365A
	WHH, WHD, WHA
	VCH, VCD, VCA

We convert odds to an implied probability triple, remove the overround by
normalizing, and average across the configured bookmakers.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def odds_to_probs(odds_H: float, odds_D: float, odds_A: float) -> tuple[float, float, float]:
	"""Convert 1X2 decimal odds to probabilities with overround normalization.

	Args:
		odds_H, odds_D, odds_A: decimal odds (>0)

	Returns:
		(pH, pD, pA) that sum to 1.

	Raises:
		ValueError if any odds are non-finite or <= 0.
	"""
	H = float(odds_H)
	D = float(odds_D)
	A = float(odds_A)
	for name, val in (('H', H), ('D', D), ('A', A)):
		if not (math.isfinite(val) and val > 0.0):
			raise ValueError(f"odds_{name} must be finite and > 0, got {val!r}")
	impH = 1.0 / H # Implied probability before normalization.
	impD = 1.0 / D
	impA = 1.0 / A
	s = impH + impD + impA
	if not (s > 0.0 and math.isfinite(s)):
		raise ValueError("Invalid implied probability sum")
	return (impH / s, impD / s, impA / s)


def consensus_market_probs(
	row: pd.Series,
	bookmakers: list[str] | tuple[str, ...],
) -> tuple[float, float, float]:
	"""Compute consensus market probabilities for a match row.

	Args:
		row: match row containing bookmaker odds columns
		bookmakers: list of bookmaker prefixes (e.g., ["B365","WH","VC"])

	Returns:
		(pH, pD, pA) if any bookmaker odds are available; otherwise (nan, nan, nan).
	"""
	ps: list[tuple[float, float, float]] = []
	for bk in bookmakers:
		cH = f"{bk}H"
		cD = f"{bk}D"
		cA = f"{bk}A"
		if cH not in row or cD not in row or cA not in row:
			continue
		oH, oD, oA = row[cH], row[cD], row[cA]
		if pd.isna(oH) or pd.isna(oD) or pd.isna(oA):
			continue
		try:
			ps.append(odds_to_probs(float(oH), float(oD), float(oA)))
		except Exception:
			# Skip malformed bookmaker rows; consensus should be robust.
			continue

	if not ps:
		return (float("nan"), float("nan"), float("nan"))

	arr = np.asarray(ps, dtype=float)
	mean = arr.mean(axis=0)
	# Numerical safety: renormalize.
	s = float(mean.sum())
	if not (math.isfinite(s) and s > 0.0):
		return (float("nan"), float("nan"), float("nan"))
	mean = mean / s
	return (float(mean[0]), float(mean[1]), float(mean[2]))


def market_expected_score(pH: float, pD: float) -> float:
	"""Convert market (pH, pD, pA) into expected score E[S_home]."""
	pH = float(pH)
	pD = float(pD)
	if not (math.isfinite(pH) and math.isfinite(pD)):
		return float("nan")
	return pH + 0.5 * pD
