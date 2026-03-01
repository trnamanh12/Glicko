"""Extension: margin-of-victory (MOV) update score mapping.

Spec: `Specification.md` V2 §15.

This extension affects **rating updates only** (post-match). Evaluation should
still use the discrete outcome S ∈ {0, 0.5, 1}.
"""

from __future__ import annotations

import math


def mov_S_tilde(home_goals: int, away_goals: int, lambda_: float) -> float:
	"""Continuous MOV score mapping.

	Implements:
		S~ = 1 / (1 + exp(-lambda * (home_goals - away_goals)))

	Properties:
	- Draw (δ=0) => 0.5
	- Large wins/losses saturate toward 1/0.

	Args:
		home_goals: home goals (>=0)
		away_goals: away goals (>=0)
		lambda_: margin sensitivity (>0)
	"""
	lam = float(lambda_)
	if not (math.isfinite(lam) and lam > 0.0):
		raise ValueError(f"lambda_ must be finite and > 0, got {lambda_!r}")
	delta = int(home_goals) - int(away_goals)
	# exp overflow-safe logistic:
	# for large positive x, exp(-x) -> 0; for large negative x, exp(-x) -> inf.
	x = lam * float(delta)
	if x >= 0:
		z = math.exp(-x)
		return 1.0 / (1.0 + z)
	# x < 0
	z = math.exp(x)
	return z / (1.0 + z)
