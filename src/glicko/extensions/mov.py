"""Extension: margin-of-victory (MOV) update score mapping.

Spec: `Specification.md` V2 §15.

This extension affects **rating updates only** (post-match). Evaluation should
still use the discrete outcome S ∈ {0, 0.5, 1}.
"""

from __future__ import annotations

import math


def _validated_lambda(lambda_: float) -> float:
	lam = float(lambda_)
	if not (math.isfinite(lam) and lam > 0.0):
		raise ValueError(f"lambda_ must be finite and > 0, got {lambda_!r}")
	return lam


def mov_margin_scale(goal_diff: int, lambda_: float) -> float:
	"""Return the surprise-adjusted MOV margin scale in [0, 1)."""
	lam = _validated_lambda(lambda_)
	return math.tanh(0.5 * lam * abs(int(goal_diff)))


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
	lam = _validated_lambda(lambda_)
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


def mov_S_tilde_surprise_adjusted(
	*,
	S_home: float,
	home_E_neutral: float,
	home_goals: int,
	away_goals: int,
	lambda_: float,
) -> tuple[float, float]:
	"""Return surprise-adjusted MOV score and its margin scale.

	This model uses a neutral-venue pre-match expected score anchor:

		S~ = E0 + m * (S - E0),  where m = tanh(lambda * |delta| / 2)

	Draws remain fixed at 0.5 because there is no margin signal to exploit.
	"""
	delta = int(home_goals) - int(away_goals)
	if delta == 0:
		return 0.5, 0.0

	m = mov_margin_scale(delta, lambda_)
	s = float(S_home)
	e0 = float(home_E_neutral)
	return e0 + m * (s - e0), m
