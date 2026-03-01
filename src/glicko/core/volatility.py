"""Glicko-2 volatility solver (Illinois / regula falsi).

Implements the canonical Glicko-2 volatility update (spec §6.6).

This module is pure and does not mutate any state.
"""

from __future__ import annotations

import logging
import math
from typing import Literal


logger = logging.getLogger(__name__)


VolatilityFailPolicy = Literal["raise", "keep_sigma"]


def _f(
	*,
	x: float,
	phi: float,
	v: float,
	delta: float,
	a: float,
	tau: float,
) -> float:
	"""The Glicko-2 objective function f(x) (spec §6.6)."""
	# f(x) = e^x (Δ^2 - φ^2 - v - e^x) / (2 (φ^2 + v + e^x)^2) - (x-a)/τ^2
	ex = math.exp(x)
	phi2 = phi * phi
	numer = ex * (delta * delta - phi2 - v - ex)
	denom = 2.0 * (phi2 + v + ex) ** 2
	return (numer / denom) - ((x - a) / (tau * tau))


def solve_sigma_prime(
	*,
	sigma: float,
	phi: float,
	v: float,
	delta: float,
	tau: float,
	epsilon: float,
	max_iter: int,
	fail_policy: VolatilityFailPolicy,
) -> float:
	"""Solve for updated volatility σ' using Illinois / regula falsi.

	Args:
		sigma: current volatility σ (>0)
		phi: current deviation φ (internal scale)
		v: estimated variance v (>0)
		delta: Δ (internal scale)
		tau: system parameter τ (>0)
		epsilon: convergence threshold on bracket width
		max_iter: maximum iterations
		fail_policy: "raise" or "keep_sigma"

	Returns:
		σ' (>0)
	"""
	sigma = float(sigma)
	phi = float(phi)
	v = float(v)
	delta = float(delta)
	tau = float(tau)
	epsilon = float(epsilon)
	max_iter = int(max_iter)

	if not (sigma > 0.0 and math.isfinite(sigma)):
		raise ValueError(f"sigma must be finite and > 0, got {sigma!r}")
	if not (tau > 0.0 and math.isfinite(tau)):
		raise ValueError(f"tau must be finite and > 0, got {tau!r}")
	if not (epsilon > 0.0 and math.isfinite(epsilon)):
		raise ValueError(f"epsilon must be finite and > 0, got {epsilon!r}")
	if not (v > 0.0 and math.isfinite(v)):
		raise ValueError(f"v must be finite and > 0, got {v!r}")
	if max_iter <= 0:
		raise ValueError(f"max_iter must be > 0, got {max_iter!r}")
	if fail_policy not in ("raise", "keep_sigma"):
		raise ValueError(f"fail_policy must be 'raise'|'keep_sigma', got {fail_policy!r}")

	# Canonical initial point.
	a = math.log(sigma * sigma)
	A = a

	# Bracketing (spec §6.6).
	if delta * delta > (phi * phi + v):
		B = math.log(delta * delta - phi * phi - v)
	else:
		# Canonical Glicko-2 (spec §6.6): step down until f(B) becomes non-negative.
		# This produces a bracket for the root with the initial A=a.
		k = 1
		B = a - k * tau
		while _f(x=B, phi=phi, v=v, delta=delta, a=a, tau=tau) < 0.0 and k < 1000:
			k += 1
			B = a - k * tau
		if k >= 1000:
			# Extremely unlikely; treat as failure.
			msg = "Failed to bracket volatility root (k exceeded limit)."
			if fail_policy == "raise":
				raise RuntimeError(msg)
			logger.warning("%s Keeping sigma.", msg)
			return sigma

	fA = _f(x=A, phi=phi, v=v, delta=delta, a=a, tau=tau)
	fB = _f(x=B, phi=phi, v=v, delta=delta, a=a, tau=tau)

	# Illinois / regula falsi iterations.
	for _ in range(max_iter):
		if abs(B - A) <= epsilon:
			return math.exp(A / 2.0)
		if fB == fA:
			# Prevent division-by-zero; treat as converged-ish.
			return math.exp(A / 2.0)

		# Regula falsi interpolation.
		C = A + (A - B) * fA / (fB - fA)
		fC = _f(x=C, phi=phi, v=v, delta=delta, a=a, tau=tau)

		# Update bracket with Illinois modification.
		if fC * fB < 0.0:
			A = B
			fA = fB
		else:
			fA = fA / 2.0
		B = C
		fB = fC

	# Not converged.
	msg = (
		"Volatility solver did not converge "
		f"after {max_iter} iterations (|B-A|={abs(B-A):.3e})."
	)
	if fail_policy == "raise":
		raise RuntimeError(msg)
	logger.warning("%s Returning original sigma=%s", msg, sigma)
	return sigma
