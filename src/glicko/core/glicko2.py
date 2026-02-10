"""Glicko-2 rating engine (spec-aligned).

Implements `Specification.md` §6.

This module is intentionally pure:
- It does not manage rating periods or chronology.
- It does not mutate registry state.

Callers are responsible for:
- Snapshot semantics (compute all game lists from pre-period ratings).
- Applying updates simultaneously to all entities.
"""

from __future__ import annotations

import math
from typing import Literal

from glicko.core.volatility import solve_sigma_prime
from glicko.types import EntityState, Game


VolatilityFailPolicy = Literal["raise", "keep_sigma"]


def to_mu_phi(R: float, RD: float, s: float) -> tuple[float, float]:
	"""Convert external (R, RD) to internal (mu, phi).

	Spec (§6.2):
		mu = (R - 1500) / s
		phi = RD / s
	"""
	R = float(R)
	RD = float(RD)
	s = float(s)
	return ((R - 1500.0) / s, RD / s)


def to_R_RD(mu: float, phi: float, s: float) -> tuple[float, float]:
	"""Convert internal (mu, phi) to external (R, RD).

	Spec (§6.2):
		R = 1500 + s*mu
		RD = s*phi
	"""
	mu = float(mu)
	phi = float(phi)
	s = float(s)
	return (1500.0 + s * mu, s * phi)


def g_phi(phi_j: float) -> float:
	"""Glicko-2 g(phi_j) helper (spec §6.3)."""
	phi_j = float(phi_j)
	return 1.0 / math.sqrt(1.0 + (3.0 * phi_j * phi_j) / (math.pi * math.pi))


def E_glicko2(mu_i: float, mu_j: float, phi_j: float) -> float:
	"""Glicko-2 expected score for i vs j (spec §6.3)."""
	mu_i = float(mu_i)
	mu_j = float(mu_j)
	g = g_phi(phi_j)
	return 1.0 / (1.0 + math.exp(-g * (mu_i - mu_j)))


def compute_v(mu_i: float, games_internal: list[tuple[float, float, float, float]]) -> float:
	"""Compute v (variance) for a set of games (spec §6.4).

	`games_internal` rows are (mu_j, phi_j, S, w).
	Weighting requirement: multiply each opponent contribution by w.
	"""
	mu_i = float(mu_i)
	sum_term = 0.0
	for mu_j, phi_j, _S, w in games_internal:
		w = float(w)
		if w == 0.0:
			continue
		g = g_phi(phi_j)
		E = E_glicko2(mu_i, mu_j, phi_j)
		sum_term += w * (g * g) * E * (1.0 - E)
	if sum_term <= 0.0:
		raise ValueError("compute_v: non-positive denominator (check weights/games)")
	return 1.0 / sum_term


def compute_delta(mu_i: float, v: float, games_internal: list[tuple[float, float, float, float]]) -> float:
	"""Compute Δ for a set of games (spec §6.5).

	`games_internal` rows are (mu_j, phi_j, S, w).
	Weighting requirement: multiply each opponent contribution by w.
	"""
	mu_i = float(mu_i)
	v = float(v)
	sum_term = 0.0
	for mu_j, phi_j, S, w in games_internal:
		w = float(w)
		if w == 0.0:
			continue
		g = g_phi(phi_j)
		E = E_glicko2(mu_i, mu_j, phi_j)
		sum_term += w * g * (float(S) - E)
	return v * sum_term


def glicko2_period_update(
	self_state: EntityState,
	games: list[Game],
	*,
	s: float,
	tau: float,
	epsilon: float,
	max_iter: int,
	fail_policy: VolatilityFailPolicy,
	current_period: int,
) -> tuple[float, float, float]:
	"""Compute a single Glicko-2 rating-period update for one entity.

	Implements spec (§6.4-§6.7) with weighting (spec §2.4) and inactivity
	closed-form growth.

	Important: This function expects `games` to be built from a *pre-period*
	snapshot of opponents.

	Args:
		self_state: pre-period state
		games: list of games in this rating period
		s: scale constant (usually 173.7178)
		tau, epsilon, max_iter: volatility solver settings
		fail_policy: solver failure policy
		current_period: current period index

	Returns:
		(R_new, RD_new, sigma_new)
	"""
	mu, phi = to_mu_phi(self_state.R, self_state.RD, s)
	sigma = float(self_state.sigma)

	# Closed-form inactivity growth count (Δt). We treat this as the number of
	# rating periods elapsed since the last activity period.
	#
	# NOTE: Correct behavior depends on the orchestrator setting `last_active_period`.
	# With standard period-loop usage, consecutive periods imply dt == 1.
	dt = int(current_period) - int(self_state.last_active_period)
	if dt < 0:
		dt = 0

	# If no games: only uncertainty growth applies (spec §6.7).
	if len(games) == 0:
		phi_star = math.sqrt(phi * phi + float(dt) * (sigma * sigma))
		R_new, RD_new = to_R_RD(mu, phi_star, s)
		return (float(R_new), float(RD_new), sigma)

	# Convert games to internal scale.
	games_internal: list[tuple[float, float, float, float]] = []
	for g in games:
		mu_j, phi_j = to_mu_phi(g.opp_R, g.opp_RD, s)
		games_internal.append((mu_j, phi_j, float(g.S), float(g.weight)))

	# Step 1/2: compute v and Δ.
	v = compute_v(mu, games_internal)
	delta = compute_delta(mu, v, games_internal)

	# Step 3: volatility update.
	sigma_prime = solve_sigma_prime(
		sigma=sigma,
		phi=phi,
		v=v,
		delta=delta,
		tau=tau,
		epsilon=epsilon,
		max_iter=max_iter,
		fail_policy=fail_policy,
	)

	# Step 4: deviation growth. If the entity was inactive for multiple periods
	# since the last activity, incorporate dt (spec §6.7 + implementation plan).
	phi_star = math.sqrt(phi * phi + float(dt) * (sigma_prime * sigma_prime))

	# Step 5: final updates.
	phi_prime = 1.0 / math.sqrt((1.0 / (phi_star * phi_star)) + (1.0 / v))

	sum_term = 0.0
	for mu_j, phi_j, S, w in games_internal:
		if w == 0.0:
			continue
		sum_term += w * g_phi(phi_j) * (S - E_glicko2(mu, mu_j, phi_j))

	mu_prime = mu + (phi_prime * phi_prime) * sum_term

	R_new, RD_new = to_R_RD(mu_prime, phi_prime, s)
	return (float(R_new), float(RD_new), float(sigma_prime))
