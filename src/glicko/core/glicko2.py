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

from glicko.config import LinkFunction
from glicko.core.link import g_phi_logistic, glicko2_expected_score, glicko2_link_terms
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
	return float(g_phi_logistic(phi_j))


def E_glicko2(mu_i: float, mu_j: float, phi_j: float) -> float:
	"""Glicko-2 expected score for i vs j (spec §6.3)."""
	return float(glicko2_expected_score(mu_i, mu_j, phi_j))


def compute_v(
	mu_i: float,
	games_internal: list[tuple[float, float, float, float]],
	*,
	link_function: LinkFunction = "logistic",
	student_t_nu: float = 7.0,
) -> float:
	"""Compute v (variance) for a set of games.

	`games_internal` rows are (mu_j, phi_j, S, w).
	Weighting requirement: multiply each opponent contribution by w.
	"""
	mu_i = float(mu_i)
	sum_term = 0.0
	for mu_j, phi_j, _S, w in games_internal:
		w = float(w)
		if w == 0.0:
			continue
		terms = glicko2_link_terms(
			mu_i,
			mu_j,
			phi_j,
			link_function=link_function,
			student_t_nu=student_t_nu,
		)
		sum_term += w * (terms.g * terms.g) * terms.fisher_info
	if sum_term <= 0.0:
		raise ValueError("compute_v: non-positive denominator (check weights/games)")
	return 1.0 / sum_term


def compute_score_sum(
	mu_i: float,
	games_internal: list[tuple[float, float, float, float]],
	*,
	link_function: LinkFunction = "logistic",
	student_t_nu: float = 7.0,
) -> float:
	"""Compute the shared score sum used in both Δ and the final μ' update."""
	mu_i = float(mu_i)
	sum_term = 0.0
	for mu_j, phi_j, S, w in games_internal:
		w = float(w)
		if w == 0.0:
			continue
		terms = glicko2_link_terms(
			mu_i,
			mu_j,
			phi_j,
			link_function=link_function,
			student_t_nu=student_t_nu,
		)
		sum_term += w * terms.score_multiplier * (float(S) - terms.E)
	return float(sum_term)


def compute_delta(
	mu_i: float,
	v: float,
	games_internal: list[tuple[float, float, float, float]],
	*,
	link_function: LinkFunction = "logistic",
	student_t_nu: float = 7.0,
) -> float:
	"""Compute Δ for a set of games.

	`games_internal` rows are (mu_j, phi_j, S, w).
	Weighting requirement: multiply each opponent contribution by w.
	"""
	mu_i = float(mu_i)
	v = float(v)
	return float(
		v
		* compute_score_sum(
			mu_i,
			games_internal,
			link_function=link_function,
			student_t_nu=student_t_nu,
		)
	)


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
	inactivity_dt: float | None = None,
	link_function: LinkFunction = "logistic",
	student_t_nu: float = 7.0,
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
		inactivity_dt: optional pre-computed inactivity growth count; if omitted,
			fall back to elapsed rating periods via `last_active_period`
		link_function: paired-comparison link for Glicko-2
		student_t_nu: degrees of freedom when using the Student-t link

	Returns:
		(R_new, RD_new, sigma_new)
	"""
	mu, phi = to_mu_phi(self_state.R, self_state.RD, s)
	sigma = float(self_state.sigma)

	# Closed-form inactivity growth count (Δt). The orchestrator may supply a
	# non-integer elapsed-time mapping (e.g. day-based / break-aware growth).
	if inactivity_dt is None:
		dt = float(int(current_period) - int(self_state.last_active_period))
	else:
		dt = float(inactivity_dt)
	if dt < 0.0:
		dt = 0.0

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
	v = compute_v(
		mu,
		games_internal,
		link_function=link_function,
		student_t_nu=student_t_nu,
	)
	score_sum = compute_score_sum(
		mu,
		games_internal,
		link_function=link_function,
		student_t_nu=student_t_nu,
	)
	delta = v * score_sum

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
	mu_prime = mu + (phi_prime * phi_prime) * score_sum

	R_new, RD_new = to_R_RD(mu_prime, phi_prime, s)
	return (float(R_new), float(RD_new), float(sigma_prime))
