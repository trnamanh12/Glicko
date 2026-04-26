"""Glicko-1 rating engine (spec-aligned).

Implements `Specification.md` §5 and `implementationplan.md` §6.

This module is intentionally small and pure:
- It does not manage chronology or rating periods.
- It does not mutate registry state.

Callers (e.g., an orchestrator) are responsible for:
- Applying RD inflation for inactivity before period updates.
- Ensuring snapshot semantics (all expectations computed from pre-period state).
"""

from __future__ import annotations

import math

from glicko.types import EntityState, Game


def g_rd(rd_j: float, q: float) -> float:
	"""Glicko-1 g(RD_j) helper.

	Calculates: Spec (§5.2):
		g(RD_j) = 1 / sqrt(1 + 3*q^2*RD_j^2/pi^2)
	"""
	rd_j = float(rd_j)
	q = float(q)
	return 1.0 / math.sqrt(1.0 + (3.0 * (q * q) * (rd_j * rd_j)) / (math.pi * math.pi))


def E_glicko1(R_i: float, R_j: float, RD_j: float, q: float) -> float:
	"""Glicko-1 expected score for i vs j.
	Calculates: Spec (§5.2):
		E = 1 / (1 + 10^(-g(RD_j) * (R_i - R_j) / 400))
	"""
	R_i = float(R_i)
	R_j = float(R_j)
	g = g_rd(RD_j, q)
	exponent = -g * (R_i - R_j) / 400.0
	# 10**exponent is safe for typical rating ranges; keep math.pow for clarity.
	return 1.0 / (1.0 + math.pow(10.0, exponent))


def inflate_rd_glicko1(RD: float, c: float, dt: int, rd_max: float) -> float:
	"""Inflate RD for inactivity over dt rating periods.

	Spec (§5.3):
		RD <- min(sqrt(RD^2 + c^2 * dt), rd_max)
	"""
	RD = float(RD)
	c = float(c)
	rd_max = float(rd_max)
	if dt <= 0:
		return min(RD, rd_max)
	inflated = math.sqrt(RD * RD + (c * c) * float(dt))
	return min(inflated, rd_max)


def glicko1_period_update(
	self_state: EntityState,
	games: list[Game],
	q: float,
) -> tuple[float, float]:
	"""Compute a single rating-period update for one entity.

	This function implements spec (§5.4) for an entity given its pre-period
	state and the list of games played within the rating period.

	Weighting requirement (§6.2 / spec §2.4, §5.4): each opponent contribution
	is multiplied by game.weight in both the d^2 sum and the rating-change sum.

	Notes:
	- If `games` is empty, this returns (R, RD) unchanged; inactivity inflation
	  should be handled by the caller.
	- Expects that opponents in `games` come from a pre-period snapshot.
	"""
	R = float(self_state.R)
	RD = float(self_state.RD)

	if len(games) == 0:
		return (R, RD)

	q = float(q)

	sum_d = 0.0
	sum_delta = 0.0

	# sum over opponents of: g(RD_j)^2 * E * (1 - E) (weighted by game.weight)
	for game in games:
		w = float(game.weight)
		if w == 0.0:
			continue
		g = g_rd(game.opp_RD, q)
		E = E_glicko1(R, game.opp_R, game.opp_RD, q)
		# d^2 aggregation uses g^2 * E(1-E) (weighted)
		sum_d += w * (g * g) * E * (1.0 - E)
		# rating-change sum uses g*(S-E) (weighted)
		sum_delta += w * g * (float(game.S) - E)

	if sum_d <= 0.0:
		# Degenerate (e.g., all weights were zero). Return unchanged.
		return (R, RD)

	d2 = 1.0 / ((q * q) * sum_d)

	denom = (1.0 / (RD * RD)) + (1.0 / d2)
	RD_new = math.sqrt(1.0 / denom)
	R_new = R + (q / denom) * sum_delta
	return (R_new, RD_new)
