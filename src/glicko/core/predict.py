"""Prediction helpers (expected score E).

Implements the required `home_E` output per `Specification.md` §7.

Important: Any home advantage is applied **only** inside expectation
calculations; stored ratings remain neutral-venue.
"""

from __future__ import annotations

from glicko.config import GlickoConfig, RatingSystem
from glicko.core.glicko1 import E_glicko1
from glicko.core.glicko2 import to_mu_phi
from glicko.core.link import glicko2_expected_score
from glicko.types import EntityState


def predict_home_E(
	*,
	rating_system: RatingSystem,
	home_state: EntityState,
	away_state: EntityState,
	home_advantage_R: float,
	config: GlickoConfig,
) -> float:
	"""Compute expected score E for the home side.

	For football with draws, interpret E as expected value of S:
		E = 1*P(win) + 0.5*P(draw) + 0*P(loss)

	Args:
		rating_system: 'glicko1' or 'glicko2'
		home_state: pre-match home entity state
		away_state: pre-match away entity state
		home_advantage_R: rating-point shift applied to home rating for prediction only
		config: global config (used for q/scale)
	"""
	H = float(home_advantage_R)

	if rating_system == "glicko1":
		# Apply home advantage as a rating shift on the home side only.
		return float(E_glicko1(home_state.R + H, away_state.R, away_state.RD, config.q))

	if rating_system == "glicko2":
		mu_home, _phi_home = to_mu_phi(home_state.R + H, home_state.RD, config.scale)
		mu_away, phi_away = to_mu_phi(away_state.R, away_state.RD, config.scale)
		return float(
			glicko2_expected_score(
				mu_home,
				mu_away,
				phi_away,
				link_function=config.link_function,
				student_t_nu=config.student_t_nu,
			)
		)

	raise ValueError(f"Unsupported rating_system: {rating_system!r}")
