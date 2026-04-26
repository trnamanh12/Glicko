"""Extension: momentum / form factor (prediction-time only).

Motivation (RQ3):
Glicko is (approximately) Markovian in (R, RD, sigma) and is largely blind to
sequence effects in residuals. This module tracks a short-term "form" signal
per entity from recent match residuals and exposes it as a prediction-time
rating-point shift.

Implementation choice:
- Use standardized residuals r* = (S - E) / sqrt(E(1-E)) with clipping.
- Track form via an EWMA / AR(1) update:
    f <- rho * f + (1 - rho) * r*

Notes:
- `f` is dimensionless; map to rating points with `beta_R` at prediction time:
    delta_R_form = beta_R * (f_home - f_away)
- Form must not affect stored (R, RD, sigma); it is kept separate from the
  rating registry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from glicko.types import EntityKey


def standardized_residual(
    S: float,
    E: float,
    *,
    eps: float = 1e-6,
    clip: float | None = 5.0,
) -> float:
    """Compute a clipped standardized residual.

    We treat `E` as a bounded expected score in [0,1] and use the Bernoulli-style
    variance proxy E(1-E) for stabilization.
    """
    p = float(E)
    if not math.isfinite(p):
        p = 0.5
    p = min(max(p, float(eps)), 1.0 - float(eps)) # defensive: ensure p is in [eps, 1-eps]
    den = math.sqrt(p * (1.0 - p)) # den = sqrt(E(1-E))
    r = (float(S) - p) / den # r = (S - E) / sqrt(E(1-E))
    if clip is None:
        return float(r)
    c = float(clip)
    if not math.isfinite(c) or c <= 0.0:
        return float(r)
    return float(max(-c, min(c, r)))


@dataclass(slots=True)
class FormTracker:
    """Online tracker for per-entity form."""

    rho: float = 0.85
    residual_clip: float = 5.0 # defensive clipping for standardized residuals before form updates
    _state: dict[EntityKey, float] = field(default_factory=dict)

    def reset_all(self) -> None:
        """Reset all form values to zero."""
        self._state.clear()

    def get(self, key: EntityKey) -> float:
        """Get form value for an entity, defaulting to zero."""
        return float(self._state.get(key, 0.0))

    def set(self, key: EntityKey, value: float) -> None:
        """Set form value for an entity."""
        self._state[key] = float(value)

    def snapshot(self) -> "FormTracker":
        """Return a frozen copy for within-period prediction use."""
        return FormTracker(
            rho=float(self.rho),
            residual_clip=float(self.residual_clip),
            _state=dict(self._state),
        )

    def update_from_home_residual(self, home_key: EntityKey, away_key: EntityKey, r_star_home: float) -> None:
        """Update home/away form from the home-side standardized residual.

        Because S_away = 1 - S_home and E_away = 1 - E_home, the away residual is
        -r*_home under the same variance proxy.
        """
        r = float(r_star_home) 
        # r_star_home is the standardized residual for the home team; the away team gets -r_star_home
        # Defensive clipping (also performed by standardized_residual, but keep robust
        # if callers supply a raw value).
        c = float(self.residual_clip) 
        if math.isfinite(c) and c > 0.0:
            r = float(max(-c, min(c, r))) # clip r to [-c, c]

        rho = float(self.rho)
        one_minus = 1.0 - rho   

        fh0 = self.get(home_key)
        fa0 = self.get(away_key)
        fh1 = rho * fh0 + one_minus * r
        fa1 = rho * fa0 - one_minus * r

        self.set(home_key, fh1)
        self.set(away_key, fa1)
