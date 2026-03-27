"""Extension: unbeaten-streak covariate (prediction-time only).

This tracker maintains consecutive non-loss counts for teams. The streak state
is kept separate from the rating registry and can be mapped to a rating-point
shift at prediction time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from glicko.types import EntityKey


@dataclass(slots=True)
class UnbeatenStreakTracker:
    """Online tracker for per-team consecutive unbeaten runs."""

    _state: dict[EntityKey, int] = field(default_factory=dict)

    def _require_team_key(self, key: EntityKey) -> None:
        if key[0] != "team":
            raise ValueError(f"UnbeatenStreakTracker only supports team keys, got {key!r}")

    def reset_all(self) -> None:
        self._state.clear()

    def get(self, key: EntityKey) -> int:
        self._require_team_key(key)
        return int(self._state.get(key, 0))

    def snapshot(self) -> "UnbeatenStreakTracker":
        """Return a frozen copy for within-period prediction use."""
        return UnbeatenStreakTracker(_state=dict(self._state))

    def update_from_match_result(self, home_key: EntityKey, away_key: EntityKey, S_home: float) -> None:
        """Update home and away unbeaten streaks from a discrete home score."""
        self._require_team_key(home_key)
        self._require_team_key(away_key)

        s_val = float(S_home)
        if not math.isfinite(s_val):
            raise ValueError(f"S_home must be finite, got {S_home!r}")

        if math.isclose(s_val, 1.0, abs_tol=1e-12):
            self._state[home_key] = self.get(home_key) + 1
            self._state[away_key] = 0
            return
        if math.isclose(s_val, 0.5, abs_tol=1e-12):
            self._state[home_key] = self.get(home_key) + 1
            self._state[away_key] = self.get(away_key) + 1
            return
        if math.isclose(s_val, 0.0, abs_tol=1e-12):
            self._state[home_key] = 0
            self._state[away_key] = self.get(away_key) + 1
            return

        raise ValueError(f"S_home must be one of {{0.0, 0.5, 1.0}}, got {S_home!r}")
