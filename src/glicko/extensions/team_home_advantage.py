"""Extension: team-specific home advantage (prediction-time only).

This tracker implements the RQ9 proposal from `research.md`:

    H_i(t+1) = (1 - alpha) * H_i(t) + alpha * ((S - E) * K_R)

Notes:
- `H_i` is a team-specific home bias measured in rating points.
- It is initialized from the global `home_advantage_R` baseline.
- It is used only at prediction time and is never folded into stored
  neutral-venue ratings `(R, RD, sigma)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from glicko.types import EntityKey


@dataclass(slots=True)
class TeamHomeAdvantageTracker:
    """Online EWMA tracker for per-team home advantage."""

    baseline_R: float = 0.0
    alpha: float = 0.15
    k_R: float = 50.0 # Scaling factor for how much to update the home advantage from a single match result.
    _state: dict[EntityKey, float] = field(default_factory=dict)
    _home_matches: dict[EntityKey, int] = field(default_factory=dict)

    def reset_all(self) -> None:
        self._state.clear()
        self._home_matches.clear()

    def get(self, key: EntityKey) -> float:
        if key[0] != "team":
            raise ValueError(f"TeamHomeAdvantageTracker only supports team keys, got {key!r}")
        return float(self._state.get(key, self.baseline_R))

    def set(self, key: EntityKey, value: float) -> None:
        if key[0] != "team":
            raise ValueError(f"TeamHomeAdvantageTracker only supports team keys, got {key!r}")
        self._state[key] = float(value)

    def home_matches(self, key: EntityKey) -> int:
        if key[0] != "team":
            raise ValueError(f"TeamHomeAdvantageTracker only supports team keys, got {key!r}")
        return int(self._home_matches.get(key, 0))

    def snapshot(self) -> "TeamHomeAdvantageTracker":
        """Return a frozen copy for within-period prediction use."""
        return TeamHomeAdvantageTracker(
            baseline_R=float(self.baseline_R),
            alpha=float(self.alpha),
            k_R=float(self.k_R),
            _state=dict(self._state),
            _home_matches=dict(self._home_matches),
        )

    def update_from_home_result(self, home_key: EntityKey, *, S: float, E: float, update_version: str = "v1_naive") -> float:
        """Update the home team's venue effect from a single home result."""
        current = self.get(home_key)
        s_val = float(S)
        e_val = float(E)
        if not math.isfinite(e_val):
            e_val = 0.5
            
        if update_version == "v2_bayesian":
            match_specific_H = self.baseline_R + (s_val - e_val) * float(self.k_R)
            updated = (1.0 - float(self.alpha)) * current + float(self.alpha) * match_specific_H
        else:
            # v1_naive (Random Walk - Overfitting behavior)
            implied_H = current + (s_val - e_val) * float(self.k_R)
            updated = (1.0 - float(self.alpha)) * current + float(self.alpha) * implied_H
            
        self.set(home_key, updated)
        self._home_matches[home_key] = self.home_matches(home_key) + 1
        return float(updated)

    def to_rows(self) -> list[dict[str, float | int]]:
        """Return deterministic rows for analysis/export."""
        keys = sorted(self._state.keys(), key=lambda key: key[1])
        return [
            {
                "team_id": int(key[1]),
                "team_home_advantage_R": float(self.get(key)),
                "home_matches": int(self.home_matches(key)),
            }
            for key in keys
        ]
