from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

EntityType = Literal["team", "player"]
EntityKey = tuple[EntityType, int]


@dataclass(slots=True)
class EntityState:
    """Rating state for an entity.

    Fields are always present for simplicity; some may be unused depending on
    `rating_system` (e.g., sigma in Glicko-1).
    """

    R: float
    RD: float
    sigma: float
    last_active_period: int

    def copy(self) -> "EntityState":
        return EntityState(
            R=float(self.R),
            RD=float(self.RD),
            sigma=float(self.sigma),
            last_active_period=int(self.last_active_period),
        )


@dataclass(frozen=True, slots=True)
class Game:
    """A single per-entity game term within a rating period.

    Must carry opponent snapshot rating state and the update score term S.
    """

    opp_key: EntityKey
    opp_R: float
    opp_RD: float
    S: float
    weight: float = 1.0
