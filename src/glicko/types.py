from __future__ import annotations

from datetime import date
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
    last_active_date: date | None = None

    def copy(self) -> "EntityState":
        return EntityState(
            R=float(self.R),
            RD=float(self.RD),
            sigma=float(self.sigma),
            last_active_period=int(self.last_active_period),
            last_active_date=self.last_active_date,
        )


@dataclass(frozen=True, slots=True)
class Game:
    """A single per-entity game term within a rating period.

    Must carry opponent snapshot rating state and the update score term S.
    """

    opp_key: EntityKey # (e.g., ("team", 42)) mean team with ID 42
    opp_R: float # Opponent rating
    opp_RD: float
    S: float # Score for this entity: 1=win, 0=loss, 0.5=draw
    weight: float = 1.0 # Weight for this game within the period (default 1.0)
