from __future__ import annotations

from datetime import date
from dataclasses import dataclass
from typing import Literal

EntityType = Literal["team", "player"]
EntityKey = tuple[EntityType, int]


@dataclass(slots=True)
class EntityState:
    """Mutable rating state for one entity."""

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
    """One opponent term within a rating-period update."""

    opp_key: EntityKey
    opp_R: float
    opp_RD: float
    S: float
    weight: float = 1.0
