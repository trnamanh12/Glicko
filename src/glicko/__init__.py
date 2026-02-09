"""Glicko rating system package (Glicko-1 + Glicko-2) for football analytics.

This package is implemented to follow the contracts and invariants in:
- `Specification.md`
- `implementationplan.md`

Core principle: deterministic chronology and pre-period snapshot semantics.
"""

from .config import GlickoConfig
from .types import EntityKey, EntityState, EntityType, Game

__all__ = [
    "GlickoConfig",
    "EntityType",
    "EntityKey",
    "EntityState",
    "Game",
]
