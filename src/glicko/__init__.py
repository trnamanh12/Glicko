"""Glicko rating system package (Glicko-1 + Glicko-2) for football analytics.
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
