"""Extension: age-based volatility / RD adjustments.

This module provides:
- Lookups for player birthdays.
- Utility functions to compute age.
- Simple adjustment functions for initial sigma (Glicko-2) and RD (Glicko-1).

By default, these adjustments are optional and should be used only when the
corresponding config toggles are enabled.
"""

from __future__ import annotations

import math
from typing import Optional

import pandas as pd


class PlayerLookup:
    """Lookup for player personal data (birthday) from Player.csv."""

    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path)
        if "birthday" in self.df.columns:
            self.df["birthday"] = pd.to_datetime(self.df["birthday"], errors="coerce")
        # Create a fast lookup dictionary (dropping missing birthdays).
        if "player_api_id" in self.df.columns and "birthday" in self.df.columns:
            self._birthday_map = (
                self.df.dropna(subset=["player_api_id"])  # type: ignore[arg-type]
                .set_index("player_api_id")["birthday"]
                .to_dict()
            )
        else:
            self._birthday_map = {}

    def get_birthday(self, player_id: int) -> Optional[pd.Timestamp]:
        """Return the birthday for a player, if available."""
        b = self._birthday_map.get(int(player_id))
        return b if isinstance(b, pd.Timestamp) and not pd.isna(b) else None


def age_years(birthday: pd.Timestamp | None, match_date: pd.Timestamp) -> float | None:
    """Compute age in years at match_date."""
    if birthday is None or pd.isna(birthday):
        return None
    match_date = pd.to_datetime(match_date, errors="coerce")
    if pd.isna(match_date):
        return None
    return float((match_date - birthday).days) / 365.25


def calculate_age(birthday: pd.Timestamp | None, reference_date: pd.Timestamp) -> float | None:
    """Backward-compatible alias used by existing tests."""
    return age_years(birthday, reference_date)


def age_adjusted_sigma(
    *,
    base_sigma: float,
    age: float | None,
    sigma_age_adj: float,
    age_pivot: float,
    min_sigma: float = 1e-6,
) -> float:
    """Adjust initial sigma based on age.

    Rule:
        sigma = base_sigma + sigma_age_adj * max(0, age_pivot - age) / age_pivot

    Clamped to be strictly positive.
"""
    if age is None or not math.isfinite(float(age)):
        return float(base_sigma)
    
    age_f = float(age)
    pivot_f = float(age_pivot)
    
    # Younger players have higher initial volatility
    adj_factor = max(0.0, pivot_f - age_f) / pivot_f if pivot_f > 0 else 0.0
    out = float(base_sigma) + float(sigma_age_adj) * adj_factor
    
    if not math.isfinite(out):
        return float(base_sigma)
    return float(max(float(min_sigma), out))


def age_adjusted_RD(
    *,
    base_RD: float,
    age: float | None,
    rd_age_adj: float = 0.0,
    age_pivot: float = 27.4,
    min_RD: float = 1.0,
    max_RD: float | None = None,
) -> float:
    """Adjust initial RD based on age (optional).

    Rule:
        RD = base_RD + rd_age_adj * max(0, age_pivot - age) / age_pivot

    Not currently wired into config (kept as a helper for future experiments).
"""
    if age is None or not math.isfinite(float(age)):
        out = float(base_RD)
    else:
        age_f = float(age)
        pivot_f = float(age_pivot)
        adj_factor = max(0.0, pivot_f - age_f) / pivot_f if pivot_f > 0 else 0.0
        out = float(base_RD) + float(rd_age_adj) * adj_factor
        
    if not math.isfinite(out):
        out = float(base_RD)
    out = max(float(min_RD), out)
    if max_RD is not None:
        out = min(float(max_RD), out)
    return float(out)
