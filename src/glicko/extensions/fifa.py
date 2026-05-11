"""Extension: FIFA-informed player priors.

This module provides an efficient **as-of** lookup:
for a (player_id, match_date) return the most recent overall_rating on or
before match_date.

The dataset can be large; filtering the full dataframe on every query is too
slow. We therefore pre-index each player's (dates, overall_rating) arrays and
use binary search (searchsorted).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class _PlayerSeries:
    dates: np.ndarray  # datetime64[ns]
    ratings: np.ndarray  # float/int


class PlayerAttributesLookup:
    """Lookup for FIFA overall ratings from Player_Attributes.csv."""

    def __init__(self, csv_path: str):
        df = pd.read_csv(csv_path)
        # Normalize columns.
        if "date" not in df.columns or "player_api_id" not in df.columns or "overall_rating" not in df.columns:
            raise ValueError("PlayerAttributesLookup requires columns: player_api_id, date, overall_rating")
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.tz_localize(None)
        # Keep only usable rows.
        df = df.dropna(subset=["player_api_id", "date", "overall_rating"]).copy()
        df["player_api_id"] = df["player_api_id"].astype(int)
        # Ensure deterministic ordering for per-player arrays.
        df = df.sort_values(["player_api_id", "date"], kind="mergesort")

        self._by_player: dict[int, _PlayerSeries] = {}
        for pid, g in df.groupby("player_api_id", sort=False):
            # g is already sorted by date due to global sort.
            dates = g["date"].to_numpy(dtype="datetime64[ns]", copy=True)
            ratings = g["overall_rating"].to_numpy(copy=True)
            self._by_player[int(pid)] = _PlayerSeries(dates=dates, ratings=ratings)

    @lru_cache(maxsize=200_000)
    def get_overall_rating(self, player_id: int, match_date: pd.Timestamp) -> Optional[int]:
        """Return the most recent overall_rating on or before match_date."""
        pid = int(player_id)
        series = self._by_player.get(pid)
        if series is None:
            return None
        md_ts = pd.to_datetime(match_date, errors="coerce")
        if pd.isna(md_ts):
            return None
        md = md_ts.to_datetime64()
        # right insertion point for md; subtract 1 to get <= md.
        idx = int(np.searchsorted(series.dates, md, side="right") - 1)
        if idx < 0:
            return None
        val = series.ratings[idx]
        try:
            return int(val)
        except Exception:
            return None


def compute_lineup_quality_gaps(
    row: pd.Series,
    match_date: pd.Timestamp,
    lookup: "PlayerAttributesLookup | None"
) -> tuple[float, float]:
    """Return (lineup_rating_gap, star_power_gap) for the match."""
    if lookup is None:
        return 0.0, 0.0
    
    def get_team_ratings(side: str) -> list[float]:
        ratings = []
        for i in range(1, 12):
            col = f"{side}_player_{i}"
            if col in row and not pd.isna(row[col]):
                try:
                    pid = int(float(row[col]))
                    r = lookup.get_overall_rating(pid, match_date)
                    if r is not None:
                        ratings.append(float(r))
                except Exception:
                    pass
        return ratings

    h_ratings = get_team_ratings("home")
    a_ratings = get_team_ratings("away")
    
    h_mean = sum(h_ratings) / len(h_ratings) if h_ratings else 0.0
    a_mean = sum(a_ratings) / len(a_ratings) if a_ratings else 0.0
    
    h_top3 = sum(sorted(h_ratings, reverse=True)[:3]) / 3.0 if len(h_ratings) >= 3 else h_mean
    a_top3 = sum(sorted(a_ratings, reverse=True)[:3]) / 3.0 if len(a_ratings) >= 3 else a_mean
    
    return h_mean - a_mean, h_top3 - a_top3
