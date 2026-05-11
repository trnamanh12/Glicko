"""Extension: team tactical matchup covariate (prediction-time only).

This extension implements a vector-based tactical distance and a specific
matchup function, as defined in Spec §19.

It provides an as-of lookup for team attribute rows, extracts 8 specific
tactical features, computes the normalized L2 distance between teams,
and applies a matchup function based on defencePressure and buildUpPlaySpeed.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

TACTICAL_COLS = [
	"buildUpPlaySpeed",
	"buildUpPlayPassing",
	"chanceCreationPassing",
	"chanceCreationCrossing",
	"chanceCreationShooting",
	"defencePressure",
	"defenceAggression",
	"defenceTeamWidth",
]

@dataclass(frozen=True, slots=True)
class _TeamSeries:
	dates: np.ndarray  # datetime64[ns]
	features: np.ndarray  # float array, shape (N_dates, len(active_cols))


class TacticalLookup:
	"""As-of lookup for a team's tactical attributes."""

	def __init__(self, csv_path: str):
		df = pd.read_csv(csv_path)
		required = {"team_api_id", "date"}
		if not required.issubset(set(df.columns)):
			raise ValueError("TacticalLookup requires columns: team_api_id, date")
		
		df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.tz_localize(None)
		df = df.dropna(subset=["team_api_id", "date"]).copy()
		df["team_api_id"] = df["team_api_id"].astype(int)

		# Extract active tactical columns that exist in the CSV and are numeric
		self.active_cols = [
			c for c in TACTICAL_COLS 
			if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
		]
		
		self.idx_pressure = self.active_cols.index("defencePressure") if "defencePressure" in self.active_cols else -1
		self.idx_speed = self.active_cols.index("buildUpPlaySpeed") if "buildUpPlaySpeed" in self.active_cols else -1
		
		if self.active_cols:
			# Median imputation for missing values in the tactical columns
			for c in self.active_cols:
				df[c] = df[c].fillna(df[c].median())
				
			feature_matrix = df[self.active_cols].to_numpy(dtype=float)
			if len(feature_matrix) > 1:
				distances = pdist(feature_matrix, metric="euclidean")
				if len(distances) > 1:
					self.std_distance = float(np.std(distances, ddof=1))
				else:
					self.std_distance = 1.0
				if self.std_distance == 0.0 or not np.isfinite(self.std_distance):
					self.std_distance = 1.0
			else:
				self.std_distance = 1.0
		else:
			self.std_distance = 1.0

		df = df.sort_values(["team_api_id", "date"], kind="mergesort")
		self._by_team: dict[int, _TeamSeries] = {}
		for tid, g in df.groupby("team_api_id", sort=False):
			dates = g["date"].to_numpy(dtype="datetime64[ns]", copy=True)
			if self.active_cols:
				features = g[self.active_cols].to_numpy(dtype=float, copy=True)
			else:
				features = np.zeros((len(g), 0), dtype=float)
			self._by_team[int(tid)] = _TeamSeries(dates=dates, features=features)

	@lru_cache(maxsize=200_000)
	def get_features(self, team_id: int, match_date: pd.Timestamp) -> Optional[np.ndarray]:
		"""Return the most recent tactical feature vector on or before match_date."""
		series = self._by_team.get(int(team_id))
		if series is None:
			return None
		md = pd.to_datetime(match_date, errors="coerce").to_datetime64()
		idx = int(np.searchsorted(series.dates, md, side="right") - 1)
		if idx < 0:
			return None
		return series.features[idx]



def tactical_raw_gaps(
    home_team_id: int,
    away_team_id: int,
    match_date: pd.Timestamp,
    lookup: "TacticalLookup | None",
) -> dict[str, float]:
    """Return raw differences for all active tactical columns."""
    gaps = {}
    if lookup is None or not lookup.active_cols:
        return gaps
        
    h_feat = lookup.get_features(int(home_team_id), match_date)
    a_feat = lookup.get_features(int(away_team_id), match_date)
    
    if h_feat is None or a_feat is None:
        return gaps
        
    for i, col in enumerate(lookup.active_cols):
        gaps[f"{col}_gap"] = float(h_feat[i] - a_feat[i])
        
    return gaps
