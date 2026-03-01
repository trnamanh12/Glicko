"""Extension: tactical covariate (prediction-time only).

Implementation plan: `implementationplan.md` §13.6.

This extension is intentionally conservative:
- It provides an as-of lookup for team attribute rows.
- It produces a single scalar "tactical score" per team/date.
- Callers may convert the *difference* (home - away) into a rating-point shift
  using a configurable beta, and apply it inside expectation calculations.

This module is designed to be safe even if attribute columns differ across
datasets: it computes the scalar from whatever numeric columns exist.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class _TeamSeries:
	dates: np.ndarray  # datetime64[ns]
	score: np.ndarray  # float


class TacticalLookup:
	"""As-of lookup for a team's tactical attributes -> scalar score."""

	def __init__(self, csv_path: str):
		df = pd.read_csv(csv_path)
		# Common schema in European Soccer DB: team_api_id, date, ...many numeric cols...
		required = {"team_api_id", "date"}
		if not required.issubset(set(df.columns)):
			raise ValueError("TacticalLookup requires columns: team_api_id, date")
		df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.tz_localize(None)
		df = df.dropna(subset=["team_api_id", "date"]).copy()
		df["team_api_id"] = df["team_api_id"].astype(int)

		# Compute a generic scalar from numeric columns, excluding identifiers.
		numeric_cols = [
			c
			for c in df.columns
			if c not in ("id", "team_fifa_api_id", "team_api_id", "date") and pd.api.types.is_numeric_dtype(df[c])
		]
		if numeric_cols:
			# Mean of numeric features (ignoring NaNs). This is a simple baseline.
			df["_tactical_score"] = df[numeric_cols].astype(float).mean(axis=1, skipna=True)
		else:
			# No numeric data available; score will be NaN.
			df["_tactical_score"] = float("nan")

		df = df.sort_values(["team_api_id", "date"], kind="mergesort")
		self._by_team: dict[int, _TeamSeries] = {}
		for tid, g in df.groupby("team_api_id", sort=False):
			dates = g["date"].to_numpy(dtype="datetime64[ns]", copy=True)
			score = g["_tactical_score"].to_numpy(dtype=float, copy=True)
			self._by_team[int(tid)] = _TeamSeries(dates=dates, score=score)

	@lru_cache(maxsize=200_000)
	def get_score(self, team_id: int, match_date: pd.Timestamp) -> Optional[float]:
		"""Return the most recent tactical score on or before match_date."""
		series = self._by_team.get(int(team_id))
		if series is None:
			return None
		md = pd.to_datetime(match_date, errors="coerce").to_datetime64()
		idx = int(np.searchsorted(series.dates, md, side="right") - 1)
		if idx < 0:
			return None
		val = float(series.score[idx])
		if not np.isfinite(val):
			return None
		return val


def tactical_rating_shift_R(
	*,
	home_team_id: int,
	away_team_id: int,
	match_date: pd.Timestamp,
	lookup: TacticalLookup | None,
	beta: float,
) -> float:
	"""Compute a rating-point shift applied to the home side for prediction only.

	Returns 0.0 if lookup is missing or scores are unavailable.
"""
	if lookup is None:
		return 0.0
	h = lookup.get_score(int(home_team_id), match_date)
	a = lookup.get_score(int(away_team_id), match_date)
	if h is None or a is None:
		return 0.0
	return float(beta) * float(h - a)
