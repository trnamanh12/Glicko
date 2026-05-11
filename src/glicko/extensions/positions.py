"""Extension: poposition-weighted player contributions.


This module provides utilities for player-mode game weighting.

Assumptions:
- The dataset provides lineup player IDs in columns like `home_player_1..11`.
- The dataset provides positional template slots in columns like `home_player_Y1..11`.

We classify a player's position bucket from the Y slot and assign a relative
weight per bucket, then normalize weights to sum to 1 for that side in that match.
"""

from __future__ import annotations

import math
from typing import Literal

import pandas as pd

from glicko.config import GlickoConfig


Position = Literal["GK", "DEF", "MID", "FWD"]


def classify_position(y: int) -> Position:
	"""Classify a coarse position from a formation-template Y slot.

	The openfootball / European Soccer DB style template typically uses small
	integers where lower values are more defensive.

	We keep the mapping intentionally simple and robust:
	- GK: y <= 2
	- DEF: 3-4
	- MID: 5-7
	- FWD: >= 8
	"""
	yi = int(y)
	if yi <= 2:
		return "GK"
	if yi <= 4:
		return "DEF"
	if yi <= 7:
		return "MID"
	return "FWD"


def compute_position_weights(
	row: pd.Series,
	side: Literal["home", "away"],
	config: GlickoConfig,
) -> dict[int, float]:
	"""Compute normalized player weights for a match side.

	Args:
		row: match row
		side: "home" or "away"
		config: provides alpha weights per position bucket

	Returns:
		Mapping player_id -> normalized weight. Sum is 1.0 if there is at least one
		player id; otherwise an empty dict.
	"""
	prefix = f"{side}_player_"
	weights_raw: dict[int, float] = {}
	for i in range(1, 12):
		pid_col = f"{prefix}{i}"
		y_col = f"{prefix}Y{i}"
		if pid_col not in row:
			continue
		pid_val = row[pid_col]
		if pd.isna(pid_val):
			continue
		# Player IDs can appear as floats like 30726.0.
		try:
			pid_float = float(pid_val)
			if not math.isfinite(pid_float):
				continue
			pid_int = int(pid_float)
			# If the float isn't near an integer, skip as malformed.
			if abs(pid_float - pid_int) > 1e-6:
				continue
		except Exception:
			continue

		pos_alpha = 1.0
		if y_col in row and not pd.isna(row[y_col]):
			try:
				y = int(float(row[y_col]))
				pos = classify_position(y)
				if pos == "GK":
					pos_alpha = float(config.position_alpha_gk)
				elif pos == "DEF":
					pos_alpha = float(config.position_alpha_def)
				elif pos == "MID":
					pos_alpha = float(config.position_alpha_mid)
				else:
					pos_alpha = float(config.position_alpha_fwd)
			except Exception:
				pos_alpha = 1.0

		# Deduplicate: if the same player appears twice, accumulate their alpha.
		weights_raw[pid_int] = float(weights_raw.get(pid_int, 0.0) + float(pos_alpha))

	s = float(sum(weights_raw.values()))
	if not (s > 0.0 and math.isfinite(s)):
		return {}
	return {pid: float(w / s) for pid, w in weights_raw.items()}


def compute_midfield_density_gap(row: pd.Series) -> float:
    """Return home_midfield_count - away_midfield_count."""
    def count_mid(side: str) -> int:
        count = 0
        for i in range(1, 12):
            y_col = f"{side}_player_Y{i}"
            if y_col in row and not pd.isna(row[y_col]):
                try:
                    y = int(float(row[y_col]))
                    if 5 <= y <= 7:
                        count += 1
                except Exception:
                    pass
        return count
    return float(count_mid("home") - count_mid("away"))
