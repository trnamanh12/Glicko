"""Storage writers for predictions and ratings.

Implements `Specification.md` §9 and `implementationplan.md` §10.

These helpers are intentionally small, explicit, and strict about required
schemas so artifacts are stable for thesis experiments and tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from glicko.core.registry import EntityRegistry


_PREDICTIONS_REQUIRED_COLS: tuple[str, ...] = (
	"match_id",
	"date",
	"season",
	"stage",
	"home_team_id",
	"away_team_id",
	"home_E",
)


def _ensure_parent_dir(path: str | Path) -> Path:
	p = Path(path)
	p.parent.mkdir(parents=True, exist_ok=True)
	return p


def write_predictions(df: pd.DataFrame, path: str) -> None:
	"""Write `predictions.csv`.

	Required columns (spec §9.3):
		match_id, date, season, stage, home_team_id, away_team_id, home_E

	Any additional columns (e.g. S_home, period_index) are preserved.
	"""
	missing = [c for c in _PREDICTIONS_REQUIRED_COLS if c not in df.columns]
	if missing:
		raise ValueError(f"predictions is missing required columns: {missing}")

	# Put required cols first, keep the rest after.
	ordered_cols = list(_PREDICTIONS_REQUIRED_COLS) + [c for c in df.columns if c not in _PREDICTIONS_REQUIRED_COLS]
	out = df.loc[:, ordered_cols].copy()

	# Make output deterministic.
	sort_cols = [c for c in ("date", "match_id") if c in out.columns]
	if sort_cols:
		out = out.sort_values(sort_cols, kind="mergesort")

	p = _ensure_parent_dir(path)
	out.to_csv(p, index=False)


def write_current_ratings(registry: EntityRegistry, path: str) -> None:
	"""Write `current_ratings.csv`.

	Columns (spec §9.1):
		entity_type, entity_id, R, RD, sigma, last_active_period, last_active_date

	Note: `sigma` is meaningful only for Glicko-2, but we always include it for a
	stable schema.
	"""
	rows: list[dict] = []
	for entity_type, entity_id in registry.keys():
		st = registry.get((entity_type, entity_id))
		if st is None:
			continue
		rows.append(
			{
				"entity_type": entity_type,
				"entity_id": int(entity_id),
				"R": float(st.R),
				"RD": float(st.RD),
				"sigma": float(st.sigma) if st.sigma is not None else float("nan"),
				"last_active_period": int(st.last_active_period),
				"last_active_date": st.last_active_date.isoformat() if st.last_active_date is not None else "",
			}
		)

	df = pd.DataFrame(rows)
	if len(df) == 0:
		# Still write an empty file with the correct header.
		df = pd.DataFrame(
			columns=["entity_type", "entity_id", "R", "RD", "sigma", "last_active_period", "last_active_date"]
		)
	else:
		df = df.sort_values(["entity_type", "entity_id"], kind="mergesort")

	p = _ensure_parent_dir(path)
	df.to_csv(p, index=False)


def write_ratings_history(rows: list[dict] | pd.DataFrame, path: str) -> None:
	"""Write `ratings_history.parquet` (or `.csv`).

	Recommended schema (spec §9.2):
		period_index, date_end (optional), entity_type, entity_id, R, RD, sigma

	The writer chooses the format based on the filename extension.
	"""
	if isinstance(rows, pd.DataFrame):
		df = rows.copy()
	else:
		df = pd.DataFrame(list(rows))

	# Ensure deterministic ordering when possible.
	sort_cols = [c for c in ("period_index", "entity_type", "entity_id") if c in df.columns]
	if sort_cols:
		df = df.sort_values(sort_cols, kind="mergesort")

	p = _ensure_parent_dir(path)
	suffix = p.suffix.lower()
	if suffix == ".parquet":
		try:
			df.to_parquet(p, index=False)
			return
		except Exception as e:  # pragma: no cover (depends on environment)
			# Fall back to CSV rather than failing an entire experiment run.
			csv_fallback = p.with_suffix(".csv")
			df.to_csv(csv_fallback, index=False)
			raise RuntimeError(
				f"Failed to write parquet to {p} ({e!r}); wrote CSV fallback to {csv_fallback}."
			) from e

	if suffix == ".csv":
		df.to_csv(p, index=False)
		return

	# Default: write CSV.
	df.to_csv(p, index=False)
