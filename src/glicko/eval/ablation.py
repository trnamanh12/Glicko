"""Ablation runner.

This module evaluates multiple configs on the same `matches_df` using the
rolling-origin backtest and returns a compact results table.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import pandas as pd

from glicko.config import GlickoConfig
from glicko.eval.backtest import run_backtest


def run_ablation(
	matches_df: pd.DataFrame,
	base_config: GlickoConfig,
	configs: dict[str, GlickoConfig],
	*,
	include_baseline: bool = True,
	team_attributes_csv: str | None = None,
	player_csv: str | None = None,
	player_attributes_csv: str | None = None,
) -> pd.DataFrame:
	"""Run an ablation suite.

	Args:
		matches_df: canonical matches dataframe
		base_config: baseline config used as delta reference
		configs: mapping name -> config for each variant
		include_baseline: include a 'baseline' row for base_config
		team_attributes_csv: path to Team_Attributes.csv (forwarded to backtest)
		player_csv: path to Player.csv (forwarded to backtest)
		player_attributes_csv: path to Player_Attributes.csv (forwarded to backtest)

	Returns:
		DataFrame with columns:
			name, brier, delta_vs_baseline, n_predictions, config
	"""
	backtest_kwargs: dict[str, Any] = {}
	if team_attributes_csv is not None:
		backtest_kwargs["team_attributes_csv"] = team_attributes_csv
	if player_csv is not None:
		backtest_kwargs["player_csv"] = player_csv
	if player_attributes_csv is not None:
		backtest_kwargs["player_attributes_csv"] = player_attributes_csv

	rows: list[dict[str, Any]] = []

	base_res = run_backtest(matches_df, base_config, **backtest_kwargs)
	base_brier = float(base_res["brier"])
	base_n = int(base_res["n_predictions"])

	if include_baseline:
		rows.append(
			{
				"name": "baseline",
				"brier": base_brier,
				"delta_vs_baseline": 0.0,
				"n_predictions": base_n,
				"n_1x2_predictions": int(base_res.get("n_1x2_predictions", 0)),
				"multiclass_log_loss": float(base_res.get("multiclass_log_loss", float("nan"))),
				"rps": float(base_res.get("rps", float("nan"))),
				"config": asdict(base_config),
			}
		)

	# Deterministic iteration order.
	for name in sorted(configs.keys()):
		cfg = configs[name]
		res = run_backtest(matches_df, cfg, **backtest_kwargs)
		rows.append(
			{
				"name": name,
				"brier": float(res["brier"]),
				"delta_vs_baseline": float(res["brier"]) - base_brier,
				"n_predictions": int(res["n_predictions"]),
				"n_1x2_predictions": int(res.get("n_1x2_predictions", 0)),
				"multiclass_log_loss": float(res.get("multiclass_log_loss", float("nan"))),
				"rps": float(res.get("rps", float("nan"))),
				"config": asdict(cfg),
			}
		)

	out = pd.DataFrame(rows)
	# Sort by performance by default (lower is better), keeping baseline at top if present.
	if include_baseline and len(out) > 0:
		baseline = out.loc[out["name"] == "baseline"]
		rest = out.loc[out["name"] != "baseline"].sort_values(["brier", "name"], kind="mergesort")
		out = pd.concat([baseline, rest], ignore_index=True)
	else:
		out = out.sort_values(["brier", "name"], kind="mergesort").reset_index(drop=True)

	return out
