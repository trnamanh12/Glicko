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


def _ablation_row(name: str, res: dict[str, Any], cfg: GlickoConfig, *, base_brier: float) -> dict[str, Any]:
    brier = float(res["brier"])
    brier_scalar = float(res.get("brier_scalar", brier))
    brier_raw_scalar = float(res.get("brier_raw_scalar", brier_scalar))
    return {
        "name": name,
        "brier": brier,
        "brier_scalar": brier_scalar,
        "brier_raw_scalar": brier_raw_scalar,
        "delta_vs_baseline": brier - float(base_brier),
        "delta_scalar_vs_baseline": brier_scalar - float(base_brier),
        "delta_raw_scalar_vs_baseline": brier_raw_scalar - float(base_brier),
        "delta_stacked_vs_raw_scalar": brier_scalar - brier_raw_scalar,
        "n_predictions": int(res["n_predictions"]),
        "n_1x2_predictions": int(res.get("n_1x2_predictions", 0)),
        "multiclass_log_loss": float(res.get("multiclass_log_loss", float("nan"))),
        "rps": float(res.get("rps", float("nan"))),
        "accuracy": float(res.get("accuracy", float("nan"))),
        "market_brier": float(res.get("market_brier", float("nan"))),
        "market_delta": float(res.get("market_delta", float("nan"))),
        "bss_vs_market": float(res.get("bss_vs_market", float("nan"))),
        "market_n_predictions": int(res.get("market_n_predictions", 0)),
        "market_n_1x2_predictions": int(res.get("market_n_1x2_predictions", 0)),
        "market_multiclass_log_loss": float(res.get("market_multiclass_log_loss", float("nan"))),
        "market_rps": float(res.get("market_rps", float("nan"))),
        "market_accuracy": float(res.get("market_accuracy", float("nan"))),
        "Rel. Imp. Brier (%)": (float(base_brier) - brier) / float(base_brier) * 100 if float(base_brier) > 0 else 0.0,
        "config": asdict(cfg),
    }


def run_ablation(
    matches_df: pd.DataFrame,
    base_config: GlickoConfig,
    configs: dict[str, GlickoConfig],
    *,
    include_baseline: bool = True,
    team_attributes_csv: str | None = None,
    player_csv: str | None = None,
    player_attributes_csv: str | None = None,
    eval_seasons: set[str] | None = None,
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
        eval_seasons: optional subset of seasons to compute metrics on (excluding burn-in)

    Returns:
        DataFrame with columns including:
            name, brier, brier_scalar, delta_vs_baseline, n_predictions, config
    """
    backtest_kwargs: dict[str, Any] = {}
    if team_attributes_csv is not None:
        backtest_kwargs["team_attributes_csv"] = team_attributes_csv
    if player_csv is not None:
        backtest_kwargs["player_csv"] = player_csv
    if player_attributes_csv is not None:
        backtest_kwargs["player_attributes_csv"] = player_attributes_csv
    if eval_seasons is not None:
        backtest_kwargs["eval_seasons"] = eval_seasons

    rows: list[dict[str, Any]] = []

    base_res = run_backtest(matches_df, base_config, **backtest_kwargs)
    base_brier = float(base_res["brier"])

    if include_baseline:
        rows.append(_ablation_row("baseline", base_res, base_config, base_brier=base_brier))
        rows[-1]["delta_vs_baseline"] = 0.0

    # Deterministic iteration order.
    for name in sorted(configs.keys()):
        cfg = configs[name]
        res = run_backtest(matches_df, cfg, **backtest_kwargs)
        rows.append(_ablation_row(name, res, cfg, base_brier=base_brier))

    out = pd.DataFrame(rows)
    # Sort by performance by default (lower is better), keeping baseline at top if present.
    if include_baseline and len(out) > 0:
        baseline = out.loc[out["name"] == "baseline"]
        rest = out.loc[out["name"] != "baseline"].sort_values(["brier", "name"], kind="mergesort")
        out = pd.concat([baseline, rest], ignore_index=True)
    else:
        out = out.sort_values(["brier", "name"], kind="mergesort").reset_index(drop=True)

    return out
