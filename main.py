"""Thin placeholder CLI.

This module currently validates configuration only. The live research pipeline
is exposed via `glicko.eval.backtest.run_backtest`.
"""

from __future__ import annotations

import argparse

from glicko.config import GlickoConfig


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="glicko", description="Glicko-1/Glicko-2 ratings for football")
    p.add_argument("--rating-system", choices=["glicko1", "glicko2"], default="glicko2")
    p.add_argument("--rating-mode", choices=["team", "player", "hybrid"], default="team")
    p.add_argument("--period-mode", choices=["per_match", "per_stage", "weekly"], default="per_match")
    p.add_argument("--home-advantage", type=float, default=0.0)
    return p


def main() -> int:
    args = build_arg_parser().parse_args()

    # Construction validates the config.
    cfg = GlickoConfig(
        rating_system=args.rating_system,
        rating_mode=args.rating_mode,
        period_mode=args.period_mode,
        home_advantage_R=args.home_advantage,
        # Note: Glicko-1 requires c; you can pass it once implemented as a CLI flag.
        c=50.0 if args.rating_system == "glicko1" else None,
    )

    print("Config OK:", cfg)
    print("CLI placeholder only. Use glicko.eval.backtest.run_backtest() or evaluate_models.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
