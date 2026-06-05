"""Run a Monte Carlo season simulation.

Default: uses the project dataset, writes to
output/simulations/{season}_after_stage_{stage}/.

Supports two modes:
  --live: predict → sample → update per period (allows extensions)
  (default): frozen ratings at cutoff, static probabilities

Example usage:
    python run_season_simulation.py --season "2015/2016" --after_stage 19
    python run_season_simulation.py --season "2014/2015" --after_stage 25 --n 5000
    python run_season_simulation.py --season "2015/2016" --after_stage 19 --live --form
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Ensure src/ is importable when running from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from glicko.config import GlickoConfig
from glicko.data.loader import load_matches_csv
from glicko.eval.simulation import run_season_simulation, run_live_season_simulation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_MATCH_CSV = str(Path(__file__).resolve().parent / "dataset" / "Premier_League_Match.csv")
DEFAULT_TEAM_CSV = str(Path(__file__).resolve().parent / "dataset" / "Team.csv")


def main() -> None:
    # [Step 1] Setup argparse to read configuration and run parameters from the CLI.
    parser = argparse.ArgumentParser(
        description="Monte Carlo season standings simulation.",
    )
    parser.add_argument("--match-csv", default=DEFAULT_MATCH_CSV, help="Path to match CSV.")
    parser.add_argument("--team-csv", default=DEFAULT_TEAM_CSV, help="Path to Team.csv for names.")
    parser.add_argument("--season", required=True, help="Season string, e.g. '2015/2016'.")
    parser.add_argument("--after-stage", type=int, required=True, help="Cutoff stage (inclusive).")
    parser.add_argument("--n", type=int, default=10_000, help="Number of simulations.")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed.")
    parser.add_argument("--output-dir", default=None, help="Output directory (auto-generated if omitted).")
    # Config overrides.
    parser.add_argument("--rating-system", default="glicko2", choices=["glicko1", "glicko2"])
    parser.add_argument("--draw-model", default="ordered_logit", choices=["ordered_logit", "davidson"])
    parser.add_argument("--home-advantage-R", type=float, default=60.0)
    parser.add_argument("--period-mode", default="per_match", choices=["per_match", "per_stage", "weekly"])
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--mov-enabled", action="store_true", default=False)
    parser.add_argument("--mov-lambda", type=float, default=0.7)
    parser.add_argument("--dominance-enabled", action="store_true", default=False)
    parser.add_argument("--ordered-logit-min-matches", type=int, default=200)
    # Live simulation mode.
    parser.add_argument("--live", action="store_true", default=False,
                        help="Use live simulation (predict→sample→update per period).")
    parser.add_argument("--no-refit-draw", action="store_true", default=False,
                        help="Disable draw model refitting during live simulation.")
    # Prediction-time extensions (live mode only).
    parser.add_argument("--form", action="store_true", default=False,
                        help="Enable form tracker (live mode only).")
    parser.add_argument("--unbeaten", action="store_true", default=False,
                        help="Enable unbeaten streak tracker (live mode only).")
    parser.add_argument("--team-home-adv", action="store_true", default=False,
                        help="Enable team-specific home advantage (live mode only).")
    parser.add_argument("--team-attributes-csv", default=None,
                        help="Path to Team_Attributes.csv for tactical lookup.")
    parser.add_argument("--tactical", action="store_true", default=False,
                        help="Enable tactical covariate (live mode only; needs --team-attributes-csv).")

    args = parser.parse_args()

    # [Step 2] Build output directory path. If not provided, generate one based on season and cutoff stage.
    if args.output_dir is None:
        safe_season = str(args.season).replace("/", "_")
        output_dir = Path("output") / "simulations" / f"{safe_season}_after_stage_{args.after_stage}"
    else:
        output_dir = Path(args.output_dir)

    # [Step 3] Initialize the Glicko configuration. 
    # We populate basic settings and conditionally enable prediction-time extensions if in live mode.
    c_value = None
    if args.rating_system == "glicko1":
        import math
        c_value = math.sqrt((350**2 - 50**2) / 50)

    config = GlickoConfig(
        rating_system=args.rating_system,
        rating_mode="team",
        period_mode=args.period_mode,
        home_advantage_R=args.home_advantage_R,
        tau=args.tau,
        draw_model=args.draw_model,
        ordered_logit_min_matches=args.ordered_logit_min_matches,
        mov_enabled=args.mov_enabled,
        mov_lambda=args.mov_lambda,
        dominance_weighting_enabled=args.dominance_enabled,
        c=c_value,
        # Prediction-time extensions (live mode).
        form_enabled=args.form,
        unbeaten_enabled=args.unbeaten,
        team_home_advantage_enabled=args.team_home_adv,
        # Note: tactical covariate is not in GlickoConfig; stacking tactical gaps are backtest-only
    )

    # [Step 4] Load the complete historical match data dataset.
    logger.info("Loading matches from %s", args.match_csv)
    matches_df = load_matches_csv(args.match_csv)

    mode_label = "live" if args.live else "frozen"
    logger.info(
        "Running %s simulation: season=%s, after_stage=%d, n=%d, seed=%d",
        mode_label, args.season, args.after_stage, args.n, args.seed,
    )

    # [Step 5] Execute the chosen Monte Carlo simulation engine.
    # - Live mode simulates match-by-match chronologically, allowing dynamic form/unbeaten tracker updates.
    # - Frozen mode calculates probabilities at the cutoff once and samples from them statically.
    if args.live:
        result = run_live_season_simulation(
            matches_df,
            config,
            season=args.season,
            after_stage=args.after_stage,
            n_simulations=args.n,
            seed=args.seed,
            refit_draw_model=not args.no_refit_draw,
            output_dir=str(output_dir),
            team_csv=args.team_csv,
            team_attributes_csv=args.team_attributes_csv,
        )
    else:
        result = run_season_simulation(
            matches_df,
            config,
            season=args.season,
            after_stage=args.after_stage,
            n_simulations=args.n,
            seed=args.seed,
            output_dir=str(output_dir),
            team_csv=args.team_csv,
        )

    # [Step 6] Extract results and print out final standings summary and evaluation metrics.
    print(f"\n=== Simulation Summary ({mode_label} mode) ===")
    print(f"Season: {args.season}, cutoff: after stage {args.after_stage}")
    print(f"Simulations: {args.n}, seed: {args.seed}")
    print(f"Remaining fixtures: {result['simulation_metrics']['n_remaining_fixtures']}")
    print()

    summary = result["simulation_summary"]
    print(summary.to_string(index=False))
    print()

    metrics = result["simulation_metrics"]
    print("=== Simulation Metrics ===")
    print(f"  MAE points:              {metrics['mae_points']:.2f}")
    print(f"  RMSE points:             {metrics['rmse_points']:.2f}")
    print(f"  Mean abs rank error:     {metrics['mean_abs_rank_error']:.2f}")
    print(f"  Spearman correlation:    {metrics['spearman_rank_correlation']:.4f}")
    print(f"  Kendall correlation:     {metrics['kendall_rank_correlation']:.4f}")
    print()

    if result["artifacts"]:
        print("=== Artifacts ===")
        for key, path in result["artifacts"].items():
            print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
