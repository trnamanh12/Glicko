"""Script to backtest and evaluate a single Glicko configuration.

This script is a lightweight entry point for running a full rolling-origin
backtest on a specific model configuration and extracting its performance
metrics and artifacts.
"""

import sys
import json
from pathlib import Path
from pprint import pprint

# Ensure the src directory is in the Python path
src_dir = Path(__file__).parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from glicko.config import GlickoConfig
from glicko.data.loader import load_matches_csv
from glicko.eval.backtest import run_backtest


def main() -> None:
    # 1. Load Data
    print("Loading match data...")
    dataset_dir = Path(__file__).parent / "dataset"
    matches_csv_path = dataset_dir / "Premier_League_Match.csv"

    if not matches_csv_path.exists():
        print(f"Error: Dataset not found at {matches_csv_path}")
        return

    matches_df = load_matches_csv(str(matches_csv_path))
    print(f"Loaded {len(matches_df)} matches.")

    # 2. Define your configuration here
    # Edit these values to test different model variations
    config = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",           # "team" | "player" | "hybrid"
        period_mode="per_match",      # "per_match" | "per_stage" | "weekly"
        
        # Hyperparameters
        home_advantage_R=60.0,
        tau=0.5,
        
        # V2 Extensions (Toggle as needed)
        mov_enabled=True,
        mov_lambda=0.7,
        draw_model="ordered_logit",    # "none" | "ordered_logit"
        market_benchmark_enabled=True,
        form_enabled=True,
        dominance_weighting_enabled=True,
        # Note: Stacking tactical gaps can be enabled via:
        # stacking_enabled=True,
        # stacking_tactical_gap_enabled=True,
        
        # Player-specific (only used if rating_mode="player")
        fifa_prior_enabled=False,
        position_weights_enabled=False,
        age_volatility_enabled=False,
    )

    # 3. Define Output Directory
    output_dir = Path(__file__).parent / "output" / "single_run"
    print(f"\nRunning backtest (artifacts will be saved to {output_dir})...")

    # 4. Execute Backtest
    results = run_backtest(
        matches_df=matches_df,
        config=config,
        output_dir=str(output_dir),
        include_historical_ratings=True,
        team_attributes_csv=str(dataset_dir / "Team_Attributes.csv"),
        player_csv=str(dataset_dir / "Player.csv"),
        player_attributes_csv=str(dataset_dir / "Player_Attributes.csv"),
    )

    # 5. Display Summary
    print("\n" + "="*50)
    print("BACKTEST EVALUATION SUMMARY")
    print("="*50)
    
    metrics = [
        ("Brier Score (Expected)", "brier"),
        ("Brier Score (Scalar)", "brier_scalar"),
        ("Log Loss (1X2)", "multiclass_log_loss"),
        ("RPS", "rps"),
        ("Market Brier", "market_brier"),
        ("Market Delta", "market_delta"),
        ("BSS vs Market", "bss_vs_market"),
        ("Total Predictions", "n_predictions"),
        ("1X2 Predictions", "n_1x2_predictions"),
    ]

    for label, key in metrics:
        val = results.get(key, "N/A")
        if isinstance(val, float):
            print(f"{label:<25}: {val:.4f}")
        else:
            print(f"{label:<25}: {val}")

    print("\nArtifacts generated:")
    for name, path in results["artifacts"].items():
        print(f" - {name}: {path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
