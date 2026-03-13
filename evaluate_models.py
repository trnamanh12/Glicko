"""Script to evaluate and compare Glicko models.

This script uses the `run_ablation` function to compare a baseline Glicko-1
model with various Glicko-2 configurations on the Premier League Match dataset.
"""

import sys
from pathlib import Path

# Ensure the src directory is in the Python path
src_dir = Path(__file__).parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from glicko.config import GlickoConfig
from glicko.data.loader import load_matches_csv
from glicko.eval.ablation import run_ablation

def main() -> None:
    print("Loading match data...")
    dataset_dir = Path(__file__).parent / "dataset"
    matches_csv_path = dataset_dir / "Premier_League_Match.csv"
    
    if not matches_csv_path.exists():
        print(f"Error: Dataset not found at {matches_csv_path}")
        print("Please ensure you are running this from the repository root.")
        return

    matches_df = load_matches_csv(str(matches_csv_path))
    print(f"Loaded {len(matches_df)} matches.")

    # Define baseline config (Glicko-1)
    base_config = GlickoConfig(
        rating_system="glicko1",
        c=35.0, # Example c value
        rating_mode="team",
        period_mode="per_match"
    )

    # Define configurations to compare against baseline
    configs = {
        "Glicko-2 (Default)": GlickoConfig(
            rating_system="glicko2",
            rating_mode="team",
            period_mode="per_match"
        ),
        # "Glicko-2 + Stage Periods": GlickoConfig(
        #     rating_system="glicko2",
        #     rating_mode="team",
        #     period_mode="per_stage"
        # ),
        "Glicko-2 + Fixed Home Advantage": GlickoConfig(
            rating_system="glicko2",
            rating_mode="team",
            period_mode="per_match",
            home_advantage_R=30.0,
            team_home_advantage_enabled=False,
        ),
        "Glicko-2 + Home Advantage": GlickoConfig(
            rating_system="glicko2",
            rating_mode="team",
            period_mode="per_match",
            team_home_advantage_enabled=True,
            team_home_advantage_alpha=0.15,
            team_home_advantage_k_R=50.0
        ),
        # "Glicko-2 + Form Factor": GlickoConfig(
        #     rating_system="glicko2",
        #     rating_mode="team",
        #     period_mode="per_match",
        #     form_enabled=True,
        #     form_rho=0.85,
        #     form_beta_R=50.0
        # ),
        # "Glicko-2 + Shocks": GlickoConfig(
        #     rating_system="glicko2",
        #     rating_mode="team",
        #     period_mode="per_match",
        #     shock_enabled=True,
        #     shock_season_decay=0.85,
        #     shock_season_rd_boost=30.0
        # ),
        # "Glicko-2 (All Baseline Extensions)": GlickoConfig(
        #     rating_system="glicko2",
        #     rating_mode="team",
        #     period_mode="per_match",
        #     team_home_advantage_enabled=True,
        #     form_enabled=True,
        #     shock_enabled=True
        # )
    }

    print("\nRunning ablation suite...")
    # Include player and team attributes paths just in case configs use them
    results_df = run_ablation(
        matches_df=matches_df,
        base_config=base_config,
        configs=configs,
        include_baseline=True,
        team_attributes_csv=str(dataset_dir / "Team_Attributes.csv"),
        player_csv=str(dataset_dir / "Player.csv"),
        player_attributes_csv=str(dataset_dir / "Player_Attributes.csv")
    )

    print("\nEvaluation Results:")
    print("-" * 80)
    
    # Format the output for readability
    display_df = results_df[["name", "brier", "delta_vs_baseline", "n_predictions"]].copy()
    display_df["brier"] = display_df["brier"].round(4)
    display_df["delta_vs_baseline"] = display_df["delta_vs_baseline"].round(4)
    
    print(display_df.to_string(index=False))

if __name__ == "__main__":
    main()
