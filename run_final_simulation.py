import sys
from pathlib import Path

# Ensure src/ is importable
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from glicko.config import GlickoConfig
from glicko.data.loader import load_matches_csv
from glicko.eval.simulation import run_live_season_simulation

def main():
    # 1. Define the Optimized Final Config (P*)
    # Extracted from evaluation results (step5b_realign.csv)
    config = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_stage",
        initial_R=1500.0,
        initial_RD=350.0,
        rd_max=350.0,
        home_advantage_R=90,
        tau=0.9,
        # Update-time Extensions
        mov_enabled=True,
        mov_model="surprise_adjusted",
        mov_lambda=0.5,
        dominance_weighting_enabled=True,
        dominance_kappa=0.5,
        shock_enabled=True,
        shock_season_decay=0.95,
        shock_season_rd_boost=15,
        # Calibration (Draw Model)
        draw_model="ordered_logit",
        ordered_logit_min_matches=200,
        ordered_logit_l2=0.01,
        # Simulation restricts: market and stacking must be disabled
        market_benchmark_enabled=False,
        stacking_enabled=False
    )

    # 2. Paths
    dataset_dir = Path(__file__).resolve().parent / "dataset"
    match_csv = str(dataset_dir / "Premier_League_Match.csv")
    team_csv = str(dataset_dir / "Team.csv")
    output_dir = Path(__file__).resolve().parent / "output" / "simulations" / "final_p_star"

    # 3. Load Data
    print(f"Loading match data from {match_csv}...")
    matches_df = load_matches_csv(match_csv)

    # 4. Run Simulations for multiple seasons
    seasons = ["2013/2014", "2014/2015", "2015/2016"]
    after_stage = 19
    n_sims = 10_000
    
    all_metrics = []

    for season in seasons:
        season_dir = output_dir / season.replace("/", "_")
        print(f"\n>>> Running Monte Carlo simulation for {season} after stage {after_stage}...")
        
        result = run_live_season_simulation(
            matches_df=matches_df,
            config=config,
            season=season,
            after_stage=after_stage,
            n_simulations=n_sims,
            seed=1, 
            output_dir=season_dir,
            team_csv=team_csv,
            refit_draw_model=False
        )

        metrics = result["simulation_metrics"]
        all_metrics.append(metrics)
        
        summary = result["simulation_summary"]
        print(f"[{season}] Top 3 Expected Standings:")
        print(summary.head(3)[["team_name", "mean_simulated_points", "actual_points", "title_prob"]])

    # 5. Aggregate Summary
    print("\n" + "="*40)
    print("=== AGGREGATE SIMULATION METRICS ===")
    print("="*40)
    
    import pandas as pd
    metrics_df = pd.DataFrame(all_metrics)
    avg_metrics = metrics_df.mean(numeric_only=True)
    
    print(f"Average MAE Points:           {avg_metrics['mae_points']:.2f}")
    print(f"Average RMSE Points:          {avg_metrics['rmse_points']:.2f}")
    print(f"Average Mean Abs Rank Error:  {avg_metrics['mean_abs_rank_error']:.2f}")
    print(f"Average Spearman Correlation: {avg_metrics['spearman_rank_correlation']:.4f}")
    print(f"Average Kendall Correlation:  {avg_metrics['kendall_rank_correlation']:.4f}")

    print(f"\nAll results saved under: {output_dir}")

if __name__ == "__main__":
    main()
