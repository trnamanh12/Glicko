"""Script to evaluate and compare Glicko models.

This script implements the V2 Ablation Protocol defined in Specification.md,
evaluating baseline Glicko-2 models against all V2 extensions in isolation
and in combination across Team and Player rating modes.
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
from glicko.eval.backtest import run_backtest


def _display_columns(results_df):
    preferred = [
        "name",
        "brier",
        "brier_scalar",
        "delta_vs_baseline",
        "multiclass_log_loss",
        "rps",
        "market_brier",
        "market_delta",
        "bss_vs_market",
        "market_multiclass_log_loss",
        "market_rps",
        "n_predictions",
        "n_1x2_predictions",
    ]
    legacy_fallbacks = {
        "brier_scalar": ["brier"],
    }

    selected: list[str] = []
    for col in preferred:
        if col in results_df.columns:
            selected.append(col)
            continue
        for alias in legacy_fallbacks.get(col, []):
            if alias in results_df.columns:
                selected.append(alias)
                break
    return selected


def _format_and_print_results(title, results_df):
    print(f"\n{title}:")
    print("-" * 120)

    display_df = results_df[_display_columns(results_df)].copy()
    round_cols = [
        "brier", "brier_scalar", "delta_vs_baseline", "multiclass_log_loss",
        "rps", "market_brier", "market_delta", "bss_vs_market",
        "market_multiclass_log_loss", "market_rps"
    ]
    for col in round_cols:
        if col in display_df.columns:
            display_df[col] = display_df[col].round(4)

    # Use to_string but handle nan values gracefully
    print(display_df.to_string(index=False, na_rep="NaN"))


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
    
    out_dir = Path(__file__).parent / "output" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. TEAM MODE ABLATION
    # -------------------------------------------------------------------------
    print("\nPreparing Team Mode Ablation Suite...")
    team_baseline_config = GlickoConfig(
        rating_system="glicko2",
        rating_mode="team",
        period_mode="per_match",
        # home_advantage_R=60.0,
        tau=0.5,
    )

    team_configs = {
        # "+ Market Benchmark": GlickoConfig(
        #     rating_system="glicko2", rating_mode="team", period_mode="per_match",
        #     home_advantage_R=60.0, tau=0.5,
        #     market_benchmark_enabled=True,
        # ),
        # "+ Margin of Victory": GlickoConfig(
        #     rating_system="glicko2", rating_mode="team", period_mode="per_match",
        #     home_advantage_R=60.0, tau=0.5,
        #     mov_enabled=True, mov_lambda=0.7,
        # ),
        # "+ Ordered Logit Draw Model": GlickoConfig(
        #     rating_system="glicko2", rating_mode="team", period_mode="per_match",
        #     home_advantage_R=60.0, tau=0.5,
        #     draw_model="ordered_logit",
        # ),
        # "+ Tactical Covariate": GlickoConfig(
        #     rating_system="glicko2", rating_mode="team", period_mode="per_match",
        #     home_advantage_R=60.0, tau=0.5,
        #     tactical_covariate_enabled=True,
        # ),
        # "+ Dominance Weighting": GlickoConfig(
        #     rating_system="glicko2", rating_mode="team", period_mode="per_match",
        #     home_advantage_R=60.0, tau=0.5,
        #     dominance_weighting_enabled=True, dominance_kappa=0.3,
        # ),
        # "+ Form Tracker": GlickoConfig(
        #     rating_system="glicko2", rating_mode="team", period_mode="per_match",
        #     home_advantage_R=60.0, tau=0.5,
        #     form_enabled=True, form_rho=0.85, form_beta_R=50.0,
        # ),
        "V2 Fully Extended (Team)": GlickoConfig(
            rating_system="glicko2", rating_mode="team", period_mode="per_match",
            team_home_advantage_enabled=True, tau=0.5,
            market_benchmark_enabled=True,
            mov_enabled=True, mov_lambda=0.7,
            draw_model="ordered_logit",
            tactical_covariate_enabled=True,
            dominance_weighting_enabled=True, dominance_kappa=0.3,
            form_enabled=True, form_rho=0.85, form_beta_R=50.0,
        )
    }

    print("Running Team Mode Ablation...")
    team_results_df = run_ablation(
        matches_df=matches_df,
        base_config=team_baseline_config,
        configs=team_configs,
        include_baseline=True,
        team_attributes_csv=str(dataset_dir / "Team_Attributes.csv"),
    )
    _format_and_print_results("Team Mode Ablation Results", team_results_df)
    team_results_df.to_csv(out_dir / "team_ablation_results.csv", index=False)

    print("\nRunning final deep evaluation on 'V2 Fully Extended (Team)' to extract artifacts...")
    run_backtest(
        matches_df,
        team_configs["V2 Fully Extended (Team)"],
        output_dir=str(out_dir / "full_team_artifacts"),
        return_predictions=False,
        team_attributes_csv=str(dataset_dir / "Team_Attributes.csv"),
    )
    print(f"Artifacts saved to {out_dir / 'full_team_artifacts'}")

    # -------------------------------------------------------------------------
    # 2. PLAYER MODE ABLATION
    # -------------------------------------------------------------------------
    print("\nPreparing Player Mode Ablation Suite...")
    player_baseline_config = GlickoConfig(
        rating_system="glicko2",
        rating_mode="player",
        period_mode="per_match",
        home_advantage_R=60.0,
        tau=0.5,
    )

    player_configs = {
        # "+ FIFA Priors": GlickoConfig(
        #     rating_system="glicko2", rating_mode="player", period_mode="per_match",
        #     home_advantage_R=60.0, tau=0.5,
        #     fifa_prior_enabled=True,
        # ),
        # "+ Position Weights": GlickoConfig(
        #     rating_system="glicko2", rating_mode="player", period_mode="per_match",
        #     home_advantage_R=60.0, tau=0.5,
        #     position_weights_enabled=True,
        # ),
        # "+ Age Volatility": GlickoConfig(
        #     rating_system="glicko2", rating_mode="player", period_mode="per_match",
        #     home_advantage_R=60.0, tau=0.5,
        #     age_volatility_enabled=True,
        # ),
        "V2 Fully Extended (Player)": GlickoConfig(
            rating_system="glicko2", rating_mode="player", period_mode="per_match",
            team_home_advantage_enabled=True, tau=0.5,
            market_benchmark_enabled=True,
            mov_enabled=True, mov_lambda=0.7,
            draw_model="ordered_logit",
            tactical_covariate_enabled=True,
            dominance_weighting_enabled=True, dominance_kappa=0.3,
            form_enabled=True, form_rho=0.85, form_beta_R=50.0,
            fifa_prior_enabled=True,
            position_weights_enabled=True,
            age_volatility_enabled=True,
        )
    }

    print("\nRunning Player Mode Ablation (this may take a while)...")
    player_results_df = run_ablation(
        matches_df=matches_df,
        base_config=player_baseline_config,
        configs=player_configs,
        include_baseline=True,
        team_attributes_csv=str(dataset_dir / "Team_Attributes.csv"),
        player_csv=str(dataset_dir / "Player.csv"),
        player_attributes_csv=str(dataset_dir / "Player_Attributes.csv"),
    )
    _format_and_print_results("Player Mode Ablation Results", player_results_df)
    player_results_df.to_csv(out_dir / "player_ablation_results.csv", index=False)

    print("\nRunning final deep evaluation on 'V2 Fully Extended (Player)' to extract artifacts...")
    run_backtest(
        matches_df,
        player_configs["V2 Fully Extended (Player)"],
        output_dir=str(out_dir / "full_player_artifacts"),
        return_predictions=False,
        team_attributes_csv=str(dataset_dir / "Team_Attributes.csv"),
        player_csv=str(dataset_dir / "Player.csv"),
        player_attributes_csv=str(dataset_dir / "Player_Attributes.csv"),
    )
    print(f"Artifacts saved to {out_dir / 'full_player_artifacts'}")

    print(f"\nAll artifacts and result tables have been saved to {out_dir}")

if __name__ == "__main__":
    main()
