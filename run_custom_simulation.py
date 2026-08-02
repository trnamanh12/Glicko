"""Script to simulate and evaluate any custom Glicko season standings configuration dynamically.

This tool automatically detects all fields in `GlickoConfig` using the Python dataclasses
API, allowing users to override any parameter via command-line arguments, JSON config files,
or pre-defined model presets (such as the optimal configuration P*).
It supports both frozen mode and live mode simulations.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import typing
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Sequence, Union, get_args, get_origin

# Ensure the src directory is in the Python path when running from the repo root
src_dir = Path(__file__).resolve().parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from glicko.config import GlickoConfig
from glicko.data.loader import load_matches_csv
from glicko.eval.simulation import run_live_season_simulation, run_season_simulation

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# --- Helper Parsers for Nullable Types ---
def nullable_float(val: Any) -> float | None:
    if val is None or str(val).lower() in ("none", "null", "undefined", ""):
        return None
    return float(val)


def nullable_int(val: Any) -> int | None:
    if val is None or str(val).lower() in ("none", "null", "undefined", ""):
        return None
    return int(val)


def resolve_type_and_choices(field_type: Any) -> tuple[Any, Sequence[Any] | None, bool]:
    """Inspects a field's type annotation and returns:
    
    1. The type converter callable (or type constructor).
    2. A sequence of choices if it is a Literal, otherwise None.
    3. A boolean indicating whether it is a sequence/collection type (requires nargs="+").
    """
    origin = get_origin(field_type)

    # Handle Union types (e.g. float | None or typing.Union[int, None])
    if origin is Union or str(origin) == "typing.Union" or hasattr(origin, "__or__"):
        args = get_args(field_type)
        # Filter out NoneType to find the active base type
        non_none_args = [a for a in args if a is not type(None)]
        if len(non_none_args) == 1:
            sub_type = non_none_args[0]
            if sub_type is float:
                return nullable_float, None, False
            elif sub_type is int:
                return nullable_int, None, False
            else:
                return sub_type, None, False
        # Fallback to string for complex unions
        return str, None, False

    # Handle Literals
    if origin is Literal or str(origin) == "typing.Literal":
        choices = get_args(field_type)
        item_type = type(choices[0]) if choices else str
        return item_type, choices, False

    # Handle Sequences (e.g. Sequence[str])
    if origin is Sequence or str(origin) in ("typing.Sequence", "collections.abc.Sequence"):
        args = get_args(field_type)
        item_type = args[0] if args else str
        return item_type, None, True

    # Simple Types
    return field_type, None, False


# --- Configuration Presets ---
PRESETS = {
    "optimal": {
        "rating_system": "glicko2",
        "period_mode": "per_stage",
        "home_advantage_R": 90.0,
        "tau": 0.9,
        "mov_enabled": True,
        "mov_model": "surprise_adjusted",
        "dominance_weighting_enabled": True,
        "shock_enabled": True,
        "draw_model": "ordered_logit",
        "form_enabled": False,
        "unbeaten_enabled": False,
    },
    "p_star": {
        "rating_system": "glicko2",
        "period_mode": "per_stage",
        "home_advantage_R": 90.0,
        "tau": 0.9,
        "mov_enabled": True,
        "mov_model": "surprise_adjusted",
        "dominance_weighting_enabled": True,
        "shock_enabled": True,
        "draw_model": "ordered_logit",
        "form_enabled": False,
        "unbeaten_enabled": False,
    },
    "glicko1_baseline": {
        "rating_system": "glicko1",
        "c": 15.0,
        "period_mode": "per_stage",
        "mov_enabled": False,
        "dominance_weighting_enabled": False,
        "shock_enabled": False,
        "draw_model": "none",
        "form_enabled": False,
        "unbeaten_enabled": False,
    },
    "glicko2_baseline": {
        "rating_system": "glicko2",
        "tau": 0.9,
        "period_mode": "per_stage",
        "mov_enabled": False,
        "dominance_weighting_enabled": False,
        "shock_enabled": False,
        "draw_model": "none",
        "form_enabled": False,
        "unbeaten_enabled": False,
    }
}


def main() -> None:
    # 1. Inspect GlickoConfig to build CLI parser dynamically
    parser = argparse.ArgumentParser(
        description="Run Monte Carlo season standings simulations on custom Glicko configurations dynamically.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Core CLI arguments (not part of GlickoConfig)
    meta_group = parser.add_argument_group("Runner Meta Options")
    meta_group.add_argument(
        "--preset",
        type=str,
        choices=list(PRESETS.keys()),
        help="Use a pre-defined configuration preset (e.g. 'optimal' for P*)",
    )
    meta_group.add_argument(
        "--config-file",
        type=str,
        help="Path to a JSON configuration file to load overrides from",
    )
    meta_group.add_argument(
        "--season",
        type=str,
        required=True,
        help="Target season string to simulate, e.g. '2015/2016'.",
    )
    meta_group.add_argument(
        "--after-stage",
        type=int,
        required=True,
        help="Cutoff stage (inclusive). Matches after this stage are simulated.",
    )
    meta_group.add_argument(
        "--live",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to use live simulation (predict -> sample -> update per period) or frozen mode.",
    )
    meta_group.add_argument(
        "--n",
        type=int,
        default=10000,
        help="Number of Monte Carlo simulations to run.",
    )
    meta_group.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RNG seed for reproducibility.",
    )
    meta_group.add_argument(
        "--no-refit-draw",
        action="store_true",
        default=False,
        help="Disable draw model refitting during live simulation.",
    )
    meta_group.add_argument(
        "--run-name",
        type=str,
        help="Custom run folder name under 'output/custom_simulations/'",
    )
    meta_group.add_argument(
        "--matches-csv",
        type=str,
        help="Path to custom match CSV dataset",
    )
    meta_group.add_argument(
        "--team-csv",
        type=str,
        help="Path to custom Team.csv dataset for team names",
    )
    meta_group.add_argument(
        "--team-attributes-csv",
        type=str,
        help="Path to custom Team_Attributes.csv dataset",
    )
    meta_group.add_argument(
        "--player-csv",
        type=str,
        help="Path to custom Player.csv dataset",
    )
    meta_group.add_argument(
        "--player-attributes-csv",
        type=str,
        help="Path to custom Player_Attributes.csv dataset",
    )

    # GlickoConfig dynamic arguments
    config_group = parser.add_argument_group("GlickoConfig Fields (Dynamically Inspected)")
    
    # Track the mapped field names to filter them out during merging
    config_field_names = set()
    
    type_hints = typing.get_type_hints(GlickoConfig)

    for f in dataclasses.fields(GlickoConfig):
        config_field_names.add(f.name)
        cli_name = f.name.replace("_", "-")
        actual_type = type_hints[f.name]
        resolved_type, choices, is_sequence = resolve_type_and_choices(actual_type)

        help_msg = f"Override {f.name}"
        if choices:
            help_msg += f" (choices: {choices})"

        # Handle booleans using BooleanOptionalAction
        if resolved_type is bool:
            config_group.add_argument(
                f"--{cli_name}",
                action=argparse.BooleanOptionalAction,
                dest=f.name,
                default=argparse.SUPPRESS,
                help=help_msg,
            )
        # Handle sequences
        elif is_sequence:
            config_group.add_argument(
                f"--{cli_name}",
                type=resolved_type,
                nargs="+",
                dest=f.name,
                default=argparse.SUPPRESS,
                help=help_msg,
            )
        # Handle regular inputs
        else:
            config_group.add_argument(
                f"--{cli_name}",
                type=resolved_type,
                choices=choices,
                dest=f.name,
                default=argparse.SUPPRESS,
                help=help_msg,
            )

    args = parser.parse_args()

    # --- Multi-Tiered Parameters Merging ---
    print("\033[94m\033[1m[1/4] Merging configurations...\033[0m")
    
    # Tier 1: Initialize base configuration defaults
    default_config = GlickoConfig()
    params = {f.name: getattr(default_config, f.name) for f in dataclasses.fields(GlickoConfig)}

    # Tier 2: Apply presets
    if args.preset:
        print(f"Applying preset: \033[92m{args.preset}\033[0m")
        params.update(PRESETS[args.preset])

    # Tier 3: Apply config file
    if args.config_file:
        config_file_path = Path(args.config_file)
        if not config_file_path.exists():
            print(f"\033[91m[ERROR] Config file not found at {args.config_file}\033[0m")
            sys.exit(1)
        print(f"Loading configuration file: \033[92m{args.config_file}\033[0m")
        try:
            with open(config_file_path, "r", encoding="utf-8") as f:
                loaded_dict = json.load(f)
            # Filter loaded keys to valid dataclass fields
            valid_loaded = {k: v for k, v in loaded_dict.items() if k in config_field_names}
            params.update(valid_loaded)
        except Exception as e:
            print(f"\033[91m[ERROR] Failed to parse JSON config: {e}\033[0m")
            sys.exit(1)

    # Tier 4: Apply CLI overrides (args.field_name will only be present if explicitly provided)
    cli_overrides = vars(args)
    overridden_keys = []
    for k, v in cli_overrides.items():
        if k in config_field_names:
            params[k] = v
            overridden_keys.append(k)

    if overridden_keys:
        print(f"CLI Parameter overrides: {', '.join(f'\033[93m{k}\033[0m' for k in overridden_keys)}")

    # Special logic for glicko1 baseline 'c' parameter adjustment if rating system is overridden to Glicko1
    if params.get("rating_system") == "glicko1" and params.get("c") is None:
        import math
        params["c"] = math.sqrt((350**2 - 50**2) / 50)
        print("Glicko-1 active: Auto-assigning default 'c' value.")

    # Instantiate and validate final GlickoConfig
    try:
        config = GlickoConfig(**params)
    except ValueError as e:
        print(f"\n\033[91m\033[1m[CONFIG ERROR] Invalid configuration: {e}\033[0m\n")
        sys.exit(1)

    # 2. Setup paths and load match dataset
    print("\n\033[94m\033[1m[2/4] Resolving datasets...\033[0m")
    dataset_dir = Path(__file__).resolve().parent / "dataset"
    
    matches_csv = Path(args.matches_csv) if args.matches_csv else dataset_dir / "Premier_League_Match.csv"
    team_csv = Path(args.team_csv) if args.team_csv else dataset_dir / "Team.csv"
    team_attrs = Path(args.team_attributes_csv) if args.team_attributes_csv else dataset_dir / "Team_Attributes.csv"
    player_csv = Path(args.player_csv) if args.player_csv else dataset_dir / "Player.csv"
    player_attrs = Path(args.player_attributes_csv) if args.player_attributes_csv else dataset_dir / "Player_Attributes.csv"

    if not matches_csv.exists():
        print(f"\033[91m[ERROR] Match dataset not found at {matches_csv}\033[0m")
        sys.exit(1)

    print(f"Loading matches from: \033[92m{matches_csv.name}\033[0m")
    matches_df = load_matches_csv(str(matches_csv))
    print(f"Loaded {len(matches_df)} matches successfully.")

    # 3. Setup output folder
    print("\n\033[94m\033[1m[3/4] Preparing output directory...\033[0m")
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_label = "live" if args.live else "frozen"
    
    if args.run_name:
        run_folder_name = args.run_name
    else:
        safe_season = str(args.season).replace("/", "_")
        run_folder_name = f"sim_{safe_season}_after_stage_{args.after_stage}_{mode_label}_{run_timestamp}"
        
    output_dir = Path(__file__).resolve().parent / "output" / "custom_simulations" / run_folder_name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results will be exported to: \033[92m{output_dir}\033[0m")

    # Save exact configuration dictionary used for complete reproducibility
    config_output_path = output_dir / "config_run.json"
    
    # Helper to serialize parameters safely (handling sequence default_factory fields)
    def clean_params(d: dict[str, Any]) -> dict[str, Any]:
        result = {}
        for k, v in d.items():
            if isinstance(v, (list, tuple)):
                result[k] = list(v)
            else:
                result[k] = v
        return result

    with open(config_output_path, "w", encoding="utf-8") as f:
        json.dump(clean_params(params), f, indent=4)
    print(f"Configuration profile saved to: \033[92m{config_output_path.name}\033[0m")

    # Print a beautiful ASCII summary of active configuration fields
    print("\n" + "═" * 60)
    print(f" Active Glicko Model Configuration: {args.preset or 'custom'} ".center(60, "═"))
    print("═" * 60)
    summary_fields = [
        ("rating_system", config.rating_system),
        ("rating_mode", config.rating_mode),
        ("period_mode", config.period_mode),
        ("home_advantage_R", config.home_advantage_R),
        ("tau", config.tau if config.rating_system == "glicko2" else "N/A"),
        ("c", config.c if config.rating_system == "glicko1" else "N/A"),
        ("mov_enabled", config.mov_enabled),
        ("draw_model", config.draw_model),
        ("dominance_weighting_enabled", config.dominance_weighting_enabled),
        ("shock_enabled", config.shock_enabled),
        ("form_enabled", config.form_enabled),
        ("unbeaten_enabled", config.unbeaten_enabled),
    ]
    for label, val in summary_fields:
        print(f" │ {label:<30} : \033[92m{val}\033[0m")
    print("═" * 60)

    # 4. Execute Simulation Orchestration
    print(f"\n\033[94m\033[1m[4/4] Executing Monte Carlo Standings Simulation ({mode_label} mode)...\033[0m")
    logger.info(
        "Running %s simulation: season=%s, after_stage=%d, n=%d, seed=%d",
        mode_label, args.season, args.after_stage, args.n, args.seed,
    )

    if args.live:
        result = run_live_season_simulation(
            matches_df=matches_df,
            config=config,
            season=args.season,
            after_stage=args.after_stage,
            n_simulations=args.n,
            seed=args.seed,
            refit_draw_model=not args.no_refit_draw,
            output_dir=str(output_dir),
            team_csv=str(team_csv) if team_csv.exists() else None,
            team_attributes_csv=str(team_attrs) if team_attrs.exists() else None,
            player_csv=str(player_csv) if player_csv.exists() else None,
            player_attributes_csv=str(player_attrs) if player_attrs.exists() else None,
        )
    else:
        result = run_season_simulation(
            matches_df=matches_df,
            config=config,
            season=args.season,
            after_stage=args.after_stage,
            n_simulations=args.n,
            seed=args.seed,
            output_dir=str(output_dir),
            team_csv=str(team_csv) if team_csv.exists() else None,
            team_attributes_csv=str(team_attrs) if team_attrs.exists() else None,
            player_csv=str(player_csv) if player_csv.exists() else None,
            player_attributes_csv=str(player_attrs) if player_attrs.exists() else None,
        )

    # 5. Display Beautiful standings summary and metrics
    print("\n" + "╔" + "═" * 98 + "╗")
    print("║" + f" SIMULATED SEASON STANDINGS SUMMARY ({mode_label.upper()} MODE) ".center(98, " ") + "║")
    print("╚" + "═" * 98 + "╝")
    print(f"Season: {args.season}, Cutoff: After stage {args.after_stage}")
    print(f"Runs: {args.n}, Seed: {args.seed}")
    print(f"Remaining fixtures simulated: {result['simulation_metrics']['n_remaining_fixtures']}")
    print()

    summary_df = result["simulation_summary"]
    # Formatting selected columns beautifully
    columns_to_print = [
        "team_name", "start_points", "actual_points", "mean_simulated_points", 
        "points_lo_5", "points_hi_95", "mean_rank", "actual_rank", 
        "title_prob", "top4_prob", "bottom3_prob"
    ]
    pd_options = {"display.max_columns": None, "display.width": 1000}
    import contextlib
    @contextlib.contextmanager
    def pandas_options():
        import pandas as pd
        old_opts = {}
        for k, v in pd_options.items():
            old_opts[k] = pd.get_option(k)
            pd.set_option(k, v)
        try:
            yield
        finally:
            for k, v in old_opts.items():
                pd.set_option(k, v)

    with pandas_options():
        print(summary_df[columns_to_print].to_string(index=False, formatters={
            "mean_simulated_points": lambda x: f"{x:.2f}",
            "points_lo_5": lambda x: f"{x:.0f}",
            "points_hi_95": lambda x: f"{x:.0f}",
            "mean_rank": lambda x: f"{x:.2f}",
            "actual_rank": lambda x: f"{x:.1f}" if not typing.TYPE_CHECKING and x == x else "N/A",
            "title_prob": lambda x: f"{x:.3f}",
            "top4_prob": lambda x: f"{x:.3f}",
            "bottom3_prob": lambda x: f"{x:.3f}"
        }))
    print()

    print("╔" + "═" * 58 + "╗")
    print("║" + " SIMULATION ACCURACY & CALIBRATION METRICS ".center(58, " ") + "║")
    print("╠" + "═" * 32 + "╦" + "═" * 25 + "╣")
    
    metrics = result["simulation_metrics"]
    metrics_list = [
        ("MAE Points", metrics["mae_points"]),
        ("RMSE Points", metrics["rmse_points"]),
        ("Mean Abs Rank Error", metrics["mean_abs_rank_error"]),
        ("Spearman Rank Correlation", metrics["spearman_rank_correlation"]),
        ("Kendall Rank Correlation", metrics["kendall_rank_correlation"]),
    ]

    for label, val in metrics_list:
        if isinstance(val, float):
            formatted_val = f"{val:.5f}"
        else:
            formatted_val = str(val)
        print(f"║ {label:<30} ║ \033[92m{formatted_val:>23}\033[0m ║")

    print("╚" + "═" * 32 + "╩" + "═" * 25 + "╝")

    print("\n\033[92m\033[1mSimulation execution completed successfully!\033[0m")
    print("Generated Artifacts:")
    for name, path in result.get("artifacts", {}).items():
        print(f" ─ \033[94m{name:<25}\033[0m: {path}")
    print()


if __name__ == "__main__":
    main()
