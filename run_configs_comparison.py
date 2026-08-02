#!/usr/bin/env python3
"""Script to run, evaluate, and compare multiple Glicko configurations against a baseline config.

This script supports comparing predefined presets, sweeping a parameter, running a multi-parameter
grid search, or loading custom comparison configurations from a JSON file. Results are displayed in a
beautiful, color-coded terminal table and saved to CSV and Markdown reports for deep analysis.
"""

import argparse
import dataclasses
import itertools
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Sequence, Union, get_args, get_origin

# Ensure the src directory is in the Python path
src_dir = Path(__file__).resolve().parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

import pandas as pd

from glicko.config import GlickoConfig
from glicko.data.loader import load_matches_csv
from glicko.eval.backtest import run_backtest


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
    3. A boolean indicating whether it is a sequence/collection type.
    """
    origin = get_origin(field_type)

    # Handle Union types (e.g. float | None or typing.Union[int, None])
    if origin is Union or str(origin) == "typing.Union" or hasattr(origin, "__or__"):
        args = get_args(field_type)
        non_none_args = [a for a in args if a is not type(None)]
        if len(non_none_args) == 1:
            sub_type = non_none_args[0]
            if sub_type is float:
                return nullable_float, None, False
            elif sub_type is int:
                return nullable_int, None, False
            else:
                return sub_type, None, False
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
        "home_advantage_R": 0.0,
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
        "home_advantage_R": 0.0,
        "mov_enabled": False,
        "dominance_weighting_enabled": False,
        "shock_enabled": False,
        "draw_model": "none",
        "form_enabled": False,
        "unbeaten_enabled": False,
    }
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run backtests and compare multiple configurations against a baseline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 1. Runner Options Group
    runner_group = parser.add_argument_group("Runner Control Options")
    runner_group.add_argument(
        "--baseline-preset",
        type=str,
        choices=list(PRESETS.keys()),
        help="Use a preset for the baseline configuration.",
    )
    runner_group.add_argument(
        "--baseline-config-file",
        type=str,
        help="Path to a JSON file containing baseline config overrides.",
    )
    runner_group.add_argument(
        "--compare-presets",
        action="store_true",
        help="Directly compare standard presets (optimal, glicko1_baseline, glicko2_baseline).",
    )
    runner_group.add_argument(
        "--compare-configs-file",
        type=str,
        help="Path to a JSON file containing named configs to compare.",
    )
    runner_group.add_argument(
        "--sweep-param",
        type=str,
        nargs="+",
        help="Field name(s) in GlickoConfig to sweep (e.g. 'home_advantage_R'). Supports multi-param grid search.",
    )
    runner_group.add_argument(
        "--sweep-values",
        type=str,
        nargs="+",
        help="Values corresponding to the sweep parameters. Split multiple values with space or commas. "
             "For multiple parameters, specify value lists as space-separated strings, e.g. '0 30 90' '0.5 0.9'.",
    )
    runner_group.add_argument(
        "--grid-search",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If true and multiple sweep-params are provided, sweeps the Cartesian product grid of all values.",
    )
    runner_group.add_argument(
        "--eval-seasons",
        type=str,
        nargs="+",
        help="Seasons to evaluate on (e.g. '2013/2014 2014/2015 2015/2016'). Default: evaluate on all backtested seasons.",
    )
    runner_group.add_argument(
        "--matches-csv",
        type=str,
        help="Path to Premier League matches CSV dataset.",
    )
    runner_group.add_argument(
        "--team-attributes-csv",
        type=str,
        help="Path to Team_Attributes.csv.",
    )
    runner_group.add_argument(
        "--player-csv",
        type=str,
        help="Path to Player.csv.",
    )
    runner_group.add_argument(
        "--player-attributes-csv",
        type=str,
        help="Path to Player_Attributes.csv.",
    )
    runner_group.add_argument(
        "--output-name",
        type=str,
        help="Custom comparison run folder name.",
    )
    runner_group.add_argument(
        "--include-historical-ratings",
        action="store_true",
        help="Whether to output full chronological rating histories (speeds up comparisons if False).",
    )

    # 2. Dynamic Baseline Overrides Group
    baseline_group = parser.add_argument_group("Baseline GlickoConfig Overrides (Dynamically Inspected)")
    
    import typing
    type_hints = typing.get_type_hints(GlickoConfig)
    
    for f in dataclasses.fields(GlickoConfig):
        cli_name = f.name.replace("_", "-")
        actual_type = type_hints[f.name]
        resolved_type, choices, is_sequence = resolve_type_and_choices(actual_type)

        help_msg = f"Override baseline {f.name}"
        if choices:
            help_msg += f" (choices: {choices})"

        if resolved_type is bool:
            baseline_group.add_argument(
                f"--baseline-{cli_name}",
                action=argparse.BooleanOptionalAction,
                dest=f"baseline_override_{f.name}",
                default=argparse.SUPPRESS,
                help=help_msg,
            )
        elif is_sequence:
            baseline_group.add_argument(
                f"--baseline-{cli_name}",
                type=resolved_type,
                nargs="+",
                dest=f"baseline_override_{f.name}",
                default=argparse.SUPPRESS,
                help=help_msg,
            )
        else:
            baseline_group.add_argument(
                f"--baseline-{cli_name}",
                type=resolved_type,
                choices=choices,
                dest=f"baseline_override_{f.name}",
                default=argparse.SUPPRESS,
                help=help_msg,
            )

    return parser


def parse_sweep_value(val_str: str, field_type: Any) -> Any:
    """Parses a string representing a swept value to the actual required GlickoConfig field type."""
    resolved_type, choices, is_sequence = resolve_type_and_choices(field_type)
    val_str = val_str.strip()
    
    # Handle Boolean values
    if resolved_type is bool:
        if val_str.lower() in ("true", "1", "yes", "t"):
            return True
        return False
    
    # Handle nullable float/int
    if resolved_type == nullable_float:
        return nullable_float(val_str)
    if resolved_type == nullable_int:
        return nullable_int(val_str)

    # Cast normally
    try:
        return resolved_type(val_str)
    except (ValueError, TypeError):
        return val_str


def get_field_type_by_name(field_name: str) -> Any:
    """Gets the annotated type of a GlickoConfig field."""
    import typing
    type_hints = typing.get_type_hints(GlickoConfig)
    if field_name in type_hints:
        return type_hints[field_name]
    raise KeyError(f"GlickoConfig has no field named {field_name}")


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    print("\033[94m\033[1m[1/5] Building Baseline Configuration...\033[0m")
    
    # 1. Build Baseline Configuration
    # Step 1: Base defaults
    default_config = GlickoConfig()
    baseline_params = {f.name: getattr(default_config, f.name) for f in dataclasses.fields(GlickoConfig)}

    # Step 2: Apply preset baseline
    if args.baseline_preset:
        print(f"Applying baseline preset: \033[92m{args.baseline_preset}\033[0m")
        baseline_params.update(PRESETS[args.baseline_preset])

    # Step 3: Apply baseline config file
    if args.baseline_config_file:
        config_file_path = Path(args.baseline_config_file)
        if not config_file_path.exists():
            print(f"\033[91m[ERROR] Baseline config file not found at {args.baseline_config_file}\033[0m")
            sys.exit(1)
        print(f"Loading baseline configuration file: \033[92m{args.baseline_config_file}\033[0m")
        try:
            with open(config_file_path, "r", encoding="utf-8") as f:
                loaded_dict = json.load(f)
            valid_loaded = {k: v for k, v in loaded_dict.items() if k in baseline_params}
            baseline_params.update(valid_loaded)
        except Exception as e:
            print(f"\033[91m[ERROR] Failed to parse baseline JSON config: {e}\033[0m")
            sys.exit(1)

    # Step 4: Apply command line overrides (prefixed with `--baseline-`)
    cli_vars = vars(args)
    for f in dataclasses.fields(GlickoConfig):
        dest_name = f"baseline_override_{f.name}"
        if dest_name in cli_vars:
            baseline_params[f.name] = cli_vars[dest_name]
            print(f"Baseline override: \033[93m{f.name}\033[0m = \033[92m{cli_vars[dest_name]}\033[0m")

    # Instantiate baseline config
    try:
        baseline_config = GlickoConfig(**baseline_params)
    except ValueError as e:
        print(f"\n\033[91m\033[1m[BASELINE CONFIG ERROR] Invalid baseline configuration: {e}\033[0m\n")
        sys.exit(1)

    print("\033[94m\033[1m[2/5] Constructing Comparison Configurations...\033[0m")
    
    # 2. Build Comparison Configurations
    comparison_configs: Dict[str, GlickoConfig] = {}

    # Option A: Preset Comparisons
    if args.compare_presets:
        print("Enabling Preset Comparison Mode.")
        for name, preset_dict in PRESETS.items():
            # Build by overriding baseline parameters
            c_params = dict(baseline_params)
            c_params.update(preset_dict)
            try:
                comparison_configs[name] = GlickoConfig(**c_params)
            except ValueError as e:
                print(f"Skipping preset {name} due to invalid GlickoConfig: {e}")

    # Option B: Sweep / Grid Search Parameters
    elif args.sweep_param:
        if not args.sweep_values:
            print("\033[91m[ERROR] --sweep-values must be provided when --sweep-param is specified.\033[0m")
            sys.exit(1)
        
        if len(args.sweep_param) != len(args.sweep_values):
            print(f"\033[91m[ERROR] Number of sweep-params ({len(args.sweep_param)}) "
                  f"must equal number of value lists in sweep-values ({len(args.sweep_values)}).\033[0m")
            sys.exit(1)

        # Parse parameter values
        param_value_lists: List[List[Any]] = []
        for param, vals_str in zip(args.sweep_param, args.sweep_values):
            try:
                field_type = get_field_type_by_name(param)
            except KeyError:
                print(f"\033[91m[ERROR] Parameter {param} is not a valid GlickoConfig field.\033[0m")
                sys.exit(1)
            
            # Split values by commas or spaces
            delimiters = [",", " "]
            vals = [vals_str]
            for delim in delimiters:
                new_vals = []
                for val in vals:
                    new_vals.extend(val.split(delim))
                vals = [v for v in new_vals if v.strip()]
            
            parsed_vals = []
            for v in vals:
                parsed_vals.append(parse_sweep_value(v, field_type))
            
            param_value_lists.append(parsed_vals)
            print(f"Sweeping parameter \033[93m{param}\033[0m across values: {parsed_vals}")

        # Construct comparison configs
        if args.grid_search and len(args.sweep_param) > 1:
            # Grid Search (Cartesian Product)
            combinations = list(itertools.product(*param_value_lists))
            print(f"Generating Cartesian grid search combination of size {len(combinations)}.")
            for combo in combinations:
                c_params = dict(baseline_params)
                combo_name_parts = []
                for param, val in zip(args.sweep_param, combo):
                    c_params[param] = val
                    combo_name_parts.append(f"{param}={val}")
                combo_name = ", ".join(combo_name_parts)
                try:
                    comparison_configs[combo_name] = GlickoConfig(**c_params)
                except ValueError as e:
                    print(f"Skipping combo {combo_name} due to invalid GlickoConfig: {e}")
        else:
            # Single sweep or paired multi-sweep (if lengths match, sweep in lockstep)
            # If lengths don't match and not doing grid search, raise warning
            if len(args.sweep_param) > 1:
                lens = [len(l) for l in param_value_lists]
                if len(set(lens)) > 1:
                    print("\033[91m[ERROR] In paired multi-sweep mode, all sweep parameters must have the "
                          f"same number of values. Got lengths {lens}.\033[0m")
                    sys.exit(1)
                
                # Paired multi-sweep
                zip_vals = list(zip(*param_value_lists))
                for vals_tuple in zip_vals:
                    c_params = dict(baseline_params)
                    combo_name_parts = []
                    for param, val in zip(args.sweep_param, vals_tuple):
                        c_params[param] = val
                        combo_name_parts.append(f"{param}={val}")
                    combo_name = ", ".join(combo_name_parts)
                    try:
                        comparison_configs[combo_name] = GlickoConfig(**c_params)
                    except ValueError as e:
                        print(f"Skipping paired combo {combo_name} due to invalid GlickoConfig: {e}")
            else:
                # Standard single sweep
                param = args.sweep_param[0]
                for val in param_value_lists[0]:
                    c_params = dict(baseline_params)
                    c_params[param] = val
                    combo_name = f"{param}={val}"
                    try:
                        comparison_configs[combo_name] = GlickoConfig(**c_params)
                    except ValueError as e:
                        print(f"Skipping sweep value {combo_name} due to invalid GlickoConfig: {e}")

    # Option C: Load custom comparison configs from a JSON file
    elif args.compare_configs_file:
        config_path = Path(args.compare_configs_file)
        if not config_path.exists():
            print(f"\033[91m[ERROR] Comparison configs file not found at {args.compare_configs_file}\033[0m")
            sys.exit(1)
        print(f"Loading custom comparison configurations from: \033[92m{args.compare_configs_file}\033[0m")
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                loaded_compare = json.load(f)
            
            # Loaded can be list of dicts, or dict of dicts
            if isinstance(loaded_compare, dict):
                for name, overrides in loaded_compare.items():
                    c_params = dict(baseline_params)
                    c_params.update(overrides)
                    try:
                        comparison_configs[name] = GlickoConfig(**c_params)
                    except ValueError as e:
                        print(f"Skipping comparison config {name} due to invalid GlickoConfig: {e}")
            elif isinstance(loaded_compare, list):
                for idx, overrides in enumerate(loaded_compare):
                    c_params = dict(baseline_params)
                    c_params.update(overrides)
                    name = f"config_{idx}"
                    try:
                        comparison_configs[name] = GlickoConfig(**c_params)
                    except ValueError as e:
                        print(f"Skipping index {idx} due to invalid GlickoConfig: {e}")
            else:
                print("\033[91m[ERROR] Custom configs file must be a JSON dictionary or list of dicts.\033[0m")
                sys.exit(1)
        except Exception as e:
            print(f"\033[91m[ERROR] Failed to load/parse comparison JSON config: {e}\033[0m")
            sys.exit(1)

    # Option D: Fallback - ask the user or just notify no comparison specified, compare optimal
    else:
        print("No specific comparison configurations specified. Defaulting to comparing with Glicko-2 optimal preset (P*).")
        c_params = dict(baseline_params)
        c_params.update(PRESETS["optimal"])
        comparison_configs["Glicko-2 Optimal P*"] = GlickoConfig(**c_params)

    if not comparison_configs:
        print("\033[91m[ERROR] No valid configurations to compare. Exiting.\033[0m")
        sys.exit(1)

    print(f"Prepared {len(comparison_configs)} comparison configurations.")

    # 3. Setup Dataset Paths and Load Data
    print("\n\033[94m\033[1m[3/5] Resolving and Loading Datasets...\033[0m")
    dataset_dir = Path(__file__).resolve().parent / "dataset"
    matches_csv = Path(args.matches_csv) if args.matches_csv else dataset_dir / "Premier_League_Match.csv"
    team_attrs = Path(args.team_attributes_csv) if args.team_attributes_csv else dataset_dir / "Team_Attributes.csv"
    player_csv = Path(args.player_csv) if args.player_csv else dataset_dir / "Player.csv"
    player_attrs = Path(args.player_attributes_csv) if args.player_attributes_csv else dataset_dir / "Player_Attributes.csv"

    if not matches_csv.exists():
        print(f"\033[91m[ERROR] Match dataset not found at {matches_csv}\033[0m")
        sys.exit(1)

    print(f"Loading matches from: \033[92m{matches_csv.name}\033[0m")
    matches_df = load_matches_csv(str(matches_csv))
    print(f"Loaded {len(matches_df)} matches successfully.")

    # 4. Setup Output directory
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_folder_name = args.output_name if args.output_name else f"comparison_{run_timestamp}"
    output_dir = Path(__file__).resolve().parent / "output" / "comparisons" / output_folder_name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Reports will be exported to: \033[92m{output_dir}\033[0m")

    # 5. Run Evaluation Loop (Ablation Style)
    print("\n\033[94m\033[1m[4/5] Running Rolling-Origin Backtests...\033[0m")
    
    # Build ablation configuration
    eval_seasons_set = None
    if args.eval_seasons:
        # Support space and comma separated lists of seasons
        seasons_list = []
        for s in args.eval_seasons:
            seasons_list.extend([x.strip() for x in s.replace(",", " ").split(" ") if x.strip()])
        eval_seasons_set = set(seasons_list)
        print(f"Evaluating metrics on specific seasons only: {eval_seasons_set}")

    # Build backtest execution arguments
    backtest_kwargs = {
        "output_dir": None, # Do not save intermediate results inside backtest unless explicitly needed
        "include_historical_ratings": bool(args.include_historical_ratings),
    }
    if team_attrs.exists():
        backtest_kwargs["team_attributes_csv"] = str(team_attrs)
    if player_csv.exists():
        backtest_kwargs["player_csv"] = str(player_csv)
    if player_attrs.exists():
        backtest_kwargs["player_attributes_csv"] = str(player_attrs)
    if eval_seasons_set is not None:
        backtest_kwargs["eval_seasons"] = eval_seasons_set

    # Run Baseline
    print("Running baseline config...")
    baseline_res = run_backtest(matches_df, baseline_config, **backtest_kwargs)
    baseline_brier = float(baseline_res["brier"])
    baseline_rps = float(baseline_res.get("rps", float("nan")))
    baseline_log_loss = float(baseline_res.get("multiclass_log_loss", float("nan")))
    baseline_accuracy = float(baseline_res.get("accuracy", float("nan")))

    # Prepare results table rows
    results_rows = []
    
    def construct_results_row(name: str, res: dict, cfg: GlickoConfig, is_baseline: bool = False) -> dict:
        brier = float(res["brier"])
        brier_scalar = float(res.get("brier_scalar", brier))
        rps = float(res.get("rps", float("nan")))
        log_loss = float(res.get("multiclass_log_loss", float("nan")))
        accuracy = float(res.get("accuracy", float("nan")))
        bss_vs_market = float(res.get("bss_vs_market", float("nan")))

        # Deltas
        delta_brier = brier - baseline_brier
        delta_rps = rps - baseline_rps if not pd.isna(rps) and not pd.isna(baseline_rps) else float("nan")
        delta_log_loss = log_loss - baseline_log_loss if not pd.isna(log_loss) and not pd.isna(baseline_log_loss) else float("nan")
        delta_accuracy = accuracy - baseline_accuracy if not pd.isna(accuracy) and not pd.isna(baseline_accuracy) else float("nan")

        # Relative improvements in %
        rel_imp_brier = ((baseline_brier - brier) / baseline_brier * 100) if baseline_brier > 0 else 0.0
        rel_imp_rps = (((baseline_rps - rps) / baseline_rps * 100) 
                       if not pd.isna(rps) and not pd.isna(baseline_rps) and baseline_rps > 0 else float("nan"))
        rel_imp_log_loss = (((baseline_log_loss - log_loss) / baseline_log_loss * 100) 
                            if not pd.isna(log_loss) and not pd.isna(baseline_log_loss) and baseline_log_loss > 0 else float("nan"))
        rel_imp_accuracy = (((accuracy - baseline_accuracy) / baseline_accuracy * 100) 
                            if not pd.isna(accuracy) and not pd.isna(baseline_accuracy) and baseline_accuracy > 0 else float("nan"))

        return {
            "Config Name": name,
            "Is Baseline": is_baseline,
            "Brier": brier,
            "Brier (Scalar)": brier_scalar,
            "RPS": rps,
            "Log Loss (1X2)": log_loss,
            "Accuracy": accuracy,
            "BSS vs Market": bss_vs_market,
            "Δ Brier": delta_brier,
            "Δ RPS": delta_rps,
            "Δ Log Loss": delta_log_loss,
            "Δ Accuracy": delta_accuracy,
            "Rel Imp Brier (%)": rel_imp_brier,
            "Rel Imp RPS (%)": rel_imp_rps,
            "Rel Imp Log Loss (%)": rel_imp_log_loss,
            "Rel Imp Accuracy (%)": rel_imp_accuracy,
            "config": dataclasses.asdict(cfg)
        }

    # Append Baseline
    results_rows.append(construct_results_row("Baseline", baseline_res, baseline_config, is_baseline=True))

    # Run comparisons
    for name, cfg in sorted(comparison_configs.items()):
        print(f"Running config: \033[93m{name}\033[0m...")
        try:
            res = run_backtest(matches_df, cfg, **backtest_kwargs)
            results_rows.append(construct_results_row(name, res, cfg, is_baseline=False))
        except Exception as e:
            print(f"\033[91m[ERROR] Failed to run backtest for config {name}: {e}\033[0m")

    # Convert to DataFrame
    comparison_df = pd.DataFrame(results_rows)

    # Sort comparisons (baseline is always kept at index 0 or highlighted separately, but sorting comparisons by Brier)
    baseline_row = comparison_df[comparison_df["Is Baseline"] == True]
    comparison_rows = comparison_df[comparison_df["Is Baseline"] == False].sort_values("Brier")
    sorted_comparison_df = pd.concat([baseline_row, comparison_rows], ignore_index=True)

    # Save to CSV
    csv_output_path = output_dir / "comparison_results.csv"
    sorted_comparison_df.to_csv(csv_output_path, index=False)
    print(f"Saved raw comparative CSV to: \033[92m{csv_output_path}\033[0m")

    # 6. Beautiful Colored Terminal Output Table
    print("\n\033[94m\033[1m[5/5] Comparative Evaluation Summary Table\033[0m")
    print("═" * 125)
    print(f"{'Config Name':<35} │ {'Brier':<8} │ {'Brier (Sc)':<10} │ {'RPS':<8} │ {'Log Loss':<8} │ {'Accuracy':<8} │ {'BSS Market':<10} │ {'Δ Brier':<10}")
    print("═" * 125)

    def colorize_metric(val: float, baseline_val: float, ascending: bool = True) -> str:
        if pd.isna(val) or pd.isna(baseline_val):
            return "N/A     "
        delta = val - baseline_val
        formatted_val = f"{val:.5f}"
        
        if abs(delta) < 1e-7:
            # Baseline or identical
            return f"\033[93m{formatted_val}\033[0m"
        
        is_improvement = (delta < 0) if ascending else (delta > 0)
        if is_improvement:
            return f"\033[92m{formatted_val}\033[0m"  # Green
        else:
            return f"\033[91m{formatted_val}\033[0m"  # Red

    for idx, row in sorted_comparison_df.iterrows():
        name = row["Config Name"]
        if row["Is Baseline"]:
            name = f"\033[1m{name} (Baseline)\033[0m"
        else:
            name = f" ─ {name}"

        # Colorize cells
        c_brier = colorize_metric(row["Brier"], baseline_brier, ascending=True)
        c_brier_scalar = colorize_metric(row["Brier (Scalar)"], baseline_res.get("brier_scalar", baseline_brier), ascending=True)
        c_rps = colorize_metric(row["RPS"], baseline_rps, ascending=True)
        c_log_loss = colorize_metric(row["Log Loss (1X2)"], baseline_log_loss, ascending=True)
        c_accuracy = colorize_metric(row["Accuracy"], baseline_accuracy, ascending=False)
        
        # BSS vs Market (compared directly to 0.0 or just color positive green, negative red)
        bss = row["BSS vs Market"]
        c_bss = "N/A       "
        if not pd.isna(bss):
            formatted_bss = f"{bss:.5f}"
            c_bss = f"\033[92m{formatted_bss}\033[0m" if bss > 0 else f"\033[91m{formatted_bss}\033[0m"

        # Delta Brier colorizing
        delta_brier = row["Δ Brier"]
        c_delta = "0.00000   "
        if not row["Is Baseline"]:
            formatted_delta = f"{delta_brier:+.5f}"
            c_delta = f"\033[92m{formatted_delta}\033[0m" if delta_brier < 0 else f"\033[91m{formatted_delta}\033[0m"

        # Print row
        # Stripping ANSI for spacing calculation
        print(f" {name:<43} │ {c_brier} │ {c_brier_scalar} │ {c_rps} │ {c_log_loss} │ {c_accuracy} │ {c_bss} │ {c_delta}")

    print("═" * 125)
    print("\033[92mImprovement\033[0m | \033[91mRegression\033[0m | \033[93mBaseline/Neutral\033[0m\n")

    # 7. Generate beautiful Markdown Report
    md_output_path = output_dir / "comparison_report.md"
    
    with open(md_output_path, "w", encoding="utf-8") as f:
        f.write(f"# Glicko Configuration Comparative Analysis Report\n\n")
        f.write(f"Generated at: **{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}**\n\n")
        
        f.write("## 1. Executive Summary\n\n")
        # Find best comparison config
        non_baseline = sorted_comparison_df[sorted_comparison_df["Is Baseline"] == False]
        if not non_baseline.empty:
            best_row = non_baseline.iloc[0]
            best_name = best_row["Config Name"]
            best_brier = best_row["Brier"]
            improvement = best_row["Rel Imp Brier (%)"]
            
            f.write(f"Based on our rolling-origin backtest on **{matches_csv.name}**,\n")
            if best_brier < baseline_brier:
                f.write(f"the best performing model is **{best_name}** with a Brier Score of **{best_brier:.5f}**.\n")
                f.write(f"This represents a **{improvement:.3f}% relative improvement** over the baseline model (Brier: {baseline_brier:.5f}).\n\n")
            else:
                f.write(f"none of the evaluated configurations out-performed the baseline configuration (Brier: {baseline_brier:.5f}).\n")
                f.write(f"The baseline configuration remains the optimal model setup.\n\n")
        else:
            f.write("Only baseline configuration was run.\n\n")

        # Table of Configurations
        f.write("## 2. Quantitative Performance Table\n\n")
        f.write("| Configuration | Brier Score | Brier (Scalar) | RPS | Log Loss (1X2) | Accuracy | BSS vs Market | Δ Brier | Rel. Imp. (%)\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---:\n")
        
        for idx, row in sorted_comparison_df.iterrows():
            name = row["Config Name"]
            if row["Is Baseline"]:
                name = f"**{name} (Baseline)**"
            else:
                name = f"─ {name}"
                
            brier_str = f"{row['Brier']:.5f}"
            brier_scalar_str = f"{row['Brier (Scalar)']:.5f}"
            rps_str = f"{row['RPS']:.5f}" if not pd.isna(row["RPS"]) else "N/A"
            log_loss_str = f"{row['Log Loss (1X2)']:.5f}" if not pd.isna(row["Log Loss (1X2)"]) else "N/A"
            accuracy_str = f"{row['Accuracy']:.5f}" if not pd.isna(row["Accuracy"]) else "N/A"
            bss_str = f"{row['BSS vs Market']:.5f}" if not pd.isna(row["BSS vs Market"]) else "N/A"
            
            delta_str = f"{row['Δ Brier']:+.5f}" if not row["Is Baseline"] else "0.00000"
            rel_imp_str = f"{row['Rel Imp Brier (%)']:.3f}%" if not row["Is Baseline"] else "0.000%"
            
            f.write(f"| {name} | {brier_str} | {brier_scalar_str} | {rps_str} | {log_loss_str} | {accuracy_str} | {bss_str} | {delta_str} | {rel_imp_str} |\n")
        
        f.write("\n*Note: Lower values are better for Brier Score, RPS, and Log Loss. Higher values are better for Accuracy and BSS vs Market.*\n\n")
        
        # Detailed configuration parameters
        f.write("## 3. Configuration Parameters Detail\n\n")
        f.write("Below are the exact configuration profiles for each evaluated setup:\n\n")
        for idx, row in sorted_comparison_df.iterrows():
            name = row["Config Name"]
            f.write(f"<details>\n<summary><b>{name} Configuration Parameters</b></summary>\n\n")
            f.write("```json\n")
            f.write(json.dumps(row["config"], indent=4))
            f.write("\n```\n</details>\n\n")

    print(f"Generated comparison markdown report: \033[92m{md_output_path}\033[0m")
    print("\033[92m\033[1mComparison study executed successfully!\033[0m\n")


if __name__ == "__main__":
    main()
