"""Script to run a rigorous Multi-Stage Independent Extension Ablation Study.

Phase 1: Multi-Metric Optimization
- Optimize each extension independently on the Optimization Set (2009-2013).
- Select the best configuration based on Brier Score.

Phase 2: Comparative Evaluation
- Evaluate the best configurations on the Holdout Test Set (2013-2016).
- Calculate Relative Improvement (%) against the Vanilla Baseline for Brier, Accuracy, RPS, and Log-loss.
"""

import sys
import dataclasses
from pathlib import Path
from dataclasses import asdict
from typing import Any, Callable

import pandas as pd

# Ensure the src directory is in the Python path
src_dir = Path(__file__).parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from glicko.config import GlickoConfig
from glicko.data.loader import load_matches_csv
from glicko.eval.ablation import run_ablation
from glicko.eval.backtest import run_backtest

# -----------------------------------------------------------------------------
# CONSTANTS & EVALUATION WINDOWS
# -----------------------------------------------------------------------------
_OPTIMIZATION_ALL_SEASONS = {"2008/2009", "2009/2010", "2010/2011", "2011/2012", "2012/2013"}
_OPTIMIZATION_EVAL_SEASONS = {"2009/2010", "2010/2011", "2011/2012", "2012/2013"}
_EVALUATION_SEASONS = {"2013/2014", "2014/2015", "2015/2016"}

# Metrics for Task 2 (Hierarchy: RPS > Log-loss > Accuracy)
_PREDICTION_METRICS = ["rps", "multiclass_log_loss", "accuracy"]
_PREDICTION_ASCENDING = [True, True, False]

# -----------------------------------------------------------------------------
# EXTENSION GRID GENERATORS
# -----------------------------------------------------------------------------
def gen_mov(cfg: GlickoConfig) -> dict[str, GlickoConfig]:
    d: dict[str, GlickoConfig] = {}
    for m in ["logistic", "surprise_adjusted"]:
        for lam in [0.3, 0.5, 0.7, 1.0, 1.5]:
            d[f"MOV ({m}, λ={lam})"] = dataclasses.replace(
                cfg, mov_enabled=True, mov_model=m, mov_lambda=lam
            )
    return d

def gen_dom(cfg: GlickoConfig) -> dict[str, GlickoConfig]:
    return {
        f"Dominance (κ={k})": dataclasses.replace(
            cfg, dominance_weighting_enabled=True, dominance_kappa=k
        )
        for k in [0.1, 0.3, 0.5]
    }

def gen_shock(cfg: GlickoConfig) -> dict[str, GlickoConfig]:
    d: dict[str, GlickoConfig] = {}
    for dec in [0.7, 0.8, 0.9]:
        for boost in [15, 30, 50]:
            d[f"Shocks (decay={dec}, boost={boost})"] = dataclasses.replace(
                cfg, shock_enabled=True, shock_season_decay=dec, shock_season_rd_boost=boost
            )
    return d

def gen_form(cfg: GlickoConfig) -> dict[str, GlickoConfig]:
    d: dict[str, GlickoConfig] = {}
    for r in [0.7, 0.8, 0.9]:
        for b in [20, 50, 80]:
            d[f"Form (ρ={r}, β={b})"] = dataclasses.replace(
                cfg, form_enabled=True, form_rho=r, form_beta_R=b
            )
    return d

def gen_unbeaten(cfg: GlickoConfig) -> dict[str, GlickoConfig]:
    d: dict[str, GlickoConfig] = {}
    for b in [5, 10, 20]:
        for cap in [3, 5, 8]:
            d[f"Unbeaten (β={b}, cap={cap})"] = dataclasses.replace(
                cfg, unbeaten_enabled=True, unbeaten_beta_R=b, unbeaten_cap_matches=cap
            )
    return d

def gen_global_ha(cfg: GlickoConfig) -> dict[str, GlickoConfig]:
    """Fixed global home advantage."""
    return {
        f"Global HA (R={r})": dataclasses.replace(cfg, home_advantage_R=r)
        for r in [0, 20, 40, 60, 80, 90]
    }

def gen_team_ha_v1(cfg: GlickoConfig) -> dict[str, GlickoConfig]:
    """V1 Naive (Random Walk)."""
    d: dict[str, GlickoConfig] = {}
    for a in [0.05, 0.15, 0.25]:
        for k in [15, 30, 50]:
            d[f"Team HA V1 Naive (α={a}, k={k})"] = dataclasses.replace(
                cfg,
                team_home_advantage_enabled=True,
                team_ha_update_version="v1_naive",
                team_ha_double_count_fix="direction1_core_aware",
                team_home_advantage_alpha=a,
                team_home_advantage_k_R=k,
                team_ha_reset_on_season=True,
            )
    return d

def gen_team_ha_v2(cfg: GlickoConfig) -> dict[str, GlickoConfig]:
    """V2 Bayesian Shrinkage."""
    d: dict[str, GlickoConfig] = {}
    for a in [0.05, 0.15, 0.25]:
        for k in [15, 30, 50]:
            d[f"Team HA V2 Bayesian (α={a}, k={k})"] = dataclasses.replace(
                cfg,
                team_home_advantage_enabled=True,
                team_ha_update_version="v2_bayesian",
                team_ha_double_count_fix="direction1_core_aware",
                team_home_advantage_alpha=a,
                team_home_advantage_k_R=k,
                team_ha_reset_on_season=True,
            )
    return d

def gen_stacking_no_market(cfg: GlickoConfig) -> dict[str, GlickoConfig]:
    """Stacking meta-model without market data."""
    d: dict[str, GlickoConfig] = {}
    for model in ["ridge", "elastic_net", "gbdt"]:
        for l2 in [0.001, 0.01]:
            d[f"Stacking No Market ({model}, l2={l2})"] = dataclasses.replace(
                cfg,
                stacking_enabled=True,
                stacking_model=model,
                stacking_l2=l2,
                stacking_max_iter=1000,
                stacking_use_market_features=False,
                stacking_tactical_gap_enabled=True,
                stacking_rolling_dominance_enabled=True
            )
    return d

def gen_stacking_market(cfg: GlickoConfig) -> dict[str, GlickoConfig]:
    """Stacking meta-model with market data."""
    d: dict[str, GlickoConfig] = {}
    for model in ["ridge", "elastic_net"]:
        for l2 in [0.001, 0.01]:
            d[f"Stacking Market ({model}, l2={l2})"] = dataclasses.replace(
                cfg,
                stacking_enabled=True,
                stacking_model=model,
                stacking_l2=l2,
                stacking_max_iter=1000,
                stacking_use_market_features=True,
                stacking_tactical_gap_enabled=True,
                stacking_rolling_dominance_enabled=True
            )
    return d

def gen_fifa_prior(cfg: GlickoConfig) -> dict[str, GlickoConfig]:
    """FIFA-informed priors at team level."""
    d: dict[str, GlickoConfig] = {}
    for gamma in [5.0, 15.0, 20.0]:
        for rd in [ 300.0, 350.0]:
            d[f"FIFA Prior (γ={gamma}, RD={rd})"] = dataclasses.replace(
                cfg, fifa_prior_enabled=True, fifa_gamma=gamma, fifa_initial_RD=rd
            )
    return d

ALL_GENERATORS = {
    "Global HA": gen_global_ha,
    "MOV": gen_mov,
    "Dominance": gen_dom,
    "Shocks": gen_shock,
    "Form": gen_form,
    "Unbeaten": gen_unbeaten,
    "FIFA Prior": gen_fifa_prior,
    "Team HA (V1 Naive)": gen_team_ha_v1,
    "Team HA (V2 Bayesian)": gen_team_ha_v2,
    "Stacking (No Market)": gen_stacking_no_market,
    "Stacking (With Market)": gen_stacking_market,
}

# -----------------------------------------------------------------------------
# EVALUATION HELPERS
# -----------------------------------------------------------------------------
def run_task_evaluation(
    matches_df: pd.DataFrame,
    base_cfg: GlickoConfig,
    winners: dict[str, GlickoConfig],
    team_attrs: str,
    player_attrs: str | None = None,
    draw_model: str = "none",
) -> pd.DataFrame:
    """Run holdout evaluation for a set of winners using a specific draw model."""
    # Ensure baseline also uses the required draw model
    configs = {"Vanilla Baseline": dataclasses.replace(base_cfg, draw_model=draw_model)}
    for name, cfg in winners.items():
        # Ensure the draw model is set as required for the task
        configs[name] = dataclasses.replace(cfg, draw_model=draw_model)
        
    res = run_ablation(
        matches_df,
        dataclasses.replace(base_cfg, draw_model=draw_model),
        configs,
        include_baseline=False,
        team_attributes_csv=team_attrs,
        player_attributes_csv=player_attrs,
        eval_seasons=_EVALUATION_SEASONS
    )
    
    # Calculate relative improvement in Brier
    baseline_brier = res[res["name"] == "Vanilla Baseline"]["brier"].iloc[0]
    res["Rel. Imp. Brier (%)"] = (baseline_brier - res["brier"]) / baseline_brier * 100
    
    return res.sort_values("brier")

# -----------------------------------------------------------------------------
# PHASE 1A: RATING OPTIMIZATION (Brier, No Draw Model)
# -----------------------------------------------------------------------------
def optimize_for_rating(
    opt_df: pd.DataFrame,
    base_cfg: GlickoConfig,
    team_attrs: str,
    player_attrs: str | None,
    out_dir: Path,
) -> dict[str, GlickoConfig]:
    print("\n" + "=" * 80)
    print("PHASE 1A: Rating Quality Optimization (Brier, None)")
    print("=" * 80)
    
    sensitivity_dir = out_dir / "sensitivity" / "rating"
    sensitivity_dir.mkdir(parents=True, exist_ok=True)
    
    best_configs: dict[str, GlickoConfig] = {}
    
    for ext_name, gen_func in ALL_GENERATORS.items():
        print(f"\nOptimizing {ext_name}...")
        candidates = gen_func(base_cfg)
        
        res = run_ablation(
            opt_df, base_cfg, candidates, include_baseline=False,
            team_attributes_csv=team_attrs, 
            player_attributes_csv=player_attrs,
            eval_seasons=_OPTIMIZATION_EVAL_SEASONS
        )
        
        if res.empty:
            continue
            
        # Save full sensitivity data
        safe_name = ext_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        res.to_csv(sensitivity_dir / f"{safe_name}_opt.csv", index=False)
        
        # Pick winner by Brier
        best_row = res.sort_values("brier").iloc[0]
        best_cfg = GlickoConfig(**best_row["config"])
        best_configs[ext_name] = best_cfg
        
        print(f"  Best {ext_name}: {best_row['name']} (Brier: {best_row['brier']:.5f})")
    
    return best_configs

# -----------------------------------------------------------------------------
# PHASE 1B: PREDICTION OPTIMIZATION (RPS > Log-loss > Accuracy)
# -----------------------------------------------------------------------------
def optimize_for_prediction(
    opt_df: pd.DataFrame,
    base_cfg: GlickoConfig,
    team_attrs: str,
    player_attrs: str | None,
    out_dir: Path,
) -> dict[str, GlickoConfig]:
    print("\n" + "=" * 80)
    print("PHASE 1B: Prediction Performance Optimization (Ordered Logit)")
    print("=" * 80)
    
    sensitivity_dir = out_dir / "sensitivity" / "prediction"
    sensitivity_dir.mkdir(parents=True, exist_ok=True)
    
    # Ensure draw model is enabled for this phase
    base_cfg_logit = dataclasses.replace(base_cfg, draw_model="ordered_logit")
    best_configs: dict[str, GlickoConfig] = {}
    
    for ext_name, gen_func in ALL_GENERATORS.items():
        print(f"\nOptimizing {ext_name}...")
        candidates = gen_func(base_cfg_logit)
        
        res = run_ablation(
            opt_df, base_cfg_logit, candidates, include_baseline=False,
            team_attributes_csv=team_attrs, 
            player_attributes_csv=player_attrs,
            eval_seasons=_OPTIMIZATION_EVAL_SEASONS
        )
        
        if res.empty:
            continue
            
        # Save full sensitivity data
        safe_name = ext_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        res.to_csv(sensitivity_dir / f"{safe_name}_opt.csv", index=False)
        
        # Pick winner by Hierarchy: RPS > Log-loss > Accuracy
        best_row = res.sort_values(
            by=_PREDICTION_METRICS, 
            ascending=_PREDICTION_ASCENDING
        ).iloc[0]
        
        best_cfg = GlickoConfig(**best_row["config"])
        best_configs[ext_name] = best_cfg
        
        print(f"  Best {ext_name}: {best_row['name']} (RPS: {best_row.get('rps', 0):.5f}, LL: {best_row.get('multiclass_log_loss', 0):.5f})")
    
    return best_configs

# -----------------------------------------------------------------------------
# MAIN ENTRYPOINT
# -----------------------------------------------------------------------------
def main() -> None:
    dataset_dir = Path(__file__).parent / "dataset"
    matches_csv_path = dataset_dir / "Premier_League_Match.csv"
    team_attrs = str(dataset_dir / "Team_Attributes.csv")
    player_attrs = str(dataset_dir / "Player_Attributes.csv")
    
    if not matches_csv_path.exists():
        print(f"ERROR: Dataset not found at {matches_csv_path}")
        return
        
    print("Loading data...")
    matches_df = load_matches_csv(str(matches_csv_path))
    
    opt_df = matches_df[matches_df["season"].isin(_OPTIMIZATION_ALL_SEASONS)].copy()
    print(f"Optimization Set (2008-2013): {len(opt_df)} matches")
    
    # 2. Optimization Phase
    out_dir = Path(__file__).parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Baseline Definition
    base_cfg = GlickoConfig(
        rating_system="glicko2",
        tau=0.9,
        home_advantage_R=0,
        team_ha_double_count_fix="direction1_core_aware",
        market_benchmark_enabled=True,
        draw_model="none"
    )
    
    # 2. Optimization Phase
    # Task 1 Optimization: Rating Quality
    best_rating = optimize_for_rating(opt_df, base_cfg, team_attrs, player_attrs, out_dir)
    
    # Task 2 Optimization: Prediction Performance
    best_prediction = optimize_for_prediction(opt_df, base_cfg, team_attrs, player_attrs, out_dir)
    
    # 3. Evaluation Tasks
    print("\n" + "=" * 80)
    print("PHASE 2: Dual-Task Evaluation (2013-2016)")
    print("=" * 80)
    
    # TASK 1: Rating-Level Evaluation (Brier, No Draw Model)
    print("\nRunning Task 1: Rating Quality (Brier, None)...")
    res1 = run_task_evaluation(matches_df, base_cfg, best_rating, team_attrs, player_attrs, draw_model="none")
    res1.to_csv(out_dir / "rating_eval_results.csv", index=False)
    
    # TASK 2: Prediction-Level Evaluation (1X2 Metrics, Ordered Logit)
    print("\nRunning Task 2: Prediction Performance (Ordered Logit)...")
    res2 = run_task_evaluation(matches_df, base_cfg, best_prediction, team_attrs, player_attrs, draw_model="ordered_logit")
    res2.to_csv(out_dir / "prediction_eval_results.csv", index=False)
    
    # 4. Reporting
    print("\n" + "-" * 40)
    print("TASK 1: RATING QUALITY (Holdout)")
    print("-" * 40)
    print(res1[["name", "brier", "Rel. Imp. Brier (%)"]].to_string(index=False))
    
    print("\n" + "-" * 40)
    print("TASK 2: PREDICTION PERFORMANCE (Holdout)")
    print("-" * 40)
    # Ensure columns exist before printing
    disp_cols = [c for c in ["name", "rps", "multiclass_log_loss", "accuracy"] if c in res2.columns]
    print(res2[disp_cols].to_string(index=False))
    
    print(f"\nAll results saved to {out_dir}")

if __name__ == "__main__":
    main()
