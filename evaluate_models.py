"""Script to evaluate and optimize Glicko models via Temporal Holdout Validation.

This script implements the V2 Ablation Protocol defined in implementation_plan.md.
It divides the dataset chronologically:
- Optimization Window (Seasons 1-5): Used for a stepwise greedy forward selection
  process to build and tune the optimal model configuration (P*).
- Evaluation Window (Seasons 6-8): Completely unseen data reserved for the final
  Phase 2 Holdout Evaluation to measure the model's true predictive power.

Step structure:
  1. Core system selection (Glicko-1 / Glicko-2 / Student-t link)
  2. Home advantage tuning
  3+4. Extension selection — exhaustive two-stage (replaces greedy Steps 3+4):
       Stage A: per-extension hyperparameter selection (6 independent 1D sweeps)
       Stage B: exhaustive 2^6=64 combination evaluation using Stage-A best params
  5.  Stacking meta-model selection [Pass 1, metric = Brier]
  6.  Stacking feature block selection [Pass 1, metric = Brier]
  7.  Draw model calibration [metric = RPS]
  5b. Stacking meta-model re-verification [Pass 2, metric = RPS] — if draw model won
  6b. Stacking feature re-verification [Pass 2, metric = RPS] — if draw model won
"""

import sys
import math
import dataclasses
from itertools import combinations as _itertools_combinations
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
# TEMPORAL HOLDOUT CONSTANTS
# -----------------------------------------------------------------------------
_OPTIMIZATION_SEASONS = {
    "2008/2009", "2009/2010", "2010/2011", "2011/2012", "2012/2013"
}
_OPTIMIZATION_EVAL_SEASONS = {
    "2009/2010", "2010/2011", "2011/2012", "2012/2013"
}
_EVALUATION_SEASONS = {
    "2013/2014", "2014/2015", "2015/2016"
}

# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------
def _display_columns(results_df: pd.DataFrame) -> list[str]:
    preferred = [
        "name", "brier", "brier_scalar", "delta_vs_baseline", "multiclass_log_loss",
        "rps", "accuracy", "market_brier", "market_delta", "market_accuracy", "bss_vs_market",
    ]
    selected = [col for col in preferred if col in results_df.columns]
    return selected

def _format_and_print_results(title: str, results_df: pd.DataFrame) -> None:
    print(f"\n{title}:")
    print("-" * 120)
    display_df = results_df[_display_columns(results_df)].copy()
    for col in display_df.columns:
        if col not in ["name", "config"]:
            display_df[col] = display_df[col].round(5)
    print(display_df.to_string(index=False, na_rep="NaN"))

# -----------------------------------------------------------------------------
# EXTENSION FIELD OWNERSHIP (Fix 2 — exhaustive combination search)
# Maps each extension name to the exact GlickoConfig fields it "owns".
# Only these fields are transplanted when building merged combination configs.
# IMPORTANT: keep this in sync with the generator functions below.
# -----------------------------------------------------------------------------
_EXTENSION_FIELDS: dict[str, tuple[str, ...]] = {
    "MOV":       ("mov_enabled", "mov_model", "mov_lambda"),
    "Dominance": ("dominance_weighting_enabled", "dominance_kappa"),
    "Shocks":    ("shock_enabled", "shock_season_decay", "shock_season_rd_boost"),
    "Form":      ("form_enabled", "form_rho", "form_beta_R"),
    "Unbeaten":  ("unbeaten_enabled", "unbeaten_beta_R", "unbeaten_cap_matches"),
    "Team HA":   ("team_home_advantage_enabled", "team_home_advantage_alpha",
                  "team_home_advantage_k_R", "team_ha_update_version", 
                  "team_ha_reset_on_season", "team_ha_double_count_fix"),
    "FIFA Priors": ("fifa_prior_enabled", "fifa_gamma", "fifa_initial_RD", "fifa_R_base", "fifa_F_center"),
}


def _merge_extension_into_config(
    base: GlickoConfig,
    ext_cfg: GlickoConfig,
    ext_name: str,
) -> GlickoConfig:
    """Return a copy of `base` with only the fields owned by `ext_name` taken from `ext_cfg`.

    This prevents accidental overwriting of unrelated fields (e.g. tau, home_advantage_R)
    when building merged configs during the exhaustive combination search.
    """
    owned = _EXTENSION_FIELDS.get(ext_name)
    if owned is None:
        raise ValueError(
            f"Unknown extension {ext_name!r}. Register it in _EXTENSION_FIELDS."
        )
    overrides = {f: getattr(ext_cfg, f) for f in owned}
    return dataclasses.replace(base, **overrides)


def _select_best_hyperparams_per_extension(
    opt_df: "pd.DataFrame",
    base_cfg: GlickoConfig,
    extension_generators: dict[str, Callable[[GlickoConfig], dict[str, GlickoConfig]]],
    team_attrs: str,
    out_dir: "Path",
    step_label: str,
    player_attrs: str | None = None,
) -> dict[str, GlickoConfig]:
    """Stage A: for each extension, find its single best-performing hyperparameter config.

    Each extension is evaluated *in isolation* against base_cfg.  The winner
    per extension is used as the representative config for Stage B's exhaustive
    combination search.

    Returns a mapping: extension_name -> best GlickoConfig for that extension.
    Extensions that produce no candidates (e.g. player_attrs missing) are omitted.
    """
    best_per_ext: dict[str, GlickoConfig] = {}
    for ext_name in sorted(extension_generators.keys()):
        gen_func = extension_generators[ext_name]
        candidates = gen_func(base_cfg)
        if not candidates:
            print(f"  [Stage A] {ext_name}: no candidates generated, skipping.")
            continue
        res = run_ablation(
            opt_df, base_cfg, candidates, include_baseline=False,
            team_attributes_csv=team_attrs, eval_seasons=_OPTIMIZATION_EVAL_SEASONS,
            player_attributes_csv=player_attrs,
        )
        if res.empty:
            print(f"  [Stage A] {ext_name}: ablation returned empty, skipping.")
            continue
        best_row = res.iloc[0]
        best_per_ext[ext_name] = GlickoConfig(**best_row["config"])
        safe_name = ext_name.lower().replace(" ", "_")
        res.to_csv(out_dir / f"{step_label}_stage_a_{safe_name}.csv", index=False)
        print(f"  [Stage A] {ext_name}: best BS={best_row['brier']:.5f}  ({best_row['name']})")
    return best_per_ext


def _run_exhaustive_combination_search(
    opt_df: "pd.DataFrame",
    base_cfg: GlickoConfig,
    best_per_ext: dict[str, GlickoConfig],
    team_attrs: str,
    out_dir: "Path",
    step_label: str,
    player_attrs: str | None = None,
) -> GlickoConfig:
    """Stage B: evaluate all 2^N inclusion/exclusion combinations of N extensions.

    For each subset S, builds a merged config starting from base_cfg and
    transplanting the Stage-A best hyperparameters for each extension in S
    via _merge_extension_into_config (owned-fields-only transplant).

    Selection metric: brier (lower is better).
    Saves full combination results table to out_dir.
    """
    ext_names = sorted(best_per_ext.keys())
    N = len(ext_names)
    total = 2 ** N
    print(f"  [Stage B] Evaluating {total} extension combinations (2^{N})...")

    combo_configs: dict[str, GlickoConfig] = {}
    for r in range(N + 1):
        for subset in _itertools_combinations(ext_names, r):
            merged = base_cfg
            for ext_name in subset:
                merged = _merge_extension_into_config(merged, best_per_ext[ext_name], ext_name)
            label = "+".join(subset) if subset else "(no extensions)"
            combo_configs[label] = merged

    res = run_ablation(
        opt_df, base_cfg, combo_configs, include_baseline=False,
        team_attributes_csv=team_attrs, eval_seasons=_OPTIMIZATION_EVAL_SEASONS,
        player_attributes_csv=player_attrs,
    )
    # ablation already sorts by brier; re-sort explicitly for safety
    res = res.sort_values("brier", kind="mergesort").reset_index(drop=True)
    res.to_csv(out_dir / f"{step_label}_stage_b_exhaustive.csv", index=False)
    _format_and_print_results(
        f"Steps 3+4 Exhaustive Combinations — top 15 of {len(res)}", res.head(15)
    )
    best_row = res.iloc[0]
    print(f"  [Stage B] Winner: {best_row['name']}  BS={best_row['brier']:.5f}")
    return GlickoConfig(**best_row["config"])


def _greedy_search(
    opt_df: pd.DataFrame,
    current_best: GlickoConfig,
    candidate_generators: dict,
    step_name: str,
    team_attrs: str,
    out_dir: Path,
    player_attrs: str | None = None,
) -> GlickoConfig:
    print(f"\n{step_name}")
    remaining = dict(candidate_generators)
    history = []

    base_res = run_ablation(
        opt_df, current_best, {}, include_baseline=True,
        team_attributes_csv=team_attrs, eval_seasons=_OPTIMIZATION_EVAL_SEASONS,
        player_attributes_csv=player_attrs,
    )
    current_brier = base_res.iloc[0]["brier"]

    step = 1
    while remaining:
        best_ext_name = None
        best_ext_brier = float("inf")
        best_ext_config = None

        for ext_name, gen_func in remaining.items():
            configs = gen_func(current_best)
            if not configs:
                continue

            res_df = run_ablation(
                opt_df, current_best, configs, include_baseline=False,
                team_attributes_csv=team_attrs, eval_seasons=_OPTIMIZATION_EVAL_SEASONS,
                player_attributes_csv=player_attrs,
            )
            if res_df.empty:
                continue
            ext_best_row = res_df.iloc[0]
            if ext_best_row["brier"] < best_ext_brier:
                best_ext_brier = ext_best_row["brier"]
                best_ext_name = ext_name
                best_ext_config = GlickoConfig(**ext_best_row["config"])

        if best_ext_name is None or best_ext_brier >= current_brier:
            print(f"Stopping greedy search. No remaining candidate improves over BS={current_brier:.5f}")
            break

        print(f"  Added {best_ext_name} (BS={best_ext_brier:.5f})")
        history.append({
            "Step": step,
            "Added": best_ext_name,
            "Brier": best_ext_brier,
            "Marginal_Delta": best_ext_brier - current_brier,
            "Config": asdict(best_ext_config)
        })
        current_best = best_ext_config
        current_brier = best_ext_brier
        del remaining[best_ext_name]
        step += 1

    if history:
        hist_df = pd.DataFrame(history)
        print(hist_df[["Step", "Added", "Brier", "Marginal_Delta"]].to_string(index=False))
        file_name = step_name.replace(":", "").replace(" ", "_").replace("-", "_").lower()
        hist_df.to_csv(out_dir / f"{file_name}_history.csv", index=False)

    return current_best

# -----------------------------------------------------------------------------
# PHASE 1: OPTIMIZATION (Stepwise Forward Selection)
# -----------------------------------------------------------------------------

def run_step_1_core(opt_df: pd.DataFrame, out_dir: Path) -> GlickoConfig:
    print("\nPhase 1 - Step 1: Core System Selection")
    configs = {}

    # Glicko-1
    for T in [30, 50, 70]:
        c = math.sqrt((350.0**2 - 50.0**2) / T)
        configs[f"Glicko-1 (T={T})"] = GlickoConfig(rating_system="glicko1", c=c, market_benchmark_enabled=True)

    # Glicko-2
    for tau in [0.3, 0.5, 0.7, 0.9]:
        configs[f"Glicko-2 (tau={tau})"] = GlickoConfig(rating_system="glicko2", tau=tau, market_benchmark_enabled=True)

    # Glicko-2 + Student-t: cross-search tau × nu (B4 fix — tau=0.5 was the
    # only value tested before; optimal tau for Student-t may differ)
    for tau in [0.3, 0.5, 0.7]:
        for nu in [3, 5, 7, 10, 20, 50]:
            configs[f"Glicko-2 + Student-t (tau={tau}, v={nu})"] = GlickoConfig(
                rating_system="glicko2", tau=tau,
                link_function="student_t", student_t_nu=nu,
                market_benchmark_enabled=True,
            )

    dummy_base = GlickoConfig()
    results_df = run_ablation(opt_df, dummy_base, configs, include_baseline=False, eval_seasons=_OPTIMIZATION_EVAL_SEASONS)
    _format_and_print_results("Step 1: Core System Selection Results", results_df)
    results_df.to_csv(out_dir / "step1_core_system.csv", index=False)

    best_config = GlickoConfig(**results_df.iloc[0]["config"])
    print(f"Locked in Step 1: {results_df.iloc[0]['name']}")
    return best_config

def run_step_1_5_fifa_priors(
    opt_df: pd.DataFrame,
    base_cfg: GlickoConfig,
    out_dir: Path,
    player_attrs: str | None,
) -> GlickoConfig:
    print("\nPhase 1 - Step 1.5: FIFA Team Priors Selection")
    if player_attrs is None:
        print("  [Skip] FIFA Priors: Player_Attributes.csv not available.")
        return base_cfg

    configs = {}
    # Baseline (no priors) is already in base_cfg (fifa_prior_enabled=False)

    for gamma in [0.0, 5.0, 20.0]:
        for rd in [200.0, 300.0, 350.0]:
            name = f"FIFA Priors (γ={gamma}, RD={rd})"
            configs[name] = dataclasses.replace(
                base_cfg,
                fifa_prior_enabled=True,
                fifa_gamma=gamma,
                fifa_initial_RD=rd,
            )

    results_df = run_ablation(
        opt_df, base_cfg, configs, include_baseline=True,
        eval_seasons=_OPTIMIZATION_EVAL_SEASONS,
        player_attributes_csv=player_attrs,
    )
    _format_and_print_results("Step 1.5: FIFA Team Priors Results", results_df)
    results_df.to_csv(out_dir / "step1_5_fifa_priors.csv", index=False)

    best_config = GlickoConfig(**results_df.iloc[0]["config"])
    print(f"Locked in Step 1.5: {results_df.iloc[0]['name']}")
    return best_config



def run_step_2_home_adv(opt_df: pd.DataFrame, base_cfg: GlickoConfig, out_dir: Path) -> GlickoConfig:
    print("\nPhase 1 - Step 2: Prediction-Layer Tuning (Home Advantage)")
    configs = {}
    for ha in [0, 30, 50, 70, 90]:
        configs[f"Home Advantage (R={ha})"] = dataclasses.replace(base_cfg, home_advantage_R=ha)

    results_df = run_ablation(opt_df, base_cfg, configs, include_baseline=False, eval_seasons=_OPTIMIZATION_EVAL_SEASONS)
    _format_and_print_results("Step 2: Home Advantage Tuning Results", results_df)
    results_df.to_csv(out_dir / "step2_home_advantage.csv", index=False)

    best_config = GlickoConfig(**results_df.iloc[0]["config"])
    print(f"Locked in Step 2: {results_df.iloc[0]['name']}")
    return best_config


def run_steps_3_4_exhaustive(
    opt_df: pd.DataFrame,
    base_cfg: GlickoConfig,
    out_dir: Path,
    team_attrs: str,
) -> GlickoConfig:
    """Exhaustive two-stage selection of update-time and prediction-time extensions.

    Replaces the previous greedy Steps 3 and 4, which ignored interaction
    effects between extensions (e.g. Form + Team HA both shift home_advantage_R;
    MOV + Dominance both modify the update-time game score multiplicatively).

    Stage A — per-extension hyperparameter selection (1D sweeps, 6 extensions):
      For each extension independently, run its full hyperparameter grid against
      base_cfg and select the single best-performing config by Brier score.
      This reduces each extension from a hyperparameter space to one representative.

    Stage B — exhaustive binary inclusion/exclusion (2^6 = 64 combinations):
      Using the Stage-A best hyperparameters, evaluate every possible subset of the
      6 extensions. Select the combination with the lowest Brier score.
      This is globally optimal over extension combinations given the Stage-A
      hyperparameter representatives.

    Note: Tactical covariate is not included here; it is evaluated in Step 6
    as part of the ML Stacking feature block selection.
    """
    print("\nPhase 1 - Steps 3+4 (Exhaustive): Extension Selection")
    print("  Stage A: per-extension hyperparameter sweeps")
    print("  Stage B: exhaustive 2^6 = 64 combination evaluation")

    # ------------------------------------------------------------------
    # Extension generator functions (identical grids to former Steps 3+4)
    # ------------------------------------------------------------------
    def gen_mov(cfg: GlickoConfig) -> dict[str, GlickoConfig]:
        if cfg.mov_enabled:
            return {}
        d: dict[str, GlickoConfig] = {}
        for m in ["logistic", "surprise_adjusted"]:
            for lam in [0.3, 0.5, 0.7, 1.0, 1.5]:
                d[f"MOV ({m}, λ={lam})"] = dataclasses.replace(
                    cfg, mov_enabled=True, mov_model=m, mov_lambda=lam
                )
        return d

    def gen_dom(cfg: GlickoConfig) -> dict[str, GlickoConfig]:
        if cfg.dominance_weighting_enabled:
            return {}
        return {
            f"Dominance (κ={k})": dataclasses.replace(
                cfg, dominance_weighting_enabled=True, dominance_kappa=k
            )
            for k in [0.1, 0.3, 0.5]
        }

    def gen_shock(cfg: GlickoConfig) -> dict[str, GlickoConfig]:
        if cfg.shock_enabled:
            return {}
        d: dict[str, GlickoConfig] = {}
        for dec in [0.8, 0.85, 0.9, 0.95]:
            for boost in [15, 30, 50]:
                d[f"Shocks (decay={dec}, boost={boost})"] = dataclasses.replace(
                    cfg, shock_enabled=True, shock_season_decay=dec, shock_season_rd_boost=boost
                )
        return d

    def gen_form(cfg: GlickoConfig) -> dict[str, GlickoConfig]:
        if cfg.form_enabled:
            return {}
        d: dict[str, GlickoConfig] = {}
        for r in [0.7, 0.8, 0.85, 0.9, 0.95]:
            for b in [20, 50, 80]:
                d[f"Form (ρ={r}, β={b})"] = dataclasses.replace(
                    cfg, form_enabled=True, form_rho=r, form_beta_R=b
                )
        return d

    def gen_unbeaten(cfg: GlickoConfig) -> dict[str, GlickoConfig]:
        if cfg.unbeaten_enabled:
            return {}
        d: dict[str, GlickoConfig] = {}
        for b in [5, 10, 20]:
            for cap in [3, 5, 8]:
                d[f"Unbeaten (β={b}, cap={cap})"] = dataclasses.replace(
                    cfg, unbeaten_enabled=True, unbeaten_beta_R=b, unbeaten_cap_matches=cap
                )
        return d

    def gen_team_ha(cfg: GlickoConfig) -> dict[str, GlickoConfig]:
        if cfg.team_home_advantage_enabled:
            return {}
        # B3 fix: do NOT override home_advantage_R here — it was locked in Step 2.
        # TeamHomeAdvantageTracker uses it as its shrinkage prior (baseline_R).
        d: dict[str, GlickoConfig] = {}
        for version in ["v1_naive", "v2_bayesian"]:
            for a in [0.05, 0.15, 0.25]:
                for k in [15, 30, 50]:
                    d[f"Team HA ({version}, α={a}, k={k})"] = dataclasses.replace(
                        cfg,
                        team_home_advantage_enabled=True,
                        team_home_advantage_alpha=a,
                        team_home_advantage_k_R=k,
                        team_ha_update_version=version,
                        team_ha_reset_on_season=True,
                        team_ha_double_count_fix="direction1_core_aware",
                    )
        return d

    all_generators: dict[str, Callable[[GlickoConfig], dict[str, GlickoConfig]]] = {
        "MOV":       gen_mov,
        "Dominance": gen_dom,
        "Shocks":    gen_shock,
        "Form":      gen_form,
        "Unbeaten":  gen_unbeaten,
        "Team HA":   gen_team_ha,
    }

    # Stage A
    best_per_ext = _select_best_hyperparams_per_extension(
        opt_df, base_cfg, all_generators, team_attrs, out_dir, step_label="step3_4"
    )
    if not best_per_ext:
        print("  No extension produced candidates in Stage A; returning base config.")
        return base_cfg

    # Stage B
    best_config = _run_exhaustive_combination_search(
        opt_df, base_cfg, best_per_ext, team_attrs, out_dir, step_label="step3_4"
    )
    print(f"Locked in Steps 3+4 exhaustive winner.")
    return best_config


def run_step_5_calib(opt_df: pd.DataFrame, base_cfg: GlickoConfig, out_dir: Path, team_attrs: str) -> GlickoConfig:
    """Stacking meta-model selection (base features).

    Stacking feature blocks (lineup, tactical, formation, rolling dominance) are
    explored separately in Step 6 only if stacking wins here.
    """
    print("\nPhase 1 - Step 5: Stacking Meta-Model Selection")
    configs: dict[str, GlickoConfig] = {
        "(None)": dataclasses.replace(base_cfg, draw_model="none")
    }

    # --- Stacking base candidates (no extra feature blocks yet) ---
    # ridge & elastic_net: vary regularisation and l1_ratio
    for mm in [100, 200]:
        for l2 in [1e-4, 1e-3, 1e-2]:
            # Ridge
            configs[f"Stacking ridge (min={mm}, l2={l2})"] = dataclasses.replace(
                base_cfg,
                stacking_enabled=True,
                stacking_model="ridge",
                stacking_min_matches=mm,
                stacking_l2=l2,
            )
            # ElasticNet — also vary l1_ratio
            for l1r in [0.2, 0.5, 0.8]:
                configs[f"Stacking elastic_net (min={mm}, l2={l2}, l1r={l1r})"] = dataclasses.replace(
                    base_cfg,
                    stacking_enabled=True,
                    stacking_model="elastic_net",
                    stacking_min_matches=mm,
                    stacking_l2=l2,
                    stacking_l1_ratio=l1r,
                )

    # GBDT: market_benchmark must be False (config validator rejects the combination)
    # Build a GBDT-compatible base config without market benchmark if it was enabled.
    gbdt_base = base_cfg
    if base_cfg.market_benchmark_enabled:
        gbdt_base = dataclasses.replace(base_cfg, market_benchmark_enabled=False)
    for mm in [100, 200]:
        for l2 in [1e-4, 1e-3]:
            configs[f"Stacking gbdt (min={mm}, l2={l2})"] = dataclasses.replace(
                gbdt_base,
                stacking_enabled=True,
                stacking_model="gbdt",
                stacking_min_matches=mm,
                stacking_l2=l2,
            )

    res_df = run_ablation(
        opt_df, base_cfg, configs, include_baseline=False,
        team_attributes_csv=team_attrs, eval_seasons=_OPTIMIZATION_EVAL_SEASONS,
    )

    # B1 fix: always sort by brier (the only metric defined for ALL candidates).
    # RPS and log-loss are NaN for draw_model="none" and stacking-only configs;
    # using RPS as the primary sort would unconditionally push those to the bottom
    # via pandas NaN-last behaviour, preventing stacking models from ever winning.
    # RPS/log-loss are still displayed for informational purposes.
    res_df = res_df.sort_values("brier", kind="mergesort").reset_index(drop=True)
    _format_and_print_results("Step 5: Calibration Layer Selection", res_df)
    res_df.to_csv(out_dir / "step5_calibration.csv", index=False)

    best_config = GlickoConfig(**res_df.iloc[0]["config"])
    print(f"Locked in Step 5: {res_df.iloc[0]['name']}")
    return best_config


def run_step_6_stacking_features(
    opt_df: pd.DataFrame,
    base_cfg: GlickoConfig,
    out_dir: Path,
    team_attrs: str,
    player_attrs: str | None,
) -> GlickoConfig:
    """Greedy selection of stacking feature blocks (only if stacking is active).

    Feature blocks (each is a new group of covariates added to the stacking meta-model):
      - Lineup quality gaps    (stacking_lineup_enabled)     — FIFA-derived lineup rating & star power
      - Tactical attribute gaps(stacking_tactical_gap_enabled)— 8 Team_Attributes tactical column gaps
      - Formation / midfield   (stacking_formation_enabled)  — midfield density gap from player Y-coords
      - Rolling dominance      (stacking_rolling_dominance_enabled) — 5-match rolling possession & SOT gap
    """
    if not base_cfg.stacking_enabled:
        print("\nStep 6 skipped: stacking not enabled in best config.")
        return base_cfg

    print("\nPhase 1 - Step 6: Stacking Feature Block Selection (Greedy)")

    def gen_lineup(cfg):
        if cfg.stacking_lineup_enabled:
            return {}
        if player_attrs is None:
            print("  [Skip] Lineup block: player_attributes_csv not available.")
            return {}
        return {
            "Lineup quality gaps": dataclasses.replace(cfg, stacking_lineup_enabled=True)
        }

    def gen_tactical(cfg):
        if cfg.stacking_tactical_gap_enabled:
            return {}
        return {
            "Tactical attribute gaps": dataclasses.replace(cfg, stacking_tactical_gap_enabled=True)
        }

    def gen_formation(cfg):
        if cfg.stacking_formation_enabled:
            return {}
        return {
            "Formation / midfield density gap": dataclasses.replace(cfg, stacking_formation_enabled=True)
        }

    def gen_rolling_dom(cfg):
        if cfg.stacking_rolling_dominance_enabled:
            return {}
        return {
            "Rolling dominance (possession + SOT)": dataclasses.replace(cfg, stacking_rolling_dominance_enabled=True)
        }

    cands = {
        "Lineup": gen_lineup,
        "Tactical": gen_tactical,
        "Formation": gen_formation,
        "RollingDominance": gen_rolling_dom,
    }
    return _greedy_search(
        opt_df, base_cfg, cands,
        "Step 6 Stacking Feature Blocks",
        team_attrs, out_dir,
        player_attrs=player_attrs,
    )


def run_step_7_draw_on_stacking(
    opt_df: pd.DataFrame,
    base_cfg: GlickoConfig,
    out_dir: Path,
    team_attrs: str,
    player_attrs: str | None,
) -> GlickoConfig:
    """B2 fix: evaluate draw models layered on top of the stacking winner.

    The backtest already implements the two-stage pipeline correctly:
      stacking -> home_E_scalar -> draw model -> 1X2 probs
    but evaluate_models.py previously never enabled both simultaneously.
    This step remedies that by sweeping draw model variants on top of whatever
    config won Steps 5-6.

    B5 mitigation (draw history distribution shift): we set
    ordered_logit_min_matches >= stacking_min_matches so the draw model only
    trains on periods where stacking was already active (post-warmup), keeping
    the training distribution of home_E_scalar consistent.
    """
    print("\nPhase 1 - Step 7: Draw Model Calibration (Pipeline Assembly)")

    # Align draw-model warmup with stacking warmup to avoid distribution shift.
    dm_min_matches = max(int(base_cfg.stacking_min_matches), 200) if base_cfg.stacking_enabled else 200

    configs: dict[str, GlickoConfig] = {
        "(No Draw Model)": base_cfg,  # explicit baseline — without draw model
    }

    for mm in [dm_min_matches, dm_min_matches + 100]:
        for l2 in [1e-4, 1e-3, 1e-2]:
            configs[f"Stack+OL (min={mm}, l2={l2})"] = dataclasses.replace(
                base_cfg,
                draw_model="ordered_logit",
                ordered_logit_min_matches=mm,
                ordered_logit_l2=l2,
                ordered_logit_refit_mode="expanding",
            )
            configs[f"Stack+Davidson (min={mm}, l2={l2})"] = dataclasses.replace(
                base_cfg,
                draw_model="davidson",
                ordered_logit_min_matches=mm,
                ordered_logit_l2=l2,
                ordered_logit_refit_mode="expanding",
            )

    res_df = run_ablation(
        opt_df, base_cfg, configs, include_baseline=False,
        team_attributes_csv=team_attrs, eval_seasons=_OPTIMIZATION_EVAL_SEASONS,
        player_attributes_csv=player_attrs,
    )

    # Sort by rps — draw model selected based on 1X2 quality.
    # "(No Draw Model)" yields NaN rps and falls to the bottom via pandas NaN-last.
    res_df = res_df.sort_values("rps", ascending=True, kind="mergesort").reset_index(drop=True)
    _format_and_print_results("Step 7: Draw Model Calibration Results", res_df)
    res_df.to_csv(out_dir / "step7_draw_model.csv", index=False)

    # F5 fix: if all draw model optimizers failed (every rps is NaN), fall back
    # to base_cfg rather than silently locking in a broken config via iloc[0].
    valid_rps_mask = res_df["rps"].notna()
    if valid_rps_mask.sum() == 0:
        print(
            "Step 7 WARNING: all draw model RPS values are NaN "
            "(optimizers failed or insufficient training data). "
            "Falling back to base_cfg (no draw model)."
        )
        return base_cfg

    best_row = res_df.loc[valid_rps_mask].iloc[0]
    best_config = GlickoConfig(**best_row["config"])
    print(f"Locked in Step 7: {best_row['name']}")
    return best_config


def run_step_5b_realign(
    opt_df: pd.DataFrame,
    pre_stacking_cfg: GlickoConfig,
    draw_cfg: GlickoConfig,
    out_dir: Path,
    team_attrs: str,
    player_attrs: str | None,
) -> GlickoConfig:
    """Pass 2 — re-evaluate the Step 5 stacking grid under RPS with draw model baked in.

    Fix 1 (metric alignment): Steps 1–6 selected stacking hyperparameters on Brier
    (scalar home_E), but the final pipeline includes a draw model scored on RPS
    (1X2 distribution).  The stacking l2/min_matches that minimise Brier are not
    necessarily those that minimise RPS on the downstream draw-model output.

    This function rebuilds the same stacking candidate grid as run_step_5_calib
    but evaluates every config with draw_cfg's draw model baked in, then sorts
    by RPS instead of Brier.  The returned config is the metric-aligned winner.

    Args:
        pre_stacking_cfg: The cfg_step4 winner — the base config *before* any
            stacking or draw model was added.  We re-build stacking candidates
            on top of this clean base, not on top of the Pass 1 winner, to avoid
            carrying over stale stacking hyperparameters.
        draw_cfg: The Step 7 winner — carries draw_model, ordered_logit_min_matches,
            ordered_logit_l2, ordered_logit_refit_mode.
    """
    print("\nPhase 1 - Step 5b (Pass 2): Stacking Re-Verification under RPS")

    # Extract draw-model parameters to bake into every candidate.
    dm_kwargs: dict[str, Any] = {
        "draw_model":                draw_cfg.draw_model,
        "ordered_logit_min_matches": draw_cfg.ordered_logit_min_matches,
        "ordered_logit_l2":          draw_cfg.ordered_logit_l2,
        "ordered_logit_refit_mode":  draw_cfg.ordered_logit_refit_mode,
    }

    # Rebuild the same stacking grid as Step 5, with draw model baked in.
    configs: dict[str, GlickoConfig] = {
        "(No stacking + draw model)": dataclasses.replace(pre_stacking_cfg, **dm_kwargs),
    }

    for mm in [100, 200]:
        for l2 in [1e-4, 1e-3, 1e-2]:
            # Ridge
            configs[f"Stacking ridge (min={mm}, l2={l2})"] = dataclasses.replace(
                pre_stacking_cfg,
                stacking_enabled=True, stacking_model="ridge",
                stacking_min_matches=mm, stacking_l2=l2,
                **dm_kwargs,
            )
            # ElasticNet
            for l1r in [0.2, 0.5, 0.8]:
                configs[f"Stacking elastic_net (min={mm}, l2={l2}, l1r={l1r})"] = dataclasses.replace(
                    pre_stacking_cfg,
                    stacking_enabled=True, stacking_model="elastic_net",
                    stacking_min_matches=mm, stacking_l2=l2, stacking_l1_ratio=l1r,
                    **dm_kwargs,
                )

    # GBDT cannot be combined with market_benchmark_enabled.
    gbdt_base = pre_stacking_cfg
    if pre_stacking_cfg.market_benchmark_enabled:
        gbdt_base = dataclasses.replace(pre_stacking_cfg, market_benchmark_enabled=False)
    for mm in [100, 200]:
        for l2 in [1e-4, 1e-3]:
            configs[f"Stacking gbdt (min={mm}, l2={l2})"] = dataclasses.replace(
                gbdt_base,
                stacking_enabled=True, stacking_model="gbdt",
                stacking_min_matches=mm, stacking_l2=l2,
                **dm_kwargs,
            )

    res_df = run_ablation(
        opt_df, pre_stacking_cfg, configs, include_baseline=False,
        team_attributes_csv=team_attrs, eval_seasons=_OPTIMIZATION_EVAL_SEASONS,
        player_attributes_csv=player_attrs,
    )

    # Sort by RPS — the correct metric for the active draw model.
    # Configs where the draw model hasn't accumulated enough training data will
    # have NaN rps; they sort to the bottom.
    res_df = res_df.sort_values("rps", ascending=True, kind="mergesort").reset_index(drop=True)
    _format_and_print_results("Step 5b: Stacking Re-Verification (RPS)", res_df)
    res_df.to_csv(out_dir / "step5b_realign.csv", index=False)

    valid_mask = res_df["rps"].notna()
    if valid_mask.sum() == 0:
        print("Step 5b WARNING: all RPS values are NaN. Returning draw_cfg unchanged.")
        return draw_cfg

    best_row = res_df.loc[valid_mask].iloc[0]
    best_config = GlickoConfig(**best_row["config"])
    print(f"Locked in Step 5b: {best_row['name']}")
    return best_config


def run_step_6b_realign(
    opt_df: pd.DataFrame,
    base_cfg: GlickoConfig,
    out_dir: Path,
    team_attrs: str,
    player_attrs: str | None,
) -> GlickoConfig:
    """Pass 2 — exhaustive 2^4 stacking feature-block selection under RPS.

    Fix 1 (metric alignment): mirrors run_step_6_stacking_features but evaluates
    all 2^4 = 16 feature-block subsets with the draw model already active in
    base_cfg, sorting by RPS instead of Brier.

    With only 4 feature blocks and the draw model already baked into base_cfg,
    full enumeration (16 configs) is both tractable and correct — it avoids
    greedy ordering effects at no meaningful runtime cost.
    """
    if not base_cfg.stacking_enabled:
        print("\nStep 6b skipped: stacking not enabled in best config.")
        return base_cfg

    print("\nPhase 1 - Step 6b (Pass 2): Stacking Feature Blocks under RPS (exhaustive 2^4)")

    feature_toggles: dict[str, str] = {
        "Lineup":           "stacking_lineup_enabled",
        "Tactical":         "stacking_tactical_gap_enabled",
        "Formation":        "stacking_formation_enabled",
        "RollingDominance": "stacking_rolling_dominance_enabled",
    }
    available_blocks = list(feature_toggles.keys())
    if player_attrs is None:
        available_blocks = [b for b in available_blocks if b != "Lineup"]
        print("  [Skip] Lineup block: player_attributes_csv not available.")

    configs: dict[str, GlickoConfig] = {}
    N = len(available_blocks)
    for r in range(N + 1):
        for subset in _itertools_combinations(available_blocks, r):
            merged = base_cfg
            for block in subset:
                merged = dataclasses.replace(merged, **{feature_toggles[block]: True})
            label = "+".join(subset) if subset else "(base features only)"
            configs[label] = merged

    res_df = run_ablation(
        opt_df, base_cfg, configs, include_baseline=False,
        team_attributes_csv=team_attrs, eval_seasons=_OPTIMIZATION_EVAL_SEASONS,
        player_attributes_csv=player_attrs,
    )

    res_df = res_df.sort_values("rps", ascending=True, kind="mergesort").reset_index(drop=True)
    _format_and_print_results("Step 6b: Feature Block Re-Verification (RPS)", res_df)
    res_df.to_csv(out_dir / "step6b_realign.csv", index=False)

    valid_mask = res_df["rps"].notna()
    if valid_mask.sum() == 0:
        print("Step 6b WARNING: all RPS values are NaN. Returning base_cfg unchanged.")
        return base_cfg

    best_row = res_df.loc[valid_mask].iloc[0]
    best_config = GlickoConfig(**best_row["config"])
    print(f"Locked in Step 6b: {best_row['name']}")
    return best_config


# -----------------------------------------------------------------------------
# PHASE 2: HOLDOUT EVALUATION
# -----------------------------------------------------------------------------

def run_phase_2_holdout(
    full_matches_df: pd.DataFrame,
    best_config: GlickoConfig,
    out_dir: Path,
    team_attrs: str,
    player_attrs: str | None,
) -> None:
    print("\n" + "=" * 80)
    print("Phase 2: True Out-of-Sample (Holdout) Evaluation")
    print(f"  Warm-up  : seasons 2008/2009 – 2012/2013")
    print(f"  Scored   : seasons 2013/2014 – 2015/2016")
    print("=" * 80)

    def _holdout_metrics(config: GlickoConfig, label: str) -> dict:
        res = run_backtest(
            full_matches_df, config, return_predictions=True,
            team_attributes_csv=team_attrs,
            player_attributes_csv=player_attrs,
        )
        pred_df = res["predictions"]
        holdout_mask = pred_df["season"].isin(_EVALUATION_SEASONS)
        holdout_df = pred_df[holdout_mask].copy()

        n = int(holdout_mask.sum())
        row: dict = {"name": label, "n_predictions": n}
        if n == 0:
            row["brier"] = float("nan")
            return row

        # Core Metrics
        if "brier_loss" in holdout_df.columns:
            row["brier"] = round(float(holdout_df["brier_loss"].mean()), 6)
        if "brier_loss_scalar" in holdout_df.columns:
            row["brier_scalar"] = round(float(holdout_df["brier_loss_scalar"].mean()), 6)

        # 1X2 Metrics
        if "log_loss_1x2" in holdout_df.columns:
            mask_1x2 = holdout_df["log_loss_1x2"].notna()
            n_1x2 = int(mask_1x2.sum())
            row["n_1x2_predictions"] = n_1x2
            if n_1x2 > 0:
                row["multiclass_log_loss"] = round(float(holdout_df.loc[mask_1x2, "log_loss_1x2"].mean()), 6)
                row["rps"] = round(float(holdout_df.loc[mask_1x2, "rps_loss"].mean()), 6)

        # Market Benchmark
        if "market_brier_loss" in holdout_df.columns:
            mkt_mask = holdout_df["market_brier_loss"].notna()
            n_mkt = int(mkt_mask.sum())
            if n_mkt > 0:
                market_brier = float(holdout_df.loc[mkt_mask, "market_brier_loss"].mean())
                row["market_brier"] = round(market_brier, 6)

                brier_col = "brier_loss"
                model_brier_on_mkt = float(holdout_df.loc[mkt_mask, brier_col].mean())

                row["market_delta"] = round(model_brier_on_mkt - market_brier, 6)
                if market_brier > 0:
                    row["bss_vs_market"] = round(1.0 - (model_brier_on_mkt / market_brier), 6)

        if "market_log_loss_1x2" in holdout_df.columns:
            mkt_1x2_mask = holdout_df["market_log_loss_1x2"].notna()
            if mkt_1x2_mask.sum() > 0:
                row["market_multiclass_log_loss"] = round(float(holdout_df.loc[mkt_1x2_mask, "market_log_loss_1x2"].mean()), 6)
                row["market_rps"] = round(float(holdout_df.loc[mkt_1x2_mask, "market_rps_loss"].mean()), 6)

        return row

    rows = [_holdout_metrics(best_config, "P* (Optimized Config)")]

    vanilla_g2 = GlickoConfig(rating_system="glicko2", tau=0.9, market_benchmark_enabled=True)
    rows.append(_holdout_metrics(vanilla_g2, "Vanilla Glicko-2 (tau=0.9)"))

    vanilla_g1 = GlickoConfig(
        rating_system="glicko1",
        c=math.sqrt((350.0**2 - 50.0**2) / 50.0),
        market_benchmark_enabled=True,
    )
    rows.append(_holdout_metrics(vanilla_g1, "Vanilla Glicko-1"))

    holdout_df_out = pd.DataFrame(rows)
    print("\nPhase 2: Holdout Evaluation Results:")
    print("-" * 120)

    cols = ["name", "brier", "brier_scalar", "multiclass_log_loss", "rps",
            "market_brier", "market_delta", "bss_vs_market"]
    disp_cols = [c for c in cols if c in holdout_df_out.columns]
    print(holdout_df_out[disp_cols].to_string(index=False, na_rep="N/A"))

    holdout_df_out.to_csv(out_dir / "phase2_holdout_evaluation.csv", index=False)
    print(f"\nHoldout results saved to {out_dir / 'phase2_holdout_evaluation.csv'}")

# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
def main() -> None:
    print("Loading match data...")
    dataset_dir = Path(__file__).parent / "dataset"
    matches_csv_path = dataset_dir / "Premier_League_Match.csv"
    team_attrs = str(dataset_dir / "Team_Attributes.csv")

    # Optional player-level CSVs (for lineup stacking feature block)
    player_attrs_path = dataset_dir / "Player_Attributes.csv"
    player_attrs: str | None = str(player_attrs_path) if player_attrs_path.exists() else None
    if player_attrs is None:
        print("  [INFO] Player_Attributes.csv not found — lineup stacking block will be skipped.")

    if not matches_csv_path.exists():
        print(f"Dataset not found at {matches_csv_path}")
        return

    matches_df = load_matches_csv(str(matches_csv_path))

    optimization_df = matches_df[matches_df["season"].isin(_OPTIMIZATION_SEASONS)].copy()
    n_opt = len(optimization_df)
    n_eval = len(matches_df[matches_df["season"].isin(_EVALUATION_SEASONS)])

    print(f"Loaded {len(matches_df)} matches total.")
    print(f"  Optimization window : {n_opt} matches ({sorted(_OPTIMIZATION_SEASONS)[0]} – {sorted(_OPTIMIZATION_SEASONS)[-1]})")
    print(f"  Evaluation  window  : {n_eval} matches ({sorted(_EVALUATION_SEASONS)[0]} – {sorted(_EVALUATION_SEASONS)[-1]})")

    out_dir = Path(__file__).parent / "output" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Execute Phase 1 (Optimization) steps on optimization_df
    cfg_step1 = run_step_1_core(optimization_df, out_dir)
    cfg_step1_5 = run_step_1_5_fifa_priors(optimization_df, cfg_step1, out_dir, player_attrs)
    cfg_step2 = run_step_2_home_adv(optimization_df, cfg_step1_5, out_dir)

    # Steps 3+4: exhaustive two-stage extension selection (Fix 2).
    # Replaces the former greedy run_step_3_update + run_step_4_predict.
    cfg_step4 = run_steps_3_4_exhaustive(optimization_df, cfg_step2, out_dir, team_attrs)

    # Steps 5–7 Pass 1: stacking and draw model selected with proxy metric (Brier for
    # stacking, RPS for draw model). Stacking steps use Brier because no draw model
    # exists yet at this point; Step 7 introduces RPS via the draw model.
    cfg_step5 = run_step_5_calib(optimization_df, cfg_step4, out_dir, team_attrs)
    cfg_step6 = run_step_6_stacking_features(
        optimization_df, cfg_step5, out_dir, team_attrs, player_attrs
    )
    cfg_step7 = run_step_7_draw_on_stacking(
        optimization_df, cfg_step6, out_dir, team_attrs, player_attrs
    )

    # Steps 5b–6b Pass 2: metric-alignment re-verification (Fix 1).
    # If a draw model was selected in Step 7, the upstream stacking steps were
    # optimised on Brier — a proxy metric misaligned with the final RPS objective.
    # Re-evaluate the stacking grid and feature blocks under RPS with the draw
    # model baked in to find the truly metric-aligned P*.
    if cfg_step7.draw_model != "none":
        print(
            "\n" + "=" * 80
            + "\n[Metric Alignment] Draw model selected — re-verifying Steps 5–6 under RPS."
            + "\n" + "=" * 80
        )
        cfg_step5b = run_step_5b_realign(
            optimization_df, cfg_step4, cfg_step7, out_dir, team_attrs, player_attrs
        )
        best_config = run_step_6b_realign(
            optimization_df, cfg_step5b, out_dir, team_attrs, player_attrs
        )
        print(
            f"  Metric-aligned P*: draw_model={best_config.draw_model}, "
            f"stacking={best_config.stacking_enabled}"
        )
    else:
        print(
            "\n[Metric Alignment] No draw model selected — Brier was the correct metric. "
            "P* = Step 7 winner."
        )
        best_config = cfg_step7

    print("\n" + "=" * 80)
    print("Optimal configuration (P*):")
    for k, v in asdict(best_config).items():
        print(f"  {k}: {v}")
    print("=" * 80)

    # Execute Phase 2 (Holdout) on full dataset
    run_phase_2_holdout(matches_df, best_config, out_dir, team_attrs, player_attrs)

    print(f"\nAll artifacts and result tables have been saved to {out_dir}")


if __name__ == "__main__":
    main()
