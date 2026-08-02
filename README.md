# Glicko Football Rating System & Forecasting Framework

![Python Version](https://img.shields.io/badge/python-3.12%2B-blue?style=flat-square&logo=python)
<!-- ![Architecture](https://img.shields.io/badge/architecture-Spec--First-purple?style=flat-square)
![Rating System](https://img.shields.io/badge/rating_engine-Glicko--2-success?style=flat-square)
![Test Suite](https://img.shields.io/badge/tests-260%20passed-brightgreen?style=flat-square) -->
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)

<!-- > **A spec-first, deterministic Python research codebase for football (soccer) rating, probabilistic forecasting, and ablation studies using extended Glicko-1 and Glicko-2 models.** -->

<!-- --- -->

## Executive Summary

This repository houses an end-to-end research framework and evaluation pipeline designed to adapt and extend the **Glicko-2 rating system** for professional football (soccer) outcome forecasting. Traditional rating systems (such as standard Elo) struggle in team sports due to draw outcomes, home-field advantages, score margin variances, structural inter-season shifts, and squad turnover.

By extending Glicko-2 with a non-linear categorical draw model, surprise-adjusted margin-of-victory (MOV), post-match match dominance weighting, and inter-season structural shocks, this codebase establishes a mathematically rigorous, leakage-free benchmark for sports analytics. 

Under the globally optimal configuration (**$P^*$**), the system achieves a Brier score of **`0.158688`** over a three-season holdout period (2013/14–2015/16)—a **4.04% improvement** over baseline Glicko-2—closing the performance gap to professional betting market odds within **2.82%** without incorporating market odds into rating updates.

---

##  Research Extensions
<!-- 
```
                                  ┌───────────────────────────────┐
                                  │      Canonical Match Data     │
                                  └───────────────┬───────────────┘
                                                  │
                                  ┌───────────────▼───────────────┐
                                  │   Effective State Snapshot    │
                                  └───────┬───────────────┬───────┘
                                          │               │
                 ┌────────────────────────┘               └────────────────────────┐
                 │ Prediction-Time Only                                            │ Update-Time Only
                 ▼                                                                 ▼
 ┌────────────────────────────────┐                               ┌────────────────────────────────┐
 │     Global Home Advantage      │                               │   Surprise-Adjusted MOV (S̃)    │
 │       (H₀ = 90 Points)         │                               │        (λ = 0.5 Parameter)      │
 └───────────────┬────────────────┘                               └───────────────┬────────────────┘
                 │                                                                │
 ┌───────────────▼────────────────┐                               ┌───────────────▼────────────────┐
 │   Categorical Draw Modeling    │                               │   Match Dominance Weighting    │
 │ (Ordered Logit / Davidson 1X2) │                               │    (κ = 0.5 Post-Match Stats)  │
 └───────────────┬────────────────┘                               └───────────────┬────────────────┘
                 │                                                                │
                 ▼                                                                ▼
 ┌────────────────────────────────┐                               ┌────────────────────────────────┐
 │  1X2 Outcome Probabilities &   │                               │  Batch Glicko-2 Rating Update  │
 │  Evaluated Calibration Metrics │                               │    (R, RD, σ with τ = 0.9)     │
 └────────────────────────────────┘                               └────────────────────────────────┘
``` -->

### 1. Categorical Draw Modeling (1X2 Probabilities)
Glicko-2 naturally predicts a bipartite expected score $E \in (0, 1)$. To map this continuous value to discrete tri-outcome probabilities $\left(\Pr(\text{Win}), \Pr(\text{Draw}), \Pr(\text{Loss})\right)$, the framework integrates:
* **Ordered Logit Layer:** Learns ordinal cutpoints chronologically to map latent strength differences into calibrated 1X2 probabilities.
* **Davidson Model:** A extended paired-comparison model incorporating a tie parameter $\nu$ fitted via penalized multinomial negative log-likelihood.

### 2. Surprise-Adjusted Margin of Victory (MOV)
Rather than scaling rating changes linearly by goal difference, the MOV module calculates an adjusted score $\tilde{S}$ based on **prediction surprise**. Dominant victories by underdogs yield greater rating updates than expected blowouts by heavy favorites.

### 3. Post-Match Match Dominance Weighting ($\kappa$)
Modulates the update magnitude using underlying performance indicators (shots on target, total shots, possession) to reflect match dominance beyond the scoreline.

### 4. Structural Inter-Season Shocks
Captures offseason squad turnover, managerial changes, and transfer window volatility by decaying team ratings ($decay = 0.95$) and inflating rating deviations ($RD\text{ boost} = 15.0$) at season boundaries.

### 5. FIFA Priors for Cold-Start Mitigation
Initializes newly promoted teams using external FIFA team overall ratings, eliminating fictitious initial volatility and reducing cold-start error.

### 6. Dynamic Monte Carlo Season Simulation
Supports path-dependent season standings simulation where team ratings and $RD$ update dynamically round-by-round following stochastically generated match outcomes.

---

## Empirical Results & Performance Benchmarks

Experiments were conducted on **3,040 English Premier League matches** spanning eight seasons (2008/09 through 2015/16), evaluated using a strict chronological rolling-origin backtest. The final three seasons (2013/14–2015/16, $N = 1,140$) served as the out-of-sample holdout test set.

### 1X2 Forecasting Accuracy (Holdout Set 2013/14 – 2015/16)

| Model Configuration | Brier Score ↓ | RPS ↓ | Log Loss ↓ | Brier Impv. vs Baseline | Gap to Market Odds |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline Glicko-1** | 0.166820 | 0.207850 | — | -0.87% | + 8.09% |
| **Baseline Glicko-2** | 0.165376 | 0.206041 | — | Baseline | + 7.15% |
| **Optimal Configuration ($P^*$)** | **0.158688** | **0.204079** | **0.992780** | **+ 4.04%** | **+ 2.82%** |
| **Professional Betting Market** | **0.154339** | **0.199623** | **0.979541** | + 6.67% | Benchmark |

* **Brier Score:** Mean squared error of 1X2 probability vectors.
* **RPS (Ranked Probability Score):** Measures ordinal calibration across Win/Draw/Loss outcomes.
* **Log Loss:** Multiclass cross-entropy penalty.

### Dynamic Monte Carlo Standings Simulation

Running path-dependent simulations from mid-season (Gameweek 19) through Gameweek 38 over the holdout seasons demonstrated exceptional risk quantification:

* **Mean Absolute Error (MAE):** `5.49` points in final standings.
* **Mean Absolute Rank Error (MARE):** `2.12` positions.
* **Spearman Rank Correlation ($\rho$):** `0.8495` average across all holdout seasons.
* **Champion & Relegation Probabilities:** Correctly identified champion probabilities (e.g., Chelsea 2014/15 at 58.71% with 87.46 expected points vs 87 actual) and quantified relegation risks accurately (Aston Villa 95.31%, Burnley 60.46%).

---

## Global Optimal Configuration ($P^*$) Reference

The empirically validated optimal configuration $P^*$ combines parameters that maximize calibration and predictive accuracy:

| Configuration Parameter | Value | Role & Architectural Meaning |
| :--- | :---: | :--- |
| `rating_system` | `"glicko2"` | Simultaneous tracking of rating ($R$), deviation ($RD$), and volatility ($\sigma$). |
| `period_mode` | `"per_stage"` | Chronological batch updates by matchweek round to prevent intra-round leakage. |
| `home_advantage_R` | `90.0` | Constant home rating advantage $H_0 \approx 90$ points applied at prediction time. |
| `tau` ($\tau$) | `0.9` | High system sensitivity enabling rapid adaptation to team form shifts. |
| `mov_enabled` / `mov_model` | `"surprise_adjusted"` | Margin-of-victory scoring weighted by outcome surprise ($\lambda = 0.5$). |
| `dominance_weighting_enabled` | `True` | Incorporates post-match statistics for rating updates ($\kappa = 0.5$). |
| `shock_enabled` | `True` | Inter-season structural shocks (`decay = 0.95`, `rd_boost = 15.0`). |
| `draw_model` | `"ordered_logit"` | Maps continuous expected scores to 1X2 probability distributions. |

<!-- *Note: Short-term trackers like `FormTracker` and `UnbeatenTracker` are disabled in $P^*$ to avoid overfitting and information dilution, as Glicko-2 with $\tau = 0.9$ sufficiently encapsulates short-term momentum.* -->

---
<!-- 
## Architectural Principles & Non-Negotiable Invariants

This repository strictly enforces mathematical and software invariants defined in [`Specification.md`](file:///home284/284-home/programming/thesis/demo/Glicko/Specification.md) and [`AGENTS.md`](file:///home284/284-home/programming/thesis/demo/Glicko/AGENTS.md):

1. **Strict Deterministic Chronology:** Processing order is deterministically sorted by `(period_index, date, match_id)`.
2. **Snapshot Semantics:** Within any rating period, predictions use **pre-period snapshot states only**. No within-period incremental updates occur.
3. **Neutral-Venue Stored Ratings:** Rating state $(R, RD, \sigma)$ stored in memory and artifacts represents neutral strength. Environmental factors (home advantage, tactical shifts) apply exclusively at prediction time.
4. **Separation of Prediction vs Update Covariates:**
   * *Prediction-time only:* `home_advantage_R`, Draw Models, Tactical Adjustments, Market Benchmarks.
   * *Update-time only:* MOV scoring ($\tilde{S}$), Dominance Weighting ($\kappa$).
5. **No Data Leakage:** Draw models and external lookups are fitted strictly on historical matches prior to the prediction period ($date < match\_date$).
6. **Path-Dependent Live Simulation:** Season Monte Carlo simulations update ratings dynamically following each simulated match outcome.

---

## Repository Structure

```
Glicko/
├── AGENTS.md                   # AI / Developer guide detailing system invariants
├── Specification.md            # Formal mathematical & algorithmic specification
├── RUN_CUSTOM_GUIDE.md         # Comprehensive guide for running custom CLI backtests
├── requirements.txt            # Python dependencies
├── pyproject.toml              # Build & test configuration
│
├── evaluate_models.py          # Script for reproducing main evaluation metrics
├── run_custom_backtest.py      # CLI runner for backtesting any GlickoConfig
├── run_custom_simulation.py    # CLI runner for Monte Carlo season simulations
├── run_configs_comparison.py   # Multi-config parameter sweep & comparison tool
├── run_season_simulation.py    # Live path-dependent season simulator
│
├── src/glicko/                 # Core Python package
│   ├── config.py               # GlickoConfig dataclass & strict validation
│   ├── types.py                # Core data types & interfaces
│   │
│   ├── core/                   # Glicko math & periodization
│   │   ├── glicko1.py          # Canonical Glicko-1 algorithm
│   │   ├── glicko2.py          # Canonical Glicko-2 algorithm
│   │   ├── volatility.py       # Illinois/regula falsi volatility solver
│   │   ├── predict.py          # Expected score & probability link functions
│   │   ├── periodization.py    # Chronological period key assignment
│   │   └── registry.py         # Rating state registry & snapshot manager
│   │
│   ├── extensions/             # Modular feature extensions
│   │   ├── draw_model.py       # Ordered Logit & Davidson 1X2 draw models
│   │   ├── mov.py              # Surprise-adjusted Margin of Victory
│   │   ├── dominance.py        # Post-match dominance weighting
│   │   ├── fifa.py             # FIFA rating priors for cold-starts
│   │   ├── stacking.py         # Multi-model stacking ensembles
│   │   └── tactical.py         # Pre-match tactical features
│   │
│   ├── eval/                   # Evaluation & Simulation engine
│   │   ├── backtest.py         # Primary rolling-origin backtest pipeline
│   │   ├── metrics.py          # Brier, RPS, Log Loss, Calibration metrics
│   │   └── simulation.py       # Path-dependent Monte Carlo season simulation
│   │
│   └── io/                     # Storage & Artifact generation
│       └── storage.py          # Deterministic CSV/Parquet writers
│
├── dataset/                    # Immutable match data (EPL 2008/09 – 2015/16)
└── tests/                      # Suite of 260+ executable contracts & unit tests
```

--- -->

## Quick Start

### 1. Installation

Ensure Python 3.8+ is installed. Clone the repository and install dependencies:

```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install required dependencies
pip install -r requirements.txt
```

### 2. Verify Installation with Test Suite

Run the full pytest suite to verify all algorithmic contracts and invariant assertions:

```bash
pytest
```

---

## Usage & Execution Examples

### Running the Benchmark Evaluation
To reproduce the core evaluation comparing Baseline Glicko models against $P^*$ and the Betting Market benchmark:

```bash
python evaluate_models.py
```

### Running a Custom Backtest via CLI
Use `run_custom_backtest.py` to evaluate any arbitrary configuration or pre-defined preset:

```bash
# Run the optimal P* configuration
python run_custom_backtest.py --preset optimal

# Run Glicko-2 with custom home advantage and tau
python run_custom_backtest.py --rating-system glicko2 --home-advantage-R 85.0 --tau 0.7 --mov-enabled

# Load configuration from a JSON file and override CLI options
python run_custom_backtest.py --config-file custom_config.json --period-mode per_stage
```

### Running Monte Carlo Season Standings Simulation
Simulate remaining matches from Gameweek 19 to Gameweek 38 for a season under live dynamic rating updates:

```bash
# Run live simulation under P* configuration
python run_season_simulation.py

# Run custom simulation with specific num-simulations and season target
python run_custom_simulation.py --preset optimal --sim-season "2015/2016" --num-simulations 5000 --sim-mode live
```

### Comparing Configurations & Parameter Sweeps
Compare baseline vs custom models, or perform grid searches using `run_configs_comparison.py`:

```bash
# Compare Glicko-2 baseline vs P* preset
python run_configs_comparison.py --mode preset --baseline-preset glicko2_baseline --preset optimal

# Perform a parameter sweep over tau
python run_configs_comparison.py --mode sweep --sweep-param tau --sweep-values 0.3 0.5 0.7 0.9 1.1
```

<!-- For detailed command-line options and multi-tiered config merging rules, consult [`RUN_CUSTOM_GUIDE.md`](file:///home284/284-home/programming/thesis/demo/Glicko/RUN_CUSTOM_GUIDE.md). -->

---

## Rating Artifacts & Schemas

When backtests run, the framework generates deterministic output artifacts in the `output/` directory:

1. **`predictions.csv`**: Match-by-match predicted expected scores ($E$), 1X2 probabilities, observed outcomes, and evaluation errors.
2. **`current_ratings.csv`**: Final neutral-venue entity rating states $(R, RD, \sigma)$ at the end of the backtest.
3. **`ratings_history.parquet`**: Full chronological record of rating state transitions across every rating period.

---

## Limitations & Future Directions

* **Dataset Scope:** Primary evaluations are based on 8 seasons of English Premier League data (3,040 matches). Generalization across lower divisions or international competitions remains an active area of investigation.
* **Draw Model Refinement:** Exploring state-dependent non-linear draw thresholds incorporating real-time tactical context.
* **Real-time Odds Integration:** Incorporating late pre-match news and line movement signals directly into prediction-time layers.

---

## License & Citation

Distributed under the **MIT License**. See `LICENSE` for details.

If you build upon this codebase or cite the thesis research in academic work, please use the following citation format:

```bibtex
@misc{glicko_football_2026,
  author = {Tran Nam Anh},
  title = {Extended Glicko-2 Rating System for Football Outcome Forecasting},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub Repository},
  howpublished = {\url{https://github.com/trnamanh12/Glicko}}
}
```
