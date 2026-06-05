# Glicko Football Rating System

![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![Status](https://img.shields.io/badge/status-Research-orange)
![Glicko](https://img.shields.io/badge/rating-Glicko--2-success)
![License](https://img.shields.io/badge/license-MIT-green)

> A spec-first, deterministic Python research codebase for football (soccer) rating, forecasting, and ablation studies using extended Glicko-1 and Glicko-2 models.

This repository contains the codebase and experimental framework for a comprehensive thesis evaluating and forecasting football match outcomes. By rigorously extending the Glicko-2 rating system, this research addresses the distinct characteristics of football—such as draws, home-field advantage, margin of victory, and tactical pre-match information—while strictly adhering to a chronological, rolling-origin evaluation to prevent data leakage.

## Table of Contents
- [Abstract](#abstract)
- [Dataset & Methodology](#dataset--methodology)
- [Architectural Extensions](#architectural-extensions)
- [Empirical Results & The Optimal Configuration ($P^*$)](#empirical-results--the-optimal-configuration-p)
- [Monte Carlo Season Simulation](#monte-carlo-season-simulation)
- [Project Structure & Navigation](#project-structure--navigation)
- [Quick Start](#quick-start)
- [Limitations & Future Work](#limitations--future-work)

## Abstract
To overcome the limitations of the baseline Glicko-2 model in football, this research developed and integrated five independent, complementary extensions: **FIFA Priors** (to solve the cold-start problem), **Margin-of-Victory (MOV)** (to adjust outcomes by surprise level), **Dominance Weighting** (to scale updates using post-match statistics), **Structural Shocks** (to model volatility during transfer windows), and a **Stacking Model** (combining pre-match and long-term data). 

The optimal configuration ($P^*$) achieved a Brier Score of `0.158688`, a **4.04% improvement** over the baseline Glicko-2. Furthermore, $P^*$ performs remarkably close to the professional betting market benchmark, trailing by only a minimal margin (2.82% in Brier Score, 2.23% in RPS, and 1.35% in Log Loss) without using any market odds in its core rating equations. The project establishes a robust mathematical and software engineering foundation for professional sports analytics.

## Dataset & Methodology
- **Data Source:** 3,040 English Premier League matches spanning from the 2008/2009 to 2015/2016 seasons.
- **Features:** Match results, ball possession, shots, starting lineups, player/team attributes, and market odds.
- **Evaluation:** Strict chronological sequential processing. At any given point $t$, predictions are generated strictly using data from $< t$. The state is updated only after the match outcomes are observed.

A critical finding of this research is the divergence between **rating** and **forecasting**. While Glicko-2 provides excellent expected scores ($E$), allocating this expectation into Win/Draw/Loss probabilities requires a robust probability layer. 

## Architectural Extensions
We introduced several modifications to adapt Glicko-2 to the realities of football. All features are rigorously tested:
1. **Global & Team-specific Home Advantage:** Quantifies the environmental impact of playing at home.
2. **Margin-of-Victory (MOV):** Differentiates narrow wins from dominant blowouts.
3. **Structural Shocks:** Injects uncertainty (increasing Rating Deviation) between seasons to capture squad turnovers and managerial changes.
4. **FIFA Priors:** Addresses the cold-start problem for newly promoted teams using external FIFA overall ratings.
5. **Dominance Weighting:** Leverages post-match statistics (shots, possession) to scale the magnitude of rating updates.
6. **Draw Models:** Maps expected scores into categorical Win/Draw/Loss probabilities (e.g., using Ordered Logit or Davidson).
7. **Stacking Model / Form Tracking:** Combines historical strength with short-term, pre-match tactical signals.
8. **Position Weighting & Age-based Volatility:** For granular player-mode and hybrid-mode experiments.

## Empirical Results & The Optimal Configuration ($P^*$)

Through multi-layered optimization, we established the globally optimal configuration **$P^*$**:
- **Core Model:** Glicko-2 ($\tau = 0.9$)
- **Home Advantage:** Global ($H_0 = 90$)
- **MOV:** Surprise-adjusted ($\lambda = 0.5$)
- **Dominance Weighting:** $\kappa = 0.5$
- **Structural Shocks:** Inter-season decay = $0.95$, RD Boost = $15$
- **Draw Model:** Ordered Logit
- *(Note: Stacking, Form trackers, and Team-specific Home Advantage were evaluated but excluded from the final $P^*$ configuration to prevent overfitting, though Stacking as a standalone layer showed the highest independent Brier improvement of 6.4%).*

**Holdout Set Performance (2013/2014 – 2015/2016):**

| Metric | Baseline Glicko-2 | Optimal ($P^*$) | Market Benchmark | $P^*$ vs Market Gap |
|--------|-------------------|-----------------|------------------|-------------------|
| **Brier Score**| 0.165376 | **0.158688** | 0.154339 | + 2.82% |
| **RPS** | 0.206041 | **0.204079** | 0.199623 | + 2.23% |
| **Log Loss** | - | **0.992780** | 0.979541 | + 1.35% |

The findings demonstrate that $P^*$ closes the gap to the market benchmark significantly. The slight remaining difference highlights the implicit pre-match information (injuries, late tactical shifts) priced into market odds that pure historical models lack.

## Monte Carlo Season Simulation
Beyond single-match forecasting, the system supports dynamic Monte Carlo season simulations. Running from Gameweek 19 to the end of the season for three holdout years, the $P^*$ configuration proved highly effective at risk quantification:

- **Mean Absolute Error (MAE):** 5.49 points.
- **Mean Absolute Rank Error (MARE):** 2.12 positions.
- **Spearman's Rank Correlation ($\rho$):** 0.8495 (average).
- **Highlights:** 
  - *2014/2015 Season:* Highly stable. Chelsea was predicted as champions with a 58.71% probability and an expected 87.46 points (actual: 87 points).
  - *Top 4 & Relegation:* Correctly identified all Top 4 teams in 14/15 and 15/16. Successfully quantified high relegation risks for Aston Villa (95.31%) and Burnley (60.46%).
  - *Rare Events:* The 15/16 Leicester City title win exposed the limits of historical inertia (assigned only 4.82% at GW19), though overall league rank correlation remained robust ($\rho = 0.8453$).

## Project Structure & Navigation
To maintain determinism and reproducibility, the project strictly separates state updates from predictions. 

- **Entry Points:**
  - `src/glicko/eval/backtest.py::run_backtest` - Live orchestration and evaluation pipeline.
  - `src/glicko/eval/ablation.py::run_ablation` - Multi-config experiment runner.
  - *Note: `src/glicko/core/orchestrator.py` and `main.py` are placeholders and not the live pipelines.*
- **Core Components:**
  - `src/glicko/core/` - Glicko math, periodization, volatility solvers, and registry.
  - `src/glicko/extensions/` - Implementations of MOV, Dominance, Shocks, Draw Models, etc.
  - `src/glicko/io/storage.py` - Deterministic artifact writers.

**Documentation:**
- `AGENTS.md` - Mandatory reading for AI agents and contributors detailing invariants and truth sources.
- `Specification.md` - Mathematical definitions, behavioral specifications, and pseudocode.
- `PROJECT_GUIDE.md` - Newcomer walkthrough and architecture map.

## Quick Start

**1. Install dependencies**
```bash
pip install -r requirements.txt
```
*(Ensure you are in an active virtual environment)*

**2. Run the Test Suite**
The project relies on a comprehensive suite of executable contracts.
```bash
pytest
```

**3. Run an Evaluation**
```bash
python evaluate_models.py
```
Or use the custom scripts to run specific experiments:
```bash
python run_custom_backtest.py
python run_final_simulation.py
```

## Limitations & Future Work
While the thesis achieved its primary objectives, several avenues for future research remain:
- **Scope:** The dataset is currently limited to the English Premier League over an 8-year span. Expanding to other leagues or modern seasons will test generalizability.
- **Draw Modeling:** The 1X2 prediction layer relies heavily on expected points. Advanced draw models integrating contextual match semantics could further improve RPS.
- **Extension Refinement:** Components like Structural Shocks and Dominance Weighting can be further optimized, particularly by integrating deeper pre-match news and tactical data.

---
*This repository represents a foundational step towards modern football analytics, demonstrating that probabilistic rating systems are not just for ordering teams, but are central engines for causal forecasting, risk simulation, and strategic decision support.*
