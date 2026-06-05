from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Sequence

RatingSystem = Literal["glicko1", "glicko2"]
RatingMode = Literal["team", "player", "hybrid"]
PeriodMode = Literal["per_match", "per_stage", "weekly"]
VolatilityFailPolicy = Literal["raise", "keep_sigma"]
InactivityMode = Literal["periods", "days_break_aware"]
DrawModel = Literal["none", "ordered_logit", "empirical_gap", "market_gap", "davidson"]
OrderedLogitRefitMode = Literal["expanding", "rolling"]
LinkFunction = Literal["logistic", "student_t"]
MovModel = Literal["logistic", "surprise_adjusted"]
StackingModel = Literal["ridge", "elastic_net", "gbdt"]


@dataclass(frozen=True, slots=True)
class GlickoConfig:
    """Validated configuration contract for the full pipeline."""

    # --- high-level modes ---
    rating_system: RatingSystem = "glicko2"
    rating_mode: RatingMode = "team"
    period_mode: PeriodMode = "per_stage"

    # --- common core ---
    initial_R: float = 1500.0
    initial_RD: float = 350.0
    rd_max: float = 350.0
    home_advantage_R: float = 0.0
    team_home_advantage_enabled: bool = False
    team_home_advantage_alpha: float = 0.15
    team_home_advantage_k_R: float = 30.0
    team_ha_update_version: Literal["v1_naive", "v2_bayesian"] = "v2_bayesian"
    team_ha_double_count_fix: Literal["none", "direction1_core_aware", "direction2_tracker_neutral"] = "none"
    team_ha_reset_on_season: bool = True

    # --- Glicko-1 ---
    c: float | None = None
    inactivity_mode: InactivityMode = "days_break_aware"
    inactivity_grace_days: float = 7.0
    inactivity_unit_days: float = 7.0

    # --- Glicko-2 ---
    scale: float = 173.7178
    initial_sigma: float = 0.06
    tau: float = 0.5 # volatility constraint parameter
    epsilon: float = 1e-6
    max_iter: int = 100
    volatility_fail_policy: VolatilityFailPolicy = "keep_sigma"
    link_function: LinkFunction = "logistic"
    student_t_nu: float = 7.0

    # --- extensions ---
    mov_enabled: bool = False
    mov_model: MovModel = "logistic"
    mov_lambda: float = 0.7

    # --- momentum / form (prediction-time only) ---
    form_enabled: bool = False
    form_rho: float = 0.85
    form_beta_R: float = 50.0
    form_residual_clip: float = 5.0
    form_reset_on_season: bool = True

    # --- unbeaten streak (prediction-time only) ---
    unbeaten_enabled: bool = False
    unbeaten_beta_R: float = 10.0
    unbeaten_cap_matches: int = 5
    unbeaten_reset_on_season: bool = True

    draw_model: DrawModel = "none"
    ordered_logit_min_matches: int = 200
    ordered_logit_refit_mode: OrderedLogitRefitMode = "expanding"
    ordered_logit_window_periods: int | None = None
    ordered_logit_l2: float = 1e-3

    stacking_enabled: bool = False
    stacking_lineup_enabled: bool = False
    stacking_tactical_gap_enabled: bool = False
    stacking_formation_enabled: bool = False
    stacking_rolling_dominance_enabled: bool = False
    stacking_model: StackingModel = "gbdt"
    stacking_min_matches: int = 200
    stacking_refit_mode: OrderedLogitRefitMode = "expanding"
    stacking_window_periods: int | None = None
    stacking_l2: float = 1e-3
    stacking_l1_ratio: float = 0.5
    stacking_max_iter: int = 1000
    # When True (default), the stacking model uses market odds (market_home_E,
    # market_gap) as input features.  Set to False to evaluate the model fairly
    # against the market — the market benchmark metrics are still computed and
    # reported, but the stacking model cannot "see" market odds.
    stacking_use_market_features: bool = True

    market_benchmark_enabled: bool = False
    market_bookmakers: Sequence[str] = field(default_factory=lambda: ("B365", "WH", "VC"))

    fifa_prior_enabled: bool = False
    fifa_gamma: float = 10.0
    fifa_R_base: float = 1500.0
    fifa_F_center: float = 73.0
    fifa_initial_RD: float = 300.0

    position_weights_enabled: bool = False
    position_alpha_gk: float = 0.5
    position_alpha_def: float = 1.0
    position_alpha_mid: float = 1.2
    position_alpha_fwd: float = 1.3

    age_volatility_enabled: bool = False
    sigma_age_adj: float = 0.02
    age_rd_enabled: bool = False
    rd_age_adj: float = 25.0
    age_pivot: float = 27.4


    dominance_weighting_enabled: bool = False
    dominance_kappa: float = 0.3
    dominance_possession_enabled: bool = True
    dominance_shots_enabled: bool = True
    dominance_sot_enabled: bool = True
    dominance_corners_enabled: bool = True
    dominance_possession_weight: float = 0.2
    dominance_shots_weight: float = 0.25
    dominance_sot_weight: float = 0.4
    dominance_corners_weight: float = 0.15
    # Legacy aliases kept for older experiment configs; the multi-factor
    # dominance implementation uses the explicit component weights above.
    dominance_w1: float = 0.5
    dominance_w2: float = 0.35
    dominance_w3: float = 0.15
    dominance_lucky_possession_threshold: float = 0.48

    # --- Structural Shocks ---
    shock_enabled: bool = False
    shock_season_decay: float = 0.85
    shock_season_rd_boost: float = 30.0
    shock_season_reset_sigma: bool = True
    shock_mid_stage: int = 20
    shock_mid_decay: float = 0.95
    shock_mid_rd_boost: float = 15.0
    shock_mid_reset_sigma: bool = True

    @property
    def q(self) -> float:
        """Glicko-1 constant q = ln(10) / 400."""
        return math.log(10.0) / 400.0

    def validate(self) -> None:
        """Validate the contract and raise ``ValueError`` on the first failure."""
        if self.rating_system not in ("glicko1", "glicko2"):
            raise ValueError(f"rating_system must be 'glicko1' or 'glicko2', got {self.rating_system!r}")

        if self.rating_mode not in ("team", "player", "hybrid"):
            raise ValueError(f"rating_mode must be 'team'|'player'|'hybrid', got {self.rating_mode!r}")

        if self.period_mode not in ("per_match", "per_stage", "weekly"):
            raise ValueError(f"period_mode must be 'per_match'|'per_stage'|'weekly', got {self.period_mode!r}")

        if self.inactivity_mode not in ("periods", "days_break_aware"):
            raise ValueError(
                "inactivity_mode must be 'periods'|'days_break_aware', "
                f"got {self.inactivity_mode!r}"
            )
        if self.link_function not in ("logistic", "student_t"):
            raise ValueError(
                "link_function must be one of 'logistic'|'student_t', "
                f"got {self.link_function!r}"
            )
        if self.mov_model not in ("logistic", "surprise_adjusted"):
            raise ValueError(
                "mov_model must be one of 'logistic'|'surprise_adjusted', "
                f"got {self.mov_model!r}"
            )
        if self.team_ha_update_version not in ("v1_naive", "v2_bayesian"):
            raise ValueError(
                "team_ha_update_version must be one of 'v1_naive'|'v2_bayesian', "
                f"got {self.team_ha_update_version!r}"
            )
        if self.team_ha_double_count_fix not in ("none", "direction1_core_aware", "direction2_tracker_neutral"):
            raise ValueError(
                "team_ha_double_count_fix must be one of 'none'|'direction1_core_aware'|'direction2_tracker_neutral', "
                f"got {self.team_ha_double_count_fix!r}"
            )

        for name, val in (
            ("initial_R", self.initial_R),
            ("initial_RD", self.initial_RD),
            ("rd_max", self.rd_max),
            ("home_advantage_R", self.home_advantage_R),
            ("team_home_advantage_alpha", self.team_home_advantage_alpha),
            ("team_home_advantage_k_R", self.team_home_advantage_k_R),
            ("inactivity_grace_days", self.inactivity_grace_days),
            ("inactivity_unit_days", self.inactivity_unit_days),
            ("student_t_nu", self.student_t_nu),
            ("dominance_kappa", self.dominance_kappa),
            ("dominance_possession_weight", self.dominance_possession_weight),
            ("dominance_shots_weight", self.dominance_shots_weight),
            ("dominance_sot_weight", self.dominance_sot_weight),
            ("dominance_corners_weight", self.dominance_corners_weight),
            ("dominance_lucky_possession_threshold", self.dominance_lucky_possession_threshold),
            ("sigma_age_adj", self.sigma_age_adj),
            ("rd_age_adj", self.rd_age_adj),
            ("age_pivot", self.age_pivot),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val!r}")

        for name, val in (
            ("dominance_kappa", self.dominance_kappa),
            ("dominance_possession_weight", self.dominance_possession_weight),
            ("dominance_shots_weight", self.dominance_shots_weight),
            ("dominance_sot_weight", self.dominance_sot_weight),
            ("dominance_corners_weight", self.dominance_corners_weight),
            ("sigma_age_adj", self.sigma_age_adj),
            ("rd_age_adj", self.rd_age_adj),
            ("age_pivot", self.age_pivot),
        ):
            if val < 0.0:
                raise ValueError(f"{name} must be >= 0, got {val!r}")

        if self.dominance_weighting_enabled:
            active_dominance_weight = 0.0
            if self.dominance_possession_enabled:
                active_dominance_weight += float(self.dominance_possession_weight)
            if self.dominance_shots_enabled:
                active_dominance_weight += float(self.dominance_shots_weight)
            if self.dominance_sot_enabled:
                active_dominance_weight += float(self.dominance_sot_weight)
            if self.dominance_corners_enabled:
                active_dominance_weight += float(self.dominance_corners_weight)
            if active_dominance_weight <= 0.0:
                raise ValueError(
                    "dominance_weighting_enabled requires at least one enabled "
                    "dominance component with a positive weight"
                )

        if not (0.0 < self.dominance_lucky_possession_threshold < 0.5):
            raise ValueError(
                "dominance_lucky_possession_threshold must be in (0, 0.5), "
                f"got {self.dominance_lucky_possession_threshold!r}"
            )

        if self.initial_RD <= 0:
            raise ValueError(f"initial_RD must be > 0, got {self.initial_RD}")
        if self.rd_max <= 0:
            raise ValueError(f"rd_max must be > 0, got {self.rd_max}")
        if self.inactivity_grace_days < 0:
            raise ValueError(f"inactivity_grace_days must be >= 0, got {self.inactivity_grace_days}")
        if self.inactivity_unit_days <= 0:
            raise ValueError(f"inactivity_unit_days must be > 0, got {self.inactivity_unit_days}")
        if self.student_t_nu <= 2.0:
            raise ValueError(f"student_t_nu must be > 2.0, got {self.student_t_nu!r}")
        if self.initial_RD > self.rd_max:
            raise ValueError(
                f"initial_RD must be <= rd_max (cap), got initial_RD={self.initial_RD}, rd_max={self.rd_max}"
            )

        if not (0.0 < self.team_home_advantage_alpha < 1.0):
            raise ValueError(
                "team_home_advantage_alpha must be in (0, 1), "
                f"got {self.team_home_advantage_alpha!r}"
            )
        if self.team_home_advantage_k_R <= 0.0:
            raise ValueError(
                "team_home_advantage_k_R must be > 0, "
                f"got {self.team_home_advantage_k_R!r}"
            )

        # Glicko-1 checks
        if self.rating_system == "glicko1":
            if self.c is None:
                raise ValueError("Glicko-1 requires c (RD inflation constant) to be set")
            if not math.isfinite(self.c) or self.c <= 0:
                raise ValueError(f"c must be finite and > 0 for Glicko-1, got {self.c!r}")
            if self.link_function != "logistic":
                raise ValueError("link_function='student_t' is supported only with rating_system='glicko2'")

        # Glicko-2 checks
        if self.rating_system == "glicko2":
            if self.scale <= 0 or not math.isfinite(self.scale):
                raise ValueError(f"scale must be finite and > 0, got {self.scale!r}")
            if self.initial_sigma <= 0 or not math.isfinite(self.initial_sigma):
                raise ValueError(f"initial_sigma must be finite and > 0, got {self.initial_sigma!r}")
            if self.tau <= 0 or not math.isfinite(self.tau):
                raise ValueError(f"tau must be finite and > 0, got {self.tau!r}")
            if self.epsilon <= 0 or not math.isfinite(self.epsilon):
                raise ValueError(f"epsilon must be finite and > 0, got {self.epsilon!r}")
            if self.max_iter <= 0:
                raise ValueError(f"max_iter must be > 0, got {self.max_iter!r}")
            if self.volatility_fail_policy not in ("raise", "keep_sigma"):
                raise ValueError(
                    f"volatility_fail_policy must be 'raise'|'keep_sigma', got {self.volatility_fail_policy!r}"
                )

        if self.mov_enabled:
            if self.mov_lambda <= 0 or not math.isfinite(self.mov_lambda):
                raise ValueError(f"mov_lambda must be finite and > 0, got {self.mov_lambda!r}")

        # Momentum / form checks
        for name, val in (
            ("form_rho", self.form_rho),
            ("form_beta_R", self.form_beta_R),
            ("form_residual_clip", self.form_residual_clip),
            ("unbeaten_beta_R", self.unbeaten_beta_R),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val!r}")
        if not (0.0 <= self.form_rho < 1.0):
            raise ValueError(f"form_rho must be in [0, 1), got {self.form_rho!r}")
        if self.form_beta_R < 0.0:
            raise ValueError(f"form_beta_R must be >= 0, got {self.form_beta_R!r}")
        if self.form_residual_clip <= 0.0:
            raise ValueError(f"form_residual_clip must be > 0, got {self.form_residual_clip!r}")
        if self.unbeaten_beta_R < 0.0:
            raise ValueError(f"unbeaten_beta_R must be >= 0, got {self.unbeaten_beta_R!r}")
        if isinstance(self.unbeaten_cap_matches, bool) or not isinstance(self.unbeaten_cap_matches, int):
            raise ValueError(
                "unbeaten_cap_matches must be an integer > 0, "
                f"got {self.unbeaten_cap_matches!r}"
            )
        if self.unbeaten_cap_matches <= 0:
            raise ValueError(
                "unbeaten_cap_matches must be > 0, "
                f"got {self.unbeaten_cap_matches!r}"
            )

        if self.draw_model not in ("none", "ordered_logit", "empirical_gap", "market_gap", "davidson"):
            raise ValueError(
                "draw_model must be one of "
                "'none'|'ordered_logit'|'empirical_gap'|'market_gap'|'davidson', "
                f"got {self.draw_model!r}"
            )
        if self.ordered_logit_min_matches <= 0:
            raise ValueError(
                f"ordered_logit_min_matches must be > 0, got {self.ordered_logit_min_matches!r}"
            )
        if self.ordered_logit_refit_mode not in ("expanding", "rolling"):
            raise ValueError(
                "ordered_logit_refit_mode must be 'expanding'|'rolling', "
                f"got {self.ordered_logit_refit_mode!r}"
            )
        if not math.isfinite(self.ordered_logit_l2) or self.ordered_logit_l2 < 0.0:
            raise ValueError(f"ordered_logit_l2 must be finite and >= 0, got {self.ordered_logit_l2!r}")
        if self.ordered_logit_refit_mode == "rolling":
            if self.ordered_logit_window_periods is None or self.ordered_logit_window_periods <= 0:
                raise ValueError(
                    "ordered_logit_window_periods must be a positive integer when "
                    "ordered_logit_refit_mode == 'rolling'"
                )
        elif self.ordered_logit_window_periods is not None and self.ordered_logit_window_periods <= 0:
            raise ValueError(
                "ordered_logit_window_periods must be > 0 when provided, "
                f"got {self.ordered_logit_window_periods!r}"
            )

        if self.stacking_model not in ("ridge", "elastic_net", "gbdt"):
            raise ValueError(
                "stacking_model must be one of 'ridge'|'elastic_net'|'gbdt', "
                f"got {self.stacking_model!r}"
            )
        if self.stacking_min_matches <= 0:
            raise ValueError(f"stacking_min_matches must be > 0, got {self.stacking_min_matches!r}")
        if not math.isfinite(self.stacking_l2) or self.stacking_l2 < 0.0:
            raise ValueError(f"stacking_l2 must be finite and >= 0, got {self.stacking_l2!r}")
        if not math.isfinite(self.stacking_l1_ratio) or not (0.0 <= self.stacking_l1_ratio <= 1.0):
            raise ValueError(
                f"stacking_l1_ratio must be finite and in [0, 1], got {self.stacking_l1_ratio!r}"
            )
        if self.stacking_max_iter <= 0:
            raise ValueError(f"stacking_max_iter must be > 0, got {self.stacking_max_iter!r}")
        if self.stacking_refit_mode not in ("expanding", "rolling"):
            raise ValueError(
                "stacking_refit_mode must be 'expanding'|'rolling', "
                f"got {self.stacking_refit_mode!r}"
            )
        if self.stacking_refit_mode == "rolling":
            if self.stacking_window_periods is None or self.stacking_window_periods <= 0:
                raise ValueError(
                    "stacking_window_periods must be a positive integer when "
                    "stacking_refit_mode == 'rolling'"
                )
        elif self.stacking_window_periods is not None and self.stacking_window_periods <= 0:
            raise ValueError(
                "stacking_window_periods must be > 0 when provided, "
                f"got {self.stacking_window_periods!r}"
            )

        if self.stacking_enabled and self.stacking_model not in ("ridge", "elastic_net") and self.market_benchmark_enabled and self.stacking_use_market_features:
            raise ValueError(
                "stacking_use_market_features must be False when using non-linear stacking_model "
                "to prevent market data leakage into a non-linear model."
            )

        if self.market_benchmark_enabled:
            if len(self.market_bookmakers) == 0:
                raise ValueError("market_bookmakers must be a non-empty list/tuple when market_benchmark_enabled")

        if self.position_weights_enabled and self.rating_mode not in ("player", "hybrid"):
            raise ValueError("position_weights_enabled requires rating_mode == 'player' or 'hybrid'")

        if self.fifa_prior_enabled:
            if self.fifa_initial_RD <= 0 or not math.isfinite(self.fifa_initial_RD):
                raise ValueError(f"fifa_initial_RD must be finite and > 0, got {self.fifa_initial_RD!r}")

        if self.shock_enabled:
            if not math.isfinite(self.shock_season_decay) or not (0.0 <= self.shock_season_decay <= 1.0):
                raise ValueError("shock_season_decay must be between 0.0 and 1.0")
            if not math.isfinite(self.shock_mid_decay) or not (0.0 <= self.shock_mid_decay <= 1.0):
                raise ValueError("shock_mid_decay must be between 0.0 and 1.0")
            if self.shock_season_rd_boost < 0:
                raise ValueError("shock_season_rd_boost must be non-negative")
            if self.shock_mid_rd_boost < 0:
                raise ValueError("shock_mid_rd_boost must be non-negative")

    def __post_init__(self) -> None:
        # dataclass(frozen=True) => object is immutable; validate at construction time.
        self.validate()
