"""Extension: dominance weighting (update-time weights only).

Spec §20: Match-dominance weighting.

This extension assigns an additional confidence weight omega to a match's rating
update, based on post-match dominance statistics.

This implementation supports four independently configurable per-side signals:
possession, total shots, shots on target, and corners.

Design constraints:
- Must be strictly positive (clamped to [0.1, inf)).
- Must be robust to missing columns (invalid components are skipped).
- Must not affect prediction-time features.

Formula (Spec §20.4):
    Let winner_dominance_share be the normalized composite dominance share for
    the match winner.

    - Normal win zone (no modulation): winner_dominance_share in [p_lucky, 1 - p_lucky]
        omega = 1.0
    - Lucky-win zone (winner had very low dominance): winner_dominance_share < p_lucky
        omega = max(0.1, 1.0 + kappa * sign(S_tilde - 0.5) * D)
    - Convincing-win zone (winner had very high dominance): winner_dominance_share > 1 - p_lucky
        omega = max(0.1, 1.0 + kappa * sign(S_tilde - 0.5) * D)

where D is a weighted composite home dominance index (Spec §20.2).
"""

from __future__ import annotations

import math

import pandas as pd

from glicko.config import GlickoConfig


def _safe_float(row: pd.Series, col: str) -> float | None:
    """Extract a finite float from a row column, or None."""
    if col not in row or pd.isna(row[col]):
        return None
    try:
        v = float(row[col])
        return v if math.isfinite(v) else None
    except Exception:
        return None


def _possession_share_home(poss_home: float | None, poss_away: float | None) -> float | None:
    """Compute home possession share in [0,1] from available columns.

    Preference order:
    - If both home/away possession are present, compute `poss_home/(poss_home+poss_away)`.
    - If only home possession is present, interpret it as a percentage and compute `poss_home/100`.

    Returns None when inputs are missing or invalid.
    """
    if poss_home is None:
        return None

    if poss_away is not None:
        if poss_home < 0.0 or poss_away < 0.0:
            return None
        poss_sum = poss_home + poss_away
        if poss_sum <= 0.0:
            return None
        return poss_home / poss_sum

    if poss_home < 0.0 or poss_home > 100.0:
        return None
    return poss_home / 100.0


def _share_home(home_value: float | None, away_value: float | None) -> float | None:
    """Compute a home share in [0, 1] from paired nonnegative totals."""
    if home_value is None or away_value is None:
        return None
    if home_value < 0.0 or away_value < 0.0:
        return None
    total = home_value + away_value
    if total <= 0.0:
        return None
    return home_value / total


def _share_gap_home(home_value: float | None, away_value: float | None) -> float | None:
    """Compute home share minus 0.5 from paired per-side totals."""
    share = _share_home(home_value, away_value)
    if share is None:
        return None
    return share - 0.5


def _dominance_components(row: pd.Series, config: GlickoConfig) -> list[tuple[str, float, float]]:
    """Return valid enabled dominance components as (name, gap, weight)."""
    components: list[tuple[str, float, float]] = []

    if config.dominance_possession_enabled and config.dominance_possession_weight > 0.0:
        poss_share = _possession_share_home(
            _safe_float(row, "possession_home"),
            _safe_float(row, "possession_away"),
        )
        if poss_share is not None:
            components.append(("possession", poss_share - 0.5, float(config.dominance_possession_weight)))

    if config.dominance_shots_enabled and config.dominance_shots_weight > 0.0:
        shots_gap = _share_gap_home(_safe_float(row, "HS"), _safe_float(row, "AS"))
        if shots_gap is not None:
            components.append(("shots", shots_gap, float(config.dominance_shots_weight)))

    if config.dominance_sot_enabled and config.dominance_sot_weight > 0.0:
        sot_gap = _share_gap_home(_safe_float(row, "HST"), _safe_float(row, "AST"))
        if sot_gap is not None:
            components.append(("sot", sot_gap, float(config.dominance_sot_weight)))

    if config.dominance_corners_enabled and config.dominance_corners_weight > 0.0:
        corners_gap = _share_gap_home(_safe_float(row, "HC"), _safe_float(row, "AC"))
        if corners_gap is not None:
            components.append(("corners", corners_gap, float(config.dominance_corners_weight)))

    return components


def compute_dominance_weight(
    row: pd.Series,
    config: GlickoConfig,
    *,
    score_home: float = 0.5,
) -> float:
    """Compute a per-match update weight omega.

    Implements Spec §20.2-§20.4:
        D = sum(component_weight * component_gap)

        If score_home is a draw (0.5), omega = 1.0.

        Otherwise let p_win be the winner's normalized composite dominance share:
          - If p_win < p_lucky: omega = max(0.1, 1.0 + kappa * sign(S - 0.5) * D)
          - If p_win > 1 - p_lucky: omega = max(0.1, 1.0 + kappa * sign(S - 0.5) * D)
          - Else: omega = 1.0

    Interpretation:
      - Wins with near-even dominance are treated as "normal" (omega = 1.0).
      - Wins with very low winner dominance (below p_lucky) are treated as "lucky"
        and can produce omega < 1.
      - Wins with very high winner dominance (above 1 - p_lucky) are treated as
        "convincing" and produce omega > 1.

    Args:
        row: match row with stat columns
        config: provides kappa plus component toggles/weights
        score_home: the home score (S or S_tilde), used for sign(S-0.5) term

    Returns:
        Weight omega >= 0.1. Returns 1.0 if all enabled components are missing/invalid.
    """
    base = 1.0
    kappa = float(config.dominance_kappa)

    p_lucky = float(getattr(config, "dominance_lucky_possession_threshold", 0.43))

    # Draws are not modulated and do not get the win baseline.
    if score_home == 0.5:
        return 1.0

    # Score direction term: sign(S_home - 0.5).
    score_sign = 0.0
    if score_home > 0.5:
        score_sign = 1.0
    elif score_home < 0.5:
        score_sign = -1.0

    components = _dominance_components(row, config)
    if not components:
        return base

    D = sum(weight * gap for _name, gap, weight in components)
    valid_weight_sum = sum(weight for _name, _gap, weight in components)
    if valid_weight_sum <= 0.0:
        return base

    # Normalized winner dominance proxy (0..1) used for lucky/convincing gating.
    winner_dominance_share = 0.5 + (score_sign * D / valid_weight_sum)

    # Normal zone: do not modulate at all.
    if p_lucky <= winner_dominance_share <= (1.0 - p_lucky):
        return base

    # Extreme zones: apply modulation (can yield omega < 1 for "clear lucky" wins).
    omega = base + kappa * score_sign * D
    if not math.isfinite(omega):
        return base
    return float(max(0.1, omega))
