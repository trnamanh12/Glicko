"""Extension: dominance weighting (update-time weights only).

Spec §20: Match-dominance weighting.

This extension assigns an additional confidence weight omega to a match's rating
update, based on post-match dominance statistics.

Design constraints:
- Must be strictly positive (clamped to [0.1, inf)).
- Must be robust to missing columns (then omega=1).
- Must not affect prediction-time features.

Formula (Spec §20.4):
    omega = max(0.1, 1 + kappa * sign(S_tilde - 0.5) * D)

where D is a normalized dominance index (Spec §20.2):
    D = w1*(poss_home/100) + w2*(shoton_diff/(shoton_total+1)) + w3*(corner_diff/(corner_total+1))

Match-level stats (shoton, shotoff, cross, corner) are split per-team using
possession as a proxy (Spec §20.3).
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


def _split_stat_by_possession(
    total: float | None,
    poss_home: float | None,
    poss_away: float | None,
) -> tuple[float | None, float | None]:
    """Split a match-level total stat into home/away using possession share."""
    if total is None or poss_home is None or poss_away is None:
        return None, None
    poss_sum = poss_home + poss_away
    if poss_sum <= 0:
        return None, None
    home_share = poss_home / poss_sum
    return total * home_share, total * (1.0 - home_share)


def compute_dominance_weight(
    row: pd.Series,
    config: GlickoConfig,
    *,
    score_home: float = 0.5,
) -> float:
    """Compute a per-match update weight omega.

    Implements Spec §20.2-§20.4:
        D = w1*(poss_home/100) + w2*(shoton_diff/(shoton_total+1)) + w3*(corner_diff/(corner_total+1))
        omega = max(0.1, 1 + kappa * sign(S - 0.5) * D)

    The sign(S - 0.5) term ensures:
      - Win + dominated => omega > 1 (reliable result, upweighted)
      - Win + outplayed => omega < 1 (lucky result, downweighted)
      - Draw => omega = 1 (sign = 0, no modulation)

    Args:
        row: match row with stat columns
        config: provides kappa and w1/w2/w3 weights
        score_home: the home score (S or S_tilde), used for sign(S-0.5) term

    Returns:
        Weight omega >= 0.1. Returns 1.0 if stats are missing.
    """
    kappa = float(config.dominance_kappa)
    if kappa == 0.0:
        return 1.0

    pos_h = _safe_float(row, "possession_home")
    pos_a = _safe_float(row, "possession_away")

    # Split match-level totals into per-team estimates using possession.
    shoton_total = _safe_float(row, "shoton")
    shoton_h, shoton_a = _split_stat_by_possession(shoton_total, pos_h, pos_a)

    corner_total = _safe_float(row, "corner")
    corner_h, corner_a = _split_stat_by_possession(corner_total, pos_h, pos_a)

    # If no dominance inputs exist at all, return neutral weight.
    if pos_h is None and shoton_h is None and corner_h is None:
        return 1.0

    # Compute dominance index D using normalized ratios (Spec §20.2).
    D = 0.0
    w1 = float(config.dominance_w1)
    w2 = float(config.dominance_w2)
    w3 = float(config.dominance_w3)

    # Possession component: poss_home/100, centered around 0.5.
    if pos_h is not None:
        D += w1 * (pos_h / 100.0 - 0.5)

    # Shots-on-target component: normalized difference.
    if shoton_h is not None and shoton_a is not None:
        total = shoton_h + shoton_a + 1.0  # +1 to avoid division by zero
        D += w2 * (shoton_h - shoton_a) / total

    # Corner component: normalized difference.
    if corner_h is not None and corner_a is not None:
        total = corner_h + corner_a + 1.0
        D += w3 * (corner_h - corner_a) / total

    # Score direction term: sign(S_home - 0.5).
    score_sign = 0.0
    if score_home > 0.5:
        score_sign = 1.0
    elif score_home < 0.5:
        score_sign = -1.0

    omega = 1.0 + kappa * score_sign * D
    if not math.isfinite(omega):
        return 1.0
    return float(max(0.1, omega))
