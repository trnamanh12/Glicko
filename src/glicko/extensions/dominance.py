"""Extension: dominance weighting (update-time weights only).

Spec §20: Match-dominance weighting.

This extension assigns an additional confidence weight omega to a match's rating
update, based on post-match dominance statistics.

This implementation intentionally uses *possession only* (per-team columns
`possession_home`, `possession_away`). Shot-based features are excluded because
deriving per-team shot counts from match-level totals can introduce large,
unstable errors.

Design constraints:
- Must be strictly positive (clamped to [0.1, inf)).
- Must be robust to missing columns (then omega=1.0).
- Must not affect prediction-time features.

Formula (Spec §20.4):
    Let p_win be the winner's possession share.

    - Normal win zone (no modulation): p_win in [p_lucky, 1 - p_lucky]
        omega = 1.0
    - Lucky-win zone (winner had very low possession): p_win < p_lucky
        omega = max(0.1, 1.0 + kappa * sign(S_tilde - 0.5) * D)
    - Convincing-win zone (winner had very high possession): p_win > 1 - p_lucky
        omega = max(0.1, 1.0 + kappa * sign(S_tilde - 0.5) * D)

where D is a normalized possession dominance index (Spec §20.2):
    D = w1 * (poss_share_home - 0.5)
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


def compute_dominance_weight(
    row: pd.Series,
    config: GlickoConfig,
    *,
    score_home: float = 0.5,
) -> float:
    """Compute a per-match update weight omega.

    Implements Spec §20.2-§20.4 (possession-only):
        D = w1 * (poss_share_home - 0.5)

        If score_home is a draw (0.5), omega = 1.0.

        Otherwise let p_win be the winner's possession share:
          - If p_win < p_lucky: omega = max(0.1, 1.0 + kappa * sign(S - 0.5) * D)
          - If p_win > 1 - p_lucky: omega = max(0.1, 1.0 + kappa * sign(S - 0.5) * D)
          - Else: omega = 1.0

    Interpretation:
      - Wins with near-even possession are treated as "normal" (omega = 1.0).
      - Wins with very low winner possession (below p_lucky) are treated as "lucky"
        and can produce omega < 1.
      - Wins with very high winner possession (above 1 - p_lucky) are treated as
        "convincing" and produce omega > 1.

    Args:
        row: match row with stat columns
        config: provides kappa and w1 weight
        score_home: the home score (S or S_tilde), used for sign(S-0.5) term

    Returns:
        Weight omega >= 0.1. Returns 1.0 if possession stats are missing/invalid.
    """
    base = 1.0
    kappa = float(config.dominance_kappa)

    p_lucky = float(getattr(config, "dominance_lucky_possession_threshold", 0.43))

    # Draws are not modulated and do not get the win baseline.
    if score_home == 0.5:
        return 1.0

    pos_h = _safe_float(row, "possession_home")
    pos_a = _safe_float(row, "possession_away")

    poss_share_home = _possession_share_home(pos_h, pos_a)
    if poss_share_home is None:
        return base

    # Possession-only dominance index (positive => home dominated).
    w1 = float(config.dominance_w1)
    D = w1 * (poss_share_home - 0.5)

    # Score direction term: sign(S_home - 0.5).
    score_sign = 0.0
    if score_home > 0.5:
        score_sign = 1.0
    elif score_home < 0.5:
        score_sign = -1.0

    # Winner possession share (0..1) used for lucky/convincing gating.
    winner_poss = poss_share_home if score_sign > 0.0 else (1.0 - poss_share_home)

    # Normal zone: do not modulate at all.
    if p_lucky <= winner_poss <= (1.0 - p_lucky):
        return base

    # Extreme zones: apply modulation (can yield omega < 1 for "clear lucky" wins).
    omega = base + kappa * score_sign * D
    if not math.isfinite(omega):
        return base
    return float(max(0.1, omega))
