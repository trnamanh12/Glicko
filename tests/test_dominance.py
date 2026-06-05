"""Tests for the dominance weighting extension (Spec §20)."""

import pandas as pd
import pytest

from glicko.config import GlickoConfig
from glicko.extensions.dominance import (
    _safe_float,
    _possession_share_home,
    _share_gap_home,
    compute_dominance_weight,
)


# --- Helper for building match rows ---

def _make_row(**kwargs) -> pd.Series:
    return pd.Series(kwargs)


def _dom_config(**overrides) -> GlickoConfig:
    defaults = dict(
        dominance_weighting_enabled=True,
        dominance_kappa=0.3,
    )
    defaults.update(overrides)
    return GlickoConfig(**defaults)


def _single_component_config(component: str, **overrides) -> GlickoConfig:
    defaults = dict(
        dominance_weighting_enabled=True,
        dominance_possession_enabled=False,
        dominance_shots_enabled=False,
        dominance_sot_enabled=False,
        dominance_corners_enabled=False,
    )
    defaults[f"dominance_{component}_enabled"] = True
    defaults.update(overrides)
    return GlickoConfig(**defaults)


# --- Unit tests for helpers ---

class TestSafeFloat:
    def test_normal(self):
        row = _make_row(x=3.14)
        assert _safe_float(row, "x") == pytest.approx(3.14)

    def test_missing_col(self):
        row = _make_row(x=1.0)
        assert _safe_float(row, "y") is None

    def test_nan(self):
        row = _make_row(x=float("nan"))
        assert _safe_float(row, "x") is None

    def test_inf(self):
        row = _make_row(x=float("inf"))
        assert _safe_float(row, "x") is None

    def test_none(self):
        row = _make_row(x=None)
        assert _safe_float(row, "x") is None


class TestPossessionShareHome:
    """Tests for computing home possession share from paired home/away possession stats."""
    def test_uses_ratio_when_both_present(self):
        assert _possession_share_home(60.0, 40.0) == pytest.approx(0.6)

    def test_falls_back_to_percent_when_away_missing(self):
        assert _possession_share_home(55.0, None) == pytest.approx(0.55)

    def test_invalid_percent_returns_none(self):
        assert _possession_share_home(120.0, None) is None

    def test_negative_returns_none(self):
        assert _possession_share_home(-1.0, 50.0) is None


class TestShareGapHome:
    def test_share_gap_from_paired_totals(self):
        assert _share_gap_home(15.0, 5.0) == pytest.approx(0.25)

    def test_zero_total_returns_none(self):
        assert _share_gap_home(0.0, 0.0) is None

    def test_missing_or_negative_returns_none(self):
        assert _share_gap_home(None, 5.0) is None
        assert _share_gap_home(5.0, -1.0) is None


# --- Tests for compute_dominance_weight ---

class TestComputeDominanceWeight:
    def test_kappa_zero_returns_one(self):
        cfg = _dom_config(dominance_kappa=0.0)
        row = _make_row(possession_home=70, possession_away=30)
        assert compute_dominance_weight(row, cfg, score_home=1.0) == pytest.approx(1.0)

    def test_missing_all_stats_returns_one(self):
        cfg = _dom_config()
        row = _make_row()  # no stat columns at all
        assert compute_dominance_weight(row, cfg, score_home=1.0) == pytest.approx(1.0)

    def test_draw_returns_one_regardless_of_stats(self):
        """Draw => omega is neutral (1.0) regardless of dominance stats."""
        cfg = _dom_config()
        row = _make_row(possession_home=70, possession_away=30, HS=25, AS=2, HST=10, AST=1, HC=12, AC=1)
        omega = compute_dominance_weight(row, cfg, score_home=0.5)
        assert omega == pytest.approx(1.0)

    def test_home_win_with_possession_dominance_upweights(self):
        cfg = _single_component_config("possession")
        row = _make_row(possession_home=65, possession_away=35)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega > 1.0

    def test_home_win_with_shot_dominance_upweights(self):
        cfg = _single_component_config("shots")
        row = _make_row(HS=20, AS=5)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega > 1.0

    def test_home_win_with_sot_dominance_upweights(self):
        cfg = _single_component_config("sot")
        row = _make_row(HST=9, AST=1)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega > 1.0

    def test_home_win_with_corner_dominance_upweights(self):
        cfg = _single_component_config("corners")
        row = _make_row(HC=10, AC=2)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega > 1.0

    def test_home_win_with_away_composite_dominance_downweights(self):
        """Very low winner dominance => omega < 1 (lucky win)."""
        cfg = _dom_config()
        row = _make_row(possession_home=35, possession_away=65)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega < 1.0

    def test_home_loss_with_away_dominance_upweights(self):
        """Loss + outplayed => sign(-1) * negative D => positive contribution."""
        cfg = _dom_config()
        row = _make_row(possession_home=35, possession_away=65, HS=6, AS=18, HST=2, AST=8, HC=2, AC=9)
        omega = compute_dominance_weight(row, cfg, score_home=0.0)
        assert omega > 1.0

    def test_omega_never_below_floor(self):
        cfg = _single_component_config("possession", dominance_kappa=10.0)  # very aggressive
        row = _make_row(possession_home=10, possession_away=90)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega >= 0.1

    def test_only_home_possession_available(self):
        cfg = _single_component_config("possession")
        row = _make_row(possession_home=60)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        # D = 0.5 * (0.60 - 0.5) = 0.05, omega = 1.0 + 0.3 * 1 * 0.05 = 1.015
        assert omega > 1.0
        assert omega < 1.1  # small effect with only one component

    def test_small_possession_deficit_is_normal_win(self):
        """48-52 dominance should not be labeled as a lucky win."""
        cfg = _single_component_config("possession", dominance_lucky_possession_threshold=0.43)
        row = _make_row(possession_home=48, possession_away=52)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega == pytest.approx(1.0)

    def test_symmetric_home_away(self):
        """50-50 stats => D=0 => omega=baseline regardless of score."""
        cfg = _dom_config()
        row = _make_row(possession_home=50, possession_away=50, HS=10, AS=10, HST=4, AST=4, HC=5, AC=5)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega == pytest.approx(1.0)

    def test_disabled_component_has_no_effect(self):
        cfg = _single_component_config("corners")
        row = _make_row(HS=30, AS=1, HST=15, AST=0, HC=5, AC=5)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega == pytest.approx(1.0)

    def test_custom_weight_changes_omega(self):
        row = _make_row(HS=20, AS=5)
        low_weight_cfg = _single_component_config("shots", dominance_shots_weight=0.1)
        high_weight_cfg = _single_component_config("shots", dominance_shots_weight=1.0)

        low = compute_dominance_weight(row, low_weight_cfg, score_home=1.0)
        high = compute_dominance_weight(row, high_weight_cfg, score_home=1.0)

        assert high > low > 1.0

    def test_invalid_component_is_ignored(self):
        cfg = _dom_config(
            dominance_sot_enabled=False,
            dominance_corners_enabled=False,
            dominance_lucky_possession_threshold=0.43,
        )
        row = _make_row(possession_home=65, possession_away=35, HS=-1, AS=10)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega > 1.0

    def test_all_enabled_components_invalid_returns_one(self):
        cfg = _dom_config()
        row = _make_row(possession_home=-1, possession_away=50, HS=0, AS=0, HST=0, AST=0, HC=0, AC=0)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega == pytest.approx(1.0)

    def test_composite_gating_can_treat_neutral_possession_as_convincing(self):
        cfg = _dom_config()
        row = _make_row(possession_home=50, possession_away=50, HS=24, AS=4, HST=10, AST=1, HC=12, AC=2)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega > 1.0
