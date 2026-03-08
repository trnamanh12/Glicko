"""Tests for the dominance weighting extension (Spec §20)."""

import math

import pandas as pd
import pytest

from glicko.config import GlickoConfig
from glicko.extensions.dominance import (
    _safe_float,
    _possession_share_home,
    compute_dominance_weight,
)


# --- Helper for building match rows ---

def _make_row(**kwargs) -> pd.Series:
    return pd.Series(kwargs)


def _dom_config(**overrides) -> GlickoConfig:
    defaults = dict(
        dominance_weighting_enabled=True,
        dominance_kappa=0.3,
        dominance_w1=0.5,
        dominance_w2=0.35,
        dominance_w3=0.15,
    )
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
    def test_uses_ratio_when_both_present(self):
        assert _possession_share_home(60.0, 40.0) == pytest.approx(0.6)

    def test_falls_back_to_percent_when_away_missing(self):
        assert _possession_share_home(55.0, None) == pytest.approx(0.55)

    def test_invalid_percent_returns_none(self):
        assert _possession_share_home(120.0, None) is None

    def test_negative_returns_none(self):
        assert _possession_share_home(-1.0, 50.0) is None


# --- Tests for compute_dominance_weight ---

class TestComputeDominanceWeight:
    def test_kappa_zero_returns_one(self):
        cfg = _dom_config(dominance_kappa=0.0)
        row = _make_row(possession_home=60, possession_away=40)
        assert compute_dominance_weight(row, cfg, score_home=1.0) == pytest.approx(1.0)

    def test_missing_all_stats_returns_one(self):
        cfg = _dom_config()
        row = _make_row()  # no stat columns at all
        assert compute_dominance_weight(row, cfg, score_home=1.0) == pytest.approx(1.0)

    def test_draw_returns_one_regardless_of_stats(self):
        """Draw => omega is neutral (1.0) regardless of possession."""
        cfg = _dom_config()
        row = _make_row(possession_home=70, possession_away=30)
        omega = compute_dominance_weight(row, cfg, score_home=0.5)
        assert omega == pytest.approx(1.0)

    def test_home_win_with_home_dominance_upweights(self):
        """Win + dominant => omega > baseline."""
        cfg = _dom_config()
        row = _make_row(possession_home=65, possession_away=35)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega > 1.0

    def test_home_win_with_away_dominance_downweights(self):
        """Very low winner possession => omega < 1 (lucky win)."""
        cfg = _dom_config()
        row = _make_row(possession_home=35, possession_away=65)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega < 1.0

    def test_home_loss_with_away_dominance_upweights(self):
        """Loss + outplayed => sign(-1) * negative D => positive contribution => omega > 1."""
        cfg = _dom_config()
        row = _make_row(possession_home=35, possession_away=65)
        omega = compute_dominance_weight(row, cfg, score_home=0.0)
        assert omega > 1.0

    def test_omega_never_below_floor(self):
        cfg = _dom_config(dominance_kappa=10.0)  # very aggressive
        row = _make_row(possession_home=10, possession_away=90)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega >= 0.1

    def test_only_home_possession_available(self):
        cfg = _dom_config()
        row = _make_row(possession_home=60)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        # D = w1 * (0.60 - 0.5) = 0.5 * 0.1 = 0.05, omega = 1.0 + 0.3 * 1 * 0.05 = 1.015
        assert omega > 1.0
        assert omega < 1.1  # small effect with only one component

    def test_small_possession_deficit_is_normal_win(self):
        """48-52 possession should not be labeled as a lucky win."""
        cfg = _dom_config(dominance_lucky_possession_threshold=0.43)
        row = _make_row(possession_home=48, possession_away=52)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega == pytest.approx(1.0)

    def test_symmetric_home_away(self):
        """50-50 stats => D=0 => omega=baseline regardless of score."""
        cfg = _dom_config()
        row = _make_row(possession_home=50, possession_away=50)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega == pytest.approx(1.0)
