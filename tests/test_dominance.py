"""Tests for the dominance weighting extension (Spec §20)."""

import math

import pandas as pd
import pytest

from glicko.config import GlickoConfig
from glicko.extensions.dominance import (
    _safe_float,
    _split_stat_by_possession,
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


class TestSplitStatByPossession:
    def test_equal_possession(self):
        h, a = _split_stat_by_possession(10.0, 50.0, 50.0)
        assert h == pytest.approx(5.0)
        assert a == pytest.approx(5.0)

    def test_unequal_possession(self):
        h, a = _split_stat_by_possession(12.0, 60.0, 40.0)
        assert h == pytest.approx(7.2)
        assert a == pytest.approx(4.8)

    def test_missing_total(self):
        h, a = _split_stat_by_possession(None, 50.0, 50.0)
        assert h is None
        assert a is None

    def test_zero_possession(self):
        h, a = _split_stat_by_possession(10.0, 0.0, 0.0)
        assert h is None
        assert a is None


# --- Tests for compute_dominance_weight ---

class TestComputeDominanceWeight:
    def test_kappa_zero_returns_one(self):
        cfg = _dom_config(dominance_kappa=0.0)
        row = _make_row(possession_home=60, possession_away=40, shoton=10, corner=8)
        assert compute_dominance_weight(row, cfg, score_home=1.0) == 1.0

    def test_missing_all_stats_returns_one(self):
        cfg = _dom_config()
        row = _make_row()  # no stat columns at all
        assert compute_dominance_weight(row, cfg, score_home=1.0) == 1.0

    def test_draw_returns_one_regardless_of_stats(self):
        """Draw => sign(0.5 - 0.5) = 0 => omega = 1."""
        cfg = _dom_config()
        row = _make_row(possession_home=70, possession_away=30, shoton=10, corner=6)
        omega = compute_dominance_weight(row, cfg, score_home=0.5)
        assert omega == pytest.approx(1.0)

    def test_home_win_with_home_dominance_upweights(self):
        """Win + dominant => omega > 1."""
        cfg = _dom_config()
        row = _make_row(possession_home=65, possession_away=35, shoton=14, corner=10)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega > 1.0

    def test_home_win_with_away_dominance_downweights(self):
        """Win + outplayed => omega < 1."""
        cfg = _dom_config()
        row = _make_row(possession_home=35, possession_away=65, shoton=14, corner=10)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega < 1.0

    def test_home_loss_with_away_dominance_upweights(self):
        """Loss + outplayed => sign(-1) * negative D => positive contribution => omega > 1."""
        cfg = _dom_config()
        row = _make_row(possession_home=35, possession_away=65, shoton=14, corner=10)
        omega = compute_dominance_weight(row, cfg, score_home=0.0)
        assert omega > 1.0

    def test_omega_never_below_floor(self):
        cfg = _dom_config(dominance_kappa=10.0)  # very aggressive
        row = _make_row(possession_home=10, possession_away=90, shoton=20, corner=12)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega >= 0.1

    def test_only_possession_available(self):
        cfg = _dom_config()
        row = _make_row(possession_home=60, possession_away=40)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        # D = w1 * (60/100 - 0.5) = 0.5 * 0.1 = 0.05, omega = 1 + 0.3 * 1 * 0.05 = 1.015
        assert omega > 1.0
        assert omega < 1.1  # small effect with only one component

    def test_symmetric_home_away(self):
        """50-50 stats => D=0 => omega=1 regardless of score."""
        cfg = _dom_config()
        row = _make_row(possession_home=50, possession_away=50, shoton=10, corner=8)
        omega = compute_dominance_weight(row, cfg, score_home=1.0)
        assert omega == pytest.approx(1.0)
