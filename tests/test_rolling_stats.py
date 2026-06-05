"""Tests for extensions/rolling_stats.py (RollingDominanceTracker)."""

from __future__ import annotations

import pandas as pd
import pytest

from glicko.extensions.rolling_stats import RollingDominanceTracker


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _key(tid: int):
    return ("team", tid)


def _row(
    *,
    possession_home: float | None = None,
    possession_away: float | None = None,
    HST: float | None = None,
    AST: float | None = None,
) -> pd.Series:
    data: dict = {}
    if possession_home is not None:
        data["possession_home"] = possession_home
    if possession_away is not None:
        data["possession_away"] = possession_away
    if HST is not None:
        data["HST"] = HST
    if AST is not None:
        data["AST"] = AST
    return pd.Series(data)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRollingDominanceTrackerDefaults:
    def test_get_gaps_returns_neutral_for_unseen_teams(self):
        tracker = RollingDominanceTracker(window_size=5)
        poss_gap, sot_gap = tracker.get_gaps(_key(1), _key(2))
        # Neutral baseline: 0.5 - 0.5 = 0.0
        assert poss_gap == pytest.approx(0.0)
        assert sot_gap == pytest.approx(0.0)


class TestRollingDominanceTrackerPossession:
    def test_possession_updates_home_and_away_shares(self):
        tracker = RollingDominanceTracker(window_size=5)
        h, a = _key(1), _key(2)
        tracker.update_from_match(h, a, _row(possession_home=60.0, possession_away=40.0))

        poss_gap, _ = tracker.get_gaps(h, a)
        # home share = 60/100 = 0.6, away share = 40/100 = 0.4, gap = 0.2
        assert poss_gap == pytest.approx(0.2)

    def test_possession_gap_is_symmetric(self):
        tracker = RollingDominanceTracker(window_size=5)
        h, a = _key(1), _key(2)
        tracker.update_from_match(h, a, _row(possession_home=60.0, possession_away=40.0))

        gap_h_minus_a, _ = tracker.get_gaps(h, a)
        gap_a_minus_h, _ = tracker.get_gaps(a, h)
        assert gap_h_minus_a == pytest.approx(-gap_a_minus_h)

    def test_possession_only_home_percentage_mode(self):
        """When only possession_home is provided (as a 0-100 percentage), tracker still works."""
        tracker = RollingDominanceTracker(window_size=5)
        h, a = _key(3), _key(4)
        tracker.update_from_match(h, a, _row(possession_home=70.0))  # no possession_away

        poss_gap, _ = tracker.get_gaps(h, a)
        # home share = 70/100 = 0.7; gap = 0.7 - 0.3 = 0.4
        assert poss_gap == pytest.approx(0.4)

    def test_missing_possession_leaves_gap_neutral(self):
        """No possession columns → neutral baseline 0.5 for each team → gap 0.0."""
        tracker = RollingDominanceTracker(window_size=5)
        h, a = _key(5), _key(6)
        tracker.update_from_match(h, a, _row(HST=5.0, AST=3.0))  # only shot data

        poss_gap, _ = tracker.get_gaps(h, a)
        assert poss_gap == pytest.approx(0.0)


class TestRollingDominanceTrackerShotsOnTarget:
    def test_sot_updates_home_and_away_shares(self):
        tracker = RollingDominanceTracker(window_size=5)
        h, a = _key(1), _key(2)
        tracker.update_from_match(h, a, _row(HST=6.0, AST=4.0))

        _, sot_gap = tracker.get_gaps(h, a)
        # home share = 6/10 = 0.6, away share = 4/10 = 0.4, gap = 0.2
        assert sot_gap == pytest.approx(0.2)

    def test_missing_sot_leaves_gap_neutral(self):
        tracker = RollingDominanceTracker(window_size=5)
        h, a = _key(7), _key(8)
        tracker.update_from_match(h, a, _row(possession_home=50.0, possession_away=50.0))

        _, sot_gap = tracker.get_gaps(h, a)
        assert sot_gap == pytest.approx(0.0)


class TestRollingDominanceTrackerWindow:
    def test_window_size_limits_history(self):
        """With window_size=2, only the last 2 matches count."""
        tracker = RollingDominanceTracker(window_size=2)
        h, a = _key(1), _key(2)

        # Match 1: home dominates heavily
        tracker.update_from_match(h, a, _row(HST=9.0, AST=1.0))
        # Match 2: even split
        tracker.update_from_match(h, a, _row(HST=5.0, AST=5.0))
        # Match 3: away dominates heavily  (should evict match 1)
        tracker.update_from_match(h, a, _row(HST=2.0, AST=8.0))

        _, sot_gap = tracker.get_gaps(h, a)
        # Window = [match 2, match 3]: home shares = [0.5, 0.2] → mean = 0.35
        # away shares = [0.5, 0.8] → mean = 0.65; gap = 0.35 - 0.65 = -0.30
        assert sot_gap == pytest.approx(-0.30, abs=1e-9)

    def test_multiple_matches_average_correctly(self):
        """Gap is the mean of recent home shares minus mean of recent away shares."""
        tracker = RollingDominanceTracker(window_size=3)
        h, a = _key(1), _key(2)

        # HST shares for home: 0.6, 0.4, 0.5 → mean = 0.5
        tracker.update_from_match(h, a, _row(HST=6.0, AST=4.0))
        tracker.update_from_match(h, a, _row(HST=4.0, AST=6.0))
        tracker.update_from_match(h, a, _row(HST=5.0, AST=5.0))

        _, sot_gap = tracker.get_gaps(h, a)
        assert sot_gap == pytest.approx(0.0, abs=1e-9)


class TestRollingDominanceTrackerSnapshot:
    def test_snapshot_is_isolated_from_later_updates(self):
        tracker = RollingDominanceTracker(window_size=5)
        h, a = _key(1), _key(2)
        tracker.update_from_match(h, a, _row(HST=7.0, AST=3.0))

        snap = tracker.snapshot()
        # Update original after snapshot
        tracker.update_from_match(h, a, _row(HST=2.0, AST=8.0))

        _, sot_gap_snap = snap.get_gaps(h, a)
        _, sot_gap_live = tracker.get_gaps(h, a)

        # Snapshot should still reflect mean of [0.7]; live should reflect mean of [0.7, 0.2]
        assert sot_gap_snap == pytest.approx(0.4)  # 0.7 - 0.3 = 0.4
        # live: home_mean = (0.7+0.2)/2=0.45, away_mean = (0.3+0.8)/2=0.55; gap = -0.10
        assert sot_gap_live == pytest.approx(-0.1, abs=1e-9)

    def test_snapshot_has_correct_window_size(self):
        tracker = RollingDominanceTracker(window_size=3)
        snap = tracker.snapshot()
        assert snap.window_size == 3


class TestRollingDominanceTrackerEdgeCases:
    def test_zero_total_shots_is_ignored(self):
        """When HST+AST=0, no entry should be added (avoid division by zero)."""
        tracker = RollingDominanceTracker(window_size=5)
        h, a = _key(1), _key(2)
        tracker.update_from_match(h, a, _row(HST=0.0, AST=0.0))

        _, sot_gap = tracker.get_gaps(h, a)
        # No data added → neutral baseline
        assert sot_gap == pytest.approx(0.0)

    def test_nan_values_are_ignored(self):
        """NaN statistics should not update the tracker."""
        tracker = RollingDominanceTracker(window_size=5)
        h, a = _key(1), _key(2)
        tracker.update_from_match(h, a, _row(HST=float("nan"), AST=5.0))

        _, sot_gap = tracker.get_gaps(h, a)
        assert sot_gap == pytest.approx(0.0)

    def test_multiple_teams_are_independent(self):
        """Team (1,2) dominance should not bleed into (3,4)."""
        tracker = RollingDominanceTracker(window_size=5)
        tracker.update_from_match(_key(1), _key(2), _row(HST=9.0, AST=1.0))

        _, sot_gap_other = tracker.get_gaps(_key(3), _key(4))
        assert sot_gap_other == pytest.approx(0.0)
