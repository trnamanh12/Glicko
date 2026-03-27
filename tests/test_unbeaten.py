import pytest

from glicko.extensions.unbeaten import UnbeatenStreakTracker


def test_unbeaten_tracker_returns_zero_for_unseen_team():
    tracker = UnbeatenStreakTracker()

    assert tracker.get(("team", 10)) == 0


def test_unbeaten_tracker_updates_win_draw_and_loss():
    tracker = UnbeatenStreakTracker()
    home = ("team", 1)
    away = ("team", 2)

    tracker.update_from_match_result(home, away, 1.0)
    assert tracker.get(home) == 1
    assert tracker.get(away) == 0

    tracker.update_from_match_result(away, home, 0.5)
    assert tracker.get(home) == 2
    assert tracker.get(away) == 1

    tracker.update_from_match_result(home, away, 0.0)
    assert tracker.get(home) == 0
    assert tracker.get(away) == 2


def test_unbeaten_tracker_rejects_non_team_keys():
    tracker = UnbeatenStreakTracker()

    with pytest.raises(ValueError, match="team keys"):
        tracker.get(("player", 10))


def test_unbeaten_tracker_snapshot_is_isolated_from_later_updates():
    tracker = UnbeatenStreakTracker()
    home = ("team", 1)
    away = ("team", 2)

    tracker.update_from_match_result(home, away, 1.0)
    frozen = tracker.snapshot()
    tracker.update_from_match_result(home, away, 1.0)

    assert frozen.get(home) == 1
    assert frozen.get(away) == 0
    assert tracker.get(home) == 2
    assert tracker.get(away) == 0


def test_unbeaten_tracker_reset_clears_state():
    tracker = UnbeatenStreakTracker()
    home = ("team", 1)
    away = ("team", 2)

    tracker.update_from_match_result(home, away, 1.0)
    tracker.reset_all()

    assert tracker.get(home) == 0
    assert tracker.get(away) == 0
