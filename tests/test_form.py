import pytest
import math
from glicko.extensions.form import standardized_residual, FormTracker

def test_standardized_residual():
    # S=1, E=0.5 -> r = 0.5 / sqrt(0.25) = 1.0
    assert standardized_residual(1.0, 0.5) == 1.0
    
    # S=0, E=0.5 -> r = -0.5 / 0.5 = -1.0
    assert standardized_residual(0.0, 0.5) == -1.0
    
    # Bounds checking: E=0.0 or E=1.0 -> uses eps
    assert standardized_residual(1.0, 0.0, eps=1e-6) > 0.0
    assert standardized_residual(0.0, 1.0, eps=1e-6) < 0.0

    # Clipping
    r_unclipped = standardized_residual(1.0, 0.01, clip=None)
    r_clipped = standardized_residual(1.0, 0.01, clip=2.0)
    assert r_unclipped > r_clipped
    assert r_clipped == 2.0

def test_form_tracker_init():
    tracker = FormTracker(rho=0.8)
    assert tracker.get(("team", 1)) == 0.0
    
    tracker.set(("team", 1), 1.5)
    assert tracker.get(("team", 1)) == 1.5
    
    tracker.reset_all()
    assert tracker.get(("team", 1)) == 0.0

def test_form_tracker_update():
    tracker = FormTracker(rho=0.8, residual_clip=5.0)
    home_key = ("team", 1)
    away_key = ("team", 2)
    
    # Update with standardized residual = 1.0
    tracker.update_from_home_residual(home_key, away_key, 1.0)
    
    # fh1 = 0.8 * 0.0 + 0.2 * 1.0 = 0.2
    assert pytest.approx(tracker.get(home_key)) == 0.2
    # fa1 = 0.8 * 0.0 - 0.2 * 1.0 = -0.2
    assert pytest.approx(tracker.get(away_key)) == -0.2
    
    # Snapshot should copy state
    shot = tracker.snapshot()
    assert pytest.approx(shot.get(home_key)) == 0.2
    
    # Update again
    tracker.update_from_home_residual(home_key, away_key, -1.0)
    # fh2 = 0.8 * 0.2 + 0.2 * (-1.0) = 0.16 - 0.20 = -0.04
    assert pytest.approx(tracker.get(home_key)) == -0.04
    
    # Snapshot should remain unchanged
    assert pytest.approx(shot.get(home_key)) == 0.2
