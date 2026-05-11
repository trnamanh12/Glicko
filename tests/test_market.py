import pytest
import math
import pandas as pd
import numpy as np
from glicko.extensions.market import odds_to_probs, consensus_market_probs, market_expected_score

def test_odds_to_probs():
    # Fair odds
    ph, pd_val, pa = odds_to_probs(3.0, 3.0, 3.0)
    assert pytest.approx(ph) == 1/3
    assert pytest.approx(pd_val) == 1/3
    assert pytest.approx(pa) == 1/3
    
    # Overround 
    # H=2.0 (50%), D=4.0 (25%), A=4.0 (25%) -> sum = 1.0
    ph, pd_val, pa = odds_to_probs(2.0, 4.0, 4.0)
    assert ph == 0.5
    assert pd_val == 0.25
    assert pa == 0.25
    
    # Invalid odds
    with pytest.raises(ValueError):
        odds_to_probs(-1.0, 2.0, 3.0)
    with pytest.raises(ValueError):
        odds_to_probs(0.0, 2.0, 3.0)

def test_consensus_market_probs():
    row = pd.Series({
        "B365H": 2.0, "B365D": 4.0, "B365A": 4.0, # 50%, 25%, 25%
        "WHH": 2.0, "WHD": 4.0, "WHA": 4.0, # 50%, 25%, 25%
    })
    
    ph, pd_val, pa = consensus_market_probs(row, ["B365", "WH"])
    assert ph == 0.5
    assert pd_val == 0.25
    assert pa == 0.25
    
    # Missing odds for some bookmakers should still work
    row_partial = pd.Series({
        "B365H": 2.0, "B365D": 4.0, "B365A": 4.0,
        "WHH": 2.0 # Missing D and A
    })
    ph, pd_val, pa = consensus_market_probs(row_partial, ["B365", "WH"])
    assert ph == 0.5
    assert pd_val == 0.25
    assert pa == 0.25
    
    # All missing
    row_missing = pd.Series({"B365H": 2.0, "B365D": 4.0})
    ph, pd_val, pa = consensus_market_probs(row_missing, ["B365"])
    assert math.isnan(ph)
    assert math.isnan(pd_val)
    assert math.isnan(pa)

def test_market_expected_score():
    # E[S] = pH + 0.5 * pD
    assert market_expected_score(0.5, 0.25) == 0.5 + 0.125
    
    # Handle NaNs
    assert math.isnan(market_expected_score(float('nan'), 0.25))
    assert math.isnan(market_expected_score(0.5, float('nan')))
