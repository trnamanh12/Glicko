import pytest
import pandas as pd
from glicko.extensions.fifa import PlayerAttributesLookup, compute_lineup_quality_gaps

def test_fifa_lookup(tmp_path):
    csv_file = tmp_path / "player_attributes.csv"
    csv_file.write_text(
        "player_api_id,date,overall_rating\n"
        "1,2020-01-01,70\n"
        "1,2021-01-01,75\n"
        "2,2020-06-01,80\n"
    )
    
    lookup = PlayerAttributesLookup(str(csv_file))
    
    # Before first date
    assert lookup.get_overall_rating(1, pd.Timestamp("2019-12-31")) is None
    # On exact date
    assert lookup.get_overall_rating(1, pd.Timestamp("2020-01-01")) == 70
    # Between dates
    assert lookup.get_overall_rating(1, pd.Timestamp("2020-06-01")) == 70
    # After dates
    assert lookup.get_overall_rating(1, pd.Timestamp("2021-01-01")) == 75
    assert lookup.get_overall_rating(1, pd.Timestamp("2022-01-01")) == 75
    
    # Unknown player
    assert lookup.get_overall_rating(99, pd.Timestamp("2021-01-01")) is None

def test_compute_lineup_quality_gaps(tmp_path):
    csv_file = tmp_path / "player_attributes.csv"
    csv_file.write_text(
        "player_api_id,date,overall_rating\n"
        "1,2020-01-01,80\n"
        "2,2020-01-01,70\n"
        "3,2020-01-01,60\n"
    )
    lookup = PlayerAttributesLookup(str(csv_file))
    
    row = pd.Series({
        "home_player_1": 1,
        "home_player_2": 2,
        "away_player_1": 3
    })
    
    mean_gap, top3_gap = compute_lineup_quality_gaps(row, pd.Timestamp("2020-06-01"), lookup)
    
    # Home: 80, 70 -> mean 75, top3 75
    # Away: 60 -> mean 60, top3 60
    assert mean_gap == 15.0
    assert top3_gap == 15.0
    
    # Test with no lookup
    assert compute_lineup_quality_gaps(row, pd.Timestamp("2020-06-01"), None) == (0.0, 0.0)
