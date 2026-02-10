import pandas as pd
import pytest
from glicko.extensions.fifa import PlayerAttributesLookup
from glicko.extensions.age import PlayerLookup, calculate_age

def test_fifa_lookup(tmp_path):
    csv_file = tmp_path / "player_attributes.csv"
    csv_file.write_text(
        "player_api_id,date,overall_rating\n"
        "1,2020-01-01,70\n"
        "1,2021-01-01,75\n"
        "2,2020-06-01,80\n"
    )
    
    lookup = PlayerAttributesLookup(str(csv_file))
    
    # Test lookup before any ratings
    assert lookup.get_overall_rating(1, pd.Timestamp("2019-12-31")) is None
    
    # Test lookup on the date
    assert lookup.get_overall_rating(1, pd.Timestamp("2020-01-01")) == 70
    
    # Test lookup between dates
    assert lookup.get_overall_rating(1, pd.Timestamp("2020-06-01")) == 70
    
    # Test lookup after multiple dates
    assert lookup.get_overall_rating(1, pd.Timestamp("2021-01-01")) == 75
    assert lookup.get_overall_rating(1, pd.Timestamp("2022-01-01")) == 75
    
    # Test player not in CSV
    assert lookup.get_overall_rating(99, pd.Timestamp("2021-01-01")) is None

def test_player_lookup(tmp_path):
    csv_file = tmp_path / "player.csv"
    csv_file.write_text(
        "player_api_id,birthday\n"
        "1,1990-01-01\n"
        "2,1995-06-15\n"
    )
    
    lookup = PlayerLookup(str(csv_file))
    
    assert lookup.get_birthday(1) == pd.Timestamp("1990-01-01")
    assert lookup.get_birthday(2) == pd.Timestamp("1995-06-15")
    assert lookup.get_birthday(99) is None

def test_calculate_age():
    birthday = pd.Timestamp("1990-01-01")
    ref_date = pd.Timestamp("2017-01-01")
    
    age = calculate_age(birthday, ref_date)
    # 27 years exactly (27 * 365 + approx leap days)
    assert 26.9 < age < 27.1
    
    # Check null handling
    assert calculate_age(None, ref_date) is None
