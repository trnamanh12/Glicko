import pytest
import pandas as pd
import math
from glicko.extensions.age import PlayerLookup, age_years, calculate_age, age_adjusted_sigma, age_adjusted_RD

def test_player_lookup(tmp_path):
    csv_file = tmp_path / "player.csv"
    csv_file.write_text(
        "player_api_id,birthday\n"
        "1,1990-01-01\n"
        "2,1995-06-15\n"
        "3,\n"
    )
    
    lookup = PlayerLookup(str(csv_file))
    assert lookup.get_birthday(1) == pd.Timestamp("1990-01-01")
    assert lookup.get_birthday(2) == pd.Timestamp("1995-06-15")
    assert lookup.get_birthday(3) is None
    assert lookup.get_birthday(99) is None

def test_age_years():
    birthday = pd.Timestamp("1990-01-01")
    ref_date = pd.Timestamp("2017-01-01")
    
    age = age_years(birthday, ref_date)
    # 27 years exactly
    assert 26.9 < age < 27.1
    
    # Null checking
    assert age_years(None, ref_date) is None
    assert calculate_age(birthday, ref_date) == age

def test_age_adjusted_sigma():
    base = 0.06
    # No adjustment if age >= pivot
    assert age_adjusted_sigma(base_sigma=base, age=25.0, sigma_age_adj=0.02, age_pivot=24.0) == base
    
    # Adjusted if age < pivot
    adj = age_adjusted_sigma(base_sigma=base, age=20.0, sigma_age_adj=0.02, age_pivot=24.0)
    # factor = (24 - 20) / 24 = 4/24 = 1/6
    assert pytest.approx(adj) == base + 0.02 * (1/6)
    
    # Null age -> base
    assert age_adjusted_sigma(base_sigma=base, age=None, sigma_age_adj=0.02, age_pivot=24.0) == base

def test_age_adjusted_RD():
    base = 350.0
    # No adjustment if age >= pivot
    assert age_adjusted_RD(base_RD=base, age=25.0, rd_age_adj=50.0, age_pivot=24.0) == base
    
    # Adjusted if age < pivot
    adj = age_adjusted_RD(base_RD=base, age=20.0, rd_age_adj=60.0, age_pivot=24.0)
    # factor = 4/24 = 1/6
    assert pytest.approx(adj) == base + 60.0 * (1/6)
    
    # Max RD clip
    adj_clip = age_adjusted_RD(base_RD=base, age=12.0, rd_age_adj=100.0, age_pivot=24.0, max_RD=380.0)
    assert adj_clip == 380.0
