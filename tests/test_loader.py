import pytest
import pandas as pd
import os
from glicko.data.loader import load_matches_csv, derive_S_discrete, extract_lineup_ids
from glicko.core.periodization import compute_period_key, assign_period_index

# Absolute path to the data file
DATA_PATH = "/home/trnmah/programming/thesis/demo/Glicko/dataset/Premier_League_Match.csv"

def test_load_matches_csv():
    assert os.path.exists(DATA_PATH), f"Data file not found at {DATA_PATH}"
    df = load_matches_csv(DATA_PATH)
    
    # 4.4 Loader verification tests
    # - match_id unique
    assert df["match_id"].is_unique, "match_id must be unique"
    
    # - all dates parse
    assert not df["date"].isna().any(), "All dates must parse"
    
    # - no negative goals
    assert (df["home_goals"] >= 0).all(), "home_goals cannot be negative"
    assert (df["away_goals"] >= 0).all(), "away_goals cannot be negative"
    
    # Check derived scores
    assert ((df["S_home"] + df["S_away"]) == 1.0).all(), "S_home + S_away must be 1.0"
    assert df["S_home"].isin([0, 0.5, 1]).all(), "S_home must be 0, 0.5, or 1"

def test_derive_S_discrete():
    assert derive_S_discrete(2, 1) == 1.0
    assert derive_S_discrete(1, 1) == 0.5
    assert derive_S_discrete(0, 3) == 0.0

def test_extract_lineup_ids():
    row = pd.Series({
        "home_player_1": 101.0,
        "home_player_2": 102.0,
        "home_player_3": 101.0, # Duplicate
        "home_player_4": None,   # NaN
        "away_player_1": 201
    })
    ids = extract_lineup_ids(row, "home")
    assert ids == [101, 102]

def test_periodization_per_match():
    df = load_matches_csv(DATA_PATH).iloc[:10].copy()
    df["period_key"] = compute_period_key(df, "per_match")
    df = assign_period_index(df)
    
    # Each match should be its own period
    assert df["period_index"].nunique() == len(df)
    
    # sorted order is correct and stable
    # (period_index, date, match_id)
    sorted_df = df.sort_values(["period_index", "date", "match_id"], kind="mergesort")
    pd.testing.assert_frame_equal(df, sorted_df)

def test_periodization_per_stage():
    df = load_matches_csv(DATA_PATH).iloc[:100].copy()
    df["period_key"] = compute_period_key(df, "per_stage")
    df = assign_period_index(df)
    
    # Multiple matches per stage (usually 10 in PL)
    assert df["period_index"].nunique() < len(df)
    
    # Check sorting
    sorted_df = df.sort_values(["period_index", "date", "match_id"], kind="mergesort")
    pd.testing.assert_frame_equal(df, sorted_df)

def test_periodization_weekly():
    df = load_matches_csv(DATA_PATH).iloc[:100].copy()
    df["period_key"] = compute_period_key(df, "weekly")
    df = assign_period_index(df)
    
    # Check sorting
    sorted_df = df.sort_values(["period_index", "date", "match_id"], kind="mergesort")
    pd.testing.assert_frame_equal(df, sorted_df)
