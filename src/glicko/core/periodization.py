import pandas as pd
from glicko.config import PeriodMode

def compute_period_key(df: pd.DataFrame, mode: PeriodMode) -> pd.Series:
    """Compute a grouping key based on the period mode."""
    if mode == "per_match":
        # Each match is its own period
        return df["match_id"].astype(str)  # match_id is already unique, but convert to string for consistency
    elif mode == "per_stage":
        # (season, stage)
        return df["season"].astype(str) + "_" + df["stage"].astype(str) # Combine season and stage to create a unique period key
    elif mode == "weekly":
        # (iso_year, iso_week)
        iso = df["date"].dt.isocalendar() # Get ISO calendar components (year, week, weekday)
        return iso["year"].astype(str) + "_W" + iso["week"].astype(str) # Combine ISO year and week to create a unique period key, e.g. "2024_W23"
    else:
        raise ValueError(f"Unknown period mode: {mode}")

def assign_period_index(df: pd.DataFrame, period_key_col: str = "period_key") -> pd.DataFrame:
    """Assign chronological period_index and sort by (period_index, date, match_id)."""
    # 1) Build unique period_key table
    # Sort dates first to get correct min_date per period
    periods = df.groupby(period_key_col)["date"].min().reset_index() # Get the minimum date for each unique period_key to determine the chronological order of periods
    periods.rename(columns={"date": "min_date"}, inplace=True)
    
    # 2) Sort unique periods by (min_date, period_key)
    # Use mergesort for stability
    periods = periods.sort_values(["min_date", period_key_col], kind="mergesort")
    
    # 3) Map to period_index = 0..T-1
    periods["period_index"] = range(len(periods))
    
    # Merge back to original dataframe
    if "period_index" in df.columns:
        df = df.drop(columns=["period_index"])
        
    df = df.merge(periods[[period_key_col, "period_index"]], on=period_key_col, how="left")
    
    # Finally enforce spec sort: (period_index, date, match_id)
    df = df.sort_values(["period_index", "date", "match_id"], kind="mergesort")
    
    return df
