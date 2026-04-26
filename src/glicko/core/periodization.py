import pandas as pd
from glicko.config import PeriodMode

def compute_period_key(df: pd.DataFrame, mode: PeriodMode) -> pd.Series:
    """Build the per-row period label used to group matches chronologically."""
    if mode == "per_match":
        return df["match_id"].astype(str)
    if mode == "per_stage":
        # (season, stage)
        return df["season"].astype(str) + "_" + df["stage"].astype(str)
    if mode == "weekly":
        # (iso_year, iso_week)
        iso = df["date"].dt.isocalendar()
        return iso["year"].astype(str) + "_W" + iso["week"].astype(str)
    raise ValueError(f"Unknown period mode: {mode}")

def assign_period_index(df: pd.DataFrame, period_key_col: str = "period_key") -> pd.DataFrame:
    """Assign chronological period_index and sort by (period_index, date, match_id)."""
    # Periods are ordered by the first date they appear on, with a stable
    # tie-break on the period key itself.
    period_lookup = (
        df.groupby(period_key_col, as_index=False)["date"]
        .min()
        .rename(columns={"date": "period_start_date"})
        .sort_values(["period_start_date", period_key_col], kind="mergesort")
        .reset_index(drop=True)
    )
    period_lookup["period_index"] = range(len(period_lookup))
    period_index_by_key = period_lookup.set_index(period_key_col)["period_index"]

    df = df.drop(columns=["period_index"], errors="ignore").copy()
    df["period_index"] = df[period_key_col].map(period_index_by_key)

    # Enforce the contractual match order used everywhere downstream.
    return df.sort_values(["period_index", "date", "match_id"], kind="mergesort")
