import pandas as pd
from typing import Literal

def load_matches_csv(path: str) -> pd.DataFrame:
    """Load and normalize match data from CSV."""
    df = pd.read_csv(path)
    
    # Core normalization
    df = df.rename(columns={
        "match_api_id": "match_id",
        "home_team_api_id": "home_team_id",
        "away_team_api_id": "away_team_id",
        "home_team_goal": "home_goals",
        "away_team_goal": "away_goals"
    })
    
    # Type casting and parsing
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df["match_id"] = df["match_id"].astype(int)
    df["season"] = df["season"].astype(str)
    df["stage"] = df["stage"].astype(int)
    df["home_team_id"] = df["home_team_id"].astype(int)
    df["away_team_id"] = df["away_team_id"].astype(int)
    df["home_goals"] = df["home_goals"].astype(int)
    df["away_goals"] = df["away_goals"].astype(int)
    
    # Derived outcomes
    # Vectorized calculation for performance
    df["S_home"] = 0.5 # Default to draw
    df.loc[df["home_goals"] > df["away_goals"], "S_home"] = 1.0
    df.loc[df["home_goals"] < df["away_goals"], "S_home"] = 0.0
    df["S_away"] = 1.0 - df["S_home"]
    
    # Keep only canonical columns (optional but cleaner)
    # canonical_cols = [
    #     "match_id", "date", "season", "stage", 
    #     "home_team_id", "away_team_id", "home_goals", "away_goals", "S_home", "S_away"
    # ]
    # We should probably keep player columns too if they exist.
    
    return df

def derive_S_discrete(home_goals: int, away_goals: int) -> float:
    """Standard football score mapping: Win=1, Draw=0.5, Loss=0."""
    if home_goals > away_goals:
        return 1.0
    if home_goals == away_goals:
        return 0.5
    return 0.0

def extract_lineup_ids(row: pd.Series, side: Literal["home", "away"]) -> list[int]:
    """Extract and deduplicate player IDs from a match row."""
    prefix = f"{side}_player_"
    player_ids = []
    for i in range(1, 12):
        col = f"{prefix}{i}"
        if col in row:
            val = row[col]
            if pd.notna(val):
                # The dataset may store IDs as floats like 30726.0.
                try:
                    v = float(val)
                except Exception:
                    continue
                if not pd.notna(v):
                    continue
                as_int = int(v)
                # Guard against malformed non-integer floats.
                if abs(v - as_int) > 1e-6:
                    continue
                player_ids.append(as_int)
    return sorted(list(set(player_ids)))
