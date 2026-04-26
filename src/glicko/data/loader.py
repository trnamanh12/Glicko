import pandas as pd
from typing import Literal


MATCH_COLUMN_RENAMES = {
    "match_api_id": "match_id",
    "home_team_api_id": "home_team_id",
    "away_team_api_id": "away_team_id",
    "home_team_goal": "home_goals",
    "away_team_goal": "away_goals",
}


def _normalize_matches_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Rename and cast the raw CSV into the internal match schema."""
    matches = df.rename(columns=MATCH_COLUMN_RENAMES).copy()

    matches["date"] = pd.to_datetime(matches["date"]).dt.tz_localize(None)
    matches["match_id"] = matches["match_id"].astype(int)
    matches["season"] = matches["season"].astype(str)
    matches["stage"] = matches["stage"].astype(int)
    matches["home_team_id"] = matches["home_team_id"].astype(int)
    matches["away_team_id"] = matches["away_team_id"].astype(int)
    matches["home_goals"] = matches["home_goals"].astype(int)
    matches["away_goals"] = matches["away_goals"].astype(int)
    return matches


def _add_match_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Derive the discrete home/away scores used by the rating updates."""
    df["S_home"] = 0.5
    df.loc[df["home_goals"] > df["away_goals"], "S_home"] = 1.0
    df.loc[df["home_goals"] < df["away_goals"], "S_home"] = 0.0
    df["S_away"] = 1.0 - df["S_home"]
    return df


def load_matches_csv(path: str) -> pd.DataFrame:
    """Load raw match CSV data and return the normalized match dataframe."""
    raw_matches = pd.read_csv(path)
    matches = _normalize_matches_frame(raw_matches)
    return _add_match_outcomes(matches)

def derive_S_discrete(home_goals: int, away_goals: int) -> float:
    """Standard football score mapping: Win=1, Draw=0.5, Loss=0."""
    if home_goals > away_goals:
        return 1.0
    if home_goals == away_goals:
        return 0.5
    return 0.0

def _coerce_lineup_player_id(value: object) -> int | None:
    """Convert a lineup cell into an integer player ID, skipping malformed values."""
    if pd.isna(value):
        return None
    try:
        player_id = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(player_id):
        return None

    as_int = int(player_id)
    if abs(player_id - as_int) > 1e-6:
        return None
    return as_int


def extract_lineup_ids(row: pd.Series, side: Literal["home", "away"]) -> list[int]:
    """Extract, clean, and deduplicate player IDs from one lineup."""
    prefix = f"{side}_player_"
    player_ids: list[int] = []
    for slot in range(1, 12):
        col = f"{prefix}{slot}"
        if col not in row.index:
            continue

        player_id = _coerce_lineup_player_id(row[col])
        if player_id is not None:
            player_ids.append(player_id)
    return sorted(list(set(player_ids)))
