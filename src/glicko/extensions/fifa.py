import pandas as pd
from typing import Optional

class PlayerAttributesLookup:
    """Lookup for FIFA overall ratings from Player_Attributes.csv."""

    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path)
        self.df["date"] = pd.to_datetime(self.df["date"])
        # Drop rows with missing overall_rating or player_api_id
        self.df = self.df.dropna(subset=["player_api_id", "overall_rating"])
        # Sort for merge_asof
        self.df = self.df.sort_values("date")

    def get_overall_rating(self, player_id: int, match_date: pd.Timestamp) -> Optional[int]:
        """
        Returns the most recent overall_rating for a player prior to or on the match_date.
        """
        # Filter for the specific player
        player_df = self.df[self.df["player_api_id"] == player_id]
        if player_df.empty:
            return None
        
        # Use asof merge-like logic manually for a single player to keep it simple and correct
        # Find the subset of ratings that are <= match_date
        past_ratings = player_df[player_df["date"] <= match_date]
        if past_ratings.empty:
            # If no ratings exist before the match, maybe take the earliest available?
            # Specification says "most recent attributes before a given match date"
            # If nothing before, we return None and use default priors.
            return None
        
        # Return the most recent one
        return int(past_ratings.iloc[-1]["overall_rating"])
