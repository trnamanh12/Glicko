import pandas as pd
from typing import Optional

class PlayerLookup:
    """Lookup for player personal data (birthday) from Player.csv."""

    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path)
        self.df["birthday"] = pd.to_datetime(self.df["birthday"])
        # Create a fast lookup dictionary
        self._birthday_map = self.df.set_index("player_api_id")["birthday"].to_dict()

    def get_birthday(self, player_id: int) -> Optional[pd.Timestamp]:
        """Returns the birthday of a player."""
        return self._birthday_map.get(player_id)

def calculate_age(birthday: pd.Timestamp, reference_date: pd.Timestamp) -> float:
    """Calculates age in years at a reference date."""
    if birthday is None:
        return None
    # Simple year-based calculation is often enough for Glicko priors
    return (reference_date - birthday).days / 365.25
