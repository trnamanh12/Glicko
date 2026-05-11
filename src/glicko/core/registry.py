import pandas as pd
from typing import Dict, Optional
from glicko.types import EntityKey, EntityState
from glicko.config import GlickoConfig
from glicko.extensions.fifa import PlayerAttributesLookup
from glicko.extensions.age import PlayerLookup, age_adjusted_sigma, calculate_age, age_adjusted_RD

class EntityRegistry:
    """
    Registry for managing entity states (ratings, RD, volatility).
    Handles initialization policies including V2 extensions.
    """

    def __init__(
        self,
        config: GlickoConfig,
        fifa_lookup: Optional[PlayerAttributesLookup] = None,
        age_lookup: Optional[PlayerLookup] = None,
    ):
        self.config = config
        self.fifa_lookup = fifa_lookup 
        self.age_lookup = age_lookup
        self._states: Dict[EntityKey, EntityState] = {}

    def get_or_create(self, key: EntityKey, match_date: pd.Timestamp, lineup_ids: Optional[list[int]] = None) -> EntityState:
        """
        Retrieves the current state for an entity or creates it with initial values.
        """
        if key in self._states:
            return self._states[key]

        # Initialize new entity
        state = self._initialize_entity(key, match_date, lineup_ids)
        self._states[key] = state
        return state

    def _initialize_entity(self, key: EntityKey, match_date: pd.Timestamp, lineup_ids: Optional[list[int]] = None) -> EntityState:
        entity_type, entity_id = key
        
        # Base defaults from config
        r = self.config.initial_R
        rd = self.config.initial_RD
        sigma = self.config.initial_sigma

        # Apply V2 Extensions for teams
        if entity_type == "team":
            # Extension 1: FIFA-informed priors at team level
            if self.config.fifa_prior_enabled and self.fifa_lookup and lineup_ids:
                ratings = []
                for pid in lineup_ids:
                    overall = self.fifa_lookup.get_overall_rating(pid, match_date)
                    if overall is not None:
                        ratings.append(overall)
                
                if ratings:
                    f_team_avg = sum(ratings) / len(ratings)
                    r = self.config.fifa_R_base + self.config.fifa_gamma * (f_team_avg - self.config.fifa_F_center)
                    rd = self.config.fifa_initial_RD

        # Apply V2 Extensions for players
        if entity_type == "player":
            # Extension 3: FIFA-informed priors
            if self.config.fifa_prior_enabled and self.fifa_lookup:
                overall = self.fifa_lookup.get_overall_rating(entity_id, match_date)
                if overall is not None:
                    # R_init = R_base + gamma * (FIFA - F_center)
                    r = self.config.fifa_R_base + self.config.fifa_gamma * (overall - self.config.fifa_F_center)
                    rd = self.config.fifa_initial_RD

            # Extension 7: Age-based volatility/RD
            if self.age_lookup and (self.config.age_volatility_enabled or self.config.age_rd_enabled):
                birthday = self.age_lookup.get_birthday(entity_id)
                if birthday is not None:
                    age = calculate_age(birthday, match_date)
                    if age is not None:
                        if self.config.age_volatility_enabled:
                            sigma = age_adjusted_sigma(
                                base_sigma=self.config.initial_sigma,
                                age=age,
                                sigma_age_adj=self.config.sigma_age_adj,
                                age_pivot=self.config.age_pivot,
                            )
                        
                        if self.config.age_rd_enabled:
                            rd = age_adjusted_RD(
                                base_RD=float(rd),
                                age=age,
                                rd_age_adj=self.config.rd_age_adj,
                                age_pivot=self.config.age_pivot,
                            )

        return EntityState(
            R=float(r),
            RD=float(rd),
            sigma=float(sigma),
            last_active_period=0, # Initialized before first match
            last_active_date=match_date.date(),
        )

    def get(self, key: EntityKey) -> Optional[EntityState]:
        """Returns the state for a key if it exists."""
        return self._states.get(key)

    def keys(self):
        """Returns all registered entity keys."""
        return self._states.keys()

    def snapshot(self) -> Dict[EntityKey, EntityState]:
        """Returns a copy of the current registry state."""
        return {k: v.copy() for k, v in self._states.items()}

    def apply_structural_shock(self, decay_factor: float, rd_boost: float, reset_sigma: bool) -> None:
        """
        Applies a structural shock to all team entities.
        """
        base_R = self.config.initial_R
        for key, state in self._states.items():
            if key[0] == "team":
                state.R = base_R + (state.R - base_R) * decay_factor
                state.RD = min(state.RD + rd_boost, self.config.rd_max)
                if reset_sigma:
                    state.sigma = self.config.initial_sigma
