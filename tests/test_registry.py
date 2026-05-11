import pandas as pd
import pytest
from glicko.core.registry import EntityRegistry
from glicko.config import GlickoConfig
from glicko.extensions.fifa import PlayerAttributesLookup
from glicko.extensions.age import PlayerLookup

def test_registry_basic_initialization():
    config = GlickoConfig()
    registry = EntityRegistry(config)
    
    key = ("team", 1)
    state = registry.get_or_create(key, pd.Timestamp("2020-01-01"))
    
    assert state.R == 1500.0
    assert state.RD == 350.0
    assert state.sigma == 0.06
    assert registry.get(key) is state

def test_registry_fifa_priors(tmp_path):
    csv_file = tmp_path / "fifa.csv"
    csv_file.write_text("player_api_id,date,overall_rating\n1,2020-01-01,80\n")
    fifa_lookup = PlayerAttributesLookup(str(csv_file))
    
    config = GlickoConfig(fifa_prior_enabled=True, fifa_gamma=2.0, fifa_R_base=1500.0, fifa_F_center=67.0)
    registry = EntityRegistry(config, fifa_lookup=fifa_lookup)
    
    key = ("player", 1)
    state = registry.get_or_create(key, pd.Timestamp("2020-01-01"))
    
    # R = 1500 + 2 * (80 - 67) = 1500 + 26 = 1526
    assert state.R == 1526.0
    assert state.RD == 300.0 # Default fifa_initial_RD

def test_registry_age_volatility(tmp_path):
    csv_file = tmp_path / "player.csv"
    csv_file.write_text("player_api_id,birthday\n1,2000-01-01\n")
    age_lookup = PlayerLookup(str(csv_file))
    
    config = GlickoConfig(age_volatility_enabled=True, initial_sigma=0.06, sigma_age_adj=0.02, age_pivot=24.0)
    registry = EntityRegistry(config, age_lookup=age_lookup)
    
    # At 2020-01-01, player is 20 years old
    key = ("player", 1)
    state = registry.get_or_create(key, pd.Timestamp("2020-01-01"))
    
    # sigma = 0.06 + 0.02 * max(0, 24 - 20) / 24 = 0.06 + 0.02 * (4 / 24) = 0.0633333
    assert state.sigma == pytest.approx(0.0633333, abs=1e-4)
    
    # Reset registry for a fresh initialization at a different age
    registry2 = EntityRegistry(config, age_lookup=age_lookup)
    # At 2028-01-01, player is 28 years old
    state2 = registry2.get_or_create(key, pd.Timestamp("2028-01-01"))
    # sigma = 0.06 + 0.02 * max(0, 24 - 28) / 24 = 0.06 + 0 = 0.06
    assert state2.sigma == pytest.approx(0.06, abs=1e-4)

def test_registry_snapshot():
    config = GlickoConfig()
    registry = EntityRegistry(config)
    key = ("team", 1)
    registry.get_or_create(key, pd.Timestamp("2020-01-01"))
    
    shot = registry.snapshot()
    assert key in shot
    assert shot[key] is not registry.get(key) # Should be a copy
    assert shot[key].R == registry.get(key).R

def test_registry_team_fifa_prior(tmp_path):
    csv_file = tmp_path / "fifa.csv"
    # Player 1 = 80, Player 2 = 70. Average = 75.
    csv_file.write_text("player_api_id,date,overall_rating\n1,2020-01-01,80\n2,2020-01-01,70\n")
    fifa_lookup = PlayerAttributesLookup(str(csv_file))
    
    config = GlickoConfig(fifa_prior_enabled=True, fifa_gamma=15.0, fifa_R_base=1500.0, fifa_F_center=70.0, fifa_initial_RD=250.0)
    registry = EntityRegistry(config, fifa_lookup=fifa_lookup)
    
    key = ("team", 1)
    state = registry.get_or_create(key, pd.Timestamp("2020-01-01"), lineup_ids=[1, 2, 3]) # Player 3 is missing, should be ignored
    
    # Average of valid ratings: (80 + 70) / 2 = 75
    # R = 1500 + 15 * (75 - 70) = 1500 + 75 = 1575
    assert state.R == 1575.0
    assert state.RD == 250.0
    
    # Test fallback if no valid ratings
    key2 = ("team", 2)
    state2 = registry.get_or_create(key2, pd.Timestamp("2020-01-01"), lineup_ids=[3, 4])
    assert state2.R == 1500.0 # Default R
    assert state2.RD == 350.0 # Default initial_RD
