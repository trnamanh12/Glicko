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
    
    config = GlickoConfig(fifa_prior_enabled=True, fifa_gamma=2.0, fifa_F_center=1200.0)
    registry = EntityRegistry(config, fifa_lookup=fifa_lookup)
    
    key = ("player", 1)
    state = registry.get_or_create(key, pd.Timestamp("2020-01-01"))
    
    # R = 1200 + 2 * (80 - 60) = 1200 + 40 = 1240
    assert state.R == 1240.0
    assert state.RD == 150.0 # Default fifa_initial_RD

def test_registry_age_volatility(tmp_path):
    csv_file = tmp_path / "player.csv"
    csv_file.write_text("player_api_id,birthday\n1,2000-01-01\n")
    age_lookup = PlayerLookup(str(csv_file))
    
    config = GlickoConfig(age_volatility_enabled=True, initial_sigma=0.06, sigma_age_adj=0.01, age_pivot=20.0)
    registry = EntityRegistry(config, age_lookup=age_lookup)
    
    # At 2020-01-01, player is 20 years old
    key = ("player", 1)
    state = registry.get_or_create(key, pd.Timestamp("2020-01-01"))
    
    # sigma = 0.06 + 0.01 * (20 - 20) = 0.06
    assert state.sigma == pytest.approx(0.06)
    
    # Reset registry for a fresh initialization at a different age
    registry2 = EntityRegistry(config, age_lookup=age_lookup)
    state2 = registry2.get_or_create(key, pd.Timestamp("2025-01-01"))
    # sigma = 0.06 + 0.01 * (25 - 20) = 0.11
    assert state2.sigma == pytest.approx(0.11, abs=1e-4)

def test_registry_snapshot():
    config = GlickoConfig()
    registry = EntityRegistry(config)
    key = ("team", 1)
    registry.get_or_create(key, pd.Timestamp("2020-01-01"))
    
    shot = registry.snapshot()
    assert key in shot
    assert shot[key] is not registry.get(key) # Should be a copy
    assert shot[key].R == registry.get(key).R
