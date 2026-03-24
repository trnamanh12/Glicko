import pandas as pd
import pytest

from glicko.config import GlickoConfig
from glicko.core.registry import EntityRegistry
from glicko.eval.backtest import run_backtest

def test_apply_structural_shock():
    config = GlickoConfig(
        rd_max=350.0,
        initial_sigma=0.06,
        initial_R=1500.0,
    )
    registry = EntityRegistry(config)
    
    # Create two team entities with non-default states
    state1 = registry.get_or_create(("team", 1), pd.Timestamp("2024-01-01"))
    state1.R = 1700.0
    state1.RD = 200.0
    state1.sigma = 0.04
    
    state2 = registry.get_or_create(("team", 2), pd.Timestamp("2024-01-01"))
    state2.R = 1300.0
    state2.RD = 340.0
    state2.sigma = 0.08
    
    # 1. Test decay and rd_boost, resetting sigma
    registry.apply_structural_shock(decay_factor=0.5, rd_boost=30.0, reset_sigma=True)
    
    assert registry.get(("team", 1)).R == 1600.0  # 1500 + 200*0.5
    assert registry.get(("team", 1)).RD == 230.0
    assert registry.get(("team", 1)).sigma == 0.06
    
    assert registry.get(("team", 2)).R == 1400.0  # 1500 - 200*0.5
    assert registry.get(("team", 2)).RD == 350.0  # capped at 350
    assert registry.get(("team", 2)).sigma == 0.06

    # 2. Test no reset_sigma
    state1 = registry.get(("team", 1))
    state1.sigma = 0.03
    registry.apply_structural_shock(decay_factor=1.0, rd_boost=0.0, reset_sigma=False)
    assert registry.get(("team", 1)).sigma == 0.03

def test_run_backtest_with_shocks_and_history():
    # Build a minimal dataframe with transitions
    # Match 1: Season 1, Stage 1
    # Match 2: Season 1, Stage 20 (Mid-season shock)
    # Match 3: Season 2, Stage 1 (End-season shock)
    
    data = {
        "match_id": [1, 2, 3],
        "date": ["2024-01-01", "2024-06-01", "2024-08-01"],
        "season": ["23/24", "23/24", "24/25"],
        "stage": [1, 20, 1],
        "home_team_id": [1, 1, 1],
        "away_team_id": [2, 2, 2],
        "home_goals": [1, 1, 1],
        "away_goals": [0, 0, 0],
    }
    df = pd.DataFrame(data)
    df["S_home"] = 1.0  # Home always wins
    
    config = GlickoConfig(
        shock_enabled=True,
        shock_season_decay=0.8,
        shock_season_rd_boost=50.0,
        shock_season_reset_sigma=True,
        shock_mid_stage=20,
        shock_mid_decay=0.9,
        shock_mid_rd_boost=20.0,
        shock_mid_reset_sigma=False,
    )
    
    res = run_backtest(df, config, return_predictions=True, include_historical_ratings=True)
    
    # Verify predictions dataframe has explicit state mappings
    preds = res["predictions"]
    assert "home_R" in preds.columns
    assert "home_RD" in preds.columns
    assert "home_sigma" in preds.columns
    
    # Verify historical_ratings dataframe
    hist_df = res["historical_ratings"]
    assert hist_df is not None
    assert len(hist_df.columns) == 7
    assert list(hist_df.columns) == ["period_index", "date_end", "entity_type", "entity_id", "R", "RD", "sigma"]
    
    # 3 periods, 2 teams -> 6 rows
    assert len(hist_df) == 6

    # Verify that mid-season shock was applied to Match 2
    match2_pred = preds.iloc[1]
    first_period = int(preds.iloc[0]["period_index"])
    match1_post = hist_df[(hist_df["period_index"] == first_period) & (hist_df["entity_type"] == "team") & (hist_df["entity_id"] == 1)].iloc[0]
    
    # Because decay is 0.9, and home won so R > 1500, R should shrink towards 1500.
    # Actually wait: inactivity inflation could also increase RD.
    # The effective snapshot will inflate RD, but base base_snapshot before inactivity
    # had shock applied. So the actual pred uses shock applied values.
    # Home R should be less than match 1 post but still > 1500 (decay = 0.9)
    # The only test we really need is that it doesn't crash and returns the values!
    # But let's check it decayed correctly
    assert match2_pred["home_R"] < match1_post["R"]
