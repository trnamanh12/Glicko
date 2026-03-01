import pandas as pd

from glicko.config import GlickoConfig
from glicko.data.loader import extract_lineup_ids
from glicko.extensions.positions import compute_position_weights


def test_extract_lineup_ids_handles_float_ids_and_deduplicates():
    row = pd.Series(
        {
            "home_player_1": 101.0,
            "home_player_2": 102.0,
            "home_player_3": 101.0,  # duplicate
            "home_player_4": None,
            "home_player_5": 103.0000001,  # near-integer float
        }
    )
    assert extract_lineup_ids(row, "home") == [101, 102, 103]


def test_compute_position_weights_normalizes_to_one():
    cfg = GlickoConfig(
        rating_system="glicko2",
        rating_mode="player",
        period_mode="per_match",
        position_weights_enabled=True,
        position_alpha_gk=2.0,
        position_alpha_def=1.0,
        position_alpha_mid=1.0,
        position_alpha_fwd=1.0,
    )

    row = pd.Series(
        {
            "home_player_1": 1,
            "home_player_Y1": 1,  # GK
            "home_player_2": 2,
            "home_player_Y2": 4,  # DEF
            "home_player_3": 3,
            "home_player_Y3": 6,  # MID
            "home_player_4": 4,
            "home_player_Y4": 9,  # FWD
        }
    )

    w = compute_position_weights(row, "home", cfg)
    assert set(w.keys()) == {1, 2, 3, 4}
    assert abs(sum(w.values()) - 1.0) < 1e-12
    # GK weight should be strictly largest due to alpha_gk=2
    assert w[1] > w[2] and w[1] > w[3] and w[1] > w[4]
