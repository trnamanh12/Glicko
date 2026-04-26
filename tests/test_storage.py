import pandas as pd
import pytest

from glicko.config import GlickoConfig
from glicko.core.registry import EntityRegistry
from glicko.io.storage import write_current_ratings, write_predictions, write_ratings_history


def test_write_current_ratings_creates_expected_columns(tmp_path):
    cfg = GlickoConfig(rating_system="glicko2")
    reg = EntityRegistry(cfg)
    reg.get_or_create(("team", 1), pd.Timestamp("2020-01-01"))
    reg.get_or_create(("team", 2), pd.Timestamp("2020-01-01"))

    out_path = tmp_path / "current_ratings.csv"
    write_current_ratings(reg, str(out_path))

    df = pd.read_csv(out_path)
    assert list(df.columns) == [
        "entity_type",
        "entity_id",
        "R",
        "RD",
        "sigma",
        "last_active_period",
        "last_active_date",
    ]
    assert set(df["entity_type"].unique()) == {"team"}


def test_write_predictions_requires_schema_and_writes(tmp_path):
    pred = pd.DataFrame(
        {
            "match_id": [1, 2],
            "date": ["2020-01-01", "2020-01-02"],
            "season": ["2019/2020", "2019/2020"],
            "stage": [1, 1],
            "home_team_id": [10, 20],
            "away_team_id": [11, 21],
            "home_E": [0.51, 0.49],
            "home_E_base_scalar": [0.52, 0.50],
            "home_E_scalar": [0.50, 0.48],
            "stacking_n_fit": [float("nan"), 2.0],
            "S_home": [1.0, 0.0],
            "period_index": [0, 1],
        }
    )

    out_path = tmp_path / "predictions.csv"
    write_predictions(pred, str(out_path))

    df = pd.read_csv(out_path)
    # Required columns should appear first.
    assert list(df.columns)[:7] == [
        "match_id",
        "date",
        "season",
        "stage",
        "home_team_id",
        "away_team_id",
        "home_E",
    ]
    assert set(["home_E_base_scalar", "home_E_scalar", "stacking_n_fit"]).issubset(df.columns)
    assert df.columns.get_loc("home_E_base_scalar") < df.columns.get_loc("home_E_scalar")


def test_write_ratings_history_parquet_roundtrip(tmp_path):
    pytest.importorskip("pyarrow")

    rows = [
        {
            "period_index": 0,
            "date_end": "2020-01-01",
            "entity_type": "team",
            "entity_id": 1,
            "R": 1500.0,
            "RD": 350.0,
            "sigma": 0.06,
        },
        {
            "period_index": 1,
            "date_end": "2020-01-08",
            "entity_type": "team",
            "entity_id": 1,
            "R": 1510.0,
            "RD": 340.0,
            "sigma": 0.06,
        },
    ]

    out_path = tmp_path / "ratings_history.parquet"
    write_ratings_history(rows, str(out_path))

    df = pd.read_parquet(out_path)
    assert set(["period_index", "date_end", "entity_type", "entity_id", "R", "RD", "sigma"]).issubset(df.columns)
    assert len(df) == 2
