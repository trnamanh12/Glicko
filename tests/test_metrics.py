import numpy as np
import pandas as pd
import pytest

from glicko.eval.metrics import (
    brier_score_expected,
    calibration_table,
    multiclass_log_loss_1x2,
    multiclass_log_loss_1x2_losses,
    outcome_calibration_table,
    ranked_probability_score,
    ranked_probability_score_losses_1x2,
    accuracy_1x2,
)


def test_brier_score_expected_simple_values():
    S = np.array([1.0, 0.0, 0.5])
    E = np.array([0.75, 0.25, 0.5])
    # (1-0.75)^2=0.0625, (0-0.25)^2=0.0625, (0.5-0.5)^2=0
    assert brier_score_expected(S, E) == pytest.approx((0.0625 + 0.0625 + 0.0) / 3.0)


def test_brier_score_expected_rejects_invalid_observed_scores():
    with pytest.raises(ValueError, match="S_home"):
        brier_score_expected(np.array([0.25]), np.array([0.5]))


def test_brier_score_expected_rejects_out_of_range_expected_scores():
    with pytest.raises(ValueError, match=r"within \[0, 1\]"):
        brier_score_expected(np.array([1.0]), np.array([1.2]))


def test_calibration_table_basic_shape_and_columns():
    df = pd.DataFrame(
        {
            "home_E": [0.1, 0.2, 0.8, 0.9],
            "S_home": [0.0, 0.0, 1.0, 1.0],
        }
    )
    tab = calibration_table(df, bins=2)
    assert set(["bin", "n", "mean_E", "mean_S", "brier"]).issubset(tab.columns)
    assert tab["n"].sum() == len(df)


def test_multiclass_log_loss_and_rps_are_zero_for_perfect_predictions():
    S_home = np.array([0.0, 0.5, 1.0])
    p_home = np.array([0.0, 0.0, 1.0])
    p_draw = np.array([0.0, 1.0, 0.0])
    p_away = np.array([1.0, 0.0, 0.0])
    assert multiclass_log_loss_1x2(S_home, p_home, p_draw, p_away) == pytest.approx(0.0, abs=1e-9)
    assert ranked_probability_score(S_home, p_home, p_draw, p_away) == pytest.approx(0.0, abs=1e-9)
    assert accuracy_1x2(S_home, p_home, p_draw, p_away) == pytest.approx(1.0)


def test_multiclass_metrics_normalize_finite_rows_consistently():
    S_home = np.array([1.0])
    p_home = np.array([0.8])
    p_draw = np.array([0.4])
    p_away = np.array([0.4])

    assert multiclass_log_loss_1x2(S_home, p_home, p_draw, p_away) == pytest.approx(-np.log(0.5))
    assert ranked_probability_score(S_home, p_home, p_draw, p_away) == pytest.approx(0.15625)


@pytest.mark.parametrize(
    ("p_home", "p_draw", "p_away"),
    [
        (np.array([np.nan]), np.array([0.5]), np.array([0.5])),
        (np.array([0.0]), np.array([0.0]), np.array([0.0])),
    ],
)
def test_multiclass_metrics_raise_on_invalid_probability_rows(p_home, p_draw, p_away):
    S_home = np.array([1.0])
    with pytest.raises(ValueError):
        multiclass_log_loss_1x2(S_home, p_home, p_draw, p_away)
    with pytest.raises(ValueError):
        ranked_probability_score(S_home, p_home, p_draw, p_away)
    with pytest.raises(ValueError):
        accuracy_1x2(S_home, p_home, p_draw, p_away)


def test_outcome_calibration_table_reports_observed_rate():
    df = pd.DataFrame(
        {
            "draw_prob": [0.2, 0.3, 0.8, 0.9],
            "S_home": [0.0, 0.5, 0.5, 0.5],
        }
    )
    tab = outcome_calibration_table(df, prob_col="draw_prob", outcome="draw", bins=2)
    assert set(["bin", "n", "mean_p", "observed_rate", "brier"]).issubset(tab.columns)
    assert tab["n"].sum() == len(df)


def test_calibration_helpers_return_schema_correct_empty_outputs_on_masked_subsets():
    expected_df = pd.DataFrame({"home_E": [np.nan], "S_home": [1.0]})
    outcome_df = pd.DataFrame({"draw_prob": [np.nan], "S_home": [0.5]})

    expected_tab = calibration_table(expected_df)
    outcome_tab = outcome_calibration_table(outcome_df, prob_col="draw_prob", outcome="draw")

    assert list(expected_tab.columns) == ["bin", "n", "mean_E", "mean_S", "brier"]
    assert expected_tab.empty
    assert list(outcome_tab.columns) == ["bin", "n", "mean_p", "observed_rate", "brier"]
    assert outcome_tab.empty


# ---------------------------------------------------------------------------
# Row-wise loss functions (previously untested as standalone)
# ---------------------------------------------------------------------------


def test_multiclass_log_loss_1x2_losses_returns_per_row_values():
    """Row-wise losses should produce one value per match."""
    S_home = np.array([0.0, 0.5, 1.0])
    p_home = np.array([0.1, 0.1, 0.8])
    p_draw = np.array([0.1, 0.8, 0.1])
    p_away = np.array([0.8, 0.1, 0.1])
    losses = multiclass_log_loss_1x2_losses(S_home, p_home, p_draw, p_away)
    assert losses.shape == (3,)
    # All predictions are correct → aggregate == average
    assert multiclass_log_loss_1x2(S_home, p_home, p_draw, p_away) == pytest.approx(
        float(losses.mean())
    )


def test_ranked_probability_score_losses_1x2_returns_per_row_values():
    """Row-wise RPS should produce one value per match."""
    S_home = np.array([0.0, 0.5, 1.0])
    p_home = np.array([0.1, 0.1, 0.8])
    p_draw = np.array([0.1, 0.8, 0.1])
    p_away = np.array([0.8, 0.1, 0.1])
    losses = ranked_probability_score_losses_1x2(S_home, p_home, p_draw, p_away)
    assert losses.shape == (3,)
    assert ranked_probability_score(S_home, p_home, p_draw, p_away) == pytest.approx(
        float(losses.mean())
    )
    # All individual RPS values should be non-negative.
    assert np.all(losses >= 0.0)


def test_rowwise_losses_return_empty_arrays_on_empty_input():
    empty = np.array([], dtype=float)
    ll = multiclass_log_loss_1x2_losses(empty, empty, empty, empty)
    rps = ranked_probability_score_losses_1x2(empty, empty, empty, empty)
    assert ll.size == 0
    assert rps.size == 0


def test_brier_score_expected_returns_nan_on_empty_input():
    empty = np.array([], dtype=float)
    result = brier_score_expected(empty, empty)
    import math
    assert math.isnan(result)


def test_rowwise_losses_raise_on_shape_mismatch():
    S = np.array([1.0, 0.0])
    p3 = np.array([1.0, 0.0, 0.5])
    p2 = np.array([0.0, 1.0])
    with pytest.raises(ValueError):
        multiclass_log_loss_1x2_losses(S, p3, p2, p2)
    with pytest.raises(ValueError):
        ranked_probability_score_losses_1x2(S, p3, p2, p2)
