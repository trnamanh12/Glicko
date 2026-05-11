import numpy as np
import pytest

from glicko.config import GlickoConfig
from glicko.extensions.stacking import (
    build_stacking_feature_map,
    build_stacking_history_arrays,
    fit_stacking_model,
    predict_stacked_home_E,
    stacking_feature_names,
)


def _feature_maps() -> list[dict[str, float]]:
    return [
        build_stacking_feature_map(
            home_E_base_scalar=0.42,
            home_RD=120.0,
            away_RD=180.0,
            form_delta_R=-8.0,
            unbeaten_delta_R=4.0,

            team_home_advantage_R=25.0,
            market_home_E=0.47,
        ),
        build_stacking_feature_map(
            home_E_base_scalar=0.55,
            home_RD=150.0,
            away_RD=130.0,
            form_delta_R=3.0,
            unbeaten_delta_R=1.0,

            team_home_advantage_R=15.0,
            market_home_E=0.61,
        ),
        build_stacking_feature_map(
            home_E_base_scalar=0.68,
            home_RD=90.0,
            away_RD=110.0,
            form_delta_R=6.0,
            unbeaten_delta_R=2.0,

            team_home_advantage_R=30.0,
            market_home_E=0.72,
        ),
        build_stacking_feature_map(
            home_E_base_scalar=0.31,
            home_RD=210.0,
            away_RD=190.0,
            form_delta_R=-10.0,
            unbeaten_delta_R=-3.0,

            team_home_advantage_R=12.0,
            market_home_E=0.27,
        ),
    ]


def test_stacking_feature_names_include_enabled_blocks():
    cfg = GlickoConfig(
        rating_system="glicko2",
        form_enabled=True,
        unbeaten_enabled=True,

        team_home_advantage_enabled=True,
        market_benchmark_enabled=True,
    )
    names = stacking_feature_names(cfg)
    assert names[:5] == (
        "home_E_base_logit",
        "home_RD",
        "away_RD",
        "combined_RD",
        "rd_gap",
    )
    assert "form_delta_R" in names
    assert "unbeaten_delta_R" in names
    assert "team_home_advantage_R" in names

    assert "market_home_E" in names
    assert "market_gap" in names


def test_ridge_stacking_fit_and_predict_returns_bounded_scalar():
    cfg = GlickoConfig(
        rating_system="glicko2",
        form_enabled=True,
        unbeaten_enabled=True,

        team_home_advantage_enabled=True,
        market_benchmark_enabled=True,
    )
    feature_names = stacking_feature_names(cfg)
    maps = _feature_maps()
    X = np.asarray([[row[name] for name in feature_names] for row in maps], dtype=float)
    y = np.asarray([0.0, 0.5, 1.0, 1.0], dtype=float)

    params = fit_stacking_model(
        X,
        y,
        feature_names=feature_names,
        model="ridge",
        l2=1e-2,
        l1_ratio=0.5,
        max_iter=200,
        fitted_period=3,
    )

    assert params.n_fit == 4
    assert params.model == "ridge"
    assert tuple(params.feature_names) == tuple(feature_names)

    pred = predict_stacked_home_E(maps[0], params)
    assert 0.0 < pred < 1.0


def test_stacking_history_arrays_respect_period_frozen_window():
    cfg = GlickoConfig(
        rating_system="glicko2",
        form_enabled=True,
        unbeaten_enabled=True,

        team_home_advantage_enabled=True,
        market_benchmark_enabled=True,
    )
    feature_names = stacking_feature_names(cfg)
    maps = _feature_maps()
    history = [
        (0, maps[0], 0.0),
        (1, maps[1], 0.5),
        (2, maps[2], 1.0),
    ]

    arrays = build_stacking_history_arrays(
        history,
        current_period=2,
        feature_names=feature_names,
        refit_mode="expanding",
        window_periods=None,
        min_matches=2,
    )
    assert arrays is not None
    X, y, n_fit = arrays
    assert X.shape == (2, len(feature_names))
    assert y.tolist() == pytest.approx([0.0, 0.5])
    assert n_fit == 2

    rolling = build_stacking_history_arrays(
        history,
        current_period=2,
        feature_names=feature_names,
        refit_mode="rolling",
        window_periods=1,
        min_matches=2,
    )
    assert rolling is None


def test_gbdt_stacking_path_is_optional_and_bounded():
    cfg = GlickoConfig(
        rating_system="glicko2",
        form_enabled=True,
        unbeaten_enabled=True,

        team_home_advantage_enabled=True,
        market_benchmark_enabled=True,
    )
    feature_names = stacking_feature_names(cfg)
    maps = _feature_maps()
    X = np.asarray([[row[name] for name in feature_names] for row in maps], dtype=float)
    y = np.asarray([0.0, 0.5, 1.0, 1.0], dtype=float)

    try:
        import sklearn  # noqa: F401
    except Exception:
        with pytest.raises(ImportError, match="optional 'ml' extra"):
            fit_stacking_model(
                X,
                y,
                feature_names=feature_names,
                model="gbdt",
                l2=1e-2,
                l1_ratio=0.5,
                max_iter=50,
                fitted_period=3,
            )
    else:
        params = fit_stacking_model(
            X,
            y,
            feature_names=feature_names,
            model="gbdt",
            l2=1e-2,
            l1_ratio=0.5,
            max_iter=50,
            fitted_period=3,
        )
        pred = predict_stacked_home_E(maps[0], params)
        assert 0.0 < pred < 1.0


def test_stacking_feature_names_include_lineup_when_enabled():
    cfg = GlickoConfig(rating_system="glicko2", stacking_lineup_enabled=True)
    names = stacking_feature_names(cfg)
    assert "lineup_rating_gap" in names
    assert "star_power_gap" in names


def test_stacking_feature_names_include_tactical_gaps_when_enabled():
    from glicko.extensions.tactical import TACTICAL_COLS
    cfg = GlickoConfig(rating_system="glicko2", stacking_tactical_gap_enabled=True)
    names = stacking_feature_names(cfg)
    for col in TACTICAL_COLS:
        assert f"{col}_gap" in names


def test_stacking_feature_names_include_midfield_density_when_enabled():
    cfg = GlickoConfig(rating_system="glicko2", stacking_formation_enabled=True)
    names = stacking_feature_names(cfg)
    assert "midfield_density_gap" in names


def test_stacking_feature_names_include_rolling_dominance_when_enabled():
    cfg = GlickoConfig(rating_system="glicko2", stacking_rolling_dominance_enabled=True)
    names = stacking_feature_names(cfg)
    assert "rolling_possession_gap" in names
    assert "rolling_sot_gap" in names


def test_stacking_fit_and_predict_with_all_new_features():
    from glicko.extensions.tactical import TACTICAL_COLS
    cfg = GlickoConfig(
        rating_system="glicko2",
        stacking_enabled=True,
        stacking_lineup_enabled=True,
        stacking_tactical_gap_enabled=True,
        stacking_formation_enabled=True,
        stacking_rolling_dominance_enabled=True,
    )
    feature_names = stacking_feature_names(cfg)
    feature_map = build_stacking_feature_map(
        home_E_base_scalar=0.5,
        home_RD=150.0,
        away_RD=150.0,
        extra_features={name: 0.0 for name in feature_names},
    )
    import numpy as np
    X = np.asarray([[feature_map.get(n, 0.0) for n in feature_names]], dtype=float)
    X = np.repeat(X, 5, axis=0)
    y = np.asarray([1.0, 0.5, 0.0, 1.0, 0.5], dtype=float)
    params = fit_stacking_model(
        X, y,
        feature_names=feature_names,
        model="ridge",
        l2=1e-2,
        l1_ratio=0.0,
        max_iter=100,
        fitted_period=1,
    )
    assert set(params.feature_names) == set(feature_names)
    pred = predict_stacked_home_E(feature_map, params)
    assert 0.0 < pred < 1.0
