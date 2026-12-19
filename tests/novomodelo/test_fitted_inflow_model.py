"""Tests for :func:`fitted_inflow_model`, the fitted inflow model read per season.

Frames are literal Polars frames wrapped in a ``FittedInflowInputs``, and the
correlation file is a literal dictionary of the documented shape, so no case
directory is read.
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import novomodelo_bridge.novomodelo.inflow_model_moments as moments_module
from novomodelo_bridge.novomodelo.inflow_model_moments import (
    FittedInflowModel,
    fitted_inflow_model,
)
from novomodelo_bridge.novomodelo.readers import (
    FittedInflowInputs,
    StageSeasons,
    correlation_file_problem,
)

_KEYS = {"hydro_id": pl.Int64, "stage_id": pl.Int64, "lag": pl.Int64}
_CORRELATION_MATRIX = [[1.0, 0.5], [0.5, 1.0]]


def _seasons(n_stages: int = 12, cycle_length: int = 12) -> StageSeasons:
    return StageSeasons(
        cycle_type="monthly",
        labels={season: str(season) for season in range(cycle_length)},
        month_start={},
        stage_season={stage: stage % cycle_length for stage in range(n_stages)},
        stage_hours={},
    )


def _frame(columns: dict[str, list]) -> pl.DataFrame:
    return pl.DataFrame(
        columns, schema_overrides={k: v for k, v in _KEYS.items() if k in columns}
    )


def _stats(
    hydros: list[int], n_stages: int, *, std_of_season: float = 20.0
) -> pl.DataFrame:
    rows = [(h, s) for h in hydros for s in range(n_stages)]
    return _frame(
        {
            "hydro_id": [h for h, _ in rows],
            "stage_id": [s for _, s in rows],
            "mean_m3s": [100.0 + 10 * h + s % 12 for h, s in rows],
            "std_m3s": [std_of_season + s % 12 + h for h, s in rows],
        }
    )


def _ar(rows: list[tuple[int, int, int, float]]) -> pl.DataFrame:
    return _frame(
        {
            "hydro_id": [r[0] for r in rows],
            "stage_id": [r[1] for r in rows],
            "lag": [r[2] for r in rows],
            "coefficient": [r[3] for r in rows],
        }
    )


def _annual(rows: list[tuple[int, int, float, float]]) -> pl.DataFrame:
    return _frame(
        {
            "hydro_id": [r[0] for r in rows],
            "stage_id": [r[1] for r in rows],
            "annual_coefficient": [r[2] for r in rows],
            "annual_mean_m3s": [50.0 for _ in rows],
            "annual_std_m3s": [r[3] for r in rows],
        }
    )


def _group(ids: list[int], matrix: list[list[float]], kind: str = "inflow") -> dict:
    return {
        "entities": [{"type": kind, "id": i} for i in ids],
        "matrix": matrix,
    }


def _correlation(
    groups: list[dict] | None = None,
    *,
    schedule: list[dict] | None = None,
    profiles: dict | None = None,
) -> dict:
    return {
        "method": "spectral",
        "profiles": profiles
        if profiles is not None
        else {"default": {"correlation_groups": groups or []}},
        "schedule": schedule or [],
    }


def _inputs(
    stats: pl.DataFrame | None,
    ar: pl.DataFrame | None = None,
    annual: pl.DataFrame | None = None,
    correlation: dict | None = None,
) -> FittedInflowInputs:
    return FittedInflowInputs(stats, ar, annual, correlation, ())


def _model(inputs: FittedInflowInputs, seasons: StageSeasons) -> FittedInflowModel:
    model = fitted_inflow_model(inputs, seasons)
    assert model is not None
    return model


def _psi_star(hydro: int, season: int) -> float:
    return 0.1 + 0.01 * season + 0.05 * hydro


def test_par1_coefficients_and_a_correlation_group_are_kept_per_season() -> None:
    hydros, n_stages = [3, 5], 24
    ar = _ar([(h, s, 1, _psi_star(h, s % 12)) for h in hydros for s in range(n_stages)])
    inputs = _inputs(
        _stats(hydros, n_stages),
        ar,
        None,
        _correlation([_group([3, 5], _CORRELATION_MATRIX)]),
    )

    model = _model(inputs, _seasons(n_stages))

    assert model.hydro_ids.tolist() == hydros
    assert model.cycle_length == 12
    assert model.psi.shape == (12, 2, 1)
    for season in range(12):
        for index, hydro in enumerate(hydros):
            assert model.psi[season, index, 0] == _psi_star(hydro, season)
            assert model.mean[season, index] == 100.0 + 10 * hydro + season
            assert model.std[season, index] == 20.0 + season + hydro
        np.testing.assert_allclose(
            model.noise_covariance[season], _CORRELATION_MATRIX, rtol=0, atol=1e-12
        )
    assert model.nonperiodic == frozenset()
    assert model.inflated == frozenset()


def test_the_annual_component_spreads_over_twelve_lags_of_a_par2_plant() -> None:
    stats = _stats([4], 12)
    star_1 = {m: 0.4 + 0.01 * m for m in range(12)}
    star_2 = {m: 0.2 - 0.005 * m for m in range(12)}
    ar = _ar(
        [(4, s, 1, star_1[s]) for s in range(12)]
        + [(4, s, 2, star_2[s]) for s in range(12)]
    )
    annual = _annual([(4, s, 0.3, 50.0) for s in range(12)])

    model = _model(_inputs(stats, ar, annual), _seasons())

    assert model.psi.shape[2] == 12
    seasonal_std = model.std[:, 0]
    for m in range(12):
        for tau in range(1, 13):
            classical = {1: star_1[m], 2: star_2[m]}.get(tau, 0.0)
            expected = classical + 0.3 * seasonal_std[(m - tau) % 12] / (12 * 50.0)
            assert model.psi[m, 0, tau - 1] == pytest.approx(expected, abs=1e-12)


def test_the_lag_state_depth_follows_an_order_above_twelve() -> None:
    stats = _stats([4], 12)
    ar = _ar([(4, s, 13, 0.1) for s in range(12)])
    annual = _annual([(4, s, 0.3, 50.0) for s in range(12)])

    model = _model(_inputs(stats, ar, annual), _seasons())

    assert model.psi.shape[2] == 13
    expected = 0.1 + 0.3 * model.std[(5 - 13) % 12, 0] / (12 * 50.0)
    assert model.psi[5, 0, 12] == pytest.approx(expected, abs=1e-12)


def test_a_season_with_a_zero_annual_deviation_keeps_the_classical_coefficients() -> (
    None
):
    stats = _stats([4], 12)
    ar = _ar([(4, s, 1, 0.4) for s in range(12)])
    annual = _annual([(4, s, 0.3, 0.0 if s == 2 else 50.0) for s in range(12)])

    model = _model(_inputs(stats, ar, annual), _seasons())

    assert model.psi[2, 0].tolist() == [0.4] + [0.0] * 11
    assert model.psi[3, 0, 1] != 0.0


def test_a_plant_without_an_annual_component_is_padded_with_zeros() -> None:
    stats = _stats([1, 2], 12)
    ar = _ar([(h, s, 1, 0.4) for h in (1, 2) for s in range(12)])
    annual = _annual([(2, s, 0.3, 50.0) for s in range(12)])

    model = _model(_inputs(stats, ar, annual), _seasons())

    assert model.psi.shape == (12, 2, 12)
    assert model.psi[:, 0, 0].tolist() == [0.4] * 12
    assert not model.psi[:, 0, 1:].any()
    assert model.psi[:, 1, 1:].any()


def test_the_annual_term_stops_at_the_lag_state_depth_of_its_own_plant() -> None:
    stats = _stats([1, 2], 12)
    ar = _ar([(1, s, 1, 0.4) for s in range(12)] + [(2, s, 15, 0.1) for s in range(12)])
    annual = _annual([(1, s, 0.3, 50.0) for s in range(12)])

    model = _model(_inputs(stats, ar, annual), _seasons())

    assert model.psi.shape[2] == 15
    assert model.psi[:, 0, 11].all()
    assert not model.psi[:, 0, 12:].any()
    assert model.psi[:, 1, 14].tolist() == [0.1] * 12


def test_a_group_with_a_non_psd_matrix_is_projected_onto_the_psd_cone() -> None:
    matrix = [[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]]
    stats = _stats([1, 2, 3], 12)
    values, vectors = np.linalg.eigh(np.array(matrix))
    expected = (vectors * np.maximum(values, 0.0)) @ vectors.T

    model = _model(
        _inputs(stats, correlation=_correlation([_group([1, 2, 3], matrix)])),
        _seasons(),
    )

    assert values.min() < 0
    for season in range(12):
        noise = model.noise_covariance[season]
        assert np.linalg.eigvalsh(noise).min() >= -1e-12
        np.testing.assert_allclose(
            np.diag(noise), np.diag(expected), rtol=0, atol=1e-12
        )
    inflated_ids = {i + 1 for i, d in enumerate(np.diag(expected)) if d > 1 + 1e-9}
    assert inflated_ids
    assert model.inflated == frozenset(inflated_ids)


def test_a_projected_group_does_not_inflate_a_plant_that_stays_at_one() -> None:
    stats = _stats([1, 2, 3], 12)
    correlation = _correlation([_group([1, 2], _CORRELATION_MATRIX)])

    model = _model(_inputs(stats, correlation=correlation), _seasons())

    assert model.inflated == frozenset()
    assert model.noise_covariance[0, 2, 2] == 1.0
    assert model.noise_covariance[0, 2, :2].tolist() == [0.0, 0.0]


def test_matrix_indices_follow_the_group_entities_not_the_plant_ids() -> None:
    matrix = [[1.0, 0.9, 0.1], [0.9, 1.0, 0.2], [0.1, 0.2, 1.0]]
    stats = _stats([1, 2, 3], 12)

    model = _model(
        _inputs(stats, correlation=_correlation([_group([3, 1, 2], matrix)])),
        _seasons(),
    )

    noise = model.noise_covariance[0]
    assert noise[2, 0] == pytest.approx(0.9, abs=1e-12)
    assert noise[2, 1] == pytest.approx(0.1, abs=1e-12)
    assert noise[0, 1] == pytest.approx(0.2, abs=1e-12)


def test_a_group_member_outside_the_model_is_dropped_before_the_projection() -> None:
    matrix = [[1.0, 0.8, 0.0], [0.8, 1.0, 0.7], [0.0, 0.7, 1.0]]
    stats = _stats([1, 3], 12)

    model = _model(
        _inputs(stats, correlation=_correlation([_group([1, 2, 3], matrix)])),
        _seasons(),
    )

    np.testing.assert_allclose(
        model.noise_covariance[0], [[1.0, 0.0], [0.0, 1.0]], rtol=0, atol=1e-12
    )


def test_only_inflow_entities_of_a_group_enter_the_covariance() -> None:
    stats = _stats([1, 2], 12)
    correlation = _correlation([_group([1, 2], _CORRELATION_MATRIX, kind="load")])

    model = _model(_inputs(stats, correlation=correlation), _seasons())

    np.testing.assert_array_equal(model.noise_covariance[0], np.eye(2))


def test_a_stage_without_a_scheduled_profile_uses_the_default_profile() -> None:
    stats = _stats([1, 2], 12)
    profiles = {
        "default": {"correlation_groups": [_group([1, 2], _CORRELATION_MATRIX)]},
        "dry": {"correlation_groups": []},
    }
    schedule = [{"stage_id": 4, "profile_name": "dry"}]

    model = _model(
        _inputs(stats, correlation=_correlation(profiles=profiles, schedule=schedule)),
        _seasons(),
    )

    np.testing.assert_allclose(
        model.noise_covariance[3], _CORRELATION_MATRIX, atol=1e-12
    )
    np.testing.assert_array_equal(model.noise_covariance[4], np.eye(2))


def test_a_sole_profile_is_the_default_whatever_its_name() -> None:
    stats = _stats([1, 2], 12)
    profiles = {"only": {"correlation_groups": [_group([1, 2], _CORRELATION_MATRIX)]}}

    model = _model(
        _inputs(stats, correlation=_correlation(profiles=profiles)), _seasons()
    )

    np.testing.assert_allclose(
        model.noise_covariance[0], _CORRELATION_MATRIX, atol=1e-12
    )


def test_the_covariance_of_a_season_comes_from_the_profile_of_its_first_stage() -> None:
    stats = _stats([1, 2], 24)
    profiles = {
        "default": {"correlation_groups": [_group([1, 2], _CORRELATION_MATRIX)]},
        "dry": {"correlation_groups": [_group([1, 2], [[1.0, 0.2], [0.2, 1.0]])]},
    }
    schedule = [{"stage_id": 15, "profile_name": "dry"}]

    model = _model(
        _inputs(stats, correlation=_correlation(profiles=profiles, schedule=schedule)),
        _seasons(24),
    )

    np.testing.assert_allclose(
        model.noise_covariance[3], _CORRELATION_MATRIX, atol=1e-12
    )
    assert model.nonperiodic == frozenset({1, 2})


def test_profiles_differing_in_one_group_leave_the_other_group_periodic() -> None:
    stats = _stats([1, 2, 3, 4], 24)
    other = _group([3, 4], _CORRELATION_MATRIX)
    profiles = {
        "default": {"correlation_groups": [_group([1, 2], _CORRELATION_MATRIX), other]},
        "dry": {
            "correlation_groups": [_group([1, 2], [[1.0, 0.2], [0.2, 1.0]]), other]
        },
    }
    schedule = [{"stage_id": 15, "profile_name": "dry"}]

    model = _model(
        _inputs(stats, correlation=_correlation(profiles=profiles, schedule=schedule)),
        _seasons(24),
    )

    assert model.nonperiodic == frozenset({1, 2})


def test_profiles_with_the_same_covariance_leave_the_plants_periodic() -> None:
    stats = _stats([1, 2], 24)
    group = _group([1, 2], _CORRELATION_MATRIX)
    profiles = {
        "default": {"correlation_groups": [group]},
        "copy": {"correlation_groups": [group]},
    }
    schedule = [{"stage_id": 15, "profile_name": "copy"}]

    model = _model(
        _inputs(stats, correlation=_correlation(profiles=profiles, schedule=schedule)),
        _seasons(24),
    )

    assert model.nonperiodic == frozenset()


def test_a_mean_that_differs_between_stages_of_a_season_marks_the_plant() -> None:
    stats = _stats([7, 8], 24).with_columns(
        pl.when((pl.col("hydro_id") == 7) & (pl.col("stage_id") == 15))
        .then(pl.col("mean_m3s") + 1.0)
        .otherwise(pl.col("mean_m3s"))
        .alias("mean_m3s")
    )

    model = _model(_inputs(stats), _seasons(24))

    assert model.nonperiodic == frozenset({7})
    assert model.mean[3, 0] == 100.0 + 70 + 3


@pytest.mark.parametrize(
    ("column", "factor", "periodic"),
    [
        ("mean_m3s", 1 + 1e-12, True),
        ("mean_m3s", 1 + 1e-6, False),
        ("std_m3s", 1 + 1e-12, True),
        ("std_m3s", 1 + 1e-6, False),
    ],
)
def test_a_relative_difference_above_the_tolerance_marks_the_plant(
    column: str, factor: float, periodic: bool
) -> None:
    stats = _stats([7], 24).with_columns(
        pl.when(pl.col("stage_id") == 15)
        .then(pl.col(column) * factor)
        .otherwise(pl.col(column))
        .alias(column)
    )

    model = _model(_inputs(stats), _seasons(24))

    assert (model.nonperiodic == frozenset()) is periodic


def test_an_ar_coefficient_or_an_annual_value_that_varies_marks_the_plant() -> None:
    stats = _stats([1, 2, 3], 24)
    ar = _ar(
        [
            (h, s, 1, 0.4 + (0.01 if (h, s) == (1, 15) else 0.0))
            for h in (1, 2, 3)
            for s in range(24)
        ]
    )
    annual = _annual(
        [
            (h, s, 0.3, 50.0 + (1.0 if (h, s) == (2, 16) else 0.0))
            for h in (2, 3)
            for s in range(24)
        ]
    )

    model = _model(_inputs(stats, ar, annual), _seasons(24))

    assert model.nonperiodic == frozenset({1, 2})


def test_a_lag_missing_in_one_stage_counts_as_a_zero_coefficient() -> None:
    stats = _stats([1, 2], 24)
    rows = [(h, s, 1, 0.4) for h in (1, 2) for s in range(24)]
    rows += [(1, s, 2, 0.0) for s in range(12)]
    rows += [(2, s, 2, 0.0 if s != 15 else 0.05) for s in range(24)]

    model = _model(_inputs(stats, _ar(rows)), _seasons(24))

    assert model.nonperiodic == frozenset({2})


def test_the_first_stage_in_stages_order_gives_the_values_of_a_season() -> None:
    seasons = dataclasses.replace(_seasons(0), stage_season={5: 0, 2: 0})
    stats = _frame(
        {
            "hydro_id": [1, 1],
            "stage_id": [5, 2],
            "mean_m3s": [10.0, 20.0],
            "std_m3s": [1.0, 1.0],
        }
    )

    model = _model(_inputs(stats), seasons)

    assert model.mean[0, 0] == 10.0
    assert model.nonperiodic == frozenset({1})


def test_stages_outside_the_study_are_ignored() -> None:
    extra = _frame(
        {
            "hydro_id": [1, 9],
            "stage_id": [12, 0],
            "mean_m3s": [999.0, 1.0],
            "std_m3s": [1.0, 1.0],
        }
    )
    stats = pl.concat([_stats([1], 12), extra.with_columns(pl.col("stage_id") + 100)])

    model = _model(_inputs(stats), _seasons())

    assert model.hydro_ids.tolist() == [1]
    assert model.nonperiodic == frozenset()


def test_a_season_without_a_study_stage_holds_nan() -> None:
    stats = _stats([1, 2], 6)
    ar = _ar([(h, s, 1, 0.4) for h in (1, 2) for s in range(6)])
    annual = _annual([(1, s, 0.3, 50.0) for s in range(6)])

    model = _model(
        _inputs(stats, ar, annual, _correlation([_group([1, 2], _CORRELATION_MATRIX)])),
        _seasons(6),
    )

    for array in (model.mean, model.std, model.psi, model.noise_covariance):
        assert np.isnan(array[6:]).all()
    assert not np.isnan(model.mean[:6]).any()
    assert not np.isnan(model.std[:6]).any()
    assert not np.isnan(model.noise_covariance[:6]).any()
    assert not np.isnan(model.psi[:6, 1]).any()
    assert np.isnan(model.psi[0, 0, 0])
    assert model.nonperiodic == frozenset()
    assert model.inflated == frozenset()


def test_stats_with_no_study_stage_row_give_no_model() -> None:
    stats = _stats([1], 12).with_columns(pl.col("stage_id") + 100)

    assert fitted_inflow_model(_inputs(stats), _seasons()) is None


def test_missing_or_empty_statistics_give_no_model() -> None:
    empty = _stats([1], 12).clear()

    assert fitted_inflow_model(_inputs(None), _seasons()) is None
    assert fitted_inflow_model(_inputs(empty), _seasons()) is None


def test_without_ar_coefficients_and_correlation_the_model_is_white_noise() -> None:
    model = _model(_inputs(_stats([1, 2], 12)), _seasons())

    assert model.psi.shape == (12, 2, 0)
    for season in range(12):
        np.testing.assert_array_equal(model.noise_covariance[season], np.eye(2))
    assert model.nonperiodic == frozenset()
    assert model.inflated == frozenset()


def test_an_empty_annual_component_is_no_annual_component() -> None:
    stats = _stats([1], 12)
    ar = _ar([(1, s, 1, 0.4) for s in range(12)])

    model = _model(_inputs(stats, ar, _annual([])), _seasons())

    assert model.psi.shape == (12, 1, 1)


def test_a_matrix_with_the_wrong_size_for_its_group_is_refused() -> None:
    matrix = [[1.0, 0.5], [0.5, 1.0], [0.1, 0.1]]
    correlation = _correlation([_group([1, 2], matrix)])

    with pytest.raises(
        ValueError,
        match="group 0 of profile default has a 3x2 matrix for 2 entities",
    ):
        fitted_inflow_model(
            _inputs(_stats([1, 2], 12), correlation=correlation), _seasons()
        )


_REFUSED_CORRELATION_DOCUMENTS = [
    pytest.param({"profiles": []}, "no correlation profiles", id="profiles-list"),
    pytest.param(
        {"profiles": {"default": {}}},
        "profile default has no list of correlation groups",
        id="profile-without-groups",
    ),
    pytest.param(
        {"profiles": {"default": {"correlation_groups": [{"matrix": []}]}}},
        "group 0 of profile default has no entities",
        id="group-without-entities",
    ),
    pytest.param(
        {"profiles": {"default": {"correlation_groups": [{"entities": []}]}}},
        "group 0 of profile default has no matrix",
        id="group-without-matrix",
    ),
    pytest.param(
        _correlation(schedule=[{"profile_name": "default"}]),
        "schedule entry 0 has no integer stage_id",
        id="schedule-entry-without-a-stage-id",
    ),
    pytest.param(
        _correlation(schedule=[{"stage_id": 0}]),
        "schedule entry 0 has no integer stage_id and string profile_name",
        id="schedule-entry-without-a-profile-name",
    ),
    pytest.param(
        {
            "profiles": {
                "a": {"correlation_groups": []},
                "b": {"correlation_groups": []},
            }
        },
        "2 correlation profiles and none is named default",
        id="several-profiles-none-default",
    ),
    pytest.param(
        {"profiles": {}},
        "0 correlation profiles and none is named default",
        id="no-profile",
    ),
]

_ACCEPTED_CORRELATION_DOCUMENTS = [
    pytest.param(_correlation(), id="default-profile-without-groups"),
    pytest.param(_correlation([_group([], [])]), id="empty-group"),
    pytest.param(
        _correlation(
            [_group([1, 2], _CORRELATION_MATRIX)],
            schedule=[{"stage_id": 0, "profile_name": "default"}],
        ),
        id="group-with-a-schedule",
    ),
    pytest.param(
        {"profiles": {"only": {"correlation_groups": []}}},
        id="one-profile-not-named-default",
    ),
    pytest.param(
        _correlation(
            profiles={
                "default": {"correlation_groups": []},
                "dry": {"correlation_groups": []},
            },
            schedule=[{"stage_id": 3, "profile_name": "dry"}],
        ),
        id="default-among-several-profiles",
    ),
]


@pytest.mark.parametrize(("correlation", "reason"), _REFUSED_CORRELATION_DOCUMENTS)
def test_a_correlation_document_the_reader_refuses_is_refused_with_its_reason(
    correlation: dict, reason: str
) -> None:
    problem = correlation_file_problem(correlation)

    assert problem is not None and problem.startswith(reason)
    with pytest.raises(ValueError, match=f"correlation.json is unusable: {problem}"):
        fitted_inflow_model(
            _inputs(_stats([1], 12), correlation=correlation), _seasons()
        )


@pytest.mark.parametrize("correlation", _ACCEPTED_CORRELATION_DOCUMENTS)
def test_a_correlation_document_the_reader_accepts_gives_a_model(
    correlation: dict,
) -> None:
    assert correlation_file_problem(correlation) is None

    model = fitted_inflow_model(
        _inputs(_stats([1], 12), correlation=correlation), _seasons()
    )

    assert model is not None


def test_the_model_is_immutable_and_its_arrays_are_read_only() -> None:
    model = _model(
        _inputs(
            _stats([1, 2], 12),
            _ar([(h, s, 1, 0.4) for h in (1, 2) for s in range(12)]),
            None,
            _correlation([_group([1, 2], _CORRELATION_MATRIX)]),
        ),
        _seasons(),
    )

    with pytest.raises(dataclasses.FrozenInstanceError):
        model.cycle_length = 1  # ty: ignore[invalid-assignment] frozen on purpose
    for array in (
        model.hydro_ids,
        model.mean,
        model.std,
        model.psi,
        model.noise_covariance,
    ):
        assert array.flags.writeable is False
    assert model.hydro_ids.dtype == np.int64
    assert model.psi.dtype == np.float64


def test_the_module_does_not_import_pandas() -> None:
    tree = ast.parse(Path(moments_module.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        (node.module or "").split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }

    assert "pandas" not in imported
