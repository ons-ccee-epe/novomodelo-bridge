"""Tests for the residual std ratio and impulse response a fitted inflow model implies.

Models are built from literal arrays, or through :func:`fitted_inflow_model` from
literal frames where the effective coefficients matter. The expectations are closed
forms of the PAR(1) process, a plain-loop rewrite of the engine's periodic
autocorrelation closure and, for the lag structure of a periodic PAR(1), the direct
recursion of the process.
"""

from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Sequence

import numpy as np
import polars as pl
import pytest

from novomodelo_bridge.novomodelo.inflow_model_moments import (
    BurnInTolerances,
    FittedInflowModel,
    ImpliedResponse,
    _tail_variance_fraction,
    amplitude_burn_in_occurrences,
    burn_in_tolerances,
    fitted_inflow_model,
    implied_lagged_covariance,
    implied_response,
)
from novomodelo_bridge.novomodelo.readers import FittedInflowInputs, StageSeasons

_CYCLE = 12
_SEASON_PHASE = 2 * np.pi * np.arange(_CYCLE) / _CYCLE
_CORRELATED = [[1.0, 0.6], [0.6, 1.0]]


def _model(
    psi_by_plant: Sequence[np.ndarray | Sequence[float]],
    noise: np.ndarray | list[list[float]] | None = None,
    hydro_ids: list[int] | None = None,
    cycle: int = _CYCLE,
) -> FittedInflowModel:
    """A model of *cycle* seasons whose plant ``h`` has coefficients
    ``psi_by_plant[h]``: a vector of lags (the same in every season) or an array
    ``(cycle, lags)``."""
    n_hydro = len(psi_by_plant)
    depth = max(np.asarray(p).shape[-1] for p in psi_by_plant)
    psi = np.zeros((cycle, n_hydro, depth))
    for plant, coefficients in enumerate(psi_by_plant):
        values = np.asarray(coefficients, dtype=np.float64)
        psi[:, plant, : values.shape[-1]] = values
    noise_by_season = (
        np.tile(np.eye(n_hydro), (cycle, 1, 1))
        if noise is None
        else np.broadcast_to(
            np.asarray(noise, dtype=np.float64), (cycle, n_hydro, n_hydro)
        )
    )
    return FittedInflowModel(
        np.array(hydro_ids or range(1, n_hydro + 1)),
        cycle,
        np.zeros((cycle, n_hydro)),
        np.ones((cycle, n_hydro)),
        psi,
        noise_by_season,
        frozenset(),
        frozenset(),
    )


def _variance(model: FittedInflowModel, response: ImpliedResponse) -> np.ndarray:
    """The variance of every plant in every season, ``(cycle, plant)``."""
    return np.array(
        [
            np.diag(implied_lagged_covariance(model, response, season, 0))
            for season in range(_CYCLE)
        ]
    )


def _engine_closure(psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The engine's periodic closure written out with plain loops for coefficients
    ``psi`` of shape ``(cycle, lags)``: the implied autocorrelation ``rho[m, l - 1]``
    and the residual std ratio of each season."""
    n_season, depth = psi.shape
    size = n_season * depth

    def unknown(season: int, lag: int) -> int:
        return season * depth + (lag - 1)

    system, right_hand_side = np.zeros((size, size)), np.zeros(size)
    for season in range(n_season):
        for lag in range(1, depth + 1):
            row = unknown(season, lag)
            system[row, unknown(season, lag)] += 1.0
            for order in range(1, depth + 1):
                coefficient = psi[season, order - 1]
                if order == lag:
                    right_hand_side[row] += coefficient
                elif order < lag:
                    system[row, unknown((season - order) % n_season, lag - order)] -= (
                        coefficient
                    )
                else:
                    system[row, unknown((season - lag) % n_season, order - lag)] -= (
                        coefficient
                    )
    rho = np.linalg.solve(system, right_hand_side).reshape(n_season, depth)
    return rho, np.sqrt(1 - (psi * rho).sum(axis=1))


def test_a_par1_plant_has_the_closed_form_ratio_variance_and_autocorrelation() -> None:
    model = _model([[0.7], [0.3]], _CORRELATED)

    response = implied_response(model)

    assert response.not_stationary == frozenset()
    expected_ratio = np.sqrt(1 - np.array([0.7, 0.3]) ** 2)
    np.testing.assert_allclose(
        response.residual_ratio,
        np.tile(expected_ratio, (_CYCLE, 1)),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(_variance(model, response), 1.0, rtol=0, atol=1e-10)
    for season in (0, 5, 11):
        for lag in range(1, 13):
            covariance = implied_lagged_covariance(model, response, season, lag)
            for plant, psi in enumerate((0.7, 0.3)):
                assert covariance[plant, plant] == pytest.approx(psi**lag, abs=1e-10)


def test_the_implied_spatial_correlation_of_a_par1_pair_differs_from_the_declared_one() -> (
    None
):
    model = _model([[0.7], [0.3]], _CORRELATED)
    response = implied_response(model)

    covariance = implied_lagged_covariance(model, response, 4, 0)

    ratio_product = response.residual_ratio[4].prod()
    assert covariance[0, 1] == pytest.approx(
        ratio_product * 0.6 / (1 - 0.21), abs=1e-10
    )
    assert covariance[0, 1] != pytest.approx(0.6, abs=1e-3)
    np.testing.assert_allclose(covariance, covariance.T, rtol=0, atol=1e-12)


def test_a_periodic_par2_follows_the_closure_of_the_engine() -> None:
    psi = np.column_stack(
        [0.45 + 0.08 * np.sin(_SEASON_PHASE), 0.2 + 0.05 * np.cos(_SEASON_PHASE + 1)]
    )
    model = _model([psi])
    rho, ratio = _engine_closure(psi)

    response = implied_response(model)

    assert response.not_stationary == frozenset()
    np.testing.assert_allclose(response.residual_ratio[:, 0], ratio, rtol=0, atol=1e-10)
    np.testing.assert_allclose(_variance(model, response), 1.0, rtol=0, atol=1e-10)
    for season in range(_CYCLE):
        for lag in (1, 2):
            covariance = implied_lagged_covariance(model, response, season, lag)
            assert covariance[0, 0] == pytest.approx(rho[season, lag - 1], abs=1e-10)


def test_plants_of_different_orders_each_follow_their_own_closure() -> None:
    wide = np.column_stack(
        [
            0.3 + 0.05 * np.sin(_SEASON_PHASE),
            0.2 * np.ones(_CYCLE),
            0.1 + 0.03 * np.cos(_SEASON_PHASE),
        ]
    )
    model = _model([[0.7], wide])

    response = implied_response(model)

    _, wide_ratio = _engine_closure(wide)
    np.testing.assert_allclose(
        response.residual_ratio[:, 0], math.sqrt(1 - 0.49), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        response.residual_ratio[:, 1], wide_ratio, rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(_variance(model, response), 1.0, rtol=0, atol=1e-10)


def test_an_order_above_the_cycle_length_follows_the_closure_of_the_engine() -> None:
    psi = np.array([[0.1, 0.05, 0.0, 0.08, 0.0, 0.03, 0.06]] * 3)
    psi += 0.02 * np.arange(3)[:, None] * (psi != 0)
    model = _model([psi], cycle=3)
    _, ratio = _engine_closure(psi)

    response = implied_response(model)

    assert response.not_stationary == frozenset()
    np.testing.assert_allclose(response.residual_ratio[:, 0], ratio, rtol=0, atol=1e-10)
    for season in range(3):
        variance = implied_lagged_covariance(model, response, season, 0)[0, 0]
        assert variance == pytest.approx(1.0, abs=1e-10)


def test_a_season_of_order_zero_has_unit_ratio_and_the_cycle_keeps_unit_variance() -> (
    None
):
    psi = np.full((_CYCLE, 1), 0.6)
    psi[3] = 0.0
    model = _model([psi])

    response = implied_response(model)

    assert response.residual_ratio[3, 0] == 1.0
    assert response.residual_ratio[4, 0] == pytest.approx(
        math.sqrt(1 - 0.36), abs=1e-12
    )
    np.testing.assert_allclose(_variance(model, response), 1.0, rtol=0, atol=1e-10)


def test_a_model_without_dynamics_has_unit_ratio_and_the_declared_correlation() -> None:
    model = _model([[0.0], [0.0]], _CORRELATED)

    response = implied_response(model)

    np.testing.assert_array_equal(response.residual_ratio, 1.0)
    assert response.response.shape == (_CYCLE, 2, _CYCLE)
    np.testing.assert_allclose(
        implied_lagged_covariance(model, response, 7, 0),
        _CORRELATED,
        rtol=0,
        atol=1e-15,
    )
    np.testing.assert_array_equal(implied_lagged_covariance(model, response, 7, 1), 0.0)
    assert amplitude_burn_in_occurrences(model, response, 0.01) == 0


def test_a_periodic_par1_pair_follows_the_direct_recursion_of_the_process() -> None:
    psi = np.column_stack(
        [0.5 + 0.3 * np.sin(_SEASON_PHASE), 0.2 + 0.1 * np.cos(2 * _SEASON_PHASE)]
    )
    cross = 0.5 + 0.3 * np.sin(_SEASON_PHASE + 0.7)
    noise = np.array([[[1.0, c], [c, 1.0]] for c in cross])
    model = _model([psi[:, :1], psi[:, 1:]], noise)
    ratio = np.sqrt(1 - psi**2)
    # c_m = psi_i,m psi_j,m c_{m-1} + r_i,m r_j,m Q_ij,m, solved around the cycle.
    system, right_hand_side = np.eye(_CYCLE), np.zeros(_CYCLE)
    for season in range(_CYCLE):
        system[season, (season - 1) % _CYCLE] -= psi[season, 0] * psi[season, 1]
        right_hand_side[season] = ratio[season, 0] * ratio[season, 1] * cross[season]
    same_season = np.linalg.solve(system, right_hand_side)

    response = implied_response(model)

    for season in range(_CYCLE):
        for lag in (0, 1, 2, 11, 12, 14):
            covariance = implied_lagged_covariance(model, response, season, lag)
            earlier = (season - lag) % _CYCLE
            carried = [
                np.prod(psi[[(season - u) % _CYCLE for u in range(lag)], p])
                for p in (0, 1)
            ]
            assert covariance[0, 1] == pytest.approx(
                carried[0] * same_season[earlier], abs=1e-10
            )
            assert covariance[1, 0] == pytest.approx(
                carried[1] * same_season[earlier], abs=1e-10
            )


def _frame(columns: dict[str, list]) -> pl.DataFrame:
    keys = {"hydro_id": pl.Int64, "stage_id": pl.Int64, "lag": pl.Int64}
    return pl.DataFrame(
        columns, schema_overrides={k: v for k, v in keys.items() if k in columns}
    )


def _study(
    n_stages: int,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, StageSeasons]:
    """Plant 1 is PAR(2)-A and plant 2 PAR(1) of constant coefficient 0.5; the
    study spans *n_stages* stages of a monthly cycle."""
    plants = [(h, s) for h in (1, 2) for s in range(n_stages)]
    stats = _frame(
        {
            "hydro_id": [h for h, _ in plants],
            "stage_id": [s for _, s in plants],
            "mean_m3s": [100.0 + s % 12 for _, s in plants],
            "std_m3s": [20.0 + s % 12 + h for h, s in plants],
        }
    )
    lags = [(1, s, 1, 0.4) for s in range(n_stages)]
    lags += [(1, s, 2, 0.2) for s in range(n_stages)]
    lags += [(2, s, 1, 0.5) for s in range(n_stages)]
    ar = _frame(
        {
            "hydro_id": [row[0] for row in lags],
            "stage_id": [row[1] for row in lags],
            "lag": [row[2] for row in lags],
            "coefficient": [row[3] for row in lags],
        }
    )
    annual = _frame(
        {
            "hydro_id": [1] * n_stages,
            "stage_id": list(range(n_stages)),
            "annual_coefficient": [0.3] * n_stages,
            "annual_mean_m3s": [50.0] * n_stages,
            "annual_std_m3s": [50.0] * n_stages,
        }
    )
    seasons = StageSeasons(
        cycle_type="monthly",
        labels={season: str(season) for season in range(_CYCLE)},
        month_start={},
        stage_season={stage: stage % _CYCLE for stage in range(n_stages)},
        stage_hours={},
    )
    return stats, ar, annual, seasons


def test_a_par_a_plant_has_unit_variance_and_the_engine_closure_on_its_effective_psi() -> (
    None
):
    stats, ar, annual, seasons = _study(12)
    fitted = fitted_inflow_model(
        FittedInflowInputs(stats, ar, annual, None, ()), seasons
    )
    assert fitted is not None

    response = implied_response(fitted)

    assert response.not_stationary == frozenset()
    assert fitted.psi.shape[2] == 12
    np.testing.assert_allclose(_variance(fitted, response), 1.0, rtol=0, atol=1e-10)
    _, annual_ratio = _engine_closure(fitted.psi[:, 0])
    np.testing.assert_allclose(
        response.residual_ratio[:, 0], annual_ratio, rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        response.residual_ratio[:, 1], math.sqrt(1 - 0.25), rtol=0, atol=1e-12
    )


def test_a_study_covering_part_of_the_cycle_leaves_a_par_a_plant_not_computable() -> (
    None
):
    stats, ar, annual, seasons = _study(6)
    fitted = fitted_inflow_model(
        FittedInflowInputs(stats, ar, annual, None, ()), seasons
    )
    assert fitted is not None

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        response = implied_response(fitted)

    assert np.isnan(response.residual_ratio[:, 0]).all()
    assert np.isnan(response.response[:, 0]).all()
    assert 1 not in response.not_stationary
    assert np.isnan(implied_lagged_covariance(fitted, response, 2, 1)[0]).all()


_AMPLITUDE_2000 = 1 / (2 * math.sqrt(2000))


@pytest.mark.parametrize(
    ("psi_by_plant", "tolerance", "occurrences"),
    [
        ([[0.7], [0.3]], 0.01, 24),
        ([[0.7], [0.3]], _AMPLITUDE_2000, 24),
        ([[0.9]], _AMPLITUDE_2000, 48),
    ],
)
def test_the_burn_in_is_the_whole_cycles_the_response_amplitude_needs_to_fade(
    psi_by_plant: list[list[float]], tolerance: float, occurrences: int
) -> None:
    model = _model(psi_by_plant)

    assert (
        amplitude_burn_in_occurrences(model, implied_response(model), tolerance)
        == occurrences
    )


def test_the_amplitude_tolerance_of_2000_scenarios_is_the_one_burn_in_tolerances_gives() -> (
    None
):
    assert burn_in_tolerances(2000).amplitude == _AMPLITUDE_2000


@pytest.mark.parametrize("psi", [0.5, 0.8, 0.95])
@pytest.mark.parametrize("tolerance", [0.1, 0.01, 0.003])
def test_the_burn_in_of_a_par1_plant_rounds_the_power_of_psi_up_to_a_cycle(
    psi: float, tolerance: float
) -> None:
    model = _model([[psi]])
    response = implied_response(model)

    lags = math.ceil(math.log(tolerance) / math.log(psi))

    assert amplitude_burn_in_occurrences(
        model, response, tolerance
    ) == _CYCLE * math.ceil(lags / _CYCLE)


def test_a_model_without_dynamics_needs_no_burn_in() -> None:
    model = _model([[0.0]])

    assert amplitude_burn_in_occurrences(model, implied_response(model), 0.01) == 0


def test_the_burn_in_ignores_a_plant_that_is_not_stationary() -> None:
    model = _model([[1.0], [0.7]])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        response = implied_response(model)

    assert response.not_stationary == frozenset({1})
    assert np.isnan(response.residual_ratio[:, 0]).all()
    assert np.isnan(response.response[:, 0]).all()
    assert amplitude_burn_in_occurrences(model, response, 0.01) == 24
    assert np.isnan(implied_lagged_covariance(model, response, 0, 0)[0]).all()
    assert implied_lagged_covariance(model, response, 0, 0)[1, 1] == pytest.approx(
        1.0, abs=1e-10
    )


def test_the_burn_in_of_only_non_stationary_plants_is_zero() -> None:
    model = _model([[1.0]])

    assert amplitude_burn_in_occurrences(model, implied_response(model), 0.01) == 0


@pytest.mark.parametrize(
    "psi",
    [[1.2], [-1.0], [0.5, 1.0], [-0.274, 1.075], [0.995]],
    ids=[
        "explosive",
        "unit-root",
        "singular-closure",
        "autocorrelation-out-of-range",
        "does-not-fade",
    ],
)
def test_a_plant_whose_closure_or_response_gives_no_stationary_process_is_flagged(
    psi: list[float],
) -> None:
    model = _model([psi, [0.5]], hydro_ids=[40, 41])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        response = implied_response(model)

    assert response.not_stationary == frozenset({40})
    assert np.isnan(response.response[:, 0]).all()
    assert np.isfinite(response.response[:, 1]).all()


def test_a_plant_that_fades_slowly_sets_the_length_of_the_response_for_all() -> None:
    fast, slow = _model([[0.3]]), _model([[0.3], [0.9]])

    assert (
        implied_response(slow).response.shape[2]
        > implied_response(fast).response.shape[2]
    )
    assert implied_response(slow).response.shape[2] % _CYCLE == 0


def test_the_tail_share_weights_each_term_by_the_noise_variance_of_its_season() -> None:
    noise_variance = 1 + 0.4 * np.sin(_SEASON_PHASE)
    noise = np.array([np.diag([q, 2 - q]) for q in noise_variance])
    model = _model([[0.6], [0.8]], noise)
    response = implied_response(model)

    for k in (5, 17, 24, 30):
        expected = 0.0
        for season in range(_CYCLE):
            for plant in range(2):
                terms = [
                    response.response[season, plant, j] ** 2
                    * noise[(season - j) % _CYCLE, plant, plant]
                    for j in range(response.response.shape[2])
                ]
                expected = max(expected, sum(terms[k:]) / sum(terms))
        assert _tail_variance_fraction(model, response, k) == pytest.approx(
            expected, rel=1e-12
        )
    assert _tail_variance_fraction(model, response, 0) == pytest.approx(1.0, rel=1e-12)
    assert _tail_variance_fraction(model, response, response.response.shape[2]) == 0.0


def test_a_lag_beyond_the_response_leaves_no_covariance_but_keeps_a_missing_plant_null() -> (
    None
):
    model = _model([[0.7], [1.0]])
    response = implied_response(model)

    beyond = implied_lagged_covariance(
        model, response, 0, response.response.shape[2] + 5
    )

    assert beyond[0, 0] == 0.0
    assert np.isnan(beyond[1]).all()
    assert np.isnan(beyond[:, 1]).all()


def test_burn_in_tolerances_follow_the_effective_sample_size() -> None:
    tolerances = burn_in_tolerances(2000)

    assert isinstance(tolerances, BurnInTolerances)
    assert tolerances.amplitude == pytest.approx(1 / (2 * math.sqrt(2000)), abs=1e-15)
    assert tolerances.mean == pytest.approx(1 / math.sqrt(2000), abs=1e-15)
    assert tolerances.variance == pytest.approx(0.05, abs=1e-15)


@pytest.mark.parametrize("n_eff", [0, -3.0, math.nan, math.inf])
def test_burn_in_tolerances_refuse_a_sample_size_that_is_not_positive_and_finite(
    n_eff: float,
) -> None:
    with pytest.raises(ValueError, match="n_eff"):
        burn_in_tolerances(n_eff)


def test_the_functions_refuse_arguments_outside_their_domain() -> None:
    model = _model([[0.5]])
    response = implied_response(model)

    with pytest.raises(ValueError, match="season 12"):
        implied_lagged_covariance(model, response, 12, 0)
    with pytest.raises(ValueError, match="season -1"):
        implied_lagged_covariance(model, response, -1, 0)
    with pytest.raises(ValueError, match="lag"):
        implied_lagged_covariance(model, response, 0, -1)
    for tolerance in (0.0, -0.1, math.nan):
        with pytest.raises(ValueError, match="tolerance"):
            amplitude_burn_in_occurrences(model, response, tolerance)


def test_the_response_arrays_are_read_only() -> None:
    response = implied_response(_model([[0.5]]))

    assert not response.residual_ratio.flags.writeable
    assert not response.response.flags.writeable


def test_the_rebuild_is_logged_once_per_construction(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = _model([[0.5], [0.4]])

    with caplog.at_level(logging.DEBUG, logger="novomodelo_bridge"):
        implied_response(model)

    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert messages == ["Rebuilding the implied inflow moments of 2 plants."]
