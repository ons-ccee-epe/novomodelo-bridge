"""Statistical tests of the sample-side indicators against the model side.

Trajectories come from a periodic PAR(1) process whose parameters are also
written as a :class:`FittedInflowModel` literal, so the model side is the
closed form of the process the sample side is drawn from. Each cell is the
sample value minus the model value over a clustered standard error, and the
whole table goes through :func:`assert_within_standard_errors`.

The dynamic case has three plants, 12 seasons and a persistent PAR(1) with a
start off the mean; the warm-up is dropped from the comparison but kept as
context for the lag-1 pairs. The static case has no dynamics, so the model
side is the declared correlation.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from typing import Any

import numpy as np
import polars as pl
import pytest

from novomodelo_bridge.novomodelo.inflow_dry_spells import DrySpellSettings
from novomodelo_bridge.novomodelo.inflow_indicators import (
    IndicatorContext,
    autocorrelation_rows,
    sample_side_rows,
)
from novomodelo_bridge.novomodelo.inflow_model_moments import (
    FittedInflowModel,
    amplitude_burn_in_occurrences,
    burn_in_tolerances,
    implied_response,
    model_side_rows,
)
from novomodelo_bridge.novomodelo.inflow_scenario_set import InflowScenarioSet
from tests.inflow_quality_standard_errors import (
    SEED,
    assert_within_standard_errors,
    cluster_standard_errors,
    simulate_periodic_par1,
)

_CYCLE = 12
_PLANTS = (1, 2, 3)
_CORRELATION = np.array([[1.0, 0.6, 0.3], [0.6, 1.0, 0.5], [0.3, 0.5, 1.0]])
_MEAN = 100.0
_STD = 30.0
_N_TRAJECTORIES = 2000
_COMPARED = 36
_START = (2.0, 0.0, -1.0)
# Persistence per plant and season, in [0.2, 0.8]: plant h falls by 0.1 (h + 1) per
# step of the three-season pattern, so the warm-up needs two cycles.
_DYNAMIC_PSI = 0.8 - 0.1 * (np.arange(3) + 1) * (np.arange(_CYCLE)[:, None] % 3)
_STATIC_PSI = np.zeros((_CYCLE, 3))

_Key = tuple[str, int, int | None, int, int | None]


@dataclasses.dataclass(frozen=True)
class _Case:
    scenarios: InflowScenarioSet
    synthetic: pl.DataFrame
    model: pl.DataFrame
    burn_in: int


def _model(psi: np.ndarray, mean: float = _MEAN) -> FittedInflowModel:
    n_hydro = len(_PLANTS)
    return FittedInflowModel(
        np.array(_PLANTS),
        _CYCLE,
        np.full((_CYCLE, n_hydro), mean),
        np.full((_CYCLE, n_hydro), _STD),
        psi[:, :, None].copy(),
        np.broadcast_to(_CORRELATION, (_CYCLE, n_hydro, n_hydro)).copy(),
        frozenset(),
        frozenset(),
    )


def _context() -> IndicatorContext:
    return IndicatorContext(
        hydro_names={plant: f"Plant {plant}" for plant in _PLANTS},
        bus_names={10: "North", 20: "South"},
        season_labels={season: f"S{season:02d}" for season in range(_CYCLE)},
        hydro_bus={1: 10, 2: 10, 3: 20},
        aggregate_ids=frozenset(_PLANTS),
        max_lag=1,
        dry_spell_settings=DrySpellSettings(),
        dry_spell_window=None,
        dry_spell_start_season=0,
    )


def _run_case(
    psi: np.ndarray, start: tuple[float, ...], *, model_shift: float = 0.0
) -> _Case:
    """Simulate *psi* from *start*, with the model mean raised by *model_shift*.

    The warm-up is the model's own amplitude burn-in for the ``_N_TRAJECTORIES``
    scenarios; it stays in the set as context and ``_COMPARED`` occurrences follow.
    """
    model = _model(psi, _MEAN + model_shift)
    response = implied_response(model)
    burn_in = amplitude_burn_in_occurrences(
        model, response, burn_in_tolerances(_N_TRAJECTORIES).amplitude
    )
    n_occurrences = burn_in + _COMPARED
    values = simulate_periodic_par1(
        psi, _CORRELATION, _MEAN, _STD, _N_TRAJECTORIES, n_occurrences, start, SEED
    )
    scenarios = InflowScenarioSet.build(
        "simulation", values, np.arange(n_occurrences) % _CYCLE, _PLANTS, _CYCLE
    ).with_compare_start(burn_in)
    context = _context()
    return _Case(
        scenarios,
        sample_side_rows(scenarios, "synthetic", context, None),
        model_side_rows(model, response, distribution="normal", context=context),
        burn_in,
    )


def _values_by_key(rows: pl.DataFrame) -> dict[_Key, float | None]:
    return {
        (
            row["indicator"],
            row["entity_id"],
            row["peer_entity_id"],
            row["season_id"],
            row["lag"],
        ): row["value"]
        for row in rows.filter(pl.col("entity_type") == "hydro").iter_rows(named=True)
    }


def _z_by_cell(case: _Case, standard_errors: dict[_Key, float]) -> dict[str, float]:
    """The z of each cell, labelled with everything a triage needs."""
    synthetic = _values_by_key(case.synthetic)
    model = _values_by_key(case.model)
    z: dict[str, float] = {}
    for key, error in standard_errors.items():
        indicator, plant, peer, season, lag = key
        sample, expected = synthetic[key], model[key]
        assert sample is not None and expected is not None, key
        pair = "" if peer is None else f"/{peer}"
        lag_label = "" if lag is None else f" lag={lag}"
        label = (
            f"{indicator} plant={plant}{pair} season={season:02d}{lag_label} "
            f"synthetic={sample:.4f} model={expected:.4f} se={error:.5f}"
        )
        z[label] = (sample - expected) / error
    return z


def _compared(scenarios: InflowScenarioSet, e: int) -> tuple[np.ndarray, np.ndarray]:
    s = int(scenarios.compare_start[e])
    return scenarios.values[:, s:, e], scenarios.season_ids[s:]


def _dynamic_standard_errors(case: _Case) -> dict[_Key, float]:
    scenarios = case.scenarios
    context = scenarios.values[:, : int(scenarios.compare_start[0])]
    errors: dict[_Key, float] = {}
    for column, plant in enumerate(_PLANTS):
        compared, season_ids = _compared(scenarios, column)
        for indicator, lag in (("mean", None), ("std", None), ("autocorrelation", 1)):
            by_season = cluster_standard_errors(
                compared,
                season_ids,
                scenarios.weights,
                _CYCLE,
                indicator,
                lag=lag,
                context=context[:, :, column],
            )
            for season, error in enumerate(by_season):
                errors[indicator, plant, None, season, lag] = float(error)
    return errors


def _spatial_standard_errors(case: _Case) -> dict[_Key, float]:
    scenarios = case.scenarios
    errors: dict[_Key, float] = {}
    for first, second in itertools.combinations(range(len(_PLANTS)), 2):
        compared, season_ids = _compared(scenarios, first)
        by_season = cluster_standard_errors(
            compared,
            season_ids,
            scenarios.weights,
            _CYCLE,
            "spatial_correlation",
            peer=_compared(scenarios, second)[0],
        )
        for season, error in enumerate(by_season):
            key = ("spatial_correlation", _PLANTS[first], _PLANTS[second], season, None)
            errors[key] = float(error)
    return errors


def test_dynamic_model_closure_is_the_root_of_one_minus_psi_squared() -> None:
    response = implied_response(_model(_DYNAMIC_PSI))

    np.testing.assert_allclose(
        response.residual_ratio, np.sqrt(1 - _DYNAMIC_PSI**2), rtol=1e-12
    )


def test_simulation_starts_from_the_given_state_and_follows_the_season() -> None:
    psi = np.array([[0.5], [1.0]])

    def simulate(start: float) -> np.ndarray:
        return simulate_periodic_par1(psi, [[1.0]], 10.0, 2.0, 5, 4, [start], SEED)

    gap = (simulate(3.0) - simulate(0.0))[:, :, 0]

    # The noise is the same, so the gap is the start carried through the seasons:
    # halved at season 0, kept at season 1 where psi is 1.
    np.testing.assert_allclose(
        gap, np.broadcast_to(2.0 * 3.0 * np.array([0.5, 0.5, 0.25, 0.25]), (5, 4))
    )


def test_dynamic_case_stays_within_standard_errors_of_the_model() -> None:
    case = _run_case(_DYNAMIC_PSI, _START)

    z = _z_by_cell(case, _dynamic_standard_errors(case))

    assert case.burn_in == 24
    assert len(z) == 3 * _CYCLE * 3
    first_season = case.synthetic.filter(
        (pl.col("entity_type") == "hydro")
        & (pl.col("indicator") == "autocorrelation")
        & (pl.col("season_id") == 0)
    )
    assert first_season["sample_size"].to_list() == [
        _N_TRAJECTORIES * _COMPARED // _CYCLE
    ] * len(_PLANTS)
    assert_within_standard_errors(z)


def test_static_case_correlation_stays_within_standard_errors_of_the_declared() -> None:
    case = _run_case(_STATIC_PSI, (0.0, 0.0, 0.0))

    z = _z_by_cell(case, _spatial_standard_errors(case))

    assert case.burn_in == 0
    assert len(z) == 3 * _CYCLE
    assert_within_standard_errors(z)


def test_a_model_mean_three_over_root_m_sds_off_fails_the_criterion() -> None:
    shift = 3 * _STD / math.sqrt(_N_TRAJECTORIES)
    case = _run_case(_DYNAMIC_PSI, _START, model_shift=shift)

    z = _z_by_cell(case, _dynamic_standard_errors(case))

    with pytest.raises(AssertionError, match=r"mean plant=1 season=00"):
        assert_within_standard_errors(z)


def _cells(*, at: float, count: int, total: int = 20) -> dict[str, float]:
    return {f"cell{i:02d}": at if i < count else 0.0 for i in range(total)}


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_three_cells_beyond_three_standard_errors_are_allowed(sign: float) -> None:
    assert_within_standard_errors(_cells(at=3.5 * sign, count=3))


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_fourth_cell_beyond_three_standard_errors_fails(sign: float) -> None:
    with pytest.raises(AssertionError, match="4 of 20 cells"):
        assert_within_standard_errors(_cells(at=3.5 * sign, count=4))


def test_a_cell_beyond_the_hard_cap_fails_and_the_message_lists_every_cell() -> None:
    z = _cells(at=0.5, count=19) | {"outlier plant=2 season=07": 4.6}

    with pytest.raises(AssertionError) as raised:
        assert_within_standard_errors(z)

    lines = str(raised.value).splitlines()[1:]
    assert len(lines) == len(z)
    assert "outlier plant=2 season=07" in lines[0]
    assert all(label in str(raised.value) for label in z)


def test_the_hard_cap_is_inclusive_and_three_standard_errors_do_not_count() -> None:
    assert_within_standard_errors({"edge": 4.5, "on the line": 3.0, "inside": -3.0})
    with pytest.raises(AssertionError):
        assert_within_standard_errors({"edge": -4.51})


def test_a_cell_that_is_not_finite_fails() -> None:
    with pytest.raises(AssertionError, match="nan"):
        assert_within_standard_errors({"nan": math.nan, "zero": 0.0})


def test_the_message_orders_cells_by_decreasing_magnitude() -> None:
    z = {"small": 0.1, "negative": -3.8, "large": 3.2, "none": 0.0, "mid": -3.5}

    with pytest.raises(AssertionError) as raised:
        assert_within_standard_errors(z, max_exceedances=2)

    labels = [line.split()[-1] for line in str(raised.value).splitlines()[1:]]
    assert labels == ["negative", "mid", "large", "small", "none"]


def _one_season_error(indicator: str, values: np.ndarray, **options: Any) -> float:
    """The standard error when every occurrence is in season 0 of a one-season
    cycle and the trajectories weigh the same."""
    n_trajectories, n_occurrences = values.shape
    errors = cluster_standard_errors(
        values,
        np.zeros(n_occurrences, dtype=int),
        np.full(n_trajectories, 1 / n_trajectories),
        1,
        indicator,
        **options,
    )
    return float(errors[0])


def test_standard_errors_of_iid_normal_samples_match_the_closed_forms() -> None:
    n = 100_000
    values = np.random.default_rng(SEED).standard_normal((n, 1))

    assert _one_season_error("mean", values) == pytest.approx(
        1 / math.sqrt(n), rel=0.03
    )
    assert _one_season_error("std", values) == pytest.approx(
        1 / math.sqrt(2 * n), rel=0.03
    )


def test_standard_error_of_a_correlation_is_one_minus_rho_squared_over_root_n() -> None:
    n, rho = 100_000, 0.6
    noise = np.random.default_rng(SEED).standard_normal((n, 1, 2))
    first = noise[:, :, 0]
    second = rho * first + math.sqrt(1 - rho**2) * noise[:, :, 1]

    error = _one_season_error("spatial_correlation", first, peer=second)

    assert error == pytest.approx((1 - rho**2) / math.sqrt(n), rel=0.03)


def test_standard_error_of_a_lag_correlation_reads_the_partner_from_the_context() -> (
    None
):
    n = 100_000
    draws = np.random.default_rng(SEED).standard_normal((n, 2))

    error = _one_season_error(
        "autocorrelation", draws[:, 1:], lag=1, context=draws[:, :1]
    )

    assert error == pytest.approx(1 / math.sqrt(n), rel=0.03)


def test_standard_error_of_a_lag_correlation_skips_occurrences_without_a_partner() -> (
    None
):
    n = 100_000
    draws = np.random.default_rng(SEED).standard_normal((n, 3))

    error = _one_season_error("autocorrelation", draws, lag=1)

    # Two pairs per trajectory, uncorrelated with each other.
    assert error == pytest.approx(1 / math.sqrt(2 * n), rel=0.03)


def test_standard_error_of_a_lag_correlation_matches_its_sampling_sd_at_the_context() -> (
    None
):
    n_trajectories, n_compared, n_replicates = 500, 3, 400
    rng = np.random.default_rng(SEED)
    estimates, errors = [], []
    for _ in range(n_replicates):
        values = np.empty((n_trajectories, n_compared + 1))
        values[:, 0] = rng.standard_normal(n_trajectories)
        for t in range(1, n_compared + 1):
            values[:, t] = 0.8 * values[:, t - 1] + 0.6 * rng.standard_normal(
                n_trajectories
            )
        scenarios = InflowScenarioSet.build(
            "simulation",
            values[:, :, None],
            np.zeros(n_compared + 1, dtype=int),
            [1],
            1,
            compare_start=1,
        )
        estimates.append(autocorrelation_rows(scenarios, 1)["value"][0])
        errors.append(
            cluster_standard_errors(
                values[:, 1:],
                np.zeros(n_compared, dtype=int),
                scenarios.weights,
                1,
                "autocorrelation",
                lag=1,
                context=values[:, :1],
            )[0]
        )

    # The first pair's partner is a context occurrence, so the std of the partner
    # is estimated on other cells than the pair uses. The empirical sd over 400
    # replicates has a relative sd of 3.5%, so 14% is four of them; using the pair's
    # own z^2 for the partner would give a standard error 27% too low.
    assert np.mean(errors) == pytest.approx(np.std(estimates, ddof=1), rel=0.14)


def test_standard_error_of_a_mean_treats_a_trajectory_as_one_cluster() -> None:
    n, occurrences = 100_000, 4
    rng = np.random.default_rng(SEED)
    values = rng.standard_normal((n, 1)) + rng.standard_normal((n, occurrences))

    error = _one_season_error("mean", values)

    # Trajectory means have variance 1 + 1 / 4; treating the 4n cells as
    # independent would give sqrt(2 / (4 n)), 37% lower.
    assert error == pytest.approx(math.sqrt(1.25 / n), rel=0.03)


def test_standard_errors_reject_an_unknown_indicator_and_missing_options() -> None:
    values = np.zeros((4, 1))
    with pytest.raises(ValueError, match="indicator must be one of"):
        _one_season_error("skewness", values)
    with pytest.raises(ValueError, match="needs a lag"):
        _one_season_error("autocorrelation", values)
    with pytest.raises(ValueError, match="needs a peer"):
        _one_season_error("spatial_correlation", values)
