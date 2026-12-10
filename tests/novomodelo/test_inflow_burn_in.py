"""Tests for the warm-up derived from the seeded inflow lags.

Models are built from literal arrays, standardised mean and std per season
included, with the real :func:`implied_response`. The expectations are the PAR(1)
closed form (``E[z_t] = ψ^{t+1}·z`` and a tail variance share of ``ψ^{2k}``) and
hand-traced recursions of a PAR(2).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

import numpy as np
import polars as pl
import pytest

from novomodelo_bridge.novomodelo.inflow_model_moments import (
    BurnIn,
    FittedInflowModel,
    burn_in_tolerances,
    choose_burn_in,
    conditional_mean_burn_in_occurrences,
    implied_response,
)

_CYCLE = 12
_HORIZON = 120
_N_EFF = 2000.0
_MEAN, _STD = 100.0, 10.0
_Z = {"z0": 100.0, "z0.5": 105.0, "z2": 120.0}


def _model(
    psi_by_plant: Sequence[Sequence[float]],
    *,
    mean: float | np.ndarray = _MEAN,
    std: float | np.ndarray = _STD,
    cycle: int = _CYCLE,
) -> FittedInflowModel:
    """Plant ``h`` has the coefficients ``psi_by_plant[h]`` in every season; *mean*
    and *std* are a scalar or an array broadcast to ``(cycle, n_hydro)``."""
    n_hydro = len(psi_by_plant)
    psi = np.zeros((cycle, n_hydro, max(len(p) for p in psi_by_plant)))
    for plant, coefficients in enumerate(psi_by_plant):
        psi[:, plant, : len(coefficients)] = coefficients
    return FittedInflowModel(
        np.arange(1, n_hydro + 1),
        cycle,
        np.broadcast_to(np.asarray(mean, dtype=np.float64), (cycle, n_hydro)).copy(),
        np.broadcast_to(np.asarray(std, dtype=np.float64), (cycle, n_hydro)).copy(),
        psi,
        np.tile(np.eye(n_hydro), (cycle, 1, 1)),
        frozenset(),
        frozenset(),
    )


def _lags(rows: Sequence[tuple[int, int, float]]) -> pl.DataFrame:
    """Seeded lags as ``(hydro_id, lag_index, inflow_m3s)`` rows."""
    return pl.DataFrame(
        rows,
        schema={
            "hydro_id": pl.Int64,
            "lag_index": pl.Int64,
            "inflow_m3s": pl.Float64,
        },
        orient="row",
    )


def _conditional_mean(
    model: FittedInflowModel,
    lags: pl.DataFrame,
    *,
    first_season_id: int = 0,
    horizon: int = _HORIZON,
    n_eff: float = _N_EFF,
) -> int:
    return conditional_mean_burn_in_occurrences(
        model,
        implied_response(model),
        lags,
        first_season_id,
        horizon,
        burn_in_tolerances(n_eff),
    )


def _par1_closed_form(psi: float, z: float, n_eff: float) -> int:
    """The first whole cycle ``k`` with ``ψ^{k+1}·|z|`` within ``1/√n_eff`` and the
    tail variance share ``ψ^{2k}`` within 0.05."""
    return next(
        k
        for k in range(0, 10 * _HORIZON, _CYCLE)
        if psi ** (k + 1) * abs(z) <= 1 / math.sqrt(n_eff) and psi ** (2 * k) <= 0.05
    )


@pytest.mark.parametrize(
    ("psi", "inflow", "occurrences"),
    [
        pytest.param(0.7, _Z["z2"], 12, id="mean-and-variance-psi-0.7"),
        pytest.param(0.7, _Z["z0"], 12, id="variance-only-psi-0.7"),
        pytest.param(0.9, _Z["z0.5"], 36, id="mean-decides-psi-0.9"),
        pytest.param(0.9, _Z["z0"], 24, id="variance-only-psi-0.9"),
    ],
)
def test_the_burn_in_of_a_par1_plant_is_the_whole_cycles_its_mean_and_variance_need(
    psi: float, inflow: float, occurrences: int
) -> None:
    assert _conditional_mean(_model([[psi]]), _lags([(1, 0, inflow)])) == occurrences


@pytest.mark.parametrize("n_eff", [100.0, 2000.0])
@pytest.mark.parametrize("z", [0.0, 0.5, 2.0, -3.0])
@pytest.mark.parametrize("psi", [0.5, 0.7, 0.9])
def test_the_burn_in_of_a_par1_plant_follows_the_closed_form_of_the_process(
    psi: float, z: float, n_eff: float
) -> None:
    lags = _lags([(1, 0, _MEAN + _STD * z)])

    assert _conditional_mean(_model([[psi]]), lags, n_eff=n_eff) == (
        _par1_closed_form(psi, z, n_eff)
    )


def test_a_seed_of_zero_is_standardised_to_minus_the_mean_over_the_std() -> None:
    model = _model([[0.7]])

    assert _conditional_mean(model, _lags([(1, 0, 0.0)])) == 24
    assert _conditional_mean(model, _lags([(1, 0, _MEAN)])) == 12


def test_a_lag_is_standardised_by_the_season_before_the_first_stage() -> None:
    mean, std = np.full((_CYCLE, 1), _MEAN), np.full((_CYCLE, 1), _STD)
    mean[11], std[11] = 200.0, 20.0
    model = _model([[0.7]], mean=mean, std=std)

    assert _conditional_mean(model, _lags([(1, 0, 240.0)]), first_season_id=0) == 12


def test_the_season_of_a_lag_goes_one_further_back_per_lag_index() -> None:
    mean = 10.0 * np.arange(_CYCLE)[:, None]
    model = _model([[0.5, 0.3]], mean=mean, std=1.0)
    lags = _lags([(1, 0, 43.0), (1, 1, 30.0)])

    assert _conditional_mean(model, lags, first_season_id=5) == 36


@pytest.mark.parametrize(
    ("lags", "occurrences"),
    [
        pytest.param([(1, 0, 3.0), (1, 1, 0.0)], 36, id="recent-lag-carries-the-state"),
        pytest.param([(1, 0, 0.0), (1, 1, 3.0)], 24, id="old-lag-carries-the-state"),
        pytest.param([(1, 0, 3.0)], 36, id="unwritten-lag-carries-no-state"),
    ],
)
def test_lag_index_zero_is_the_first_coefficient_of_the_par2_recursion(
    lags: list[tuple[int, int, float]], occurrences: int
) -> None:
    model = _model([[0.5, 0.3]], mean=0.0, std=1.0)

    assert _conditional_mean(model, _lags(lags)) == occurrences


@pytest.mark.parametrize(("first_season_id", "occurrences"), [(0, 24), (6, 12)])
def test_the_recursion_runs_through_the_seasons_from_the_first_stage(
    first_season_id: int, occurrences: int
) -> None:
    model = _model([[0.9]])
    model.psi[6:, 0, 0] = 0.5

    assert (
        _conditional_mean(
            model, _lags([(1, 0, 130.0)]), first_season_id=first_season_id
        )
        == occurrences
    )


def test_the_burn_in_is_the_slowest_plant_and_ignores_one_not_stationary() -> None:
    lags = _lags([(1, 0, _Z["z2"]), (2, 0, _Z["z0.5"])])

    assert _conditional_mean(_model([[0.7], [0.9]]), lags) == 36
    assert _conditional_mean(_model([[1.0], [0.7]]), _lags([(2, 0, _Z["z2"])])) == 12


def test_a_plant_that_is_not_computable_is_ignored_like_one_not_stationary() -> None:
    model = _model([[0.7], [0.9]])
    model.psi[3, 1] = np.nan
    response = implied_response(model)
    lags = _lags([(1, 0, _Z["z2"]), (2, 0, _Z["z0.5"])])

    assert response.not_stationary == frozenset()
    assert _conditional_mean(model, lags) == 12


def test_a_plant_missing_from_the_lags_counts_with_a_zero_state() -> None:
    model = _model([[0.7], [0.9]])

    assert _conditional_mean(model, _lags([(1, 0, _Z["z2"])])) == 24


def test_a_plant_outside_the_model_and_a_lag_beyond_its_depth_are_ignored() -> None:
    lags = _lags([(1, 0, _Z["z2"]), (1, 1, 1e6), (9, 0, 1e6)])

    assert _conditional_mean(_model([[0.7]]), lags) == 12


@pytest.mark.parametrize(
    ("mean", "std"),
    [
        pytest.param(_MEAN, 0.0, id="zero-std"),
        pytest.param(np.nan, _STD, id="no-mean"),
        pytest.param(_MEAN, np.nan, id="no-std"),
    ],
)
def test_a_lag_season_without_a_usable_mean_and_std_gives_a_zero_state(
    mean: float, std: float
) -> None:
    mean_by_season = np.full((_CYCLE, 1), _MEAN)
    std_by_season = np.full((_CYCLE, 1), _STD)
    mean_by_season[11], std_by_season[11] = mean, std
    model = _model([[0.7]], mean=mean_by_season, std=std_by_season)

    assert _conditional_mean(model, _lags([(1, 0, 1e6)])) == 12


@pytest.mark.parametrize(
    ("horizon", "occurrences"), [(1, 12), (12, 12), (13, 24), (120, 120)]
)
def test_a_burn_in_not_reached_within_the_horizon_is_the_first_cycle_at_or_beyond_it(
    horizon: int, occurrences: int
) -> None:
    lags = _lags([(1, 0, _Z["z2"])])

    assert _conditional_mean(_model([[0.99]]), lags, horizon=horizon) == occurrences


def test_the_burn_in_is_a_multiple_of_a_cycle_that_is_not_twelve_seasons() -> None:
    model = _model([[0.9]], cycle=4)

    assert (
        _conditional_mean(
            model, _lags([(1, 0, _Z["z0"])]), first_season_id=3, horizon=40
        )
        == 16
    )


def test_no_plant_with_a_response_needs_no_burn_in() -> None:
    assert _conditional_mean(_model([[1.0]]), _lags([(1, 0, _Z["z2"])])) == 0


def test_a_plant_without_dynamics_needs_no_burn_in() -> None:
    lags = _lags([(1, 0, _Z["z2"])])

    assert _conditional_mean(_model([[0.0]]), lags) == 0
    assert _conditional_mean(_model([[0.0]]), lags, horizon=_CYCLE) == 0


def test_a_plant_without_dynamics_does_not_shorten_the_burn_in_of_another() -> None:
    lags = _lags([(1, 0, _Z["z2"]), (2, 0, _Z["z2"])])

    assert _conditional_mean(_model([[0.0], [0.7]]), lags) == _conditional_mean(
        _model([[0.7]]), _lags([(1, 0, _Z["z2"])])
    )


def test_dynamics_in_a_single_season_keep_the_burn_in_of_the_model() -> None:
    model = _model([[0.0]])
    model.psi[5, 0, 0] = 0.7

    assert _conditional_mean(model, _lags([(1, 0, _Z["z2"])])) > 0


def test_a_model_without_dynamics_chooses_no_burn_in_under_both_rules() -> None:
    burn_in = _choose(_model([[0.0]]), _lags([(1, 0, _Z["z2"])]), horizon=_CYCLE)

    assert burn_in == BurnIn(0, "conditional_mean", 0, 0, burn_in_tolerances(_N_EFF))


def test_the_conditional_mean_burn_in_refuses_a_position_outside_the_study() -> None:
    model = _model([[0.7]])
    lags = _lags([(1, 0, _Z["z2"])])

    for horizon in (0, -1):
        with pytest.raises(ValueError, match="horizon"):
            _conditional_mean(model, lags, horizon=horizon)
    for first_season_id in (-1, _CYCLE):
        with pytest.raises(ValueError, match="first_season_id"):
            _conditional_mean(model, lags, first_season_id=first_season_id)


def _choose(
    model: FittedInflowModel | None,
    lags: pl.DataFrame | None,
    *,
    cycle_length: int = _CYCLE,
    n_eff: float = _N_EFF,
    comparison_valid: bool = True,
    horizon: int = _HORIZON,
    first_season_id: int = 0,
) -> BurnIn:
    return choose_burn_in(
        model,
        None if model is None else implied_response(model),
        lags,
        first_season_id,
        horizon,
        cycle_length,
        n_eff,
        comparison_valid,
    )


def test_seeded_lags_choose_the_conditional_mean_and_keep_the_amplitude_value() -> None:
    burn_in = _choose(_model([[0.7]]), _lags([(1, 0, _Z["z2"])]))

    assert burn_in == BurnIn(12, "conditional_mean", 24, 12, burn_in_tolerances(_N_EFF))


@pytest.mark.parametrize(
    "lags",
    [None, _lags([])],
    ids=["no-frame", "empty-frame"],
)
def test_lags_that_are_absent_or_empty_choose_the_amplitude(
    lags: pl.DataFrame | None,
) -> None:
    assert _choose(_model([[0.7]]), lags) == BurnIn(
        24, "amplitude", 24, None, burn_in_tolerances(_N_EFF)
    )


def test_a_frame_of_plants_outside_the_model_still_chooses_the_conditional_mean() -> (
    None
):
    burn_in = _choose(_model([[0.7]]), _lags([(9, 0, _Z["z2"])]))

    assert (burn_in.rule, burn_in.occurrences) == ("conditional_mean", 12)


def test_a_missing_model_chooses_two_cycles() -> None:
    assert _choose(None, _lags([(1, 0, _Z["z2"])])) == BurnIn(
        24, "default_two_cycles", None, None, None
    )
    assert _choose(None, None, cycle_length=6) == BurnIn(
        12, "default_two_cycles", None, None, None
    )


def test_an_invalid_comparison_chooses_no_burn_in_and_reads_nothing() -> None:
    expected = BurnIn(0, "none", None, None, None)

    assert _choose(_model([[0.7]]), None, comparison_valid=False) == expected
    assert _choose(None, None, comparison_valid=False, n_eff=0.0, horizon=0) == expected


def test_the_choice_refuses_arguments_outside_its_domain() -> None:
    model = _model([[0.7]])
    lags = _lags([(1, 0, _Z["z2"])])

    with pytest.raises(ValueError, match="cycle_length 6"):
        _choose(model, lags, cycle_length=6)
    with pytest.raises(ValueError, match="cycle_length"):
        _choose(None, None, cycle_length=0)
    with pytest.raises(ValueError, match="horizon"):
        _choose(model, lags, horizon=0)
    with pytest.raises(ValueError, match="first_season_id"):
        _choose(model, lags, first_season_id=_CYCLE)
    with pytest.raises(ValueError, match="n_eff"):
        _choose(model, lags, n_eff=0.0)
    with pytest.raises(ValueError, match="response"):
        choose_burn_in(model, None, lags, 0, _HORIZON, _CYCLE, _N_EFF, True)


def test_the_burn_in_is_immutable() -> None:
    burn_in = _choose(None, None)

    with pytest.raises(dataclasses.FrozenInstanceError):
        burn_in.occurrences = 0  # ty: ignore[invalid-assignment] frozen on purpose
