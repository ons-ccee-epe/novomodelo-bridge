"""Tests for the warm-up derived from the seeded inflow lags.

Models are built from literal arrays, standardised mean and std per season
included, with the real :func:`implied_response`. The expectations are the PAR(1)
closed form (``E[z_t] = ψ^{t+1}·z`` and a tail variance share of ``ψ^{2k}``) and
hand-traced recursions of a PAR(2).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
import polars as pl
import pytest

from novomodelo_bridge.novomodelo.inflow_model_moments import (
    BurnIn,
    BurnInTolerances,
    FittedInflowModel,
    amplitude_burn_in_occurrences,
    burn_in_tolerances,
    choose_burn_in,
    conditional_mean_burn_in_occurrences,
    group_burn_in_occurrences,
    implied_response,
    plant_burn_in_occurrences,
)

_CYCLE = 12
_HORIZON = 120
_N_EFF = 2000.0
_MEAN, _STD = 100.0, 10.0
_Z = {"z0": 100.0, "z0.5": 105.0, "z2": 120.0}
_TOLERANCES = burn_in_tolerances(_N_EFF)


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


def _plant_burn_ins(
    model: FittedInflowModel,
    lags: pl.DataFrame | None,
    hydro_ids: Sequence[int] | None = None,
    *,
    first_season_id: int = 0,
    horizon: int = _HORIZON,
) -> np.ndarray:
    return plant_burn_in_occurrences(
        model,
        implied_response(model),
        model.hydro_ids if hydro_ids is None else hydro_ids,
        lags,
        first_season_id,
        horizon,
        _TOLERANCES,
    )


def _group_burn_ins(
    model: FittedInflowModel,
    groups: Mapping[int, Sequence[int]],
    lags: pl.DataFrame | None = None,
    *,
    first_season_id: int = 0,
    horizon: int = _HORIZON,
    tolerances: BurnInTolerances = _TOLERANCES,
) -> dict[int, int]:
    return group_burn_in_occurrences(
        model,
        implied_response(model),
        groups,
        lags,
        first_season_id,
        horizon,
        tolerances,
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


def test_each_plant_gets_its_own_burn_in() -> None:
    model = _model([[0.9], [0.2], [1.0]])
    lags = _lags([(h, 0, _Z["z0.5"]) for h in (1, 2, 3)])

    assert _plant_burn_ins(model, lags).tolist() == [
        _par1_closed_form(0.9, 0.5, _N_EFF),
        _par1_closed_form(0.2, 0.5, _N_EFF),
        2 * _CYCLE,
    ]


@pytest.mark.parametrize("inflow", _Z.values(), ids=_Z.keys())
def test_each_plant_follows_the_par1_closed_form(inflow: float) -> None:
    psis = [0.5, 0.7, 0.9]
    lags = _lags([(h, 0, inflow) for h in (1, 2, 3)])

    assert _plant_burn_ins(_model([[psi] for psi in psis]), lags).tolist() == [
        _par1_closed_form(psi, (inflow - _MEAN) / _STD, _N_EFF) for psi in psis
    ]


def test_the_global_burn_in_is_the_slowest_plant_with_a_response() -> None:
    lags = _lags([(1, 0, _Z["z2"]), (2, 0, _Z["z0.5"])])
    not_stationary = _model([[1.0], [0.7]])
    seeded = _lags([(2, 0, _Z["z2"])])

    assert _conditional_mean(_model([[0.7], [0.9]]), lags) == 36
    assert _conditional_mean(not_stationary, seeded) == 12
    assert _plant_burn_ins(not_stationary, seeded).tolist() == [2 * _CYCLE, 12]


def test_a_plant_that_is_not_computable_is_ignored_like_one_not_stationary() -> None:
    model = _model([[0.7], [0.9]])
    model.psi[3, 1] = np.nan
    response = implied_response(model)
    lags = _lags([(1, 0, _Z["z2"]), (2, 0, _Z["z0.5"])])

    assert response.not_stationary == frozenset()
    assert _conditional_mean(model, lags) == 12


@pytest.mark.parametrize(
    "lags",
    [None, _lags([(1, 0, _Z["z2"]), (3, 0, _Z["z2"])])],
    ids=["no-lags", "lags"],
)
def test_plant_classes_without_dynamics_or_response(lags: pl.DataFrame | None) -> None:
    model = _model([[0.0], [0.7], [0.9]])
    model.psi[3, 2] = np.nan

    assert _plant_burn_ins(model, lags, [1, 3, 9]).tolist() == [0, 2 * _CYCLE, 24]


def test_without_lags_each_plant_takes_its_amplitude() -> None:
    amplitude = _TOLERANCES.amplitude
    expected = [
        amplitude_burn_in_occurrences(
            single := _model([[psi]]), implied_response(single), amplitude
        )
        for psi in (0.5, 0.7, 0.9)
    ]

    assert _plant_burn_ins(_model([[0.5], [0.7], [0.9]]), None).tolist() == expected
    assert (
        _plant_burn_ins(_model([[0.5], [0.7], [0.9]]), _lags([])).tolist() == expected
    )


def test_a_plant_missing_from_the_lags_counts_with_a_zero_state() -> None:
    model = _model([[0.7], [0.9]])

    assert _conditional_mean(model, _lags([(1, 0, _Z["z2"])])) == 24


def test_a_plant_outside_the_model_and_a_lag_beyond_its_depth_are_ignored() -> None:
    lags = _lags([(1, 0, _Z["z2"]), (1, 1, 1e6), (9, 0, 1e6)])

    assert _conditional_mean(_model([[0.7]]), lags) == 12


@pytest.mark.parametrize("seeded", [False, True], ids=["amplitude", "conditional-mean"])
def test_a_plant_burn_in_refuses_a_position_outside_the_study(seeded: bool) -> None:
    model = _model([[0.7]])
    lags = _lags([(1, 0, _Z["z2"])]) if seeded else None

    for horizon in (0, -1):
        with pytest.raises(ValueError, match="horizon"):
            _plant_burn_ins(model, lags, horizon=horizon)
    for first_season_id in (-1, _CYCLE):
        with pytest.raises(ValueError, match="first_season_id"):
            _plant_burn_ins(model, lags, first_season_id=first_season_id)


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


def _tail_closed_form(plants: Sequence[tuple[float, float]], k: int) -> float:
    """``Σ_h σ_h²·ψ_h^{2k} / Σ_h σ_h²`` of independent PAR(1) plants ``(ψ, σ)``."""
    return sum(s**2 * p ** (2 * k) for p, s in plants) / sum(s**2 for _, s in plants)


def test_a_one_plant_group_takes_the_plant_burn_in() -> None:
    model = _model([[0.9]])

    assert _group_burn_ins(model, {7: [1]}) == {7: int(_plant_burn_ins(model, None)[0])}


@pytest.mark.parametrize(
    "plants",
    [
        pytest.param([(0.9, 300.0), (0.3, 100.0)], id="slow-plant-weighs-most"),
        pytest.param([(0.9, 10.0), (0.3, 1000.0)], id="slow-plant-weighs-least"),
    ],
)
def test_the_group_tail_follows_the_closed_form_of_independent_plants(
    plants: list[tuple[float, float]],
) -> None:
    model = _model(
        [[psi] for psi, _ in plants], std=np.array([std for _, std in plants])
    )
    amplitude = _TOLERANCES.amplitude
    expected = next(
        k
        for k in range(_CYCLE, 10 * _HORIZON, _CYCLE)
        if math.sqrt(_tail_closed_form(plants, k)) <= amplitude
    )

    assert _group_burn_ins(model, {1: [1, 2]}) == {1: expected}


def test_the_noise_correlation_enters_the_group_tail() -> None:
    model = _model([[0.9], [0.3]], std=np.array([300.0, 100.0]))
    rho = -0.9
    correlated = dataclasses.replace(
        model,
        noise_covariance=np.tile(np.array([[1.0, rho], [rho, 1.0]]), (_CYCLE, 1, 1)),
    )
    ratio = [math.sqrt(1 - psi**2) for psi in (0.9, 0.3)]
    j = np.arange(4000)
    terms = (
        (300 * ratio[0] * 0.9**j) ** 2
        + (100 * ratio[1] * 0.3**j) ** 2
        + 2 * rho * 300 * ratio[0] * 100 * ratio[1] * 0.27**j
    )
    amplitude = math.sqrt(terms[24:].sum() / terms.sum()) * (1 - 1e-6)
    tolerances = BurnInTolerances(amplitude, 1.0, 0.05)

    assert _group_burn_ins(correlated, {1: [1, 2]}, tolerances=tolerances) == {1: 36}
    assert _group_burn_ins(model, {1: [1, 2]}, tolerances=tolerances) == {1: 24}


def _season_tail_shares(model: FittedInflowModel, members: list[int]) -> np.ndarray:
    """``S(k)`` for ``k = 0 .. n_terms`` of the group of the plant indices *members*,
    summed term by term over seasons and terms."""
    response = implied_response(model).response
    n_season, n_terms = model.cycle_length, response.shape[2]
    terms = np.zeros((n_season, n_terms))
    for season, term in np.ndindex(terms.shape):
        a = model.std[season, members] * response[season, members, term]
        noise = model.noise_covariance[(season - term) % n_season][
            np.ix_(members, members)
        ]
        terms[season, term] = a @ noise @ a
    return np.array(
        [
            max(terms[m, k:].sum() / terms[m].sum() for m in range(n_season))
            for k in range(n_terms + 1)
        ]
    )


@pytest.mark.parametrize("k", [12, 24, 36])
@pytest.mark.parametrize("side", [1 + 1e-6, 1 - 1e-6], ids=["just-above", "just-below"])
def test_the_group_tail_follows_the_season_each_innovation_entered(
    k: int, side: float
) -> None:
    n_season = _CYCLE
    seasons = np.arange(n_season)[:, None]
    base = _model([[0.9], [0.5]], std=50.0 + 15.0 * seasons * np.array([1.0, 3.0]))
    base.psi[6:, 0, 0] = 0.6
    rho = 0.9 * np.cos(seasons[:, 0])
    noise = np.stack(
        [np.array([[1.0 + 0.2 * s / n_season, r], [r, 1.0]]) for s, r in enumerate(rho)]
    )
    model = dataclasses.replace(base, noise_covariance=noise)
    shares = _season_tail_shares(model, [0, 1])
    tolerance = math.sqrt(shares[k]) * side
    expected = next(
        step
        for step in range(n_season, shares.size, n_season)
        if math.sqrt(shares[step]) <= tolerance
    )

    assert _group_burn_ins(
        model, {1: [1, 2]}, tolerances=BurnInTolerances(tolerance, 1.0, 0.05)
    ) == {1: expected}
    assert expected == (k if side > 1 else k + n_season)


@pytest.mark.parametrize(
    ("psi", "lags", "occurrences"),
    [
        pytest.param(0.2, None, 24, id="no-lags"),
        pytest.param(0.2, _lags([(1, 0, _Z["z2"])]), 24, id="lags"),
        pytest.param(0.9, None, 48, id="a-slow-plant-is-above-the-floor"),
    ],
)
def test_a_member_without_response_floors_the_group_at_two_cycles(
    psi: float, lags: pl.DataFrame | None, occurrences: int
) -> None:
    assert _group_burn_ins(_model([[psi], [1.0]]), {1: [1, 2]}, lags) == {
        1: occurrences
    }


@pytest.mark.parametrize(
    "lags", [None, _lags([(1, 0, _Z["z2"])])], ids=["no-lags", "lags"]
)
def test_a_group_without_dynamics_needs_no_burn_in_unless_floored(
    lags: pl.DataFrame | None,
) -> None:
    model = _model([[0.0], [0.0]])

    assert _group_burn_ins(model, {1: [1, 2], 2: [1, 9]}, lags) == {1: 0, 2: 24}


def test_group_edges_follow_the_member_rules() -> None:
    std = np.tile([100.0, 1000.0], (_CYCLE, 1))
    nan_std, zero_std = std.copy(), std.copy()
    nan_std[3, 1], zero_std[3, 1] = np.nan, 0.0

    def burn_ins(by_season: np.ndarray, members: list[int]) -> dict[int, int]:
        return _group_burn_ins(_model([[0.9], [0.3]], std=by_season), {1: members})

    assert burn_ins(std, [1, 2]) == {1: 24}
    assert burn_ins(nan_std, [1, 2]) == burn_ins(zero_std, [1, 2]) == {1: 48}
    assert burn_ins(nan_std, [2]) == burn_ins(std, [2])
    with pytest.raises(ValueError, match="group"):
        _group_burn_ins(_model([[0.7]]), {1: []})


def test_a_group_member_without_a_finite_std_is_left_out_of_the_bias() -> None:
    model = _model([[0.7], [0.7]])
    response = implied_response(model)
    lags = _lags([(1, 0, _Z["z2"]), (2, 0, _Z["z2"])])
    nan_std, zero_std = model.std.copy(), model.std.copy()
    nan_std[3, 1], zero_std[3, 1] = np.nan, 0.0

    def burn_in(std: np.ndarray) -> int:
        [occurrences] = group_burn_in_occurrences(
            dataclasses.replace(model, std=std),
            response,
            {1: [1, 2]},
            lags,
            0,
            _HORIZON,
            _TOLERANCES,
        ).values()
        return occurrences

    assert burn_in(nan_std) == burn_in(zero_std)
    assert burn_in(nan_std) < _HORIZON


def test_a_group_burn_in_refuses_a_position_outside_the_study() -> None:
    model = _model([[0.7]])

    with pytest.raises(ValueError, match="horizon"):
        _group_burn_ins(model, {1: [1]}, horizon=0)
    with pytest.raises(ValueError, match="first_season_id"):
        _group_burn_ins(model, {1: [1]}, first_season_id=_CYCLE)


def _par1_group_closed_form(
    psis: Sequence[float],
    stds: np.ndarray,
    zs: Sequence[float],
    first_season_id: int,
) -> int:
    """The first whole cycle ``k`` below the horizon of a group of independent PAR(1)
    plants, *stds* of shape ``(cycle, n_plant)`` and *zs* the standardised seeds,
    with ``max_{t>=k} |b(t)|`` within the mean tolerance and the tail variance share
    within the variance one: ``b(t) = Σ_h σ_{h,m_t}·ψ_h^{t+1}·z_h / √Σ_h σ_{h,m_t}²``
    for the season ``m_t`` of occurrence ``t``."""
    psi, z = np.asarray(psis), np.asarray(zs)

    def bias(t: int) -> float:
        std = stds[(first_season_id + t) % _CYCLE]
        return abs(std @ (psi ** (t + 1) * z)) / math.sqrt(std @ std)

    def tail(k: int) -> float:
        return max((std**2) @ psi ** (2 * k) / (std**2).sum() for std in stds)

    return next(
        k
        for k in range(0, _HORIZON, _CYCLE)
        if max(bias(t) for t in range(k, _HORIZON)) <= _TOLERANCES.mean
        and tail(k) <= _TOLERANCES.variance
    )


def test_the_group_bias_follows_the_closed_form_of_independent_plants() -> None:
    stds = np.tile([300.0, 100.0], (_CYCLE, 1))
    model = _model([[0.9], [0.3]], std=stds)
    lags = _lags([(1, 0, _MEAN + 300.0 * 2), (2, 0, _MEAN)])
    expected = _par1_group_closed_form([0.9, 0.3], stds, [2.0, 0.0], 0)

    assert expected == 48
    assert _group_burn_ins(model, {1: [1, 2]}, lags) == {1: expected}


def test_the_group_bias_is_taken_at_the_season_of_each_occurrence() -> None:
    first_season_id = 5
    stds = 50.0 + 25.0 * np.arange(_CYCLE)[:, None] * np.array([1.0, 2.5])
    zs = [2.0, -1.0]
    lags = _lags(
        [
            (plant + 1, 0, _MEAN + stds[first_season_id - 1, plant] * z)
            for plant, z in enumerate(zs)
        ]
    )
    expected = _par1_group_closed_form([0.9, 0.7], stds, zs, first_season_id)

    assert expected == 36
    assert expected != _par1_group_closed_form([0.9, 0.7], stds, zs, 0)
    assert _group_burn_ins(
        _model([[0.9], [0.7]], std=stds), {1: [1, 2]}, lags, first_season_id=5
    ) == {1: expected}


@pytest.mark.parametrize("inflow", _Z.values(), ids=_Z.keys())
def test_a_one_plant_group_takes_the_plant_conditional_mean_burn_in(
    inflow: float,
) -> None:
    model = _model([[0.9]])
    lags = _lags([(1, 0, inflow)])

    assert _group_burn_ins(model, {7: [1]}, lags) == {
        7: int(_plant_burn_ins(model, lags)[0])
    }


def test_opposite_states_cancel_in_the_group_bias() -> None:
    model = _model([[0.9], [0.9]])
    opposite = _lags([(1, 0, _Z["z2"]), (2, 0, 2 * _MEAN - _Z["z2"])])
    no_bias_allowed = BurnInTolerances(_TOLERANCES.amplitude, 1e-12, 0.05)
    variance_only = next(
        k
        for k in range(0, 10 * _HORIZON, _CYCLE)
        if _tail_closed_form([(0.9, _STD)] * 2, k) <= 0.05
    )

    assert _group_burn_ins(
        model, {1: [1, 2]}, opposite, tolerances=no_bias_allowed
    ) == {1: variance_only}
    assert _group_burn_ins(model, {1: [1]}, opposite) == {1: 48}


@pytest.mark.parametrize(("horizon", "occurrences"), [(108, 108), (109, 120)])
def test_a_group_bias_not_reached_within_the_horizon_is_the_first_cycle_beyond_it(
    horizon: int, occurrences: int
) -> None:
    model = _model([[0.9], [0.9]])
    lags = _lags([(1, 0, _Z["z2"]), (2, 0, _Z["z2"])])
    tight = BurnInTolerances(_TOLERANCES.amplitude, 1e-6, 0.05)

    assert _group_burn_ins(
        model, {1: [1, 2]}, lags, horizon=horizon, tolerances=tight
    ) == {1: occurrences}


def test_group_bias_edges_follow_the_member_rules() -> None:
    lags = _lags([(1, 0, _MEAN), (2, 0, 1e6)])

    assert _group_burn_ins(_model([[0.95], [1.0]]), {1: [1, 2]}, lags) == {1: 36}
    assert _group_burn_ins(_model([[0.9]], std=0.0), {1: [1]}, lags) == {1: 0}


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


@pytest.mark.parametrize(
    ("rule", "scope"),
    [
        ("conditional_mean", "entity"),
        ("amplitude", "entity"),
        ("default_two_cycles", "global"),
        ("none", "global"),
    ],
)
def test_the_burn_in_scope_follows_the_rule(
    rule: Literal["conditional_mean", "amplitude", "default_two_cycles", "none"],
    scope: str,
) -> None:
    assert BurnIn(0, rule, None, None, None).scope == scope


def test_the_burn_in_is_immutable() -> None:
    burn_in = _choose(None, None)

    with pytest.raises(dataclasses.FrozenInstanceError):
        burn_in.occurrences = 0  # ty: ignore[invalid-assignment] frozen on purpose
