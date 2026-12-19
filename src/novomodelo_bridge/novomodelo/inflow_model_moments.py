"""The fitted inflow model novomodelo exports, organised per season.

:func:`fitted_inflow_model` turns the files of ``output/stochastic/`` into the
arrays the model-side indicators start from: mean and standard deviation, the
effective standardised PAR(p)-A coefficients, and the covariance of the
correlated noise, each indexed by season and plant.

- A season no study stage falls in holds NaN in every array. A plant with no
  statistics row in a season holds NaN in that season's mean and standard
  deviation.
- Without ``correlation.json`` the noise is taken as independent, ``Q_m`` the
  identity. This is an assumption: the engine always has a correlation model.
- A plant in no group of a profile has ``Q_hh = 1`` and no covariance with the
  others. The engine's ``implied_class_variances`` keeps 1 for such a plant;
  that its draw is left uncorrelated is assumed from ``apply_groups_for_class``
  and not verified further.

:func:`implied_response` then derives what the engine does not write: the
residual std ratio of each plant and season and the impulse response of the
standardised process, from which :func:`implied_lagged_covariance` gives the
covariance the model implies.
:func:`model_side_rows` turns the covariance into the ``model`` rows of the
indicator table.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import logging
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from novomodelo_bridge.novomodelo.inflow_indicator_table import (
    SYSTEM_GROUP_ID,
    IndicatorContext,
    label_indicator_rows,
)
from novomodelo_bridge.novomodelo.inflow_indicators_schema import (
    SORT_KEY,
    kernel_frame,
    validate_indicator_table,
)
from novomodelo_bridge.novomodelo.inflow_settings import RESIDUAL_DISTRIBUTIONS
from novomodelo_bridge.novomodelo.readers import correlation_file_problem

if TYPE_CHECKING:
    from novomodelo_bridge.novomodelo.readers import FittedInflowInputs, StageSeasons

_LOG = logging.getLogger(__name__)

_TOLERANCE = 1e-9
_ANNUAL_WINDOW = 12
_AUTOCORRELATION_LIMIT = 1 + 1e-9
_RESIDUAL_VARIANCE_FLOOR = 1e-12
_TAIL_FRACTION = 1e-14
_MAX_CYCLES = 200
_PLANT_REASONS = (
    "nonperiodic_inputs",
    "model_not_stationary",
    "noise_variance_inflated",
)
_NO_PLANT_REASON = len(_PLANT_REASONS)
_LOGNORMAL = "lognormal_3p"
_LOGNORMAL_NULL = (
    "skewness",
    "negative_fraction",
    "spatial_correlation",
    "bus_correlation",
)
_AGGREGATE_LOGNORMAL_NULL = ("std", "autocorrelation")
# Skewness is absent: a normal process has 0 at any variance.
_INFLATED_NULL = (
    "std",
    "autocorrelation",
    "negative_fraction",
    "spatial_correlation",
    "bus_correlation",
)


@dataclasses.dataclass(frozen=True)
class FittedInflowModel:
    """The fitted model per season, built by :func:`fitted_inflow_model`."""

    #: int64, shape ``(n_hydro,)``, strictly increasing.
    hydro_ids: np.ndarray
    #: Seasons in the cycle: 12 for a monthly case.
    cycle_length: int
    #: float64, shape ``(cycle_length, n_hydro)``; the mean in m³/s.
    mean: np.ndarray
    #: float64, shape ``(cycle_length, n_hydro)``; the standard deviation in m³/s.
    std: np.ndarray
    #: float64, shape ``(cycle_length, n_hydro, K)``; the standardised
    #: coefficient of lag ``τ`` at index ``τ - 1``, annual component included,
    #: zero beyond the order. ``K`` is the largest lag state depth of any plant.
    psi: np.ndarray
    #: float64, shape ``(cycle_length, n_hydro, n_hydro)``; the covariance of
    #: the correlated noise of each season.
    noise_covariance: np.ndarray
    #: Plants whose values or correlation profile differ between stages of the
    #: same season.
    nonperiodic: frozenset[int]
    #: Plants whose noise variance exceeds 1 in some season.
    inflated: frozenset[int]


def fitted_inflow_model(
    inputs: FittedInflowInputs, seasons: StageSeasons
) -> FittedInflowModel | None:
    """The fitted model of the study stages in *seasons*, one value per season.

    The first study stage of a season gives its values. A plant whose values
    in another stage of the season differ by more than a relative ``1e-9`` is
    in ``nonperiodic``, and so is a plant whose noise covariance differs
    between the correlation profiles of the season's stages. A missing AR
    lag counts as a zero coefficient in that comparison.

    The coefficients are the engine's effective ones: the standardised
    ``ψ*`` plus, for a plant with an annual component, ``c_τ·ψ`` with
    ``c_τ = s_{m-τ} / (12 σ^A_m)`` over the plant's lag state depth (its
    largest order, widened to 12), and not for a season whose ``σ^A`` is zero.
    The noise covariance is the spectral factor's, ``V·diag(λ⁺)·Vᵀ`` of each
    inflow group of the correlation profile with the negative eigenvalues set
    to zero, restricted to the group's members that are in the model.

    Returns ``None`` when ``inputs.seasonal_stats`` is ``None`` or holds no row
    of a study stage. ``inputs.ar_coefficients`` ``None`` means order 0 for
    every plant, ``inputs.annual_component`` ``None`` or empty no annual
    component. Whether a file is absent is decided by the caller, not here.

    Raises:
        ValueError: when :func:`correlation_file_problem` finds a problem in
            ``inputs.correlation``.
    """
    if inputs.seasonal_stats is None:
        return None
    stages = pl.DataFrame(
        {
            "stage_id": list(seasons.stage_season),
            "season_id": list(seasons.stage_season.values()),
        },
        schema={"stage_id": pl.Int64, "season_id": pl.Int64},
    ).with_row_index("position")
    stats = inputs.seasonal_stats.join(stages, on="stage_id")
    if stats.is_empty():
        return None
    hydro_ids = np.sort(stats["hydro_id"].unique().to_numpy())
    mean, std, star, order, annual_coefficient, annual_std = _stage_arrays(
        inputs, stats, stages, hydro_ids
    )
    season_of_stage = stages["season_id"].to_numpy()
    exercised, first = np.unique(season_of_stage, return_index=True)
    reference = first[np.searchsorted(exercised, season_of_stage)]
    covariances, profile_of_stage = _profile_covariances(
        inputs.correlation, list(seasons.stage_season), hydro_ids
    )
    noise, varying = _season_noise(
        covariances,
        profile_of_stage,
        season_of_stage,
        exercised,
        (seasons.cycle_length, hydro_ids.size),
    )
    for values in (mean, std, star, annual_coefficient, annual_std):
        varying |= _varies_within_season(values, reference)

    def per_season(values: np.ndarray) -> np.ndarray:
        out = np.full((seasons.cycle_length, *values.shape[1:]), np.nan)
        out[exercised] = values[first]
        return out

    has_annual = (~np.isnan(annual_coefficient[first])).any(axis=0)
    classical_depth = order[first].max(axis=0)
    depth = np.where(
        has_annual, np.maximum(classical_depth, _ANNUAL_WINDOW), classical_depth
    )
    mean_by_season, std_by_season = per_season(mean), per_season(std)
    psi = _effective_psi(
        per_season(star),
        per_season(annual_coefficient),
        per_season(annual_std),
        std_by_season,
        depth,
    )
    psi[np.setdiff1d(np.arange(seasons.cycle_length), exercised)] = np.nan
    for array in (hydro_ids, mean_by_season, std_by_season, psi, noise):
        array.flags.writeable = False
    inflated = (np.diagonal(noise, axis1=1, axis2=2) > 1 + _TOLERANCE).any(axis=0)
    return FittedInflowModel(
        hydro_ids,
        seasons.cycle_length,
        mean_by_season,
        std_by_season,
        psi,
        noise,
        frozenset(int(h) for h in hydro_ids[varying]),
        frozenset(int(h) for h in hydro_ids[inflated]),
    )


def _stage_arrays(
    inputs: FittedInflowInputs,
    stats: pl.DataFrame,
    stages: pl.DataFrame,
    hydro_ids: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Per study stage: mean and std ``(stage, hydro)``, ``ψ*`` ``(stage, hydro,
    lag)``, the order ``(stage, hydro)`` and the annual coefficient and std
    ``(stage, hydro)``; NaN where a file has no row."""
    n_stage = stages.height
    annual = _study_rows(inputs.annual_component, stages, hydro_ids)
    star, order = _ar_coefficients(
        _study_rows(inputs.ar_coefficients, stages, hydro_ids), hydro_ids, n_stage
    )
    return (
        _stage_hydro(stats, "mean_m3s", hydro_ids, n_stage),
        _stage_hydro(stats, "std_m3s", hydro_ids, n_stage),
        star,
        order,
        _stage_hydro(annual, "annual_coefficient", hydro_ids, n_stage),
        _stage_hydro(annual, "annual_std_m3s", hydro_ids, n_stage),
    )


def _study_rows(
    frame: pl.DataFrame | None, stages: pl.DataFrame, hydro_ids: np.ndarray
) -> pl.DataFrame | None:
    if frame is None:
        return None
    return frame.join(stages, on="stage_id").filter(
        pl.col("hydro_id").is_in(hydro_ids.tolist())
    )


def _locate(rows: pl.DataFrame, hydro_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return rows["position"].to_numpy(), np.searchsorted(
        hydro_ids, rows["hydro_id"].to_numpy()
    )


def _stage_hydro(
    rows: pl.DataFrame | None, column: str, hydro_ids: np.ndarray, n_stage: int
) -> np.ndarray:
    out = np.full((n_stage, hydro_ids.size), np.nan)
    if rows is not None:
        out[_locate(rows, hydro_ids)] = rows[column].to_numpy()
    return out


def _ar_coefficients(
    rows: pl.DataFrame | None, hydro_ids: np.ndarray, n_stage: int
) -> tuple[np.ndarray, np.ndarray]:
    """``ψ*`` of shape ``(stage, hydro, lag)``, zero without a row, and the order,
    the largest lag with a row, of shape ``(stage, hydro)``."""
    order = np.zeros((n_stage, hydro_ids.size), dtype=np.int64)
    if rows is None or rows.is_empty():
        return np.zeros((n_stage, hydro_ids.size, 0)), order
    stage, hydro = _locate(rows, hydro_ids)
    lag = rows["lag"].to_numpy()
    star = np.zeros((n_stage, hydro_ids.size, int(lag.max())))
    star[stage, hydro, lag - 1] = rows["coefficient"].to_numpy()
    np.maximum.at(order, (stage, hydro), lag)
    return star, order


def _differs(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Whether *values* differ from *reference* by more than a relative
    :data:`_TOLERANCE`; two NaN agree, a NaN and a number differ."""
    close = np.abs(values - reference) <= _TOLERANCE * np.maximum(
        np.abs(values), np.abs(reference)
    )
    return ~(close | (np.isnan(values) & np.isnan(reference)))


def _varies_within_season(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Per plant, whether *values* of any stage differ from those of the
    season's reference stage, *reference* giving that stage of each stage."""
    differs = _differs(values, values[reference])
    return differs.reshape(*differs.shape[:2], -1).any(axis=(0, 2))


def _effective_psi(
    star: np.ndarray,
    annual_coefficient: np.ndarray,
    annual_std: np.ndarray,
    std: np.ndarray,
    depth: np.ndarray,
) -> np.ndarray:
    """``ψ*ᵉᶠᶠ`` per season, plant and lag from per-season inputs; *depth* is each
    plant's lag state depth."""
    n_season = std.shape[0]
    n_lag = int(depth.max())
    psi = np.zeros((n_season, std.shape[1], n_lag))
    kept = min(n_lag, star.shape[2])
    psi[:, :, :kept] = star[:, :, :kept]
    lag = np.arange(1, n_lag + 1)
    lag_std = np.moveaxis(std[(np.arange(n_season)[:, None] - lag) % n_season], 2, 1)
    engaged = ~np.isnan(annual_coefficient) & (annual_std != 0)
    scale = np.where(engaged, annual_std, 1.0)[..., None] * _ANNUAL_WINDOW
    spread = annual_coefficient[..., None] * lag_std / scale
    within_depth = lag <= depth[:, None]
    psi += np.where(engaged[..., None] & within_depth, spread, 0.0)
    return psi


def _profile_covariances(
    correlation: dict | None, stage_ids: list[int], hydro_ids: np.ndarray
) -> tuple[dict[str, np.ndarray], list[str]]:
    """The covariance of each profile a study stage uses, and the profile of each
    stage; the profile is ``""`` when there is no correlation."""
    if correlation is None:
        return {"": np.eye(hydro_ids.size)}, [""] * len(stage_ids)
    if problem := correlation_file_problem(correlation):
        raise ValueError(f"correlation.json is unusable: {problem}")
    profiles = correlation["profiles"]
    schedule = {
        entry["stage_id"]: entry["profile_name"]
        for entry in correlation.get("schedule", [])
    }
    default = "default" if "default" in profiles else next(iter(profiles))
    names = [schedule.get(stage_id, default) for stage_id in stage_ids]
    return {
        name: _profile_covariance(profiles, name, hydro_ids) for name in set(names)
    }, names


def _profile_covariance(profiles: dict, name: str, hydro_ids: np.ndarray) -> np.ndarray:
    """The noise covariance of profile *name*; a name the profiles lack has no
    groups, as in the engine."""
    covariance = np.eye(hydro_ids.size)
    if name not in profiles:
        return covariance
    known = set(hydro_ids.tolist())
    for group in profiles[name]["correlation_groups"]:
        members = [
            (i, entity["id"])
            for i, entity in enumerate(group["entities"])
            if entity["type"] == "inflow" and entity["id"] in known
        ]
        if not members:
            continue
        matrix = np.array(group["matrix"], dtype=np.float64)
        rows = [i for i, _ in members]
        values, vectors = np.linalg.eigh(matrix[np.ix_(rows, rows)])
        positions = np.searchsorted(hydro_ids, [hydro for _, hydro in members])
        covariance[np.ix_(positions, positions)] = (
            vectors * np.maximum(values, 0.0)
        ) @ vectors.T
    return covariance


def _season_noise(
    covariances: dict[str, np.ndarray],
    profile_of_stage: list[str],
    season_of_stage: np.ndarray,
    exercised: np.ndarray,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """``Q_m`` of each season from the profile of its first study stage, NaN
    for a season without one, and the plants whose covariance row differs
    between the profiles of a season's stages."""
    n_season, n_hydro = shape
    noise = np.full((n_season, n_hydro, n_hydro), np.nan)
    varying = np.zeros(n_hydro, dtype=bool)
    for season in exercised:
        names = [profile_of_stage[p] for p in np.flatnonzero(season_of_stage == season)]
        noise[season] = covariances[names[0]]
        for name in set(names):
            varying |= _differs(covariances[name], covariances[names[0]]).any(axis=1)
    return noise, varying


@dataclasses.dataclass(frozen=True)
class ImpliedResponse:
    """The residual std ratio and impulse response of a fitted model.

    A plant without a value holds NaN in every array. It is either in
    ``not_stationary``, or not computable because its coefficients hold NaN: the
    study covers fewer seasons than the cycle. The two are told apart by
    ``not_stationary``, never by a zero.
    """

    #: float64, shape ``(cycle_length, n_hydro)``; the ratio ``r`` of the residual
    #: std to the std the closure leaves for the noise.
    residual_ratio: np.ndarray
    #: float64, shape ``(cycle_length, n_hydro, n_terms)``; the response
    #: ``G_{h,m}(k)`` of the plant's value in season ``m`` to a unit innovation
    #: ``k`` seasons earlier, ``n_terms`` a multiple of ``cycle_length``.
    response: np.ndarray
    #: Hydro ids whose closure has no solution, whose implied autocorrelation
    #: leaves ``[-1, 1]``, whose residual variance is not positive, or whose
    #: response does not fade within the longest horizon.
    not_stationary: frozenset[int]


def implied_response(model: FittedInflowModel) -> ImpliedResponse:
    """The residual std ratio and the impulse response implied by *model*.

    The ratio is the engine's closure: ``r_m² = 1 − Σ_j ψ*_{m,j} ρ_m(j)``, with
    ``ρ`` the autocorrelation that solves the periodic Yule-Walker system of the
    plant's coefficients (the engine's ``implied_periodic_acf``). The response
    follows from it: ``G_m(0) = r_m`` and ``G_m(k) = Σ_τ ψ*_{m,τ} G_{m−τ}(k−τ)``.
    A plant with every coefficient zero has ``r = 1``.

    ``n_terms`` is the smallest number of whole cycles after which no plant's
    squared response keeps more than ``1e-14`` of its total in any season, up to
    200 cycles; a plant that does not fade by then is not stationary.
    """
    # TRACKED NOVOMODELO-GAP (C56): novomodelo writes no implied inflow moments, so
    # the residual ratios and impulse response are rebuilt from its closure.
    # Remove when novomodelo writes the implied inflow moments.
    _LOG.debug(
        "Rebuilding the implied inflow moments of %d plants.", model.hydro_ids.size
    )
    n_season, n_hydro = model.cycle_length, model.hydro_ids.size
    computable = ~np.isnan(model.psi).any(axis=(0, 2))
    ratio = np.full((n_season, n_hydro), np.nan)
    for plant in np.flatnonzero(computable):
        solved = _residual_ratios(model.psi[:, plant])
        if solved is not None:
            ratio[:, plant] = solved
    stationary = np.flatnonzero(~np.isnan(ratio).any(axis=0))
    terms = _impulse_response(model.psi[:, stationary], ratio[:, stationary])
    cycles = _cycles_to_fade(terms)
    fades = cycles > 0
    ratio[:, stationary[~fades]] = np.nan
    n_terms = int(cycles.max(initial=1)) * n_season
    response = np.full((n_season, n_hydro, n_terms), np.nan)
    response[:, stationary[fades]] = np.moveaxis(terms[:n_terms][:, :, fades], 0, 2)
    for array in (ratio, response):
        array.flags.writeable = False
    return ImpliedResponse(
        ratio,
        response,
        frozenset(
            int(h) for h in model.hydro_ids[computable & np.isnan(ratio).any(axis=0)]
        ),
    )


def _residual_ratios(psi: np.ndarray) -> np.ndarray | None:
    """``r`` per season from one plant's ``ψ*ᵉᶠᶠ`` of shape ``(cycle, K)``, or
    ``None`` when the plant is not stationary.

    The closure system takes the plant's own depth for every season, so a season
    of order 0 gives ``r = 1`` and a plant with an annual component uses the
    effective depth in all of them, as the engine does.
    """
    lags = np.flatnonzero((psi != 0).any(axis=0))
    if lags.size == 0:
        return np.ones(psi.shape[0])
    psi = psi[:, : lags[-1] + 1]
    system, right_hand_side = _closure_system(psi)
    try:
        solved = np.linalg.solve(system, right_hand_side)
    except np.linalg.LinAlgError:
        return None
    rho = solved.reshape(psi.shape)
    ratio_squared = 1 - (psi * rho).sum(axis=1)
    if not (
        np.abs(rho).max() <= _AUTOCORRELATION_LIMIT
        and (ratio_squared > _RESIDUAL_VARIANCE_FLOOR).all()
    ):
        return None
    return np.sqrt(ratio_squared)


def _closure_system(psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The periodic Yule-Walker system of ``ρ_m(l)``, unknown ``(m, l)`` at
    ``m·K + l − 1``: ``ρ_m(l) = Σ_j ψ_{m,j} ρ`` of season ``m − min(j, l)`` and lag
    ``|l − j|``, the ``j = l`` term being known (``ρ(0) = 1``)."""
    n_season, depth = psi.shape
    season, lag, term = np.meshgrid(
        np.arange(n_season),
        np.arange(1, depth + 1),
        np.arange(1, depth + 1),
        indexing="ij",
    )
    row = season * depth + lag - 1
    coefficient = psi[season, term - 1]
    known = term == lag
    right_hand_side = np.zeros(n_season * depth)
    right_hand_side[row[known]] = coefficient[known]
    column = (
        (season - np.minimum(term, lag)) % n_season * depth + np.abs(lag - term) - 1
    )
    system = np.eye(n_season * depth)
    np.subtract.at(system, (row[~known], column[~known]), coefficient[~known])
    return system, right_hand_side


def _impulse_response(psi: np.ndarray, ratio: np.ndarray) -> np.ndarray:
    """``G`` of shape ``(term, season, plant)`` over ``_MAX_CYCLES + 1`` cycles,
    the one past the longest ``n_terms`` being what the tail of the last
    candidate is measured on."""
    n_season, _, depth = psi.shape
    terms = np.zeros(((_MAX_CYCLES + 1) * n_season, *ratio.shape))
    terms[0] = ratio
    earlier = (np.arange(n_season)[:, None] - np.arange(1, depth + 1)) % n_season
    for k in range(1, terms.shape[0]):
        reach = min(k, depth)
        lagged = terms[k - np.arange(1, reach + 1), earlier[:, :reach]]
        terms[k] = np.einsum("mvt,mtv->mv", psi[:, :, :reach], lagged)
    return terms


def _cycles_to_fade(terms: np.ndarray) -> np.ndarray:
    """Per plant of *terms*, the fewest whole cycles after which its squared
    response keeps at most ``_TAIL_FRACTION`` of the total in every season;
    0 when none of ``_MAX_CYCLES`` does."""
    n_season, n_plant = terms.shape[1:]
    by_cycle = (terms**2).reshape(_MAX_CYCLES + 1, n_season, n_season, n_plant)
    tail = np.cumsum(by_cycle.sum(axis=1)[::-1], axis=0)[::-1]
    fades = (tail[1:] <= _TAIL_FRACTION * tail[0]).all(axis=1)
    return np.where(fades.any(axis=0), fades.argmax(axis=0) + 1, 0)


def plants_with_response(response: ImpliedResponse) -> np.ndarray:
    return ~np.isnan(response.residual_ratio).any(axis=0)


def has_plant_with_response(response: ImpliedResponse) -> bool:
    """Whether any plant of *response* has a residual ratio and an impulse
    response."""
    return bool(plants_with_response(response).any())


def implied_lagged_covariance(
    model: FittedInflowModel, response: ImpliedResponse, season: int, lag: int
) -> np.ndarray:
    """``Cov(z_{i,t}, z_{j,t−lag})`` of the standardised values for ``t`` in
    *season*, of shape ``(n_hydro, n_hydro)``.

    ``Σ_k G_{i,m}(k + lag) · G_{j,m−lag}(k) · Q_{ij,m−lag−k}``, the sum cut at the
    terms of *response*; the season indices are taken modulo the cycle. With
    ``lag = 0`` the diagonal is the variance, 1 where ``Q_hh = 1``, and the rest the
    spatial correlation the model implies, which is not the declared one when the
    process has dynamics. A plant without a response has NaN in its row and column.

    Raises:
        ValueError: *season* outside the cycle or a negative *lag*.
    """
    n_season = model.cycle_length
    if not 0 <= season < n_season:
        raise ValueError(f"season {season} is outside the cycle of {n_season} seasons")
    if lag < 0:
        raise ValueError(f"lag must not be negative, got {lag}")
    n_terms = max(response.response.shape[2] - lag, 0)
    lead = response.response[season, :, lag : lag + n_terms]
    trail = response.response[(season - lag) % n_season, :, :n_terms]
    entered = (season - lag - np.arange(n_terms)) % n_season
    covariance = np.zeros((model.hydro_ids.size,) * 2)
    for noise_season in np.unique(entered):
        shared = entered == noise_season
        covariance += (lead[:, shared] @ trail[:, shared].T) * (
            model.noise_covariance[noise_season]
        )
    missing = ~plants_with_response(response)
    covariance[missing] = covariance[:, missing] = np.nan
    return covariance


@dataclasses.dataclass(frozen=True)
class _Level:
    entity_type: str
    ids: list[int]
    #: float64, shape ``(n_groups, n_hydro)``; 1 where the plant is in the group.
    members: np.ndarray
    pair_indicator: str | None


@dataclasses.dataclass(frozen=True)
class _GroupMoments:
    #: float64, shape ``(n_groups, cycle_length)``; the mean in m³/s.
    mean: np.ndarray
    #: float64, shape ``(n_groups, cycle_length)``; the standard deviation in m³/s.
    std: np.ndarray
    #: float64, shape ``(cycle_length, n_groups, n_groups)``; the covariance of
    #: the group values at lag 0.
    covariance: np.ndarray
    #: float64, shape ``(max_lag, n_groups, cycle_length)``; the covariance of a
    #: group value with its own value ``lag`` seasons earlier.
    lagged: np.ndarray


def model_side_rows(
    model: FittedInflowModel,
    response: ImpliedResponse,
    *,
    distribution: str,
    context: IndicatorContext,
) -> pl.DataFrame:
    """The ``model`` side of the indicator table, the closed forms of *model*.

    Rows cover every plant of *model*, the buses and the system as sums of the
    ``context.aggregate_ids`` plants *model* holds, season by season, with
    autocorrelation lags ``1..context.max_lag`` and every pair ``i < j`` of
    plants or buses for the correlations. They come back sorted by ``SORT_KEY``
    and validated, with a null ``sample_size`` and no ``dry_spell_*`` row, which
    the model has no formula for. The std, autocorrelation and correlations are
    those of the process *response* implies: the correlation between plants is
    not the declared one when the process has dynamics.

    A value the model cannot give is a row with a ``null_reason``, the first of:

    - a plant, or an aggregate holding it, in ``model.nonperiodic``, then in
      ``response.not_stationary``, then in ``model.inflated``; an aggregate
      takes the first reason among its plants. The first two null every row;
      the last nulls the plant's mean and every std, autocorrelation, negative
      fraction and correlation that holds it, not an aggregate's mean or a
      skewness.
    - ``no_closed_form_lognormal`` under ``lognormal_3p``: skewness, negative
      fraction and correlations, and the std and autocorrelation of buses and
      the system.
    - ``zero_variance`` for the skewness, autocorrelation or correlation of a
      zero std.
    - ``no_closed_form`` for a value that is NaN: a plant, season or lag the
      model has no value for, or a plant whose response is not computable.

    Raises:
        ValueError: when *distribution* is not in ``RESIDUAL_DISTRIBUTIONS``.
    """
    if distribution not in RESIDUAL_DISTRIBUTIONS:
        raise ValueError(
            f"distribution must be one of {RESIDUAL_DISTRIBUTIONS}, got {distribution!r}"
        )
    covariance = np.array(
        [
            [
                implied_lagged_covariance(model, response, season, lag)
                for season in range(model.cycle_length)
            ]
            for lag in range(context.max_lag + 1)
        ]
    )
    plant_rank = _plant_rank(model, response)
    table = pl.concat(
        label_indicator_rows(
            _level_rows(
                level,
                _group_moments(model, covariance, level.members),
                plant_rank,
                distribution,
            ),
            "model",
            "model_fit",
            level.entity_type,
            context,
        )
        for level in _levels(model, context)
    ).sort(list(SORT_KEY), nulls_last=False)
    validate_indicator_table(table)
    return table


def _plant_rank(model: FittedInflowModel, response: ImpliedResponse) -> np.ndarray:
    """The index in :data:`_PLANT_REASONS` of the first reason of each plant,
    :data:`_NO_PLANT_REASON` for none."""
    reasons = (model.nonperiodic, response.not_stationary, model.inflated)
    return np.array(
        [
            next(
                (i for i, plants in enumerate(reasons) if hydro in plants), len(reasons)
            )
            for hydro in model.hydro_ids.tolist()
        ]
    )


def _levels(model: FittedInflowModel, context: IndicatorContext) -> list[_Level]:
    ids = model.hydro_ids.tolist()
    wanted = [i for i, hydro in enumerate(ids) if hydro in context.aggregate_ids]
    by_bus: dict[int, list[int]] = {}
    for i in wanted:
        if ids[i] in context.hydro_bus:
            by_bus.setdefault(context.hydro_bus[ids[i]], []).append(i)
    return [
        _Level("hydro", ids, np.eye(len(ids)), "spatial_correlation"),
        _grouped("bus", by_bus, len(ids), "bus_correlation"),
        _grouped("system", {SYSTEM_GROUP_ID: wanted} if wanted else {}, len(ids), None),
    ]


def _grouped(
    entity_type: str,
    groups: Mapping[int, Sequence[int]],
    n_hydro: int,
    pair_indicator: str | None,
) -> _Level:
    ids = sorted(groups)
    members = np.zeros((len(ids), n_hydro))
    for row, group in enumerate(ids):
        members[row, list(groups[group])] = 1.0
    return _Level(entity_type, ids, members, pair_indicator)


def _group_moments(
    model: FittedInflowModel, covariance: np.ndarray, members: np.ndarray
) -> _GroupMoments:
    """The moments of the sums of *members* from the per-plant *covariance*, of
    shape ``(max_lag + 1, cycle_length, n_hydro, n_hydro)`` in standardised units.

    A group with a plant that has no value is NaN, and the plants without one
    are zeroed out of the products so that ``NaN * 0`` never reaches the others."""
    n_season = model.cycle_length
    by_lag = [
        np.array(
            [
                _group_covariance(
                    members,
                    model.std[season],
                    model.std[(season - lag) % n_season],
                    covariance[lag, season],
                )
                for season in range(n_season)
            ]
        )
        for lag in range(covariance.shape[0])
    ]
    n_group = members.shape[0]
    finite = np.isfinite(model.mean)
    mean = members @ np.where(finite, model.mean, 0.0).T
    mean[(members @ ~finite.T) > 0] = np.nan
    variance = np.diagonal(by_lag[0], axis1=1, axis2=2).T
    return _GroupMoments(
        mean,
        np.sqrt(np.maximum(variance, 0.0)),
        by_lag[0],
        np.array([np.diagonal(c, axis1=1, axis2=2).T for c in by_lag[1:]]).reshape(
            len(by_lag) - 1, n_group, n_season
        ),
    )


def _group_covariance(
    members: np.ndarray, left: np.ndarray, right: np.ndarray, plants: np.ndarray
) -> np.ndarray:
    """``Σ_{i∈g, j∈h} left_i · right_j · plants_ij`` for every pair of groups."""
    usable = ~np.isnan(np.diagonal(plants))
    ok_left, ok_right = usable & np.isfinite(left), usable & np.isfinite(right)
    covariance = (
        (members * np.where(ok_left, left, 0.0))
        @ np.where(np.isnan(plants), 0.0, plants)
        @ (members * np.where(ok_right, right, 0.0)).T
    )
    covariance[(members @ ~ok_left) > 0, :] = np.nan
    covariance[:, (members @ ~ok_right) > 0] = np.nan
    return covariance


def _blocking(
    indicator: str, entity_type: str, distribution: str
) -> tuple[str | None, ...]:
    """The null reason of *indicator* for each rank of :func:`_plant_rank`."""
    inflated = indicator in _INFLATED_NULL or (
        indicator == "mean" and entity_type == "hydro"
    )
    lognormal = distribution == _LOGNORMAL and (
        indicator in _LOGNORMAL_NULL
        or (entity_type != "hydro" and indicator in _AGGREGATE_LOGNORMAL_NULL)
    )
    by_distribution = "no_closed_form_lognormal" if lognormal else None
    return (
        _PLANT_REASONS[0],
        _PLANT_REASONS[1],
        _PLANT_REASONS[2] if inflated else by_distribution,
        by_distribution,
    )


def _level_rows(
    level: _Level, moments: _GroupMoments, plant_rank: np.ndarray, distribution: str
) -> pl.DataFrame:
    rank = np.where(level.members > 0, plant_rank, _NO_PLANT_REASON).min(axis=1)
    blocking = functools.partial(
        _blocking, entity_type=level.entity_type, distribution=distribution
    )
    return kernel_frame(
        itertools.chain(
            _moment_rows(level.ids, moments, rank, blocking),
            _autocorrelation_rows(level.ids, moments, rank, blocking),
            _pair_rows(level, moments, rank, blocking),
        )
    )


def _moment_rows(
    ids: list[int],
    moments: _GroupMoments,
    rank: np.ndarray,
    blocking: Callable[[str], tuple[str | None, ...]],
) -> Iterator[dict[str, object]]:
    mean, std = moments.mean, moments.std
    keys = [{"entity_id": ids[g], "season_id": s} for g, s in np.ndindex(std.shape)]
    cell_rank = np.broadcast_to(rank[:, None], std.shape)
    degenerate = std == 0
    unmeasured = np.zeros(std.shape, dtype=bool)
    for indicator, value, zero in (
        ("mean", mean, unmeasured),
        ("std", std, unmeasured),
        ("skewness", np.where(np.isnan(std), np.nan, 0.0), degenerate),
        ("negative_fraction", _negative_fraction(mean, std), unmeasured),
    ):
        yield from _outcomes(
            indicator, blocking(indicator), cell_rank, value, zero, keys
        )


def _negative_fraction(mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """``Φ(−mean/std)``; a zero std is the constant *mean*, negative or not."""
    degenerate = std == 0
    z = -mean / np.where(degenerate, 1.0, std)
    cdf = 0.5 * (1 + np.vectorize(math.erf, otypes=[np.float64])(z / math.sqrt(2)))
    return np.where(degenerate, (mean < 0).astype(np.float64), cdf)


def _autocorrelation_rows(
    ids: list[int],
    moments: _GroupMoments,
    rank: np.ndarray,
    blocking: Callable[[str], tuple[str | None, ...]],
) -> Iterator[dict[str, object]]:
    std = moments.std
    n_lag, n_group, n_season = moments.lagged.shape
    seasons = np.arange(n_season)
    earlier = np.array(
        [std[:, (seasons - lag) % n_season] for lag in range(1, n_lag + 1)]
    ).reshape(n_lag, n_group, n_season)
    zero = (std == 0) | (earlier == 0)
    value = moments.lagged / np.where(zero, 1.0, std * earlier)
    keys = (
        {"entity_id": ids[g], "season_id": s, "lag": lag + 1}
        for lag, g, s in np.ndindex(value.shape)
    )
    yield from _outcomes(
        "autocorrelation",
        blocking("autocorrelation"),
        np.broadcast_to(rank[None, :, None], value.shape),
        value,
        zero,
        keys,
    )


def _pair_rows(
    level: _Level,
    moments: _GroupMoments,
    rank: np.ndarray,
    blocking: Callable[[str], tuple[str | None, ...]],
) -> Iterator[dict[str, object]]:
    if level.pair_indicator is None:
        return
    first, second = np.triu_indices(len(level.ids), 1)
    left, right = moments.std[first].T, moments.std[second].T
    zero = (left == 0) | (right == 0)
    value = moments.covariance[:, first, second] / np.where(zero, 1.0, left * right)
    keys = (
        {
            "entity_id": level.ids[first[p]],
            "peer_entity_id": level.ids[second[p]],
            "season_id": s,
        }
        for s, p in np.ndindex(value.shape)
    )
    yield from _outcomes(
        level.pair_indicator,
        blocking(level.pair_indicator),
        np.broadcast_to(np.minimum(rank[first], rank[second]), value.shape),
        value,
        zero,
        keys,
    )


def _outcomes(
    indicator: str,
    blocking: Sequence[str | None],
    rank: np.ndarray,
    value: np.ndarray,
    zero: np.ndarray,
    keys: Iterable[Mapping[str, int]],
) -> Iterator[dict[str, object]]:
    """Kernel rows of *value*, cell by cell in the order of *keys*; *blocking*
    gives the reason for each rank and *zero* marks a zero std."""
    for key, r, v, z in zip(
        keys,
        rank.ravel().tolist(),
        value.ravel().tolist(),
        zero.ravel().tolist(),
        strict=True,
    ):
        reason = blocking[r] or (
            "zero_variance" if z else "no_closed_form" if math.isnan(v) else None
        )
        yield {
            "indicator": indicator,
            **key,
            "value": None if reason else v,
            "null_reason": reason,
        }
