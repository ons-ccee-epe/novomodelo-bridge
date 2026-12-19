"""The burn-in of the synthetic side: how many season occurrences the initial
state of the simulation is left out for.

:func:`choose_burn_in` picks the rule, from the seeded initial state when it is
readable, and the tolerances. :func:`plant_burn_in_occurrences` judges each plant
on its own and :func:`group_burn_in_occurrences` each bus or the SIN on its own
sum; :func:`entity_starts` gathers them into the start of every series.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal, NamedTuple

import numpy as np
import polars as pl

from novomodelo_bridge.novomodelo.inflow_indicator_table import SYSTEM_GROUP_ID
from novomodelo_bridge.novomodelo.inflow_model_moments import (
    FittedInflowModel,
    ImpliedResponse,
    plants_with_response,
)

_BURN_IN_VARIANCE_TOLERANCE = 0.05


@dataclasses.dataclass(frozen=True)
class BurnInTolerances:
    """The tolerances the warm-up is judged by, from :func:`burn_in_tolerances`."""

    #: On the amplitude of the response left after the warm-up, relative to the
    #: whole.
    amplitude: float
    #: On the mean of the conditional distribution left by the initial state, in
    #: standard deviations.
    mean: float
    #: On the variance of the conditional distribution, relative.
    variance: float


def burn_in_tolerances(n_eff: float) -> BurnInTolerances:
    """The warm-up tolerances for *n_eff* effective synthetic scenarios.

    The mean one is the standard error ``1/√n_eff``; the amplitude one is that
    over ``z_max = 2``, so the bias the initial state leaves in a mean stays
    within about one standard error for ``|z₀| ≤ 2``.

    Raises:
        ValueError: *n_eff* not positive or not finite.
    """
    if not (math.isfinite(n_eff) and n_eff > 0):
        raise ValueError(f"n_eff must be positive and finite, got {n_eff}")
    root = math.sqrt(n_eff)
    return BurnInTolerances(1 / (2 * root), 1 / root, _BURN_IN_VARIANCE_TOLERANCE)


def _tail_variance_shares(
    model: FittedInflowModel, response: ImpliedResponse
) -> np.ndarray:
    """Per plant, shape ``(n_hydro, n_terms + 1)``: entry ``[h, k]`` is the largest,
    over seasons, share of the variance that terms ``k`` onwards carry,
    ``Σ_{j≥k} G²·Q_hh / Σ_j G²·Q_hh``, ``Q_hh`` of the season the innovation
    entered. NaN for a plant without a response; 0 at ``k = n_terms``."""
    has_response = plants_with_response(response)
    n_season, n_terms = model.cycle_length, response.response.shape[2]
    noise_variance = np.diagonal(model.noise_covariance, axis1=1, axis2=2)
    entered = (np.arange(n_season)[:, None] - np.arange(n_terms)) % n_season
    terms = response.response[:, has_response] ** 2 * np.moveaxis(
        noise_variance[:, has_response][entered], 1, 2
    )
    tail = np.zeros((*terms.shape[:2], n_terms + 1))
    tail[..., :n_terms] = terms[..., ::-1].cumsum(axis=2)[..., ::-1]
    shares = np.full((model.hydro_ids.size, n_terms + 1), np.nan)
    shares[has_response] = (tail / tail[..., :1]).max(axis=0)
    return shares


def _first_passing(
    model: FittedInflowModel,
    response: ImpliedResponse,
    passes: np.ndarray,
    candidates: np.ndarray,
    cap: int,
) -> np.ndarray:
    """The burn-in of each plant of *model*, shape ``(n_hydro,)``.

    A plant with a response and dynamics takes the first of *candidates* its row of
    *passes* holds, *cap* when none; one with a response and no dynamics takes 0,
    and one without a response two cycles.
    """
    first = np.where(passes.any(axis=1), candidates[passes.argmax(axis=1)], cap)
    has_dynamics = model.psi.any(axis=(0, 2))
    return np.where(
        plants_with_response(response),
        np.where(has_dynamics, first, 0),
        2 * model.cycle_length,
    )


def _amplitude_candidates(cycle_length: int, n_terms: int) -> tuple[np.ndarray, int]:
    """Cycle multiples from one cycle to *n_terms*, and the cap when none passes."""
    candidates = np.arange(cycle_length, n_terms + 1, cycle_length, dtype=np.int64)
    return candidates, n_terms


def _conditional_mean_candidates(
    cycle_length: int, horizon: int
) -> tuple[np.ndarray, int]:
    """Cycle multiples from 0 below *horizon*, and the cap when none passes."""
    candidates = np.arange(0, horizon, cycle_length, dtype=np.int64)
    return candidates, candidates.size * cycle_length


def _amplitude_burn_ins(
    model: FittedInflowModel, response: ImpliedResponse, tolerance: float
) -> np.ndarray:
    shares = _tail_variance_shares(model, response)
    candidates, cap = _amplitude_candidates(model.cycle_length, shares.shape[1] - 1)
    passes = np.sqrt(shares[:, candidates]) <= tolerance
    return _first_passing(model, response, passes, candidates, cap)


def amplitude_burn_in_occurrences(
    model: FittedInflowModel, response: ImpliedResponse, tolerance: float
) -> int:
    """The fewest occurrences, whole cycles, after which the amplitude of the
    response left, ``√`` of the tail variance share, is at most *tolerance* for
    every plant with a response.

    0 when no such plant has dynamics. The value may exceed the simulation
    horizon; comparing the two is the caller's.

    Raises:
        ValueError: *tolerance* not positive.
    """
    if not tolerance > 0:
        raise ValueError(f"tolerance must be positive, got {tolerance}")
    burn_ins = _amplitude_burn_ins(model, response, tolerance)
    return int(burn_ins[plants_with_response(response)].max(initial=0))


@dataclasses.dataclass(frozen=True)
class BurnIn:
    """The warm-up :func:`choose_burn_in` picked."""

    #: Occurrences dropped from the comparison: a multiple of the cycle length,
    #: possibly beyond the horizon.
    occurrences: int
    rule: Literal["conditional_mean", "amplitude", "default_two_cycles", "none"]
    #: ``None`` without a fitted model.
    tolerances: BurnInTolerances | None

    @property
    def scope(self) -> Literal["entity", "global"]:
        """``entity`` when the rule judges each entity on its own, ``global`` when
        one value stands for all."""
        return "entity" if self.rule in ("conditional_mean", "amplitude") else "global"


def _check_burn_in_position(
    first_season_id: int, horizon: int, cycle_length: int
) -> None:
    if cycle_length <= 0:
        raise ValueError(f"cycle_length must be positive, got {cycle_length}")
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    if not 0 <= first_season_id < cycle_length:
        raise ValueError(
            f"first_season_id {first_season_id} is outside the cycle of "
            f"{cycle_length} seasons"
        )


def _standardized_lags(
    model: FittedInflowModel, seeded_lags: pl.DataFrame, first_season_id: int
) -> np.ndarray:
    """The seeded lags as ``z`` of shape ``(K, n_hydro)``, row ``lag_index``.

    ``lag_index`` ``i`` is the value ``i + 1`` periods before the first stage, so
    it is standardised by the season before ``first_season_id``, ``i`` seasons
    further back; ``first_season_id`` itself is the wrong season. A season with no
    finite mean or a positive finite std in *model* gives 0, and so does every
    lag the frame does not hold.
    """
    n_lag = model.psi.shape[2]
    lags = seeded_lags.filter(
        pl.col("lag_index") < n_lag, pl.col("hydro_id").is_in(model.hydro_ids.tolist())
    )
    lag = lags["lag_index"].to_numpy()
    hydro = np.searchsorted(model.hydro_ids, lags["hydro_id"].to_numpy())
    season = (first_season_id - 1 - lag) % model.cycle_length
    mean, std = model.mean[season, hydro], model.std[season, hydro]
    usable = np.isfinite(mean) & np.isfinite(std) & (std > 0)
    z = np.zeros((n_lag, model.hydro_ids.size))
    z[lag[usable], hydro[usable]] = (
        (lags["inflow_m3s"].to_numpy() - mean) / np.where(usable, std, 1.0)
    )[usable]
    return z


def _conditional_mean_path(
    model: FittedInflowModel,
    response: ImpliedResponse,
    seeded_lags: pl.DataFrame,
    first_season_id: int,
    horizon: int,
) -> np.ndarray:
    """The recursion of :func:`conditional_mean_burn_in_occurrences` for
    ``t = 0 .. horizon - 1`` from season *first_season_id*, shape
    ``(horizon, n_hydro)``, started from the standardised *seeded_lags*. NaN for a
    plant without a response."""
    active = plants_with_response(response)
    psi = model.psi[:, active]
    n_season, n_lag = model.cycle_length, model.psi.shape[2]
    path = np.zeros((n_lag + horizon, psi.shape[1]))
    path[:n_lag] = _standardized_lags(model, seeded_lags, first_season_id)[::-1, active]
    for t in range(horizon):
        path[n_lag + t] = np.einsum(
            "hk,kh->h",
            psi[(first_season_id + t) % n_season],
            path[t : n_lag + t][::-1],
        )
    expected = np.full((horizon, model.hydro_ids.size), np.nan)
    expected[:, active] = path[n_lag:]
    return expected


def _conditional_mean_burn_ins(
    model: FittedInflowModel,
    response: ImpliedResponse,
    seeded_lags: pl.DataFrame,
    first_season_id: int,
    horizon: int,
    tolerances: BurnInTolerances,
) -> np.ndarray:
    path = _conditional_mean_path(
        model, response, seeded_lags, first_season_id, horizon
    )
    peak_from = np.maximum.accumulate(np.abs(path[::-1]), axis=0)[::-1]
    shares = _tail_variance_shares(model, response)
    candidates, cap = _conditional_mean_candidates(model.cycle_length, horizon)
    passes = (peak_from[candidates] <= tolerances.mean).T & (
        shares[:, np.minimum(candidates, shares.shape[1] - 1)] <= tolerances.variance
    )
    return _first_passing(model, response, passes, candidates, cap)


def conditional_mean_burn_in_occurrences(
    model: FittedInflowModel,
    response: ImpliedResponse,
    seeded_lags: pl.DataFrame,
    first_season_id: int,
    horizon: int,
    tolerances: BurnInTolerances,
) -> int:
    """The fewest occurrences, whole cycles, after which the initial state of the
    simulation no longer shows in the synthetic side.

    The conditional mean of the standardised value of every plant with a
    response follows ``E[z_t] = Σ_τ ψ*ᵉᶠᶠ[m_t, τ-1] · E[z_{t-τ}]`` from the
    standardised *seeded_lags* (columns ``hydro_id``, ``lag_index`` and
    ``inflow_m3s``, as :func:`read_seeded_inflow_lags` returns them), for the
    occurrences ``t = 0 .. horizon - 1`` from season *first_season_id*. The result
    is the first multiple of the cycle length ``k`` from which ``|E[z_t]|`` stays
    within ``tolerances.mean`` for every ``t >= k`` and the tail variance share
    from ``k`` on is within ``tolerances.variance``, or the first multiple at or
    beyond *horizon* when none below it is.

    A plant of *model* with no row for a lag below the model's lag depth ``K``
    takes ``z = 0`` there: an unwritten lag carries no state. A plant outside
    *model* and a ``lag_index`` of ``K`` or more are ignored. 0 when no plant has
    a response with dynamics, as for :func:`amplitude_burn_in_occurrences`: the
    tail variance share of a model without them is 1 only at ``k = 0``, which would
    otherwise cost every such model a cycle.

    Raises:
        ValueError: *horizon* not positive or *first_season_id* outside the cycle.
    """
    _check_burn_in_position(first_season_id, horizon, model.cycle_length)
    burn_ins = _conditional_mean_burn_ins(
        model, response, seeded_lags, first_season_id, horizon, tolerances
    )
    return int(burn_ins[plants_with_response(response)].max(initial=0))


def plant_burn_in_occurrences(
    model: FittedInflowModel,
    response: ImpliedResponse,
    hydro_ids: Iterable[int],
    seeded_lags: pl.DataFrame | None,
    first_season_id: int,
    horizon: int,
    tolerances: BurnInTolerances,
) -> np.ndarray:
    """The warm-up of each plant of *hydro_ids* judged on its own, int64 and aligned
    with *hydro_ids*: a multiple of the cycle length that may exceed *horizon*.

    - a plant outside *model* or without a response (not stationary, not
      computable): two cycles;
    - a plant with a response and no dynamics, every coefficient zero: 0;
    - any other plant: with non-empty *seeded_lags*, the rule of
      :func:`conditional_mean_burn_in_occurrences` on its own conditional mean and
      tail variance share; with *seeded_lags* ``None`` or empty, the rule of
      :func:`amplitude_burn_in_occurrences` at ``tolerances.amplitude`` on its own
      tail variance share.

    Raises:
        ValueError: *horizon* not positive or *first_season_id* outside the cycle.
    """
    _check_burn_in_position(first_season_id, horizon, model.cycle_length)
    if seeded_lags is None or seeded_lags.is_empty():
        burn_ins = _amplitude_burn_ins(model, response, tolerances.amplitude)
    else:
        burn_ins = _conditional_mean_burn_ins(
            model, response, seeded_lags, first_season_id, horizon, tolerances
        )
    by_id = dict(zip(model.hydro_ids.tolist(), burn_ins.tolist(), strict=True))
    return np.array(
        [by_id.get(int(h), 2 * model.cycle_length) for h in hydro_ids], dtype=np.int64
    )


def _group_tail_terms(
    model: FittedInflowModel,
    response: ImpliedResponse,
    groups: Mapping[int, Sequence[int]],
) -> dict[int, np.ndarray]:
    """``T_g[m, j] = aᵀ·Q_{(m−j) mod c}·a`` per group, ``a = M_g ∘ σ_m ∘ G_m(j)``,
    of shape ``(cycle_length, n_terms)`` in (m³/s)². A member without a response, or
    whose std is not finite in season ``m``, is zeroed out of ``a`` there."""
    n_season, n_terms = model.cycle_length, response.response.shape[2]
    has_response = plants_with_response(response)
    members = {
        group: np.flatnonzero(np.isin(model.hydro_ids, list(ids)) & has_response)
        for group, ids in groups.items()
    }
    terms = {group: np.zeros((n_season, n_terms)) for group in groups}
    entered = (np.arange(n_season)[:, None] - np.arange(n_terms)) % n_season
    for season in range(n_season):
        std = model.std[season]
        scaled = np.where(
            (has_response & np.isfinite(std))[:, None],
            std[:, None] * response.response[season],
            0.0,
        )
        for noise_season in range(n_season):
            columns = np.flatnonzero(entered[season] == noise_season)
            for group, rows in members.items():
                weighted = scaled[np.ix_(rows, columns)]
                covariance = model.noise_covariance[noise_season][np.ix_(rows, rows)]
                terms[group][season, columns] = (
                    (covariance @ weighted) * weighted
                ).sum(axis=0)
    return terms


def group_burn_in_occurrences(
    model: FittedInflowModel,
    response: ImpliedResponse,
    groups: Mapping[int, Sequence[int]],
    seeded_lags: pl.DataFrame | None,
    first_season_id: int,
    horizon: int,
    tolerances: BurnInTolerances,
) -> dict[int, int]:
    """The warm-up of each group of *groups*, group id to member hydro ids, judged on
    the sum of its members: a multiple of the cycle length that may exceed *horizon*.

    The term ``j`` of season ``m`` is ``T_g[m, j]`` in (m³/s)², as
    :func:`_group_tail_terms` defines it, ``V_g[m] = Σ_j T_g[m, j]`` is the variance
    of the sum, and ``S_g(k) = max_m Σ_{j≥k} T_g[m, j] / V_g[m]`` is the tail variance
    share from ``k``. The bias of the sum at occurrence ``t`` is ``b_g(t) = Σ_{h∈g}
    σ_{h,m_t}·E[z_{h,t}] / √V_g[m_t]``, ``E[z]`` as in
    :func:`conditional_mean_burn_in_occurrences` and ``m_t`` the season of ``t``. A
    member whose std is not finite in a season is left out of ``V_g``, ``b_g`` and
    ``S_g`` there, and a season of zero variance has share 0 and bias 0.

    - with *seeded_lags* ``None`` or empty: the first multiple of the cycle length
      from one cycle on with ``√S_g(k) <= tolerances.amplitude``;
    - otherwise: the first multiple of the cycle length below *horizon* with
      ``|b_g(t)| <= tolerances.mean`` for every ``t >= k`` and ``S_g(k) <=
      tolerances.variance``, or the first multiple at or beyond *horizon*;
    - 0 when no member with a response has dynamics;
    - a member outside *model* or without a response is left out and floors the
      group at two cycles, which is all a group with no such member gets.

    Raises:
        ValueError: *horizon* not positive, *first_season_id* outside the cycle, or a
            group with no member.
    """
    _check_burn_in_position(first_season_id, horizon, model.cycle_length)
    for group, ids in groups.items():
        if not ids:
            raise ValueError(f"group {group} has no member")
    n_season, n_terms = model.cycle_length, response.response.shape[2]
    has_response = plants_with_response(response)
    seasons = (first_season_id + np.arange(horizon)) % n_season
    if seeded_lags is None or seeded_lags.is_empty():
        candidates, cap = _amplitude_candidates(n_season, n_terms)
        weighted = None
    else:
        candidates, cap = _conditional_mean_candidates(n_season, horizon)
        weighted = np.where(
            (has_response & np.isfinite(model.std))[seasons],
            model.std[seasons]
            * _conditional_mean_path(
                model, response, seeded_lags, first_season_id, horizon
            ),
            0.0,
        )
    burn_ins: dict[int, int] = {}
    for group, terms in _group_tail_terms(model, response, groups).items():
        ids = list(groups[group])
        in_group = np.isin(model.hydro_ids, ids)
        tail = np.zeros((n_season, n_terms + 1))
        tail[:, :n_terms] = terms[:, ::-1].cumsum(axis=1)[:, ::-1]
        variance = tail[:, :1]
        shares = np.divide(
            tail, variance, out=np.zeros_like(tail), where=variance > 0
        ).max(axis=0)
        reached = shares[np.minimum(candidates, n_terms)]
        if weighted is None:
            passes = np.sqrt(reached) <= tolerances.amplitude
        else:
            spread = np.sqrt(variance[seasons, 0].clip(0.0))
            bias = np.divide(
                weighted[:, in_group].sum(axis=1),
                spread,
                out=np.zeros(horizon),
                where=spread > 0,
            )
            peak_from = np.maximum.accumulate(np.abs(bias)[::-1])[::-1]
            passes = (peak_from[candidates] <= tolerances.mean) & (
                reached <= tolerances.variance
            )
        first = int(candidates[passes.argmax()]) if passes.any() else cap
        has_dynamics = model.psi[:, in_group & has_response].any()
        burn_in = first if has_dynamics else 0
        left_out = not np.isin(ids, model.hydro_ids[has_response]).all()
        burn_ins[group] = max(burn_in, 2 * n_season) if left_out else burn_in
    return burn_ins


def choose_burn_in(
    model: FittedInflowModel | None,
    response: ImpliedResponse | None,
    seeded_lags: pl.DataFrame | None,
    first_season_id: int,
    horizon: int,
    cycle_length: int,
    n_eff: float,
    comparison_valid: bool,
) -> BurnIn:
    """The warm-up of the synthetic side and the rule that gave it.

    - *comparison_valid* false: ``none``, 0. Nothing else is read.
    - no *model*: ``default_two_cycles``, two cycles.
    - non-empty *seeded_lags*: ``conditional_mean``, from
      :func:`conditional_mean_burn_in_occurrences`.
    - otherwise: ``amplitude``, from :func:`amplitude_burn_in_occurrences`.

    Whether the result exceeds *horizon*, and a seed that could not be read, are the
    caller's to report. *cycle_length* is the caller's because *model* may be
    missing.

    Raises:
        ValueError: *horizon* or *cycle_length* not positive, *first_season_id*
            outside the cycle, *cycle_length* different from the model's, a
            *model* without its *response*, or *n_eff* not positive and finite.
    """
    if not comparison_valid:
        return BurnIn(0, "none", None)
    _check_burn_in_position(first_season_id, horizon, cycle_length)
    if model is None:
        return BurnIn(2 * cycle_length, "default_two_cycles", None)
    if response is None:
        raise ValueError("response is required with a fitted model")
    if cycle_length != model.cycle_length:
        raise ValueError(
            f"cycle_length {cycle_length} differs from the model's {model.cycle_length}"
        )
    tolerances = burn_in_tolerances(n_eff)
    if seeded_lags is None or seeded_lags.is_empty():
        amplitude = amplitude_burn_in_occurrences(model, response, tolerances.amplitude)
        return BurnIn(amplitude, "amplitude", tolerances)
    conditional_mean = conditional_mean_burn_in_occurrences(
        model, response, seeded_lags, first_season_id, horizon, tolerances
    )
    return BurnIn(conditional_mean, "conditional_mean", tolerances)


class EntityStarts(NamedTuple):
    """The burn-in of each plant, bus and the SIN of the synthetic set under a
    per-entity rule, by level (``hydro``, ``bus``, ``system``) and entity id."""

    #: Occurrences the rule gives, possibly beyond the horizon.
    occurrences: dict[str, dict[int, int]]
    #: The compare start the kernels take: the occurrences, or the horizon for
    #: an entity left with less than one cycle.
    starts: dict[str, dict[int, int]]

    def windows(self, horizon: int) -> dict[str, dict[int, int | None]]:
        """The historical dry-spell window of each entity: the occurrences its
        synthetic side keeps, ``None`` when there are none."""
        return {
            level: {
                entity: horizon - k if k < horizon else None
                for entity, k in by_entity.items()
            }
            for level, by_entity in self.occurrences.items()
        }

    def blank(self, horizon: int) -> dict[str, frozenset[int]]:
        """The ids of each level left with less than one cycle to compare."""
        return {
            level: frozenset(
                entity for entity, start in by_entity.items() if start >= horizon
            )
            for level, by_entity in self.starts.items()
        }

    def max_lag(self, cap: int, horizon: int) -> int:
        """The deepest lag worth computing: *cap*, limited by the compared
        occurrences of the entity that starts first among those with a one-cycle
        window."""
        blank = self.blank(horizon)
        windowed = [
            start
            for level, by_entity in self.starts.items()
            for entity, start in by_entity.items()
            if entity not in blank[level]
        ]
        return min(cap, horizon - min(windowed) - 1) if windowed else cap


def entity_starts(
    model: FittedInflowModel,
    response: ImpliedResponse,
    plants: Sequence[int],
    aggregate_ids: frozenset[int],
    hydro_bus: Mapping[int, int],
    seeded_lags: pl.DataFrame | None,
    first_season_id: int,
    horizon: int,
    tolerances: BurnInTolerances,
) -> EntityStarts:
    """The :class:`EntityStarts` of the synthetic set of *plants* under a
    per-entity rule.

    The bus and SIN groups hold the *aggregate_ids* plants, as the series do.
    """
    buses: dict[int, list[int]] = {}
    for hydro_id in sorted(aggregate_ids):
        if hydro_id in hydro_bus:
            buses.setdefault(hydro_bus[hydro_id], []).append(hydro_id)
    system = {SYSTEM_GROUP_ID: sorted(aggregate_ids)} if aggregate_ids else {}
    plant_burn_ins = plant_burn_in_occurrences(
        model, response, plants, seeded_lags, first_season_id, horizon, tolerances
    )
    occurrences = {
        "hydro": dict(zip(plants, plant_burn_ins.tolist(), strict=True)),
        "bus": group_burn_in_occurrences(
            model, response, buses, seeded_lags, first_season_id, horizon, tolerances
        ),
        "system": (
            group_burn_in_occurrences(
                model,
                response,
                system,
                seeded_lags,
                first_season_id,
                horizon,
                tolerances,
            )
            if system
            else {}
        ),
    }
    return EntityStarts(
        occurrences,
        {
            level: {
                entity: k if horizon - k >= model.cycle_length else horizon
                for entity, k in by_entity.items()
            }
            for level, by_entity in occurrences.items()
        },
    )
