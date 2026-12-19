"""Shared builders of the inflow-quality tests: scenario set, fitted model, context."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from novomodelo_bridge.novomodelo.inflow_indicator_table import IndicatorContext
from novomodelo_bridge.novomodelo.inflow_model_moments import FittedInflowModel
from novomodelo_bridge.novomodelo.inflow_scenario_set import InflowScenarioSet


def scenario_set(
    values: npt.ArrayLike,
    *,
    origin: str = "simulation",
    season_ids: npt.ArrayLike | None = None,
    entity_ids: npt.ArrayLike | None = None,
    cycle_length: int = 12,
    weights: npt.ArrayLike | None = None,
    compare_start: int | npt.ArrayLike = 0,
) -> InflowScenarioSet:
    """A set of *values* from season 0 on, its entities numbered from 1."""
    _, n_occurrences, n_entities = np.shape(values)
    return InflowScenarioSet.build(
        origin,
        values,
        np.arange(n_occurrences) % cycle_length if season_ids is None else season_ids,
        np.arange(n_entities) + 1 if entity_ids is None else entity_ids,
        cycle_length,
        weights,
        compare_start,
    )


def fitted_model(
    psi: np.ndarray,
    *,
    hydro_ids: Sequence[int] | None = None,
    mean: npt.ArrayLike = 0.0,
    std: npt.ArrayLike = 1.0,
    noise: npt.ArrayLike | None = None,
    nonperiodic: frozenset[int] = frozenset(),
    inflated: frozenset[int] = frozenset(),
) -> FittedInflowModel:
    """A model with the coefficients *psi*, shape ``(cycle, n_hydro, lags)``.

    The other arrays broadcast over the seasons; *noise* is the identity by default.
    """
    cycle, n_hydro, _ = psi.shape

    def per_season(values: npt.ArrayLike, *shape: int) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        return np.broadcast_to(array, (cycle, *shape)).copy()

    return FittedInflowModel(
        np.arange(1, n_hydro + 1) if hydro_ids is None else np.array(hydro_ids),
        cycle,
        per_season(mean, n_hydro),
        per_season(std, n_hydro),
        psi.copy(),
        per_season(np.eye(n_hydro) if noise is None else noise, n_hydro, n_hydro),
        nonperiodic,
        inflated,
    )


def indicator_context(**changes: object) -> IndicatorContext:
    """Plants 1 and 2 on bus 10 and plant 3 on bus 20, in a monthly cycle."""
    context = IndicatorContext(
        hydro_names={1: "Alpha", 2: "Beta", 3: "Gamma"},
        bus_names={10: "North", 20: "South"},
        season_labels={season: f"S{season:02d}" for season in range(12)},
        hydro_bus={1: 10, 2: 10, 3: 20},
        aggregate_ids=frozenset({1, 2, 3}),
        max_lag=2,
        dry_spell_window=None,
        dry_spell_start_season=0,
    )
    return dataclasses.replace(context, **changes)
