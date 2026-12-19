"""Weighted inflow scenarios, the one input of every inflow-quality indicator.

Values are natural incremental inflow in m³/s, laid out as a dense cube
``[trajectory, occurrence, entity]``: the synthetic side, the historical side
and any other origin differ only in the reader that builds the set.

- Trajectories are in ascending ``scenario_id`` order, occurrences in
  chronological order and entities in ascending id order; the historical record
  is a single trajectory of weight 1.
- ``NaN`` marks a cell with no observation; there is no separate mask.
- Every occurrence is kept: those before an entity's ``compare_start`` are
  context only, so the lag partner of a compared occurrence is still available.
- A statistic renormalises the trajectory weights over the valid cells of each
  group it takes, with :func:`normalized_weights`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable

import numpy as np
import numpy.typing as npt


@dataclasses.dataclass(frozen=True)
class InflowScenarioSet:
    """A cube of inflow values with its weights, built by :meth:`build`."""

    #: Where the values come from, a value of ``ORIGINS_BY_SIDE``.
    origin: str
    #: float64, shape ``(n_trajectories, n_occurrences, n_entities)``.
    values: np.ndarray
    #: int64, shape ``(n_occurrences,)``; the case's season of each occurrence.
    season_ids: np.ndarray
    #: int64, shape ``(n_entities,)``, strictly increasing.
    entity_ids: np.ndarray
    #: float64, shape ``(n_trajectories,)``, summing to 1.
    weights: np.ndarray
    #: Seasons in the cycle: 12 for a monthly case.
    cycle_length: int
    #: int64, shape ``(n_entities,)``, read-only; index of each entity's first
    #: compared occurrence, the ones before it are context.
    compare_start: np.ndarray

    @classmethod
    def build(
        cls,
        origin: str,
        values: npt.ArrayLike,
        season_ids: npt.ArrayLike,
        entity_ids: npt.ArrayLike,
        cycle_length: int,
        weights: npt.ArrayLike | None = None,
        compare_start: int | npt.ArrayLike = 0,
    ) -> InflowScenarioSet:
        """Validate the inputs and freeze copies of them as a set.

        Weights default to uniform and are divided by their sum. An int
        *compare_start* applies to every entity.

        Raises:
            ValueError: naming the field, when an input breaks the layout.
        """
        cube = np.array(values, dtype=np.float64)
        seasons = np.array(season_ids, dtype=np.int64)
        entities = np.array(entity_ids, dtype=np.int64)
        if not origin:
            raise ValueError("origin must not be empty")
        if cube.ndim != 3:
            raise ValueError(
                f"values must have shape (trajectory, occurrence, entity), got {cube.shape}"
            )
        n_trajectories, n_occurrences, n_entities = cube.shape
        if np.isinf(cube).any():
            raise ValueError("values must not hold infinity; a missing cell is NaN")
        if seasons.shape != (n_occurrences,):
            raise ValueError(
                f"season_ids must have shape ({n_occurrences},), got {seasons.shape}"
            )
        if cycle_length < 1:
            raise ValueError(f"cycle_length must be at least 1, got {cycle_length}")
        if ((seasons < 0) | (seasons >= cycle_length)).any():
            raise ValueError(f"season_ids must lie in [0, {cycle_length})")
        if entities.shape != (n_entities,):
            raise ValueError(
                f"entity_ids must have shape ({n_entities},), got {entities.shape}"
            )
        if (np.diff(entities) <= 0).any():
            raise ValueError("entity_ids must be strictly increasing")
        starts = _compare_starts(compare_start, n_occurrences, n_entities)
        weight = (
            np.ones(n_trajectories)
            if weights is None
            else np.array(weights, dtype=np.float64)
        )
        if weight.shape != (n_trajectories,):
            raise ValueError(
                f"weights must have shape ({n_trajectories},), got {weight.shape}"
            )
        if not np.isfinite(weight).all() or (weight < 0).any():
            raise ValueError("weights must be finite and not negative")
        total = weight.sum()
        if total <= 0:
            raise ValueError("weights must sum to a positive value")
        weight = weight / total
        for array in (cube, seasons, entities, weight):
            array.flags.writeable = False
        return cls(origin, cube, seasons, entities, weight, cycle_length, starts)

    def with_compare_start(self, start: int | npt.ArrayLike) -> InflowScenarioSet:
        """The same occurrences with the compared ones starting at *start*.

        An int applies to every entity. The result shares every array of the
        set but ``compare_start``.

        Raises:
            ValueError: naming ``compare_start``, when *start* breaks the layout.
        """
        starts = _compare_starts(start, self.values.shape[1], len(self.entity_ids))
        return dataclasses.replace(self, compare_start=starts)

    def select_entities(self, ids: Iterable[int]) -> InflowScenarioSet:
        """Only the entities *ids*, in ascending id order.

        The set itself when *ids* are all its entities, else a set that shares
        ``season_ids`` and ``weights`` with it.

        Raises:
            ValueError: when an id is not in ``entity_ids``.
        """
        wanted = np.unique(np.fromiter(ids, dtype=np.int64))
        missing = np.setdiff1d(wanted, self.entity_ids)
        if missing.size:
            raise ValueError(f"entity_ids not in the set: {missing.tolist()}")
        if wanted.size == self.entity_ids.size:
            return self
        columns = np.searchsorted(self.entity_ids, wanted)
        values = self.values[:, :, columns]
        starts = self.compare_start[columns]
        for array in (values, wanted, starts):
            array.flags.writeable = False
        return dataclasses.replace(
            self, values=values, entity_ids=wanted, compare_start=starts
        )


def _compare_starts(
    value: int | npt.ArrayLike, n_occurrences: int, n_entities: int
) -> np.ndarray:
    starts = np.array(value)
    if not np.issubdtype(starts.dtype, np.integer):
        raise ValueError(f"compare_start must hold integers, got dtype {starts.dtype}")
    if starts.ndim == 0:
        starts = np.full(n_entities, starts)
    if starts.shape != (n_entities,):
        raise ValueError(
            f"compare_start must be an int or have shape ({n_entities},), "
            f"got {starts.shape}"
        )
    if ((starts < 0) | (starts > n_occurrences)).any():
        raise ValueError(
            f"compare_start must lie in [0, {n_occurrences}], got {starts.tolist()}"
        )
    starts = starts.astype(np.int64, copy=False)
    starts.flags.writeable = False
    return starts


def normalized_weights(weights: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Trajectory weights renormalised over the valid cells of one group.

    *weights* has shape ``(n_trajectories,)`` and *valid* ``(n_trajectories,
    k)``: the group's ``k`` cells of each trajectory. A valid cell gets its
    trajectory's weight divided by the weight summed over every valid cell of
    the group, an invalid cell 0. A group with no valid cell, or whose valid
    cells carry no weight, is all 0: the caller reports it as an insufficient
    sample.

    Raises:
        ValueError: when the shapes do not match.
    """
    if weights.ndim != 1 or valid.ndim != 2 or valid.shape[0] != weights.shape[0]:
        raise ValueError(
            f"weights and valid must have shapes (n,) and (n, k), got "
            f"{weights.shape} and {valid.shape}"
        )
    cell_weights = np.where(valid, weights[:, None], 0.0)
    total = cell_weights.sum()
    if total <= 0:
        return np.zeros(valid.shape)
    return cell_weights / total
