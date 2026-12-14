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
- A kernel, such as :func:`season_moment_rows`, reads a set and returns a
  :func:`~novomodelo_bridge.novomodelo.inflow_indicators_schema.kernel_frame`.
- :func:`label_indicator_rows` widens kernel rows to the full table schema.
- :func:`sample_side_rows` joins the kernels of one side into the full table.
- :func:`indicator_table` completes the sides into one grid, a row per source
  for every key any source produced.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import polars as pl

from novomodelo_bridge.novomodelo.inflow_indicators_schema import (
    INDICATOR_UNITS,
    INDICATORS,
    INFLOW_INDICATORS_SCHEMA,
    NULL_REASONS,
    ORIGINS_BY_SIDE,
    SIDES,
    SORT_KEY,
    kernel_frame,
    kernel_unit,
    validate_indicator_table,
)

if TYPE_CHECKING:
    from novomodelo_bridge.novomodelo.inflow_dry_spells import DrySpellSettings

_MOMENT_INDICATORS = ("mean", "std", "skewness", "negative_fraction")
_CORRELATION_INDICATORS = ("spatial_correlation", "bus_correlation")
_MIN_CORRELATION_CELLS = 3
_ZERO_VARIANCE_TOLERANCE = 1e-12
_Outcome = tuple[float | None, str | None]
_Scale = tuple[float, float, str | None]
_MeanStd = tuple[float, float]
_SAMPLE_SIDES = ("historical", "synthetic")
_SYSTEM_NAME = "system"
_DRY_SPELL_INDICATORS = tuple(i for i in INDICATORS if i.startswith("dry_spell_"))
_GRID_KEY = (
    "indicator",
    "entity_type",
    "entity_id",
    "entity_name",
    "peer_entity_id",
    "peer_entity_name",
    "season_id",
    "season_label",
    "lag",
    "unit",
)
_FOUND = "_found"
SYSTEM_GROUP_ID = 0


@dataclasses.dataclass(frozen=True)
class InflowScenarioSet:
    """A cube of inflow values with its weights, built by :meth:`build`."""

    #: ``"simulation"``, ``"inflow_history"`` or ``"training_forward"``.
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

        Raises:
            ValueError: when an id is not in ``entity_ids``.
        """
        wanted = np.unique(np.fromiter(ids, dtype=np.int64))
        missing = np.setdiff1d(wanted, self.entity_ids)
        if missing.size:
            raise ValueError(f"entity_ids not in the set: {missing.tolist()}")
        columns = np.searchsorted(self.entity_ids, wanted)
        return self.build(
            self.origin,
            self.values[:, :, columns],
            self.season_ids,
            wanted,
            self.cycle_length,
            self.weights,
            self.compare_start[columns],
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


def _uniform_start(scenarios: InflowScenarioSet) -> int:
    """The one ``compare_start`` of every entity, for ``aggregate_entities``
    without ``group_starts``; a set whose starts differ has no such start.
    """
    starts = scenarios.compare_start
    if not starts.size:
        return 0
    if (starts != starts[0]).any():
        raise ValueError(
            "compare_start differs per entity, got "
            f"{np.unique(starts).tolist()}; this reads a single start"
        )
    return int(starts[0])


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


def system_groups(entity_ids: Iterable[int]) -> dict[int, int]:
    """Every entity in group :data:`SYSTEM_GROUP_ID`, the system series."""
    return dict.fromkeys(entity_ids, SYSTEM_GROUP_ID)


def aggregate_entities(
    scenarios: InflowScenarioSet,
    groups: Mapping[int, int],
    group_starts: Mapping[int, int] | None = None,
) -> InflowScenarioSet:
    """One summed series per group, in ascending group id.

    *groups* maps an entity id to its group id; an entity outside it joins no
    group, and a group with no entity in *scenarios* is absent from the result.
    The values are added per trajectory and occurrence, in the unit of the
    set, before any statistic: a std of the sum is not a root of summed
    variances. A cell is ``NaN`` when any member's cell is, so a kernel
    renormalises the weights over the cells where every member was observed.
    The result keeps the origin, weights, seasons and cycle.

    The group starts are the caller's: *group_starts* maps a group id to its
    ``compare_start``, and keys of groups absent from the result are ignored.
    Without it every group takes the members' common start.

    Raises:
        ValueError: when *group_starts* lacks a group of the result, or is
            ``None`` and the members' starts differ per entity.
    """
    group_of = [groups.get(int(entity_id)) for entity_id in scenarios.entity_ids]
    group_ids = sorted({group for group in group_of if group is not None})
    if group_starts is None:
        starts = _uniform_start(scenarios)
    else:
        missing = sorted(set(group_ids) - set(group_starts))
        if missing:
            raise ValueError(f"group_starts lacks the groups: {missing}")
        starts = np.array([group_starts[g] for g in group_ids], dtype=np.int64)
    values = np.empty((*scenarios.values.shape[:2], len(group_ids)))
    for column, group in enumerate(group_ids):
        members = [i for i, member_of in enumerate(group_of) if member_of == group]
        values[:, :, column] = scenarios.values[:, :, members].sum(axis=2)
    return InflowScenarioSet.build(
        scenarios.origin,
        values,
        scenarios.season_ids,
        group_ids,
        scenarios.cycle_length,
        scenarios.weights,
        starts,
    )


def season_moment_rows(scenarios: InflowScenarioSet) -> pl.DataFrame:
    """Weighted mean, std, skewness and negative fraction per (entity, season).

    Rows run by indicator, then entity, then season of the cycle. Each moment
    is taken over the occurrences of the season from the entity's
    ``compare_start`` on, with the trajectory weights renormalised over the
    valid cells, and divides by the weight sum, never by N-1:
    ``ScenarioWeights.std`` is not this kernel. Skewness is g1, without bias
    correction. ``sample_size`` counts the valid cells.

    A group with no weighted observation, such as any group of an entity
    without a compared occurrence, is null with ``insufficient_sample``. A
    group whose std is within ``1e-12 * max(1, |mean|)`` of zero keeps its
    std, mean and negative fraction and has a null skewness with
    ``zero_variance``.
    """
    groups = {
        (e, season): _season_moments(scenarios.weights, cells)
        for e, season, cells in _compared_cells(scenarios)
    }
    return kernel_frame(
        {
            "indicator": indicator,
            "entity_id": int(entity_id),
            "season_id": season,
            "value": groups[e, season][1][indicator][0],
            "sample_size": groups[e, season][0],
            "null_reason": groups[e, season][1][indicator][1],
        }
        for indicator in _MOMENT_INDICATORS
        for e, entity_id in enumerate(scenarios.entity_ids)
        for season in range(scenarios.cycle_length)
    )


def autocorrelation_rows(scenarios: InflowScenarioSet, max_lag: int) -> pl.DataFrame:
    """Weighted periodic autocorrelation per (entity, season, lag in ``1..max_lag``).

    Rows run by entity, then season of the cycle, then lag. A pair is a cell of
    the season at ``t`` from the entity's ``compare_start`` on and the cell
    ``t - lag`` of the same trajectory, which may lie before that start; a pair
    with a ``NaN`` member is dropped and the trajectory weights are
    renormalised over the rest. Each member is centred and scaled by the mean
    and std of its own season over the entity's compared occurrences, as in
    :func:`season_moment_rows`; the lagged member's season is
    ``(season - lag) % cycle_length``. The value is not clipped to ``[-1, 1]``.
    ``sample_size`` counts the pairs.

    A season whose std is within the zero-variance tolerance of zero, on either
    member, is null with ``zero_variance``, whatever its pair count. Otherwise
    a season with no weighted observation, or fewer than 2 pairs, is null with
    ``insufficient_sample``.
    """
    weights = scenarios.weights
    scale: dict[tuple[int, int], _Scale] = {}
    for e, season, cells in _compared_cells(scenarios):
        _, probabilities, _, mean, std = _group_mean_std(weights, cells)
        if not probabilities.any():
            scale[e, season] = (mean, std, "insufficient_sample")
        elif _is_zero_variance(mean, std):
            scale[e, season] = (mean, std, "zero_variance")
        else:
            scale[e, season] = (mean, std, None)
    n_occurrences = scenarios.values.shape[1]
    n_entities = len(scenarios.entity_ids)
    columns_by_start = _columns_by_start(scenarios)
    groups: dict[tuple[int, int, int], tuple[int, _Outcome]] = {}
    for lag in range(1, max_lag + 1):
        for start, columns in columns_by_start.items():
            first = max(start, lag)
            stop = max(n_occurrences, first)
            index = slice(None) if len(columns) == n_entities else columns
            current = scenarios.values[:, first:stop, index]
            lagged = scenarios.values[:, first - lag : stop - lag, index]
            valid = ~(np.isnan(current) | np.isnan(lagged))
            pair_seasons = scenarios.season_ids[first:stop]
            for season in range(scenarios.cycle_length):
                at = pair_seasons == season
                partner = (season - lag) % scenarios.cycle_length
                for position, e in enumerate(columns):
                    groups[e, season, lag] = _lag_correlation(
                        weights,
                        current[:, at, position],
                        lagged[:, at, position],
                        valid[:, at, position],
                        scale[e, season],
                        scale[e, partner],
                    )
    return kernel_frame(
        {
            "indicator": "autocorrelation",
            "entity_id": int(entity_id),
            "season_id": season,
            "lag": lag,
            "value": groups[e, season, lag][1][0],
            "sample_size": groups[e, season, lag][0],
            "null_reason": groups[e, season, lag][1][1],
        }
        for e, entity_id in enumerate(scenarios.entity_ids)
        for season in range(scenarios.cycle_length)
        for lag in range(1, max_lag + 1)
    )


def correlation_rows(scenarios: InflowScenarioSet, indicator: str) -> pl.DataFrame:
    """Weighted contemporaneous Pearson correlation per (season, entity pair).

    Rows run by season of the cycle, then by pair ``i < j`` in ``entity_ids``
    order: ``entity_id`` is ``i``, ``peer_entity_id`` is ``j`` and ``lag`` is
    null. A cell is a (trajectory, occurrence) of the season at ``t`` from the
    pair's start, the later of its two entities' ``compare_start``, where both
    entities are present, and the trajectory weights are renormalised over the
    cells of the pair. Each mean and std is taken over the cells of the pair,
    not over the whole season, and divides by the weight sum. ``sample_size``
    counts the cells.

    A pair with no weighted cell is null with ``insufficient_sample``.
    Otherwise a pair with an entity whose std is within the zero-variance
    tolerance of zero is null with ``zero_variance``, whatever its cell count,
    and a pair of fewer than 3 cells is null with ``insufficient_sample``.

    Raises:
        ValueError: when *indicator* is not ``"spatial_correlation"`` or
            ``"bus_correlation"``.
    """
    if indicator not in _CORRELATION_INDICATORS:
        raise ValueError(
            f"indicator must be one of {_CORRELATION_INDICATORS}, got {indicator!r}"
        )
    if len(scenarios.entity_ids) < 2:
        return kernel_frame(())
    groups = _pair_start_correlations(scenarios)
    entity_ids = scenarios.entity_ids.tolist()
    return kernel_frame(
        {
            "indicator": indicator,
            "entity_id": entity_ids[i],
            "peer_entity_id": entity_ids[j],
            "season_id": season,
            "value": groups[season, i, j][1][0],
            "sample_size": groups[season, i, j][0],
            "null_reason": groups[season, i, j][1][1],
        }
        for season in range(scenarios.cycle_length)
        for i, j in itertools.combinations(range(len(entity_ids)), 2)
    )


@dataclasses.dataclass(frozen=True)
class IndicatorContext:
    """What :func:`sample_side_rows` needs beyond the scenario sets."""

    hydro_names: Mapping[int, str]
    bus_names: Mapping[int, str]
    season_labels: Mapping[int, str]
    #: Plant id to bus id; a plant it omits joins the system series only.
    hydro_bus: Mapping[int, int]
    #: Plants of the bus and system series: those present on every side compared.
    aggregate_ids: frozenset[int]
    max_lag: int
    dry_spell_settings: DrySpellSettings
    #: Occurrences per historical window; ``None`` takes the whole record as one.
    dry_spell_window: int | None
    #: Season of the first compared synthetic occurrence, where the windows start.
    dry_spell_start_season: int
    #: Window by entity type and id, in occurrences or ``None`` for the whole
    #: record; an entity it omits takes ``dry_spell_window``.
    dry_spell_entity_windows: Mapping[str, Mapping[int, int | None]] = (
        dataclasses.field(default_factory=dict)
    )


def label_indicator_rows(
    rows: pl.DataFrame,
    side: str,
    origin: str,
    entity_type: str,
    context: IndicatorContext,
) -> pl.DataFrame:
    """Kernel *rows* of one level widened to the indicator table schema.

    *origin* is given, never derived from *side*: it is the origin of the set the
    rows were computed from. Entity and peer names come from the *context* names
    of *entity_type*, season labels from its ``season_labels``, each falling back
    to ``str(id)``; the system level has a null ``entity_id`` and the name
    ``system``. The unit is :func:`kernel_unit`. Rows keep their order and are
    neither sorted nor validated.

    Raises:
        ValueError: when *origin* is not one of ``ORIGINS_BY_SIDE[side]``.
    """
    allowed = ORIGINS_BY_SIDE.get(side, ())
    if origin not in allowed:
        raise ValueError(
            f"origin {origin!r} is not valid for side {side!r}, "
            f"expected one of {allowed}"
        )
    names = {"hydro": context.hydro_names, "bus": context.bus_names}.get(
        entity_type, {}
    )
    units = {indicator: kernel_unit(indicator) for indicator in INDICATOR_UNITS}
    is_system = entity_type == "system"
    entity_id = pl.lit(None, dtype=pl.Int32) if is_system else pl.col("entity_id")
    entity_name = (
        pl.lit(_SYSTEM_NAME, dtype=pl.String)
        if is_system
        else _labels(rows["entity_id"], names)
    )
    return rows.with_columns(
        pl.lit(side, dtype=pl.String).alias("side"),
        pl.lit(origin, dtype=pl.String).alias("origin"),
        pl.lit(entity_type, dtype=pl.String).alias("entity_type"),
        entity_id.alias("entity_id"),
        entity_name.alias("entity_name"),
        _labels(rows["peer_entity_id"], names).alias("peer_entity_name"),
        _labels(rows["season_id"], context.season_labels).alias("season_label"),
        pl.col("indicator").replace_strict(units, return_dtype=pl.String).alias("unit"),
        pl.lit(None, dtype=pl.Int32).alias("burn_in_occurrences"),
    ).select(list(INFLOW_INDICATORS_SCHEMA))


def sample_side_rows(
    scenarios: InflowScenarioSet,
    side: str,
    context: IndicatorContext,
    history: InflowScenarioSet | None,
    group_starts: Mapping[str, Mapping[int, int]] | None = None,
) -> pl.DataFrame:
    """Every indicator row of one sample side, in the indicator table schema.

    Rows cover the plants of *scenarios* (hydro), their buses (bus) and the
    system, and come back sorted by ``SORT_KEY`` and validated. Origin is
    ``scenarios.origin``, which must be valid for *side*. The bus and system
    series sum the ``aggregate_ids`` plants, which *scenarios* must hold.

    The bus and system starts are the caller's: *group_starts* maps ``"bus"``
    and ``"system"`` to a group id's ``compare_start``, as for
    :func:`aggregate_entities`; a level it omits takes the plants' common start.

    The dry-spell threshold is the long-term mean of *history*, summed like the
    level; *history* is *scenarios* itself on the historical side. An entity
    *history* lacks, a bus or the system short of one of its ``aggregate_ids``
    plants there, and every entity when *history* is ``None``, have their five
    dry-spell rows null with ``no_history``. When the historical windows do not
    fit, the rows are null with ``insufficient_sample``. Both carry
    ``sample_size`` 0. A historical window is the entity's own in
    ``context.dry_spell_entity_windows``, else ``context.dry_spell_window``.

    Raises:
        ValueError: when *side* is not ``"historical"`` or ``"synthetic"``, or
            the origin of *scenarios* is not valid for it. Kernel errors
            propagate.
    """
    if side not in _SAMPLE_SIDES:
        raise ValueError(f"side must be one of {_SAMPLE_SIDES}, got {side!r}")
    wanted = context.aggregate_ids
    plants = scenarios.select_entities(wanted)
    system = system_groups(wanted)
    starts = group_starts or {}
    levels = (
        ("hydro", scenarios, history, "spatial_correlation"),
        (
            "bus",
            aggregate_entities(plants, context.hydro_bus, starts.get("bus")),
            _history_level(history, wanted, context.hydro_bus),
            "bus_correlation",
        ),
        (
            "system",
            aggregate_entities(plants, system, starts.get("system")),
            _history_level(history, wanted, system),
            None,
        ),
    )
    table = pl.concat(
        label_indicator_rows(
            _level_kernels(
                level, level_history, correlation, context, side, entity_type
            ),
            side,
            scenarios.origin,
            entity_type,
            context,
        )
        for entity_type, level, level_history, correlation in levels
    ).sort(list(SORT_KEY), nulls_last=False)
    validate_indicator_table(table)
    return table


@dataclasses.dataclass(frozen=True)
class IndicatorSource:
    """The rows of one (side, origin) pair, or the reason it has none.

    Exactly one of *rows* and *absent_reason* is given; *rows* is in the
    indicator table schema and holds this source's side and origin only.
    """

    side: str
    origin: str
    rows: pl.DataFrame | None
    absent_reason: str | None


def indicator_table(sources: Sequence[IndicatorSource]) -> pl.DataFrame:
    """The sources joined into one complete grid, sorted and validated.

    The key is every column of the indicator table that identifies a statistic
    except side and origin: the union of the keys of all present sources. Each
    source has a row for each key: its own, or else a null row with
    ``sample_size`` null and ``null_reason`` of the source's ``absent_reason``
    when it is absent, ``no_closed_form`` when it is a present ``model``
    source, ``insufficient_sample`` when it is any other present source. A
    reader never meets a missing row for a key another source produced.

    Raises:
        ValueError: naming the side and origin, when a source holds both or
            neither of ``rows`` and ``absent_reason``, repeats a (side, origin)
            pair, holds a row of another side or origin, or has an
            ``absent_reason`` outside ``NULL_REASONS``; or when a side of
            ``SIDES`` has no source. ``IndicatorTableError`` propagates.
    """
    _check_sources(sources)
    present = [source.rows for source in sources if source.rows is not None]
    found = (
        pl.concat(present) if present else pl.DataFrame(schema=INFLOW_INDICATORS_SCHEMA)
    ).with_columns(pl.lit(True).alias(_FOUND))
    roster = pl.DataFrame(
        {
            "side": [source.side for source in sources],
            "origin": [source.origin for source in sources],
            "absent_reason": [source.absent_reason for source in sources],
        },
        schema={"side": pl.String, "origin": pl.String, "absent_reason": pl.String},
    )
    table = (
        found.select(_GRID_KEY)
        .unique()
        .join(roster, how="cross")
        .join(found, on=[*_GRID_KEY, "side", "origin"], how="left", nulls_equal=True)
        .with_columns(
            pl.when(pl.col(_FOUND).is_not_null())
            .then(pl.col("null_reason"))
            .when(pl.col("absent_reason").is_not_null())
            .then(pl.col("absent_reason"))
            .when(pl.col("side") == "model")
            .then(pl.lit("no_closed_form"))
            .otherwise(pl.lit("insufficient_sample"))
            .alias("null_reason")
        )
        .select(list(INFLOW_INDICATORS_SCHEMA))
        .sort(list(SORT_KEY), nulls_last=False)
    )
    validate_indicator_table(table)
    return table


def _check_sources(sources: Sequence[IndicatorSource]) -> None:
    """Raise ``ValueError`` for the first source that breaks an input rule."""
    seen: set[tuple[str, str]] = set()
    for source in sources:
        name = f"source {source.side}/{source.origin}"
        if (source.rows is None) == (source.absent_reason is None):
            raise ValueError(
                f"{name}: exactly one of rows and absent_reason must be given"
            )
        if (
            source.absent_reason is not None
            and source.absent_reason not in NULL_REASONS
        ):
            raise ValueError(
                f"{name}: absent_reason {source.absent_reason!r} is not one of "
                f"{NULL_REASONS}"
            )
        if (source.side, source.origin) in seen:
            raise ValueError(f"{name}: repeated, a side and origin pair is one source")
        seen.add((source.side, source.origin))
        if (
            source.rows is not None
            and source.rows.filter(
                ~(
                    (pl.col("side") == source.side)
                    & (pl.col("origin") == source.origin)
                ).fill_null(False)
            ).height
        ):
            raise ValueError(f"{name}: rows hold another side or origin")
    for side in SIDES:
        if not any(source.side == side for source in sources):
            raise ValueError(f"side {side!r} has no source, present or absent")


def _columns_by_start(scenarios: InflowScenarioSet) -> dict[int, list[int]]:
    columns: dict[int, list[int]] = {}
    for e, start in enumerate(scenarios.compare_start.tolist()):
        columns.setdefault(start, []).append(e)
    return columns


def _compared_cells(
    scenarios: InflowScenarioSet,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """``(entity column, season, cells)`` of every group, from each entity's start.

    *cells* has shape ``(trajectory, k)``: the occurrences of the season from
    the entity's ``compare_start`` on, ``k = 0`` when it has none.
    """
    for start, columns in _columns_by_start(scenarios).items():
        seasons = scenarios.season_ids[start:]
        for season in range(scenarios.cycle_length):
            at = seasons == season
            for e in columns:
                yield e, season, scenarios.values[:, start:, e][:, at]


def _group_mean_std(
    weights: np.ndarray, cells: np.ndarray
) -> tuple[int, np.ndarray, np.ndarray, float, float]:
    """Valid-cell count, probabilities, cells with ``NaN`` as 0, mean and std of one group.

    *cells* is one group of ``(trajectory, k)`` cells; the std divides by the
    weight sum. A group with no weighted observation has all-zero
    probabilities, and its mean and std are 0 and meaningless.
    """
    valid = ~np.isnan(cells)
    probabilities = normalized_weights(weights, valid)
    present = np.where(valid, cells, 0.0)
    mean = (probabilities * present).sum()
    std = np.sqrt((probabilities * (present - mean) ** 2).sum())
    return int(valid.sum()), probabilities, present, mean, std


def _is_zero_variance(mean: float, std: float) -> bool:
    return bool(std <= _ZERO_VARIANCE_TOLERANCE * max(1.0, abs(mean)))


def _season_moments(
    weights: np.ndarray, cells: np.ndarray
) -> tuple[int, dict[str, _Outcome]]:
    """The valid-cell count and each moment of one group of ``(trajectory, k)`` cells."""
    sample_size, probabilities, present, mean, std = _group_mean_std(weights, cells)
    if not probabilities.any():
        return sample_size, dict.fromkeys(
            _MOMENT_INDICATORS, (None, "insufficient_sample")
        )
    with np.errstate(invalid="ignore", divide="ignore"):
        skewness = (probabilities * (present - mean) ** 3).sum() / std**3
    return sample_size, {
        "mean": (float(mean), None),
        "std": (float(std), None),
        "skewness": (None, "zero_variance")
        if _is_zero_variance(mean, std)
        else (float(skewness), None),
        "negative_fraction": (float((probabilities * (present < 0)).sum()), None),
    }


def _lag_correlation(
    weights: np.ndarray,
    current: np.ndarray,
    lagged: np.ndarray,
    valid: np.ndarray,
    own: _Scale,
    partner: _Scale,
) -> tuple[int, _Outcome]:
    """The pair count and correlation of one (entity, season, lag) group of pairs."""
    own_mean, own_std, own_reason = own
    partner_mean, partner_std, partner_reason = partner
    sample_size = int(valid.sum())
    reasons = (own_reason, partner_reason)
    if "zero_variance" in reasons:
        return sample_size, (None, "zero_variance")
    probabilities = normalized_weights(weights, valid)
    if "insufficient_sample" in reasons or sample_size < 2 or not probabilities.any():
        return sample_size, (None, "insufficient_sample")
    product = np.where(valid, (current - own_mean) * (lagged - partner_mean), 0.0)
    return sample_size, (
        float((probabilities * product).sum() / (own_std * partner_std)),
        None,
    )


def _pair_start_correlations(
    scenarios: InflowScenarioSet,
) -> dict[tuple[int, int, int], tuple[int, _Outcome]]:
    """``(season, i, j)`` to the cell count and correlation of every pair ``i < j``.

    A pair starts at the later of its entities' ``compare_start``. Each
    distinct pair start takes the season's cells of the entities starting at or
    before it, from that start on, and keeps the pairs that start there.
    """
    starts = scenarios.compare_start
    n_entities = len(starts)
    pair_start = np.maximum.outer(starts, starts)
    groups: dict[tuple[int, int, int], tuple[int, _Outcome]] = {}
    for start in np.unique(pair_start[np.triu_indices(n_entities, 1)]).tolist():
        members = np.flatnonzero(starts <= start).tolist()
        index = slice(None) if len(members) == n_entities else members
        seasons = scenarios.season_ids[start:]
        for season in range(scenarios.cycle_length):
            cells = scenarios.values[:, start:][:, seasons == season][:, :, index]
            for (a, b), result in _season_correlations(
                scenarios.weights, cells
            ).items():
                i, j = members[a], members[b]
                if pair_start[i, j] == start:
                    groups[season, i, j] = result
    return groups


def _season_correlations(
    weights: np.ndarray, cells: np.ndarray
) -> dict[tuple[int, int], tuple[int, _Outcome]]:
    """The cell count and correlation of each pair ``i < j`` of one season.

    *cells* has shape ``(trajectory, occurrence, entity)``. A season without
    ``NaN`` takes one weighted covariance matrix for all its pairs, which is
    only valid while every pair keeps every cell; with ``NaN`` the weights are
    renormalised, and the moments taken, per pair. The matrix divides by the
    weight sum: ``np.cov(aweights=...)`` divides by another one.
    """
    pairs = itertools.combinations(range(cells.shape[2]), 2)
    if np.isnan(cells).any():
        return {
            (i, j): _pair_correlation(weights, cells[:, :, i], cells[:, :, j])
            for i, j in pairs
        }
    sample_size = cells.shape[0] * cells.shape[1]
    probabilities = normalized_weights(
        weights, np.ones(cells.shape[:2], dtype=bool)
    ).reshape(-1)
    flat = cells.reshape(sample_size, cells.shape[2])
    mean = probabilities @ flat
    centred = flat - mean
    covariance = (centred * probabilities[:, None]).T @ centred
    std = np.sqrt(np.diag(covariance))
    weighted = bool(probabilities.any())
    return {
        (i, j): (
            sample_size,
            _correlation_outcome(
                weighted,
                sample_size,
                (mean[i], std[i]),
                (mean[j], std[j]),
                covariance[i, j],
            ),
        )
        for i, j in pairs
    }


def _pair_correlation(
    weights: np.ndarray, own: np.ndarray, peer: np.ndarray
) -> tuple[int, _Outcome]:
    """The cell count and correlation of one pair of ``(trajectory, occurrence)`` cells."""
    both = ~(np.isnan(own) | np.isnan(peer))
    sample_size, probabilities, own_present, own_mean, own_std = _group_mean_std(
        weights, np.where(both, own, np.nan)
    )
    _, _, peer_present, peer_mean, peer_std = _group_mean_std(
        weights, np.where(both, peer, np.nan)
    )
    covariance = (
        probabilities * (own_present - own_mean) * (peer_present - peer_mean)
    ).sum()
    return sample_size, _correlation_outcome(
        bool(probabilities.any()),
        sample_size,
        (own_mean, own_std),
        (peer_mean, peer_std),
        covariance,
    )


def _correlation_outcome(
    weighted: bool,
    sample_size: int,
    own: _MeanStd,
    peer: _MeanStd,
    covariance: float,
) -> _Outcome:
    """The correlation of one pair from its moments, or the reason it is null."""
    if not weighted:
        return None, "insufficient_sample"
    if _is_zero_variance(*own) or _is_zero_variance(*peer):
        return None, "zero_variance"
    if sample_size < _MIN_CORRELATION_CELLS:
        return None, "insufficient_sample"
    return float(covariance / (own[1] * peer[1])), None


def _history_level(
    history: InflowScenarioSet | None,
    wanted: frozenset[int],
    groups: Mapping[int, int],
) -> InflowScenarioSet | None:
    """*history* summed like a level, without the groups that lose a *wanted* plant.

    A group short of one of its plants would give a long-term mean over other
    plants than the side's series, so it is left out and its entity has no
    history.
    """
    if history is None:
        return None
    available = frozenset(history.entity_ids.tolist())
    incomplete = {groups[i] for i in wanted - available if i in groups}
    complete = {i: group for i, group in groups.items() if group not in incomplete}
    return aggregate_entities(history.select_entities(wanted & available), complete)


def _level_kernels(
    scenarios: InflowScenarioSet,
    history: InflowScenarioSet | None,
    correlation: str | None,
    context: IndicatorContext,
    side: str,
    entity_type: str,
) -> pl.DataFrame:
    """The kernel rows of one level; the system level takes no correlation."""
    frames = [
        season_moment_rows(scenarios),
        autocorrelation_rows(scenarios, context.max_lag),
        _dry_spell_kernels(scenarios, history, context, side, entity_type),
    ]
    if correlation is not None:
        frames.append(correlation_rows(scenarios, correlation))
    return pl.concat(frames)


def _dry_spell_kernels(
    scenarios: InflowScenarioSet,
    history: InflowScenarioSet | None,
    context: IndicatorContext,
    side: str,
    entity_type: str,
) -> pl.DataFrame:
    """The dry-spell rows of one level, the entities with no history set apart."""
    # Imported here: inflow_dry_spells imports this module at load time, so a
    # module-level import would be a cycle that fails in either import order.
    from novomodelo_bridge.novomodelo.inflow_dry_spells import (
        dry_spell_rows,
        sliding_windows,
    )

    entity_ids = scenarios.entity_ids.tolist()
    in_history = (
        frozenset() if history is None else frozenset(history.entity_ids.tolist())
    )
    kept = [i for i in entity_ids if i in in_history]
    frames = [
        _unmeasured_rows([i for i in entity_ids if i not in in_history], "no_history")
    ]
    if history is not None and kept:
        own_windows = context.dry_spell_entity_windows.get(entity_type, {})
        by_window: dict[int | None, list[int]] = {}
        for entity_id in kept:
            window = (
                own_windows.get(entity_id, context.dry_spell_window)
                if side == "historical"
                else None
            )
            by_window.setdefault(window, []).append(entity_id)
        for window, group in by_window.items():
            measured: InflowScenarioSet | None = scenarios.select_entities(group)
            if window is not None:
                measured = sliding_windows(
                    measured,
                    window,
                    scenarios.cycle_length,
                    context.dry_spell_start_season,
                )
            if measured is None:
                frames.append(_unmeasured_rows(group, "insufficient_sample"))
            else:
                frames.append(
                    dry_spell_rows(
                        measured,
                        _long_term_means(history, group, scenarios.cycle_length),
                        context.dry_spell_settings,
                    )
                )
    return pl.concat(frames)


def _unmeasured_rows(entity_ids: Iterable[int], reason: str) -> pl.DataFrame:
    """Null dry-spell rows with ``sample_size`` 0, as the kernel writes its own."""
    return kernel_frame(
        {
            "indicator": indicator,
            "entity_id": entity_id,
            "sample_size": 0,
            "null_reason": reason,
        }
        for entity_id in entity_ids
        for indicator in _DRY_SPELL_INDICATORS
    )


def _long_term_means(
    history: InflowScenarioSet, entity_ids: Sequence[int], cycle_length: int
) -> np.ndarray:
    """The ``(cycle_length, len(entity_ids))`` season means of *history*; a null mean is NaN."""
    means = season_moment_rows(history).filter(pl.col("indicator") == "mean")
    by_cell = {
        (entity_id, season_id): value
        for entity_id, season_id, value in means.select(
            "entity_id", "season_id", "value"
        ).iter_rows()
    }
    return np.array(
        [
            [by_cell.get((entity_id, season)) for entity_id in entity_ids]
            for season in range(cycle_length)
        ],
        dtype=np.float64,
    )


def _labels(ids: pl.Series, names: Mapping[int, str]) -> pl.Series:
    """The name of each id, ``str(id)`` for one *names* lacks, null for a null id."""
    return pl.Series(
        [None if i is None else names.get(i, str(i)) for i in ids], dtype=pl.String
    )
