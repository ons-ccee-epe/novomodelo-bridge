"""The ``config.json`` settings that decide what the inflow scenarios mean, the
synthetic inflow scenario set read from the simulation, the historical set
rebuilt from the inflow history and the inflow lags the simulation starts from."""

from __future__ import annotations

import dataclasses
import itertools
import logging
import math
from collections.abc import Collection, Mapping
from pathlib import Path

import numpy as np
import polars as pl

from novomodelo_bridge.core.inflow_windows import month_window
from novomodelo_bridge.core.season_calendar import (
    calendar_month_seasons,
    month_day_spans,
)
from novomodelo_bridge.novomodelo.case_io import case_dir_for
from novomodelo_bridge.novomodelo.inflow_indicators import InflowScenarioSet
from novomodelo_bridge.novomodelo.readers import (
    NovomodeloReadError,
    StageSeasons,
    scan_simulation_entity,
)
from novomodelo_bridge.novomodelo.scenario_weights import WEIGHT, ScenarioWeights

_LOG = logging.getLogger(__name__)

SCHEMES = ("in_sample", "out_of_sample", "external", "historical")
SELECTIONS = ("sampled", "enumerated", "replay")
RESIDUAL_DISTRIBUTIONS = ("normal", "lognormal_3p")


@dataclasses.dataclass(frozen=True)
class InflowScenarioSettings:
    """The inflow scenario scheme of the simulation, its selection, the residual
    distribution and the estimation window of the history.

    ``history_years`` is the inclusive ``(from, to)`` window, ``None`` when the
    whole history file is used.
    """

    scheme: str
    selection: str
    residual_distribution: str
    history_years: tuple[int, int] | None

    @property
    def comparison_valid(self) -> bool:
        """Whether the synthetic side is independent of the history it is
        compared with: ``historical`` and ``external`` replay the history or
        outside scenarios. ``in_sample`` holds with a caveat, the sample being
        limited to the openings of the training."""
        return self.scheme in ("in_sample", "out_of_sample")


def _section(config: Mapping[str, object], *keys: str) -> Mapping[str, object] | None:
    """The object at *keys*, ``None`` when a key on the way is absent."""
    node = config
    for depth, key in enumerate(keys):
        if key not in node:
            return None
        child = node[key]
        if not isinstance(child, Mapping):
            raise ValueError(f"{'.'.join(keys[: depth + 1])} is not a JSON object")
        node = child
    return node


def _choice(
    config: Mapping[str, object],
    keys: tuple[str, ...],
    allowed: Collection[str],
    default: str,
) -> str:
    section = _section(config, *keys[:-1])
    value = default if section is None else section.get(keys[-1], default)
    path = ".".join(keys)
    if not isinstance(value, str):
        raise ValueError(f"{path} is not a string")
    if value not in allowed:
        raise ValueError(f"{path} is {value!r}, not one of {', '.join(allowed)}")
    return value


def _history_years(config: Mapping[str, object]) -> tuple[int, int] | None:
    window = _section(config, "estimation", "history_years")
    if window is None:
        return None
    years: list[int] = []
    for key in ("from", "to"):
        year = window.get(key)
        if not isinstance(year, int) or isinstance(year, bool):
            raise ValueError(f"estimation.history_years.{key} is not an integer")
        years.append(year)
    first, last = years
    if first > last:
        raise ValueError(
            "estimation.history_years.from is after estimation.history_years.to"
        )
    return first, last


def inflow_scenario_settings(config: Mapping[str, object]) -> InflowScenarioSettings:
    """The inflow scenario settings of a parsed ``config.json``.

    A key the config leaves out has novomodelo's default: ``in_sample``,
    ``sampled``, ``normal`` and no history window. The simulation inherits
    ``training.scenario_source`` as a whole when it has no
    ``simulation.scenario_source``, so one without an ``inflow`` entry means
    ``in_sample`` and not the training scheme, as novomodelo resolves it.

    Raises:
        ValueError: Naming the key. A section on the way to it is not an object,
            a value is not a string (an integer, for the years), a value is not
            one of :data:`SCHEMES`, :data:`SELECTIONS` or
            :data:`RESIDUAL_DISTRIBUTIONS`, or the window has ``from`` after ``to``.
    """
    source = (
        "simulation"
        if _section(config, "simulation", "scenario_source") is not None
        else "training"
    )
    return InflowScenarioSettings(
        scheme=_choice(
            config,
            (source, "scenario_source", "inflow", "scheme"),
            SCHEMES,
            "in_sample",
        ),
        selection=_choice(
            config, ("simulation", "selection", "method"), SELECTIONS, "sampled"
        ),
        residual_distribution=_choice(
            config,
            ("modeling", "inflow_residual", "distribution"),
            RESIDUAL_DISTRIBUTIONS,
            "normal",
        ),
        history_years=_history_years(config),
    )


def _runs(seasons: StageSeasons) -> list[list[int]]:
    stage_season = seasons.stage_season
    return [
        list(run)
        for _, run in itertools.groupby(
            sorted(stage_season), key=stage_season.__getitem__
        )
    ]


def occurrence_seasons(seasons: StageSeasons) -> list[int]:
    """The season of each occurrence of a trajectory, in order.

    An occurrence is a maximal run of stages, in id order, of one season.
    """
    return [seasons.stage_season[run[0]] for run in _runs(seasons)]


def _occurrences(seasons: StageSeasons) -> pl.DataFrame:
    """The ``(stage_id, occurrence, hours, stages)`` rows of the occurrences of
    :func:`occurrence_seasons`.

    ``stages`` is the length of the occurrence. ``hours`` weighs a stage in the
    mean of its occurrence: its duration, or 1 for every stage of an occurrence
    with a stage whose duration is unknown.
    """
    runs = _runs(seasons)
    stage_ids: list[int] = []
    occurrence_of: list[int] = []
    hours: list[float] = []
    lengths: list[int] = []
    for occurrence, run in enumerate(runs):
        timed = all(stage in seasons.stage_hours for stage in run)
        stage_ids += run
        occurrence_of += [occurrence] * len(run)
        hours += [seasons.stage_hours[s] for s in run] if timed else [1.0] * len(run)
        lengths += [len(run)] * len(run)
    return pl.DataFrame(
        {
            "stage_id": stage_ids,
            "occurrence": occurrence_of,
            "hours": hours,
            "stages": lengths,
        },
        schema={
            "stage_id": pl.Int32,
            "occurrence": pl.Int32,
            "hours": pl.Float64,
            "stages": pl.UInt32,
        },
    )


def _occurrence_values(lf: pl.LazyFrame, occurrences: pl.DataFrame) -> pl.LazyFrame:
    """One row per ``(scenario_id, occurrence, hydro_id)``, sorted by those keys:
    the ``value`` of the occurrence, and ``duplicate_stage``, the first stage
    with more than one row for the plant in the scenario, else null.

    ``value`` is the mean of ``incremental_inflow_m3s`` over the stages of the
    occurrence weighted by ``hours``; NaN when a stage has no row for the plant
    or a null inflow, not the mean of the stages present, which would bias the
    occurrence. An infinite inflow makes it infinite, so :func:`_cube` refuses it
    even where the weighted sum would cancel to NaN.
    """
    inflow = pl.col("incremental_inflow_m3s")
    hours = pl.col("hours")
    one_block = (pl.col("block_id") == 0) | pl.col("block_id").is_null()
    return (
        lf.select(
            pl.col("scenario_id").cast(pl.Int32),
            pl.col("stage_id").cast(pl.Int32),
            "block_id",
            pl.col("hydro_id").cast(pl.Int32),
            inflow,
        )
        .filter(one_block)
        .group_by("scenario_id", "stage_id", "hydro_id")
        .agg(pl.len().alias("rows"), inflow.first())
        .join(occurrences.lazy(), on="stage_id")
        .group_by("scenario_id", "occurrence", "hydro_id")
        .agg(
            (inflow * hours).sum().alias("weighted"),
            hours.sum().alias("total_hours"),
            pl.len().alias("stages_seen"),
            inflow.null_count().alias("nulls"),
            inflow.is_infinite().any().alias("infinite"),
            pl.col("stages").first(),
            pl.when(pl.col("rows") > 1)
            .then(pl.col("stage_id"))
            .min()
            .alias("duplicate_stage"),
        )
        .select(
            "scenario_id",
            "occurrence",
            "hydro_id",
            pl.when(pl.col("infinite"))
            .then(math.inf)
            .when((pl.col("stages_seen") == pl.col("stages")) & (pl.col("nulls") == 0))
            .then(pl.col("weighted") / pl.col("total_hours"))
            .otherwise(math.nan)
            .alias("value"),
            "duplicate_stage",
        )
        .sort("scenario_id", "occurrence", "hydro_id")
    )


def _collect(plan: pl.LazyFrame, path: Path) -> pl.DataFrame:
    """*plan* collected, a failure of polars or of the file system raised as
    ``NovomodeloReadError`` for *path*: a partition lacking a projected column
    fails here, not in ``scan_simulation_entity``, which probes only the schema.
    """
    try:
        return plan.collect()
    except (pl.exceptions.PolarsError, OSError) as exc:
        raise NovomodeloReadError(f"Failed to read {path}") from exc


def _cube(
    plan: pl.LazyFrame, occurrence_count: int, path: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The scenario ids, the plant ids and the ``[scenario, occurrence, plant]``
    cube of ``value``, NaN where *plan* has no row.

    Raises:
        NovomodeloReadError: *plan* has no row, a plant has two rows for a stage
            of a scenario, or an inflow is infinite.
    """
    frame = _collect(plan, path)
    if frame.height == 0:
        raise NovomodeloReadError(
            f"Failed to read {path}: no row for a stage of stages.json"
        )
    duplicates = frame["duplicate_stage"]
    if duplicates.null_count() < frame.height:
        first = int(np.flatnonzero(~np.isnan(duplicates.to_numpy()))[0])
        row = frame.row(first, named=True)
        raise NovomodeloReadError(
            f"Failed to read {path}: more than one row for scenario_id "
            f"{row['scenario_id']}, stage_id {row['duplicate_stage']}, hydro_id "
            f"{row['hydro_id']} in one block"
        )
    scenario_col = frame["scenario_id"].to_numpy()
    hydro_col = frame["hydro_id"].to_numpy()
    scenario_ids = np.unique(scenario_col)
    hydro_ids = np.unique(hydro_col)
    cube = np.full((scenario_ids.size, occurrence_count, hydro_ids.size), np.nan)
    cube[
        np.searchsorted(scenario_ids, scenario_col),
        frame["occurrence"].to_numpy(),
        np.searchsorted(hydro_ids, hydro_col),
    ] = frame["value"].to_numpy()
    infinite = np.argwhere(np.isinf(cube))
    if infinite.size:
        scenario, _, hydro = infinite[0]
        raise NovomodeloReadError(
            f"Failed to read {path}: infinite incremental inflow for scenario_id "
            f"{scenario_ids[scenario]}, hydro_id {hydro_ids[hydro]}"
        )
    return scenario_ids, hydro_ids, cube


def _trajectory_weights(
    weights: ScenarioWeights, scenario_ids: np.ndarray, path: Path
) -> np.ndarray | None:
    """The probability of each of *scenario_ids*, ``None`` for equal weights.

    Raises:
        NovomodeloReadError: A scenario of the simulation has no probability.
    """
    probabilities = weights.probabilities
    if probabilities is None:
        return None
    by_scenario = dict(
        zip(probabilities["scenario_id"].to_list(), probabilities[WEIGHT].to_list())
    )
    for scenario_id in scenario_ids.tolist():
        if scenario_id not in by_scenario:
            raise NovomodeloReadError(
                f"Failed to read {path}: scenario_id {scenario_id} has no "
                "probability in scenario_summary.parquet"
            )
    return np.array([by_scenario[s] for s in scenario_ids.tolist()])


def read_synthetic_inflow_scenarios(
    novomodelo_output_dir: Path, seasons: StageSeasons, weights: ScenarioWeights
) -> InflowScenarioSet | None:
    """The inflow scenario set of the simulation, with every occurrence of
    *seasons* compared.

    The value of a cell is ``incremental_inflow_m3s`` of the plant in the first
    block of the stage, which every block repeats, before the inflow
    non-negativity slack, so it can be negative. Consecutive stages of one
    season make one occurrence, weighted by the stage hours. A cell is NaN
    where the plant has no row, or a null inflow, in a stage of the occurrence.
    The scenarios weigh as *weights* says, those without simulated rows left
    out.

    Returns ``None`` when the run wrote no ``simulation/hydros``.

    Raises:
        NovomodeloReadError: The partitions cannot be read, hold no row for a
            stage of *seasons*, hold two rows of one block for a scenario, stage
            and plant, or an infinite inflow, or a scenario has no probability.
    """
    lf = scan_simulation_entity(novomodelo_output_dir, "hydros")
    if lf is None:
        return None
    season_ids = occurrence_seasons(seasons)
    path = novomodelo_output_dir / "simulation" / "hydros"
    scenario_ids, hydro_ids, cube = _cube(
        _occurrence_values(lf, _occurrences(seasons)), len(season_ids), path
    )
    return InflowScenarioSet.build(
        "simulation",
        cube,
        season_ids,
        hydro_ids,
        seasons.cycle_length,
        _trajectory_weights(weights, scenario_ids, path),
    )


_HISTORY_SCHEMA = {
    "hydro_id": pl.Int32,
    "start_date": pl.Date,
    "end_date": pl.Date,
    "value_m3s": pl.Float64,
}
_MONTHS_PER_CYCLE = 12


@dataclasses.dataclass(frozen=True)
class HistoricalInflowSample:
    """The historical inflow scenario set and the months it skipped.

    ``partial_months`` maps a ``hydro_id`` to the number of calendar months its
    windows cover only in part; only plants with a count above 0 appear. A plant
    with no month covered whole is in it but not in ``scenarios.entity_ids``.
    ``years`` is the first and last calendar year with a month covered whole, by
    any plant, ``None`` when no month is.
    """

    scenarios: InflowScenarioSet
    partial_months: Mapping[int, int]
    years: tuple[int, int] | None


def _month_length(year: int, month: int) -> int:
    first, after = month_window(year, month)
    return (after - first).days


def _month_coverage(history: pl.DataFrame) -> pl.DataFrame:
    """One row per ``(hydro_id, year, month)`` the windows touch: ``days``
    covered, ``month_length`` and ``weighted``, the sum of ``days * value_m3s``.

    Windows of the same dates are split once, however many plants share them.
    """
    windows = history.select("start_date", "end_date").unique()
    spans = pl.DataFrame(
        [
            (start, end, year, month, days, _month_length(year, month))
            for start, end in windows.iter_rows()
            for year, month, days in month_day_spans(start, end)
        ],
        schema={
            "start_date": pl.Date,
            "end_date": pl.Date,
            "year": pl.Int32,
            "month": pl.Int32,
            "days": pl.Int32,
            "month_length": pl.Int32,
        },
        orient="row",
    )
    return (
        history.join(spans, on=["start_date", "end_date"])
        .group_by("hydro_id", "year", "month")
        .agg(
            pl.col("days").sum(),
            pl.col("month_length").first(),
            (pl.col("days") * pl.col("value_m3s")).sum().alias("weighted"),
        )
    )


def historical_occurrences(
    history: pl.DataFrame,
    month_start: Mapping[int, int],
    cycle_length: int,
    history_years: tuple[int, int] | None,
) -> HistoricalInflowSample:
    """The historical inflow scenario set of *history*, one trajectory of
    weight 1, and the partial months skipped.

    *history* holds the ``hydro_id``, ``start_date``, ``end_date`` (exclusive)
    and ``value_m3s`` of ``scenarios/inflow_history.parquet``, with finite
    values and no two windows of a plant overlapping, which
    :func:`read_historical_inflow_scenarios` checks.

    It rebuilds the estimation sample of novomodelo: a plant and calendar month
    whose windows cover every day give the day-weighted mean of their values,
    one observation of the season that *month_start* assigns the month; a month
    covered in part is ``NaN`` and counted in ``partial_months``; a month no
    window touches is ``NaN`` and not counted. *history_years* keeps the months
    that start in the inclusive ``(from, to)`` years, before the partial months
    are counted.

    Occurrences run month by month, from the month of season 0 that opens the
    cycle of the first observation to the month that closes the cycle of the
    last, for every plant at once. A plant with no observation is left out of
    ``entity_ids``; with no observation at all the set has no occurrence.

    Raises:
        ValueError: *cycle_length* is not 12, or *month_start* does not name
            each calendar month once.
    """
    if cycle_length != _MONTHS_PER_CYCLE:
        raise ValueError(
            f"A historical sample needs a monthly cycle of 12 seasons, "
            f"got {cycle_length}"
        )
    season_of_month = calendar_month_seasons(month_start)
    # TRACKED NOVOMODELO-GAP (C56): novomodelo writes no estimation sample, so the
    # historical side rebuilds it from the inflow history with the engine's rules.
    # Remove when novomodelo writes its estimation sample.
    _LOG.debug(
        "Rebuilding the inflow estimation sample of %d plants.",
        history["hydro_id"].n_unique(),
    )
    months = _month_coverage(history)
    if history_years is not None:
        months = months.filter(pl.col("year").is_between(*history_years))
    whole = pl.col("days") == pl.col("month_length")
    partial_months = dict(
        sorted(months.filter(~whole).group_by("hydro_id").len().iter_rows())
    )
    observed = months.filter(whole).select(
        "hydro_id",
        (pl.col("year") * 12 + pl.col("month") - 1).alias("month_index"),
        (pl.col("weighted") / pl.col("days")).alias("value"),
    )
    month_index = observed["month_index"].to_numpy()
    hydro = observed["hydro_id"].to_numpy()
    opening = month_start[0] - 1
    start = count = 0
    years = None
    if month_index.size:
        first, last = int(month_index.min()), int(month_index.max())
        years = (first // _MONTHS_PER_CYCLE, last // _MONTHS_PER_CYCLE)
        start = first - (first - opening) % _MONTHS_PER_CYCLE
        count = last - (last - opening) % _MONTHS_PER_CYCLE + _MONTHS_PER_CYCLE - start
    season_by_month = np.array([season_of_month[m] for m in range(1, 13)])
    hydro_ids = np.unique(hydro)
    cube = np.full((1, count, hydro_ids.size), np.nan)
    cube[0, month_index - start, np.searchsorted(hydro_ids, hydro)] = observed[
        "value"
    ].to_numpy()
    scenarios = InflowScenarioSet.build(
        origin="inflow_history",
        values=cube,
        season_ids=season_by_month[(start + np.arange(count)) % _MONTHS_PER_CYCLE],
        entity_ids=hydro_ids,
        cycle_length=_MONTHS_PER_CYCLE,
    )
    return HistoricalInflowSample(scenarios, partial_months, years)


def _read_inflow_history(path: Path) -> pl.DataFrame:
    """The four columns of *path*, refused when a window or value is invalid.

    Raises:
        NovomodeloReadError: The file cannot be read, lacks a column or has one
            of another type, holds a null or a value that is not finite, a
            window that does not end after it starts, or two windows of one
            plant that overlap.
    """
    try:
        history = pl.read_parquet(path, columns=list(_HISTORY_SCHEMA))
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise NovomodeloReadError(f"Failed to read {path}") from exc
    for column, dtype in _HISTORY_SCHEMA.items():
        if history.schema[column] != dtype:
            raise NovomodeloReadError(
                f"Failed to read {path}: {column} is {history.schema[column]}, "
                f"not {dtype}"
            )
    ordered = history.sort("hydro_id", "start_date").with_columns(
        pl.col("end_date").shift().over("hydro_id").alias("previous_end")
    )
    refusals = (
        ("holds a null", pl.any_horizontal(pl.col(*_HISTORY_SCHEMA).is_null())),
        ("has a value_m3s that is not finite", ~pl.col("value_m3s").is_finite()),
        (
            "has a window that does not end after it starts",
            pl.col("end_date") <= pl.col("start_date"),
        ),
        (
            "has a window that overlaps the one before it",
            pl.col("start_date") < pl.col("previous_end"),
        ),
    )
    for reason, offending in refusals:
        rows = ordered.filter(offending)
        if rows.height:
            row = rows.row(0, named=True)
            raise NovomodeloReadError(
                f"Failed to read {path}: hydro_id {row['hydro_id']} {reason} "
                f"(start_date {row['start_date']})"
            )
    return history


def read_historical_inflow_scenarios(
    novomodelo_output_dir: Path,
    seasons: StageSeasons,
    history_years: tuple[int, int] | None,
) -> HistoricalInflowSample | None:
    """The :class:`HistoricalInflowSample` of the case's
    ``scenarios/inflow_history.parquet``, seasons from *seasons*.

    Returns ``None`` when the case has no such file.

    Raises:
        NovomodeloReadError: The file cannot be read, lacks a column or has one
            of another type, holds a null or a value that is not finite, a
            window that does not end after it starts, or two windows of one
            plant that overlap.
        ValueError: *seasons* is not a monthly cycle with every month named, see
            :func:`historical_occurrences`. The caller checks before reading.
    """
    path = case_dir_for(novomodelo_output_dir) / "scenarios" / "inflow_history.parquet"
    if not path.exists():
        return None
    return historical_occurrences(
        _read_inflow_history(path),
        seasons.month_start,
        seasons.cycle_length,
        history_years,
    )


def read_seeded_inflow_lags(novomodelo_output_dir: Path) -> pl.DataFrame | None:
    """The inflow lags the simulation starts from, in m³/s: one row per
    ``(hydro_id, lag_index)`` of the first stage of the first scenario, sorted by
    those keys.

    ``lag_index`` is 0-based and 0 is the most recent past period, the lag 1 of
    the autoregressive model. A seed of 0, which novomodelo writes for a plant
    without history, is a value and not an absence. The first stage holds the same
    seed in every scenario of an ``in_sample`` or ``out_of_sample`` run, so the
    first scenario stands for all.

    Returns ``None`` when the run wrote no ``simulation/inflow_lags`` row, as a
    deterministic case, a case without the lag state or a run without a
    simulation does.

    Raises:
        NovomodeloReadError: The partitions cannot be read, a plant repeats a
            ``lag_index``, a ``lag_index`` is negative or an inflow is null or
            not finite.
    """
    lf = scan_simulation_entity(novomodelo_output_dir, "inflow_lags")
    if lf is None:
        return None
    path = novomodelo_output_dir / "simulation" / "inflow_lags"
    lags = _collect(
        lf.select(
            pl.col("scenario_id").cast(pl.Int64),
            pl.col("stage_id").cast(pl.Int64),
            pl.col("hydro_id").cast(pl.Int64),
            pl.col("lag_index").cast(pl.Int64),
            pl.col("inflow_m3s").cast(pl.Float64),
        )
        .filter(pl.col("stage_id") == pl.col("stage_id").min())
        .filter(pl.col("scenario_id") == pl.col("scenario_id").min())
        .sort("hydro_id", "lag_index"),
        path,
    )
    if lags.height == 0:
        return None
    inflow = pl.col("inflow_m3s")
    refusals = (
        ("repeats a lag_index", pl.struct("hydro_id", "lag_index").is_duplicated()),
        ("has a negative lag_index", pl.col("lag_index") < 0),
        (
            "has an inflow_m3s that is null or not finite",
            inflow.is_null() | ~inflow.is_finite(),
        ),
    )
    for reason, offending in refusals:
        rows = lags.filter(offending)
        if rows.height:
            row = rows.row(0, named=True)
            raise NovomodeloReadError(
                f"Failed to read {path}: hydro_id {row['hydro_id']} {reason} (scenario_id "
                f"{row['scenario_id']}, stage_id {row['stage_id']}, lag_index "
                f"{row['lag_index']})"
            )
    return lags.select("hydro_id", "lag_index", "inflow_m3s")
