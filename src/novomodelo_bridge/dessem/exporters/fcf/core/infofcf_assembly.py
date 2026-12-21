"""The data of ``infofcf.dat`` and ``ptoper.dat``, taken from the solved case's
simulation output.

The simulation is checked for completeness before any mean is taken. The grid
it is checked against comes from the case inputs, never from the rows the
simulation wrote: a stage, block or entity that no row mentions is missing,
not absent from the study.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import NamedTuple

import polars as pl

from novomodelo_bridge.core.diagnostics import counted, exception_reason
from novomodelo_bridge.dessem.exporters.fcf.core.infofcf_writer import (
    Benfut,
    Durpat,
    Gterf,
    InfofcfContent,
    Sisgnl,
    Tviag,
    format_fixed,
    render_infofcf,
)
from novomodelo_bridge.dessem.exporters.fcf.core.inputs_reader import (
    BusInfo,
    StageInfo,
)
from novomodelo_bridge.dessem.exporters.fcf.core.mapper import GnlSignal
from novomodelo_bridge.dessem.exporters.fcf.core.ptoper_writer import (
    Ptoper,
    render_ptoper,
)
from novomodelo_bridge.novomodelo.readers import (
    NovomodeloReadError,
    SimulationRun,
    read_novomodelo_anticipated_lanes,
    read_novomodelo_bus_block_prices,
    read_novomodelo_bus_means,
    read_novomodelo_scenario_weights,
    read_novomodelo_simulation_run,
    read_novomodelo_thermal_block_generation,
)
from novomodelo_bridge.novomodelo.scenario_weights import ScenarioWeights

_LOG = logging.getLogger(__name__)

_BUSES = "output/simulation/buses"
_THERMALS = "output/simulation/thermals"
_LANES = "output/simulation/anticipated_lanes"
_METADATA = "output/simulation/metadata.json"
_SUMMARY = "output/simulation/scenario_summary.parquet"


@dataclass(frozen=True)
class ExpectedGrid:
    """The keys a complete simulation has a value for, from the case inputs.

    Stage and block ids are 0-based.
    """

    stage_blocks: tuple[tuple[int, tuple[int, ...]], ...]
    """``(stage_id, block ids)`` for every study stage, in order."""
    bus_ids: tuple[int, ...]
    """Submarket buses; the fictitious IV bus is not one."""
    gnl_thermal_ids: tuple[int, ...]
    """Checked at the first stage only."""
    gnl_deliveries: tuple[tuple[int, GnlDelivery], ...] = ()
    """``(thermal_id, delivery)`` for every GNL plant whose delivery the first
    stage decides, checked in the anticipated lanes of the first stage."""


@dataclass(frozen=True)
class MissingValues:
    """The scenarios, ascending, without a finite value for one key of the grid."""

    file: str
    entity_id: int
    stage_id: int
    block_id: int | None
    """``None`` for an anticipated lane, which is keyed by its delivery."""
    scenarios: tuple[int, ...]


@dataclass(frozen=True)
class SimulationGaps:
    """Why the simulation cannot be averaged; empty when it is complete."""

    problems: tuple[str, ...] = ()
    missing: tuple[MissingValues, ...] = ()

    @property
    def complete(self) -> bool:
        return not self.problems and not self.missing


class GnlDelivery(NamedTuple):
    """A delivery interval of a GNL plant; *end* is exclusive."""

    start: date
    end: date


class GnlValue(NamedTuple):
    """One GNL plant's generation over the scenarios, in MW."""

    mean: float
    """Probability-weighted over the scenarios."""
    minimum: float
    maximum: float

    @property
    def varies(self) -> bool:
        """Whether the scenarios differ at the 2 decimals the file writes.

        Raises:
            LayoutError: the minimum or the maximum is too wide for the file.
        """
        return format_fixed(
            self.minimum, label="GNL generation minimum"
        ) != format_fixed(self.maximum, label="GNL generation maximum")


class GnlPlant(NamedTuple):
    """A GNL plant of the deck paired with its anticipated thermal in the case."""

    code: int
    """The deck's TG code."""
    name: str
    thermal_id: int
    bus_id: int
    lag: int
    """The deck's NL lag, in months."""
    delivery: GnlDelivery | None
    """The delivery the first stage decides, whose coefficient the cuts carry;
    ``None`` when the policy holds no slot for it."""


@dataclass(frozen=True)
class _EntityFile:
    file: str
    key_label: str
    entity_column: str
    value_column: str
    frame: pl.DataFrame
    expected: pl.DataFrame
    """One row per key the grid expects, over the key columns less the scenario."""

    @property
    def key(self) -> list[str]:
        return ["scenario_id", *self.expected.columns]


def check_simulation(
    run: SimulationRun,
    bus_prices: pl.DataFrame,
    gnl_generation: pl.DataFrame,
    gnl_lanes: pl.DataFrame,
    grid: ExpectedGrid,
) -> SimulationGaps:
    """What keeps the simulation from giving one finite value per key of *grid*.

    *bus_prices*, *gnl_generation* and *gnl_lanes* are the frames of
    ``read_novomodelo_bus_block_prices``,
    ``read_novomodelo_thermal_block_generation`` and
    ``read_novomodelo_anticipated_lanes``. Rows outside *grid* are ignored.
    """
    problems: list[str] = []
    if run.status is not None and run.status != "complete":
        problems.append(f"{_METADATA} reports the simulation as '{run.status}'")
    if run.failed_scenarios > 0:
        problems.append(
            f"{_METADATA} reports {counted(run.failed_scenarios, 'failed scenario')}"
        )
    if not run.scenario_ids:
        reason = "is missing" if run.scenario_ids is None else "lists no scenarios"
        problems.append(f"{_SUMMARY} {reason}")
        return SimulationGaps(problems=tuple(problems))

    first_stage_id = grid.stage_blocks[0][0]
    files = [
        _EntityFile(
            _BUSES,
            "scenario, stage, block and bus key",
            "bus_id",
            "spot_price",
            bus_prices,
            _expected_keys("bus_id", grid.bus_ids, grid.stage_blocks),
        ),
        _EntityFile(
            _THERMALS,
            "scenario, stage, block and thermal key",
            "thermal_id",
            "generation_mw",
            gnl_generation,
            _expected_keys("thermal_id", grid.gnl_thermal_ids, grid.stage_blocks[:1]),
        ),
        _EntityFile(
            _LANES,
            "scenario, stage, thermal and delivery key",
            "thermal_id",
            "deposited_decision_mw",
            gnl_lanes,
            _expected_lanes(first_stage_id, grid.gnl_deliveries),
        ),
    ]
    in_grid = [f.frame.join(f.expected, on=f.key[1:], how="semi") for f in files]
    scenario_ids = pl.DataFrame(
        {"scenario_id": list(run.scenario_ids)}, schema={"scenario_id": pl.Int64}
    )

    for f, rows in zip(files, in_grid, strict=True):
        unknown = (
            rows.join(scenario_ids, on="scenario_id", how="anti")["scenario_id"]
            .drop_nulls()
            .unique()
            .sort()
            .to_list()
        )
        if unknown:
            problems.append(
                f"{f.file} has rows for {counted(len(unknown), 'scenario')} absent"
                f" from {_SUMMARY}: {', '.join(map(str, unknown))}"
            )
    for f, rows in zip(files, in_grid, strict=True):
        repeated = rows.group_by(f.key).len().filter(pl.col("len") > 1).height
        if repeated:
            problems.append(f"{f.file} repeats {counted(repeated, f.key_label)}")

    missing: list[MissingValues] = []
    for f, rows in zip(files, in_grid, strict=True):
        finite = rows.filter(pl.col(f.value_column).is_finite()).select(f.key)
        absent = (
            scenario_ids.join(f.expected, how="cross")
            .join(finite, on=f.key, how="anti")
            .group_by(f.key[1:])
            .agg(pl.col("scenario_id").sort())
            .sort([f.entity_column, *(c for c in f.key[1:] if c != f.entity_column)])
        )
        missing.extend(
            MissingValues(
                file=f.file,
                entity_id=row[f.entity_column],
                stage_id=row["stage_id"],
                block_id=row.get("block_id"),
                scenarios=tuple(row["scenario_id"]),
            )
            for row in absent.iter_rows(named=True)
        )
    return SimulationGaps(problems=tuple(problems), missing=tuple(missing))


def _expected_keys(
    entity_column: str,
    entity_ids: tuple[int, ...],
    stage_blocks: tuple[tuple[int, tuple[int, ...]], ...],
) -> pl.DataFrame:
    return pl.DataFrame(
        [
            (stage, block, entity)
            for entity in entity_ids
            for stage, blocks in stage_blocks
            for block in blocks
        ],
        schema={"stage_id": pl.Int64, "block_id": pl.Int64, entity_column: pl.Int64},
        orient="row",
    )


_EXPECTED_LANE_KEY = (
    "stage_id",
    "thermal_id",
    "delivery_start_date",
    "delivery_end_date",
)


def _expected_lanes(
    stage_id: int, deliveries: tuple[tuple[int, GnlDelivery], ...]
) -> pl.DataFrame:
    return pl.DataFrame(
        [
            (stage_id, thermal_id, delivery.start, delivery.end)
            for thermal_id, delivery in deliveries
        ],
        schema=dict(
            zip(
                _EXPECTED_LANE_KEY,
                (pl.Int64, pl.Int64, pl.Date, pl.Date),
                strict=True,
            )
        ),
        orient="row",
    )


def _value_stats(
    frame: pl.DataFrame, weights: ScenarioWeights, column: str, by: Sequence[str]
) -> pl.DataFrame:
    return (
        weights.attach(frame)
        .group_by(*by)
        .agg(
            weights.mean(column).alias("mean"),
            pl.col(column).min().alias("minimum"),
            pl.col(column).max().alias("maximum"),
        )
    )


def gnl_block_values(
    gnl_generation: pl.DataFrame, weights: ScenarioWeights, stage_id: int
) -> dict[tuple[int, int], GnlValue]:
    """One stage's generation statistics, keyed ``(thermal_id, block_id)``.

    *gnl_generation* is the frame of ``read_novomodelo_thermal_block_generation``
    and must have passed :func:`check_simulation` for *stage_id*: one finite
    row per scenario.
    """
    stage = gnl_generation.filter(pl.col("stage_id") == stage_id)
    stats = _value_stats(stage, weights, "generation_mw", ("thermal_id", "block_id"))
    return {
        (thermal_id, block_id): GnlValue(mean, minimum, maximum)
        for thermal_id, block_id, mean, minimum, maximum in stats.iter_rows()
    }


def gnl_delivery_values(
    gnl_lanes: pl.DataFrame,
    weights: ScenarioWeights,
    stage_id: int,
    deliveries: tuple[tuple[int, GnlDelivery], ...],
) -> dict[int, GnlValue]:
    """The decision statistics of each ``(thermal_id, delivery)`` of
    *deliveries* in stage *stage_id*, keyed by thermal id.

    *gnl_lanes* is the frame of ``read_novomodelo_anticipated_lanes`` and must
    have passed :func:`check_simulation` for those deliveries: one finite row
    per scenario.
    """
    lanes = gnl_lanes.join(
        _expected_lanes(stage_id, deliveries), on=list(_EXPECTED_LANE_KEY), how="semi"
    )
    stats = _value_stats(lanes, weights, "deposited_decision_mw", ("thermal_id",))
    return {
        thermal_id: GnlValue(mean, minimum, maximum)
        for thermal_id, mean, minimum, maximum in stats.iter_rows()
    }


def assemble_infofcf(
    *,
    stages: Sequence[StageInfo],
    buses: Sequence[BusInfo],
    submarket_codes: Mapping[int, int],
    travel_time_codes: Sequence[int],
    gnl_plants: Sequence[GnlPlant],
    gnl_block_hours: Sequence[float],
    gnl_values: Mapping[int, GnlValue],
    bus_spot_prices: Mapping[tuple[int, int], float],
) -> InfofcfContent:
    """The records of ``infofcf.dat``, with the values unrounded.

    *buses* exclude the fictitious IV bus, and *submarket_codes* maps each of
    them to its deck's `SB` code (premise P6). *gnl_plants* ascend by code.
    *gnl_block_hours* are the load-block hours of the month after the study
    that `mapcut` register 9 carries (premise P12), and SISGNL, DURPAT and
    GTERF have one entry per hour value. *gnl_values* is keyed by the thermal
    id of each plant with a delivery, as :func:`gnl_delivery_values` returns
    it; a plant without one gets 0.0. *bus_spot_prices* is keyed ``(bus_id,
    stage_id)``, the means of the simulation's spot prices. Both must hold
    every key the records need, as :func:`check_simulation` guarantees.

    Raises:
        ValueError: *gnl_values* or *bus_spot_prices* lacks a key.
    """
    pairs = dict.fromkeys((submarket_codes[p.bus_id], p.lag) for p in gnl_plants)
    sisgnl = tuple(Sisgnl(sb, lag, len(gnl_block_hours)) for sb, lag in pairs)
    durpat = tuple(
        Durpat(s.lag, position, hours)
        for s in sisgnl
        for position, hours in enumerate(gnl_block_hours, 1)
    )
    # TRACKED NOVOMODELO-GAP (C24): novomodelo decides one value per delivery, not per load block.
    gterf = tuple(
        Gterf(p.code, p.lag, position, _decided_mw(p, gnl_values))
        for p in gnl_plants
        for position in range(1, len(gnl_block_hours) + 1)
    )
    if gterf:
        _LOG.info(
            "FCFFIX GTERF repeats each GNL plant's decided delivery on every "
            "load block: novomodelo decides one value per delivery"
        )
    benfut = tuple(
        Benfut(
            submarket_codes[bus.id],
            position,
            _lookup(bus_spot_prices, (bus.id, stage.id), "bus_spot_prices"),
        )
        for position, stage in enumerate(stages, 1)
        for bus in buses
    )
    return InfofcfContent(
        tviag=tuple(Tviag(code) for code in travel_time_codes),
        sisgnl=sisgnl,
        durpat=durpat,
        gterf=gterf,
        benfut=benfut,
    )


def _decided_mw(plant: GnlPlant, gnl_values: Mapping[int, GnlValue]) -> float:
    if plant.delivery is None:
        return 0.0
    return _lookup(gnl_values, plant.thermal_id, "gnl_values").mean


def _lookup[K: Hashable, V](values: Mapping[K, V], key: K, name: str) -> V:
    try:
        return values[key]
    except KeyError:
        raise ValueError(f"{name} has no value for {key}") from None


def ptoper_generation(
    first_stage: StageInfo,
    gnl_plants: Sequence[GnlPlant],
    first_stage_values: Mapping[tuple[int, int], GnlValue],
) -> tuple[tuple[Ptoper, ...], tuple[PtoperVariation, ...]]:
    """The generation ``ptoper.dat`` fixes for each plant, with the values unrounded.

    Each plant's value is its blocks' means weighted by the block hours, fixed
    from the first day of *first_stage*. *first_stage_values* is keyed
    ``(thermal_id, block_id)`` as :func:`gnl_block_values` returns it for the
    first stage. A plant whose generation differs between scenarios or blocks
    at the 2 decimals the file writes is also returned as a variation.

    Raises:
        ValueError: *first_stage_values* lacks a key.
        LayoutError: a minimum or maximum is too wide for the file.
    """
    start_day = date.fromisoformat(first_stage.start_date).day
    hours = [block.hours for block in first_stage.blocks]
    records: list[Ptoper] = []
    variation: list[PtoperVariation] = []
    for plant in gnl_plants:
        values = [
            _lookup(
                first_stage_values, (plant.thermal_id, block.id), "first_stage_values"
            )
            for block in first_stage.blocks
        ]
        mean = math.fsum(v.mean * h for v, h in zip(values, hours, strict=True))
        mean /= math.fsum(hours)
        minimum = min(v.minimum for v in values)
        maximum = max(v.maximum for v in values)
        records.append(Ptoper(plant.code, start_day, mean))
        label = f"GNL plant {plant.code} first-stage generation"
        if format_fixed(minimum, label=label) != format_fixed(maximum, label=label):
            variation.append(
                PtoperVariation(plant.code, plant.name, mean, minimum, maximum)
            )
    return tuple(records), tuple(variation)


class GnlVariation(NamedTuple):
    """One GNL plant whose decided delivery differs between the scenarios."""

    code: int
    name: str
    delivery: GnlDelivery
    mean: float
    minimum: float
    maximum: float


class PtoperVariation(NamedTuple):
    """One GNL plant whose first-stage generation differs between scenarios or
    blocks."""

    code: int
    name: str
    mean: float
    minimum: float
    maximum: float


@dataclass(frozen=True)
class PtoperRecords:
    """The records of ``ptoper.dat`` and the bytes that render them."""

    records: tuple[Ptoper, ...]
    data: bytes
    """``render_ptoper(records)``."""
    variation: tuple[PtoperVariation, ...]


@dataclass(frozen=True)
class InfofcfOutcome:
    """The files :func:`build_infofcf` made, or why it made none."""

    content: InfofcfContent | None
    data: bytes | None
    """``render_infofcf(content)``; ``None`` when the files are not written."""
    gaps: SimulationGaps
    """Why the files are not written; complete when they are."""
    gnl_variation: tuple[GnlVariation, ...] = ()
    ptoper: PtoperRecords | None = None
    """``None`` when the files are not written or the case has no GNL plant."""
    gnl_signals: tuple[GnlSignal, ...] = ()
    """One per GNL plant, in *gnl_plants* order, its mean unrounded; empty when
    the files are not written."""


def _unwritten(*problems: str) -> InfofcfOutcome:
    return InfofcfOutcome(None, None, SimulationGaps(problems=problems))


def build_infofcf(
    output_dir: Path,
    *,
    stages: Sequence[StageInfo],
    buses: Sequence[BusInfo],
    travel_time_codes: Sequence[int],
    gnl_plants: Sequence[GnlPlant],
    gnl_block_hours: Sequence[float],
    submarket_codes: Mapping[int, int],
) -> InfofcfOutcome:
    """The bytes of ``infofcf.dat`` and ``ptoper.dat`` from the case's
    ``output/`` directory.

    A simulation that is absent, unreadable, incomplete, or whose GNL mean
    generation in the first stage or mean decision for a plant's delivery
    writes as negative leaves both files unwritten: the outcome then has no
    content and says why in ``gaps``. The width refusal applies only to a
    usable simulation; *buses*, *submarket_codes*, *gnl_plants* and
    *gnl_block_hours* are as :func:`assemble_infofcf` takes them.

    Raises:
        LayoutError: a value does not fit its column in the file.
    """
    deliveries = tuple(
        (plant.thermal_id, plant.delivery)
        for plant in gnl_plants
        if plant.delivery is not None
    )
    grid = ExpectedGrid(
        stage_blocks=tuple((s.id, tuple(b.id for b in s.blocks)) for s in stages),
        bus_ids=tuple(bus.id for bus in buses),
        gnl_thermal_ids=tuple(plant.thermal_id for plant in gnl_plants),
        gnl_deliveries=deliveries,
    )
    try:
        run = read_novomodelo_simulation_run(output_dir)
        if run is None:
            return _unwritten("the case has no output/simulation directory")
        bus_prices = read_novomodelo_bus_block_prices(output_dir)
        generation = read_novomodelo_thermal_block_generation(output_dir)
        lanes = read_novomodelo_anticipated_lanes(output_dir)
        gaps = check_simulation(run, bus_prices, generation, lanes, grid)
        if not gaps.complete:
            return InfofcfOutcome(None, None, gaps)
        weights = read_novomodelo_scenario_weights(output_dir)
        gnl_values = gnl_delivery_values(lanes, weights, stages[0].id, deliveries)
        first_stage_values = gnl_block_values(generation, weights, stages[0].id)
        bus_means = read_novomodelo_bus_means(output_dir, include_net_import=False)
    except NovomodeloReadError as exc:
        return _unwritten(
            f"output/simulation could not be read: {exception_reason(exc)}"
        )

    decided = [
        (plant, plant.delivery, gnl_values[plant.thermal_id])
        for plant in gnl_plants
        if plant.delivery is not None
    ]
    ptoper_records, ptoper_variation = ptoper_generation(
        stages[0], gnl_plants, first_stage_values
    )
    negative: list[str] = []
    for record, plant in zip(ptoper_records, gnl_plants, strict=True):
        text = format_fixed(
            record.mw, label=f"GNL plant {plant.code} first-stage mean generation"
        )
        if text.startswith("-"):
            negative.append(
                f"GNL plant {plant.code} ({plant.name}) has a negative mean"
                f" generation of {text} MW in the first study stage"
            )
    for plant, delivery, value in decided:
        text = format_fixed(value.mean, label=f"GNL plant {plant.code} mean decision")
        if text.startswith("-"):
            negative.append(
                f"GNL plant {plant.code} ({plant.name}) has a negative mean"
                f" generation of {text} MW decided for the delivery from"
                f" {delivery.start} to {delivery.end}"
            )
    if negative:
        return _unwritten(*negative)

    content = assemble_infofcf(
        stages=stages,
        buses=buses,
        submarket_codes=submarket_codes,
        travel_time_codes=travel_time_codes,
        gnl_plants=gnl_plants,
        gnl_block_hours=gnl_block_hours,
        gnl_values=gnl_values,
        bus_spot_prices={
            (bus_id, stage_id): spot_price
            for bus_id, stage_id, spot_price in bus_means.select(
                "entity_id", "stage_id", "spot_price"
            ).iter_rows()
        },
    )
    return InfofcfOutcome(
        content,
        render_infofcf(content),
        SimulationGaps(),
        tuple(
            GnlVariation(
                plant.code,
                plant.name,
                delivery,
                value.mean,
                value.minimum,
                value.maximum,
            )
            for plant, delivery, value in decided
            if value.varies
        ),
        PtoperRecords(ptoper_records, render_ptoper(ptoper_records), ptoper_variation)
        if ptoper_records
        else None,
        tuple(
            GnlSignal(
                plant.thermal_id,
                _decided_mw(plant, gnl_values),
                _delivery_starts(lanes, plant.thermal_id),
            )
            for plant in gnl_plants
        ),
    )


def _delivery_starts(gnl_lanes: pl.DataFrame, thermal_id: int) -> frozenset[date]:
    """The start days of every delivery the simulation's stages decide for
    *thermal_id*."""
    return frozenset(
        gnl_lanes.filter(pl.col("thermal_id") == thermal_id)
        .get_column("delivery_start_date")
        .unique()
        .to_list()
    )
