"""The data of ``infofcf.dat`` and ``ptoper.dat``, taken from the solved case's
simulation output.

The simulation is checked for completeness before any mean is taken. The grid
it is checked against comes from the case inputs, never from the rows the
simulation wrote: a stage, block or entity that no row mentions is missing,
not absent from the study.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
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
from novomodelo_bridge.dessem.exporters.fcf.core.mapper import MappingError
from novomodelo_bridge.dessem.exporters.fcf.core.ptoper_writer import (
    Ptoper,
    render_ptoper,
)
from novomodelo_bridge.novomodelo.readers import (
    NovomodeloReadError,
    SimulationRun,
    read_novomodelo_bus_block_prices,
    read_novomodelo_bus_means,
    read_novomodelo_scenario_weights,
    read_novomodelo_simulation_run,
    read_novomodelo_thermal_block_generation,
)
from novomodelo_bridge.novomodelo.scenario_weights import ScenarioWeights

_BUSES = "output/simulation/buses"
_THERMALS = "output/simulation/thermals"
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
    """Checked at the first and the last stage only."""


@dataclass(frozen=True)
class MissingValues:
    """The scenarios, ascending, without a finite value for one key of the grid."""

    file: str
    entity_id: int
    stage_id: int
    block_id: int
    scenarios: tuple[int, ...]


@dataclass(frozen=True)
class SimulationGaps:
    """Why the simulation cannot be averaged; empty when it is complete."""

    problems: tuple[str, ...] = ()
    missing: tuple[MissingValues, ...] = ()

    @property
    def complete(self) -> bool:
        return not self.problems and not self.missing


class GnlBlockValue(NamedTuple):
    """One GNL plant's generation in one block of one stage, in MW."""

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


@dataclass(frozen=True)
class _EntityFile:
    file: str
    noun: str
    entity_column: str
    value_column: str
    frame: pl.DataFrame
    expected: pl.DataFrame

    @property
    def key(self) -> list[str]:
        return ["scenario_id", "stage_id", "block_id", self.entity_column]


def check_simulation(
    run: SimulationRun,
    bus_prices: pl.DataFrame,
    gnl_generation: pl.DataFrame,
    grid: ExpectedGrid,
) -> SimulationGaps:
    """What keeps the simulation from giving one finite value per key of *grid*.

    *bus_prices* and *gnl_generation* are the frames of
    ``read_novomodelo_bus_block_prices`` and
    ``read_novomodelo_thermal_block_generation``. Rows outside *grid* are
    ignored.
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

    gnl_stages = tuple(dict.fromkeys((*grid.stage_blocks[:1], *grid.stage_blocks[-1:])))
    files = [
        _EntityFile(
            _BUSES,
            "bus",
            "bus_id",
            "spot_price",
            bus_prices,
            _expected_keys("bus_id", grid.bus_ids, grid.stage_blocks),
        ),
        _EntityFile(
            _THERMALS,
            "thermal",
            "thermal_id",
            "generation_mw",
            gnl_generation,
            _expected_keys("thermal_id", grid.gnl_thermal_ids, gnl_stages),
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
            problems.append(
                f"{f.file} repeats"
                f" {counted(repeated, f'scenario, stage, block and {f.noun} key')}"
            )

    missing: list[MissingValues] = []
    for f, rows in zip(files, in_grid, strict=True):
        finite = rows.filter(pl.col(f.value_column).is_finite()).select(f.key)
        absent = (
            scenario_ids.join(f.expected, how="cross")
            .join(finite, on=f.key, how="anti")
            .group_by(f.key[1:])
            .agg(pl.col("scenario_id").sort())
            .sort([f.entity_column, "stage_id", "block_id"])
        )
        missing.extend(
            MissingValues(
                file=f.file,
                entity_id=row[f.entity_column],
                stage_id=row["stage_id"],
                block_id=row["block_id"],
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


def gnl_block_values(
    gnl_generation: pl.DataFrame, weights: ScenarioWeights, stage_id: int
) -> dict[tuple[int, int], GnlBlockValue]:
    """One stage's generation statistics, keyed ``(thermal_id, block_id)``.

    *gnl_generation* is the frame of ``read_novomodelo_thermal_block_generation``
    and must have passed :func:`check_simulation` for *stage_id*: one finite
    row per scenario.
    """
    stage = gnl_generation.filter(pl.col("stage_id") == stage_id)
    stats = (
        weights.attach(stage)
        .group_by("thermal_id", "block_id")
        .agg(
            weights.mean("generation_mw").alias("mean"),
            pl.col("generation_mw").min().alias("minimum"),
            pl.col("generation_mw").max().alias("maximum"),
        )
    )
    return {
        (thermal_id, block_id): GnlBlockValue(mean, minimum, maximum)
        for thermal_id, block_id, mean, minimum, maximum in stats.iter_rows()
    }


def submarket_codes(
    buses: Sequence[BusInfo], sb_codes: Sequence[int], sb_names: Sequence[str]
) -> dict[int, int]:
    """Each bus's submarket code: bus *i* is the deck's *i*-th SB record.

    *buses* are the case's buses without the fictitious IV bus, and the names
    must agree so a reordered case cannot take another submarket's code.

    Raises:
        MappingError: a bus has no SB record or a different name.
    """
    codes: dict[int, int] = {}
    for bus in buses:
        if bus.id >= len(sb_codes):
            raise MappingError(
                f"bus {bus.id} ({bus.name!r}) has no SB record in the deck, which "
                f"lists {counted(len(sb_codes), 'submarket')}; export from the deck "
                "the case was converted from"
            )
        if bus.name.strip() != sb_names[bus.id]:
            raise MappingError(
                f"bus {bus.id} is {bus.name!r} in the case but SB record "
                f"{bus.id + 1} in the deck is {sb_names[bus.id]!r}; export from the "
                "deck the case was converted from"
            )
        codes[bus.id] = sb_codes[bus.id]
    return codes


def assemble_infofcf(
    *,
    stages: Sequence[StageInfo],
    buses: Sequence[BusInfo],
    sb_codes: Sequence[int],
    sb_names: Sequence[str],
    travel_time_codes: Sequence[int],
    gnl_plants: Sequence[GnlPlant],
    gnl_values: Mapping[tuple[int, int], GnlBlockValue],
    bus_spot_prices: Mapping[tuple[int, int], float],
) -> InfofcfContent:
    """The records of ``infofcf.dat``, with the values unrounded.

    *buses* exclude the fictitious IV bus; see :func:`submarket_codes`.
    *gnl_plants* ascend by code. *gnl_values* is keyed ``(thermal_id,
    block_id)`` as :func:`gnl_block_values` returns it, and *bus_spot_prices*
    ``(bus_id, stage_id)``, the means of the simulation's spot prices; both
    must hold every key the records need, as :func:`check_simulation`
    guarantees. BENFUT covers every stage; SISGNL, DURPAT and GTERF use the
    last stage's blocks.

    Raises:
        MappingError: see :func:`submarket_codes`.
        ValueError: *gnl_values* or *bus_spot_prices* lacks a key.
    """
    codes = submarket_codes(buses, sb_codes, sb_names)
    last_blocks = stages[-1].blocks
    pairs = dict.fromkeys((codes[p.bus_id], p.lag) for p in gnl_plants)
    sisgnl = tuple(Sisgnl(sb, lag, len(last_blocks)) for sb, lag in pairs)
    durpat = tuple(
        Durpat(s.lag, position, block.hours)
        for s in sisgnl
        for position, block in enumerate(last_blocks, 1)
    )
    gterf = tuple(
        Gterf(
            p.code,
            p.lag,
            position,
            _lookup(gnl_values, (p.thermal_id, block.id), "gnl_values").mean,
        )
        for p in gnl_plants
        for position, block in enumerate(last_blocks, 1)
    )
    benfut = tuple(
        Benfut(
            codes[bus.id],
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


def _lookup[V](
    values: Mapping[tuple[int, int], V], key: tuple[int, int], name: str
) -> V:
    try:
        return values[key]
    except KeyError:
        raise ValueError(f"{name} has no value for {key}") from None


def ptoper_generation(
    first_stage: StageInfo,
    gnl_plants: Sequence[GnlPlant],
    first_stage_values: Mapping[tuple[int, int], GnlBlockValue],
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
    """One GNL plant's block whose generation differs between the scenarios."""

    code: int
    name: str
    block_id: int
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


def _unwritten(*problems: str) -> InfofcfOutcome:
    return InfofcfOutcome(None, None, SimulationGaps(problems=problems))


def build_infofcf(
    output_dir: Path,
    *,
    stages: Sequence[StageInfo],
    buses: Sequence[BusInfo],
    travel_time_codes: Sequence[int],
    gnl_plants: Sequence[GnlPlant],
    sb_codes: Sequence[int],
    sb_names: Sequence[str],
) -> InfofcfOutcome:
    """The bytes of ``infofcf.dat`` and ``ptoper.dat`` from the case's
    ``output/`` directory.

    A simulation that is absent, unreadable, incomplete, or whose GNL mean
    generation writes as negative in the first stage or in a block of the last
    leaves both files unwritten: the outcome then has no content and says why
    in ``gaps``. The submarket and width refusals
    apply only to a usable simulation. *buses* exclude the fictitious IV bus
    and *gnl_plants* ascend by code; see :func:`assemble_infofcf`.

    Raises:
        MappingError: see :func:`submarket_codes`.
        LayoutError: a value does not fit its column in the file.
    """
    grid = ExpectedGrid(
        stage_blocks=tuple((s.id, tuple(b.id for b in s.blocks)) for s in stages),
        bus_ids=tuple(bus.id for bus in buses),
        gnl_thermal_ids=tuple(plant.thermal_id for plant in gnl_plants),
    )
    try:
        run = read_novomodelo_simulation_run(output_dir)
        if run is None:
            return _unwritten("the case has no output/simulation directory")
        bus_prices = read_novomodelo_bus_block_prices(output_dir)
        generation = read_novomodelo_thermal_block_generation(output_dir)
        gaps = check_simulation(run, bus_prices, generation, grid)
        if not gaps.complete:
            return InfofcfOutcome(None, None, gaps)
        weights = read_novomodelo_scenario_weights(output_dir)
        gnl_values = gnl_block_values(generation, weights, stages[-1].id)
        first_stage_values = gnl_block_values(generation, weights, stages[0].id)
        bus_means = read_novomodelo_bus_means(output_dir, include_net_import=False)
    except NovomodeloReadError as exc:
        return _unwritten(
            f"output/simulation could not be read: {exception_reason(exc)}"
        )

    plant_blocks = [
        (plant, block.id, gnl_values[(plant.thermal_id, block.id)])
        for plant in gnl_plants
        for block in stages[-1].blocks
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
    for plant, block_id, value in plant_blocks:
        text = format_fixed(value.mean, label=f"GNL plant {plant.code} mean generation")
        if text.startswith("-"):
            negative.append(
                f"GNL plant {plant.code} ({plant.name}) has a negative mean"
                f" generation of {text} MW in block {block_id}"
            )
    if negative:
        return _unwritten(*negative)

    content = assemble_infofcf(
        stages=stages,
        buses=buses,
        sb_codes=sb_codes,
        sb_names=sb_names,
        travel_time_codes=travel_time_codes,
        gnl_plants=gnl_plants,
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
                block_id,
                value.mean,
                value.minimum,
                value.maximum,
            )
            for plant, block_id, value in plant_blocks
            if value.varies
        ),
        PtoperRecords(ptoper_records, render_ptoper(ptoper_records), ptoper_variation)
        if ptoper_records
        else None,
    )
