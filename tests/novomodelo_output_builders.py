"""Synthetic Novomodelo output writers for tests.

Each helper writes a small, hand-built slice of a Novomodelo case (simulation
partitions, ``stages.json``, ``system/`` entity lists, the inflow history, the
fitted inflow files, corrupt parquet files) under a caller-supplied directory.
:func:`build_solved_case` writes a whole case-level slice from one
:class:`SolvedCaseSpec`, and :func:`drop_partition`, :func:`drop_column` and
:func:`corrupt_file` damage the output it built.
Nothing here reads ``example/``.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from novomodelo_bridge.core.season_calendar import monthly_season_definitions
from novomodelo_bridge.novomodelo.cost_categories import (
    NOVOMODELO_COST_COMPONENT_COLUMNS,
)
from tests.conftest import hydro_with_group

GARBAGE_BYTES = b"this is definitely not a valid parquet file -- no PAR1 footer"


def write_corrupt_sim_parquet(output_dir: Path, entity: str) -> Path:
    """Create ``output/simulation/<entity>/scenario_id=0000/data.parquet``
    containing non-parquet garbage and return its path.
    """
    return write_corrupt_parquet(
        output_dir / "simulation" / entity / "scenario_id=0000" / "data.parquet"
    )


def write_hydro_bus_generation_partition(
    output_dir: Path,
    scenario_id: int,
    rows: list[dict[str, object]],
) -> Path:
    """Write a synthetic ``hydro_bus_generation`` scenario partition with pyarrow.

    *rows* are dicts with keys ``stage_id``, ``block_id`` (``None`` allowed
    for a stage-level row), ``hydro_id``, ``bus_id``, ``turbined_m3s``,
    ``generation_mw``, ``generation_mwh``. Returns the written
    ``data.parquet`` path.
    """
    part_dir = (
        output_dir
        / "simulation"
        / "hydro_bus_generation"
        / f"scenario_id={scenario_id:04d}"
    )
    part_dir.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "stage_id": pa.array([r["stage_id"] for r in rows], type=pa.int32()),
            "block_id": pa.array([r["block_id"] for r in rows], type=pa.int32()),
            "hydro_id": pa.array([r["hydro_id"] for r in rows], type=pa.int32()),
            "bus_id": pa.array([r["bus_id"] for r in rows], type=pa.int32()),
            "turbined_m3s": pa.array(
                [r["turbined_m3s"] for r in rows], type=pa.float64()
            ),
            "generation_mw": pa.array(
                [r["generation_mw"] for r in rows], type=pa.float64()
            ),
            "generation_mwh": pa.array(
                [r["generation_mwh"] for r in rows], type=pa.float64()
            ),
        }
    )
    path = part_dir / "data.parquet"
    pq.write_table(table, path)
    return path


def write_sim_entity_partition(
    output_dir: Path,
    entity: str,
    scenario_id: int,
    rows: Sequence[Mapping[str, object]],
) -> Path:
    """Write a synthetic hive-partitioned ``simulation/<entity>`` parquet.

    Column dtypes are inferred by pyarrow from the Python values in *rows*
    (unlike :func:`write_hydro_bus_generation_partition`, which pins the
    hydro_bus_generation partition's exact writer dtypes) -- fine here since these
    fixtures exercise the unchanged thermal/NCS/bus map-and-join branches,
    not the dtype-sensitive new hydro path.
    """
    part_dir = output_dir / "simulation" / entity / f"scenario_id={scenario_id:04d}"
    part_dir.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(list(rows))
    path = part_dir / "data.parquet"
    pq.write_table(table, path)
    return path


_STAGE_ONLY_COLUMNS = frozenset(
    {
        "incremental_inflow_m3s",
        "equivalent_productivity_mw_per_m3s",
        "accumulated_productivity_mw_per_m3s",
        "incremental_inflow_energy_mw",
        "storage_binding_code",
        "operative_state_code",
        "storage_violation_below_hm3",
        "filling_target_violation_hm3",
        "inflow_nonnegativity_slack_m3s",
        "water_withdrawal_violation_pos_m3s",
        "water_withdrawal_violation_neg_m3s",
    }
)
_INITIAL_COLUMNS = frozenset(
    {"storage_initial_hm3", "stored_energy_initial_mwh", "stored_energy_initial_mw"}
)
_FINAL_COLUMNS = frozenset(
    {"storage_final_hm3", "stored_energy_final_mwh", "stored_energy_final_mw"}
)
_MODE_DEPENDENT_COLUMNS = frozenset(
    {
        "water_value_per_hm3",
        "evaporation_m3s",
        "evaporation_violation_pos_m3s",
        "evaporation_violation_neg_m3s",
    }
)


def to_stage_row_layout(
    rows: Sequence[Mapping[str, object]],
    block_mode: Literal["parallel", "chronological"],
    entity: str = "hydro_id",
) -> list[dict[str, object]]:
    """The rows of a simulation entity file as 0.24.0 writes them, from the rows
    0.23 wrote, which hold every value on every block row.

    Each (``scenario_id``, ``stage_id``, *entity*) gets a stage row with a null
    ``block_id`` ahead of its block rows. Stage-level values move to the stage row
    and are null on the block rows. The storages and stored energies are on the
    stage row, the first block's initial one and the last block's final one, and
    stay on the block rows of a chronological stage. Water value and evaporation
    are on the stage row of a parallel stage and on the block rows of a
    chronological one. Every other column stays on the block rows.
    """
    groups: dict[tuple[object, ...], list[Mapping[str, object]]] = {}
    for row in rows:
        key = tuple(row.get(k) for k in ("scenario_id", "stage_id", entity))
        groups.setdefault(key, []).append(row)
    chronological = block_mode == "chronological"
    identity = {"scenario_id", "stage_id", "node_id", entity}
    from_first_block = identity | _STAGE_ONLY_COLUMNS | _INITIAL_COLUMNS
    left_on_blocks = _STAGE_ONLY_COLUMNS
    if not chronological:
        from_first_block |= _MODE_DEPENDENT_COLUMNS
        left_on_blocks |= _INITIAL_COLUMNS | _FINAL_COLUMNS | _MODE_DEPENDENT_COLUMNS
    laid_out: list[dict[str, object]] = []
    for blocks in groups.values():
        first, last = blocks[0], blocks[-1]
        stage_row: dict[str, object] = {}
        for column in first:
            if column in _FINAL_COLUMNS:
                stage_row[column] = last[column]
            elif column in from_first_block:
                stage_row[column] = first[column]
            else:
                stage_row[column] = None
        laid_out.append(stage_row)
        laid_out.extend(
            {c: None if c in left_on_blocks else v for c, v in block.items()}
            for block in blocks
        )
    return laid_out


def _month_start(start_month: str, offset: int) -> str:
    year, month = map(int, start_month.split("-"))
    years, month_index = divmod(month - 1 + offset, 12)
    return f"{year + years:04d}-{month_index + 1:02d}-01"


def write_stages_json(
    case_dir: Path,
    stage_blocks: dict[int, list[tuple[int, float]]],
    *,
    start_month: str | None = None,
) -> Path:
    """Write a minimal ``stages.json`` at the case-dir level.

    *stage_blocks* maps ``stage_id -> [(block_id, hours), ...]``. With
    *start_month* (``"YYYY-MM"``) each stage also gets a ``start_date``, the first
    day of that month plus the stage's position in *stage_blocks*.
    """
    data = {
        "stages": [
            {
                "id": stage_id,
                "blocks": [{"id": bid, "hours": hours} for bid, hours in blocks],
                **(
                    {}
                    if start_month is None
                    else {"start_date": _month_start(start_month, position)}
                ),
            }
            for position, (stage_id, blocks) in enumerate(stage_blocks.items())
        ]
    }
    path = case_dir / "stages.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def write_infofcf_simulation(
    case_dir: Path,
    *,
    scenarios: Sequence[int],
    stage_blocks: dict[int, list[tuple[int, float]]],
    bus_ids: Sequence[int],
    gnl_thermal_ids: Sequence[int],
    spot_price: Callable[[int, int, int, int], float],
    generation: Callable[[int, int, int, int], float],
    probabilities: Sequence[float] | None = None,
    lanes: Sequence[tuple[int, date, date]] = (),
    decision: Callable[[int, int], float] = lambda _scenario, _thermal: 0.0,
) -> Path:
    """Write a simulation with a price per bus and a generation per GNL thermal
    for every scenario, stage and block, and return the case's ``output/``.

    *stage_blocks* is as in :func:`write_stages_json` and matches the case's
    ``stages.json``, which the caller writes. *spot_price* and
    *generation* take ``(scenario, stage, block, entity)``. *probabilities*
    follow *scenarios*, and are null when omitted. Each ``(thermal, start,
    end)`` of *lanes* gets, in every scenario, an anticipated lane decided in
    the first stage for that delivery, of ``decision(scenario, thermal)`` MW.
    """
    output = case_dir / "output"
    grid = [
        (stage_id, block_id)
        for stage_id, blocks in stage_blocks.items()
        for block_id, _ in blocks
    ]
    for scenario in scenarios:
        write_sim_entity_partition(
            output,
            "buses",
            scenario,
            [
                {
                    "stage_id": stage_id,
                    "block_id": block_id,
                    "bus_id": bus_id,
                    "spot_price": spot_price(scenario, stage_id, block_id, bus_id),
                }
                for stage_id, block_id in grid
                for bus_id in bus_ids
            ],
        )
        write_sim_entity_partition(
            output,
            "thermals",
            scenario,
            [
                {
                    "stage_id": stage_id,
                    "block_id": block_id,
                    "thermal_id": thermal_id,
                    "generation_mw": generation(
                        scenario, stage_id, block_id, thermal_id
                    ),
                    "is_anticipated": True,
                }
                for stage_id, block_id in grid
                for thermal_id in gnl_thermal_ids
            ],
        )
        if lanes:
            write_sim_entity_partition(
                output,
                "anticipated_lanes",
                scenario,
                [
                    {
                        "stage_id": min(stage_blocks),
                        "node_id": 0,
                        "thermal_id": thermal_id,
                        "deposited_decision_mw": decision(scenario, thermal_id),
                        "carried_committed_mw": decision(scenario, thermal_id),
                        "delivery_start_date": start,
                        "delivery_end_date": end,
                    }
                    for thermal_id, start, end in lanes
                ],
            )
    _write_json(
        output / "simulation" / "metadata.json",
        {"status": "complete", "scenarios": {"failed": 0}},
    )
    pq.write_table(
        pa.table(
            {
                "scenario_id": pa.array(scenarios, type=pa.int32()),
                "probability": pa.array(
                    [None] * len(scenarios) if probabilities is None else probabilities,
                    type=pa.float64(),
                ),
            }
        ),
        output / "simulation" / "scenario_summary.parquet",
    )
    return output


def write_entity_bus_json(
    case_dir: Path, entity: str, entries: list[dict[str, int]]
) -> Path:
    """Write a minimal ``system/<entity>.json`` with ``id``/``bus_id`` entries."""
    path = case_dir / "system" / f"{entity}.json"
    _write_json(path, {entity: entries})
    return path


def write_minimal_hydros_json(case_dir: Path, hydros: list[dict[str, object]]) -> Path:
    """Write a minimal ``system/hydros.json`` (physics fields only, no bus)."""
    path = case_dir / "system" / "hydros.json"
    _write_json(path, {"hydros": hydros})
    return path


def write_storage_bounds(
    case_dir: Path,
    rows: list[tuple[int, int, int | None, float, float]],
) -> Path:
    """Write ``constraints/hydro_bounds.parquet`` with *rows*
    ``(hydro_id, stage_id, block_id, min_storage_hm3, max_storage_hm3)`` and
    return its path; ``block_id`` is null on a stage-level storage row.
    """
    path = case_dir / "constraints" / "hydro_bounds.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        rows,
        schema={
            "hydro_id": pl.Int32,
            "stage_id": pl.Int32,
            "block_id": pl.Int32,
            "min_storage_hm3": pl.Float64,
            "max_storage_hm3": pl.Float64,
        },
        orient="row",
    ).write_parquet(path)
    return path


def write_corrupt_parquet(path: Path) -> Path:
    """Create a corrupt parquet at *path* (parents made) and return it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(GARBAGE_BYTES)
    return path


@dataclass(frozen=True)
class SolvedCaseSpec:
    """What :func:`build_solved_case` writes.

    By default an entity's id is ``id_offset`` plus its position in its tuple,
    so two specs with equal names and different offsets disagree on every id.
    The default ``id_offset`` numbers from 1, as a deck's codes do;
    ``id_offset=0`` gives the case converted before 0.24.0, numbered by position
    from 0. ``hydro_ids``, ``thermal_ids`` and ``bus_ids`` replace the ids of their
    family with deck codes, one per entity, which a test whose case must pass a
    case check or pair with a deck by code needs. Every hydro sits on
    the first bus and every thermal on the last. From two hydros on, one
    pumping station moves water from the first hydro to the second. *lines*
    holds ``(line name, source bus name, target bus name)``. *scale* multiplies
    the convergence bounds and their standard deviation, and every simulated
    flow, price and cost. A simulated value depends on the entity's position,
    never its id. *scenarios* is the number of simulated scenarios, all of
    equal weight. *fpha_planes* writes two production hyperplanes per hydro
    and stage.
    *load_stats* writes the case's seasonal load statistics, one row per bus
    and stage, and *non_controllables* one source per name on the first bus
    with its simulated generation; both are off by default. *start_month*
    (``"YYYY-MM"``) gives each stage a ``start_date``, one month apart from that
    month on. *seeded_lags_z0* maps a hydro id to the standardised initial inflow
    state of the plant: the raw lags of the first stage are written as
    ``mean + z0 * std`` of the season of each lag, from the seasons
    :func:`write_monthly_stage_seasons` gives and the model
    :func:`write_fitted_inflow` writes; ``None`` writes no
    ``simulation/inflow_lags``.
    """

    hydros: tuple[str, ...] = ("FURNAS", "ITAIPU")
    thermals: tuple[str, ...] = ("GAS_A",)
    buses: tuple[str, ...] = ("SUDESTE", "SUL")
    lines: tuple[tuple[str, str, str], ...] = (("SE-S", "SUDESTE", "SUL"),)
    id_offset: int = 1
    hydro_ids: tuple[int, ...] | None = None
    thermal_ids: tuple[int, ...] | None = None
    bus_ids: tuple[int, ...] | None = None
    stages: int = 2
    iterations: int = 3
    scenarios: int = 2
    scale: float = 1.0
    fpha_planes: bool = True
    upper_bound_kind: str = "statistical"
    software_version: str | None = "0.21.0"
    version_key: str = "software_version"
    risk_measure: str | dict[str, Any] = "expectation"
    load_stats: bool = False
    non_controllables: tuple[str, ...] = ()
    start_month: str | None = None
    seeded_lags_z0: Mapping[int, float] | None = None


_VERSION_KEYS = ("software_version", "cobre_version")
_BLOCK_HOURS = 744.0


def build_solved_case(case_dir: Path, spec: SolvedCaseSpec = SolvedCaseSpec()) -> Path:
    """Write the case-level files, training files, simulation partitions and
    FPHA hyperplanes of a solved case under *case_dir* and return
    ``case_dir / "output"``. A spec with two hydros or more also gets the
    station of :class:`SolvedCaseSpec` and its simulated pumped flow.

    Raises :class:`ValueError` before writing when *spec* names a line bus
    outside ``spec.buses`` or a ``version_key`` this builder does not know. An
    entity list that is empty leaves its simulation partition out, as novomodelo
    does.
    """
    _check_spec(spec)
    output = case_dir / "output"
    _write_stages(case_dir, spec)
    _write_system(case_dir, spec)
    _write_training(output / "training", spec)
    _write_simulation(output, spec)
    if spec.fpha_planes:
        _write_fpha(output / "hydro_models", spec)
    if spec.load_stats:
        _write_load_stats(case_dir / "scenarios", spec)
    return output


def _check_spec(spec: SolvedCaseSpec) -> None:
    if spec.version_key not in _VERSION_KEYS:
        raise ValueError(
            f"version_key must be one of {_VERSION_KEYS}, got {spec.version_key!r}"
        )
    for field_name, family, ids, names in (
        ("hydro_ids", "hydros", spec.hydro_ids, spec.hydros),
        ("thermal_ids", "thermals", spec.thermal_ids, spec.thermals),
        ("bus_ids", "buses", spec.bus_ids, spec.buses),
    ):
        if ids is not None and len(ids) != len(names):
            raise ValueError(
                f"{field_name} holds {len(ids)} ids for {len(names)} {family}"
            )
    for name, source, target in spec.lines:
        if source not in spec.buses or target not in spec.buses:
            raise ValueError(
                f"line {name!r} joins {source!r} to {target!r}, "
                f"not both in spec.buses {spec.buses}"
            )


def _entity_id(spec: SolvedCaseSpec, id_column: str, position: int) -> int:
    ids = {
        "hydro_id": spec.hydro_ids,
        "thermal_id": spec.thermal_ids,
        "bus_id": spec.bus_ids,
    }.get(id_column)
    if ids is None:
        return spec.id_offset + position
    return ids[position]


def _hydro_id(spec: SolvedCaseSpec, position: int) -> int:
    return _entity_id(spec, "hydro_id", position)


def _pumping_stations(spec: SolvedCaseSpec) -> list[dict[str, Any]]:
    if len(spec.hydros) < 2:
        return []
    return [
        {
            "id": spec.id_offset,
            "name": "PUMP_A",
            "bus_id": _entity_id(spec, "bus_id", 0),
            "source_hydro_id": _hydro_id(spec, 0),
            "destination_hydro_id": _hydro_id(spec, 1),
            "consumption_mw_per_m3s": 0.5,
            "flow": {"min_m3s": 0.0, "max_m3s": 100.0},
        }
    ]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_stages(case_dir: Path, spec: SolvedCaseSpec) -> None:
    _write_json(
        case_dir / "stages.json",
        {
            "stages": [
                {
                    "id": stage_id,
                    "blocks": [{"id": 0, "hours": _BLOCK_HOURS}],
                    "risk_measure": spec.risk_measure,
                    **(
                        {}
                        if spec.start_month is None
                        else {"start_date": _month_start(spec.start_month, stage_id)}
                    ),
                }
                for stage_id in range(spec.stages)
            ]
        },
    )


def _write_system(case_dir: Path, spec: SolvedCaseSpec) -> None:
    bus_ids = {name: _entity_id(spec, "bus_id", i) for i, name in enumerate(spec.buses)}
    first_bus, last_bus = bus_ids[spec.buses[0]], bus_ids[spec.buses[-1]]
    hydros = []
    for i, name in enumerate(spec.hydros):
        hydro = hydro_with_group(
            _hydro_id(spec, i),
            first_bus,
            name=name,
            max_generation_mw=1000.0,
            max_turbined_m3s=12000.0,
            reservoir={"min_storage_hm3": 100.0, "max_storage_hm3": 5000.0},
        )
        hydro["generation"]["productivity_mw_per_m3s"] = 0.08
        hydros.append(hydro)
    thermals = [
        {
            "id": _entity_id(spec, "thermal_id", i),
            "name": name,
            "bus_id": last_bus,
            "cost_per_mwh": 200.0,
            "generation": {"min_mw": 0.0, "max_mw": 300.0},
        }
        for i, name in enumerate(spec.thermals)
    ]
    lines = [
        {
            "id": spec.id_offset + i,
            "name": name,
            "source_bus_id": bus_ids[source],
            "target_bus_id": bus_ids[target],
        }
        for i, (name, source, target) in enumerate(spec.lines)
    ]
    system = case_dir / "system"
    _write_json(system / "hydros.json", {"hydros": hydros})
    _write_json(
        system / "buses.json",
        {"buses": [{"id": bus_ids[name], "name": name} for name in spec.buses]},
    )
    _write_json(system / "thermals.json", {"thermals": thermals})
    _write_json(system / "lines.json", {"lines": lines})
    if stations := _pumping_stations(spec):
        _write_json(system / "pumping_stations.json", {"pumping_stations": stations})
    if spec.non_controllables:
        _write_json(
            system / "non_controllable_sources.json",
            {
                "non_controllable_sources": [
                    {"id": spec.id_offset + i, "name": name, "bus_id": first_bus}
                    for i, name in enumerate(spec.non_controllables)
                ]
            },
        )


def _write_training(training_dir: Path, spec: SolvedCaseSpec) -> None:
    metadata: dict[str, Any] = {"duration_seconds": 0.3 * spec.iterations}
    if spec.software_version is not None:
        metadata[spec.version_key] = spec.software_version
    _write_json(training_dir / "metadata.json", metadata)
    pq.write_table(_convergence_table(spec), training_dir / "convergence.parquet")


def _convergence_table(spec: SolvedCaseSpec) -> pa.Table:
    n = spec.iterations
    iterations = range(1, n + 1)
    lower = [spec.scale * 1.0e9 * (1 - 0.5**k) for k in iterations]
    upper = [spec.scale * 1.0e9 * (1 + 0.5**k) for k in iterations]
    std = None if spec.upper_bound_kind == "exact" else spec.scale * 1.0e7
    columns: dict[str, pa.Array] = {
        "iteration": pa.array(iterations, type=pa.int32()),
        "lower_bound": pa.array(lower, type=pa.float64()),
        "upper_bound": pa.array(upper, type=pa.float64()),
        "upper_bound_std": pa.array([std] * n, type=pa.float64()),
        "upper_bound_kind": pa.array([spec.upper_bound_kind] * n, type=pa.string()),
    }
    columns["gap_percent"] = pa.array(
        [100 * (hi - lo) / lo for lo, hi in zip(lower, upper, strict=True)],
        type=pa.float64(),
    )
    columns["time_forward_ms"] = pa.array([100] * n, type=pa.int64())
    columns["time_backward_ms"] = pa.array([200] * n, type=pa.int64())
    columns["time_total_ms"] = pa.array([300] * n, type=pa.int64())
    columns["forward_passes"] = pa.array([5] * n, type=pa.int32())
    return pa.table(columns)


#: Each ``_*_BASES`` maps a column to its value at position 0, stage 0,
#: scenario 0 and scale 1; see :func:`_pattern`.
_HYDRO_BASES: dict[str, float] = {
    "generation_mw": 400.0,
    "generation_mwh": 400.0 * _BLOCK_HOURS,
    "turbined_m3s": 5000.0,
    "spillage_m3s": 50.0,
    "evaporation_m3s": 5.0,
    "outflow_m3s": 5050.0,
    "total_inflow_m3s": 5100.0,
    "incremental_inflow_m3s": 600.0,
    "storage_initial_hm3": 2000.0,
    "storage_final_hm3": 2100.0,
    "water_value_per_hm3": 1.5,
    "stored_energy_initial_mwh": 3.0e6,
    "stored_energy_final_mwh": 3.1e6,
    "incremental_inflow_energy_mw": 50.0,
    "evaporation_violation_pos_m3s": 0.0,
    "evaporation_violation_neg_m3s": 0.0,
    "water_withdrawal_violation_pos_m3s": 0.0,
    "water_withdrawal_violation_neg_m3s": 0.0,
    "inflow_nonnegativity_slack_m3s": 0.0,
    "diverted_outflow_m3s": 0.0,
    "diverted_inflow_m3s": 0.0,
    "turbined_slack_m3s": 0.0,
    "outflow_slack_below_m3s": 0.0,
}
_HYDRO_BUS_COLUMNS = (
    "stage_id",
    "block_id",
    "hydro_id",
    "turbined_m3s",
    "generation_mw",
    "generation_mwh",
)
_THERMAL_BASES: dict[str, float] = {"generation_mw": 150.0}
_PUMPING_BASES: dict[str, float] = {"pumped_flow_m3s": 10.0}
_BUS_BASES: dict[str, float] = {
    "spot_price": 100.0,
    "deficit_mw": 0.0,
    "excess_mw": 0.0,
    "load_mw": 1000.0,
}
_EXCHANGE_BASES: dict[str, float] = {"net_flow_mw": 300.0}
_NON_CONTROLLABLE_BASES: dict[str, float] = {"generation_mw": 100.0}
_COST_BASES: dict[str, float] = {
    **dict.fromkeys(NOVOMODELO_COST_COMPONENT_COLUMNS, 1.0e3),
    "thermal_cost": 5.0e6,
}
_FUTURE_COST = 4.0e9
#: Coefficients stay out of the ``_*_BASES``: unlike a flow, price or cost,
#: they do not follow ``SolvedCaseSpec.scale``.
_EQUIVALENT_PRODUCTIVITY_MW_PER_M3S = 0.08
_ACCUMULATED_PRODUCTIVITY_MW_PER_M3S = 0.08
_DISCOUNT_PER_STAGE = 0.99
_FPHA_PLANES_PER_HYDRO_STAGE = 2
_FPHA_SCHEMA = pa.schema(
    [
        ("hydro_id", pa.int32()),
        ("stage_id", pa.int32()),
        ("plane_id", pa.int32()),
        ("gamma_0", pa.float64()),
        ("gamma_v", pa.float64()),
        ("gamma_q", pa.float64()),
        ("gamma_s", pa.float64()),
        ("kappa", pa.float64()),
    ]
)


def _pattern(
    base: float, position: int, stage: int, scenario: int, scale: float
) -> float:
    return base * (1 + position) * (1 + 0.1 * stage) * (1 + 0.05 * scenario) * scale


def _rows(
    spec: SolvedCaseSpec,
    scenario: int,
    count: int,
    id_column: str,
    bases: dict[str, float],
) -> list[dict[str, object]]:
    return [
        {
            "stage_id": stage,
            "block_id": 0,
            id_column: _entity_id(spec, id_column, position),
            **{
                column: _pattern(base, position, stage, scenario, spec.scale)
                for column, base in bases.items()
            },
        }
        for stage in range(spec.stages)
        for position in range(count)
    ]


def _hydro_rows(spec: SolvedCaseSpec, scenario: int) -> list[dict[str, object]]:
    rows = _rows(spec, scenario, len(spec.hydros), "hydro_id", _HYDRO_BASES)
    return [
        {
            **row,
            "equivalent_productivity_mw_per_m3s": _EQUIVALENT_PRODUCTIVITY_MW_PER_M3S,
            "accumulated_productivity_mw_per_m3s": (
                _ACCUMULATED_PRODUCTIVITY_MW_PER_M3S
            ),
        }
        for row in rows
    ]


def _hydro_bus_generation_rows(
    spec: SolvedCaseSpec, hydro_rows: list[dict[str, object]]
) -> list[dict[str, object]]:
    return [
        {
            **{c: row[c] for c in _HYDRO_BUS_COLUMNS},
            "bus_id": _entity_id(spec, "bus_id", 0),
        }
        for row in hydro_rows
    ]


def _cost_rows(spec: SolvedCaseSpec, scenario: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for stage in range(spec.stages):
        components = {
            column: _pattern(base, 0, stage, scenario, spec.scale)
            for column, base in _COST_BASES.items()
        }
        immediate = sum(components.values())
        future = _pattern(_FUTURE_COST, 0, stage, scenario, spec.scale)
        rows.append(
            {
                "stage_id": stage,
                "block_id": 0,
                **components,
                "immediate_cost": immediate,
                "future_cost": future,
                "total_cost": immediate + future,
                "discount_factor": _DISCOUNT_PER_STAGE**stage,
            }
        )
    return rows


def _write_simulation(output: Path, spec: SolvedCaseSpec) -> None:
    for scenario in range(spec.scenarios):
        hydros = _hydro_rows(spec, scenario)
        if hydros:
            write_hydro_bus_generation_partition(
                output, scenario, _hydro_bus_generation_rows(spec, hydros)
            )
        if spec.seeded_lags_z0 is not None:
            write_sim_entity_partition(
                output, "inflow_lags", scenario, _seeded_lag_rows(spec.seeded_lags_z0)
            )
        partitions = {
            "hydros": hydros,
            "thermals": _rows(
                spec, scenario, len(spec.thermals), "thermal_id", _THERMAL_BASES
            ),
            "buses": _rows(spec, scenario, len(spec.buses), "bus_id", _BUS_BASES),
            "exchanges": _rows(
                spec, scenario, len(spec.lines), "line_id", _EXCHANGE_BASES
            ),
            "non_controllables": _rows(
                spec,
                scenario,
                len(spec.non_controllables),
                "non_controllable_id",
                _NON_CONTROLLABLE_BASES,
            ),
            "pumping_stations": _rows(
                spec,
                scenario,
                len(_pumping_stations(spec)),
                "pumping_station_id",
                _PUMPING_BASES,
            ),
            "costs": _cost_rows(spec, scenario),
        }
        for entity, rows in partitions.items():
            if rows:
                write_sim_entity_partition(output, entity, scenario, rows)
    pq.write_table(
        pa.table(
            {
                "scenario_id": pa.array(range(spec.scenarios), type=pa.int32()),
                "probability": pa.array([None] * spec.scenarios, type=pa.float64()),
            }
        ),
        output / "simulation" / "scenario_summary.parquet",
    )


_CYCLE = 12
_FIRST_SEASON = 0
_SEEDED_LAGS = 12
_FITTED_CORRELATION = 0.3


def _inflow_mean(hydro_id: int, season: int) -> float:
    return 100.0 * (1 + hydro_id) + 10.0 * season


def _inflow_std(hydro_id: int, season: int) -> float:
    return 0.2 * _inflow_mean(hydro_id, season)


def _seeded_lag_rows(z0: Mapping[int, float]) -> list[dict[str, object]]:
    def raw(hydro_id: int, lag: int) -> float:
        season = (_FIRST_SEASON - 1 - lag) % _CYCLE
        return _inflow_mean(hydro_id, season) + z0[hydro_id] * _inflow_std(
            hydro_id, season
        )

    return [
        {
            "stage_id": 0,
            "node_id": 0,
            "hydro_id": hydro_id,
            "lag_index": lag,
            "inflow_m3s": raw(hydro_id, lag),
        }
        for hydro_id in z0
        for lag in range(_SEEDED_LAGS)
    ]


def write_monthly_stage_seasons(case_dir: Path, stages_per_season: int = 1) -> Path:
    """Add the monthly ``season_definitions`` to ``stages.json`` and a
    ``season_id`` to each stage: the first stage is January, season 0, and the
    seasons cycle from there, each lasting *stages_per_season* consecutive stages.
    Returns the file's path."""
    path = case_dir / "stages.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    for position, stage in enumerate(document["stages"]):
        stage["season_id"] = (_FIRST_SEASON + position // stages_per_season) % _CYCLE
    document["season_definitions"] = monthly_season_definitions()
    _write_json(path, document)
    return path


def write_inflow_history(
    case_dir: Path,
    hydro_ids: Sequence[int],
    *,
    first_year: int = 1991,
    years: int = 30,
    partial_months: Mapping[int, tuple[int, int]] | None = None,
) -> Path:
    """Write ``scenarios/inflow_history.parquet``: one window per plant and
    calendar month, for *years* whole years from January of *first_year*.

    A value is the plant's season mean of :func:`write_fitted_inflow` plus a
    deviation of at most one std that varies with the year. *partial_months*
    maps a plant to the ``(year, month)`` whose window stops on the 15th, so the
    plant covers that month in part. Returns the file's path.
    """
    rows = []
    for hydro_id in hydro_ids:
        for year in range(first_year, first_year + years):
            deviation = ((year * 7 + hydro_id * 3) % 11 - 5) / 5.0
            for month in range(1, 13):
                season = month - 1
                is_partial = (partial_months or {}).get(hydro_id) == (year, month)
                rows.append(
                    (
                        hydro_id,
                        date(year, month, 1),
                        date(year, month, 15)
                        if is_partial
                        else date(year + month // 12, month % 12 + 1, 1),
                        _inflow_mean(hydro_id, season)
                        + deviation * _inflow_std(hydro_id, season),
                    )
                )
    path = case_dir / "scenarios" / "inflow_history.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "hydro_id": pa.array([r[0] for r in rows], type=pa.int32()),
                "start_date": pa.array([r[1] for r in rows], type=pa.date32()),
                "end_date": pa.array([r[2] for r in rows], type=pa.date32()),
                "value_m3s": pa.array([r[3] for r in rows], type=pa.float64()),
            }
        ),
        path,
    )
    return path


def write_fitted_inflow(
    output_dir: Path,
    hydro_ids: Sequence[int],
    stages: int,
    psi: float = 0.5,
    stages_per_season: int = 1,
) -> Path:
    """Write the fitted inflow model of *hydro_ids* over *stages* stages to
    ``stochastic/`` below *output_dir*, the seasons of
    :func:`write_monthly_stage_seasons` for the same *stages_per_season*, and
    return that directory.

    Every plant is PAR(1) with the standardised coefficient *psi* in each
    season, has the season mean and std of the inflow history and shares one
    correlation group with the others, so no season varies between its stages.
    """
    keys = [(hydro_id, stage) for hydro_id in hydro_ids for stage in range(stages)]
    seasons = [
        (_FIRST_SEASON + stage // stages_per_season) % _CYCLE for _, stage in keys
    ]
    hydro_column = pa.array([hydro_id for hydro_id, _ in keys], type=pa.int32())
    stage_column = pa.array([stage for _, stage in keys], type=pa.int32())
    stochastic = output_dir / "stochastic"
    stochastic.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "hydro_id": hydro_column,
                "stage_id": stage_column,
                "mean_m3s": pa.array(
                    [_inflow_mean(h, s) for (h, _), s in zip(keys, seasons)],
                    type=pa.float64(),
                ),
                "std_m3s": pa.array(
                    [_inflow_std(h, s) for (h, _), s in zip(keys, seasons)],
                    type=pa.float64(),
                ),
            }
        ),
        stochastic / "inflow_seasonal_stats.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "hydro_id": hydro_column,
                "stage_id": stage_column,
                "lag": pa.array([1] * len(keys), type=pa.int32()),
                "coefficient": pa.array([psi] * len(keys), type=pa.float64()),
            }
        ),
        stochastic / "inflow_ar_coefficients.parquet",
    )
    _write_json(
        stochastic / "correlation.json",
        {
            "method": "spectral",
            "profiles": {
                "default": {
                    "correlation_groups": [
                        {
                            "entities": [
                                {"type": "inflow", "id": hydro_id}
                                for hydro_id in hydro_ids
                            ],
                            "matrix": [
                                [
                                    1.0 if i == j else _FITTED_CORRELATION
                                    for j in range(len(hydro_ids))
                                ]
                                for i in range(len(hydro_ids))
                            ],
                        }
                    ]
                }
            },
            "schedule": [],
        },
    )
    return stochastic


def _write_fpha(hydro_models_dir: Path, spec: SolvedCaseSpec) -> None:
    rows = [
        {
            "hydro_id": _hydro_id(spec, position),
            "stage_id": stage,
            "plane_id": plane,
            "gamma_0": 10.0 * (1 + position) * (1 + 0.1 * stage) * (1 + plane),
            "gamma_v": 1.0e-3,
            "gamma_q": 0.08 * (1 + plane),
            "gamma_s": -0.01,
            "kappa": 1.0,
        }
        for stage in range(spec.stages)
        for position in range(len(spec.hydros))
        for plane in range(_FPHA_PLANES_PER_HYDRO_STAGE)
    ]
    hydro_models_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(rows, schema=_FPHA_SCHEMA),
        hydro_models_dir / "fpha_hyperplanes.parquet",
    )


def _write_load_stats(scenarios_dir: Path, spec: SolvedCaseSpec) -> None:
    stats = [
        (
            _entity_id(spec, "bus_id", position),
            stage,
            _pattern(_BUS_BASES["load_mw"], position, stage, 0, spec.scale),
        )
        for stage in range(spec.stages)
        for position in range(len(spec.buses))
    ]
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "bus_id": pa.array([s[0] for s in stats], type=pa.int32()),
                "stage_id": pa.array([s[1] for s in stats], type=pa.int32()),
                "mean_mw": pa.array([s[2] for s in stats], type=pa.float64()),
                "std_mw": pa.array([0.0] * len(stats), type=pa.float64()),
            }
        ),
        scenarios_dir / "load_seasonal_stats.parquet",
    )


def _existing(output_dir: Path, relative: str) -> Path:
    root = output_dir.resolve()
    target = (output_dir / relative).resolve()
    if root not in target.parents or not target.exists():
        raise FileNotFoundError(f"no {relative!r} under {output_dir}")
    return target


def _parquet_files(target: Path) -> list[Path]:
    files = [target] if target.is_file() else sorted(target.rglob("data.parquet"))
    if not files:
        raise FileNotFoundError(f"no data.parquet below {target}")
    return files


def drop_partition(output_dir: Path, relative: str) -> None:
    """Delete the directory or file *relative* to *output_dir*, such as
    ``simulation/thermals`` or ``training/convergence.parquet``.

    Raises :class:`FileNotFoundError` when *relative* does not name a path
    below *output_dir*.
    """
    target = _existing(output_dir, relative)
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink()


def drop_column(output_dir: Path, relative: str, column: str) -> None:
    """Rewrite without *column* the parquet file *relative* to *output_dir*, or
    every ``data.parquet`` below that directory.

    Raises :class:`FileNotFoundError` when *relative* does not name a path
    below *output_dir*, and :class:`KeyError`, before any file is rewritten,
    when a file lacks *column*.
    """
    tables = {
        path: pq.read_table(path, partitioning=None)
        for path in _parquet_files(_existing(output_dir, relative))
    }
    for path, table in tables.items():
        if column not in table.column_names:
            raise KeyError(f"{column!r} is not a column of {path}")
    for path, table in tables.items():
        pq.write_table(table.drop_columns([column]), path)


def corrupt_file(output_dir: Path, relative: str) -> None:
    """Overwrite with :data:`GARBAGE_BYTES` the parquet file *relative* to
    *output_dir*, or the first ``data.parquet`` below that directory.

    Raises :class:`FileNotFoundError` when *relative* does not name a path
    below *output_dir*.
    """
    _parquet_files(_existing(output_dir, relative))[0].write_bytes(GARBAGE_BYTES)
