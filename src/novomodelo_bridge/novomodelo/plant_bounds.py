"""Each hydro and thermal plant's bounds per stage, for the plant charts.

A hydro's storage, turbined flow, outflow and generation bounds and a thermal's
generation bounds come from novomodelo's LP-bounds dump when it is usable. The
case files give a hydro's spillage and diversion, and every bound when the dump
is absent or unusable: the plant's own value in ``system/``, overridden by the
stage row, then the block row, of its ``constraints/`` file, as novomodelo
resolves it.

A block takes its block row, else the stage row; a stage's bound is the
block-hours-weighted mean of its blocks, the weighting of the simulated series
it is drawn against, never the stage row alone and never a single block. A side
with no value, or an unbounded one, in any block is unbounded for the stage: a
null cell, drawn as no line. A plant without a diversion channel keeps a closed
diversion whatever an override says. A plant's pumped-out, pumped-in and
diverted-inflow bounds are the sums of the bounds of the flows it aggregates,
its stations' (from the dump, else the case files) and its diversion channels',
each side null when any summed flow is unbounded there or the plant has none.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from novomodelo_bridge.core.diagnostics import (
    emit,
    report_file_missing_diagnostic,
    report_file_unreadable_diagnostic,
)
from novomodelo_bridge.core.tolerances import is_effectively_infinite
from novomodelo_bridge.novomodelo.case_io import case_dir_for
from novomodelo_bridge.novomodelo.readers import (
    NovomodeloReadError,
    _missing_columns,
    read_novomodelo_block_hours,
    read_novomodelo_hydros,
    read_novomodelo_pumping_stations,
    read_novomodelo_thermals,
)

_LOG = logging.getLogger(__name__)

#: Each hydro simulation column that has bounds, with its (min, max) bound columns.
HYDRO_BOUND_COLUMNS: Mapping[str, tuple[str, str]] = {
    "storage_final_hm3": ("min_storage_hm3", "max_storage_hm3"),
    "turbined_m3s": ("min_turbined_m3s", "max_turbined_m3s"),
    "outflow_m3s": ("min_outflow_m3s", "max_outflow_m3s"),
    "generation_mw": ("min_generation_mw", "max_generation_mw"),
    "spillage_m3s": ("min_spillage_m3s", "max_spillage_m3s"),
    "diverted_outflow_m3s": (
        "min_diverted_outflow_m3s",
        "max_diverted_outflow_m3s",
    ),
    "diverted_inflow_m3s": ("min_diverted_inflow_m3s", "max_diverted_inflow_m3s"),
    "pumped_out_m3s": ("min_pumped_out_m3s", "max_pumped_out_m3s"),
    "pumped_in_m3s": ("min_pumped_in_m3s", "max_pumped_in_m3s"),
}

#: Each thermal simulation column that has bounds, with its (min, max) bound columns.
THERMAL_BOUND_COLUMNS: Mapping[str, tuple[str, str]] = {
    "generation_mw": ("min_generation_mw", "max_generation_mw"),
}

_AGGREGATE_COLUMNS = ("diverted_inflow_m3s", "pumped_out_m3s", "pumped_in_m3s")
_HYDRO_COLUMNS = [
    c
    for key, pair in HYDRO_BOUND_COLUMNS.items()
    if key not in _AGGREGATE_COLUMNS
    for c in pair
]
_THERMAL_COLUMNS = [c for pair in THERMAL_BOUND_COLUMNS.values() for c in pair]
_STORAGE_COLUMNS = HYDRO_BOUND_COLUMNS["storage_final_hm3"]

_DUMP_FILE = "output/training/dictionaries/bounds.parquet"
_DUMP_EFFECT = (
    "the plant charts draw the bounds the case files declare in place of those "
    "the LP applied."
)
_DUMP_REQUIRED = (
    "entity_type_code",
    "entity_id",
    "stage_id",
    "bound_type_code",
    "bound_value",
)
_DUMP_HYDRO, _DUMP_THERMAL, _DUMP_PUMPING = 0, 1, 4
_HYDRO_DUMP_CODES = {
    0: "min_storage_hm3",
    1: "max_storage_hm3",
    2: "min_turbined_m3s",
    3: "max_turbined_m3s",
    4: "min_outflow_m3s",
    5: "max_outflow_m3s",
    6: "min_generation_mw",
    7: "max_generation_mw",
}
_THERMAL_DUMP_CODES = {6: "min_generation_mw", 7: "max_generation_mw"}
_PUMPING_DUMP_CODES = {8: "min_flow_m3s", 9: "max_flow_m3s"}

#: Bound column to its place in a plant of ``hydros.json`` / ``thermals.json``.
_HYDRO_PLANT_VALUES: Mapping[str, tuple[str, str]] = {
    "min_storage_hm3": ("reservoir", "min_storage_hm3"),
    "max_storage_hm3": ("reservoir", "max_storage_hm3"),
    "min_turbined_m3s": ("generation", "min_turbined_m3s"),
    "max_turbined_m3s": ("generation", "max_turbined_m3s"),
    "min_outflow_m3s": ("outflow", "min_outflow_m3s"),
    "max_outflow_m3s": ("outflow", "max_outflow_m3s"),
    "min_generation_mw": ("generation", "min_generation_mw"),
    "max_generation_mw": ("generation", "max_generation_mw"),
    "min_spillage_m3s": ("spillage", "min_spillage_m3s"),
    "max_spillage_m3s": ("spillage", "max_spillage_m3s"),
    "max_diverted_outflow_m3s": ("diversion", "max_flow_m3s"),
}
_THERMAL_PLANT_VALUES: Mapping[str, tuple[str, str]] = {
    "min_generation_mw": ("generation", "min_mw"),
    "max_generation_mw": ("generation", "max_mw"),
}
_STATION_PLANT_VALUES: Mapping[str, tuple[str, str]] = {
    "min_flow_m3s": ("flow", "min_m3s"),
    "max_flow_m3s": ("flow", "max_m3s"),
}
_STATION_COLUMNS = list(_STATION_PLANT_VALUES)

#: Constraints-file column to its bound column.
_HYDRO_FILE_COLUMNS: Mapping[str, str] = {
    **{
        c: c
        for key, pair in HYDRO_BOUND_COLUMNS.items()
        if key not in ("diverted_outflow_m3s", *_AGGREGATE_COLUMNS)
        for c in pair
    },
    "min_diversion_m3s": "min_diverted_outflow_m3s",
    "max_diversion_m3s": "max_diverted_outflow_m3s",
}
_THERMAL_FILE_COLUMNS: Mapping[str, str] = {c: c for c in _THERMAL_COLUMNS}
_PUMPING_FILE_COLUMNS: Mapping[str, str] = {
    "min_m3s": "min_flow_m3s",
    "max_m3s": "max_flow_m3s",
}

#: One bound value of one plant: ``block_id`` is null on a stage row.
_OVERRIDE_SCHEMA = pl.Schema(
    {
        "entity_id": pl.Int64,
        "stage_id": pl.Int64,
        "block_id": pl.Int64,
        "column": pl.String,
        "value": pl.Float64,
    }
)
_PLANT_VALUE_SCHEMA = pl.Schema(
    {"entity_id": pl.Int64, "column": pl.String, "value": pl.Float64}
)


@dataclass(frozen=True)
class PlantBounds:
    """The ``hydro`` and ``thermal`` bounds per plant and stage; a null cell is a
    side the stage leaves unbounded."""

    hydro: pl.DataFrame
    thermal: pl.DataFrame


def read_novomodelo_plant_bounds(novomodelo_output_dir: Path) -> PlantBounds:
    """Every hydro and thermal plant's bounds, one row per plant and stage.

    Frames hold ``entity_id``, ``stage_id`` and the columns of
    :data:`HYDRO_BOUND_COLUMNS` or :data:`THERMAL_BOUND_COLUMNS`, in that order.
    Stages are those of ``stages.json``; without it, those the dump's rows name,
    else those of the constraints files, and without any the frames are empty.

    An absent dump is one ``report-file-missing`` note, and one without a column
    the reader needs one ``report-file-unreadable`` warning; either way the case
    files give every bound. A dump or constraints file that does not parse raises
    :class:`NovomodeloReadError`; an absent constraints file is no finding. The
    pumping stations' findings are those of
    :func:`read_novomodelo_pumping_stations`.
    """
    hydros = read_novomodelo_hydros(novomodelo_output_dir)
    thermals = read_novomodelo_thermals(novomodelo_output_dir)
    stations = read_novomodelo_pumping_stations(novomodelo_output_dir)
    dump = _read_dump(novomodelo_output_dir)
    constraints_dir = case_dir_for(novomodelo_output_dir) / "constraints"
    hydro_case = _constraint_rows(
        constraints_dir / "hydro_bounds.parquet", "hydro_id", _HYDRO_FILE_COLUMNS
    )
    thermal_case = _constraint_rows(
        constraints_dir / "thermal_bounds.parquet", "thermal_id", _THERMAL_FILE_COLUMNS
    )
    pumping_case = _constraint_rows(
        constraints_dir / "pumping_bounds.parquet",
        "pumping_station_id",
        _PUMPING_FILE_COLUMNS,
    )
    hydro_dump = _dump_rows(dump, _DUMP_HYDRO, _HYDRO_DUMP_CODES)
    thermal_dump = _dump_rows(dump, _DUMP_THERMAL, _THERMAL_DUMP_CODES)
    pumping_dump = _dump_rows(dump, _DUMP_PUMPING, _PUMPING_DUMP_CODES)
    stage_blocks = _stage_blocks(
        read_novomodelo_block_hours(novomodelo_output_dir),
        [pl.concat([hydro_dump, thermal_dump]), pl.concat([hydro_case, thermal_case])],
    )
    usable = dump is not None
    hydro = _kind_bounds(
        hydros,
        _HYDRO_COLUMNS,
        _HYDRO_PLANT_VALUES,
        hydro_dump,
        _HYDRO_DUMP_CODES.values() if usable else (),
        hydro_case,
        stage_blocks,
    )
    thermal = _kind_bounds(
        thermals,
        _THERMAL_COLUMNS,
        _THERMAL_PLANT_VALUES,
        thermal_dump,
        _THERMAL_DUMP_CODES.values() if usable else (),
        thermal_case,
        stage_blocks,
    )
    station = _kind_bounds(
        stations,
        _STATION_COLUMNS,
        _STATION_PLANT_VALUES,
        pumping_dump,
        _PUMPING_DUMP_CODES.values() if usable else (),
        pumping_case,
        stage_blocks,
    )
    hydro = _close_missing_diversions(hydro, hydros)
    return PlantBounds(
        hydro=_with_flow_sums(hydro, hydros, stations, station), thermal=thermal
    )


def _read_dump(novomodelo_output_dir: Path) -> pl.DataFrame | None:
    """The LP-bounds dump with a ``block_id`` column, or None after one finding
    when it is absent or lacks a column the reader needs."""
    path = novomodelo_output_dir / "training" / "dictionaries" / "bounds.parquet"
    if not path.exists():
        emit(
            report_file_missing_diagnostic(_DUMP_FILE, path, _DUMP_EFFECT), logger=_LOG
        )
        return None
    try:
        dump = pl.read_parquet(path)
    except (pl.exceptions.PolarsError, OSError) as exc:
        raise NovomodeloReadError(f"Failed to read bounds.parquet: {path}") from exc
    if not set(_DUMP_REQUIRED).issubset(dump.columns):
        emit(
            report_file_unreadable_diagnostic(
                _DUMP_FILE,
                path,
                _DUMP_EFFECT,
                _missing_columns(_DUMP_REQUIRED, dump.columns),
            ),
            logger=_LOG,
        )
        return None
    if "block_id" not in dump.columns:
        return dump.with_columns(pl.lit(None, dtype=pl.Int64).alias("block_id"))
    return dump


def _dump_rows(
    dump: pl.DataFrame | None, entity_type_code: int, codes: Mapping[int, str]
) -> pl.DataFrame:
    """The dump's rows of one entity type as override rows named by bound column."""
    if dump is None:
        return pl.DataFrame(schema=_OVERRIDE_SCHEMA)
    return (
        dump.filter(pl.col("entity_type_code") == entity_type_code)
        .select(
            pl.col("entity_id").cast(pl.Int64),
            pl.col("stage_id").cast(pl.Int64),
            pl.col("block_id").cast(pl.Int64),
            pl.col("bound_type_code")
            .replace_strict(codes, default=None, return_dtype=pl.String)
            .alias("column"),
            pl.col("bound_value").cast(pl.Float64).alias("value"),
        )
        .filter(pl.col("column").is_not_null())
    )


def _constraint_rows(
    path: Path, id_column: str, columns: Mapping[str, str]
) -> pl.DataFrame:
    """The non-null cells of the constraints file at *path* as override rows
    named by bound column; *columns* maps a file column to its bound column.

    An absent file, or a missing column, is no override.
    """
    if not path.exists():
        return pl.DataFrame(schema=_OVERRIDE_SCHEMA)
    try:
        frame = pl.read_parquet(path)
        present = [c for c in columns if c in frame.columns]
        block_id = pl.col("block_id") if "block_id" in frame.columns else pl.lit(None)
        return (
            frame.select(
                pl.col(id_column).cast(pl.Int64).alias("entity_id"),
                pl.col("stage_id").cast(pl.Int64),
                block_id.cast(pl.Int64).alias("block_id"),
                *(pl.col(c).cast(pl.Float64) for c in present),
            )
            .unpivot(
                present,
                index=["entity_id", "stage_id", "block_id"],
                variable_name="column",
                value_name="value",
            )
            .filter(pl.col("value").is_not_null())
            .with_columns(
                pl.col("column").replace(columns), pl.col("value").cast(pl.Float64)
            )
            .select(list(_OVERRIDE_SCHEMA))
        )
    except (pl.exceptions.PolarsError, OSError) as exc:
        raise NovomodeloReadError(f"Failed to read {path.name}: {path}") from exc


def _plant_rows(
    plants: list[dict], values: Mapping[str, tuple[str, str]]
) -> pl.DataFrame:
    """Each plant's own value of each bound column in *values*, from its system
    file entry; a missing object or value is null."""
    return pl.DataFrame(
        [
            {
                "entity_id": plant["id"],
                "column": column,
                "value": (plant.get(group) or {}).get(field),
            }
            for plant in plants
            for column, (group, field) in values.items()
        ],
        schema=_PLANT_VALUE_SCHEMA,
    )


def _stage_blocks(
    block_hours: pl.DataFrame, stage_sources: list[pl.DataFrame]
) -> pl.DataFrame:
    """Every block's ``stage_id``, ``block_id`` and ``hours``.

    Without block hours, block 0 of one hour stands for each stage the first
    non-empty of *stage_sources* names.
    """
    if not block_hours.is_empty():
        return block_hours.cast({"stage_id": pl.Int64, "block_id": pl.Int64})
    stage_ids = next(
        (rows["stage_id"].unique() for rows in stage_sources if not rows.is_empty()),
        pl.Series("stage_id", [], dtype=pl.Int64),
    )
    return stage_ids.to_frame().with_columns(
        pl.lit(0, dtype=pl.Int64).alias("block_id"), pl.lit(1.0).alias("hours")
    )


def _kind_bounds(
    plants: list[dict],
    columns: list[str],
    plant_values: Mapping[str, tuple[str, str]],
    dump_rows: pl.DataFrame,
    dump_columns: Collection[str],
    case_rows: pl.DataFrame,
    stage_blocks: pl.DataFrame,
) -> pl.DataFrame:
    """One row per plant (or station) and stage of *columns*: those in
    *dump_columns* from *dump_rows* alone, the rest from the plants' own values
    and *case_rows*."""
    schema = pl.Schema(
        {
            "entity_id": pl.Int64,
            "stage_id": pl.Int64,
            **dict.fromkeys(columns, pl.Float64),
        }
    )
    if not plants or stage_blocks.is_empty():
        return pl.DataFrame(schema=schema)
    case_columns = [c for c in columns if c not in dump_columns]
    overrides = pl.concat(
        [dump_rows, case_rows.filter(pl.col("column").is_in(case_columns))]
    )
    base = _plant_rows(
        plants, {c: plant_values[c] for c in case_columns if c in plant_values}
    )
    resolved = _resolve_blocks(
        [plant["id"] for plant in plants], columns, overrides, base, stage_blocks
    )
    return (
        resolved.group_by("entity_id", "stage_id", "column")
        .agg(_hours_weighted_mean(pl.col("value"), pl.col("hours")))
        .pivot(on="column", index=["entity_id", "stage_id"], values="value")
        .select(list(schema))
        .sort("entity_id", "stage_id")
    )


def _resolve_blocks(
    entity_ids: list[int],
    columns: list[str],
    overrides: pl.DataFrame,
    base: pl.DataFrame,
    stage_blocks: pl.DataFrame,
) -> pl.DataFrame:
    """One row per plant, block and bound column with its ``value``: the block
    row, else the stage row, else the plant's own value, null when none holds.

    Storage has no block form, so a block row never sets it.
    """
    unbounded = pl.col("value").map_elements(
        is_effectively_infinite, return_dtype=pl.Boolean
    )
    # An unbounded override stays infinite rather than null, which would let the
    # plant's own finite value show through.
    overrides = overrides.with_columns(
        pl.when(unbounded).then(math.inf).otherwise(pl.col("value")).alias("value")
    )
    base = base.with_columns(
        pl.when(unbounded).then(math.inf).otherwise(pl.col("value")).alias("value")
    )
    block_rows = overrides.filter(
        pl.col("block_id").is_not_null() & ~pl.col("column").is_in(_STORAGE_COLUMNS)
    ).rename({"value": "block_value"})
    stage_rows = (
        overrides.filter(pl.col("block_id").is_null())
        .drop("block_id")
        .rename({"value": "stage_value"})
    )
    return (
        pl.DataFrame({"entity_id": entity_ids}, schema={"entity_id": pl.Int64})
        .join(stage_blocks, how="cross")
        .join(pl.DataFrame({"column": columns}), how="cross")
        .join(
            block_rows, on=["entity_id", "stage_id", "block_id", "column"], how="left"
        )
        .join(stage_rows, on=["entity_id", "stage_id", "column"], how="left")
        .join(
            base.rename({"value": "plant_value"}),
            on=["entity_id", "column"],
            how="left",
        )
        .with_columns(
            pl.coalesce("block_value", "stage_value", "plant_value").alias("value")
        )
    )


def _hours_weighted_mean(value: pl.Expr, hours: pl.Expr) -> pl.Expr:
    """The hours-weighted mean of *value* over a stage's blocks, null when any
    block has no finite value."""
    return (
        pl.when(value.is_finite().fill_null(False).all())
        .then((value * hours).sum() / hours.sum())
        .otherwise(None)
        .alias("value")
    )


def _close_missing_diversions(hydro: pl.DataFrame, hydros: list[dict]) -> pl.DataFrame:
    """*hydro* with the diversion maximum of each plant without a ``diversion``
    channel set to 0: no override reopens it."""
    closed = [plant["id"] for plant in hydros if plant.get("diversion") is None]
    return hydro.with_columns(
        pl.when(pl.col("entity_id").is_in(closed))
        .then(0.0)
        .otherwise(pl.col("max_diverted_outflow_m3s"))
        .alias("max_diverted_outflow_m3s")
    )


def _with_flow_sums(
    hydro: pl.DataFrame,
    hydros: list[dict],
    stations: list[dict],
    station: pl.DataFrame,
) -> pl.DataFrame:
    """*hydro* with the diverted-inflow, pumped-out and pumped-in bounds: the
    sum over the diversion channels into a plant, the stations it is the source
    of and the stations it is the destination of, from *station*'s flow bounds.

    A station or channel whose plant is not in *hydro* sums into no plant.
    """
    channels = pl.DataFrame(
        [
            {"entity_id": plant["id"], "plant": plant["diversion"]["downstream_id"]}
            for plant in hydros
            if (plant.get("diversion") or {}).get("downstream_id") is not None
        ],
        schema={"entity_id": pl.Int64, "plant": pl.Int64},
    )
    links = pl.DataFrame(
        [
            {
                "entity_id": s["id"],
                "source": s["source_hydro_id"],
                "destination": s["destination_hydro_id"],
            }
            for s in stations
        ],
        schema={"entity_id": pl.Int64, "source": pl.Int64, "destination": pl.Int64},
    )
    flows = station.join(links, on="entity_id")
    sums = [
        _flow_sums(
            hydro.join(channels, on="entity_id"),
            "plant",
            HYDRO_BOUND_COLUMNS["diverted_outflow_m3s"],
            HYDRO_BOUND_COLUMNS["diverted_inflow_m3s"],
        ),
        _flow_sums(
            flows, "source", _STATION_COLUMNS, HYDRO_BOUND_COLUMNS["pumped_out_m3s"]
        ),
        _flow_sums(
            flows,
            "destination",
            _STATION_COLUMNS,
            HYDRO_BOUND_COLUMNS["pumped_in_m3s"],
        ),
    ]
    for total in sums:
        hydro = hydro.join(
            total, on=["entity_id", "stage_id"], how="left", maintain_order="left"
        )
    return hydro


def _flow_sums(
    flows: pl.DataFrame, plant: str, bounds: Sequence[str], names: Sequence[str]
) -> pl.DataFrame:
    """The sum of each of *bounds* over the *flows* of each plant of the *plant*
    column and stage, as the matching of *names*.

    A side is null when any summed flow is null on it: a polars sum skips nulls,
    which would read an unbounded flow as no flow.
    """
    return (
        flows.group_by(plant, "stage_id")
        .agg(
            pl.when(pl.col(bound).is_null().any())
            .then(None)
            .otherwise(pl.col(bound).sum())
            .alias(name)
            for bound, name in zip(bounds, names, strict=True)
        )
        .rename({plant: "entity_id"})
    )
