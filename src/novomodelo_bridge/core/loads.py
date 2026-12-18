"""Load entities of the converted case: the id rule and the files both tracks emit.

A load id is part of the converted case's contract. An own load takes its bus id;
an additional load takes ``100 * code + bus id``, the code coming from its name.
The module builds the file contents only: the caller supplies the schema URL and
writes the files.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import pyarrow as pa

from novomodelo_bridge.core.errors import UnsupportedSourceError

ADDITIONAL_LOAD_CODES: Mapping[str, int] = {
    "ANDE": 1,
    "CONS.ITAIPU": 2,
    "BOA VISTA": 3,
}
MMGD_PREFIX = "MMGD"
MMGD_CODE = 4

_SERIES_SCHEMA = pa.schema(
    [
        pa.field("load_id", pa.int32(), nullable=False),
        pa.field("stage_id", pa.int32(), nullable=False),
        pa.field("value_mw", pa.float64(), nullable=False),
    ]
)
_FACTORS_SCHEMA = pa.schema(
    [
        pa.field("load_id", pa.int32(), nullable=False),
        pa.field("stage_id", pa.int32(), nullable=False),
        pa.field("block_id", pa.int32(), nullable=False),
        pa.field("factor", pa.float64(), nullable=False),
    ]
)


@dataclass(frozen=True)
class LoadEntry:
    """One load: its identity, MW per stage and optional per-block factors.

    ``block_factors`` maps a stage id to its factors in ascending block order,
    and is empty for a load without a profile.
    """

    id: int
    name: str
    bus_id: int
    values: Mapping[int, float]
    block_factors: Mapping[int, Sequence[float]]


@dataclass(frozen=True)
class LoadFiles:
    """Contents of ``system/loads.json``, ``system/load_series.parquet`` and,
    when any load has a profile, ``system/load_block_factors.parquet``."""

    loads: dict[str, Any]
    series: pa.Table
    block_factors: pa.Table | None


def additional_load_code(name: str) -> int:
    """Code of an additional load, from its name in the ``c_adic`` record.

    Raises:
        UnsupportedSourceError: The name is neither in
            :data:`ADDITIONAL_LOAD_CODES` nor starts with :data:`MMGD_PREFIX`.
    """
    key = name.strip().upper()
    if key in ADDITIONAL_LOAD_CODES:
        return ADDITIONAL_LOAD_CODES[key]
    if key.startswith(MMGD_PREFIX):
        return MMGD_CODE
    known = ", ".join(ADDITIONAL_LOAD_CODES)
    raise UnsupportedSourceError(
        f'Additional load "{name.strip()}" has no load code. The known names are '
        f"{known} and any name starting with {MMGD_PREFIX}. "
        "Add the name to the table in core/loads.py."
    )


def additional_load_id(name: str, bus_id: int) -> int:
    """Load id of the additional load *name* on bus *bus_id*."""
    return 100 * additional_load_code(name) + bus_id


def own_load_entries(
    load_stats: pa.Table,
    load_factors: Sequence[Mapping[str, Any]],
    buses: Sequence[Mapping[str, Any]],
) -> list[LoadEntry]:
    """One entry per bus of *load_stats*, with the bus id as load id and its name.

    *load_stats* is the per-bus table the tracks write (``bus_id``, ``stage_id``,
    ``mean_mw``, ``std_mw``), *load_factors* their ``{"bus_id", "stage_id",
    "block_factors"}`` list and *buses* the ``buses`` list of ``system/buses.json``.

    Raises:
        ValueError: A row has a non-zero ``std_mw``, or a bus is not in *buses*.
    """
    rows = load_stats.to_pylist()
    for row in rows:
        if row["std_mw"] != 0:
            raise ValueError(
                f"bus {row['bus_id']} stage {row['stage_id']} has std_mw "
                f"{row['std_mw']}: a load entity carries a mean only"
            )

    names = {bus["id"]: bus["name"] for bus in buses}
    values: dict[int, dict[int, float]] = {}
    for row in rows:
        values.setdefault(row["bus_id"], {})[row["stage_id"]] = row["mean_mw"]
    profiles: dict[int, dict[int, list[float]]] = {}
    for item in load_factors:
        blocks = sorted(item["block_factors"], key=lambda block: block["block_id"])
        profiles.setdefault(item["bus_id"], {})[item["stage_id"]] = [
            block["factor"] for block in blocks
        ]

    entries: list[LoadEntry] = []
    for bus_id in sorted(values):
        if bus_id not in names:
            raise ValueError(f"bus {bus_id} has load statistics but is not in the case")
        entries.append(
            LoadEntry(
                id=bus_id,
                name=names[bus_id],
                bus_id=bus_id,
                values=values[bus_id],
                block_factors=profiles.get(bus_id, {}),
            )
        )
    return entries


def load_files(entries: Sequence[LoadEntry], *, schema_url: str) -> LoadFiles:
    """Build the load files from *entries*, every table ordered by its keys.

    Values and factors are written as given; rounding belongs to the writer.

    Raises:
        ValueError: Two entries share an id.
    """
    ordered = sorted(entries, key=lambda entry: entry.id)
    for first, second in pairwise(ordered):
        if first.id == second.id:
            raise ValueError(
                f"load id {first.id} is used by both {first.name!r} and {second.name!r}"
            )

    series = pa.Table.from_pylist(
        [
            {"load_id": entry.id, "stage_id": stage, "value_mw": value}
            for entry in ordered
            for stage, value in sorted(entry.values.items())
        ],
        schema=_SERIES_SCHEMA,
    )
    factor_rows = [
        {"load_id": entry.id, "stage_id": stage, "block_id": block, "factor": factor}
        for entry in ordered
        for stage, factors in sorted(entry.block_factors.items())
        for block, factor in enumerate(factors)
    ]
    return LoadFiles(
        loads={
            "$schema": schema_url,
            "loads": [
                {"id": entry.id, "name": entry.name, "bus_id": entry.bus_id}
                for entry in ordered
            ],
        },
        series=series,
        block_factors=(
            pa.Table.from_pylist(factor_rows, schema=_FACTORS_SCHEMA)
            if factor_rows
            else None
        ),
    )
