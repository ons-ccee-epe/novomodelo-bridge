"""Readers shared by the tests of how a converted case identifies its entities."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq

if TYPE_CHECKING:
    from collections.abc import Collection
    from pathlib import Path


def entities(case_dir: Path, kind: str) -> list[dict]:
    """The entries of ``system/<kind>.json``."""
    document = json.loads((case_dir / "system" / f"{kind}.json").read_text("utf-8"))
    return document[kind]


def names_by_id(case_dir: Path, kind: str) -> dict[int, str]:
    return {entity["id"]: entity["name"] for entity in entities(case_dir, kind)}


def entries_by_id(case_dir: Path, kind: str, ids: Collection[int]) -> dict[int, dict]:
    return {
        entity["id"]: entity
        for entity in entities(case_dir, kind)
        if entity["id"] in ids
    }


def stage_count(case_dir: Path) -> int:
    return len(json.loads((case_dir / "stages.json").read_text("utf-8"))["stages"])


def stage_starting(case_dir: Path, start_date: str) -> int:
    """The id of the stage that starts on *start_date* (ISO)."""
    stages = json.loads((case_dir / "stages.json").read_text("utf-8"))["stages"]
    (stage_id,) = (s["id"] for s in stages if s["start_date"] == start_date)
    return stage_id


def rows_by_stage(
    case_dir: Path, table: str, id_column: str, entity_id: int
) -> dict[int, list[dict]]:
    """The rows *table* (a path under the case) holds for one entity, by stage."""
    rows = _rows_of(pq.read_table(case_dir / table), id_column, [entity_id])
    by_stage: dict[int, list[dict]] = {}
    for row in rows.to_pylist():
        by_stage.setdefault(row["stage_id"], []).append(row)
    return by_stage


def stages_that_differ(
    case_dir: Path, other_dir: Path, table: str, id_column: str, entity_id: int
) -> set[int]:
    """The stages where the two cases give one entity different rows in *table*."""
    rows = rows_by_stage(case_dir, table, id_column, entity_id)
    other = rows_by_stage(other_dir, table, id_column, entity_id)
    return {
        stage_id
        for stage_id in rows.keys() | other.keys()
        if rows.get(stage_id) != other.get(stage_id)
    }


def assert_tables_agree_on(
    case_dir: Path,
    other_dir: Path,
    id_column: str,
    ids: Collection[int],
    *,
    columns_may_differ: bool = False,
    skip: Collection[str] = (),
) -> None:
    """Every table of *case_dir* keyed by *id_column*, but the paths under the
    case that *skip* names, has, for *ids*, the rows *other_dir* has.

    With *columns_may_differ*, a column only one of the two tables has must be
    null on those rows, and the rows are compared on the columns both have.
    """
    compared = 0
    for path in sorted(case_dir.rglob("*.parquet")):
        if path.relative_to(case_dir).as_posix() in skip:
            continue
        table = pq.read_table(path)
        if id_column not in table.column_names:
            continue
        rows = _rows_of(table, id_column, ids)
        other = _rows_of(
            pq.read_table(other_dir / path.relative_to(case_dir)), id_column, ids
        )
        if columns_may_differ:
            rows, other = _on_shared_columns(rows, other, path.name)
        assert other.equals(rows), path.name
        compared += 1
    assert compared


def _on_shared_columns(
    rows: pa.Table, other: pa.Table, name: str
) -> tuple[pa.Table, pa.Table]:
    shared = [column for column in rows.column_names if column in other.column_names]
    for table in (rows, other):
        for column in table.column_names:
            assert column in shared or table[column].null_count == len(table), name
    order = [(column, "ascending") for column in shared]
    return rows.select(shared).sort_by(order), other.select(shared).sort_by(order)


def _rows_of(table: pa.Table, id_column: str, ids: Collection[int]) -> pa.Table:
    wanted = set(ids)
    mask = pa.array([value in wanted for value in table[id_column].to_pylist()])
    kept = table.filter(mask)
    return kept.sort_by([(name, "ascending") for name in table.column_names])
