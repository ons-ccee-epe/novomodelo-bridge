"""Tests for the row selection of the stage-row layout of simulation/hydros.

The two layouts are written side by side: the rows of 0.23, which hold every
value on every block row, and the same rows as 0.24.0 writes them, with a stage
row in front of the block rows. A column of each class must resolve to the same
number in both.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from novomodelo_bridge.novomodelo.constraint_expr import BLOCK_HOURS_SCHEMA
from novomodelo_bridge.novomodelo.row_layout import (
    ANY_BLOCK,
    FIRST_BLOCK,
    LAST_BLOCK,
    has_stage_rows,
    stage_level_rows,
    with_stage_values,
)
from tests.novomodelo_output_builders import to_stage_row_layout

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "novomodelo_stage_row"
_HOURS = (100.0, 200.0, 300.0)
_MODE_DEPENDENT = (
    "water_value_per_hm3",
    "evaporation_m3s",
    "evaporation_violation_pos_m3s",
    "evaporation_violation_neg_m3s",
)
_ALL_CLASSES = [*FIRST_BLOCK, *LAST_BLOCK, *ANY_BLOCK, *_MODE_DEPENDENT]


def _block_hours(hours: tuple[float, ...] = _HOURS) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "stage_id": [0] * len(hours),
            "block_id": list(range(len(hours))),
            "hours": list(hours),
        },
        schema=BLOCK_HOURS_SCHEMA,
    )


def _old_rows(chronological: bool) -> list[dict[str, object]]:
    return [
        {
            "scenario_id": 0,
            "stage_id": 0,
            "hydro_id": hydro,
            "block_id": block,
            "storage_initial_hm3": 100.0 * hydro
            + (10.0 * block if chronological else 0),
            "storage_final_hm3": 100.0 * hydro
            + (10.0 * (block + 1) if chronological else 30),
            "equivalent_productivity_mw_per_m3s": 0.5 * hydro,
            "water_value_per_hm3": 7.0 * hydro * (block + 1 if chronological else 1),
            "turbined_m3s": 10.0 * hydro * (block + 1),
        }
        for hydro in (1, 2)
        for block in range(len(_HOURS))
    ]


def _hours_mean_of_block_number(hydro: int) -> float:
    weighted = sum((block + 1) * hours for block, hours in enumerate(_HOURS))
    return hydro * weighted / sum(_HOURS)


@pytest.mark.parametrize("chronological", [False, True])
@pytest.mark.parametrize("reverse_file_order", [False, True])
def test_each_column_class_resolves_to_the_same_value_in_both_layouts(
    chronological: bool, reverse_file_order: bool
) -> None:
    old = _old_rows(chronological)
    new = to_stage_row_layout(old, "chronological" if chronological else "parallel")
    columns = [
        "storage_initial_hm3",
        "storage_final_hm3",
        "equivalent_productivity_mw_per_m3s",
        "water_value_per_hm3",
        "turbined_m3s",
    ]
    for rows in (old, new):
        ordered = rows[::-1] if reverse_file_order else rows
        got = (
            stage_level_rows(pl.LazyFrame(ordered), "hydro_id", columns, _block_hours())
            .collect()
            .sort("hydro_id")
        )
        assert got.height == 2
        for row in got.iter_rows(named=True):
            hydro = row["hydro_id"]
            assert row["storage_initial_hm3"] == 100.0 * hydro
            assert row["storage_final_hm3"] == 100.0 * hydro + 30.0
            assert row["equivalent_productivity_mw_per_m3s"] == 0.5 * hydro
            assert row["turbined_m3s"] == pytest.approx(
                10.0 * _hours_mean_of_block_number(hydro), rel=1e-9
            )
            water_value = (
                7.0 * _hours_mean_of_block_number(hydro)
                if chronological
                else 7.0 * hydro
            )
            assert row["water_value_per_hm3"] == pytest.approx(water_value, rel=1e-9)


@pytest.mark.parametrize("layout", ["0.23", "0.24"])
def test_a_chronological_mean_weights_the_blocks_by_their_hours(layout: str) -> None:
    old = [
        {
            "scenario_id": 0,
            "stage_id": 0,
            "hydro_id": 1,
            "block_id": 0,
            "water_value_per_hm3": 10.0,
        },
        {
            "scenario_id": 0,
            "stage_id": 0,
            "hydro_id": 1,
            "block_id": 1,
            "water_value_per_hm3": 20.0,
        },
    ]
    rows = old if layout == "0.23" else to_stage_row_layout(old, "chronological")
    got = stage_level_rows(
        pl.LazyFrame(rows),
        "hydro_id",
        ["water_value_per_hm3"],
        _block_hours((100.0, 300.0)),
    ).collect()
    assert got["water_value_per_hm3"].to_list() == pytest.approx([17.5], rel=1e-9)


def test_block_rows_carry_the_stage_values() -> None:
    rows = to_stage_row_layout(_old_rows(False), "parallel")
    got = with_stage_values(
        pl.LazyFrame(rows),
        "hydro_id",
        ["storage_initial_hm3", "equivalent_productivity_mw_per_m3s"],
    ).collect()
    assert got.height == 2 * len(_HOURS)
    assert got["block_id"].null_count() == 0
    for row in got.iter_rows(named=True):
        assert row["storage_initial_hm3"] == 100.0 * row["hydro_id"]
        assert row["equivalent_productivity_mw_per_m3s"] == 0.5 * row["hydro_id"]


def test_only_a_file_with_the_stage_row_is_a_new_layout_file() -> None:
    old = _old_rows(False)
    empty = pl.LazyFrame(schema={"block_id": pl.Int32})
    assert not has_stage_rows(pl.LazyFrame(old))
    assert has_stage_rows(pl.LazyFrame(to_stage_row_layout(old, "parallel")))
    assert not has_stage_rows(empty)


@pytest.mark.parametrize(
    ("name", "hours"),
    [
        ("hydros_parallel", (200.0, 300.0, 230.0)),
        ("hydros_chronological", (240.0, 240.0, 240.0)),
    ],
)
def test_the_committed_excerpt_reads_back(name: str, hours: tuple[float, ...]) -> None:
    rows = pl.scan_parquet(_FIXTURES / f"{name}.parquet")
    assert has_stage_rows(rows)

    resolved = stage_level_rows(rows, "hydro_id", _ALL_CLASSES, _block_hours(hours))
    filled = with_stage_values(rows, "hydro_id", _ALL_CLASSES)

    for frame in (resolved.collect(), filled.collect()):
        assert frame.select(_ALL_CLASSES).null_count().row(0) == (0,) * len(
            _ALL_CLASSES
        )
