"""Tests for the plant bounds reader: the dump first, the case files for the
rest, each stage's bound the hours-weighted mean of its blocks, and a plant's
pumped and diverted flows the sum of the bounds of the flows they aggregate."""

from __future__ import annotations

import json
import math
from pathlib import Path

import polars as pl
import pytest

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.diagnostics import Diagnostic, Severity
from novomodelo_bridge.novomodelo.plant_bounds import (
    HYDRO_BOUND_COLUMNS,
    THERMAL_BOUND_COLUMNS,
    PlantBounds,
    read_novomodelo_plant_bounds,
)
from novomodelo_bridge.novomodelo.readers import NovomodeloReadError
from tests.novomodelo_output_builders import (
    drop_column,
    write_corrupt_parquet,
    write_minimal_hydros_json,
    write_stages_json,
)

HYDRO, THERMAL, PUMPING = 0, 1, 4
(
    STORAGE_MIN,
    STORAGE_MAX,
    TURBINED_MIN,
    TURBINED_MAX,
    OUTFLOW_MIN,
    OUTFLOW_MAX,
    GENERATION_MIN,
    GENERATION_MAX,
) = range(8)
FLOW_MIN, FLOW_MAX = 8, 9

_DUMP_FILE = "output/training/dictionaries/bounds.parquet"
_DUMP_EFFECT = (
    "the plant charts draw the bounds the case files declare in place of those "
    "the LP applied."
)
_DUMP_SCHEMA = {
    "entity_type_code": pl.Int8,
    "entity_id": pl.Int32,
    "hydro_id": pl.Int32,
    "stage_id": pl.Int32,
    "block_id": pl.Int32,
    "bound_type_code": pl.Int8,
    "bound_value": pl.Float64,
}
_ONE_STAGE = {0: [(0, 744.0)]}
_TWO_BLOCKS = [(0, 100.0), (1, 300.0)]
_PUMPED_OUT = ("min_pumped_out_m3s", "max_pumped_out_m3s")
_PUMPED_IN = ("min_pumped_in_m3s", "max_pumped_in_m3s")
_DIVERTED_IN = ("min_diverted_inflow_m3s", "max_diverted_inflow_m3s")
_NO_BOUND = (None, None)

Row = tuple[int, int, int, int | None, int, float]


def _hydro(hydro_id: int, **extra: object) -> dict[str, object]:
    """A hydro plant whose system values are none of the dump values below."""
    return {
        "id": hydro_id,
        "name": f"H{hydro_id}",
        "reservoir": {"min_storage_hm3": 10.0, "max_storage_hm3": 100.0},
        "outflow": {"min_outflow_m3s": 2.0, "max_outflow_m3s": 500.0},
        "generation": {
            "min_turbined_m3s": 1.0,
            "max_turbined_m3s": 50.0,
            "min_generation_mw": 0.5,
            "max_generation_mw": 40.0,
        },
        **extra,
    }


def _station(
    station_id: int, source: int, destination: int, **flow: float | None
) -> dict[str, object]:
    return {
        "id": station_id,
        "name": f"P{station_id}",
        "source_hydro_id": source,
        "destination_hydro_id": destination,
        "flow": flow,
    }


def _write_stations(case_dir: Path, stations: list[dict[str, object]]) -> None:
    (case_dir / "system" / "pumping_stations.json").write_text(
        json.dumps({"pumping_stations": stations}), encoding="utf-8"
    )


def _thermal(thermal_id: int) -> dict[str, object]:
    return {
        "id": thermal_id,
        "name": f"T{thermal_id}",
        "generation": {"min_mw": 10.0, "max_mw": 100.0},
    }


def _case(
    case_dir: Path,
    *,
    hydros: list[dict[str, object]] | None = None,
    thermals: list[dict[str, object]] | None = None,
    stage_blocks: dict[int, list[tuple[int, float]]] | None = None,
) -> Path:
    """Write the system files and return the case's output directory."""
    write_minimal_hydros_json(case_dir, hydros or [])
    if thermals:
        (case_dir / "system" / "thermals.json").write_text(
            json.dumps({"thermals": thermals}), encoding="utf-8"
        )
    if stage_blocks is not None:
        write_stages_json(case_dir, stage_blocks)
    return case_dir / "output"


def _write_dump(case_dir: Path, rows: list[Row]) -> None:
    """Write the dump with rows (entity type, entity, stage, block or None, bound
    code, value)."""
    path = case_dir / _DUMP_FILE
    path.parent.mkdir(parents=True)
    pl.DataFrame(
        [(t, e, None, s, b, c, v) for t, e, s, b, c, v in rows],
        schema=_DUMP_SCHEMA,
        orient="row",
    ).write_parquet(path)


def _hydro_stage(hydro_id: int, stage_id: int, *values: float) -> list[Row]:
    """The stage rows of bound codes 0 to 7 of one hydro, in code order."""
    return [(HYDRO, hydro_id, stage_id, None, code, v) for code, v in enumerate(values)]


def _write_constraints(
    case_dir: Path, name: str, rows: list[dict[str, object]]
) -> None:
    path = case_dir / "constraints" / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(path)


def _read(output_dir: Path) -> tuple[PlantBounds, list[Diagnostic]]:
    with dx.collect() as collected:
        bounds = read_novomodelo_plant_bounds(output_dir)
    return bounds, collected


def _row(frame: pl.DataFrame, entity_id: int, stage_id: int) -> dict[str, float | None]:
    return frame.filter(
        (pl.col("entity_id") == entity_id) & (pl.col("stage_id") == stage_id)
    ).row(0, named=True)


def _cells(
    frame: pl.DataFrame, entity_id: int, stage_id: int, *columns: str
) -> tuple[float | None, ...]:
    row = _row(frame, entity_id, stage_id)
    return tuple(row[c] for c in columns)


def test_the_dump_gives_the_storage_turbined_outflow_and_generation_bounds_of_a_hydro(
    tmp_path: Path,
) -> None:
    output_dir = _case(tmp_path, hydros=[_hydro(1)], stage_blocks=_ONE_STAGE)
    _write_dump(
        tmp_path, _hydro_stage(1, 0, 20.0, 200.0, 5.0, 60.0, 7.0, 700.0, 1.5, 45.0)
    )

    bounds, collected = _read(output_dir)

    assert _row(bounds.hydro, 1, 0) == {
        "entity_id": 1,
        "stage_id": 0,
        "min_storage_hm3": 20.0,
        "max_storage_hm3": 200.0,
        "min_turbined_m3s": 5.0,
        "max_turbined_m3s": 60.0,
        "min_outflow_m3s": 7.0,
        "max_outflow_m3s": 700.0,
        "min_generation_mw": 1.5,
        "max_generation_mw": 45.0,
        "min_spillage_m3s": None,
        "max_spillage_m3s": None,
        "min_diverted_outflow_m3s": None,
        "max_diverted_outflow_m3s": 0.0,
        "min_diverted_inflow_m3s": None,
        "max_diverted_inflow_m3s": None,
        "min_pumped_out_m3s": None,
        "max_pumped_out_m3s": None,
        "min_pumped_in_m3s": None,
        "max_pumped_in_m3s": None,
    }
    assert collected == []


def test_a_block_bound_is_the_block_hours_weighted_mean_of_its_blocks(
    tmp_path: Path,
) -> None:
    output_dir = _case(
        tmp_path,
        hydros=[_hydro(1)],
        stage_blocks={0: [(0, 300.0), (1, 400.0)]},
    )
    _write_dump(
        tmp_path,
        [
            (HYDRO, 1, 0, None, TURBINED_MAX, 100.0),
            (HYDRO, 1, 0, 1, TURBINED_MAX, 200.0),
        ],
    )

    bounds, _ = _read(output_dir)

    [value] = _cells(bounds.hydro, 1, 0, "max_turbined_m3s")
    assert value == pytest.approx((300 * 100.0 + 400 * 200.0) / 700)


def test_a_block_without_its_own_row_takes_the_stage_row(tmp_path: Path) -> None:
    output_dir = _case(
        tmp_path,
        hydros=[_hydro(1)],
        stage_blocks={0: [(0, 100.0), (1, 100.0), (2, 200.0)]},
    )
    _write_dump(
        tmp_path,
        [
            (HYDRO, 1, 0, None, TURBINED_MAX, 10.0),
            (HYDRO, 1, 0, 1, TURBINED_MAX, 30.0),
        ],
    )

    bounds, _ = _read(output_dir)

    [value] = _cells(bounds.hydro, 1, 0, "max_turbined_m3s")
    assert value == pytest.approx((100 * 10.0 + 100 * 30.0 + 200 * 10.0) / 400)


def test_a_side_unbounded_in_any_block_is_unbounded_for_the_stage(
    tmp_path: Path,
) -> None:
    output_dir = _case(tmp_path, hydros=[_hydro(1)], stage_blocks={0: _TWO_BLOCKS})
    _write_dump(
        tmp_path,
        [
            (HYDRO, 1, 0, None, TURBINED_MIN, 5.0),
            (HYDRO, 1, 0, None, TURBINED_MAX, 100.0),
            (HYDRO, 1, 0, 1, TURBINED_MAX, 99999.0),
            (HYDRO, 1, 0, 0, GENERATION_MAX, 40.0),
        ],
    )

    bounds, _ = _read(output_dir)

    assert _cells(
        bounds.hydro,
        1,
        0,
        "min_turbined_m3s",
        "max_turbined_m3s",
        "max_generation_mw",
    ) == (5.0, None, None)


def test_a_dump_without_a_max_outflow_row_leaves_it_unbounded(tmp_path: Path) -> None:
    output_dir = _case(tmp_path, hydros=[_hydro(1)], stage_blocks=_ONE_STAGE)
    _write_dump(
        tmp_path,
        [(HYDRO, 1, 0, None, OUTFLOW_MIN, 7.0)],
    )

    bounds, _ = _read(output_dir)

    assert _cells(bounds.hydro, 1, 0, "min_outflow_m3s", "max_outflow_m3s") == (
        7.0,
        None,
    )


def test_a_bound_of_zero_is_kept(tmp_path: Path) -> None:
    output_dir = _case(
        tmp_path,
        hydros=[_hydro(1, spillage={"min_spillage_m3s": 0.0, "max_spillage_m3s": 0.0})],
        stage_blocks=_ONE_STAGE,
    )
    _write_dump(
        tmp_path,
        [
            (HYDRO, 1, 0, None, TURBINED_MIN, 0.0),
            (HYDRO, 1, 0, None, GENERATION_MAX, 0.0),
        ],
    )

    bounds, _ = _read(output_dir)

    assert _cells(
        bounds.hydro,
        1,
        0,
        "min_turbined_m3s",
        "max_generation_mw",
        "min_spillage_m3s",
        "max_spillage_m3s",
    ) == (0.0, 0.0, 0.0, 0.0)


def test_a_sentinel_value_is_unbounded(tmp_path: Path) -> None:
    output_dir = _case(tmp_path, hydros=[_hydro(1)], stage_blocks=_ONE_STAGE)
    _write_dump(
        tmp_path,
        [
            (HYDRO, 1, 0, None, TURBINED_MIN, 0.0),
            (HYDRO, 1, 0, None, TURBINED_MAX, 99999.0),
            (HYDRO, 1, 0, None, OUTFLOW_MAX, math.inf),
            (HYDRO, 1, 0, None, GENERATION_MAX, math.nan),
        ],
    )

    bounds, _ = _read(output_dir)

    assert _cells(
        bounds.hydro,
        1,
        0,
        "min_turbined_m3s",
        "max_turbined_m3s",
        "max_outflow_m3s",
        "max_generation_mw",
    ) == (0.0, None, None, None)


def test_spillage_comes_from_the_case_files_when_the_dump_is_present(
    tmp_path: Path,
) -> None:
    spillage = {"min_spillage_m3s": 2.0, "max_spillage_m3s": 80.0}
    output_dir = _case(
        tmp_path,
        hydros=[_hydro(1, spillage=spillage)],
        stage_blocks={0: [(0, 744.0)], 1: [(0, 744.0)]},
    )
    _write_dump(tmp_path, [])

    bounds, collected = _read(output_dir)

    for stage in (0, 1):
        assert _cells(
            bounds.hydro, 1, stage, "min_spillage_m3s", "max_spillage_m3s"
        ) == (2.0, 80.0)
    assert collected == []


def test_a_spillage_stage_row_overrides_the_plant_value(tmp_path: Path) -> None:
    output_dir = _case(
        tmp_path,
        hydros=[_hydro(1, spillage={"max_spillage_m3s": 80.0})],
        stage_blocks={0: [(0, 744.0)], 1: [(0, 744.0)]},
    )
    _write_dump(tmp_path, [])
    _write_constraints(
        tmp_path,
        "hydro_bounds",
        [
            {
                "hydro_id": 1,
                "stage_id": 1,
                "block_id": None,
                "max_spillage_m3s": 10.0,
            }
        ],
    )

    bounds, _ = _read(output_dir)

    assert _cells(bounds.hydro, 1, 0, "min_spillage_m3s", "max_spillage_m3s") == (
        None,
        80.0,
    )
    assert _cells(bounds.hydro, 1, 1, "min_spillage_m3s", "max_spillage_m3s") == (
        None,
        10.0,
    )


def test_a_plant_without_a_diversion_channel_has_a_closed_diversion(
    tmp_path: Path,
) -> None:
    output_dir = _case(
        tmp_path,
        hydros=[_hydro(1)],
        stage_blocks={0: [(0, 744.0)], 1: [(0, 744.0)]},
    )
    _write_dump(tmp_path, [])

    bounds, _ = _read(output_dir)

    for stage in (0, 1):
        assert _cells(
            bounds.hydro,
            1,
            stage,
            "min_diverted_outflow_m3s",
            "max_diverted_outflow_m3s",
        ) == (None, 0.0)


def test_a_channel_without_a_maximum_leaves_the_diversion_unbounded(
    tmp_path: Path,
) -> None:
    channel = {"downstream_id": 2, "max_flow_m3s": None}
    output_dir = _case(
        tmp_path,
        hydros=[
            _hydro(1, diversion=channel),
            _hydro(2, diversion={"downstream_id": 1, "max_flow_m3s": 30.0}),
        ],
        stage_blocks={0: [(0, 744.0)], 1: [(0, 744.0)]},
    )
    _write_dump(tmp_path, [])
    _write_constraints(
        tmp_path,
        "hydro_bounds",
        [
            {"hydro_id": 1, "stage_id": 0, "block_id": None, "min_diversion_m3s": 5.0},
            {"hydro_id": 1, "stage_id": 1, "block_id": None, "max_diversion_m3s": 40.0},
        ],
    )

    bounds, _ = _read(output_dir)

    pair = ("min_diverted_outflow_m3s", "max_diverted_outflow_m3s")
    assert _cells(bounds.hydro, 1, 0, *pair) == (5.0, None)
    assert _cells(bounds.hydro, 1, 1, *pair) == (None, 40.0)
    assert _cells(bounds.hydro, 2, 0, *pair) == (None, 30.0)
    assert _cells(bounds.hydro, 2, 1, *pair) == (None, 30.0)


def test_an_override_cannot_reopen_a_closed_diversion(tmp_path: Path) -> None:
    output_dir = _case(
        tmp_path,
        hydros=[
            _hydro(1),
            _hydro(2, diversion={"downstream_id": 1, "max_flow_m3s": 30.0}),
        ],
        stage_blocks={0: [(0, 744.0)], 1: [(0, 744.0)]},
    )
    _write_dump(tmp_path, [])
    _write_constraints(
        tmp_path,
        "hydro_bounds",
        [
            {"hydro_id": h, "stage_id": s, "block_id": b, "max_diversion_m3s": v}
            for h in (1, 2)
            for s, b, v in ((0, None, 50.0), (1, 0, 60.0))
        ],
    )

    bounds, _ = _read(output_dir)

    assert [
        _cells(bounds.hydro, 1, stage, "max_diverted_outflow_m3s") for stage in (0, 1)
    ] == [(0.0,), (0.0,)]
    assert [
        _cells(bounds.hydro, 2, stage, "max_diverted_outflow_m3s") for stage in (0, 1)
    ] == [(50.0,), (60.0,)]


def test_without_the_dump_every_hydro_bound_comes_from_the_case_files(
    tmp_path: Path,
) -> None:
    output_dir = _case(
        tmp_path,
        hydros=[
            _hydro(
                1,
                spillage={"max_spillage_m3s": 80.0},
                diversion={"downstream_id": 2, "max_flow_m3s": 30.0},
            )
        ],
        stage_blocks={stage: _TWO_BLOCKS for stage in range(3)},
    )
    _write_constraints(
        tmp_path,
        "hydro_bounds",
        [
            {
                "hydro_id": 1,
                "stage_id": 1,
                "block_id": None,
                "min_storage_hm3": 12.0,
                "max_turbined_m3s": 60.0,
                "max_outflow_m3s": None,
                "max_generation_mw": 99999.0,
            },
            {
                "hydro_id": 1,
                "stage_id": 2,
                "block_id": 1,
                "min_storage_hm3": 99.0,
                "max_turbined_m3s": 40.0,
                "max_outflow_m3s": None,
                "max_generation_mw": 20.0,
            },
        ],
    )

    bounds, collected = _read(output_dir)

    assert _row(bounds.hydro, 1, 0) == {
        "entity_id": 1,
        "stage_id": 0,
        "min_storage_hm3": 10.0,
        "max_storage_hm3": 100.0,
        "min_turbined_m3s": 1.0,
        "max_turbined_m3s": 50.0,
        "min_outflow_m3s": 2.0,
        "max_outflow_m3s": 500.0,
        "min_generation_mw": 0.5,
        "max_generation_mw": 40.0,
        "min_spillage_m3s": None,
        "max_spillage_m3s": 80.0,
        "min_diverted_outflow_m3s": None,
        "max_diverted_outflow_m3s": 30.0,
        "min_diverted_inflow_m3s": None,
        "max_diverted_inflow_m3s": None,
        "min_pumped_out_m3s": None,
        "max_pumped_out_m3s": None,
        "min_pumped_in_m3s": None,
        "max_pumped_in_m3s": None,
    }
    columns = (
        "min_storage_hm3",
        "max_turbined_m3s",
        "max_outflow_m3s",
        "max_generation_mw",
    )
    assert _cells(bounds.hydro, 1, 1, *columns) == (12.0, 60.0, 500.0, None)
    assert _cells(bounds.hydro, 1, 2, *columns) == pytest.approx(
        (10.0, (100 * 50.0 + 300 * 40.0) / 400, 500.0, (100 * 40.0 + 300 * 20.0) / 400)
    )
    assert [d.code for d in collected] == ["report-file-missing"]


def test_the_dump_gives_the_generation_bounds_of_a_thermal(tmp_path: Path) -> None:
    output_dir = _case(tmp_path, thermals=[_thermal(5)], stage_blocks={0: _TWO_BLOCKS})
    _write_dump(
        tmp_path,
        [
            (THERMAL, 5, 0, None, GENERATION_MIN, 20.0),
            (THERMAL, 5, 0, None, GENERATION_MAX, 100.0),
            (THERMAL, 5, 0, 1, GENERATION_MIN, 10.0),
            (THERMAL, 5, 0, 1, GENERATION_MAX, 80.0),
        ],
    )

    bounds, collected = _read(output_dir)

    assert _cells(
        bounds.thermal, 5, 0, "min_generation_mw", "max_generation_mw"
    ) == pytest.approx(
        ((100 * 20.0 + 300 * 10.0) / 400, (100 * 100.0 + 300 * 80.0) / 400)
    )
    assert collected == []


def test_without_the_dump_a_thermal_takes_its_case_bounds(tmp_path: Path) -> None:
    output_dir = _case(
        tmp_path,
        thermals=[_thermal(5)],
        stage_blocks={stage: _TWO_BLOCKS for stage in range(3)},
    )
    _write_constraints(
        tmp_path,
        "thermal_bounds",
        [
            {
                "thermal_id": 5,
                "stage_id": 1,
                "block_id": None,
                "min_generation_mw": None,
                "max_generation_mw": 90.0,
                "cost_per_mwh": 50.0,
            },
            {
                "thermal_id": 5,
                "stage_id": 2,
                "block_id": 1,
                "min_generation_mw": 0.0,
                "max_generation_mw": 50.0,
                "cost_per_mwh": 50.0,
            },
        ],
    )

    bounds, _ = _read(output_dir)

    pair = ("min_generation_mw", "max_generation_mw")
    assert _cells(bounds.thermal, 5, 0, *pair) == (10.0, 100.0)
    assert _cells(bounds.thermal, 5, 1, *pair) == (10.0, 90.0)
    assert _cells(bounds.thermal, 5, 2, *pair) == pytest.approx(
        ((100 * 10.0 + 300 * 0.0) / 400, (100 * 100.0 + 300 * 50.0) / 400)
    )


def test_without_block_hours_block_zero_stands_for_the_stage(tmp_path: Path) -> None:
    output_dir = _case(tmp_path, hydros=[_hydro(1)])
    _write_dump(
        tmp_path,
        [
            (HYDRO, 1, 0, None, TURBINED_MAX, 100.0),
            (HYDRO, 1, 0, 0, TURBINED_MAX, 70.0),
            (HYDRO, 1, 0, 1, TURBINED_MAX, 900.0),
        ],
    )

    bounds, _ = _read(output_dir)

    assert _cells(bounds.hydro, 1, 0, "max_turbined_m3s") == (70.0,)


def test_every_plant_and_stage_has_one_row(tmp_path: Path) -> None:
    output_dir = _case(
        tmp_path,
        hydros=[_hydro(1), _hydro(2)],
        thermals=[_thermal(5)],
        stage_blocks={stage: [(0, 744.0)] for stage in range(3)},
    )
    _write_dump(
        tmp_path,
        [
            (HYDRO, 1, 0, None, TURBINED_MAX, 60.0),
            (HYDRO, 99, 0, None, TURBINED_MAX, 60.0),
            (THERMAL, 5, 1, None, GENERATION_MAX, 90.0),
        ],
    )

    bounds, _ = _read(output_dir)

    assert bounds.hydro.select("entity_id", "stage_id").rows() == [
        (plant, stage) for plant in (1, 2) for stage in range(3)
    ]
    assert bounds.thermal.select("entity_id", "stage_id").rows() == [
        (5, stage) for stage in range(3)
    ]
    hydro_columns = [c for pair in HYDRO_BOUND_COLUMNS.values() for c in pair]
    assert list(HYDRO_BOUND_COLUMNS) == [
        "storage_final_hm3",
        "turbined_m3s",
        "outflow_m3s",
        "generation_mw",
        "spillage_m3s",
        "diverted_outflow_m3s",
        "diverted_inflow_m3s",
        "pumped_out_m3s",
        "pumped_in_m3s",
    ]
    assert THERMAL_BOUND_COLUMNS == {
        "generation_mw": ("min_generation_mw", "max_generation_mw")
    }
    assert bounds.hydro.schema == pl.Schema(
        {
            "entity_id": pl.Int64,
            "stage_id": pl.Int64,
            **{c: pl.Float64 for c in hydro_columns},
        }
    )
    assert bounds.thermal.schema == pl.Schema(
        {
            "entity_id": pl.Int64,
            "stage_id": pl.Int64,
            "min_generation_mw": pl.Float64,
            "max_generation_mw": pl.Float64,
        }
    )


def test_without_stages_json_or_dump_the_stages_come_from_the_constraints_files(
    tmp_path: Path,
) -> None:
    output_dir = _case(tmp_path, hydros=[_hydro(1)])
    _write_constraints(
        tmp_path,
        "hydro_bounds",
        [
            {"hydro_id": 1, "stage_id": 3, "block_id": None, "max_turbined_m3s": 60.0},
            {"hydro_id": 1, "stage_id": 5, "block_id": 0, "max_turbined_m3s": 70.0},
        ],
    )

    bounds, _ = _read(output_dir)

    assert bounds.hydro.select("stage_id").to_series().to_list() == [3, 5]
    assert [_cells(bounds.hydro, 1, s, "max_turbined_m3s") for s in (3, 5)] == [
        (60.0,),
        (70.0,),
    ]


def test_a_case_without_stages_has_typed_empty_frames(tmp_path: Path) -> None:
    output_dir = _case(tmp_path, hydros=[_hydro(1)], thermals=[_thermal(5)])

    bounds, _ = _read(output_dir)

    assert bounds.hydro.is_empty()
    assert bounds.thermal.is_empty()
    assert bounds.hydro.columns == ["entity_id", "stage_id"] + [
        c for pair in HYDRO_BOUND_COLUMNS.values() for c in pair
    ]
    assert bounds.thermal.columns == [
        "entity_id",
        "stage_id",
        "min_generation_mw",
        "max_generation_mw",
    ]


def test_an_absent_dump_is_one_missing_file_note(tmp_path: Path) -> None:
    output_dir = _case(
        tmp_path,
        hydros=[_hydro(1), _hydro(2)],
        thermals=[_thermal(5)],
        stage_blocks=_ONE_STAGE,
    )

    bounds, collected = _read(output_dir)

    [note] = collected
    assert (note.code, note.severity, note.title) == (
        "report-file-missing",
        Severity.INFO,
        f"{_DUMP_FILE} not found",
    )
    assert note.summary == f"{_DUMP_FILE} was not found, so {_DUMP_EFFECT}"
    assert _cells(bounds.hydro, 2, 0, "max_turbined_m3s") == (50.0,)
    assert _cells(bounds.thermal, 5, 0, "max_generation_mw") == (100.0,)


def test_a_dump_without_its_columns_warns_and_falls_back_to_the_case_files(
    tmp_path: Path,
) -> None:
    output_dir = _case(tmp_path, hydros=[_hydro(1)], stage_blocks=_ONE_STAGE)
    _write_dump(tmp_path, [(HYDRO, 1, 0, None, TURBINED_MAX, 60.0)])
    drop_column(output_dir, "training/dictionaries/bounds.parquet", "bound_value")

    bounds, collected = _read(output_dir)

    [warning] = collected
    assert (warning.code, warning.severity, warning.title) == (
        "report-file-unreadable",
        Severity.WARNING,
        f"{_DUMP_FILE} could not be read",
    )
    assert warning.summary == f"{_DUMP_FILE} could not be read, so {_DUMP_EFFECT}"
    assert "Reason: no bound_value column" in warning.notes
    assert _cells(bounds.hydro, 1, 0, "max_turbined_m3s") == (50.0,)


def test_a_dump_without_block_ids_is_read_as_stage_rows_only(tmp_path: Path) -> None:
    output_dir = _case(tmp_path, hydros=[_hydro(1)], stage_blocks={0: _TWO_BLOCKS})
    _write_dump(tmp_path, [(HYDRO, 1, 0, None, TURBINED_MAX, 60.0)])
    drop_column(output_dir, "training/dictionaries/bounds.parquet", "block_id")

    bounds, collected = _read(output_dir)

    assert _cells(bounds.hydro, 1, 0, "max_turbined_m3s") == (60.0,)
    assert collected == []


def test_a_corrupt_dump_raises(tmp_path: Path) -> None:
    output_dir = _case(tmp_path, hydros=[_hydro(1)], stage_blocks=_ONE_STAGE)
    write_corrupt_parquet(tmp_path / _DUMP_FILE)

    with pytest.raises(NovomodeloReadError, match="bounds.parquet"):
        _read(output_dir)


@pytest.mark.parametrize("name", ["hydro_bounds", "thermal_bounds"])
def test_a_corrupt_constraints_file_raises(tmp_path: Path, name: str) -> None:
    output_dir = _case(tmp_path, hydros=[_hydro(1)], stage_blocks=_ONE_STAGE)
    _write_dump(tmp_path, [])
    write_corrupt_parquet(tmp_path / "constraints" / f"{name}.parquet")

    with pytest.raises(NovomodeloReadError, match=name):
        _read(output_dir)


def test_an_absent_constraints_file_is_no_finding(tmp_path: Path) -> None:
    output_dir = _case(
        tmp_path,
        hydros=[_hydro(1)],
        thermals=[_thermal(5)],
        stage_blocks=_ONE_STAGE,
    )
    _write_dump(tmp_path, [(HYDRO, 1, 0, None, TURBINED_MAX, 60.0)])

    bounds, collected = _read(output_dir)

    assert collected == []
    assert _cells(bounds.hydro, 1, 0, "max_turbined_m3s") == (60.0,)


def test_a_bound_less_hydro_bounds_file_with_no_thermal_file_reads_as_unbounded(
    tmp_path: Path,
) -> None:
    output_dir = _case(
        tmp_path, hydros=[{"id": 1, "name": "H1"}], stage_blocks=_ONE_STAGE
    )
    _write_constraints(
        tmp_path,
        "hydro_bounds",
        [{"hydro_id": 1, "stage_id": 0, "block_id": None, "water_withdrawal_m3s": 2.0}],
    )

    bounds, _ = _read(output_dir)

    unbounded = dict.fromkeys(bounds.hydro.columns[2:])
    assert _row(bounds.hydro, 1, 0) == {
        "entity_id": 1,
        "stage_id": 0,
        **unbounded,
        "max_diverted_outflow_m3s": 0.0,
    }
    assert bounds.thermal.is_empty()


def test_a_station_bound_is_the_pumped_out_bound_of_its_source(tmp_path: Path) -> None:
    output_dir = _case(tmp_path, hydros=[_hydro(1), _hydro(2)], stage_blocks=_ONE_STAGE)
    _write_stations(tmp_path, [_station(7, 1, 2, min_m3s=3.0, max_m3s=100.0)])

    bounds, _ = _read(output_dir)

    assert _cells(bounds.hydro, 1, 0, *_PUMPED_OUT) == (3.0, 100.0)
    assert _cells(bounds.hydro, 2, 0, *_PUMPED_OUT) == _NO_BOUND


def test_a_station_bound_is_the_pumped_in_bound_of_its_destination(
    tmp_path: Path,
) -> None:
    output_dir = _case(tmp_path, hydros=[_hydro(1), _hydro(2)], stage_blocks=_ONE_STAGE)
    _write_stations(tmp_path, [_station(7, 1, 2, min_m3s=3.0, max_m3s=100.0)])

    bounds, _ = _read(output_dir)

    assert _cells(bounds.hydro, 2, 0, *_PUMPED_IN) == (3.0, 100.0)
    assert _cells(bounds.hydro, 1, 0, *_PUMPED_IN) == _NO_BOUND


def test_two_stations_at_one_plant_add_their_bounds(tmp_path: Path) -> None:
    output_dir = _case(
        tmp_path, hydros=[_hydro(1), _hydro(2), _hydro(3)], stage_blocks=_ONE_STAGE
    )
    _write_stations(
        tmp_path,
        [
            _station(7, 1, 3, min_m3s=2.0, max_m3s=100.0),
            _station(8, 1, 2, min_m3s=1.0, max_m3s=50.0),
            _station(9, 2, 3, min_m3s=4.0, max_m3s=20.0),
        ],
    )

    bounds, _ = _read(output_dir)

    assert _cells(bounds.hydro, 1, 0, *_PUMPED_OUT) == (3.0, 150.0)
    assert _cells(bounds.hydro, 3, 0, *_PUMPED_IN) == (6.0, 120.0)
    assert _cells(bounds.hydro, 2, 0, *_PUMPED_OUT) == (4.0, 20.0)
    assert _cells(bounds.hydro, 2, 0, *_PUMPED_IN) == (1.0, 50.0)


def test_a_side_unbounded_at_one_summed_station_is_unbounded_at_the_plant(
    tmp_path: Path,
) -> None:
    output_dir = _case(
        tmp_path,
        hydros=[_hydro(1), _hydro(2)],
        stage_blocks={stage: [(0, 744.0)] for stage in range(3)},
    )
    _write_stations(
        tmp_path,
        [
            _station(7, 1, 2, min_m3s=1.0, max_m3s=100.0),
            _station(8, 1, 2, min_m3s=2.0, max_m3s=50.0),
        ],
    )
    _write_constraints(
        tmp_path,
        "pumping_bounds",
        [
            {
                "pumping_station_id": 8,
                "stage_id": 1,
                "block_id": None,
                "max_m3s": 99999.0,
            }
        ],
    )

    bounds, _ = _read(output_dir)

    expected = [(3.0, 150.0), (3.0, None), (3.0, 150.0)]
    assert [_cells(bounds.hydro, 1, s, *_PUMPED_OUT) for s in range(3)] == expected
    assert [_cells(bounds.hydro, 2, s, *_PUMPED_IN) for s in range(3)] == expected


def test_the_dump_gives_the_flow_bounds_of_a_station_block_hours_weighted(
    tmp_path: Path,
) -> None:
    output_dir = _case(
        tmp_path, hydros=[_hydro(1), _hydro(2)], stage_blocks={0: _TWO_BLOCKS}
    )
    _write_stations(tmp_path, [_station(7, 1, 2, min_m3s=9.0, max_m3s=900.0)])
    _write_dump(
        tmp_path,
        [
            (PUMPING, 7, 0, None, FLOW_MIN, 2.0),
            (PUMPING, 7, 0, None, FLOW_MAX, 100.0),
            (PUMPING, 7, 0, 1, FLOW_MAX, 60.0),
        ],
    )
    _write_constraints(
        tmp_path,
        "pumping_bounds",
        [{"pumping_station_id": 7, "stage_id": 0, "block_id": None, "max_m3s": 5.0}],
    )

    bounds, collected = _read(output_dir)

    expected = (2.0, (100 * 100.0 + 300 * 60.0) / 400)
    assert _cells(bounds.hydro, 1, 0, *_PUMPED_OUT) == pytest.approx(expected)
    assert _cells(bounds.hydro, 2, 0, *_PUMPED_IN) == pytest.approx(expected)
    assert collected == []


def test_without_the_dump_a_station_takes_its_case_bounds(tmp_path: Path) -> None:
    output_dir = _case(
        tmp_path,
        hydros=[_hydro(1), _hydro(2)],
        stage_blocks={stage: _TWO_BLOCKS for stage in range(3)},
    )
    _write_stations(tmp_path, [_station(7, 1, 2, min_m3s=1.0, max_m3s=80.0)])
    _write_constraints(
        tmp_path,
        "pumping_bounds",
        [
            {"pumping_station_id": 7, "stage_id": 1, "block_id": None, "max_m3s": 60.0},
            {
                "pumping_station_id": 7,
                "stage_id": 2,
                "block_id": 1,
                "min_m3s": 0.0,
                "max_m3s": 20.0,
            },
        ],
    )

    bounds, _ = _read(output_dir)

    assert _cells(bounds.hydro, 1, 0, *_PUMPED_OUT) == (1.0, 80.0)
    assert _cells(bounds.hydro, 1, 1, *_PUMPED_OUT) == (1.0, 60.0)
    assert _cells(bounds.hydro, 2, 2, *_PUMPED_IN) == pytest.approx(
        ((100 * 1.0 + 300 * 0.0) / 400, (100 * 80.0 + 300 * 20.0) / 400)
    )


def test_a_plant_without_a_station_has_no_pumped_bound(tmp_path: Path) -> None:
    output_dir = _case(
        tmp_path,
        hydros=[_hydro(1), _hydro(2), _hydro(3)],
        stage_blocks={stage: [(0, 744.0)] for stage in range(2)},
    )
    _write_stations(tmp_path, [_station(7, 1, 2, min_m3s=3.0, max_m3s=100.0)])

    bounds, _ = _read(output_dir)

    for stage in range(2):
        assert _cells(bounds.hydro, 3, stage, *_PUMPED_OUT, *_PUMPED_IN) == (
            None,
            None,
            None,
            None,
        )


def test_the_diverted_inflow_bound_sums_the_channels_into_the_plant(
    tmp_path: Path,
) -> None:
    output_dir = _case(
        tmp_path,
        hydros=[
            _hydro(1, diversion={"downstream_id": 3, "max_flow_m3s": 20.0}),
            _hydro(2, diversion={"downstream_id": 3, "max_flow_m3s": 30.0}),
            _hydro(3),
        ],
        stage_blocks={stage: [(0, 744.0)] for stage in range(3)},
    )
    _write_dump(tmp_path, [])
    _write_constraints(
        tmp_path,
        "hydro_bounds",
        [
            {"hydro_id": 1, "stage_id": 1, "block_id": None, "min_diversion_m3s": 5.0},
            {"hydro_id": 2, "stage_id": 1, "block_id": None, "min_diversion_m3s": 2.0},
            {"hydro_id": 1, "stage_id": 2, "block_id": None, "min_diversion_m3s": 5.0},
        ],
    )

    bounds, _ = _read(output_dir)

    assert [_cells(bounds.hydro, 3, s, *_DIVERTED_IN) for s in range(3)] == [
        (None, 50.0),
        (7.0, 50.0),
        (None, 50.0),
    ]
    assert _cells(bounds.hydro, 1, 0, *_DIVERTED_IN) == _NO_BOUND


def test_a_channel_without_a_maximum_leaves_the_diverted_inflow_unbounded(
    tmp_path: Path,
) -> None:
    output_dir = _case(
        tmp_path,
        hydros=[
            _hydro(1, diversion={"downstream_id": 3, "max_flow_m3s": None}),
            _hydro(2, diversion={"downstream_id": 3, "max_flow_m3s": 30.0}),
            _hydro(3),
        ],
        stage_blocks={stage: [(0, 744.0)] for stage in range(2)},
    )
    _write_dump(tmp_path, [])
    _write_constraints(
        tmp_path,
        "hydro_bounds",
        [{"hydro_id": 1, "stage_id": 1, "block_id": None, "max_diversion_m3s": 40.0}],
    )

    bounds, _ = _read(output_dir)

    assert _cells(bounds.hydro, 3, 0, *_DIVERTED_IN) == _NO_BOUND
    assert _cells(bounds.hydro, 3, 1, *_DIVERTED_IN) == (None, 70.0)


def test_a_case_without_pumping_stations_is_no_finding(tmp_path: Path) -> None:
    output_dir = _case(tmp_path, hydros=[_hydro(1), _hydro(2)], stage_blocks=_ONE_STAGE)
    _write_dump(tmp_path, [])

    bounds, collected = _read(output_dir)

    assert collected == []
    for plant in (1, 2):
        assert _cells(bounds.hydro, plant, 0, *_PUMPED_OUT, *_PUMPED_IN) == (
            None,
            None,
            None,
            None,
        )
