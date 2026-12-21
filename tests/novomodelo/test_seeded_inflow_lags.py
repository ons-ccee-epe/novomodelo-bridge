"""Tests for :func:`read_seeded_inflow_lags`, the lags a simulation starts from,
read from the ``simulation/inflow_lags`` partitions of a run."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from novomodelo_bridge.novomodelo.inflow_scenarios import read_seeded_inflow_lags
from novomodelo_bridge.novomodelo.readers import NovomodeloReadError
from tests.novomodelo_output_builders import write_sim_entity_partition

SCENARIOS = (0, 1)
STAGES = (0, 1, 2)
HYDROS = (3, 7)
LAGS = (0, 1)


def _seed(scenario: int, stage: int, hydro: int, lag: int) -> float:
    return 1000.0 * scenario + 100.0 * stage + 10.0 * hydro + lag + 0.5


def _row(stage: int, hydro: int, lag: int, inflow: float | None) -> dict[str, object]:
    return {
        "stage_id": stage,
        "node_id": stage,
        "hydro_id": hydro,
        "lag_index": lag,
        "inflow_m3s": inflow,
    }


def _rows(scenario: int, stages: Iterable[int] = STAGES) -> list[dict[str, object]]:
    return [
        _row(stage, hydro, lag, _seed(scenario, stage, hydro, lag))
        for stage in stages
        for hydro in HYDROS
        for lag in LAGS
    ]


def _write(output_dir: Path, scenario: int, rows: list[dict[str, object]]) -> None:
    write_sim_entity_partition(output_dir, "inflow_lags", scenario, rows)


def _write_run(output_dir: Path) -> None:
    for scenario in SCENARIOS:
        _write(output_dir, scenario, _rows(scenario))


def test_the_first_stage_of_the_first_scenario_is_read_sorted_by_plant_and_lag(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    for scenario in SCENARIOS:
        _write(output, scenario, list(reversed(_rows(scenario))))

    lags = read_seeded_inflow_lags(output)

    assert lags is not None
    assert lags.columns == ["hydro_id", "lag_index", "inflow_m3s"]
    assert lags.schema == {
        "hydro_id": pl.Int64,
        "lag_index": pl.Int64,
        "inflow_m3s": pl.Float64,
    }
    assert lags.rows() == [
        (hydro, lag, _seed(0, 0, hydro, lag)) for hydro in HYDROS for lag in LAGS
    ]


def test_the_first_stage_and_scenario_are_the_smallest_ids_not_zero(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    for scenario in (5, 3, 9):
        _write(output, scenario, _rows(scenario, stages=(4, 2, 6)))

    lags = read_seeded_inflow_lags(output)

    assert lags is not None
    assert lags.rows() == [
        (hydro, lag, _seed(3, 2, hydro, lag)) for hydro in HYDROS for lag in LAGS
    ]


def test_a_seed_of_zero_is_a_value_not_an_absence(tmp_path: Path) -> None:
    output = tmp_path / "output"
    _write(output, 0, [_row(0, 3, 0, 0.0), _row(0, 3, 1, 0.0)])

    lags = read_seeded_inflow_lags(output)

    assert lags is not None
    assert lags.rows() == [(3, 0, 0.0), (3, 1, 0.0)]


def test_a_run_without_inflow_lags_reads_as_none(tmp_path: Path) -> None:
    output = tmp_path / "output"
    (output / "simulation").mkdir(parents=True)

    assert read_seeded_inflow_lags(output) is None


def test_a_partition_without_rows_reads_as_none(tmp_path: Path) -> None:
    schema = pa.schema(
        [
            ("stage_id", pa.int32()),
            ("node_id", pa.int32()),
            ("hydro_id", pa.int32()),
            ("lag_index", pa.int32()),
            ("inflow_m3s", pa.float64()),
        ]
    )
    partition = tmp_path / "output" / "simulation" / "inflow_lags" / "scenario_id=0000"
    partition.mkdir(parents=True)
    pq.write_table(schema.empty_table(), partition / "data.parquet")

    assert read_seeded_inflow_lags(tmp_path / "output") is None


def test_a_repeated_lag_of_a_plant_is_refused_with_the_plant(tmp_path: Path) -> None:
    output = tmp_path / "output"
    _write_run(output)
    _write(output, 0, _rows(0) + [_row(0, 7, 1, 1.0)])

    with pytest.raises(NovomodeloReadError, match=r"inflow_lags.*hydro_id 7.*repeats"):
        read_seeded_inflow_lags(output)


def test_the_first_repeated_lag_in_plant_and_lag_order_is_reported(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    _write(
        output,
        0,
        [
            _row(0, 7, 0, 1.0),
            _row(0, 7, 0, 2.0),
            _row(0, 3, 1, 3.0),
            _row(0, 3, 1, 4.0),
        ],
    )

    with pytest.raises(
        NovomodeloReadError, match=r"hydro_id 3 repeats.*stage_id 0, lag_index 1"
    ):
        read_seeded_inflow_lags(output)


def test_a_repeat_outside_the_first_stage_and_scenario_is_not_read(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    _write_run(output)
    _write(output, 1, _rows(1) + [_row(0, 3, 0, 1.0)])
    _write(output, 0, _rows(0) + [_row(1, 3, 0, 1.0)])

    lags = read_seeded_inflow_lags(output)

    assert lags is not None
    assert lags.height == len(HYDROS) * len(LAGS)


def test_the_first_stage_is_the_smallest_of_the_first_scenario_not_of_the_run(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    for scenario, stages in ((7, (2, 3)), (5, (6, 4)), (9, (1, 8))):
        _write(output, scenario, _rows(scenario, stages=stages))

    lags = read_seeded_inflow_lags(output)

    assert lags is not None
    assert lags.rows() == [
        (hydro, lag, _seed(5, 4, hydro, lag)) for hydro in HYDROS for lag in LAGS
    ]


@pytest.mark.parametrize("malformed", ["a null inflow", "no inflow column"])
def test_a_partition_of_another_scenario_is_not_read(
    tmp_path: Path, malformed: str
) -> None:
    output = tmp_path / "output"
    _write(output, 3, _rows(3))
    other = _rows(5)
    if malformed == "a null inflow":
        other.append(_row(0, 3, 0, None))
    else:
        for row in other:
            del row["inflow_m3s"]
    _write(output, 5, other)

    lags = read_seeded_inflow_lags(output)

    assert lags is not None
    assert lags.rows() == [
        (hydro, lag, _seed(3, 0, hydro, lag)) for hydro in HYDROS for lag in LAGS
    ]


def test_scenarios_in_one_file_without_partition_directories_are_read(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "output" / "simulation" / "inflow_lags"
    directory.mkdir(parents=True)
    rows = [
        {"scenario_id": scenario, **row}
        for scenario, stages in ((5, (6, 4)), (3, (2, 3)))
        for row in _rows(scenario, stages=stages)
    ]
    pq.write_table(pa.Table.from_pylist(rows), directory / "data.parquet")

    lags = read_seeded_inflow_lags(tmp_path / "output")

    assert lags is not None
    assert lags.rows() == [
        (hydro, lag, _seed(3, 2, hydro, lag)) for hydro in HYDROS for lag in LAGS
    ]


def test_a_negative_lag_index_is_refused_with_the_plant(tmp_path: Path) -> None:
    output = tmp_path / "output"
    _write(output, 0, _rows(0) + [_row(0, 7, -1, 1.0)])

    with pytest.raises(
        NovomodeloReadError, match=r"inflow_lags.*hydro_id 7.*negative lag_index"
    ):
        read_seeded_inflow_lags(output)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), None])
def test_an_inflow_that_is_null_or_not_finite_is_refused_with_the_plant(
    tmp_path: Path, bad: float | None
) -> None:
    output = tmp_path / "output"
    _write(output, 0, [_row(0, 3, 0, 1.0), _row(0, 7, 1, bad)])

    with pytest.raises(
        NovomodeloReadError,
        match=r"inflow_lags.*hydro_id 7.*null or not finite.*lag_index 1",
    ):
        read_seeded_inflow_lags(output)


def test_a_file_that_is_not_parquet_raises_the_scan_error(tmp_path: Path) -> None:
    partition = tmp_path / "output" / "simulation" / "inflow_lags" / "scenario_id=0000"
    partition.mkdir(parents=True)
    (partition / "data.parquet").write_bytes(b"not a parquet file")

    with pytest.raises(NovomodeloReadError, match=r"Failed to scan parquets"):
        read_seeded_inflow_lags(tmp_path / "output")


def test_a_partition_lacking_the_inflow_column_raises_the_read_error(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    rows = _rows(0)
    for row in rows:
        del row["inflow_m3s"]
    _write(output, 0, rows)

    with pytest.raises(
        NovomodeloReadError, match=r"Failed to read .*simulation.inflow_lags"
    ) as caught:
        read_seeded_inflow_lags(output)

    assert isinstance(caught.value.__cause__, pl.exceptions.ColumnNotFoundError)


def test_one_collect_reads_only_the_projected_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "output"
    _write_run(output)
    plans: list[pl.LazyFrame] = []
    collect = pl.LazyFrame.collect

    def counting(self: pl.LazyFrame, **kwargs: Any) -> pl.DataFrame:
        plans.append(self)
        return collect(self, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", counting)

    assert read_seeded_inflow_lags(output) is not None

    assert len(plans) == 1
    assert "PROJECT 5/6 COLUMNS" in plans[0].explain()
