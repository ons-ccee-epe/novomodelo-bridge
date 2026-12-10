"""Tests for the inflow indicators file ``build_dashboard`` writes beside the
dashboard HTML, over small solved cases built in ``tmp_path``.

The case has three plants of ids 1 to 3, a monthly cycle, 36 stages, a history
of 30 years and a fitted PAR(1) model; a test leaves out the part it is about.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from novomodelo_bridge.cli import app
from novomodelo_bridge.core.errors import OutputWriteError
from novomodelo_bridge.dashboard import DashboardArtifacts, build_dashboard
from novomodelo_bridge.dashboard.data import DashboardData
from novomodelo_bridge.dashboard.inflow_indicators_file import (
    inflow_indicators_path,
    write_inflow_indicators,
)
from novomodelo_bridge.dashboard.inflow_quality import InflowQualityData
from novomodelo_bridge.novomodelo.inflow_indicators_schema import (
    INFLOW_INDICATORS_ARROW_SCHEMA,
    METADATA_KEY,
    SCHEMA_VERSION,
    IndicatorTableError,
)
from tests.cli.conftest import _run_cli_subprocess
from tests.novomodelo_output_builders import (
    SolvedCaseSpec,
    build_solved_case,
    write_fitted_inflow,
    write_inflow_history,
    write_monthly_stage_seasons,
)

HYDROS = (1, 2, 3)
STAGES = 36


def _case(
    tmp_path: Path,
    *,
    hydros: tuple[str, ...] = ("FURNAS", "ITAIPU", "TUCURUI"),
    seasons: bool = True,
    history: bool = True,
    fitted: bool = True,
) -> Path:
    build_solved_case(
        tmp_path,
        SolvedCaseSpec(hydros=hydros, id_offset=HYDROS[0], stages=STAGES, scenarios=20),
    )
    if seasons:
        write_monthly_stage_seasons(tmp_path)
    if history:
        write_inflow_history(tmp_path, HYDROS)
    if fitted:
        write_fitted_inflow(tmp_path / "output", HYDROS, STAGES)
    return tmp_path


def _header(path: Path) -> dict[str, object]:
    metadata = pq.read_schema(path).metadata
    return json.loads(metadata[METADATA_KEY.encode()])


def _quality(case_dir: Path) -> InflowQualityData:
    return DashboardData.load(case_dir).inflow_quality


def _stray_files(directory: Path) -> list[Path]:
    return sorted(directory.rglob("*.partial"))


def test_the_indicators_path_takes_the_stem_of_the_html() -> None:
    assert inflow_indicators_path(Path("case/dashboard.html")) == Path(
        "case/dashboard_inflow_indicators.parquet"
    )
    assert inflow_indicators_path(Path("out/report.v2.html")) == Path(
        "out/report.v2_inflow_indicators.parquet"
    )


def test_the_dashboard_writes_the_indicators_beside_the_html(tmp_path: Path) -> None:
    case_dir = _case(tmp_path)

    artifacts = build_dashboard(case_dir, case_dir / "dashboard.html")

    assert artifacts == DashboardArtifacts(
        html=case_dir / "dashboard.html",
        inflow_indicators=case_dir / "dashboard_inflow_indicators.parquet",
    )
    assert artifacts.html.is_file()
    path = artifacts.inflow_indicators
    assert pq.read_schema(path).remove_metadata() == INFLOW_INDICATORS_ARROW_SCHEMA
    header = _header(path)
    assert header["schema_version"] == SCHEMA_VERSION
    assert header["novomodelo_version"] == "0.21.0"
    assert _stray_files(case_dir) == []


def test_the_file_holds_the_table_and_the_header_of_the_dashboard_data(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path)

    artifacts = build_dashboard(case_dir, case_dir / "dashboard.html")

    quality = _quality(case_dir)
    assert quality.table.height > 0
    assert pl.read_parquet(artifacts.inflow_indicators).equals(quality.table)
    assert _header(artifacts.inflow_indicators) == quality.header
    column = pq.ParquetFile(artifacts.inflow_indicators).metadata.row_group(0).column(0)
    assert column.compression == "ZSTD"


def test_the_command_derives_the_file_name_from_the_output_path(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path / "case")
    output_path = tmp_path / "out" / "report.html"

    result = CliRunner().invoke(
        app, ["dashboard", str(case_dir), "-o", str(output_path)]
    )

    assert result.exit_code == 0, result.output
    assert output_path.is_file()
    assert (tmp_path / "out" / "report_inflow_indicators.parquet").is_file()
    assert not (case_dir / "dashboard_inflow_indicators.parquet").exists()


def test_a_case_without_a_history_or_a_fit_writes_those_sides_null_with_their_reason(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path, history=False, fitted=False)

    artifacts = build_dashboard(case_dir, case_dir / "dashboard.html")

    path = artifacts.inflow_indicators
    assert pq.read_schema(path).remove_metadata() == INFLOW_INDICATORS_ARROW_SCHEMA
    table = pl.read_parquet(path)
    for side, reason in (
        ("historical", "no_history"),
        ("model", "no_stochastic_export"),
    ):
        rows = table.filter(pl.col("side") == side)
        assert rows.height > 0
        assert rows["value"].null_count() == rows.height
        assert set(rows["null_reason"]) == {reason}
    assert (
        table.filter(pl.col("side") == "synthetic")["value"].null_count() < table.height
    )
    assert _header(path)["history_years"] is None


def test_a_case_without_a_simulation_of_plants_or_a_history_writes_no_value(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path, hydros=(), history=False, fitted=False)

    artifacts = build_dashboard(case_dir, case_dir / "dashboard.html")

    path = artifacts.inflow_indicators
    assert pq.read_schema(path).remove_metadata() == INFLOW_INDICATORS_ARROW_SCHEMA
    assert (
        pl.read_parquet(path)["value"].null_count() == pq.read_metadata(path).num_rows
    )


def test_a_case_without_seasons_writes_a_file_of_no_rows(tmp_path: Path) -> None:
    case_dir = _case(tmp_path, seasons=False, history=False, fitted=False)

    artifacts = build_dashboard(case_dir, case_dir / "dashboard.html")

    path = artifacts.inflow_indicators
    assert pq.read_schema(path).remove_metadata() == INFLOW_INDICATORS_ARROW_SCHEMA
    assert pq.read_metadata(path).num_rows == 0
    assert _header(path)["schema_version"] == SCHEMA_VERSION
    assert _header(path)["weighting"] is None


def test_a_rerun_replaces_an_old_file_that_is_not_a_parquet(tmp_path: Path) -> None:
    case_dir = _case(tmp_path)
    old = case_dir / "dashboard_inflow_indicators.parquet"
    old.write_bytes(b"old")

    build_dashboard(case_dir, case_dir / "dashboard.html")

    assert pq.read_schema(old).remove_metadata() == INFLOW_INDICATORS_ARROW_SCHEMA
    assert pq.read_metadata(old).num_rows > 0
    assert _stray_files(case_dir) == []


def test_a_target_that_cannot_be_replaced_is_an_output_write_error_without_a_partial(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path)
    (case_dir / "dashboard_inflow_indicators.parquet").mkdir()

    with pytest.raises(OutputWriteError, match="inflow indicators file") as caught:
        build_dashboard(case_dir, case_dir / "dashboard.html")

    assert caught.value.path == str(case_dir / "dashboard_inflow_indicators.parquet")
    assert not (case_dir / "dashboard.html").exists()
    assert _stray_files(case_dir) == []


def test_the_command_exits_1_before_it_writes_the_html_when_the_indicators_fail(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path)
    (case_dir / "dashboard_inflow_indicators.parquet").mkdir()

    result = _run_cli_subprocess("dashboard", str(case_dir))

    assert result.returncode == 1, result.stderr
    assert not (case_dir / "dashboard.html").exists()
    assert _stray_files(case_dir) == []


def test_a_table_with_a_null_entity_name_is_refused_and_nothing_is_written(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path / "case")
    quality = _quality(case_dir)
    broken = quality.table.with_columns(
        pl.when(pl.int_range(pl.len()) == 3)
        .then(None)
        .otherwise(pl.col("entity_name"))
        .alias("entity_name")
    )
    target = tmp_path / "out"
    target.mkdir()

    with pytest.raises(IndicatorTableError, match="entity_name must not be null") as e:
        write_inflow_indicators(
            dataclasses.replace(quality, table=broken),
            target / "dashboard_inflow_indicators.parquet",
        )

    assert "row 3" in str(e.value)
    assert list(target.iterdir()) == []
