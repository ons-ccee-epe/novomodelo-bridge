"""Tests for :func:`load_inflow_quality`, the inflow indicator table of a
dashboard build, over small solved cases built in ``tmp_path``.

The case has three plants of ids 1 to 3, a monthly cycle, 20 simulated
scenarios and 36 stages, a history of 30 years and a fitted PAR(1) model with
coefficient 0.5; a test damages or leaves out the part it is about.
"""

from __future__ import annotations

import calendar
import json
import re
import statistics
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.dashboard import build_dashboard
from novomodelo_bridge.dashboard import data as data_module
from novomodelo_bridge.dashboard.data import (
    DashboardData,
    load_entity_metadata,
    load_output_metadata,
    load_stochastic_data,
    load_temporal_context,
)
from novomodelo_bridge.dashboard.inflow_quality import (
    InflowQualityData,
    _blank_entity_rows,
    _EntityStarts,
    load_inflow_quality,
)
from novomodelo_bridge.novomodelo.inflow_dry_spells import DrySpellSettings
from novomodelo_bridge.novomodelo.inflow_indicators import IndicatorContext
from novomodelo_bridge.novomodelo.inflow_indicators_schema import (
    INFLOW_INDICATORS_SCHEMA,
    METADATA_KEY,
    validate_indicator_table,
)
from novomodelo_bridge.novomodelo.inflow_scenarios import (
    read_synthetic_inflow_scenarios,
)
from novomodelo_bridge.novomodelo.readers import (
    read_novomodelo_scenario_weights,
    read_novomodelo_stage_seasons,
)
from tests.novomodelo_output_builders import (
    SolvedCaseSpec,
    build_solved_case,
    corrupt_file,
    drop_partition,
    write_corrupt_parquet,
    write_corrupt_sim_parquet,
    write_fitted_inflow,
    write_inflow_history,
    write_monthly_stage_seasons,
)

HYDROS = (1, 2, 3)
STAGES = 36
SCENARIOS = 20
CYCLE = 12
MARCH = 2
SEEDED_LAGS_Z0 = {1: 2.0, 2: 0.0, 3: 0.0}
CATEGORY = "Inflow scenario quality"
FINDING_CODES = (
    "inflow-scenario-comparison-invalid",
    "inflow-model-moments-unavailable",
    "inflow-zero-variance",
    "inflow-history-plant-missing",
    "inflow-history-partial-months",
)
BURN_IN_FINDING = "inflow-burn-in-exceeds-horizon"
ENTITY_BURN_IN_KEYS = (
    "burn_in_entity_min_occurrences",
    "burn_in_entity_median_occurrences",
    "burn_in_entity_max_occurrences",
    "burn_in_entities_without_window",
)
INDICATORS_FILE = "_inflow_indicators.parquet"
CHANGELOG = Path(__file__).resolve().parents[2] / "CHANGELOG.md"
NOT_POSITIVE_SEMIDEFINITE = [[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]]


def _case(
    tmp_path: Path,
    *,
    stages: int = STAGES,
    history: tuple[int, ...] = HYDROS,
    partial_months: Mapping[int, tuple[int, int]] | None = None,
    fitted_stages: int | None = STAGES,
    psi: float = 0.5,
    seeded_lags: bool = True,
    seeded_lags_z0: Mapping[int, float] = SEEDED_LAGS_Z0,
    stages_per_season: int = 1,
) -> Path:
    build_solved_case(
        tmp_path,
        SolvedCaseSpec(
            hydros=("FURNAS", "ITAIPU", "TUCURUI"),
            id_offset=HYDROS[0],
            stages=stages,
            scenarios=SCENARIOS,
            seeded_lags_z0=seeded_lags_z0 if seeded_lags else None,
        ),
    )
    write_monthly_stage_seasons(tmp_path, stages_per_season)
    if history:
        write_inflow_history(tmp_path, history, partial_months=partial_months)
    if fitted_stages is not None:
        write_fitted_inflow(
            tmp_path / "output", HYDROS, fitted_stages, psi, stages_per_season
        )
    return tmp_path


def _write_config(case_dir: Path, config: dict) -> None:
    (case_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")


def _set_scheme(case_dir: Path, scheme: str) -> None:
    _write_config(
        case_dir,
        {"simulation": {"scenario_source": {"inflow": {"scheme": scheme}}}},
    )


def _load(case_dir: Path) -> tuple[InflowQualityData, list[dx.Diagnostic]]:
    with dx.collect() as found:
        data = DashboardData.load(case_dir)
    return data.inflow_quality, found


def _load_directly(case_dir: Path) -> tuple[InflowQualityData, list[dx.Diagnostic]]:
    temporal = load_temporal_context(case_dir)
    entities = load_entity_metadata(case_dir, temporal.stages_data)
    stochastic = load_stochastic_data(case_dir)
    metadata = load_output_metadata(case_dir)
    with dx.collect() as found:
        quality = load_inflow_quality(
            case_dir, temporal, entities, stochastic, metadata
        )
    return quality, found


def _warnings(found: list[dx.Diagnostic]) -> list[dx.Diagnostic]:
    return [d for d in found if d.severity is dx.Severity.WARNING]


def _side(table: pl.DataFrame, side: str) -> pl.DataFrame:
    return table.filter(pl.col("side") == side)


def _hydro_means(table: pl.DataFrame, side: str) -> pl.DataFrame:
    return table.filter(
        (pl.col("side") == side)
        & (pl.col("indicator") == "mean")
        & (pl.col("entity_type") == "hydro")
    )


def _hydro_autocorrelation(table: pl.DataFrame, side: str) -> pl.DataFrame:
    return table.filter(
        (pl.col("side") == side)
        & (pl.col("indicator") == "autocorrelation")
        & (pl.col("entity_type") == "hydro")
    )


def _system_mean(table: pl.DataFrame, side: str) -> dict[int, float]:
    rows = table.filter(
        (pl.col("side") == side)
        & (pl.col("indicator") == "mean")
        & (pl.col("entity_type") == "system")
    )
    return dict(rows.select("season_id", "value").iter_rows())


def _reasons(rows: pl.DataFrame) -> list[str | None]:
    return rows["null_reason"].unique().to_list()


def _history_cell(
    table: pl.DataFrame, plant: int, season: int
) -> tuple[float | None, int | None]:
    row = _hydro_means(table, "historical").filter(
        (pl.col("entity_id") == plant) & (pl.col("season_id") == season)
    )
    assert row.height == 1
    return row["value"][0], row["sample_size"][0]


def _findings(found: list[dx.Diagnostic], code: str) -> list[dx.Diagnostic]:
    return [d for d in found if d.code == code]


def _finding(found: list[dx.Diagnostic], code: str) -> dx.Diagnostic:
    [finding] = _findings(found, code)
    assert finding.severity is dx.Severity.INFO
    assert finding.category == CATEGORY
    assert finding.remediation is None
    return finding


def _rows(finding: dx.Diagnostic) -> list[list[object]]:
    assert finding.table is not None
    return [list(row) for row in finding.table.rows]


def _write_correlation(case_dir: Path, matrix: list[list[float]]) -> None:
    group = {
        "entities": [{"type": "inflow", "id": hydro_id} for hydro_id in HYDROS],
        "matrix": matrix,
    }
    document = {
        "method": "spectral",
        "profiles": {"default": {"correlation_groups": [group]}},
        "schedule": [],
    }
    path = case_dir / "output" / "stochastic" / "correlation.json"
    path.write_text(json.dumps(document), encoding="utf-8")


def _write_annual_component(case_dir: Path) -> None:
    keys = [(hydro_id, stage) for hydro_id in HYDROS for stage in range(STAGES)]
    pl.DataFrame(
        {
            "hydro_id": [hydro_id for hydro_id, _ in keys],
            "stage_id": [stage for _, stage in keys],
            "annual_coefficient": [0.1] * len(keys),
            "annual_mean_m3s": [900.0] * len(keys),
            "annual_std_m3s": [90.0] * len(keys),
        }
    ).write_parquet(
        case_dir / "output" / "stochastic" / "inflow_annual_component.parquet"
    )


def _hold_at_zero(case_dir: Path, hydro_id: int) -> None:
    history = case_dir / "scenarios" / "inflow_history.parquet"
    pl.read_parquet(history).with_columns(
        pl.when(pl.col("hydro_id") == hydro_id)
        .then(0.0)
        .otherwise(pl.col("value_m3s"))
        .alias("value_m3s")
    ).write_parquet(history)
    partitions = (case_dir / "output" / "simulation" / "hydros").rglob("data.parquet")
    for partition in partitions:
        frame = pl.from_arrow(pq.read_table(partition, partitioning=None))
        assert isinstance(frame, pl.DataFrame)
        frame.with_columns(
            pl.when(pl.col("hydro_id") == hydro_id)
            .then(0.0)
            .otherwise(pl.col("incremental_inflow_m3s"))
            .alias("incremental_inflow_m3s")
        ).write_parquet(partition)


def _drop_from_simulation(case_dir: Path, hydro_id: int) -> None:
    partitions = (case_dir / "output" / "simulation" / "hydros").rglob("data.parquet")
    for partition in partitions:
        frame = pl.from_arrow(pq.read_table(partition, partitioning=None))
        assert isinstance(frame, pl.DataFrame)
        frame.filter(pl.col("hydro_id") != hydro_id).write_parquet(partition)


def _synthetic_burn_ins(
    table: pl.DataFrame,
) -> dict[tuple[str, int | None, int | None], set[int | None]]:
    """The values of ``burn_in_occurrences`` on the synthetic rows of each
    (entity type, entity, peer)."""
    rows = (
        _side(table, "synthetic")
        .group_by("entity_type", "entity_id", "peer_entity_id")
        .agg(pl.col("burn_in_occurrences").unique())
    )
    return {
        (entity_type, entity, peer): set(values)
        for entity_type, entity, peer, values in rows.iter_rows()
    }


def _synthetic_entity_burn_ins(table: pl.DataFrame) -> list[int]:
    """The burn-in of each plant, bus and the SIN the synthetic set holds."""
    return (
        _side(table, "synthetic")
        .filter(pl.col("peer_entity_id").is_null())
        .select("entity_type", "entity_id", "burn_in_occurrences")
        .unique()
        .get_column("burn_in_occurrences")
        .to_list()
    )


def _historical_dry_spells(
    table: pl.DataFrame, entity_type: str, entity: int | None
) -> pl.DataFrame:
    return table.filter(
        (pl.col("side") == "historical")
        & pl.col("indicator").str.starts_with("dry_spell_")
        & (pl.col("entity_type") == entity_type)
        & pl.col("entity_id").eq_missing(entity)
    ).select("indicator", "value", "sample_size", "null_reason")


def _cover_in_part(case_dir: Path, hydro_id: int, *months: tuple[int, int]) -> None:
    history = case_dir / "scenarios" / "inflow_history.parquet"
    frame = pl.read_parquet(history)
    for year, month in months:
        frame = frame.with_columns(
            pl.when(
                (pl.col("hydro_id") == hydro_id)
                & (pl.col("start_date") == date(year, month, 1))
            )
            .then(date(year, month, 15))
            .otherwise(pl.col("end_date"))
            .alias("end_date")
        )
    frame.write_parquet(history)


def test_every_side_has_a_mean_per_plant_and_the_header_records_the_conditional_mean_burn_in(
    tmp_path: Path,
) -> None:
    quality, found = _load(_case(tmp_path))

    validate_indicator_table(quality.table)
    for side in ("historical", "synthetic", "model"):
        means = _hydro_means(quality.table, side)
        assert means.height == len(HYDROS) * CYCLE
        assert means["value"].null_count() == 0
    header = quality.header
    burn_in = header["burn_in_conditional_mean_occurrences"]
    assert header["burn_in_rule"] == "conditional_mean"
    assert header["burn_in_scope"] == "entity"
    assert header["burn_in_occurrences"] is None
    assert isinstance(burn_in, int)
    assert burn_in % CYCLE == 0 and 0 < burn_in < STAGES
    assert isinstance(header["burn_in_amplitude_occurrences"], int)
    assert header["max_lag"] == CYCLE
    assert header["novomodelo_version"] == "0.21.0"
    assert header["cycle_type"] == "monthly"
    assert header["weighting"] == "uniform"
    assert header["dry_spell_window_occurrences"] is None
    assert header["dry_spell_window_step_occurrences"] == CYCLE
    synthetic = _hydro_means(quality.table, "synthetic")
    assert set(synthetic["burn_in_occurrences"]) == {burn_in}
    assert set(synthetic["sample_size"]) == {SCENARIOS * (STAGES - burn_in) // CYCLE}
    assert _warnings(found) == []


def test_the_header_keeps_a_json_value_for_every_key(tmp_path: Path) -> None:
    quality, _ = _load(_case(tmp_path))

    assert json.loads(json.dumps(quality.header)) == quality.header
    assert quality.header["schema_version"] == 1
    assert quality.header["skewness_estimator"] == "g1"
    assert quality.header["moment_divisor"] == "N"
    assert quality.header["dry_spell_threshold"] == "historical_season_mean"
    assert quality.header["dry_spell_threshold_factor"] == 1.0
    assert quality.header["history_years"] == 30
    assert quality.header["history_window"] == [1991, 2020]
    assert quality.header["bridge_version"]


def test_inflow_quality_is_computed_once_per_dashboard_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Path] = []
    load = data_module.load_inflow_quality

    def counting(case_dir: Path, *loaded: Any) -> InflowQualityData:
        calls.append(case_dir)
        return load(case_dir, *loaded)

    monkeypatch.setattr(data_module, "load_inflow_quality", counting)
    case_dir = _case(tmp_path)

    DashboardData.load(case_dir)

    assert calls == [case_dir]


def test_a_case_without_a_stochastic_export_has_no_model_side_and_two_cycles_of_burn_in(
    tmp_path: Path,
) -> None:
    quality, found = _load(_case(tmp_path, fitted_stages=None))

    assert _reasons(_side(quality.table, "model")) == ["no_stochastic_export"]
    assert _hydro_means(quality.table, "synthetic")["value"].null_count() == 0
    assert quality.header["burn_in_rule"] == "default_two_cycles"
    assert quality.header["burn_in_occurrences"] == 2 * CYCLE
    assert _warnings(found) == []


def test_a_case_without_an_inflow_history_has_no_historical_side_and_no_finding(
    tmp_path: Path,
) -> None:
    quality, found = _load(_case(tmp_path, history=()))

    assert _reasons(_side(quality.table, "historical")) == ["no_history"]
    assert quality.partial_months == {}
    assert quality.header["history_years"] is None
    assert quality.header["history_window"] is None
    assert _warnings(found) == []
    assert not [d for d in found if "inflow_history" in d.summary]


def test_a_case_without_seeded_lags_takes_the_amplitude_burn_in_rule(
    tmp_path: Path,
) -> None:
    quality, found = _load(_case(tmp_path, seeded_lags=False))

    assert quality.header["burn_in_rule"] == "amplitude"
    assert quality.header["burn_in_scope"] == "entity"
    assert quality.header["burn_in_conditional_mean_occurrences"] is None
    assert quality.header["burn_in_occurrences"] is None
    plants = _hydro_means(quality.table, "synthetic")
    assert (
        plants["burn_in_occurrences"].max()
        == quality.header["burn_in_amplitude_occurrences"]
    )
    assert _warnings(found) == []


def test_an_external_scenario_scheme_computes_every_side_with_no_burn_in(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path)
    _set_scheme(case_dir, "external")

    quality, _ = _load(case_dir)

    header = quality.header
    assert header["comparison_valid"] is False
    assert header["scenario_scheme"] == "external"
    assert header["burn_in_occurrences"] == 0
    assert header["burn_in_rule"] == "none"
    assert header["burn_in_amplitude_tolerance"] is None
    synthetic = _hydro_means(quality.table, "synthetic")
    assert synthetic["value"].null_count() == 0
    assert set(synthetic["sample_size"]) == {SCENARIOS * STAGES // CYCLE}


def test_each_plant_is_compared_from_its_own_burn_in(tmp_path: Path) -> None:
    quality, found = _load(_case(tmp_path, seeded_lags_z0={1: 5000.0, 2: 0.0, 3: 0.0}))

    hydro_means = _hydro_means(quality.table, "synthetic").filter(
        pl.col("season_id") == 0
    )
    assert {
        plant: (burn_in, size)
        for plant, burn_in, size in hydro_means.select(
            "entity_id", "burn_in_occurrences", "sample_size"
        ).iter_rows()
    } == {1: (24, SCENARIOS), 2: (12, 2 * SCENARIOS), 3: (12, 2 * SCENARIOS)}
    burn_ins = _synthetic_burn_ins(quality.table)
    assert burn_ins["hydro", 1, None] == {24}
    assert burn_ins["hydro", 2, None] == {12}
    assert burn_ins["hydro", 3, None] == {12}
    assert burn_ins["hydro", 1, 2] == {24}
    assert burn_ins["hydro", 1, 3] == {24}
    assert burn_ins["hydro", 2, 3] == {12}
    assert _warnings(found) == []


def test_the_sin_is_compared_from_its_own_burn_in(tmp_path: Path) -> None:
    quality, _ = _load(_case(tmp_path, seeded_lags_z0={1: 5000.0, 2: 0.0, 3: 0.0}))

    [(burn_in, size)] = (
        _side(quality.table, "synthetic")
        .filter(
            (pl.col("entity_type") == "system")
            & (pl.col("indicator") == "mean")
            & (pl.col("season_id") == 0)
        )
        .select("burn_in_occurrences", "sample_size")
        .iter_rows()
    )
    assert burn_in % CYCLE == 0 and CYCLE <= burn_in <= 2 * CYCLE
    assert size == SCENARIOS * (STAGES - burn_in) // CYCLE


def test_the_lag_depth_follows_the_smallest_entity_burn_in(tmp_path: Path) -> None:
    quality, _ = _load(_case(tmp_path, seeded_lags_z0=dict.fromkeys(HYDROS, 5000.0)))

    assert quality.header["max_lag"] == STAGES - 2 * CYCLE - 1


def test_the_lag_depth_follows_the_entity_that_starts_first(tmp_path: Path) -> None:
    quality, _ = _load(_case(tmp_path, seeded_lags_z0={1: 5000.0, 2: 0.0, 3: 0.0}))

    burn_ins = _synthetic_burn_ins(quality.table)
    assert burn_ins["hydro", 1, None] == {2 * CYCLE}
    assert burn_ins["hydro", 2, None] == {CYCLE}
    assert quality.header["max_lag"] == CYCLE


global_burn_in = pytest.mark.parametrize(
    ("scheme", "case_options", "burn_in"),
    [("external", {}, 0), (None, {"fitted_stages": None}, 2 * CYCLE)],
    ids=["external scheme", "no stochastic export"],
)


@global_burn_in
def test_a_global_burn_in_marks_every_synthetic_row(
    tmp_path: Path, scheme: str | None, case_options: dict[str, Any], burn_in: int
) -> None:
    case_dir = _case(tmp_path, **case_options)
    if scheme is not None:
        _set_scheme(case_dir, scheme)

    quality, _ = _load(case_dir)

    column = quality.table.group_by("side").agg(pl.col("burn_in_occurrences").unique())
    assert {side: set(values) for side, values in column.iter_rows()} == {
        "historical": {None},
        "synthetic": {burn_in},
        "model": {None},
    }


@global_burn_in
def test_a_global_burn_in_keeps_the_header_keys(
    tmp_path: Path, scheme: str | None, case_options: dict[str, Any], burn_in: int
) -> None:
    case_dir = _case(tmp_path, **case_options)
    if scheme is not None:
        _set_scheme(case_dir, scheme)

    header = _load(case_dir)[0].header

    assert header["burn_in_scope"] == "global"
    assert header["horizon_occurrences"] == STAGES
    assert header["burn_in_occurrences"] == burn_in
    assert header["dry_spell_window_occurrences"] == STAGES - burn_in
    assert header["dry_spell_window_step_occurrences"] == CYCLE
    for key in ENTITY_BURN_IN_KEYS:
        assert header[key] is None, key


def test_the_header_summarises_the_entity_burn_in(tmp_path: Path) -> None:
    quality, found = _load(_case(tmp_path, seeded_lags_z0={1: 5000.0, 2: 0.0, 3: 0.0}))

    entities = _synthetic_entity_burn_ins(quality.table)
    header = quality.header
    assert header["burn_in_scope"] == "entity"
    assert header["horizon_occurrences"] == STAGES
    assert header["burn_in_entity_min_occurrences"] == CYCLE == min(entities)
    assert header["burn_in_entity_max_occurrences"] == max(entities)
    assert header["burn_in_entity_median_occurrences"] == statistics.median(entities)
    assert isinstance(header["burn_in_entity_median_occurrences"], float)
    assert header["burn_in_entities_without_window"] == 0
    assert header["burn_in_conditional_mean_occurrences"] == 2 * CYCLE
    assert header["burn_in_occurrences"] is None
    assert header["dry_spell_window_occurrences"] is None
    assert header["dry_spell_window_step_occurrences"] == CYCLE
    assert _warnings(found) == []


def test_the_header_counts_the_entities_without_a_window(tmp_path: Path) -> None:
    quality, _ = _load(_case(tmp_path, seeded_lags_z0={1: 1e9, 2: 0.0, 3: 0.0}))

    blank = (
        _side(quality.table, "synthetic")
        .filter(
            pl.col("peer_entity_id").is_null()
            & (pl.col("null_reason") == "burn_in_exceeds_horizon")
        )
        .select("entity_type", "entity_id")
        .unique()
    )
    assert blank.height > 0
    assert quality.header["burn_in_entities_without_window"] == blank.height


def test_a_plant_the_simulation_lacks_has_no_burn_in_on_any_synthetic_row(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path)
    _drop_from_simulation(case_dir, 3)

    quality, _ = _load(case_dir)

    burn_ins = _synthetic_burn_ins(quality.table)
    assert burn_ins["hydro", 3, None] == {None}
    assert burn_ins["hydro", 1, 3] == {None}
    assert burn_ins["hydro", 2, 3] == {None}
    assert burn_ins["hydro", 1, 2] == {CYCLE}
    assert burn_ins["hydro", 1, None] == {CYCLE}
    assert burn_ins["system", None, None] == {CYCLE}


def test_a_plant_cuts_its_historical_dry_spells_by_its_own_burn_in(
    tmp_path: Path,
) -> None:
    cases = {
        name: _load(_case(tmp_path / name, seeded_lags_z0=seeds))[0].table
        for name, seeds in {
            "mixed": {1: 5000.0, 2: 0.0, 3: 0.0},
            "late": dict.fromkeys(HYDROS, 5000.0),
            "early": SEEDED_LAGS_Z0,
        }.items()
    }

    for entity_type, entity, same_as in (
        ("hydro", 1, "late"),
        ("hydro", 2, "early"),
        ("hydro", 3, "early"),
        ("bus", 1, "early"),
        ("system", None, "early"),
    ):
        assert _historical_dry_spells(cases["mixed"], entity_type, entity).equals(
            _historical_dry_spells(cases[same_as], entity_type, entity)
        ), f"{entity_type} {entity}"
    assert not _historical_dry_spells(cases["late"], "hydro", 2).equals(
        _historical_dry_spells(cases["early"], "hydro", 2)
    )


def test_a_plant_with_less_than_one_cycle_is_blank_only_on_its_rows(
    tmp_path: Path,
) -> None:
    quality, _ = _load(_case(tmp_path, seeded_lags_z0={1: 1e9, 2: 0.0, 3: 0.0}))

    plant = _side(quality.table, "synthetic").filter(
        (pl.col("entity_type") == "hydro") & (pl.col("entity_id") == 1)
    )
    assert plant.height > 0
    assert plant["value"].null_count() == plant.height
    assert plant["sample_size"].null_count() == plant.height
    assert set(plant["null_reason"]) == {"burn_in_exceeds_horizon"}
    assert set(plant["burn_in_occurrences"]) == {STAGES}
    other = _hydro_means(quality.table, "synthetic").filter(
        (pl.col("entity_id") == 2) & (pl.col("season_id") == 0)
    )
    assert other["value"].null_count() == 0
    assert other["sample_size"].to_list() == [2 * SCENARIOS]
    own_rows = _side(quality.table, "synthetic").filter(
        (pl.col("entity_type") == "hydro")
        & (pl.col("entity_id") == 2)
        & pl.col("peer_entity_id").is_null()
    )
    assert "burn_in_exceeds_horizon" not in set(own_rows["null_reason"])
    for side in ("historical", "model"):
        assert _hydro_means(quality.table, side)["value"].null_count() == 0


def test_a_pair_with_a_blank_plant_is_blank(tmp_path: Path) -> None:
    quality, _ = _load(_case(tmp_path, seeded_lags_z0={1: 1e9, 2: 0.0, 3: 0.0}))

    pairs = _side(quality.table, "synthetic").filter(
        pl.col("indicator") == "spatial_correlation"
    )
    cells = {
        (entity, peer): (values, reasons, burn_ins)
        for entity, peer, values, reasons, burn_ins in pairs.group_by(
            "entity_id", "peer_entity_id"
        )
        .agg(
            pl.col("value"),
            pl.col("null_reason").unique(),
            pl.col("burn_in_occurrences").unique(),
        )
        .iter_rows()
    }
    for pair in ((1, 2), (1, 3)):
        values, reasons, burn_ins = cells[pair]
        assert all(value is None for value in values), pair
        assert reasons == ["burn_in_exceeds_horizon"], pair
        assert burn_ins == [STAGES], pair
    values, reasons, burn_ins = cells[2, 3]
    assert all(value is not None for value in values)
    assert reasons == [None]
    assert burn_ins == [CYCLE]


def test_every_entity_blank_keeps_the_other_sides(tmp_path: Path) -> None:
    blank, _ = _load(
        _case(tmp_path / "blank", seeded_lags_z0=dict.fromkeys(HYDROS, 1e9))
    )
    default, _ = _load(_case(tmp_path / "default"))

    synthetic = _side(blank.table, "synthetic")
    assert synthetic.height > 0
    assert synthetic["value"].null_count() == synthetic.height
    assert synthetic["sample_size"].null_count() == synthetic.height
    assert set(synthetic["null_reason"]) == {"burn_in_exceeds_horizon"}
    assert synthetic["burn_in_occurrences"].null_count() == 0
    other_than_dry_spells = {
        "historical": ~pl.col("indicator").str.starts_with("dry_spell_"),
        "model": pl.lit(True),
    }
    for side, kept in other_than_dry_spells.items():
        assert (
            _side(blank.table, side)
            .filter(kept)
            .drop("burn_in_occurrences")
            .equals(_side(default.table, side).filter(kept).drop("burn_in_occurrences"))
        ), side


def test_a_case_without_config_json_leaves_the_declared_settings_null(
    tmp_path: Path,
) -> None:
    quality, found = _load(_case(tmp_path))

    for key in ("scenario_scheme", "scenario_selection", "residual_distribution"):
        assert quality.header[key] is None
    assert quality.header["comparison_valid"] is True
    assert _warnings(found) == []


@pytest.mark.parametrize("unreadable", ["not json", "directory"])
def test_an_unreadable_config_json_warns_once_and_leaves_the_declared_settings_null(
    tmp_path: Path, unreadable: str
) -> None:
    case_dir = _case(tmp_path)
    if unreadable == "directory":
        (case_dir / "config.json").mkdir()
    else:
        (case_dir / "config.json").write_text("{not json", encoding="utf-8")

    quality, found = _load(case_dir)

    [warning] = _warnings(found)
    assert warning.code == "report-file-unreadable"
    assert warning.title == "config.json could not be read"
    for key in ("scenario_scheme", "scenario_selection", "residual_distribution"):
        assert quality.header[key] is None
    assert quality.header["comparison_valid"] is True
    assert _hydro_means(quality.table, "synthetic")["value"].null_count() == 0


def test_a_config_json_value_outside_the_vocabularies_warns_once_and_takes_the_defaults(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path)
    _write_config(
        case_dir, {"simulation": {"scenario_source": {"inflow": {"scheme": "warp"}}}}
    )

    quality, found = _load(case_dir)

    [warning] = _warnings(found)
    assert warning.code == "report-file-unreadable"
    assert warning.title.startswith("config.json")
    assert quality.header["scenario_scheme"] is None
    assert quality.header["comparison_valid"] is True
    assert _hydro_means(quality.table, "synthetic")["value"].null_count() == 0


def test_the_configured_history_window_limits_the_history_and_is_recorded(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path)
    _write_config(
        case_dir, {"estimation": {"history_years": {"from": 1995, "to": 2010}}}
    )

    quality, _ = _load(case_dir)

    assert quality.header["history_window"] == [1995, 2010]
    assert quality.header["history_years"] == 16
    assert _history_cell(quality.table, 1, MARCH)[1] == 16


def test_a_month_covered_in_part_is_dropped_from_one_plant_and_counted(
    tmp_path: Path,
) -> None:
    quality, found = _load(_case(tmp_path, partial_months={2: (2001, 3)}))

    assert quality.partial_months == {2: 1}
    assert _history_cell(quality.table, 1, MARCH)[1] == 30
    assert _history_cell(quality.table, 3, MARCH)[1] == 30
    value, sample_size = _history_cell(quality.table, 2, MARCH)
    assert value is not None and sample_size == 29
    assert _warnings(found) == []


@pytest.mark.parametrize(
    "contents",
    [
        pytest.param("{not json", id="not-json"),
        pytest.param(
            json.dumps(
                {
                    "profiles": {
                        "a": {"correlation_groups": []},
                        "b": {"correlation_groups": []},
                    }
                }
            ),
            id="several-profiles-none-default",
        ),
        pytest.param(
            json.dumps(
                {
                    "profiles": {"default": {"correlation_groups": []}},
                    "schedule": [{"stage_id": 0}],
                }
            ),
            id="schedule-entry-without-a-profile-name",
        ),
        pytest.param(json.dumps({"profiles": {}}), id="no-profile"),
    ],
)
def test_a_malformed_correlation_file_nulls_the_model_side_after_one_warning(
    tmp_path: Path, contents: str
) -> None:
    case_dir = _case(tmp_path)
    (case_dir / "output" / "stochastic" / "correlation.json").write_text(
        contents, encoding="utf-8"
    )

    quality, found = _load(case_dir)

    [warning] = _warnings(found)
    assert warning.code == "report-file-unreadable"
    assert "output/stochastic/correlation.json" in warning.summary
    assert _reasons(_side(quality.table, "model")) == ["input_unreadable"]
    assert _hydro_means(quality.table, "synthetic")["value"].null_count() == 0


def test_consecutive_stages_of_one_season_make_one_occurrence_in_the_header_and_the_sample(
    tmp_path: Path,
) -> None:
    case_dir = _case(
        tmp_path, stages=2 * STAGES, fitted_stages=2 * STAGES, stages_per_season=2
    )
    output = case_dir / "output"
    seasons = read_novomodelo_stage_seasons(output)
    assert seasons is not None
    cube = read_synthetic_inflow_scenarios(
        output, seasons, read_novomodelo_scenario_weights(output)
    )

    quality, found = _load(case_dir)

    assert cube is not None and cube.values.shape[1] == STAGES
    assert quality.header["horizon_occurrences"] == cube.values.shape[1]
    synthetic = _hydro_means(quality.table, "synthetic")
    [burn_in] = set(synthetic["burn_in_occurrences"])
    assert isinstance(burn_in, int) and 0 < burn_in < STAGES
    assert set(synthetic["sample_size"]) == {SCENARIOS * (STAGES - burn_in) // CYCLE}
    assert _warnings(found) == []


def test_a_burn_in_beyond_the_horizon_leaves_the_synthetic_side_out(
    tmp_path: Path,
) -> None:
    quality, found = _load(_case(tmp_path, stages=6, fitted_stages=None))

    assert quality.header["burn_in_occurrences"] == 2 * CYCLE
    assert _reasons(_side(quality.table, "synthetic")) == ["burn_in_exceeds_horizon"]
    assert _hydro_means(quality.table, "historical")["value"].null_count() == 0
    assert quality.header["max_lag"] == CYCLE
    history_autocorrelation = _hydro_autocorrelation(quality.table, "historical")
    assert history_autocorrelation.height == len(HYDROS) * CYCLE * CYCLE
    assert history_autocorrelation["value"].null_count() == 0
    assert quality.header["dry_spell_window_occurrences"] is None
    assert _warnings(found) == []
    assert _finding(found, BURN_IN_FINDING).title == (
        "Simulated inflows not compared: burn-in covers the horizon"
    )


def test_a_burn_in_beyond_the_horizon_keeps_the_autocorrelation_of_the_model_side(
    tmp_path: Path,
) -> None:
    quality, found = _load(_case(tmp_path, stages=6, fitted_stages=6))

    assert _hydro_autocorrelation(quality.table, "model").height > 0
    _finding(found, BURN_IN_FINDING)


def test_a_burn_in_within_the_horizon_has_no_burn_in_finding(tmp_path: Path) -> None:
    _, found = _load(_case(tmp_path))

    assert _findings(found, BURN_IN_FINDING) == []


def test_the_blank_entities_are_listed_with_their_burn_in(tmp_path: Path) -> None:
    quality, _ = _load(_case(tmp_path, seeded_lags_z0={1: 1e9, 2: 0.0, 3: 0.0}))

    finding = _finding(list(quality.findings), BURN_IN_FINDING)
    rows = _rows(finding)
    assert rows == [
        ["SIN", "", "", STAGES],
        ["Bus", 1, "SUDESTE", STAGES],
        ["Plant", 1, "FURNAS", STAGES],
    ]
    assert finding.title == (
        "Simulated inflows left blank: burn-in leaves less than one cycle "
        f"({len(rows)})"
    )
    assert f"{STAGES} season occurrences" in finding.summary
    assert json.dumps(rows)


def test_a_plant_left_with_part_of_a_cycle_is_listed_with_its_own_burn_in(
    tmp_path: Path,
) -> None:
    quality, _ = _load(
        _case(
            tmp_path,
            stages=30,
            fitted_stages=30,
            seeded_lags_z0={1: 5000.0, 2: 0.0, 3: 0.0},
        )
    )

    finding = _finding(list(quality.findings), BURN_IN_FINDING)
    assert _rows(finding) == [["Plant", 1, "FURNAS", 2 * CYCLE]]
    assert finding.title.endswith("(1)")
    assert "30 season occurrences" in finding.summary


def test_every_entity_blank_is_listed_in_the_same_diagnostic(tmp_path: Path) -> None:
    quality, _ = _load(_case(tmp_path, seeded_lags_z0=dict.fromkeys(HYDROS, 1e9)))

    finding = _finding(list(quality.findings), BURN_IN_FINDING)
    assert [row[:3] for row in _rows(finding)] == [
        ["SIN", "", ""],
        ["Bus", 1, "SUDESTE"],
        ["Plant", 1, "FURNAS"],
        ["Plant", 2, "ITAIPU"],
        ["Plant", 3, "TUCURUI"],
    ]
    assert finding.title.endswith("(5)")


def test_the_blank_entities_are_listed_by_level_then_id_with_the_id_as_missing_name() -> (
    None
):
    by_level = {
        "bus": {2: STAGES, 1: STAGES},
        "hydro": {7: STAGES, 1: CYCLE},
        "system": {0: STAGES},
    }
    context = IndicatorContext(
        hydro_names={1: "FURNAS"},
        bus_names={1: "SUDESTE"},
        season_labels={},
        hydro_bus={},
        aggregate_ids=frozenset(),
        max_lag=0,
        dry_spell_settings=DrySpellSettings(),
        dry_spell_window=None,
        dry_spell_start_season=0,
    )

    assert _blank_entity_rows(_EntityStarts(by_level, by_level), STAGES, context) == [
        ["SIN", "", "", STAGES],
        ["Bus", 1, "SUDESTE", STAGES],
        ["Bus", 2, "2", STAGES],
        ["Plant", 7, "7", STAGES],
    ]


def test_a_model_without_a_stationary_plant_does_not_hand_the_synthetic_side_a_burn_in_of_zero(
    tmp_path: Path,
) -> None:
    quality, found = _load(_case(tmp_path, psi=1.5))

    assert quality.header["burn_in_rule"] == "default_two_cycles"
    assert quality.header["burn_in_occurrences"] == 2 * CYCLE
    synthetic = _hydro_means(quality.table, "synthetic")
    assert set(synthetic["sample_size"]) == {SCENARIOS * (STAGES - 2 * CYCLE) // CYCLE}
    model_moments = quality.table.filter(
        (pl.col("side") == "model")
        & (pl.col("entity_type") == "hydro")
        & pl.col("indicator").is_in(["mean", "std"])
    )
    assert _reasons(model_moments) == ["model_not_stationary"]
    assert _warnings(found) == []


def test_a_model_with_a_season_no_stage_falls_in_has_the_default_burn_in_and_unclosed_moments(
    tmp_path: Path,
) -> None:
    quality, found = _load(_case(tmp_path, stages=6, fitted_stages=6))

    assert quality.header["burn_in_rule"] == "default_two_cycles"
    assert quality.header["burn_in_occurrences"] == 2 * CYCLE
    assert _reasons(_side(quality.table, "synthetic")) == ["burn_in_exceeds_horizon"]
    model_std = quality.table.filter(
        (pl.col("side") == "model")
        & (pl.col("indicator") == "std")
        & (pl.col("entity_type") == "hydro")
    )
    assert _reasons(model_std) == ["no_closed_form"]
    assert _warnings(found) == []


def test_the_system_mean_sums_only_the_plants_every_compared_side_holds(
    tmp_path: Path,
) -> None:
    quality, _ = _load(_case(tmp_path, history=(1, 2)))

    for side in ("synthetic", "model"):
        expected: dict[int, float] = {}
        for plant in (1, 2):
            for season, value in (
                _hydro_means(quality.table, side)
                .filter(pl.col("entity_id") == plant)
                .select("season_id", "value")
                .iter_rows()
            ):
                expected[season] = expected.get(season, 0.0) + value
        assert _system_mean(quality.table, side) == pytest.approx(expected)


def test_without_a_simulation_or_history_the_model_sums_all_its_plants(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path, history=())
    drop_partition(case_dir / "output", "simulation")

    quality, found = _load_directly(case_dir)

    assert _reasons(_side(quality.table, "synthetic")) == ["insufficient_sample"]
    expected = {
        season: sum(
            _hydro_means(quality.table, "model")
            .filter(pl.col("season_id") == season)["value"]
            .to_list()
        )
        for season in range(CYCLE)
    }
    assert _system_mean(quality.table, "model") == pytest.approx(expected)
    assert _warnings(found) == []


def test_a_stages_file_without_seasons_gives_a_table_of_no_rows(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path)
    stages = json.loads((case_dir / "stages.json").read_text(encoding="utf-8"))
    stages.pop("season_definitions")
    for stage in stages["stages"]:
        stage.pop("season_id")
    (case_dir / "stages.json").write_text(json.dumps(stages), encoding="utf-8")

    quality, found = _load(case_dir)

    assert quality.table.schema == INFLOW_INDICATORS_SCHEMA
    assert quality.table.height == 0
    validate_indicator_table(quality.table)
    assert quality.header["cycle_type"] is None
    assert quality.header["max_lag"] is None
    for key in (
        "horizon_occurrences",
        "burn_in_scope",
        "burn_in_occurrences",
        "dry_spell_window_occurrences",
        "dry_spell_window_step_occurrences",
        *ENTITY_BURN_IN_KEYS,
    ):
        assert quality.header[key] is None, key
    assert quality.partial_months == {}
    assert _warnings(found) == []


def test_a_cycle_that_is_not_monthly_has_no_historical_side_and_no_finding(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path)
    stages = json.loads((case_dir / "stages.json").read_text(encoding="utf-8"))
    stages["season_definitions"]["cycle_type"] = "custom"
    (case_dir / "stages.json").write_text(json.dumps(stages), encoding="utf-8")

    quality, found = _load(case_dir)

    assert _reasons(_side(quality.table, "historical")) == ["unsupported_cycle"]
    assert quality.header["cycle_type"] == "custom"
    assert _hydro_means(quality.table, "synthetic")["value"].null_count() == 0
    assert _warnings(found) == []


def test_a_malformed_simulation_nulls_the_synthetic_side_after_one_warning(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path)
    write_corrupt_sim_parquet(case_dir / "output", "hydros")

    quality, found = _load_directly(case_dir)

    [warning] = _warnings(found)
    assert warning.code == "report-file-unreadable"
    assert "output/simulation/hydros" in warning.summary
    assert _reasons(_side(quality.table, "synthetic")) == ["input_unreadable"]
    assert _hydro_means(quality.table, "historical")["value"].null_count() == 0


def test_a_malformed_inflow_history_nulls_the_historical_side_after_one_warning(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path)
    write_corrupt_parquet(case_dir / "scenarios" / "inflow_history.parquet")

    quality, found = _load_directly(case_dir)

    [warning] = _warnings(found)
    assert "scenarios/inflow_history.parquet" in warning.summary
    assert _reasons(_side(quality.table, "historical")) == ["input_unreadable"]
    assert quality.partial_months == {}
    assert _hydro_means(quality.table, "synthetic")["value"].null_count() == 0


def test_malformed_seeded_lags_warn_once_and_fall_back_to_the_amplitude_rule(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path)
    write_corrupt_sim_parquet(case_dir / "output", "inflow_lags")

    quality, found = _load(case_dir)

    [warning] = _warnings(found)
    assert "output/simulation/inflow_lags" in warning.summary
    assert "amplitude rule" in warning.summary
    assert quality.header["burn_in_rule"] == "amplitude"
    for side in ("historical", "synthetic", "model"):
        assert _hydro_means(quality.table, side)["value"].null_count() == 0


def test_a_malformed_scenario_summary_nulls_the_synthetic_side_after_one_warning(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path)
    write_corrupt_parquet(
        case_dir / "output" / "simulation" / "scenario_summary.parquet"
    )

    quality, found = _load_directly(case_dir)

    [warning] = _warnings(found)
    assert "output/simulation/scenario_summary.parquet" in warning.summary
    assert _reasons(_side(quality.table, "synthetic")) == ["input_unreadable"]
    assert quality.header["weighting"] is None


def test_scenario_probabilities_set_the_weighting_to_probability(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path)
    pq.write_table(
        pa.table(
            {
                "scenario_id": pa.array(range(SCENARIOS), type=pa.int32()),
                "probability": pa.array([1 / SCENARIOS] * SCENARIOS, type=pa.float64()),
            }
        ),
        case_dir / "output" / "simulation" / "scenario_summary.parquet",
    )

    quality, _ = _load(case_dir)

    assert quality.header["weighting"] == "probability"


@pytest.mark.parametrize("scheme", ["historical", "external"])
def test_a_scheme_that_replays_the_history_or_takes_outside_scenarios_reports_the_comparison_as_invalid(
    tmp_path: Path, scheme: str
) -> None:
    case_dir = _case(tmp_path)
    _set_scheme(case_dir, scheme)

    _, found = _load(case_dir)

    finding = _finding(found, "inflow-scenario-comparison-invalid")
    assert finding.table is None
    assert f"the {scheme} inflow scheme" in finding.summary
    assert "does not measure the model" in finding.summary


@pytest.mark.parametrize("scheme", ["out_of_sample", "in_sample"])
def test_a_scheme_drawn_from_the_fitted_model_reports_no_invalid_comparison(
    tmp_path: Path, scheme: str
) -> None:
    case_dir = _case(tmp_path)
    _set_scheme(case_dir, scheme)

    _, found = _load(case_dir)

    assert _findings(found, "inflow-scenario-comparison-invalid") == []


def test_a_group_that_is_not_positive_semidefinite_lists_each_inflated_plant_once(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path)
    _write_correlation(case_dir, NOT_POSITIVE_SEMIDEFINITE)

    _, found = _load(case_dir)

    finding = _finding(found, "inflow-model-moments-unavailable")
    assert finding.title == "Fitted-model inflow statistics left blank (3)"
    assert _rows(finding) == [
        [1, "FURNAS", "noise variance above 1"],
        [2, "ITAIPU", "noise variance above 1"],
        [3, "TUCURUI", "noise variance above 1"],
    ]
    assert finding.table is not None
    assert finding.table.columns == ["Hydro ID", "Name", "Reason"]
    for blank in (
        "mean",
        "standard deviation",
        "autocorrelation",
        "negative share",
        "correlations",
    ):
        assert blank in finding.summary


def test_a_model_that_is_not_stationary_or_has_values_that_differ_within_a_season_is_listed(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path)
    stats = case_dir / "output" / "stochastic" / "inflow_seasonal_stats.parquet"
    pl.read_parquet(stats).with_columns(
        pl.when((pl.col("hydro_id") == 2) & (pl.col("stage_id") == CYCLE))
        .then(pl.col("mean_m3s") * 2)
        .otherwise(pl.col("mean_m3s"))
        .alias("mean_m3s")
    ).write_parquet(stats)
    coefficients = case_dir / "output" / "stochastic" / "inflow_ar_coefficients.parquet"
    pl.read_parquet(coefficients).with_columns(
        pl.when(pl.col("hydro_id") == 3)
        .then(1.5)
        .otherwise(pl.col("coefficient"))
        .alias("coefficient")
    ).write_parquet(coefficients)

    _, found = _load(case_dir)

    finding = _finding(found, "inflow-model-moments-unavailable")
    assert _rows(finding) == [
        [2, "ITAIPU", "values differ within a season"],
        [3, "TUCURUI", "model not stationary"],
    ]
    assert (
        "every statistic is blank, for the plant and for the buses and the SIN "
        "that include it" in finding.summary
    )


def test_a_healthy_model_reports_no_blank_statistics(tmp_path: Path) -> None:
    _, found = _load(_case(tmp_path))

    assert _findings(found, "inflow-model-moments-unavailable") == []


def test_a_plant_with_a_constant_inflow_on_both_sample_sides_is_listed_with_its_seasons_and_sides(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path)
    _hold_at_zero(case_dir, 3)

    _, found = _load(case_dir)

    finding = _finding(found, "inflow-zero-variance")
    assert finding.title == "Inflow statistics undefined for constant series (1)"
    assert finding.table is not None
    assert finding.table.columns == ["Hydro ID", "Name", "Season", "Side"]
    assert _rows(finding) == [
        [3, "TUCURUI", ", ".join(calendar.month_name[1:]), "Historical, Synthetic"]
    ]


def test_a_case_whose_series_all_vary_reports_no_constant_series(
    tmp_path: Path,
) -> None:
    _, found = _load(_case(tmp_path))

    assert _findings(found, "inflow-zero-variance") == []


def test_a_simulated_plant_missing_from_the_history_is_listed_and_left_out_of_the_aggregates(
    tmp_path: Path,
) -> None:
    quality, found = _load(_case(tmp_path, history=(1, 2)))

    finding = _finding(found, "inflow-history-plant-missing")
    assert finding.title == "Plants missing from the inflow history (1)"
    assert _rows(finding) == [[3, "TUCURUI"]]
    assert "bus and SIN series" in finding.summary
    assert quality.header["history_years"] == 30
    for side in ("synthetic", "model"):
        expected = {
            season: sum(
                _hydro_means(quality.table, side)
                .filter((pl.col("season_id") == season) & (pl.col("entity_id") != 3))[
                    "value"
                ]
                .to_list()
            )
            for season in range(CYCLE)
        }
        assert _system_mean(quality.table, side) == pytest.approx(expected)


@pytest.mark.parametrize("history", [(), HYDROS])
def test_a_case_with_no_history_or_every_plant_in_it_lists_no_missing_plant(
    tmp_path: Path, history: tuple[int, ...]
) -> None:
    _, found = _load(_case(tmp_path, history=history))

    assert _findings(found, "inflow-history-plant-missing") == []


def test_months_the_history_covers_in_part_are_counted_for_the_plant_that_misses_them(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path)
    _cover_in_part(case_dir, 2, (2001, 3), (2005, 7))

    quality, found = _load(case_dir)

    finding = _finding(found, "inflow-history-partial-months")
    assert finding.title == "Inflow history months left out (1)"
    assert _rows(finding) == [[2, "ITAIPU", 2]]
    assert finding.table is not None
    assert finding.table.columns == ["Hydro ID", "Name", "Months skipped"]
    assert finding.table.justify == ["right", "left", "right"]
    assert quality.partial_months == {2: 2}
    assert _warnings(found) == []


def test_a_history_covered_in_full_reports_no_months_left_out(tmp_path: Path) -> None:
    _, found = _load(_case(tmp_path))

    assert _findings(found, "inflow-history-partial-months") == []


def test_the_findings_of_a_compared_simulation_are_one_diagnostic_each_when_all_occur_together(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path, history=(1, 2))
    _set_scheme(case_dir, "historical")
    _write_correlation(case_dir, NOT_POSITIVE_SEMIDEFINITE)
    _hold_at_zero(case_dir, 1)
    _cover_in_part(case_dir, 2, (2001, 3))

    _, found = _load(case_dir)

    assert sorted(d.code for d in found if d.category == CATEGORY) == sorted(
        FINDING_CODES
    )


def test_the_findings_of_the_data_are_the_diagnostics_emitted_for_the_table(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path)
    _set_scheme(case_dir, "historical")

    quality, found = _load(case_dir)

    assert list(quality.findings) == [d for d in found if d.category == CATEGORY]
    assert "inflow-scenario-comparison-invalid" in [d.code for d in quality.findings]


def test_the_findings_of_the_data_keep_the_order_of_emission(tmp_path: Path) -> None:
    case_dir = _case(tmp_path, history=(1, 2))
    _set_scheme(case_dir, "historical")
    _write_correlation(case_dir, NOT_POSITIVE_SEMIDEFINITE)
    _hold_at_zero(case_dir, 1)
    _cover_in_part(case_dir, 2, (2001, 3))

    quality, found = _load(case_dir)

    assert [d.code for d in quality.findings] == list(FINDING_CODES)
    assert list(quality.findings) == [d for d in found if d.category == CATEGORY]


def test_a_stages_file_without_seasons_has_no_findings(tmp_path: Path) -> None:
    case_dir = _case(tmp_path)
    _set_scheme(case_dir, "historical")
    stages = json.loads((case_dir / "stages.json").read_text(encoding="utf-8"))
    stages.pop("season_definitions")
    for stage in stages["stages"]:
        stage.pop("season_id")
    (case_dir / "stages.json").write_text(json.dumps(stages), encoding="utf-8")

    quality, _ = _load(case_dir)

    assert quality.findings == ()


def _through_build_dashboard(
    case_dir: Path,
) -> tuple[pl.DataFrame, Mapping[str, object], list[dx.Diagnostic]]:
    with dx.collect() as found:
        artifacts = build_dashboard(case_dir, case_dir / "dashboard.html")
    path = artifacts.inflow_indicators
    header = json.loads(pq.read_schema(path).metadata[METADATA_KEY.encode()])
    return pl.read_parquet(path), header, found


def _through_load_inflow_quality(
    case_dir: Path,
) -> tuple[pl.DataFrame, Mapping[str, object], list[dx.Diagnostic]]:
    quality, found = _load_directly(case_dir)
    return quality.table, quality.header, found


_ThroughReader = Callable[
    [Path], tuple[pl.DataFrame, Mapping[str, object], list[dx.Diagnostic]]
]


@pytest.mark.parametrize(
    ("relative", "read", "side"),
    [
        ("output/stochastic/correlation.json", _through_build_dashboard, "model"),
        (
            "output/stochastic/inflow_seasonal_stats.parquet",
            _through_build_dashboard,
            "model",
        ),
        (
            "output/stochastic/inflow_ar_coefficients.parquet",
            _through_build_dashboard,
            "model",
        ),
        (
            "output/stochastic/inflow_annual_component.parquet",
            _through_build_dashboard,
            "model",
        ),
        (
            "scenarios/inflow_history.parquet",
            _through_load_inflow_quality,
            "historical",
        ),
        ("output/simulation/hydros", _through_load_inflow_quality, "synthetic"),
        ("output/simulation/inflow_lags", _through_load_inflow_quality, None),
    ],
)
def test_an_unreadable_optional_input_warns_once_and_costs_only_the_side_it_feeds(
    tmp_path: Path, relative: str, read: _ThroughReader, side: str | None
) -> None:
    case_dir = _case(tmp_path)
    _write_annual_component(case_dir)
    corrupt_file(case_dir, relative)

    table, header, found = read(case_dir)

    [warning] = [d for d in _warnings(found) if d.code == "report-file-unreadable"]
    assert relative in warning.title
    hydro_means = table.filter(
        (pl.col("indicator") == "mean") & (pl.col("entity_type") == "hydro")
    )
    for other in ("historical", "synthetic", "model"):
        reasons = hydro_means.filter(pl.col("side") == other)["null_reason"].unique()
        if other == side:
            assert reasons.to_list() == ["input_unreadable"]
        else:
            assert reasons.to_list() == [None]
    if side is None:
        assert header["burn_in_rule"] == "amplitude"
    assert not [d for d in found if d.category == CATEGORY]


def test_inputs_absent_by_design_raise_no_warning_and_no_finding(
    tmp_path: Path,
) -> None:
    case_dir = _case(tmp_path, history=(), seeded_lags=False)
    assert not (
        case_dir / "output" / "stochastic" / "inflow_annual_component.parquet"
    ).exists()

    quality, found = _load(case_dir)

    assert _warnings(found) == []
    assert [d for d in found if d.category == CATEGORY] == []
    assert _reasons(_side(quality.table, "historical")) == ["no_history"]
    assert quality.header["burn_in_rule"] == "amplitude"


def _changelog_entry_naming_the_indicators_file() -> list[str]:
    sections = re.split(r"^## ", CHANGELOG.read_text(encoding="utf-8"), flags=re.M)
    section = next(text for text in sections if INDICATORS_FILE in text)
    entries = re.findall(r"^- .*(?:\n  .*)*", section, flags=re.M)
    [entry] = [text for text in entries if INDICATORS_FILE in text]
    return entry.splitlines()


def test_the_changelog_has_one_short_entry_for_the_indicators_file_without_the_codes() -> (
    None
):
    entry = _changelog_entry_naming_the_indicators_file()

    assert len(entry) <= 4
    assert all(len(line) <= 80 for line in entry)
    text = " ".join(line.strip() for line in entry)
    assert len(text.removeprefix("- ").split(". ")[0]) < 200
    assert "Notes list the statistics left blank and why." in text
    for code in (*FINDING_CODES, BURN_IN_FINDING):
        assert code not in text
