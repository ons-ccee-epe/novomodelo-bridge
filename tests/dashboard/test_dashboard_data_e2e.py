"""End-to-end check of the derived hydro columns on a solved DECOMP mini deck.

``tests/decks/decomp_mini`` is converted and solved by novomodelo (two training
iterations and the simulation, a few seconds) and loaded as the dashboard loads
it. The oracle is the water balance novomodelo itself solved: at every stage and
scenario the change in an operating plant's storage equals what came in minus
what went out, so a derived column that misses a term (a travel-time arrival, a
pumped flow, a withdrawal) opens a gap the unit tests on hand-built rows cannot
see. The deck carries a travel time, pumping stations and a plant filling its
dead volume. It is converted under ``truncation_with_penalty``, where the total
inflow counts the non-negativity slack as the balance does. The same solved
case also verifies the probability weights of the indicator table and the empty
historical side of a case without inflow history.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import NamedTuple

import polars as pl
import pytest

from novomodelo_bridge.core.diagnostics import Diagnostic, Severity, collect
from novomodelo_bridge.core.units import HM3_PER_M3S_HOUR
from novomodelo_bridge.dashboard.data import DashboardData
from novomodelo_bridge.decomp.pipeline import convert_decomp_case
from novomodelo_bridge.novomodelo.hydro_derived import prefilling_targets
from novomodelo_bridge.novomodelo.readers import (
    read_novomodelo_hydros,
    read_novomodelo_pumping_stations,
)
from novomodelo_bridge.novomodelo.row_layout import with_stage_values
from tests.conftest import DECOMP_MINI_DECK, requires_novomodelo_python

_DERIVED_COLUMNS = {
    "total_inflow_m3s",
    "withdrawal_m3s",
    "pumped_out_m3s",
    "pumped_in_m3s",
}
_INFLOWS = ("total_inflow_m3s", "pumped_in_m3s")
_OUTFLOWS = (
    "outflow_m3s",
    "evaporation_m3s",
    "withdrawal_m3s",
    "diverted_outflow_m3s",
    "pumped_out_m3s",
)
_TOLERANCE_HM3 = 1e-6
_MEAN_RTOL = 1e-12


class _SolvedCase(NamedTuple):
    case: Path
    data: DashboardData
    diagnostics: list[Diagnostic]


@pytest.fixture(scope="module")
def solved_case(tmp_path_factory: pytest.TempPathFactory) -> _SolvedCase:
    import novomodelo.run  # tier-2: guarded import inside the body, never module scope

    case = tmp_path_factory.mktemp("decomp_mini_solved") / "case"
    convert_decomp_case(DECOMP_MINI_DECK, case, force=True)
    config_path = case / "config.json"
    config = json.loads(config_path.read_text())
    config["training"]["stopping_rules"] = [{"type": "iteration_limit", "limit": 2}]
    config.setdefault("modeling", {})["inflow_non_negativity"] = {
        "method": "truncation_with_penalty"
    }
    config_path.write_text(json.dumps(config))
    novomodelo.run.run(str(case), output_dir=str(case / "output"))
    with collect() as found:
        data = DashboardData.load(case)
    return _SolvedCase(case, data, found)


def _prefilling(solved: _SolvedCase) -> pl.DataFrame:
    return prefilling_targets(
        read_novomodelo_hydros(solved.case / "output"),
        solved.data.temporal.bh_df["stage_id"].unique().to_list(),
    )


@requires_novomodelo_python
def test_the_solved_decomp_mini_deck_has_every_shape_the_balance_covers(
    solved_case: _SolvedCase,
) -> None:
    plants = read_novomodelo_hydros(solved_case.case / "output")
    assert any(plant.get("travel_time_hours", 0) > 0 for plant in plants)
    assert read_novomodelo_pumping_stations(solved_case.case / "output")
    assert not _prefilling(solved_case).is_empty()
    columns = solved_case.data.simulation.hydros_lf.collect_schema().names()
    assert _DERIVED_COLUMNS <= set(columns)


@requires_novomodelo_python
def test_every_operating_plant_of_a_solved_decomp_mini_deck_closes_its_storage_balance(
    solved_case: _SolvedCase,
) -> None:
    hydros = with_stage_values(
        solved_case.data.simulation.hydros_lf,
        "hydro_id",
        [*_INFLOWS, *_OUTFLOWS, "storage_initial_hm3", "storage_final_hm3"],
    )
    schema = hydros.collect_schema()
    hours = solved_case.data.temporal.bh_df.lazy().select(
        pl.col("stage_id").cast(schema["stage_id"]),
        pl.col("block_id").cast(schema["block_id"]),
        pl.col("_bh").alias("hours"),
    )
    net_m3s = sum(pl.col(name).fill_null(0.0) for name in _INFLOWS) - sum(
        pl.col(name).fill_null(0.0) for name in _OUTFLOWS
    )
    prefilling = (
        _prefilling(solved_case)
        .lazy()
        .select(
            pl.col("stage_id").cast(schema["stage_id"]),
            pl.col("hydro_id").cast(schema["hydro_id"]),
        )
    )
    gaps = (
        hydros.join(hours, on=["stage_id", "block_id"])
        .sort("block_id")
        .group_by("scenario_id", "stage_id", "hydro_id", maintain_order=True)
        .agg(
            (net_m3s * pl.col("hours") * HM3_PER_M3S_HOUR).sum().alias("net_hm3"),
            pl.col("storage_initial_hm3").first(),
            pl.col("storage_final_hm3").last(),
        )
        .join(prefilling, on=["stage_id", "hydro_id"], how="anti")
        .with_columns(
            (
                pl.col("storage_final_hm3")
                - pl.col("storage_initial_hm3")
                - pl.col("net_hm3")
            )
            .abs()
            .alias("gap_hm3")
        )
        .collect()
    )

    assert gaps.height > 0
    worst = gaps.sort("gap_hm3", descending=True).row(0, named=True)
    assert worst["gap_hm3"] <= _TOLERANCE_HM3, (
        f"storage balance opens {worst['gap_hm3']:.3e} hm3 at scenario "
        f"{worst['scenario_id']}, stage {worst['stage_id']}, plant {worst['hydro_id']}"
    )


@requires_novomodelo_python
def test_the_synthetic_mean_inflow_of_each_plant_is_weighted_by_scenario_probability(
    solved_case: _SolvedCase,
) -> None:
    simulation = solved_case.case / "output" / "simulation"
    stages = json.loads((solved_case.case / "stages.json").read_text())["stages"]
    stage_hours = pl.DataFrame(
        {
            "stage_id": [stage["id"] for stage in stages],
            "season_id": [stage["season_id"] for stage in stages],
            "hours": [
                sum(block["hours"] for block in stage["blocks"]) for stage in stages
            ],
        },
        schema_overrides={"stage_id": pl.Int32, "season_id": pl.Int32},
    )
    probabilities = pl.read_parquet(simulation / "scenario_summary.parquet").select(
        "scenario_id", "probability"
    )
    # The stage row (null block_id) of novomodelo 0.24.0 holds the inflow that
    # every block row repeated before.
    reference = (
        pl.scan_parquet(simulation / "hydros", hive_partitioning=True)
        .filter(pl.col("block_id").is_null() | (pl.col("block_id") == 0))
        .group_by("scenario_id", "stage_id", "hydro_id")
        .agg(pl.col("incremental_inflow_m3s").drop_nulls().first())
        .collect()
        .join(stage_hours, on="stage_id")
        .group_by("scenario_id", "hydro_id", "season_id")
        .agg(
            (
                (pl.col("incremental_inflow_m3s") * pl.col("hours")).sum()
                / pl.col("hours").sum()
            ).alias("occurrence_m3s")
        )
        .join(probabilities, on="scenario_id")
        .group_by("hydro_id", "season_id")
        .agg(
            (
                (pl.col("occurrence_m3s") * pl.col("probability")).sum()
                / pl.col("probability").sum()
            ).alias("expected_m3s"),
            pl.col("occurrence_m3s").mean().alias("uniform_m3s"),
        )
    )
    quality = solved_case.data.inflow_quality
    rows = (
        quality.table.filter(
            (pl.col("side") == "synthetic")
            & (pl.col("entity_type") == "hydro")
            & (pl.col("indicator") == "mean")
            & pl.col("value").is_not_null()
        )
        .join(
            reference,
            left_on=["entity_id", "season_id"],
            right_on=["hydro_id", "season_id"],
            how="left",
        )
        .sort("season_id", "entity_id")
    )

    assert quality.header["weighting"] == "probability"
    assert {2, 3} <= set(rows["season_id"].to_list())
    for row in rows.iter_rows(named=True):
        where = (
            f"plant {row['entity_name']} (id {row['entity_id']}), "
            f"season {row['season_id']}"
        )
        assert row["expected_m3s"] is not None, f"{where}: no reference mean"
        assert math.isclose(row["value"], row["expected_m3s"], rel_tol=_MEAN_RTOL), (
            f"{where}: table {row['value']!r} m3/s, probability-weighted "
            f"reference {row['expected_m3s']!r} m3/s"
        )
    assert any(
        not math.isclose(row["uniform_m3s"], row["expected_m3s"], rel_tol=_MEAN_RTOL)
        for row in rows.iter_rows(named=True)
    ), "equal weights give the same means, so the weights are not exercised"


@requires_novomodelo_python
def test_a_decomp_case_without_inflow_history_leaves_the_historical_side_blank(
    solved_case: _SolvedCase,
) -> None:
    quality = solved_case.data.inflow_quality
    historical = quality.table.filter(pl.col("side") == "historical")
    filled = historical.filter(
        pl.col("value").is_not_null() | pl.col("null_reason").ne_missing("no_history")
    )
    inflow_findings = [
        f for f in solved_case.diagnostics if f.category == "Inflow scenario quality"
    ]
    findings = [(f.code, f.severity.value) for f in inflow_findings]
    cites_history = [
        f.code
        for f in inflow_findings
        if "inflow_history" in f.title or "inflow_history" in f.summary
    ]

    assert historical.height > 0
    assert filled.is_empty(), (
        f"historical rows with a value or reason: {filled.head(3)}"
    )
    assert quality.header["history_years"] is None
    assert not {Severity.WARNING, Severity.ERROR} & {
        f.severity for f in inflow_findings
    }, f"findings above INFO: {findings}"
    assert not cites_history
    assert quality.header["scenario_scheme"] == "external"
    assert quality.header["comparison_valid"] is False
    assert quality.header["burn_in_rule"] == "none"
    assert quality.header["burn_in_occurrences"] == 0
