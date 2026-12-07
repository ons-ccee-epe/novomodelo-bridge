"""End-to-end check of the derived hydro columns on a solved DECOMP mini deck.

``tests/decks/decomp_mini`` is converted and solved by novomodelo (two training
iterations and the simulation, a few seconds) and loaded as the dashboard loads
it. The oracle is the water balance novomodelo itself solved: at every stage and
scenario the change in an operating plant's storage equals what came in minus
what went out, so a derived column that misses a term (a travel-time arrival, a
pumped flow, a withdrawal) opens a gap the unit tests on hand-built rows cannot
see. The deck carries a travel time, pumping stations and a plant filling its
dead volume. It is converted under ``truncation_with_penalty``, where the total
inflow counts the non-negativity slack as the balance does.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import polars as pl
import pytest

from novomodelo_bridge.core.units import HM3_PER_M3S_HOUR
from novomodelo_bridge.dashboard.data import DashboardData
from novomodelo_bridge.decomp.pipeline import convert_decomp_case
from novomodelo_bridge.novomodelo.hydro_derived import prefilling_targets
from novomodelo_bridge.novomodelo.readers import (
    read_novomodelo_hydros,
    read_novomodelo_pumping_stations,
)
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


class _SolvedCase(NamedTuple):
    case: Path
    data: DashboardData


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
    return _SolvedCase(case, DashboardData.load(case))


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
    hydros = solved_case.data.simulation.hydros_lf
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
