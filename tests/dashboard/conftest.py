"""Case builders used only by tests/dashboard/."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, NamedTuple

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from novomodelo_bridge.dashboard import scenario_batches
from novomodelo_bridge.dashboard.data import DashboardData, ScenarioRange, scan_entity
from novomodelo_bridge.novomodelo.scenario_weights import ScenarioWeights
from tests.conftest import hydro_with_group

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path
    from types import ModuleType

#: The probability of each of the seven scenarios the tie fixtures have.
_SCENARIO_PROBABILITIES = [0.05, 0.1, 0.3, 0.15, 0.05, 0.15, 0.2]


def write_hydro_productivity(case_dir: Path, productivity: Mapping[int, float]) -> None:
    """Write ``system/hydro_energy_productivity.parquet`` with one stage-independent
    row per hydro id, mapped to its productivity in MW/(m³/s)."""
    path = case_dir / "system" / "hydro_energy_productivity.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "hydro_id": pa.array(list(productivity), pa.int32()),
                "stage_id": pa.array([None] * len(productivity), pa.int32()),
                "equivalent_productivity_mw_per_m3s": pa.array(
                    list(productivity.values()), pa.float64()
                ),
            }
        ),
        path,
    )


class TiedScenarios(NamedTuple):
    """Seven scenarios of two plants over two stages of three blocks."""

    rows: pl.DataFrame
    block_hours: pl.DataFrame
    weights: ScenarioWeights


def tied_scenarios() -> TiedScenarios:
    """Rows whose block-hours means tie across scenarios of unequal probability,
    and whose ties depend on the order the blocks are summed in.

    0.1 + 0.2 + 0.3 is one bit above 0.3 + 0.2 + 0.1, so scenarios 0, 1, 2 and 5
    tie and scenarios 3 and 4 tie one bit below them. Summing the blocks of some
    scenarios in another order moves them to the other tie group, and a weighted
    quantile between that group and scenario 6 moves with them.
    """
    rising, falling = (0.1, 0.2, 0.3), (0.3, 0.2, 0.1)
    blocks = (rising, rising, rising, falling, falling, rising, (5.0, 5.0, 5.0))
    rows = [
        (scenario_id, stage_id, block_id, hydro_id, (hydro_id + 1) * flow)
        for scenario_id, flows in enumerate(blocks)
        for stage_id in (0, 1)
        for block_id, flow in enumerate(flows)
        for hydro_id in (0, 1)
    ]
    return TiedScenarios(
        rows=pl.DataFrame(
            rows,
            schema={
                "scenario_id": pl.Int64,
                "stage_id": pl.Int32,
                "block_id": pl.Int32,
                "hydro_id": pl.Int32,
                "turbined_m3s": pl.Float64,
            },
            orient="row",
        ),
        block_hours=pl.DataFrame(
            [(stage_id, block_id, 1.0) for stage_id in (0, 1) for block_id in range(3)],
            schema={"stage_id": pl.Int32, "block_id": pl.Int32, "_bh": pl.Float64},
            orient="row",
        ),
        weights=ScenarioWeights.from_probabilities(
            list(range(7)), _SCENARIO_PROBABILITIES
        ),
    )


#: The value of each scenario of :func:`write_scenario_case`: 0, 1, 2 and 5 tie,
#: and 3 and 4 tie.
_SCENARIO_LEVELS = (1.0, 1.0, 1.0, 2.0, 2.0, 1.0, 5.0)
_BLOCK_HOURS = (100.0, 200.0, 100.0)


def write_scenario_case(tmp_path: Path, *, weighted: bool) -> Path:
    """A case of seven simulated scenarios over two stages of three blocks, with
    two plants of each kind; *weighted* gives each scenario its probability.

    The scenarios tie under unequal probabilities, so a weighted quantile taken
    over some of them is not the quantile over all. Every value is a multiple of
    0.5, so a block sum is exact in any order and no tie depends on it.
    """
    case_dir = tmp_path / "scenario_case"
    _write_case_files(case_dir)
    simulation = case_dir / "output" / "simulation"
    for scenario_id, level in enumerate(_SCENARIO_LEVELS):
        for entity, rows in _simulated_rows(level).items():
            partition = simulation / entity / f"scenario_id={scenario_id:04d}"
            partition.mkdir(parents=True)
            rows.write_parquet(partition / "data.parquet")
    pl.DataFrame(
        {
            "scenario_id": range(len(_SCENARIO_LEVELS)),
            "probability": _SCENARIO_PROBABILITIES if weighted else None,
        },
        schema_overrides={"scenario_id": pl.Int32, "probability": pl.Float64},
    ).write_parquet(simulation / "scenario_summary.parquet")
    return case_dir


def _write_case_files(case_dir: Path) -> None:
    files = {
        "stages.json": {
            "stages": [
                {
                    "id": stage_id,
                    "start_date": f"2026-0{stage_id + 1}-01",
                    "end_date": f"2026-0{stage_id + 2}-01",
                    "blocks": [
                        {"id": block_id, "hours": hours}
                        for block_id, hours in enumerate(_BLOCK_HOURS)
                    ],
                }
                for stage_id in (0, 1)
            ]
        },
        "system/hydros.json": {
            "hydros": [hydro_with_group(0, 0, downstream_id=1), hydro_with_group(1, 0)]
        },
        "system/thermals.json": {
            "thermals": [
                {
                    "id": thermal_id,
                    "name": f"THERMAL_{thermal_id}",
                    "bus_id": 0,
                    "cost_per_mwh": 100.0,
                    "generation": {"min_mw": 0.0, "max_mw": 300.0},
                }
                for thermal_id in (0, 1)
            ]
        },
        "system/buses.json": {"buses": [{"id": 0, "name": "SE"}]},
        "system/pumping_stations.json": {
            "pumping_stations": [
                {"id": 0, "source_hydro_id": 1, "destination_hydro_id": 0}
            ]
        },
    }
    for name, content in files.items():
        path = case_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content), encoding="utf-8")


def _simulated_rows(level: float) -> dict[str, pl.DataFrame]:
    """One scenario's rows per simulation entity, each value *level* times the
    stage, the block and the plant it is at."""
    blocks = pl.DataFrame(
        [
            (stage_id, block_id, plant_id, hours)
            for stage_id in (0, 1)
            for block_id, hours in enumerate(_BLOCK_HOURS)
            for plant_id in (0, 1)
        ],
        schema={
            "stage_id": pl.Int32,
            "block_id": pl.Int32,
            "plant_id": pl.Int32,
            "hours": pl.Float64,
        },
        orient="row",
    )
    at_block = (
        0.5
        * level
        * pl.sum_horizontal(
            pl.col("stage_id"), pl.col("block_id"), pl.col("plant_id"), 1
        )
    )
    generation = (
        at_block.alias("generation_mw"),
        (at_block * pl.col("hours")).alias("generation_mwh"),
    )

    def plants(id_column: str, *values: pl.Expr) -> pl.DataFrame:
        return blocks.select(
            "stage_id", "block_id", pl.col("plant_id").alias(id_column), *values
        )

    return {
        "hydros": plants(
            "hydro_id",
            *generation,
            *(
                at_block.alias(name)
                for name in (
                    "turbined_m3s",
                    "spillage_m3s",
                    "outflow_m3s",
                    "inflow_m3s",
                    "incremental_inflow_m3s",
                    "diverted_inflow_m3s",
                    "inflow_nonnegativity_slack_m3s",
                )
            ),
            (level * (pl.col("stage_id") + pl.col("plant_id") + 1)).alias(
                "storage_final_hm3"
            ),
        ),
        "thermals": plants(
            "thermal_id", *generation, at_block.alias("generation_cost")
        ),
        "non_controllables": plants("non_controllable_id", *generation),
        "pumping_stations": plants(
            "pumping_station_id", at_block.alias("pumped_flow_m3s")
        ).filter(pl.col("pumping_station_id") == 0),
        "costs": pl.DataFrame(
            {"stage_id": [0, 1], "thermal_cost": [level, level]},
            schema_overrides={"stage_id": pl.Int32},
        ),
    }


@pytest.fixture(params=[False, True], ids=["uniform", "weighted"])
def scenario_data(tmp_path: Path, request: pytest.FixtureRequest) -> DashboardData:
    """:func:`write_scenario_case`, sampled and then enumerated, as a tab reads it."""
    return DashboardData.load(write_scenario_case(tmp_path, weighted=request.param))


class BatchedScans:
    """The ranges a tab scans when a batch holds *ranges*' number of scenarios."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, ranges: list[ScenarioRange]
    ) -> None:
        self._monkeypatch = monkeypatch
        self.ranges = ranges

    def record(self, tab: ModuleType) -> dict[str, list[ScenarioRange]]:
        """The ranges *tab* scans each entity over, filled as it scans."""
        scanned: dict[str, list[ScenarioRange]] = {}

        def scan(
            case_dir: Path, entity: str, *, scenarios: ScenarioRange = (None, None)
        ) -> pl.LazyFrame:
            scanned.setdefault(entity, []).append(scenarios)
            return scan_entity(case_dir, entity, scenarios=scenarios)

        self._monkeypatch.setattr(tab, "scan_entity", scan)
        return scanned


@pytest.fixture(
    params=[
        (2, [(None, 2), (2, 4), (4, 6), (6, None)]),
        (3, [(None, 3), (3, 6), (6, None)]),
    ],
    ids=["two-per-batch", "three-per-batch"],
)
def batched_scans(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> BatchedScans:
    """A row budget of two or three scenarios of :func:`write_scenario_case`, whose
    largest entity has 12 rows per scenario."""
    batch_size, ranges = request.param
    monkeypatch.setattr(scenario_batches, "ROW_BUDGET", 12 * batch_size)
    return BatchedScans(monkeypatch, ranges)
