"""Case builders used only by tests/dashboard/."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from novomodelo_bridge.novomodelo.scenario_weights import ScenarioWeights

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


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
            list(range(7)), [0.05, 0.1, 0.3, 0.15, 0.05, 0.15, 0.2]
        ),
    )
