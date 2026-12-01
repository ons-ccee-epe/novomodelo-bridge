"""Solved twin of the DECOMP bus-deficit depth file.

Solves the committed DECOMP mini deck, converted with subsystem 4's stage-1
load raised in a copy so its bus runs short, with and without
``constraints/penalty_overrides_bus_deficit.parquet``. The deficit cost
novomodelo books per (scenario, stage) is checked against the bus curves priced
at the deficit it simulates: the file's depths when it is present, the bus
curve's own depths when it is not.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from idecomp.decomp import Dadger

from novomodelo_bridge.comparators.decomp.results import _deficit_step_cost
from novomodelo_bridge.decomp.pipeline import convert_decomp_case
from tests.conftest import (
    requires_bus_deficit_overrides,
    requires_novomodelo_python,
    solve_stage_deficit_costs,
)

_MINI_DECK = Path(__file__).resolve().parents[1] / "decks" / "decomp_mini"
_BUS_DEFICIT_OVERRIDES = "constraints/penalty_overrides_bus_deficit.parquet"
_LOAD_LINE = (
    "DP   1    4   3        8372.0      30.0    8684.0      74.0    7791.0      64.0"
)
_RAISED_LOAD_LINE = (
    "DP   1    4   3        8791.0      30.0    9118.0      74.0    8181.0      64.0"
)


def _raised_load_deck(tmp: Path) -> Path:
    deck = tmp / "deck"
    shutil.copytree(_MINI_DECK, deck)
    dadger = deck / "dadger.rv2"
    text = dadger.read_text(encoding="latin-1")
    assert text.count(f"{_LOAD_LINE}\n") == 1
    dadger.write_text(
        text.replace(f"{_LOAD_LINE}\n", f"{_RAISED_LOAD_LINE}\n"), encoding="latin-1"
    )
    loads = (
        Dadger.read(str(dadger)).dp(df=True).set_index(["estagio", "codigo_submercado"])
    )
    assert [loads.loc[(1, 4), f"carga_{block}"] for block in (1, 2, 3)] == [
        8791.0,
        9118.0,
        8181.0,
    ]
    return deck


def _converted_case(tmp: Path) -> Path:
    case = tmp / "case"
    convert_decomp_case(_raised_load_deck(tmp), case, force=True)
    config_path = case / "config.json"
    config = json.loads(config_path.read_text())
    config["training"]["stopping_rules"] = [{"type": "iteration_limit", "limit": 2}]
    config_path.write_text(json.dumps(config))
    return case


@pytest.fixture(scope="module")
def raised_load_case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The converted raised-load case; tests copy it and must not mutate it."""
    return _converted_case(tmp_path_factory.mktemp("raised_load"))


def _priced_deficit_costs(
    case: Path, out: Path, *, with_file: bool
) -> tuple[dict[tuple[int, int], float], int]:
    """Per-(scenario, stage) deficit cost in R$, from the deficit *out* simulated:
    block hours x R$/h of each bus's ``deficit_mw`` on the converted *case*'s
    curve, at the depth file's depths when *with_file*, else at the bus curve's own.
    Also the count of bus rows the two depth sets price differently."""
    buses = json.loads((case / "system" / "buses.json").read_text())["buses"]
    default = json.loads((case / "penalties.json").read_text())["bus"][
        "deficit_segments"
    ]
    curves = {bus["id"]: bus.get("deficit_segments", default) for bus in buses}
    stages = json.loads((case / "stages.json").read_text())["stages"]
    hours = {
        (stage["id"], block["id"]): block["hours"]
        for stage in stages
        for block in stage["blocks"]
    }
    file_depths = {
        (row["bus_id"], row["stage_id"], row["block_id"], row["segment_index"]): row[
            "depth_mw"
        ]
        for row in pq.read_table(case / _BUS_DEFICIT_OVERRIDES).to_pylist()
    }
    rows = pa.concat_tables(
        [
            pq.ParquetFile(path).read(
                columns=["scenario_id", "stage_id", "block_id", "bus_id", "deficit_mw"]
            )
            for path in sorted((out / "simulation" / "buses").rglob("*.parquet"))
        ]
    ).to_pylist()

    expected: dict[tuple[int, int], float] = {}
    discriminating = 0
    for row in rows:
        segments = curves[row["bus_id"]]
        costs = [segment["cost"] for segment in segments]
        base = [segment["depth_mw"] for segment in segments]
        own = [
            file_depths.get(
                (row["bus_id"], row["stage_id"], row["block_id"], index), depth
            )
            for index, depth in enumerate(base)
        ]
        by_file = _deficit_step_cost(costs, own, row["deficit_mw"])
        by_base = _deficit_step_cost(costs, base, row["deficit_mw"])
        discriminating += by_file != pytest.approx(by_base, rel=1e-6, abs=1e-3)
        key = (row["scenario_id"], row["stage_id"])
        expected[key] = expected.get(key, 0.0) + hours[
            (row["stage_id"], row["block_id"])
        ] * (by_file if with_file else by_base)
    return expected, discriminating


@requires_novomodelo_python
def test_without_its_deficit_file_the_decomp_case_costs_the_bus_curve(
    raised_load_case: Path, tmp_path: Path
) -> None:
    case = tmp_path / "case"
    shutil.copytree(raised_load_case, case)
    (case / _BUS_DEFICIT_OVERRIDES).unlink()
    out = tmp_path / "out"

    costs = solve_stage_deficit_costs(case, out)

    expected, discriminating = _priced_deficit_costs(
        raised_load_case, out, with_file=False
    )
    assert costs.keys() == expected.keys()
    assert costs == pytest.approx(expected, rel=1e-6, abs=1e-3)
    assert discriminating >= 1


@requires_novomodelo_python
@requires_bus_deficit_overrides
def test_with_its_deficit_file_the_decomp_case_costs_the_cd_depths(
    raised_load_case: Path, tmp_path: Path
) -> None:
    case = tmp_path / "case"
    shutil.copytree(raised_load_case, case)
    out = tmp_path / "out"

    costs = solve_stage_deficit_costs(case, out)

    expected, discriminating = _priced_deficit_costs(
        raised_load_case, out, with_file=True
    )
    assert costs.keys() == expected.keys()
    assert costs == pytest.approx(expected, rel=1e-6, abs=1e-3)
    assert discriminating >= 1
