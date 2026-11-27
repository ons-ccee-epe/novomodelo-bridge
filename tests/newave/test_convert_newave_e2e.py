"""End-to-end tests of the NEWAVE conversion track on the committed mini deck.

Each test reads a case the real ``convert_newave_case`` writes from
``tests/decks/newave_mini/``. The tests marked ``requires_novomodelo_python``
are tier 2 (they need the ``novomodelo-python`` wheel, no solver binary): they
also run the real ``novomodelo.io.validate`` on the produced case, so a
schema-shape regression that makes converted output unloadable fails CI
instead of passing silently. The others are tier 1.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from novomodelo_bridge.newave.case import NewaveCase
from novomodelo_bridge.newave.pipeline import convert_newave_case
from tests.conftest import (
    FloatDigitsKwargs,
    case_json_floats,
    requires_bus_deficit_overrides,
    requires_novomodelo_python,
)

_NEWAVE_MINI_DECK = Path(__file__).resolve().parents[1] / "decks" / "newave_mini"
_BUS_DEFICIT_OVERRIDES = "constraints/penalty_overrides_bus_deficit.parquet"


@requires_novomodelo_python
def test_newave_mini_deck_converts_and_validates(
    newave_mini_deck: Path, tmp_path: Path
) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    dst = tmp_path / "converted"
    convert_newave_case(newave_mini_deck, dst)

    result = novomodelo.io.validate(str(dst))
    assert result["valid"] is True
    assert result["errors"] == []

    # Pins the CaseWriter Option-A byte format (a single trailing newline),
    # the one on-disk change from routing NEWAVE writes through the writer.
    assert (dst / "config.json").read_text(encoding="utf-8").endswith("\n")


@pytest.mark.parametrize(
    ("kwargs", "digits"), [({"float_digits": 4}, 4), ({}, 15)], ids=["4", "default"]
)
def test_newave_mini_deck_writes_json_floats_at_requested_digits(
    newave_mini_deck: Path, tmp_path: Path, kwargs: FloatDigitsKwargs, digits: int
) -> None:
    dst = tmp_path / "converted"
    convert_newave_case(newave_mini_deck, dst, **kwargs)

    floats = case_json_floats(dst)
    assert floats
    assert all(value == float(f"{value:.{digits}g}") for value in floats)


def test_newave_mini_deck_fits_the_inflow_model_on_the_confhd_window(
    newave_mini_deck: Path, tmp_path: Path
) -> None:
    """The mini deck's confhd.dat gives every plant INIC.HIST 1931 and FIM HIST 2024."""
    dst = tmp_path / "converted"
    convert_newave_case(newave_mini_deck, dst)

    config = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    assert config["estimation"]["history_years"] == {"from": 1931, "to": 2024}


@pytest.fixture(scope="module")
def converted_newave_mini_case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The mini deck converted once per module; tests must not mutate the case."""
    dst = tmp_path_factory.mktemp("newave_mini_case")
    convert_newave_case(_NEWAVE_MINI_DECK, dst)
    return dst


def _read_json(case: Path, relative: str) -> Any:
    return json.loads((case / relative).read_text(encoding="utf-8"))


def _read_rows(case: Path, relative: str) -> list[dict[str, Any]]:
    return pq.read_table(case / relative).to_pylist()


def test_newave_mini_deck_writes_a_deficit_depth_per_real_bus_stage_block_and_tier(
    converted_newave_mini_case: Path,
) -> None:
    case = converted_newave_mini_case
    buses = _read_json(case, "system/buses.json")["buses"]
    stages = _read_json(case, "stages.json")["stages"]
    rows = _read_rows(case, _BUS_DEFICIT_OVERRIDES)
    mean_mw = {
        (row["bus_id"], row["stage_id"]): row["mean_mw"]
        for row in _read_rows(case, "scenarios/load_seasonal_stats.parquet")
    }
    factors = {
        (entry["bus_id"], entry["stage_id"], block["block_id"]): block["factor"]
        for entry in _read_json(case, "scenarios/load_factors.json")["load_factors"]
        for block in entry["block_factors"]
    }
    real_buses = {bus["id"] for bus in buses if len(bus["deficit_segments"]) == 2}
    [fictitious] = [bus["id"] for bus in buses if bus["name"] == "NOFICT1"]

    assert len(real_buses) == 4
    assert {row["bus_id"] for row in rows} == real_buses
    assert fictitious not in real_buses
    assert len(rows) == len(real_buses) * sum(len(s["blocks"]) for s in stages) * 2
    assert {
        (row["bus_id"], row["stage_id"], row["block_id"], row["segment_index"])
        for row in rows
    } == {
        (bus_id, stage["id"], block["id"], segment)
        for bus_id in real_buses
        for stage in stages
        for block in stage["blocks"]
        for segment in (0, 1)
    }
    for row in rows:
        if row["segment_index"] == 1:
            assert row["depth_mw"] is None
            continue
        bus_id, stage_id = row["bus_id"], row["stage_id"]
        factor = factors.get((bus_id, stage_id, row["block_id"]), 1.0)
        assert row["depth_mw"] == pytest.approx(
            0.05 * mean_mw[(bus_id, stage_id)] * factor, rel=1e-12
        )


def test_newave_mini_deck_prices_its_two_deficit_tiers_in_the_case_files(
    newave_mini_deck: Path, converted_newave_mini_case: Path
) -> None:
    case = converted_newave_mini_case
    buses = _read_json(case, "system/buses.json")["buses"]
    stages = _read_json(case, "stages.json")["stages"]
    study_months = NewaveCase.from_directory(newave_mini_deck).horizon.study_months
    study_stages = stages[:study_months]
    study_hours = sum(b["hours"] for s in study_stages for b in s["blocks"])
    mean_mw = {
        (row["bus_id"], row["stage_id"]): row["mean_mw"]
        for row in _read_rows(case, "scenarios/load_seasonal_stats.parquet")
    }
    real = [bus for bus in buses if bus["name"] != "NOFICT1"]
    [fictitious] = [bus for bus in buses if bus["name"] == "NOFICT1"]

    assert len(real) == 4
    for bus in real:
        study_mean = (
            sum(
                mean_mw[(bus["id"], stage["id"])]
                * sum(block["hours"] for block in stage["blocks"])
                for stage in study_stages
            )
            / study_hours
        )
        first, last = bus["deficit_segments"]
        assert [first["cost"], last["cost"]] == [3000.0, 8291.25]
        assert last["depth_mw"] is None
        assert first["depth_mw"] == pytest.approx(0.05 * study_mean, rel=1e-9)
    assert fictitious["deficit_segments"] == [{"depth_mw": None, "cost": 8291.25}]

    penalties = _read_json(case, "penalties.json")
    assert penalties["bus"]["deficit_segments"] == [{"cost": 3000.0, "depth_mw": None}]
    assert penalties["hydro"]["generation_violation_below_cost"] == 82912.5
    excess_costs = {
        row["excess_cost"]
        for row in _read_rows(case, "constraints/penalty_overrides_bus.parquet")
    }
    assert excess_costs == {8291.25}


@requires_novomodelo_python
@requires_bus_deficit_overrides
def test_newave_mini_deck_validates_with_its_deficit_depth_file(
    converted_newave_mini_case: Path,
) -> None:
    import novomodelo.io  # tier-2: guarded import inside the body, never module scope

    assert (converted_newave_mini_case / _BUS_DEFICIT_OVERRIDES).is_file()

    result = novomodelo.io.validate(str(converted_newave_mini_case))
    assert result["valid"] is True
    assert result["errors"] == []
