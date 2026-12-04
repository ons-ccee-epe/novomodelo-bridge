"""Tier-1 tests for the DECOMP ``penalties.json`` construction."""

from __future__ import annotations

import copy
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest

from novomodelo_bridge.core.penalties import FlowMicroCosts
from novomodelo_bridge.core.units import HM3_TO_MWH_PER_RHO
from novomodelo_bridge.decomp.converters.config import convert_penalties
from novomodelo_bridge.decomp.converters.network import (
    append_iv_se_line,
    convert_lines,
)
from novomodelo_bridge.decomp.converters.penalties import (
    FLOW_SLACK_KEYS,
    INFLOW_SLACK_FACTOR,
    flow_micro_costs,
    flow_slack_cost,
    hard_tier_cost,
    inflow_slack_cost,
    largest_deficit_cost,
    max_equivalent_productivity,
    max_productivity,
    volume_slack_cost,
    with_fictitious_exchange_cost,
)
from novomodelo_bridge.decomp.id_map import DecompIdMap
from novomodelo_bridge.decomp.temporal import build_operative_calendar
from tests.conftest import make_decomp_case

_MICRO_KEYS = ("spillage_cost", "turbined_cost", "diversion_cost")
_FLOW_SLACKS = {
    "outflow_violation_below_cost": 1.0,
    "outflow_violation_above_cost": 2.0,
    "turbined_violation_below_cost": 3.0,
    "evaporation_violation_cost": 4.0,
    "water_withdrawal_violation_cost": 5.0,
}


def test_default_flow_micro_costs_are_decomp_defaults() -> None:
    assert flow_micro_costs() == FlowMicroCosts(
        spillage_cost=0.00036, turbined_cost=0.000396, diversion_cost=0.00036
    )


def test_micro_tier_ignores_productivity() -> None:
    low = convert_penalties(8291.25, 1.0)
    high = convert_penalties(8291.25, 3.0)

    assert {k: low["hydro"][k] for k in _MICRO_KEYS} == {
        k: high["hydro"][k] for k in _MICRO_KEYS
    }
    assert (
        low["hydro"]["outflow_violation_below_cost"]
        != high["hydro"]["outflow_violation_below_cost"]
    )
    assert low["line"] == high["line"] == {"exchange_cost": 0.0001}


def _line(line_id: int, source: int, target: int) -> dict:
    return {
        "id": line_id,
        "name": f"{source}-{target}",
        "operational_start_date": "2026-07-18",
        "source_bus_id": source,
        "target_bus_id": target,
        "capacity": {"direct_mw": 100.0, "reverse_mw": 100.0},
    }


class _LinelessDadger:
    def ia(self, df: bool = True) -> pd.DataFrame | None:
        return None


def test_post_pass_halves_only_fictitious_lines() -> None:
    lines_doc = {
        "$schema": "lines.schema.json",
        "lines": [_line(0, 0, 4), _line(1, 0, 2), _line(2, 5, 1)],
    }
    before = copy.deepcopy(lines_doc)

    result = with_fictitious_exchange_cost(lines_doc, {4, 5})

    assert lines_doc == before
    assert result["$schema"] == "lines.schema.json"
    assert [line["id"] for line in result["lines"]] == [0, 1, 2]
    assert [list(line)[-1] for line in result["lines"]] == [
        "exchange_cost",
        "capacity",
        "exchange_cost",
    ]
    assert [line.get("exchange_cost") for line in result["lines"]] == [
        5e-05,
        None,
        5e-05,
    ]


def test_post_pass_covers_the_synthesized_iv_se_line() -> None:
    id_map = DecompIdMap(bus_codes=(1, 2), bus_names=("SE", "S"))
    calendar = build_operative_calendar(
        date(2026, 7, 18), [[15.0, 64.0, 89.0]] * 2 + [[63.0, 280.0, 401.0]]
    )
    case = make_decomp_case(Path("unused"), dadger=_LinelessDadger(), calendar=calendar)
    lines_doc, line_bounds = convert_lines(case, id_map)

    lines_doc, _ = append_iv_se_line(
        case,
        lines_doc=lines_doc,
        line_bounds=line_bounds,
        source_bus_id=id_map.transhipment_bus_id,
        target_bus_id=id_map.bus_id(1),
        capacity_mw=3700.0,
    )
    result = with_fictitious_exchange_cost(lines_doc, {id_map.transhipment_bus_id})

    assert [line["name"] for line in result["lines"]] == ["IV-SE"]
    assert result["lines"][0]["exchange_cost"] == 5e-05


def test_both_endpoints_fictitious_is_still_half() -> None:
    result = with_fictitious_exchange_cost({"lines": [_line(0, 4, 5)]}, {4, 5})

    assert result["lines"][0]["exchange_cost"] == 5e-05


def test_hard_tier_cost_is_the_source_model_big_m() -> None:
    assert hard_tier_cost(8291.25) == 7047612.5
    assert hard_tier_cost(4500.0) == 3825050.0
    assert hard_tier_cost(0.0) == 50.0
    assert hard_tier_cost(10000.0) == 8500050.0


def test_max_productivity_is_order_free_and_defaults_to_one() -> None:
    assert max_productivity([0.0, 6.3, 2.1]) == 6.3
    assert max_productivity([2.1, 6.3, 0.0]) == 6.3
    assert max_productivity([]) == 1.0


def test_largest_deficit_cost_is_the_highest_bus_cost_or_zero() -> None:
    assert largest_deficit_cost({0: 4500.0, 1: 8291.25, 2: 0.0}) == 8291.25
    assert largest_deficit_cost({}) == 0.0


def test_max_equivalent_productivity_reads_the_equivalent_column() -> None:
    table = pa.table(
        {
            "hydro_id": [0, 1, 2],
            "equivalent_productivity_mw_per_m3s": [2.1, 6.3, 0.0],
        }
    )

    assert max_equivalent_productivity(table) == 6.3


def test_inflow_slack_cost_follows_the_largest_flow_slack() -> None:
    hydro = {**_FLOW_SLACKS, "storage_violation_below_cost": 1e12}

    assert inflow_slack_cost(hydro) == 50.0
    assert inflow_slack_cost({**hydro, "outflow_violation_above_cost": 9.0}) == 90.0


_DECOMP_MINI_DEFICIT = 8291.25
_DECOMP_MINI_RHO_MAX = 6.3254949591035485


def test_hydro_block_is_priced_at_the_hard_tier() -> None:
    deficit, rho_max = _DECOMP_MINI_DEFICIT, _DECOMP_MINI_RHO_MAX
    tier = hard_tier_cost(deficit)

    hydro = convert_penalties(deficit, rho_max)["hydro"]

    assert hydro["generation_violation_below_cost"] == tier
    for key in FLOW_SLACK_KEYS:
        assert hydro[key] == tier * rho_max
    assert hydro["storage_violation_below_cost"] == tier * rho_max * HM3_TO_MWH_PER_RHO
    assert (
        hydro["storage_violation_below_cost"]
        == hydro["evaporation_violation_cost"] * HM3_TO_MWH_PER_RHO
    )
    assert hydro["inflow_nonnegativity_cost"] == INFLOW_SLACK_FACTOR * (tier * rho_max)
    assert hydro["fpha_violation_cost"] == 1.01 * (deficit + tier)
    assert (
        hydro["filling_target_violation_cost"]
        == 0.9 * deficit * rho_max * HM3_TO_MWH_PER_RHO
    )
    assert list(hydro)[-1] == "inflow_nonnegativity_cost"


@pytest.mark.parametrize("deficit", [4500.0, 8291.25])
@pytest.mark.parametrize("rho", [0.05, _DECOMP_MINI_RHO_MAX])
def test_constraint_slack_prices_are_the_hydro_block_hard_tier(
    deficit: float, rho: float
) -> None:
    hydro = convert_penalties(deficit, rho)["hydro"]

    assert flow_slack_cost(deficit, rho) == hydro["evaporation_violation_cost"]
    assert volume_slack_cost(deficit, rho) == hydro["storage_violation_below_cost"]


@pytest.mark.parametrize("deficit", [4500.0, 8291.25])
@pytest.mark.parametrize("rho", [0.05, 1.0, 3.0, _DECOMP_MINI_RHO_MAX])
def test_every_hard_slack_is_at_least_the_tier_per_mwh(
    deficit: float, rho: float
) -> None:
    tier = hard_tier_cost(deficit)

    hydro = convert_penalties(deficit, rho)["hydro"]

    for key in FLOW_SLACK_KEYS:
        assert hydro[key] / rho >= tier * (1 - 1e-12)
        assert hydro["inflow_nonnegativity_cost"] >= INFLOW_SLACK_FACTOR * hydro[key]
    assert hydro["storage_violation_below_cost"] / (
        rho * HM3_TO_MWH_PER_RHO
    ) >= tier * (1 - 1e-12)
    assert hydro["fpha_violation_cost"] >= tier
