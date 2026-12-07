"""Tier-1 tests for ``hydro_penalty_costs`` and its ``flow_micro_costs`` seam."""

from __future__ import annotations

from novomodelo_bridge.core.penalties import (
    FlowMicroCosts,
    FlowMicroPenalties,
    hydro_penalty_costs,
)
from novomodelo_bridge.core.units import HM3_TO_MWH_PER_RHO

_MICRO_KEYS = ("spillage_cost", "turbined_cost", "diversion_cost")


def _costs(flow_micro_costs: FlowMicroCosts | None = None) -> dict[str, float]:
    return hydro_penalty_costs(
        hard_tier_price=82912.5,
        flow_slack_rho=0.634,
        rho_max_acum=0.9,
        penalid_costs={},
        max_deficit_cost=8291.25,
        flow_micro_costs=flow_micro_costs,
    )


def test_omitted_flow_micro_costs_keep_the_rho_scaled_values() -> None:
    omitted = hydro_penalty_costs(
        hard_tier_price=82912.5,
        flow_slack_rho=0.634,
        rho_max_acum=0.9,
        penalid_costs={},
        max_deficit_cost=8291.25,
    )

    assert omitted == _costs(None)
    assert omitted["spillage_cost"] == 0.000300 * 0.634
    assert omitted["turbined_cost"] == 0.000333 * 0.634
    assert omitted["diversion_cost"] == 0.000300 * 0.634


def test_flow_micro_costs_replace_only_the_three_micro_keys() -> None:
    default = _costs()
    flat = _costs(FlowMicroCosts(1.0, 2.0, 3.0))

    assert (flat["spillage_cost"], flat["turbined_cost"], flat["diversion_cost"]) == (
        1.0,
        2.0,
        3.0,
    )
    assert {k: v for k, v in flat.items() if k not in _MICRO_KEYS} == {
        k: v for k, v in default.items() if k not in _MICRO_KEYS
    }


def test_flow_micro_penalties_are_scaled_by_the_flow_productivity() -> None:
    costs = hydro_penalty_costs(
        hard_tier_price=82912.5,
        flow_slack_rho=2.0,
        rho_max_acum=0.9,
        penalid_costs={},
        max_deficit_cost=8291.25,
        flow_micro_penalties=FlowMicroPenalties(0.0004, 0.0005, 0.0),
    )

    assert [costs[k] for k in _MICRO_KEYS] == [0.0008, 0.001, 0.0]


def test_flow_micro_costs_win_over_flow_micro_penalties() -> None:
    costs = hydro_penalty_costs(
        hard_tier_price=82912.5,
        flow_slack_rho=2.0,
        rho_max_acum=0.9,
        penalid_costs={},
        max_deficit_cost=8291.25,
        flow_micro_costs=FlowMicroCosts(1.0, 2.0, 3.0),
        flow_micro_penalties=FlowMicroPenalties(0.0004, 0.0005, 0.0),
    )

    assert [costs[k] for k in _MICRO_KEYS] == [1.0, 2.0, 3.0]


def test_hydro_block_key_order_is_unchanged() -> None:
    expected = [
        "spillage_cost",
        "turbined_cost",
        "diversion_cost",
        "storage_violation_below_cost",
        "filling_target_violation_cost",
        "turbined_violation_below_cost",
        "outflow_violation_below_cost",
        "outflow_violation_above_cost",
        "generation_violation_below_cost",
        "fpha_violation_cost",
        "evaporation_violation_cost",
        "water_withdrawal_violation_cost",
    ]

    assert list(_costs()) == expected
    assert list(_costs(FlowMicroCosts(1.0, 2.0, 3.0))) == expected


def test_fpha_violation_cost_is_the_manual_tier_over_a_cheaper_floor() -> None:
    costs = hydro_penalty_costs(
        hard_tier_price=82912.5,
        flow_slack_rho=0.634,
        rho_max_acum=0.9,
        penalid_costs={"GHMIN": 1000.0},
        max_deficit_cost=8291.25,
    )

    assert costs["fpha_violation_cost"] == 82912.5


def test_fpha_violation_cost_exceeds_the_deficit_plus_a_floor_at_the_tier() -> None:
    costs = _costs()

    floor = 8291.25 + costs["generation_violation_below_cost"]
    assert costs["generation_violation_below_cost"] == 82912.5
    assert costs["fpha_violation_cost"] > floor
    assert costs["fpha_violation_cost"] == 1.01 * floor


def test_hard_tier_price_input_sets_every_tier_priced_slot() -> None:
    costs = hydro_penalty_costs(
        hard_tier_price=1000.0,
        flow_slack_rho=0.5,
        rho_max_acum=2.0,
        penalid_costs={},
        max_deficit_cost=100.0,
    )

    assert costs["generation_violation_below_cost"] == 1000.0
    assert costs["outflow_violation_below_cost"] == 500.0
    assert costs["evaporation_violation_cost"] == 2000.0
    assert costs["storage_violation_below_cost"] == 2000.0 * HM3_TO_MWH_PER_RHO
    assert "inflow_nonnegativity_cost" not in costs
