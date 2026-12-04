"""DECOMP penalty defaults: the micro tier in source units and the hard tier at the source model's big-M."""

from __future__ import annotations

from typing import TYPE_CHECKING

from novomodelo_bridge.core.penalties import FlowMicroCosts
from novomodelo_bridge.core.units import HM3_PER_M3S_HOUR, HM3_TO_MWH_PER_RHO

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from collections.abc import Set as AbstractSet

    import pyarrow as pa

SPILLAGE_COST_PER_HM3 = 0.1  # R$/hm³
TURBINED_COST_PER_HM3 = 0.11  # R$/hm³
DIVERSION_COST_PER_HM3 = SPILLAGE_COST_PER_HM3  # R$/hm³
EXCHANGE_COST = 1e-4  # R$/MWh
FICTITIOUS_EXCHANGE_FACTOR = 0.5
INFLOW_SLACK_FACTOR = 10.0
FLOW_SLACK_KEYS = (
    "outflow_violation_below_cost",
    "outflow_violation_above_cost",
    "turbined_violation_below_cost",
    "evaporation_violation_cost",
    "water_withdrawal_violation_cost",
)


def largest_deficit_cost(deficit_costs: Mapping[int, float]) -> float:
    """The largest of the buses' deficit costs in R$/MWh, the tiers' ``max_deficit``, or 0.0 without one."""
    return max(deficit_costs.values(), default=0.0)


def hard_tier_cost(max_deficit: float) -> float:
    """The source model's big-M in R$/MWh: 850 times the largest deficit cost plus 50."""
    return 850.0 * max_deficit + 50.0


def flow_slack_cost(max_deficit: float, rho_max: float) -> float:
    """The hard tier in R$/(m³/s·h): :func:`hard_tier_cost` times ``rho_max`` in MW/(m³/s)."""
    return hard_tier_cost(max_deficit) * rho_max


def volume_slack_cost(max_deficit: float, rho_max: float) -> float:
    """The hard tier in R$/hm³, the volumetric form of :func:`flow_slack_cost`."""
    return flow_slack_cost(max_deficit, rho_max) * HM3_TO_MWH_PER_RHO


def max_productivity(productivities: Iterable[float]) -> float:
    """The largest equivalent productivity in MW/(m³/s), zeros included, or 1.0 when there is none."""
    return max(productivities, default=1.0)


def max_equivalent_productivity(productivity: pa.Table) -> float:
    """:func:`max_productivity` of an energy-productivity table's ``equivalent_productivity_mw_per_m3s``."""
    return max_productivity(
        productivity["equivalent_productivity_mw_per_m3s"].to_pylist()
    )


def inflow_slack_cost(hydro: Mapping[str, float]) -> float:
    """``INFLOW_SLACK_FACTOR`` times the largest ``FLOW_SLACK_KEYS`` price in ``penalties.json:hydro``.

    The inflow slack creates water, so it must sit above every flow slack it could replace.
    """
    return INFLOW_SLACK_FACTOR * max(hydro[key] for key in FLOW_SLACK_KEYS)


def flow_micro_costs() -> FlowMicroCosts:
    """The per-hm³ costs (R$/hm³) as Novomodelo's R$/(m³/s·h) flow micro-penalties."""
    return FlowMicroCosts(
        spillage_cost=SPILLAGE_COST_PER_HM3 * HM3_PER_M3S_HOUR,
        turbined_cost=TURBINED_COST_PER_HM3 * HM3_PER_M3S_HOUR,
        diversion_cost=DIVERSION_COST_PER_HM3 * HM3_PER_M3S_HOUR,
    )


def with_fictitious_exchange_cost(
    lines_doc: dict,
    fictitious_bus_ids: AbstractSet[int],
) -> dict:
    """Set half of ``EXCHANGE_COST`` as ``exchange_cost`` on each line touching a fictitious bus.

    The source model halves the interchange penalty on those links so a
    real -> fictitious -> real route costs the same as one direct real link.
    A line with both ends fictitious still carries half, not a quarter; other
    lines carry no per-line key and fall back to ``penalties.json``.
    """
    return {
        **lines_doc,
        "lines": [
            {**line, "exchange_cost": EXCHANGE_COST * FICTITIOUS_EXCHANGE_FACTOR}
            if line["source_bus_id"] in fictitious_bus_ids
            or line["target_bus_id"] in fictitious_bus_ids
            else line
            for line in lines_doc["lines"]
        ],
    }
